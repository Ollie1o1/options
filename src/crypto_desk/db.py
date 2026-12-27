"""SQLite WAL market data & validation store (`data/crypto_market.db`).

Ring-fenced from Option A databases and from `paper_trades_crypto.db` /
`paper_trades_leverage.db`. Every SQLite connection is wrapped with
`contextlib.closing()` so file handles are released deterministically on
Windows (preventing temp-dir locks and WAL handle leaks).

Tables:
  - `kv_cache`: TTL-based JSON cache for external feeds (DVOL, F&G, tickers, etc.)
  - `perp_candles`: Multi-horizon OHLCV bars (`4h`, `1d`, etc.) per (venue, coin, interval)
  - `funding_history`: Historical funding prints per (venue, coin, time_ms)
  - `oi_snapshots`: Native Hyperliquid OI snapshots + Bybit/Coinalyze historical OI
  - `predicted_fundings`: Predicted funding per venue, normalized to an hourly rate
  - `book_snapshots`: Top-of-book depth, imbalance and slippage for the desk's target size
  - `validation_scoreboard`: Walk-forward OOS validation runs per strategy
"""
from __future__ import annotations

import contextlib
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.paths import repo_path

DEFAULT_MARKET_DB_PATH = "data/crypto_market.db"

# Known Hyperliquid 1000x meme perps whose API names use a case-sensitive leading lowercase 'k'
_HL_K_PREFIXED_UPPER: frozenset[str] = frozenset(
    {"KPEPE", "KBONK", "KSHIB", "KFLOKI", "KLUNC", "KDOGS", "KNEIRO"}
)

_INIT_LOCK = threading.Lock()
_INITIALIZED_DBS: Dict[str, Tuple[int, int]] = {}


def candles_of(con: sqlite3.Connection, coin: str) -> Tuple[str, Tuple[str, str]]:
    """The WHERE text and values that find one coin in `perp_candles` through the table's index.

    `UPPER(coin) = ?` reads every candle stored (about 0.1 s a time). The index starts with the venue, so the venues are named
    too, and the coin exactly: the only names not in capitals are the thousand-unit ones (kPEPE)."""
    up = str(coin).upper().strip()
    by_venue = "" if not any(r[1] == "venue" for r in con.execute("PRAGMA table_info(perp_candles)")) else (
        "venue IN (WITH RECURSIVE v(x) AS (SELECT MIN(venue) FROM perp_candles UNION ALL "
        "SELECT (SELECT MIN(venue) FROM perp_candles WHERE venue > v.x) FROM v WHERE v.x IS NOT NULL) "
        "SELECT x FROM v WHERE x IS NOT NULL) AND ")
    return by_venue + "coin IN (?, ?)", (up, "k" + up[1:])


def canonical_coin_key(coin: str) -> str:
    """Normalize a coin identifier while preserving Hyperliquid's case-sensitive `k`-prefix.

    Examples:
      - `btc` / `BTC` -> `BTC`
      - `kava` / `KAVA` -> `KAVA` (NOT `kAVA`)
      - `kPEPE` / `KPEPE` -> `kPEPE`
      - `kBONK` / `KBONK` -> `kBONK`
      - `@142` -> `@142`
    """
    raw = str(coin or "").strip()
    if not raw:
        return ""
    if raw.startswith("@"):
        return raw
    # Preserve explicit mixed-case Hyperliquid 1000x prefix like `kPEPE`, `kWIF`, `kBONK`
    if len(raw) >= 3 and raw[0] == "k" and raw[1:].isupper():
        return "k" + raw[1:]
    up = raw.upper()
    if up in _HL_K_PREFIXED_UPPER:
        return "k" + up[1:]
    return up

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS kv_cache (
    namespace TEXT NOT NULL,
    key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    fetched_at INTEGER NOT NULL,
    ttl_sec INTEGER NOT NULL,
    PRIMARY KEY (namespace, key)
);

CREATE TABLE IF NOT EXISTS perp_candles (
    venue TEXT NOT NULL,
    coin TEXT NOT NULL,
    interval TEXT NOT NULL,
    open_time_ms INTEGER NOT NULL,
    close_time_ms INTEGER NOT NULL,
    open REAL NOT NULL,
    high REAL NOT NULL,
    low REAL NOT NULL,
    close REAL NOT NULL,
    volume REAL NOT NULL,
    trades INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (venue, coin, interval, open_time_ms)
);
CREATE INDEX IF NOT EXISTS idx_perp_candles_lookup
    ON perp_candles (venue, coin, interval, open_time_ms);

CREATE TABLE IF NOT EXISTS funding_history (
    venue TEXT NOT NULL,
    coin TEXT NOT NULL,
    time_ms INTEGER NOT NULL,
    funding_rate REAL NOT NULL,
    premium REAL,
    interval_hours REAL NOT NULL DEFAULT 1.0,
    PRIMARY KEY (venue, coin, time_ms)
);
CREATE INDEX IF NOT EXISTS idx_funding_history_lookup
    ON funding_history (venue, coin, time_ms);

CREATE TABLE IF NOT EXISTS oi_snapshots (
    venue TEXT NOT NULL,
    coin TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    oi_base REAL NOT NULL,
    oi_usd REAL NOT NULL,
    mark_px REAL,
    oracle_px REAL,
    funding_rate REAL,
    day_ntl_vlm REAL,
    PRIMARY KEY (venue, coin, ts_ms)
);
CREATE INDEX IF NOT EXISTS idx_oi_snapshots_lookup
    ON oi_snapshots (venue, coin, ts_ms);

CREATE TABLE IF NOT EXISTS predicted_fundings (
    coin TEXT NOT NULL,
    venue TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    rate_raw REAL NOT NULL,
    interval_hours REAL NOT NULL,
    rate_hourly REAL NOT NULL,
    next_funding_ms INTEGER,
    PRIMARY KEY (coin, venue, ts_ms)
);

CREATE TABLE IF NOT EXISTS book_snapshots (
    coin TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    mid_px REAL,
    spread_bps REAL,
    bid_depth_usd REAL NOT NULL,
    ask_depth_usd REAL NOT NULL,
    imbalance REAL,
    target_notional_usd REAL NOT NULL,
    buy_slippage_bps REAL,
    sell_slippage_bps REAL,
    PRIMARY KEY (coin, ts_ms)
);

CREATE TABLE IF NOT EXISTS l2_depth_snapshots (
    coin TEXT NOT NULL,
    ts_ms INTEGER NOT NULL,
    mid_px REAL,
    spread_bps REAL,
    bid_05_usd REAL,
    ask_05_usd REAL,
    imb_05 REAL,
    n_bid_05 INTEGER,
    n_ask_05 INTEGER,
    bid_20_usd REAL,
    ask_20_usd REAL,
    imb_20 REAL,
    n_bid_20 INTEGER,
    n_ask_20 INTEGER,
    bid_50_usd REAL,
    ask_50_usd REAL,
    imb_50 REAL,
    n_bid_50 INTEGER,
    n_ask_50 INTEGER,
    top_walls_json TEXT,
    PRIMARY KEY (coin, ts_ms)
);
CREATE INDEX IF NOT EXISTS idx_l2_depth_lookup
    ON l2_depth_snapshots (coin, ts_ms);

CREATE TABLE IF NOT EXISTS liq_map_snapshots (
    coin TEXT NOT NULL,
    day INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (coin, day)
);

CREATE TABLE IF NOT EXISTS liq_map_intraday (
    coin TEXT NOT NULL,
    sweep_ms INTEGER NOT NULL,
    ts_ms INTEGER NOT NULL,
    payload_json TEXT NOT NULL,
    PRIMARY KEY (coin, sweep_ms)
);

CREATE TABLE IF NOT EXISTS validation_scoreboard (
    strategy_id TEXT NOT NULL,
    run_ts INTEGER NOT NULL,
    universe_size INTEGER NOT NULL,
    horizon TEXT NOT NULL,
    oos_windows INTEGER NOT NULL,
    oos_passing INTEGER NOT NULL,
    net_sharpe REAL,
    gross_sharpe REAL,
    max_drawdown_pct REAL,
    win_rate REAL,
    avg_net_bps REAL,
    status TEXT NOT NULL,
    notes TEXT,
    details_json TEXT,
    PRIMARY KEY (strategy_id, run_ts)
);
"""


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA_SQL)


def _needs_schema_init_locked(resolved: str) -> bool:
    if resolved in (":memory:", "") or resolved.startswith("file:"):
        return True
    try:
        st = os.stat(resolved)
    except OSError:
        return True
    if st.st_size == 0:
        return True
    sig = (int(st.st_ino), int(st.st_ctime_ns))
    return _INITIALIZED_DBS.get(resolved) != sig


def _needs_schema_init(resolved: str) -> bool:
    with _INIT_LOCK:
        return _needs_schema_init_locked(resolved)


def _mark_schema_initialized_locked(resolved: str) -> None:
    if resolved in (":memory:", "") or resolved.startswith("file:"):
        return
    try:
        st = os.stat(resolved)
    except OSError:
        return
    sig = (int(st.st_ino), int(st.st_ctime_ns))
    _INITIALIZED_DBS[resolved] = sig


@contextlib.contextmanager
def connect(db_path: str = DEFAULT_MARKET_DB_PATH) -> Iterator[sqlite3.Connection]:
    """Open a WAL-mode SQLite connection and guarantee deterministic close on exit."""
    resolved = repo_path(db_path)
    is_file_db = resolved not in (":memory:", "") and not resolved.startswith("file:")
    if is_file_db:
        Path(resolved).parent.mkdir(parents=True, exist_ok=True)
    with contextlib.closing(sqlite3.connect(resolved, timeout=30.0)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        if _needs_schema_init(resolved):
            with _INIT_LOCK:
                if _needs_schema_init_locked(resolved):
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA synchronous=NORMAL")
                    _ensure_schema(conn)
                    _mark_schema_initialized_locked(resolved)
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def init_db(db_path: str = DEFAULT_MARKET_DB_PATH) -> str:
    """Ensure database file and all Phase 1 tables exist."""
    with connect(db_path):
        pass
    return repo_path(db_path)


# ── Generic TTL KV Cache ──────────────────────────────────────────────────

def cache_get(
    namespace: str,
    key: str,
    *,
    ttl_override: Optional[int] = None,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Optional[Any]:
    """Return cached JSON value if fresh, else None."""
    now = int(now_ts if now_ts is not None else time.time())
    try:
        with connect(db_path) as conn:
            row = conn.execute(
                "SELECT payload_json, fetched_at, ttl_sec FROM kv_cache WHERE namespace=? AND key=?",
                (namespace, key),
            ).fetchone()
        if row is None:
            return None
        ttl = int(ttl_override) if ttl_override is not None else int(row["ttl_sec"])
        if now - int(row["fetched_at"]) > ttl:
            return None
        return json.loads(str(row["payload_json"]))
    except (sqlite3.Error, ValueError):
        return None


def cache_put(
    namespace: str,
    key: str,
    payload: Any,
    *,
    ttl_sec: int = 300,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> None:
    """Upsert JSON payload into `kv_cache`."""
    blob = json.dumps(payload, default=str)
    now = int(now_ts if now_ts is not None else time.time())
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO kv_cache(namespace, key, payload_json, fetched_at, ttl_sec)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(namespace, key) DO UPDATE SET
                payload_json = excluded.payload_json,
                fetched_at = excluded.fetched_at,
                ttl_sec = excluded.ttl_sec
            """,
            (namespace, key, blob, now, max(0, int(ttl_sec))),
        )


def cache_delete(
    namespace: str,
    key: Optional[str] = None,
    *,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Delete one cache entry or an entire namespace. Returns rows removed."""
    with connect(db_path) as conn:
        if key is None:
            cur = conn.execute("DELETE FROM kv_cache WHERE namespace=?", (namespace,))
        else:
            cur = conn.execute(
                "DELETE FROM kv_cache WHERE namespace=? AND key=?", (namespace, key)
            )
        return int(cur.rowcount or 0)


def cache_prune(
    *,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Remove all expired entries from `kv_cache`."""
    now = int(now_ts if now_ts is not None else time.time())
    with connect(db_path) as conn:
        cur = conn.execute(
            "DELETE FROM kv_cache WHERE (? - fetched_at) > ttl_sec", (now,)
        )
        return int(cur.rowcount or 0)


# ── Perpetual OHLCV Candles ───────────────────────────────────────────────

def upsert_perp_candles(
    rows: Iterable[Dict[str, Any]],
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Bulk-upsert candle dicts into `perp_candles`."""
    tuples: List[tuple[Any, ...]] = []
    for r in rows:
        tuples.append(
            (
                str(r.get("venue") or venue).lower(),
                canonical_coin_key(str(r["coin"])),
                str(r["interval"]),
                int(r["open_time_ms"]),
                int(r.get("close_time_ms") or r["open_time_ms"]),
                float(r["open"]),
                float(r["high"]),
                float(r["low"]),
                float(r["close"]),
                float(r.get("volume", 0.0)),
                int(r.get("trades", 0) or 0),
            )
        )
    if not tuples:
        return 0
    with connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO perp_candles(
                venue, coin, interval, open_time_ms, close_time_ms,
                open, high, low, close, volume, trades
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(venue, coin, interval, open_time_ms) DO UPDATE SET
                close_time_ms = excluded.close_time_ms,
                open = excluded.open,
                high = excluded.high,
                low = excluded.low,
                close = excluded.close,
                volume = excluded.volume,
                trades = excluded.trades
            """,
            tuples,
        )
    return len(tuples)


def load_perp_candles(
    coin: str,
    interval: str,
    *,
    venue: str = "hyperliquid",
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    limit: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> pd.DataFrame:
    """Load cached OHLCV candles as a UTC-indexed DataFrame sorted ascending."""
    empty_cols = [
        "open_time_ms",
        "close_time_ms",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "trades",
    ]
    if limit is not None and int(limit) <= 0:
        return pd.DataFrame(columns=empty_cols)
    clauses = ["venue = ?", "coin = ?", "interval = ?"]
    params: List[Any] = [venue.lower(), canonical_coin_key(coin), interval]
    if start_ms is not None:
        clauses.append("open_time_ms >= ?")
        params.append(int(start_ms))
    if end_ms is not None:
        clauses.append("open_time_ms <= ?")
        params.append(int(end_ms))

    where = " AND ".join(clauses)
    if limit is not None:
        sql = (
            f"SELECT * FROM (SELECT open_time_ms, close_time_ms, open, high, low, close, volume, trades "
            f"FROM perp_candles WHERE {where} ORDER BY open_time_ms DESC LIMIT ?) "
            f"ORDER BY open_time_ms ASC"
        )
        params.append(int(limit))
    else:
        sql = (
            f"SELECT open_time_ms, close_time_ms, open, high, low, close, volume, trades "
            f"FROM perp_candles WHERE {where} ORDER BY open_time_ms ASC"
        )

    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not rows:
        return pd.DataFrame(columns=empty_cols)
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def latest_candle_ms(
    coin: str,
    interval: str,
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Optional[int]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT MAX(open_time_ms) AS mx FROM perp_candles WHERE venue=? AND coin=? AND interval=?",
            (venue.lower(), canonical_coin_key(coin), interval),
        ).fetchone()
    if row is None or row["mx"] is None:
        return None
    return int(row["mx"])


# ── Funding History ───────────────────────────────────────────────────────

def upsert_funding_history(
    rows: Iterable[Dict[str, Any]],
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    tuples: List[tuple[Any, ...]] = []
    for r in rows:
        prem = r.get("premium")
        tuples.append(
            (
                str(r.get("venue") or venue).lower(),
                canonical_coin_key(str(r["coin"])),
                int(r["time_ms"]),
                float(r["funding_rate"]),
                float(prem) if prem is not None else None,
                float(r.get("interval_hours", 1.0)),
            )
        )
    if not tuples:
        return 0
    with connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO funding_history(venue, coin, time_ms, funding_rate, premium, interval_hours)
            VALUES (?, ?, ?, ?, ?, ?)
            ON CONFLICT(venue, coin, time_ms) DO UPDATE SET
                funding_rate = excluded.funding_rate,
                premium = excluded.premium,
                interval_hours = excluded.interval_hours
            """,
            tuples,
        )
    return len(tuples)


def load_funding_history(
    coin: str,
    *,
    venue: str = "hyperliquid",
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> pd.DataFrame:
    clauses = ["venue = ?", "coin = ?"]
    params: List[Any] = [venue.lower(), canonical_coin_key(coin)]
    if start_ms is not None:
        clauses.append("time_ms >= ?")
        params.append(int(start_ms))
    if end_ms is not None:
        clauses.append("time_ms <= ?")
        params.append(int(end_ms))
    sql = (
        f"SELECT time_ms, funding_rate, premium, interval_hours "
        f"FROM funding_history WHERE {' AND '.join(clauses)} ORDER BY time_ms ASC"
    )
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not rows:
        return pd.DataFrame(columns=["time_ms", "funding_rate", "premium", "interval_hours"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def latest_funding_ms(
    coin: str,
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Optional[int]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT MAX(time_ms) AS mx FROM funding_history WHERE venue=? AND coin=?",
            (venue.lower(), canonical_coin_key(coin)),
        ).fetchone()
    if row is None or row["mx"] is None:
        return None
    return int(row["mx"])


# ── Open Interest Snapshots ───────────────────────────────────────────────

def insert_oi_snapshots(
    rows: Iterable[Dict[str, Any]],
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Upsert OI snapshot rows (native HL live polls, Bybit proxy, or Coinalyze)."""
    tuples: List[tuple[Any, ...]] = []
    for r in rows:
        tuples.append(
            (
                str(r.get("venue") or venue).lower(),
                canonical_coin_key(str(r["coin"])),
                int(r["ts_ms"]),
                float(r.get("oi_base", 0.0)),
                float(r.get("oi_usd", 0.0)),
                float(r["mark_px"]) if r.get("mark_px") is not None else None,
                float(r["oracle_px"]) if r.get("oracle_px") is not None else None,
                float(r["funding_rate"]) if r.get("funding_rate") is not None else None,
                float(r["day_ntl_vlm"]) if r.get("day_ntl_vlm") is not None else None,
            )
        )
    if not tuples:
        return 0
    with connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO oi_snapshots(
                venue, coin, ts_ms, oi_base, oi_usd, mark_px, oracle_px, funding_rate, day_ntl_vlm
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(venue, coin, ts_ms) DO UPDATE SET
                oi_base = excluded.oi_base,
                oi_usd = excluded.oi_usd,
                mark_px = COALESCE(excluded.mark_px, oi_snapshots.mark_px),
                oracle_px = COALESCE(excluded.oracle_px, oi_snapshots.oracle_px),
                funding_rate = COALESCE(excluded.funding_rate, oi_snapshots.funding_rate),
                day_ntl_vlm = COALESCE(excluded.day_ntl_vlm, oi_snapshots.day_ntl_vlm)
            """,
            tuples,
        )
    return len(tuples)


def load_oi_snapshots(
    coin: str,
    *,
    venue: str = "hyperliquid",
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> pd.DataFrame:
    clauses = ["venue = ?", "coin = ?"]
    params: List[Any] = [venue.lower(), canonical_coin_key(coin)]
    if start_ms is not None:
        clauses.append("ts_ms >= ?")
        params.append(int(start_ms))
    if end_ms is not None:
        clauses.append("ts_ms <= ?")
        params.append(int(end_ms))
    sql = (
        f"SELECT ts_ms, oi_base, oi_usd, mark_px, oracle_px, funding_rate, day_ntl_vlm "
        f"FROM oi_snapshots WHERE {' AND '.join(clauses)} ORDER BY ts_ms ASC"
    )
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql, params).fetchall()]
    if not rows:
        return pd.DataFrame(
            columns=["ts_ms", "oi_base", "oi_usd", "mark_px", "oracle_px", "funding_rate", "day_ntl_vlm"]
        )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def latest_oi_snapshot_ms(
    coin: str,
    *,
    venue: str = "hyperliquid",
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Optional[int]:
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT MAX(ts_ms) AS mx FROM oi_snapshots WHERE venue=? AND coin=?",
            (venue.lower(), canonical_coin_key(coin)),
        ).fetchone()
    if row is None or row["mx"] is None:
        return None
    return int(row["mx"])


def load_oracle_marks(
    coin: str,
    *,
    start_ms: Optional[int] = None,
    end_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> pd.DataFrame:
    """Recorded Hyperliquid oracle prices (`ts_ms`, `oracle_px`), ascending."""
    df = load_oi_snapshots(coin, venue="hyperliquid", start_ms=start_ms, end_ms=end_ms, db_path=db_path)
    out = df[["ts_ms", "oracle_px"]].dropna()
    return out[out["oracle_px"] > 0.0]


# ── Predicted funding and book snapshots ──────────────────────────────────

def insert_predicted_fundings(rows: Iterable[Mapping[str, Any]], *, db_path: str = DEFAULT_MARKET_DB_PATH) -> int:
    tuples = [
        (
            canonical_coin_key(str(r["coin"])), str(r["venue"]), int(r["ts_ms"]), float(r["rate_raw"]),
            float(r["interval_hours"]), float(r["rate_hourly"]),
            int(r["next_funding_ms"]) if r.get("next_funding_ms") else None,
        )
        for r in rows
    ]
    if tuples:
        with connect(db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO predicted_fundings VALUES (?,?,?,?,?,?,?)", tuples)
    return len(tuples)


def load_predicted_fundings(
    coin: str, *, start_ms: Optional[int] = None, db_path: str = DEFAULT_MARKET_DB_PATH
) -> pd.DataFrame:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT venue, ts_ms, rate_raw, interval_hours, rate_hourly, next_funding_ms FROM predicted_fundings "
            "WHERE coin=? AND ts_ms>=? ORDER BY ts_ms, venue", (canonical_coin_key(coin), int(start_ms or 0)),
        ).fetchall()
    cols = ["venue", "ts_ms", "rate_raw", "interval_hours", "rate_hourly", "next_funding_ms"]
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def insert_book_snapshots(rows: Iterable[Mapping[str, Any]], *, db_path: str = DEFAULT_MARKET_DB_PATH) -> int:
    def opt(v: Any) -> Optional[float]:
        return float(v) if v is not None else None

    tuples = [
        (
            canonical_coin_key(str(r["coin"])), int(r["ts_ms"]), opt(r.get("mid_px")), opt(r.get("spread_bps")),
            float(r["bid_depth_usd"]), float(r["ask_depth_usd"]), opt(r.get("imbalance")),
            float(r["target_notional_usd"]), opt(r.get("buy_slippage_bps")), opt(r.get("sell_slippage_bps")),
        )
        for r in rows
    ]
    if tuples:
        with connect(db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO book_snapshots VALUES (?,?,?,?,?,?,?,?,?,?)", tuples)
    return len(tuples)


def load_book_snapshots(
    coin: str, *, start_ms: Optional[int] = None, db_path: str = DEFAULT_MARKET_DB_PATH
) -> pd.DataFrame:
    cols = [
        "ts_ms", "mid_px", "spread_bps", "bid_depth_usd", "ask_depth_usd", "imbalance", "target_notional_usd",
        "buy_slippage_bps", "sell_slippage_bps",
    ]
    with connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT {', '.join(cols)} FROM book_snapshots WHERE coin=? AND ts_ms>=? ORDER BY ts_ms",
            (canonical_coin_key(coin), int(start_ms or 0)),
        ).fetchall()
    return pd.DataFrame([dict(r) for r in rows], columns=cols)


def insert_l2_depth_snapshots(
    rows: Iterable[Mapping[str, Any]], *, db_path: str = DEFAULT_MARKET_DB_PATH
) -> int:
    """Persist compact multi-band L2 depth + top resting wall summaries to `l2_depth_snapshots`."""
    def _opt_f(v: Any) -> Optional[float]:
        return float(v) if v is not None else None

    def _opt_i(v: Any) -> Optional[int]:
        return int(v) if v is not None else None

    tuples = []
    for r in rows:
        walls = r.get("top_walls")
        walls_json = (
            str(r["top_walls_json"])
            if r.get("top_walls_json") is not None
            else json.dumps(walls if walls is not None else [], default=str)
        )
        tuples.append(
            (
                canonical_coin_key(str(r["coin"])),
                int(r["ts_ms"]),
                _opt_f(r.get("mid_px")),
                _opt_f(r.get("spread_bps")),
                _opt_f(r.get("bid_05_usd")),
                _opt_f(r.get("ask_05_usd")),
                _opt_f(r.get("imb_05")),
                _opt_i(r.get("n_bid_05")),
                _opt_i(r.get("n_ask_05")),
                _opt_f(r.get("bid_20_usd")),
                _opt_f(r.get("ask_20_usd")),
                _opt_f(r.get("imb_20")),
                _opt_i(r.get("n_bid_20")),
                _opt_i(r.get("n_ask_20")),
                _opt_f(r.get("bid_50_usd")),
                _opt_f(r.get("ask_50_usd")),
                _opt_f(r.get("imb_50")),
                _opt_i(r.get("n_bid_50")),
                _opt_i(r.get("n_ask_50")),
                walls_json,
            )
        )
    if tuples:
        with connect(db_path) as conn:
            conn.executemany(
                "INSERT OR REPLACE INTO l2_depth_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                tuples,
            )
    return len(tuples)


def load_l2_depth_snapshots(
    coin: str,
    *,
    start_ms: Optional[int] = None,
    limit: int = 20,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return recent multi-band L2 depth snapshots for `coin` (newest first, with parsed `top_walls`)."""
    lim = max(1, int(limit))
    with connect(db_path) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM l2_depth_snapshots
                WHERE coin = ? AND ts_ms >= ?
                ORDER BY ts_ms DESC
                LIMIT ?
                """,
                (canonical_coin_key(coin), int(start_ms or 0), lim),
            ).fetchall()
        ]
    for r in rows:
        raw_w = r.pop("top_walls_json", None)
        try:
            parsed = json.loads(raw_w) if raw_w else []
            r["top_walls"] = parsed if isinstance(parsed, list) else []
        except ValueError:
            r["top_walls"] = []
    return rows


# ── Walk-Forward Validation Scoreboard ────────────────────────────────────

VALID_VALIDATION_STATUSES: frozenset[str] = frozenset(
    {"VALIDATED", "LEAD", "SPECULATIVE", "DEAD", "FAILED"}
)


def insert_liq_map_snapshot(
    coin: str, ts_ms: int, payload: Mapping[str, Any], *, db_path: str = DEFAULT_MARKET_DB_PATH
) -> bool:
    """Store the first Levels snapshot of a coin's UTC day (docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md).

    Returns True when stored, False when that day already has one.
    """
    day = int(ts_ms) // 86_400_000
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO liq_map_snapshots (coin, day, ts_ms, payload_json) VALUES (?,?,?,?)",
            (canonical_coin_key(coin), day, int(ts_ms), json.dumps(payload, default=float)),
        )
        return bool(cur.rowcount)


def insert_liq_map_intraday(
    coin: str, *, sweep_ms: int, ts_ms: int, payload: Mapping[str, Any], db_path: str = DEFAULT_MARKET_DB_PATH
) -> bool:
    """Store the first view of each Hyperliquid map read (every read, not only the day's first) for a later intraday
    forward study. Separate from `liq_map_snapshots`, which the locked forward study reads."""
    with connect(db_path) as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO liq_map_intraday (coin, sweep_ms, ts_ms, payload_json) VALUES (?,?,?,?)",
            (canonical_coin_key(coin), int(sweep_ms), int(ts_ms), json.dumps(payload, default=float)),
        )
        return bool(cur.rowcount)


def liq_map_intraday_count(*, db_path: str = DEFAULT_MARKET_DB_PATH) -> int:
    with connect(db_path) as conn:
        return int(conn.execute("SELECT COUNT(*) FROM liq_map_intraday").fetchone()[0])


def liq_map_snapshot_counts(*, db_path: str = DEFAULT_MARKET_DB_PATH) -> Dict[str, int]:
    """Counts only, never outcomes: snapshots, coins, UTC weeks and liquidation clusters stored so far."""
    with connect(db_path) as conn:
        rows = conn.execute("SELECT coin, day, payload_json FROM liq_map_snapshots").fetchall()
    clusters = 0
    for _, _, blob in rows:
        try:
            clusters += len(json.loads(blob).get("clusters") or [])
        except (ValueError, AttributeError):
            continue
    return {
        "snapshots": len(rows),
        "coins": len({r[0] for r in rows}),
        "weeks": len({(int(r[1]) + 3) // 7 for r in rows}),
        "clusters": clusters,
    }


def record_validation_result(
    strategy_id: str,
    *,
    universe_size: int,
    horizon: str,
    oos_windows: int,
    oos_passing: int,
    status: str,
    net_sharpe: Optional[float] = None,
    gross_sharpe: Optional[float] = None,
    max_drawdown_pct: Optional[float] = None,
    win_rate: Optional[float] = None,
    avg_net_bps: Optional[float] = None,
    notes: str = "",
    details: Optional[Dict[str, Any]] = None,
    run_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Persist one walk-forward validation run to `validation_scoreboard`."""
    status_norm = str(status).upper().strip()
    if status_norm not in VALID_VALIDATION_STATUSES:
        raise ValueError(
            f"Invalid validation status {status!r}; expected one of {sorted(VALID_VALIDATION_STATUSES)}"
        )
    ts = int(run_ts if run_ts is not None else time.time())
    details_blob = json.dumps(details or {}, default=str)
    with connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO validation_scoreboard(
                strategy_id, run_ts, universe_size, horizon, oos_windows, oos_passing,
                net_sharpe, gross_sharpe, max_drawdown_pct, win_rate, avg_net_bps,
                status, notes, details_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(strategy_id, run_ts) DO UPDATE SET
                universe_size = excluded.universe_size,
                horizon = excluded.horizon,
                oos_windows = excluded.oos_windows,
                oos_passing = excluded.oos_passing,
                net_sharpe = excluded.net_sharpe,
                gross_sharpe = excluded.gross_sharpe,
                max_drawdown_pct = excluded.max_drawdown_pct,
                win_rate = excluded.win_rate,
                avg_net_bps = excluded.avg_net_bps,
                status = excluded.status,
                notes = excluded.notes,
                details_json = excluded.details_json
            """,
            (
                str(strategy_id),
                ts,
                int(universe_size),
                str(horizon),
                int(oos_windows),
                int(oos_passing),
                float(net_sharpe) if net_sharpe is not None else None,
                float(gross_sharpe) if gross_sharpe is not None else None,
                float(max_drawdown_pct) if max_drawdown_pct is not None else None,
                float(win_rate) if win_rate is not None else None,
                float(avg_net_bps) if avg_net_bps is not None else None,
                str(status_norm),
                str(notes),
                details_blob,
            ),
        )
    return ts


def latest_validation_scoreboard(
    *,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> List[Dict[str, Any]]:
    """Return the latest recorded validation run for each strategy_id."""
    sql = """
    SELECT v.*
    FROM validation_scoreboard v
    INNER JOIN (
        SELECT strategy_id, MAX(run_ts) AS max_ts
        FROM validation_scoreboard
        GROUP BY strategy_id
    ) latest
      ON v.strategy_id = latest.strategy_id AND v.run_ts = latest.max_ts
    ORDER BY v.strategy_id ASC
    """
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute(sql).fetchall()]
    for r in rows:
        raw_details = r.pop("details_json", None)
        try:
            r["details"] = json.loads(raw_details) if raw_details else {}
        except ValueError:
            r["details"] = {}
    return rows


def load_validation_history(
    strategy_id: str,
    *,
    limit: int = 20,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> List[Dict[str, Any]]:
    with connect(db_path) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                """
                SELECT * FROM validation_scoreboard
                WHERE strategy_id = ?
                ORDER BY run_ts DESC
                LIMIT ?
                """,
                (str(strategy_id), max(1, int(limit))),
            ).fetchall()
        ]
    for r in rows:
        raw_details = r.pop("details_json", None)
        try:
            r["details"] = json.loads(raw_details) if raw_details else {}
        except ValueError:
            r["details"] = {}
    return rows


def list_tables(db_path: str = DEFAULT_MARKET_DB_PATH) -> Sequence[str]:
    """Return sorted table names present in the SQLite database."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name ASC"
        ).fetchall()
    return [str(r["name"]) for r in rows]
