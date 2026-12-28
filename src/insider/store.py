"""Persistent SQLite store for SEC Form 4 insider transactions & rollups (`data/insider_store.db`).

Zero-network reads for web/TUI/card/screener screens; refreshes run explicitly via
`opt alpha insiders --refresh`, `opt refresh`, or the scheduled evening job.
Evidence label: WATCHLIST (descriptive Form 4 overlay until preregistered backtest completes).
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from contextlib import closing
from typing import Any, Callable, Dict, List, Optional, Sequence

from src.paths import repo_path

DEFAULT_INSIDER_DB = "data/insider_store.db"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS form4_tx (
    ticker TEXT NOT NULL,
    accession TEXT NOT NULL,
    tx_idx INTEGER NOT NULL,
    filed_date TEXT NOT NULL,
    tx_date TEXT NOT NULL,
    owner TEXT NOT NULL,
    role_tier TEXT NOT NULL,
    officer_title TEXT,
    is_officer INTEGER NOT NULL DEFAULT 0,
    is_director INTEGER NOT NULL DEFAULT 0,
    is_10b5_1 INTEGER NOT NULL DEFAULT 0,
    code TEXT NOT NULL,
    shares REAL NOT NULL DEFAULT 0,
    price REAL NOT NULL DEFAULT 0,
    value REAL NOT NULL DEFAULT 0,
    shares_post REAL,
    stake_increase_pct REAL,
    PRIMARY KEY (ticker, accession, tx_idx)
);
CREATE INDEX IF NOT EXISTS idx_form4_ticker_date ON form4_tx (ticker, tx_date DESC);

CREATE TABLE IF NOT EXISTS insider_rollup (
    ticker TEXT PRIMARY KEY,
    as_of TEXT NOT NULL,
    latest_tx_date TEXT,
    latest_filed_date TEXT,
    label TEXT NOT NULL,
    conviction_tier TEXT NOT NULL,
    score REAL NOT NULL,
    n_buyers INTEGER NOT NULL,
    n_opportunistic_buyers INTEGER NOT NULL,
    n_10b5_1_excluded INTEGER NOT NULL DEFAULT 0,
    buy_value REAL NOT NULL DEFAULT 0,
    sell_value REAL NOT NULL DEFAULT 0,
    has_c_suite INTEGER NOT NULL DEFAULT 0,
    top_roles_json TEXT NOT NULL DEFAULT '[]',
    median_stake_increase_pct REAL,
    exercise_hold_buyers INTEGER NOT NULL DEFAULT 0,
    dist_52w_high_pct REAL,
    summary_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_insider_rollup_score ON insider_rollup (score DESC, buy_value DESC);

CREATE TABLE IF NOT EXISTS fetch_receipts (
    ticker TEXT PRIMARY KEY,
    fetched_at TEXT NOT NULL,
    cik INTEGER,
    filings_checked INTEGER NOT NULL DEFAULT 0,
    tx_saved INTEGER NOT NULL DEFAULT 0,
    error TEXT NOT NULL DEFAULT ''
);
"""


def ensure_insider_db(db_path: str = DEFAULT_INSIDER_DB) -> str:
    full = repo_path(db_path)
    os.makedirs(os.path.dirname(full) or ".", exist_ok=True)
    with closing(sqlite3.connect(full)) as con:
        con.executescript(_SCHEMA)
        con.commit()
    return full


def _dist_52w_high_from_ohlcv(ticker: str, ohlcv_db: str = "data/equity_ohlcv.db") -> Optional[float]:
    full = repo_path(ohlcv_db)
    if not os.path.exists(full):
        return None
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            rows = con.execute(
                "SELECT close, high FROM ohlcv WHERE ticker = ? ORDER BY date DESC LIMIT 252",
                (ticker.upper(),),
            ).fetchall()
        closes = [float(r[0]) for r in rows if r[0] is not None and float(r[0]) > 0]
        highs = [float(r[1] if r[1] is not None and float(r[1]) > 0 else r[0]) for r in rows if r[0] is not None and float(r[0]) > 0]
        if len(closes) < 20 or not highs:
            return None
        latest = closes[0]
        hi = max(highs)
        if hi <= 0:
            return None
        return round((latest / hi - 1.0) * 100.0, 1)
    except sqlite3.Error:
        return None


def save_ticker_form4(
    ticker: str,
    txs: Sequence[Dict[str, Any]],
    summary: Dict[str, Any],
    *,
    as_of: Optional[str] = None,
    cik: Optional[int] = None,
    filings_checked: int = 0,
    error: str = "",
    db_path: str = DEFAULT_INSIDER_DB,
) -> int:
    """Persist parsed Form 4 rows, computed rollup, and fetch receipt for one ticker."""
    sym = ticker.upper().strip()
    today_iso = (as_of or dt.date.today().isoformat())[:10]
    fetched_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    full = ensure_insider_db(db_path)
    saved = 0
    with closing(sqlite3.connect(full)) as con:
        for idx, t in enumerate(txs):
            acc = str(t.get("accession") or f"f4:{t.get('filed_date') or today_iso}:{t.get('date') or ''}")
            raw_idx = t.get("tx_idx")
            tx_idx_val = int(raw_idx) if raw_idx is not None else idx
            con.execute(
                "INSERT OR REPLACE INTO form4_tx "
                "(ticker, accession, tx_idx, filed_date, tx_date, owner, role_tier, officer_title, "
                " is_officer, is_director, is_10b5_1, code, shares, price, value, shares_post, stake_increase_pct) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    sym,
                    acc,
                    tx_idx_val,
                    str(t.get("filed_date") or "")[:10],
                    str(t.get("date") or "")[:10],
                    str(t.get("owner") or ""),
                    str(t.get("role_tier") or "OTHER"),
                    str(t.get("officer_title") or ""),
                    1 if t.get("is_officer") else 0,
                    1 if t.get("is_director") else 0,
                    1 if t.get("is_10b5_1") else 0,
                    str(t.get("code") or ""),
                    float(t.get("shares") or 0.0),
                    float(t.get("price") or 0.0),
                    float(t.get("value") or 0.0),
                    t.get("shares_post"),
                    t.get("stake_increase_pct"),
                ),
            )
            saved += 1

        con.execute(
            "INSERT OR REPLACE INTO insider_rollup "
            "(ticker, as_of, latest_tx_date, latest_filed_date, label, conviction_tier, score, "
            " n_buyers, n_opportunistic_buyers, n_10b5_1_excluded, buy_value, sell_value, "
            " has_c_suite, top_roles_json, median_stake_increase_pct, exercise_hold_buyers, "
            " dist_52w_high_pct, summary_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                sym,
                today_iso,
                summary.get("latest_tx_date"),
                summary.get("latest_filed_date"),
                str(summary.get("label") or "NONE"),
                str(summary.get("conviction_tier") or "NONE"),
                float(summary.get("score") or 0.0),
                int(summary.get("n_buyers") or 0),
                int(summary.get("n_opportunistic_buyers") or summary.get("n_buyers") or 0),
                int(summary.get("n_10b5_1_excluded") or 0),
                float(summary.get("buy_value") or 0.0),
                float(summary.get("sell_value") or 0.0),
                1 if summary.get("has_c_suite") else 0,
                json.dumps(list(summary.get("top_roles") or [])),
                summary.get("median_stake_increase_pct"),
                int(summary.get("exercise_hold_buyers") or 0),
                summary.get("dist_52w_high_pct"),
                json.dumps(summary),
            ),
        )
        con.execute(
            "INSERT OR REPLACE INTO fetch_receipts "
            "(ticker, fetched_at, cik, filings_checked, tx_saved, error) "
            "VALUES (?, ?, ?, ?, ?, ?)",
            (sym, fetched_at, cik, int(filings_checked), saved, str(error or "")[:200]),
        )
        con.commit()
    return saved


def _row_to_rollup(row: sqlite3.Row) -> Dict[str, Any]:
    try:
        base = json.loads(row["summary_json"]) if row["summary_json"] else {}
    except (ValueError, TypeError):
        base = {}
    if not isinstance(base, dict):
        base = {}
    base.update({
        "ticker": str(row["ticker"]),
        "as_of": str(row["as_of"]),
        "latest_tx_date": row["latest_tx_date"],
        "latest_filed_date": row["latest_filed_date"],
        "label": str(row["label"]),
        "conviction_tier": str(row["conviction_tier"]),
        "score": float(row["score"]),
        "n_buyers": int(row["n_buyers"]),
        "n_opportunistic_buyers": int(row["n_opportunistic_buyers"]),
        "n_10b5_1_excluded": int(row["n_10b5_1_excluded"]),
        "buy_value": float(row["buy_value"]),
        "sell_value": float(row["sell_value"]),
        "has_c_suite": bool(row["has_c_suite"]),
        "top_roles": json.loads(row["top_roles_json"]) if row["top_roles_json"] else [],
        "median_stake_increase_pct": row["median_stake_increase_pct"],
        "exercise_hold_buyers": int(row["exercise_hold_buyers"]),
        "dist_52w_high_pct": row["dist_52w_high_pct"],
    })
    return base


def load_ticker_insider(
    ticker: str,
    *,
    db_path: str = DEFAULT_INSIDER_DB,
    max_age_days: int = 60,
    today: Optional[dt.date] = None,
) -> Optional[Dict[str, Any]]:
    """Zero-network lookup of one ticker's insider rollup."""
    full = repo_path(db_path)
    if not os.path.exists(full):
        return None
    sym = ticker.upper().strip()
    ref = today or dt.date.today()
    cutoff = (ref - dt.timedelta(days=max(1, int(max_age_days)))).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            con.row_factory = sqlite3.Row
            row = con.execute(
                "SELECT * FROM insider_rollup WHERE ticker = ? AND as_of >= ?",
                (sym, cutoff),
            ).fetchone()
        return _row_to_rollup(row) if row is not None else None
    except sqlite3.Error:
        return None


def load_insider_rollups(
    *,
    db_path: str = DEFAULT_INSIDER_DB,
    min_score: float = 0.0,
    max_age_days: int = 60,
    limit: int = 50,
    today: Optional[dt.date] = None,
) -> List[Dict[str, Any]]:
    """Zero-network ranked list of cached insider rollups."""
    full = repo_path(db_path)
    if not os.path.exists(full):
        return []
    ref = today or dt.date.today()
    cutoff = (ref - dt.timedelta(days=max(1, int(max_age_days)))).isoformat()
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(
                "SELECT * FROM insider_rollup "
                "WHERE as_of >= ? AND score >= ? "
                "ORDER BY score DESC, n_opportunistic_buyers DESC, buy_value DESC, ticker ASC "
                "LIMIT ?",
                (cutoff, float(min_score), int(limit)),
            ).fetchall()
        return [_row_to_rollup(r) for r in rows]
    except sqlite3.Error:
        return []


def latest_insider_fetch_date(db_path: str = DEFAULT_INSIDER_DB) -> Optional[str]:
    """Newest fetch date in `insider_store.db` (or None if never populated)."""
    full = repo_path(db_path)
    if not os.path.exists(full):
        return None
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            row = con.execute("SELECT MAX(as_of) FROM insider_rollup").fetchone()
        return str(row[0])[:10] if row and row[0] else None
    except sqlite3.Error:
        return None


def refresh_insider_store(
    symbols: Sequence[str],
    *,
    db_path: str = DEFAULT_INSIDER_DB,
    window_days: int = 90,
    max_filings: int = 20,
    ohlcv_db: str = "data/equity_ohlcv.db",
    today: Optional[str] = None,
    progress_cb: Optional[Callable[[str, int, int], None]] = None,
) -> Dict[str, Any]:
    """Fetch SEC EDGAR Form 4s for `symbols`, compute upgraded scores, and persist to SQLite."""
    from src.insider import edgar
    from src.insider.parse import parse_form4
    from src.insider.signal import cluster_score

    uniq = [s.upper().strip() for s in dict.fromkeys(symbols) if s and s.strip()]
    today_iso = (today or dt.date.today().isoformat())[:10]
    ensure_insider_db(db_path)

    checked = 0
    saved_tx = 0
    clusters = 0
    notable = 0
    skipped_no_cik = 0
    errors: List[str] = []

    for i, sym in enumerate(uniq, 1):
        if progress_cb is not None:
            progress_cb(sym, i, len(uniq))
        try:
            cik = edgar.cik_for(sym)
            if not cik:
                skipped_no_cik += 1
                continue
            filings = edgar.recent_form4(cik, max_filings=max_filings, since_days=window_days + 35)
            txs: List[Dict[str, Any]] = []
            for filing in filings:
                xml = edgar.fetch_form4_xml(cik, filing["accession"], filing["document"])
                if not xml:
                    continue
                parsed = parse_form4(xml, filed_date=str(filing.get("filed") or ""))
                for k, row in enumerate(parsed):
                    row["accession"] = str(filing.get("accession") or "")
                    row["tx_idx"] = k
                    txs.append(row)
            dist_hi = _dist_52w_high_from_ohlcv(sym, ohlcv_db=ohlcv_db)
            summary = cluster_score(txs, today=today_iso, window_days=window_days, dist_52w_high_pct=dist_hi)
            saved_tx += save_ticker_form4(
                sym, txs, summary,
                as_of=today_iso, cik=cik, filings_checked=len(filings), db_path=db_path,
            )
            checked += 1
            if summary["label"] == "CLUSTER BUY":
                clusters += 1
            elif summary["label"] == "NOTABLE BUY":
                notable += 1
        except Exception as exc:
            errors.append(f"{sym}: {exc}")

    return {
        "checked": checked,
        "saved_tx": saved_tx,
        "clusters": clusters,
        "notable": notable,
        "skipped_no_cik": skipped_no_cik,
        "errors": errors,
        "as_of": today_iso,
    }


__all__ = [
    "DEFAULT_INSIDER_DB",
    "ensure_insider_db",
    "latest_insider_fetch_date",
    "load_insider_rollups",
    "load_ticker_insider",
    "refresh_insider_store",
    "save_ticker_form4",
]
