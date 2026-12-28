"""Daily option-chain snapshots — the free historical dataset that compounds.

Real per-contract option history is the single biggest data gap for honest
backtesting (the lottery study had to model premiums with an IV proxy; paid
feeds run $29-90/mo). This module takes the other path: archive the *current*
chain once per trading day from the free CBOE feed, and in a few months the
backtests have real bid/ask/IV/Greeks history for the symbols we actually
trade — cost: $0 and patience.

Storage: ``data/chain_archive.db`` table ``chain_snapshots``, one row per
contract per day, filtered to tradeable territory (DTE ≤ max, moneyness within
a band) to keep growth sane (~10-15k rows/day for ~15 liquid symbols ≈
a few MB/month). Contracts that drop out of that selection are quoted again in
``chain_followups`` until they expire (``archive_followups``). Runs inside startup maintenance (parent only), throttled to
once per weekday afternoon — same self-healing model as the other jobs.

Config (config.json → data_archive): enabled, symbols, max_dte, moneyness_band.
"""
from __future__ import annotations

import math
import os
import sqlite3
from contextlib import closing
from datetime import datetime, time, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence
from src.paths import repo_path

DEFAULT_DB = repo_path(os.path.join("data", "chain_archive.db"))
FOLLOW_DAYS = 10     # calendar days a contract may go unquoted and still be picked up again
CLOSED_FROM = time(16, 15)      # New York time; options on broad ETFs trade until 16:15

_SCHEMA = """
CREATE TABLE IF NOT EXISTS chain_snapshots (
    symbol TEXT NOT NULL,
    snap_date TEXT NOT NULL,
    contract TEXT NOT NULL,
    type TEXT, strike REAL, expiration TEXT,
    bid REAL, ask REAL, bid_size REAL, ask_size REAL,
    iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL, rho REAL,
    open_interest REAL, volume REAL,
    last_trade_time TEXT, spot REAL, snapshot_ts TEXT, source TEXT,
    PRIMARY KEY (contract, snap_date)
);
CREATE INDEX IF NOT EXISTS idx_snap_symbol_date
    ON chain_snapshots (symbol, snap_date);
-- Later quotes of contracts that left the nightly selection (see archive_followups). Same columns, separate table:
-- studies choose expirations from chain_snapshots, so nothing may be added there.
CREATE TABLE IF NOT EXISTS chain_followups (
    symbol TEXT NOT NULL,
    snap_date TEXT NOT NULL,
    contract TEXT NOT NULL,
    type TEXT, strike REAL, expiration TEXT,
    bid REAL, ask REAL, bid_size REAL, ask_size REAL,
    iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL, rho REAL,
    open_interest REAL, volume REAL,
    last_trade_time TEXT, spot REAL, snapshot_ts TEXT, source TEXT,
    PRIMARY KEY (contract, snap_date)
);
CREATE INDEX IF NOT EXISTS idx_followup_symbol_date
    ON chain_followups (symbol, snap_date);
CREATE TABLE IF NOT EXISTS archive_attempts (
    snap_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    status TEXT NOT NULL,       -- archived | no_rows | error | feed_down
    detail TEXT,
    attempts INTEGER NOT NULL DEFAULT 1,
    attempted_at TEXT NOT NULL,
    PRIMARY KEY (snap_date, symbol)
);
CREATE TABLE IF NOT EXISTS archive_earnings (
    symbol TEXT NOT NULL, snap_date TEXT NOT NULL, event_date TEXT NOT NULL,
    observed_at TEXT NOT NULL, source TEXT NOT NULL,
    PRIMARY KEY (symbol, snap_date)
);
CREATE TABLE IF NOT EXISTS archive_quote_times (
    contract TEXT NOT NULL, snap_date TEXT NOT NULL, quote_at TEXT, fetched_at TEXT NOT NULL,
    PRIMARY KEY (contract, snap_date)
);
CREATE TABLE IF NOT EXISTS archive_runs (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, started_at TEXT NOT NULL,
    finished_at TEXT, status TEXT NOT NULL, requested INTEGER,
    covered INTEGER, rows_written INTEGER, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_archive_run_session ON archive_runs (session, id);
CREATE TABLE IF NOT EXISTS research_runs (
    id INTEGER PRIMARY KEY, session TEXT NOT NULL, started_at TEXT NOT NULL,
    finished_at TEXT, status TEXT NOT NULL, price_failures INTEGER,
    selector_state TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_research_run_session ON research_runs (session, id);
"""

_COLUMNS = ["symbol", "snap_date", "contract", "type", "strike", "expiration",
            "bid", "ask", "bid_size", "ask_size", "iv", "delta", "gamma",
            "theta", "vega", "rho", "open_interest", "volume",
            "last_trade_time", "spot", "snapshot_ts", "source"]


def quotes_closed_at(day: str) -> str:
    """The UTC moment from which quotes fetched for `day` are its closing quotes."""
    closed = datetime.combine(datetime.strptime(day, "%Y-%m-%d").date(), CLOSED_FROM, ZoneInfo("America/New_York"))
    return closed.astimezone(timezone.utc).isoformat(timespec="seconds")


def daytime_symbols(conn: sqlite3.Connection, day: str) -> set[str]:
    """Symbols whose stored quotes for `day` were fetched while the market was still open.

    "Update options data" stores quotes during the day so the screens can use them. A study may not read them as that
    day's close, and the evening run replaces them. Quotes stored without a time (before 2026-11-29) are not counted.
    """
    have = {n for n, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    if not {"chain_snapshots", "archive_quote_times"} <= have:
        return set()
    return {str(s) for s, in conn.execute(
        "SELECT s.symbol FROM chain_snapshots s JOIN archive_quote_times t ON t.contract=s.contract AND t.snap_date=s.snap_date "
        "WHERE s.snap_date=? GROUP BY s.symbol HAVING MIN(t.fetched_at) < ?", (day, quotes_closed_at(day)))}


def drop_daytime_quotes(conn: sqlite3.Connection, day: str, symbol: str) -> None:
    """Make room for the closing quotes of `symbol`. The caller commits both steps together."""
    conn.execute("DELETE FROM archive_quote_times WHERE snap_date=? AND contract IN "
                 "(SELECT contract FROM chain_snapshots WHERE symbol=? AND snap_date=?)", (day, symbol, day))
    conn.execute("DELETE FROM chain_snapshots WHERE symbol=? AND snap_date=?", (symbol, day))


def _record_attempt(conn: sqlite3.Connection, snap_date: str, symbol: str,
                    status: str, detail: Optional[str] = None) -> None:
    """Keep the last outcome of each symbol's archive attempt for the day.

    Without it a missing snapshot cannot say whether the provider failed,
    the symbol returned no usable rows, or the run never reached it.
    An archived symbol is never downgraded by a later failed retry."""
    conn.execute(
        "INSERT INTO archive_attempts (snap_date, symbol, status, detail, attempts, attempted_at) "
        "VALUES (?, ?, ?, ?, 1, ?) ON CONFLICT(snap_date, symbol) DO UPDATE SET "
        "attempts = attempts + 1, attempted_at = excluded.attempted_at, "
        "status = CASE WHEN archive_attempts.status = 'archived' THEN 'archived' ELSE excluded.status END, "
        "detail = CASE WHEN archive_attempts.status = 'archived' THEN archive_attempts.detail ELSE excluded.detail END",
        (snap_date, symbol, status, detail, datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")))


def ensure_db(db_path: str = DEFAULT_DB) -> None:
    os.makedirs(os.path.dirname(db_path) or ".", exist_ok=True)
    conn = sqlite3.connect(db_path)
    try:
        conn.executescript(_SCHEMA)
        conn.commit()
    finally:
        conn.close()


def _parse_run_ts(ts: Optional[str]) -> Optional[datetime]:
    if not ts:
        return None
    try:
        parsed = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ZoneInfo("America/New_York")).astimezone(timezone.utc)
    return parsed.astimezone(timezone.utc)


def reap_stale_runs(
    db_path: str = DEFAULT_DB,
    *,
    now: Optional[datetime] = None,
    max_age_minutes: int = 60,
    tables: Sequence[str] = ("research_runs", "archive_runs"),
) -> Dict[str, int]:
    """Mark abandoned ``status='running'`` rows as ``interrupted``.

    When Task Scheduler kills a job at its ExecutionTimeLimit or Windows closes a console window,
    the receipt row stays ``status='running'`` with ``finished_at IS NULL`` forever. Reaping rows
    older than ``max_age_minutes`` (or from an earlier Eastern session) makes the interruption
    explicit in both SQLite and ``capture_health``.
    """
    allowed = {"research_runs", "archive_runs"}
    target_tables = [t for t in tables if t in allowed]
    counts: Dict[str, int] = {t: 0 for t in target_tables}
    full = repo_path(db_path)
    if not os.path.exists(full):
        return counts
    et = ZoneInfo("America/New_York")
    cur_raw = now or datetime.now(timezone.utc)
    cur_utc = cur_raw.replace(tzinfo=et).astimezone(timezone.utc) if cur_raw.tzinfo is None else cur_raw.astimezone(timezone.utc)
    cur_session = cur_utc.astimezone(et).date().isoformat()
    finished_iso = cur_utc.isoformat()
    max_age_s = max(1, int(max_age_minutes)) * 60
    with closing(sqlite3.connect(full)) as conn, conn:
        existing = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in target_tables:
            if table not in existing:
                continue
            rows = conn.execute(
                f"SELECT id, session, started_at, detail FROM {table} "
                "WHERE status = 'running' AND finished_at IS NULL"
            ).fetchall()
            for run_id, session, started_at, detail in rows:
                st_utc = _parse_run_ts(started_at)
                prior_session = bool(session and str(session) < cur_session)
                too_old = st_utc is not None and (cur_utc - st_utc).total_seconds() >= max_age_s
                if not (prior_session or too_old):
                    continue
                age_note = (
                    f"reaped stale running job from {session}"
                    if prior_session and not too_old
                    else f"reaped stale running job (>{max_age_minutes}m without finish)"
                )
                merged_detail = f"{detail}; {age_note}" if detail else age_note
                conn.execute(
                    f"UPDATE {table} SET status='interrupted', finished_at=?, detail=? WHERE id=?",
                    (finished_iso, merged_detail, run_id),
                )
                counts[table] += 1
    return counts


def filter_rows(rows: List[Dict[str, Any]], today: str,
                max_dte: int = 120, moneyness_band: float = 0.15,
                min_open_interest: float = 1) -> List[Dict[str, Any]]:
    """Keep contracts a swing trader could actually touch: 0 < DTE ≤ max_dte,
    strike within ±moneyness_band of spot, and some open interest (zero-OI far
    wings are junk and triple the storage). Pure.

    ±15% covers every realistic swing strike at these DTEs — even a 2.5σ
    lottery wing at 14d/20%vol sits ~12% OTM."""
    t0 = datetime.strptime(today, "%Y-%m-%d")
    kept = []
    for r in rows:
        try:
            dte = (datetime.strptime(str(r["expiration"])[:10], "%Y-%m-%d") - t0).days
            spot, strike = float(r.get("spot") or 0), float(r.get("strike") or 0)
        except (KeyError, TypeError, ValueError):
            continue
        if dte <= 0 or dte > max_dte:
            continue
        if spot <= 0 or strike <= 0 or abs(strike / spot - 1.0) > moneyness_band:
            continue
        if float(r.get("open_interest") or 0) < min_open_interest:
            continue
        kept.append(r)
    return kept


def symbols_for_run(config: Dict[str, Any],
                    extra: Optional[Sequence[str]] = None) -> List[str]:
    """Symbols to archive on this run: the configured basket plus *extra*.

    The configured list is a fixed set of liquid names chosen for backtest
    coverage. The squeeze cohort changes every FINRA cycle and cannot be
    enumerated in advance, so it is passed in per run rather than written to
    config. Configured symbols keep their order and win on collision, so
    turning the sleeve on can never quietly reorder or drop the standing basket.
    """
    out: List[str] = []
    seen = set()
    configured = (config.get("data_archive") or {}).get("symbols") or []
    for group in (configured, extra or []):
        for raw in group:
            sym = str(raw or "").strip().upper()
            if sym and sym not in seen:
                seen.add(sym)
                out.append(sym)
    return out


def study_expirations(today: str, *, db_path: Optional[str] = None) -> Dict[str, List[str]]:
    """Expirations the selector study still holds, by symbol, so the archive keeps quoting them.

    The yfinance fallback keeps six expirations nearest to fixed DTE targets, and that choice rotates. On
    2026-11-25 the study entered bull puts expiring 2026-12-24; the expiration rotated out the next session and
    the legs were never quoted again (12 marks `missing_leg`, including the 21-DTE exit on 2026-12-03).
    Read-only; an absent or unreadable study gives nothing.
    """
    path = db_path or os.environ.get("OPTIONS_SELECTOR_STUDY_DB") or repo_path(os.path.join("data", "selector_study.db"))
    if not os.path.isfile(path):
        return {}
    held: Dict[str, List[str]] = {}
    try:
        with closing(sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            for sym, exp in conn.execute("SELECT DISTINCT symbol, expiration FROM entries WHERE expiration > ? "
                                         "ORDER BY symbol, expiration", (today,)):
                held.setdefault(str(sym).upper(), []).append(str(exp)[:10])
    except sqlite3.Error:
        return {}
    return held


def _number(v: Any) -> Optional[float]:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _yfinance_row(sym: str, exp: str, dte: int, opt_type: str, rec: Dict[str, Any], spot: float, r_rate: float,
                  snap_ts: str) -> Dict[str, Any]:
    """One Yahoo contract as a `chain_snapshots` row, with Greeks from its own two-sided quote when there is one."""
    from src.data_quality import implied_vol_from_price
    from src.structure.chain_data import cached_dividend_yield
    from src.utils import bs_delta, bs_gamma, bs_theta, bs_vega

    T = max(dte, 1) / 365.0
    strike = float(rec["strike"])
    bid, ask = _number(rec.get("bid")), _number(rec.get("ask"))
    q_yield = cached_dividend_yield(sym)
    iv = None
    if bid is not None and ask is not None and bid > 0 and ask >= bid:
        iv = implied_vol_from_price(opt_type, spot, strike, T, r_rate, 0.5 * (bid + ask), q_yield)
    if iv is None:
        raw_iv = _number(rec.get("impliedVolatility"))
        if raw_iv is not None and 0.02 <= raw_iv <= 4.0:
            iv = raw_iv
    delta = gamma = theta = vega = None
    if iv is not None and 0.02 <= iv <= 4.0:
        try:
            delta = float(bs_delta(opt_type, spot, strike, T, r_rate, iv, q_yield))
            gamma = float(bs_gamma(spot, strike, T, r_rate, iv, q_yield))
            theta = float(bs_theta(opt_type, spot, strike, T, r_rate, iv, q_yield))
            vega = float(bs_vega(spot, strike, T, r_rate, iv, q_yield))
        except Exception:
            pass
    contract = str(rec.get("contractSymbol")
                   or f"{sym}{exp.replace('-', '')[2:]}{opt_type[0].upper()}{int(round(strike * 1000)):08d}")
    return {
        "symbol": sym,
        "contract": contract,
        "type": opt_type,
        "strike": strike,
        "expiration": exp,
        "bid": bid,
        "ask": ask,
        "bid_size": None,
        "ask_size": None,
        "iv": iv,
        "delta": delta,
        "gamma": gamma,
        "theta": theta,
        "vega": vega,
        "rho": None,
        "open_interest": _number(rec.get("openInterest")) or 0.0,
        "volume": _number(rec.get("volume")) or 0.0,
        "last_trade_time": str(rec.get("lastTradeDate") or ""),
        "spot": spot,
        "snapshot_ts": snap_ts,
        "source": "yfinance",
    }


def fetch_yfinance_expiration(symbol: str, expiration: str, spot: float) -> List[Dict[str, Any]]:
    """Every strike Yahoo lists for one expiration: no distance or open-interest filter. Raises when the feed fails."""
    import yfinance as yf

    from src.radar.wide_spread_rule import risk_free_rate

    sym = symbol.upper().strip()
    dte = (datetime.strptime(expiration, "%Y-%m-%d").date() - datetime.now(ZoneInfo("America/New_York")).date()).days
    snap_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    r_rate, _ = risk_free_rate()
    chain = yf.Ticker(sym).option_chain(expiration)
    rows: List[Dict[str, Any]] = []
    for opt_type, df in (("call", chain.calls), ("put", chain.puts)):
        for rec in (df.to_dict("records") if df is not None and not df.empty else ()):
            strike = _number(rec.get("strike"))
            if strike is not None and strike > 0:
                rows.append(_yfinance_row(sym, expiration, dte, opt_type, rec, spot, r_rate, snap_ts))
    return rows


def fetch_yfinance_chain(
    symbol: str,
    *,
    max_dte: int = 120,
    moneyness_band: float = 0.15,
    max_expirations: int = 6,
    keep_expirations: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """Fallback chain snapshot via yfinance + Black-Scholes Greeks when CBOE is unavailable.

    Produces rows matching the exact `chain_snapshots` schema so downstream consumers
    (`opt alpha skew`, `opt alpha gex`, SVI RND, archived ETF spreads) continue to work
    even when CBOE returns HTTP 403.
    """
    from datetime import date

    try:
        import yfinance as yf
    except ImportError:
        return []

    from src.radar.wide_spread_rule import risk_free_rate

    sym = (symbol or "").upper().strip()
    if not sym:
        return []
    today = date.today()
    snap_ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    r_rate, _ = risk_free_rate()

    try:
        tkr = yf.Ticker(sym)
        hist = tkr.history(period="5d")
        if hist is None or hist.empty:
            return []
        spot = float(hist["Close"].iloc[-1])
        if not math.isfinite(spot) or spot <= 0:
            return []
        exps = list(tkr.options or ())
    except Exception:
        return []

    valid_exps: List[tuple[int, str]] = []
    for e in exps:
        try:
            dte = (date.fromisoformat(str(e)[:10]) - today).days
        except ValueError:
            continue
        if 1 <= dte <= max_dte:
            valid_exps.append((dte, str(e)[:10]))
    if not valid_exps:
        return []

    # Pick a balanced subset covering near-term (~21-35d), medium (~45-65d), and wide (~75-110d)
    valid_exps.sort()
    if len(valid_exps) > max_expirations:
        targets = (14, 30, 45, 60, 90, 115)[:max_expirations]
        chosen_map: Dict[str, int] = {}
        for tgt in targets:
            best = min(valid_exps, key=lambda x: abs(x[0] - tgt))
            chosen_map[best[1]] = best[0]
        # Expirations a study holds stay in, while the provider still lists them (never invented).
        listed = {e: d for d, e in valid_exps}
        for exp_kept in keep_expirations:
            if str(exp_kept)[:10] in listed:
                chosen_map[str(exp_kept)[:10]] = listed[str(exp_kept)[:10]]
        chosen_exps = sorted((d, e) for e, d in chosen_map.items())
    else:
        chosen_exps = valid_exps

    rows: List[Dict[str, Any]] = []
    for dte, exp in chosen_exps:
        try:
            ch = tkr.option_chain(exp)
        except Exception:
            continue
        for opt_type, df in (("call", ch.calls), ("put", ch.puts)):
            if df is None or df.empty:
                continue
            for rec in df.to_dict("records"):
                strike = _number(rec.get("strike"))
                if strike is None or strike <= 0 or abs(strike / spot - 1.0) > moneyness_band:
                    continue
                bid = _number(rec.get("bid"))
                if (_number(rec.get("openInterest")) or 0.0) < 1 and (bid is None or bid <= 0):
                    continue
                rows.append(_yfinance_row(sym, exp, dte, opt_type, rec, spot, r_rate, snap_ts))
    try:
        from src.cache_release import release_yfinance_caches

        release_yfinance_caches()
    except Exception:
        pass
    return rows


def fetch_chain_with_fallback(
    symbol: str,
    *,
    max_dte: int = 120,
    moneyness_band: float = 0.15,
    keep_expirations: Iterable[str] = (),
) -> List[Dict[str, Any]]:
    """3-tier chain archiver: CBOE -> Alpaca indicative (when OI populated) -> yfinance + BS Greeks."""
    from src import cboe_client

    rows = cboe_client.fetch_chain(symbol)
    if rows:
        return rows
    try:
        from src.alpaca_data import fetch_option_chain_snapshots, has_credentials

        if has_credentials():
            import yfinance as yf

            hist = yf.Ticker(symbol).history(period="5d")
            sp = float(hist["Close"].dropna().iloc[-1]) if (hist is not None and not hist.empty) else None
            apca = fetch_option_chain_snapshots(
                symbol, feed="indicative", min_dte=1, max_dte=max_dte, spot=sp, moneyness_band=moneyness_band
            )
            # Only adopt Alpaca for daily OI archiving if open interest is populated; otherwise Yahoo has OI.
            if apca and sum(1 for r in apca if float(r.get("open_interest") or 0) >= 1.0) >= 10:
                return apca
    except Exception:
        pass
    return fetch_yfinance_chain(symbol, max_dte=max_dte, moneyness_band=moneyness_band,
                                keep_expirations=keep_expirations)


def _archivable_earnings(today: str, db_path: str) -> Dict[str, str]:
    """Read scheduled dates already present in the local cache before capture."""
    uri = Path(repo_path(db_path)).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            return dict(conn.execute(
                "SELECT symbol,MIN(date) FROM earnings_cal WHERE date>=? GROUP BY symbol", (today,),
            ))
    except sqlite3.Error:
        return {}


def archive_symbols(symbols: List[str], db_path: str = DEFAULT_DB,
                    today: Optional[str] = None,
                    fetcher: Optional[Callable] = None,
                    max_dte: int = 120, moneyness_band: float = 0.15,
                    min_open_interest: float = 1,
                    stats: Optional[Dict[str, Any]] = None,
                    max_consecutive_failures: int = 6,
                    earnings_db: str = "data/dolt_options.db",
                    earnings_source: str = "DoltHub earnings cache",
                    can_continue: Optional[Callable[[], bool]] = None,
                    now: Optional[datetime] = None) -> int:
    """Snapshot each symbol once for `today`. Idempotent per (symbol, day);
    per-symbol failures are isolated. Returns rows written.

    Once the market has closed, symbols stored earlier the same day are fetched again and their daytime quotes are
    replaced, including symbols only the daytime update asked for. Until 2026-12-28 they counted as done, so pressing
    "Update options data" at noon would have left midday quotes as that day's record in every study.

    `stats`, when given, is filled with how the run went: symbols requested,
    already archived, archived now, failed, and whether the run stopped early.
    A symbol that raises or returns no rows counts as failed.

    After `max_consecutive_failures` failures in a row the feed is treated as
    down and the run stops. The rest are left for a later run today. On
    2026-11-18 the run fired with the Mac asleep and offline: 1 of 22 symbols
    archived, the day was stamped done, and the other 21 were lost for good.
    """
    live_clock, now = now is None, now or datetime.now(timezone.utc)
    current_session = now.astimezone(ZoneInfo("America/New_York")).date().isoformat()
    today = today or current_session
    if fetcher is None:
        held = study_expirations(today)

        def _default_fetch(s: str) -> List[Dict[str, Any]]:
            return fetch_chain_with_fallback(s, max_dte=max_dte, moneyness_band=moneyness_band,
                                             keep_expirations=held.get(s.upper(), ()))
        fetcher = _default_fetch
    scheduled = _archivable_earnings(today, earnings_db) if today == current_session else {}
    calendar_observed_at = now.astimezone(timezone.utc).isoformat(timespec="seconds")
    ensure_db(db_path)
    closed = today == current_session and calendar_observed_at >= quotes_closed_at(today)
    if closed:
        with closing(sqlite3.connect(db_path)) as con:
            daytime = daytime_symbols(con, today)
        symbols = [*symbols, *sorted(daytime - {s.upper() for s in symbols})]
    else:
        daytime = set()
    written = 0
    st: Dict[str, Any] = {"symbols": len(symbols), "already": 0, "archived": 0,
                          "failed": [], "aborted": False}
    streak = 0
    conn = sqlite3.connect(db_path)
    try:
        for sym in symbols:
            if can_continue is not None and not can_continue():
                st.update(aborted=True, window_closed=True)
                break
            sym = sym.upper()
            if max_consecutive_failures and streak >= max_consecutive_failures:
                st["aborted"] = True
                for rest in symbols[symbols.index(sym):]:
                    rest = rest.upper()
                    if rest in daytime or not conn.execute(
                            "SELECT 1 FROM chain_snapshots WHERE symbol=? AND snap_date=? LIMIT 1", (rest, today)).fetchone():
                        _record_attempt(conn, today, rest, "feed_down",
                                        f"run stopped after {streak} consecutive failures")
                conn.commit()
                break
            try:
                done = conn.execute(
                    "SELECT 1 FROM chain_snapshots WHERE symbol=? AND snap_date=? LIMIT 1",
                    (sym, today)).fetchone()
                if done and sym not in daytime:
                    st["already"] += 1
                    streak = 0
                    continue
                rows = filter_rows(fetcher(sym) or [], today,
                                   max_dte=max_dte, moneyness_band=moneyness_band,
                                   min_open_interest=min_open_interest)
                if can_continue is not None and not can_continue():
                    st.update(aborted=True, window_closed=True)
                    break
                fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds") if live_clock else calendar_observed_at
                if rows and sym in daytime:
                    drop_daytime_quotes(conn, today, sym)
                    daytime.discard(sym)
                for r in rows:
                    values = [sym, today] + [r.get(c) for c in _COLUMNS[2:]]
                    saved = conn.execute(
                        f"INSERT OR IGNORE INTO chain_snapshots ({','.join(_COLUMNS)}) "
                        f"VALUES ({','.join('?' * len(_COLUMNS))})", values)
                    if saved.rowcount == 1:
                        conn.execute(
                            "INSERT OR IGNORE INTO archive_quote_times VALUES (?,?,?,?)",
                            (r["contract"], today, r.get("quote_at"), fetched_at),
                        )
                    written += 1
                if rows and sym in scheduled:
                    conn.execute(
                        "INSERT OR IGNORE INTO archive_earnings VALUES (?,?,?,?,?)",
                        (sym, today, scheduled[sym], calendar_observed_at, earnings_source),
                    )
                _record_attempt(conn, today, sym, "archived" if rows else "no_rows",
                                None if rows else "provider returned no rows inside the archive filter")
                conn.commit()
                if rows:
                    st["archived"] += 1
                    streak = 0
                else:
                    st["failed"].append(sym)
                    streak += 1
            except Exception as exc:
                conn.rollback()      # a replacement is saved whole or not at all
                st["failed"].append(sym)
                streak += 1
                try:
                    _record_attempt(conn, today, sym, "error", f"{type(exc).__name__}: {exc}"[:300])
                    conn.commit()
                except sqlite3.Error:
                    pass
                continue
    finally:
        conn.close()
    if stats is not None:
        stats.update(st)
    return written


def archive_followups(today: str, *, db_path: str = DEFAULT_DB,
                      fetcher: Optional[Callable[[str, str, float], List[Dict[str, Any]]]] = None,
                      can_continue: Optional[Callable[[], bool]] = None,
                      max_consecutive_failures: int = 6) -> Dict[str, Any]:
    """Quote again every unexpired contract quoted in the last `FOLLOW_DAYS` days that today's snapshot left out.

    The nightly selection moves: the fallback feed keeps a few expirations near fixed days-to-expiry targets, and
    strikes leave the configured moneyness band as the stock moves. A contract that drops out would otherwise never have an exit
    quote. Run after `archive_symbols`; only symbols already archived today are followed, at that snapshot's spot.

    Writes `chain_followups`, never `chain_snapshots`: the selector and PoP forward studies choose "the archived
    expiration nearest 35 days" from the snapshots, and extra expirations would change their choices part-way.
    One request per (symbol, expiration). Idempotent; what failed is asked for again by the next run.
    """
    fetch = fetcher or fetch_yfinance_expiration
    since = (datetime.strptime(today, "%Y-%m-%d") - timedelta(days=FOLLOW_DAYS)).strftime("%Y-%m-%d")
    out: Dict[str, Any] = {"wanted": 0, "requests": 0, "saved": 0, "failed": [], "stopped": None}
    ensure_db(db_path)
    streak = 0
    with closing(sqlite3.connect(db_path)) as conn:
        spots = {s: float(p) for s, p in conn.execute(
            "SELECT symbol, MAX(spot) FROM chain_snapshots WHERE snap_date=? AND spot>0 GROUP BY symbol", (today,))}
        recent = " UNION ".join(
            f"SELECT symbol, expiration, contract FROM {table} WHERE snap_date>=:since AND snap_date<:today AND expiration>:today"
            for table in ("chain_snapshots", "chain_followups"))
        done = " UNION ALL ".join(f"SELECT contract FROM {table} WHERE snap_date=:today"
                                  for table in ("chain_snapshots", "chain_followups"))
        wanted: Dict[tuple[str, str], set[str]] = {}
        for sym, exp, contract in conn.execute(f"SELECT * FROM ({recent}) WHERE contract NOT IN ({done})",
                                               {"since": since, "today": today}):
            if sym in spots:
                wanted.setdefault((str(sym), str(exp)), set()).add(str(contract))
        out["wanted"] = sum(map(len, wanted.values()))
        for (sym, exp), contracts in sorted(wanted.items()):
            if can_continue is not None and not can_continue():
                out["stopped"] = "window_closed"
                break
            if streak >= max_consecutive_failures:
                out["stopped"] = "feed_down"
                break
            out["requests"] += 1
            try:
                rows = fetch(sym, exp, spots[sym])
            except Exception:
                out["failed"].append(f"{sym} {exp}")
                streak += 1
                continue
            streak = 0
            fetched_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
            for r in rows:
                if r["contract"] not in contracts:
                    continue
                values = [sym, today] + [r.get(c) for c in _COLUMNS[2:]]
                saved = conn.execute(f"INSERT OR IGNORE INTO chain_followups ({','.join(_COLUMNS)}) "
                                     f"VALUES ({','.join('?' * len(_COLUMNS))})", values).rowcount
                if saved == 1:
                    out["saved"] += 1
                    conn.execute("INSERT OR IGNORE INTO archive_quote_times VALUES (?,?,?,?)",
                                 (r["contract"], today, r.get("quote_at"), fetched_at))
            conn.commit()
    try:
        from src.cache_release import release_yfinance_caches

        release_yfinance_caches()
    except Exception:
        pass
    return out


def quote_tables(conn: sqlite3.Connection) -> List[str]:
    """Tables holding later quotes of a contract, follow-ups first; an older archive has only the snapshots."""
    have = {n for n, in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    return [t for t in ("chain_followups", "chain_snapshots") if t in have]


def archive_complete(stats: Dict[str, Any], tolerance: float = 0.10) -> bool:
    """True when a run covered (nearly) the whole universe for the day.

    A symbol with no listed options can fail every day, so a small share of
    failures is tolerated: at most `tolerance` of the symbols, and at least
    one. A run that stopped on a dead feed is never complete."""
    if stats.get("aborted"):
        return False
    n = int(stats.get("symbols") or 0)
    if n == 0:
        return False
    covered = int(stats.get("already") or 0) + int(stats.get("archived") or 0)
    if covered == 0:
        return False
    return len(stats.get("failed") or []) <= max(1, int(n * tolerance))


def archive_universe(symbols: Sequence[str], ledger_path: Optional[str],
                     lookback_days: int = 30,
                     today: Optional[str] = None) -> List[str]:
    """The configured symbols plus every ticker the book has recently touched.

    The archive is the only independent record of the prices the ledger
    exits at. It covered 15 fixed symbols while the sized-era book traded 39,
    so 26 names — ABT, AVGO, JPM, MU, UNH among them — could never be
    reconciled. A ticker joins while a position on it is open, or when it was
    entered or exited inside `lookback_days`, so its exit day is archived too.

    Configured symbols come first, in their order, so a run that dies partway
    has already covered the core list. The ledger is opened read-only, and a
    missing or unreadable ledger leaves the configured list unchanged.
    """
    out: List[str] = []
    for s in symbols:
        s = str(s).upper()
        if s and s not in out:
            out.append(s)
    if not ledger_path or not lookback_days or not os.path.exists(ledger_path):
        return out
    day = datetime.strptime(today, "%Y-%m-%d") if today else datetime.now()
    cutoff = (day - timedelta(days=int(lookback_days))).strftime("%Y-%m-%d")
    try:
        with sqlite3.connect(f"file:{ledger_path}?mode=ro", uri=True) as conn:
            rows = conn.execute(
                "SELECT DISTINCT UPPER(ticker) FROM trades "
                "WHERE ticker IS NOT NULL AND (status = 'OPEN' "
                "   OR date(date) >= ? OR date(exit_date) >= ?) "
                "ORDER BY 1", (cutoff, cutoff)).fetchall()
    except sqlite3.Error:
        return out
    for (t,) in rows:
        # Crypto pairs are not on the CBOE equity-options feed.
        if t and "-" not in t and t not in out:
            out.append(t)
    return out


def health_lines(db_path: str = DEFAULT_DB, days: int = 14,
                 today: Optional[str] = None) -> List[str]:
    """Trading days in the last `days` with no snapshot at all.

    The scheduled-jobs line asks only how old the NEWEST snapshot is, so a day
    lost in the middle is invisible to it: 09-22, 09-23, 09-24, 10-06 and
    10-09 2026 — five of 22 sessions — went missing behind an OK. A snapshot
    cannot be taken retroactively, so this is the only place a lost day shows.

    WARN, not CRITICAL: nothing live reads the archive. Today is excluded —
    the run is not due until the afternoon. Days with no rows at all are the
    unit; one symbol failing on an otherwise good day is ordinary.
    """
    from .candidate_marks import missing_trading_days
    today = today or datetime.now().strftime("%Y-%m-%d")
    since = (datetime.strptime(today, "%Y-%m-%d")
             - timedelta(days=days)).strftime("%Y-%m-%d")
    if not os.path.exists(db_path):
        return []
    try:
        with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as conn:
            per_day = conn.execute(
                "SELECT snap_date, COUNT(DISTINCT symbol) FROM chain_snapshots "
                "WHERE snap_date >= ? GROUP BY snap_date", (since,)).fetchall()
    except sqlite3.Error:
        return ["  archive gaps   unreadable                        [WARN]"]
    gaps = missing_trading_days([d for d, _n in per_day], today)
    syms = max((n for _d, n in per_day), default=0)
    sev = "WARN" if gaps else "OK"
    out = [f"  {'archive gaps':<14} {len(per_day)} days / up to {syms} symbols "
           f"in {days}d{'':<6}[{sev}]"]
    if gaps:
        out.append(f"     NO CHAIN SNAPSHOT ON {len(gaps)} TRADING DAY(S) — "
                   f"{', '.join(gaps)} — lost for good")
    return out


def due_chain_archive(state: dict, today: str, weekday: int, hhmm: int) -> bool:
    """Once per weekday, in the afternoon (≥14:00 — close enough to EOD for a
    delayed feed). weekday: 1=Mon..7=Sun."""
    if weekday > 5 or hhmm < 1400:
        return False
    # A weekday holiday is not a session. The archive ran on Labor Day 2026
    # and stored closed-market quotes under that date.
    from .data_quality import is_trading_day
    if not is_trading_day(today):
        return False
    return (state or {}).get("last_chain_archive") != today


def archive_stats(db_path: str = DEFAULT_DB) -> Dict[str, Any]:
    """Quick inventory for display/CLI."""
    if not os.path.exists(db_path):
        return {"rows": 0, "symbols": 0, "days": 0, "first": None, "last": None}
    with sqlite3.connect(db_path) as conn:
        rows, symbols, days, first, last = conn.execute(
            "SELECT COUNT(*), COUNT(DISTINCT symbol), COUNT(DISTINCT snap_date), "
            "MIN(snap_date), MAX(snap_date) FROM chain_snapshots").fetchone()
    return {"rows": rows, "symbols": symbols, "days": days,
            "first": first, "last": last}


if __name__ == "__main__":
    import json
    print(json.dumps(archive_stats(), indent=1))
