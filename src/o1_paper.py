"""Forward paper record of the O1 SPY bull put (docs/PREREG_O1_PAPER_FORWARD_20261218.md).

One entry a week from the live O1 picker's own code (`src.radar.live_options` + `src.radar.wide_spread_rule`), filled on
paper at limit k = 0.35, managed by O1-M (take profit at 50% of the credit, close at 21 DTE, no stop). The always-on
server runs `record` twice each weekday; only the run inside the 20 minutes before the close acts.

Until the study stops, only counts are shown (`status`). Outcomes are read through `src/interim_reads.py`.

    python -m src.o1_paper record     # the scheduled job
    python -m src.o1_paper status     # counts only
"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import sqlite3
import sys
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

from src.paths import repo_path

REGISTRATION = "docs/PREREG_O1_PAPER_FORWARD_20261218.md"
START = dt.date(2026, 12, 21)        # first entry week (registered 2026-12-18, after that day's window)
READ_DATE = dt.date(2027, 6, 1)
SYMBOL = "SPY"
K = 0.35                     # share of each leg's half-spread conceded from mid
TAKE_PROFIT = 0.50           # of the entry credit
EXIT_DTE = 21
WINDOW = dt.timedelta(minutes=20)
MIN_WEEKS = 8
N_BOOT, SEED = 10_000, 20261218
DEFAULT_DB = "data/o1_paper.db"
ET = ZoneInfo("America/New_York")

ChainFetch = Callable[[], Optional[Dict[str, Any]]]
ExpiryFetch = Callable[[str], Tuple[Optional[float], List[Dict[str, Any]]]]
CloseFetch = Callable[[dt.date], Optional[float]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weeks (
    week TEXT PRIMARY KEY,            -- Monday of the ISO week
    entry_day TEXT NOT NULL,
    outcome TEXT NOT NULL,            -- entered | refused:<reason> | missed | no_chain
    recorded_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS positions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    week TEXT NOT NULL UNIQUE,
    entry_day TEXT NOT NULL,
    entry_utc TEXT NOT NULL,
    expiration TEXT NOT NULL,
    k_short REAL NOT NULL,
    k_long REAL NOT NULL,
    width REAL NOT NULL,
    spot_entry REAL NOT NULL,
    s_bid REAL NOT NULL, s_ask REAL NOT NULL, l_bid REAL NOT NULL, l_ask REAL NOT NULL,
    s_delta REAL NOT NULL, l_delta REAL,
    credit REAL NOT NULL,
    capital_at_risk REAL NOT NULL,
    friction REAL NOT NULL,
    source TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    exit_day TEXT, exit_utc TEXT, spot_exit REAL, close_debit REAL, pnl REAL, exit_reason TEXT
);
CREATE TABLE IF NOT EXISTS marks (
    position_id INTEGER NOT NULL,
    day TEXT NOT NULL,
    spot REAL,
    s_bid REAL, s_ask REAL, l_bid REAL, l_ask REAL,
    s_delta REAL, l_delta REAL,
    PRIMARY KEY (position_id, day)
);
"""


class ReadLocked(RuntimeError):
    pass


@contextlib.contextmanager
def connect(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    path = repo_path(db_path or DEFAULT_DB)
    import os

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


# ---- calendar ---------------------------------------------------------------------------------------------------

def _thanksgiving(year: int) -> dt.date:
    first = dt.date(year, 11, 1)
    return first + dt.timedelta(days=(3 - first.weekday()) % 7 + 21)


def early_close(day: dt.date) -> bool:
    """NYSE 13:00 closes: the day after Thanksgiving, Christmas Eve and July 3 (when they are sessions)."""
    from src.exchange_calendar import is_session

    if not is_session(SYMBOL, day):
        return False
    return day in (_thanksgiving(day.year) + dt.timedelta(days=1), dt.date(day.year, 12, 24), dt.date(day.year, 7, 3))


def close_time(day: dt.date) -> dt.datetime:
    return dt.datetime.combine(day, dt.time(13 if early_close(day) else 16), tzinfo=ET)


def in_window(now_et: dt.datetime) -> bool:
    from src.exchange_calendar import is_session

    day = now_et.date()
    if not is_session(SYMBOL, day):
        return False
    close = close_time(day)
    return close - WINDOW <= now_et < close


def week_of(day: dt.date) -> dt.date:
    return day - dt.timedelta(days=day.weekday())


def entry_day(week: dt.date) -> Optional[dt.date]:
    """Friday's session, or the last session of the week before it when Friday is a holiday."""
    from src.exchange_calendar import is_session

    for offset in (4, 3, 2, 1, 0):
        day = week + dt.timedelta(days=offset)
        if is_session(SYMBOL, day):
            return day
    return None


def next_entry_window(now: Optional[dt.datetime] = None) -> Optional[Tuple[dt.datetime, dt.datetime]]:
    """The next weekly entry window as (opens, closes) in ET: the 20 minutes before the week's last close."""
    now_et = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    week = week_of(max(now_et.date(), START))
    for _ in range(3):
        day = entry_day(week)
        if day is not None and day >= START and now_et < close_time(day):
            return close_time(day) - WINDOW, close_time(day)
        week += dt.timedelta(days=7)
    return None


def entry_window_text(now: Optional[dt.datetime] = None) -> str:
    """Plain words for `next_entry_window`, e.g. "Thu 24 Dec, 12:40-13:00 ET"."""
    win = next_entry_window(now)
    if win is None:
        return "no session found"
    return f"{win[0]:%a} {win[0].day} {win[0]:%b}, {win[0]:%H:%M}-{win[1]:%H:%M} ET"


# ---- fills ------------------------------------------------------------------------------------------------------

def entry_credit(s_bid: float, s_ask: float, l_bid: float, l_ask: float, k: float = K) -> float:
    s_mid, l_mid = 0.5 * (s_bid + s_ask), 0.5 * (l_bid + l_ask)
    return (s_mid - k * (s_mid - s_bid)) - (l_mid + k * (l_ask - l_mid))


def close_debit(s_bid: float, s_ask: float, l_bid: float, l_ask: float, k: float = K) -> float:
    s_mid, l_mid = 0.5 * (s_bid + s_ask), 0.5 * (l_bid + l_ask)
    return (s_mid + k * (s_ask - s_mid)) - (l_mid - k * (l_mid - l_bid))


def intrinsic(spot: float, k_short: float, k_long: float) -> float:
    return max(k_short - spot, 0.0) - max(k_long - spot, 0.0)


def _two_sided(bid: Optional[float], ask: Optional[float]) -> bool:
    return bid is not None and ask is not None and bid > 0 and ask >= bid


# ---- live inputs (the live O1 picker's own code) ----------------------------------------------------------------

def _rates() -> Tuple[float, float]:
    from src.radar.wide_spread_rule import risk_free_rate
    from src.structure.chain_data import cached_dividend_yield

    r, _ = risk_free_rate()
    return float(r), float(cached_dividend_yield(SYMBOL) or 0.0)


def _default_chain() -> Optional[Dict[str, Any]]:
    from src.radar.live_options import _default_fetch_etf_chain

    return _default_fetch_etf_chain(SYMBOL, is_put=True)


def _default_expiry(expiration: str) -> Tuple[Optional[float], List[Dict[str, Any]]]:
    """Spot and put rows for one expiration: CBOE first, then Yahoo."""
    try:
        from src.cboe_client import fetch_chain

        rows = [r for r in fetch_chain(SYMBOL, timeout=10) or ()
                if str(r.get("expiration"))[:10] == expiration and r.get("type") == "put"]
        spot = next((float(r["spot"]) for r in rows if r.get("spot")), None)
        if rows and spot:
            return spot, rows
    except Exception:  # noqa: BLE001 - provider down: fall through to Yahoo
        pass
    import yfinance as yf

    tkr = yf.Ticker(SYMBOL)
    hist = tkr.history(period="1d")
    spot = float(hist["Close"].dropna().iloc[-1]) if hist is not None and not hist.empty else None
    puts = tkr.option_chain(expiration).puts
    return spot, (puts.to_dict("records") if puts is not None else [])


def _default_close(day: dt.date) -> Optional[float]:
    """SPY's unadjusted close on `day` (strikes are unadjusted; never compare an adjusted close with them)."""
    import yfinance as yf

    hist = yf.Ticker(SYMBOL).history(start=day.isoformat(), end=(day + dt.timedelta(days=1)).isoformat(),
                                     auto_adjust=False)
    if hist is None or hist.empty:
        return None
    return float(hist["Close"].dropna().iloc[-1])


def _quotes(rows: Sequence[Dict[str, Any]], *, spot: float, dte: float) -> List[Any]:
    from src.radar.live_options import _rows_to_quotes

    r, q = _rates()
    return _rows_to_quotes(rows, spot=spot, dte=dte, opt_type="put", r=r, q=q)


# ---- the job ----------------------------------------------------------------------------------------------------

def _utc_now_text(now: dt.datetime) -> str:
    return now.astimezone(dt.timezone.utc).isoformat(timespec="seconds")


def _record_missed(conn: sqlite3.Connection, today: dt.date, now: dt.datetime) -> int:
    """Weeks whose entry window has passed with no decision are counted as missed, never back-filled."""
    n = 0
    week = week_of(START)
    while week <= week_of(today):
        day = entry_day(week)
        if day is not None and day >= START and (day < today or (day == today and now >= close_time(day))):
            if conn.execute("SELECT 1 FROM weeks WHERE week=?", (week.isoformat(),)).fetchone() is None:
                conn.execute("INSERT INTO weeks VALUES (?,?,?,?)",
                             (week.isoformat(), day.isoformat(), "missed", _utc_now_text(now)))
                n += 1
        week += dt.timedelta(days=7)
    return n


def _settle_expired(conn: sqlite3.Connection, today: dt.date, now: dt.datetime, close_fn: CloseFetch) -> int:
    n = 0
    for pos in conn.execute("SELECT * FROM positions WHERE status='open' AND expiration < ?",
                            (today.isoformat(),)).fetchall():
        exp = dt.date.fromisoformat(pos["expiration"])
        spot = close_fn(exp)
        if spot is None:
            continue
        settle = intrinsic(spot, pos["k_short"], pos["k_long"])
        conn.execute("UPDATE positions SET status='closed', exit_day=?, exit_utc=?, spot_exit=?, close_debit=?, "
                     "pnl=?, exit_reason='expiry' WHERE id=?",
                     (exp.isoformat(), _utc_now_text(now), spot, settle, 100.0 * (pos["credit"] - settle), pos["id"]))
        n += 1
    return n


def _manage(conn: sqlite3.Connection, today: dt.date, now: dt.datetime, expiry_fn: ExpiryFetch) -> Dict[str, int]:
    out = {"marked": 0, "unquoted": 0, "closed": 0}
    cache: Dict[str, Tuple[Optional[float], List[Any]]] = {}
    for pos in conn.execute("SELECT * FROM positions WHERE status='open'").fetchall():
        if conn.execute("SELECT 1 FROM marks WHERE position_id=? AND day=?", (pos["id"], today.isoformat())).fetchone():
            continue
        exp = pos["expiration"]
        dte = (dt.date.fromisoformat(exp) - today).days
        if exp not in cache:
            spot, rows = expiry_fn(exp)
            cache[exp] = (spot, _quotes(rows, spot=spot, dte=dte) if spot else [])
        spot, quotes = cache[exp]
        by_strike = {float(q.strike): q for q in quotes}
        s, lg = by_strike.get(float(pos["k_short"])), by_strike.get(float(pos["k_long"]))
        conn.execute("INSERT INTO marks VALUES (?,?,?,?,?,?,?,?,?)", (
            pos["id"], today.isoformat(), spot,
            s.bid if s else None, s.ask if s else None, lg.bid if lg else None, lg.ask if lg else None,
            s.delta if s else None, lg.delta if lg else None))
        if spot is None or s is None or lg is None or not (_two_sided(s.bid, s.ask) and _two_sided(lg.bid, lg.ask)):
            out["unquoted"] += 1
            continue
        out["marked"] += 1
        debit = close_debit(*(float(v or 0.0) for v in (s.bid, s.ask, lg.bid, lg.ask)))
        reason = ("tp50" if pos["credit"] - debit >= TAKE_PROFIT * pos["credit"]
                  else "dte21" if dte <= EXIT_DTE else None)
        if reason:
            conn.execute("UPDATE positions SET status='closed', exit_day=?, exit_utc=?, spot_exit=?, close_debit=?, "
                         "pnl=?, exit_reason=? WHERE id=?",
                         (today.isoformat(), _utc_now_text(now), spot, debit, 100.0 * (pos["credit"] - debit), reason,
                          pos["id"]))
            out["closed"] += 1
    return out


def _enter(conn: sqlite3.Connection, today: dt.date, now: dt.datetime, chain_fn: ChainFetch) -> str:
    from src.radar.wide_spread_rule import select_legs

    week = week_of(today).isoformat()
    data = chain_fn()
    if not data or data.get("no_expiry") or not data.get("puts") or not float(data.get("spot") or 0.0) > 0:
        outcome = "refused:no_expiry" if data and data.get("no_expiry") else "no_chain"
        conn.execute("INSERT INTO weeks VALUES (?,?,?,?)", (week, today.isoformat(), outcome, _utc_now_text(now)))
        return outcome
    spot, exp, dte = float(data["spot"]), str(data["expiration"]), int(data.get("dte") or 0)
    legs, reason = select_legs(_quotes(data["puts"], spot=spot, dte=dte), spot=spot, side="bull_put",
                               expiration=exp, dte=dte)
    if legs is None:
        outcome = f"refused:{reason}"
        conn.execute("INSERT INTO weeks VALUES (?,?,?,?)", (week, today.isoformat(), outcome, _utc_now_text(now)))
        return outcome
    s, lg = legs.short, legs.long
    sb, sa, lb, la = (float(v or 0.0) for v in (s.bid, s.ask, lg.bid, lg.ask))   # select_legs: both two-sided
    credit = entry_credit(sb, sa, lb, la)
    car = 100.0 * (legs.width - credit)
    if credit <= 0 or car <= 0:
        outcome = "refused:non_pos_credit"
        conn.execute("INSERT INTO weeks VALUES (?,?,?,?)", (week, today.isoformat(), outcome, _utc_now_text(now)))
        return outcome
    conn.execute(
        "INSERT INTO positions (week, entry_day, entry_utc, expiration, k_short, k_long, width, spot_entry, s_bid, s_ask,"
        " l_bid, l_ask, s_delta, l_delta, credit, capital_at_risk, friction, source)"
        " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (week, today.isoformat(), _utc_now_text(now), exp, s.strike, lg.strike, legs.width, spot, s.bid, s.ask,
         lg.bid, lg.ask, s.delta, lg.delta, credit, car, legs.friction_ratio, str(data.get("source") or "yfinance")))
    conn.execute("INSERT INTO weeks VALUES (?,?,?,?)", (week, today.isoformat(), "entered", _utc_now_text(now)))
    return "entered"


def record(now: Optional[dt.datetime] = None, *, db_path: Optional[str] = None,
           chain_fn: Optional[ChainFetch] = None, expiry_fn: Optional[ExpiryFetch] = None,
           close_fn: Optional[CloseFetch] = None) -> Dict[str, Any]:
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    today = now.date()
    result: Dict[str, Any] = {"day": today.isoformat()}
    with connect(db_path) as conn:
        result["settled"] = _settle_expired(conn, today, now, close_fn or _default_close)
        if today < START or not in_window(now):
            result["missed"] = _record_missed(conn, today, now)
            result["status"] = "outside_window"
            return result
        result.update(_manage(conn, today, now, expiry_fn or _default_expiry))
        week = week_of(today)
        if entry_day(week) == today and conn.execute("SELECT 1 FROM weeks WHERE week=?",
                                                     (week.isoformat(),)).fetchone() is None:
            result["entry"] = _enter(conn, today, now, chain_fn or _default_chain)
        result["missed"] = _record_missed(conn, today, now)
        result["status"] = "recorded"
    return result


# ---- counts and the read ----------------------------------------------------------------------------------------

def counts(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only; safe to show while the study runs."""
    with connect(db_path) as conn:
        weeks = [r["outcome"] for r in conn.execute("SELECT outcome FROM weeks")]
        status = [r["status"] for r in conn.execute("SELECT status FROM positions")]
    return {"weeks": len(weeks), "entered": weeks.count("entered"), "missed": weeks.count("missed"),
            "refused": sum(w.startswith("refused") for w in weeks), "no_chain": weeks.count("no_chain"),
            "open": status.count("open"), "closed": status.count("closed"), "closed_needed": MIN_WEEKS}


def _hedge_dyn(pos: Mapping[str, Any], marks: Sequence[Mapping[str, Any]]) -> float:
    """Daily re-hedged delta-equivalent P&L, as in scripts/backtest_odx_wide_60_120.py."""
    delta = -float(pos["s_delta"]) + float(pos["l_delta"] or 0.0)
    prev, running = float(pos["spot_entry"]), 0.0
    for m in marks:
        if m["spot"] is None:
            continue
        running += delta * 100.0 * (float(m["spot"]) - prev)
        prev = float(m["spot"])
        if m["s_delta"] is not None and m["l_delta"] is not None:
            delta = -float(m["s_delta"]) + float(m["l_delta"])
    if pos["spot_exit"] is not None and pos["exit_reason"] == "expiry":
        running += delta * 100.0 * (float(pos["spot_exit"]) - prev)
    return running


def _pf(r: np.ndarray) -> float:
    loss = float(-r[r < 0].sum())
    return float(r[r > 0].sum()) / loss if loss > 0 else math.inf


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None, interim: bool = False) -> Dict[str, Any]:
    """The registered read. Locked before READ_DATE unless called by the sequential reads."""
    today = today or dt.datetime.now(ET).date()
    if today < READ_DATE and not interim:
        raise ReadLocked(f"O1 paper study is locked until {READ_DATE.isoformat()}; use counts().")
    with connect(db_path) as conn:
        closed = [dict(r) for r in conn.execute(
            "SELECT * FROM positions WHERE status='closed' AND exit_day <= ? ORDER BY week", (today.isoformat(),))]
        marks = {pid: [dict(m) for m in conn.execute(
            "SELECT * FROM marks WHERE position_id=? AND day <= ? ORDER BY day", (pid, today.isoformat()))]
            for pid in (p["id"] for p in closed)}
    out: Dict[str, Any] = {"registration": REGISTRATION, "read_on": today.isoformat(), "closed_weeks": len(closed),
                           "weeks_needed": MIN_WEEKS, "counts": counts(db_path=db_path)}
    if len(closed) < MIN_WEEKS:
        out["verdict"] = "WAITING_SAMPLE"
        return out
    car: np.ndarray = np.array([p["capital_at_risk"] for p in closed], dtype=float)
    pnl: np.ndarray = np.array([p["pnl"] for p in closed], dtype=float)
    delta0: np.ndarray = np.array([-p["s_delta"] + (p["l_delta"] or 0.0) for p in closed], dtype=float)
    move: np.ndarray = np.array([p["spot_exit"] - p["spot_entry"] for p in closed], dtype=float)
    x: np.ndarray = (pnl - delta0 * 100.0 * move) / car
    xdyn: np.ndarray = np.array([(p["pnl"] - _hedge_dyn(p, marks[p["id"]])) / p["capital_at_risk"] for p in closed],
                                dtype=float)
    r: np.ndarray = pnl / car
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(closed), size=(N_BOOT, len(closed)))
    boot_x: np.ndarray = x[idx].mean(axis=1)
    boot_pf: np.ndarray = np.array([_pf(r[i]) for i in idx], dtype=float)
    x_lo, x_hi = (float(v) for v in np.percentile(boot_x, [2.5, 97.5]))
    pf_lo, pf_hi = (float(v) for v in np.percentile(boot_pf, [2.5, 97.5]))
    out.update(
        mean_excess=float(x.mean()), excess_ci_95=[x_lo, x_hi], pf=_pf(r), pf_ci_95=[pf_lo, pf_hi],
        mean_excess_dyn=float(xdyn.mean()), mean_roc=float(r.mean()),
        exits={k: sum(p["exit_reason"] == k for p in closed) for k in ("tp50", "dte21", "expiry")},
    )
    out["verdict"] = "PASS" if x_lo > 0 and pf_lo > 1 and out["mean_excess_dyn"] > 0 else "FAIL"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    from src.paths import load_project_env

    load_project_env()
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["record"]:
        print(record())
        return 0
    c = counts()
    print(f"O1 paper (counts only until the study stops; {REGISTRATION}): {c['entered']} entered, {c['refused']} "
          f"refused, {c['missed']} missed, {c['no_chain']} without a chain; {c['open']} open, {c['closed']} closed "
          f"(needs {MIN_WEEKS}).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
