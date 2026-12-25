"""Which tickers' daily prices are behind, and the order they are fetched in.

The badges on every page used to look at SPY's last date alone, so "up to date" could show while the ETFs the core
sleeve trades were days old (seen 2026-12-23: XLE, XLP and XLV at 2026-12-18 under a green badge). This module answers
two questions from the price table: which tickers are behind the last finished session, and which must be fetched first.
A missing bar is reported, never filled.
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
import threading
import time
from contextlib import closing
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from src.exchange_calendar import is_toronto, last_session, sessions
from src.paths import repo_path

DEFAULT_OHLCV = "data/equity_ohlcv.db"
DEAD_AFTER_DAYS = 30        # a ticker with no bar for this long is delisted or renamed, not "behind"
BEHIND_SHARE_WARN = 0.10    # share of live tickers behind before the whole table is called out of date
HOLE_LOOKBACK_DAYS = 14
_TTL_S = 20.0
_lock = threading.Lock()
_cache: Dict[Tuple[Any, ...], Tuple[float, Dict[str, Any]]] = {}


def _open_symbols() -> List[str]:
    """Stocks and ETFs behind an open position in any local book (read only; a missing book adds nothing)."""
    out: List[str] = []
    for path, sql in (
        ("data/own_picks.db", "SELECT DISTINCT ticker FROM picks WHERE status='OPEN'"),
        ("paper_trades.db", "SELECT DISTINCT ticker FROM trades WHERE status='OPEN'"),
        ("data/decision_journal.db", "SELECT DISTINCT symbol FROM decisions WHERE status='open' AND asset_class='equity'"),
    ):
        full = repo_path(path)
        if not os.path.isfile(full):
            continue
        try:
            with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
                out += [str(r[0]).upper().strip() for r in con.execute(sql) if r[0]]
        except sqlite3.Error:
            continue
    return out


def priority_tickers() -> List[str]:
    """What gets fetched first: the benchmark, the core sleeve's ETFs, then everything held or open."""
    from src.outlook.vm_rotation import UNIVERSE

    held: List[str] = []
    cash = "SGOV"
    try:
        from src.profile import load_profile

        prof = load_profile()
        held, cash = sorted(prof.core_holdings or {}), prof.cash_etf or cash
    except Exception:  # noqa: BLE001 - an unreadable profile must not stop a price refresh
        pass
    names = ["SPY", "QQQ", "IWM", *UNIVERSE, cash, *held, *_open_symbols()]
    return list(dict.fromkeys(str(s).upper().strip() for s in names if str(s).strip()))


def fetch_order(symbols: Iterable[str], priority: Optional[Sequence[str]] = None) -> List[str]:
    """The same symbols with the priority ones first; nothing is added or dropped."""
    todo = list(dict.fromkeys(symbols))
    first = priority_tickers() if priority is None else list(priority)
    have = set(todo)
    lead = [s for s in dict.fromkeys(first) if s in have]
    taken = set(lead)
    return lead + [s for s in todo if s not in taken]


def _holes(con: sqlite3.Connection, live: Dict[str, str], floor: str, expected: str) -> Dict[str, List[str]]:
    """Recent sessions a ticker jumps over: it has an older and a newer bar, but not that one."""
    have: Dict[str, set[str]] = {}
    from src.equity_playbooks.backtest import OHLCV_TICKERS_CTE

    # One index seek per ticker: `ohlcv` has no index on date, and a plain date filter read every bar (6 s).
    for tk, day in con.execute(OHLCV_TICKERS_CTE + "SELECT o.ticker, o.date FROM t CROSS JOIN ohlcv o ON o.ticker = t.tk "
                               "AND o.date BETWEEN ? AND ?", (floor, expected)):
        have.setdefault(str(tk).upper(), set()).add(str(day)[:10])
    open_days = {flag: sorted(sessions("X.TO" if flag else "SPY", floor, expected)) for flag in (False, True)}
    out: Dict[str, List[str]] = {}
    for tk, days in have.items():
        if tk not in live or len(days) < 2:
            continue
        first, newest = min(days), max(days)
        gone = [d for d in open_days[is_toronto(tk)] if first < d < newest and d not in days]
        if gone:
            out[tk] = gone
    return out


def tickers_with_holes(expected: Optional[str], *, ohlcv_db: str = DEFAULT_OHLCV) -> Dict[str, List[str]]:
    """Every live ticker with a session missing from the last two weeks, for the refresh to ask for again."""
    full = repo_path(ohlcv_db)
    if not expected or not os.path.isfile(full):
        return {}
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=5.0)) as con:
            floor = (dt.date.fromisoformat(expected) - dt.timedelta(days=HOLE_LOOKBACK_DAYS)).isoformat()
            from src.equity_playbooks.backtest import OHLCV_TICKERS_CTE

            live = {str(r[0]).upper(): "" for r in con.execute(
                OHLCV_TICKERS_CTE + "SELECT tk FROM t WHERE EXISTS (SELECT 1 FROM ohlcv WHERE ticker = t.tk AND date >= ?)", (floor,))}
            return _holes(con, live, floor, expected)
    except (sqlite3.Error, ValueError):
        return {}


def price_coverage(
    expected: Optional[str], *, ohlcv_db: str = DEFAULT_OHLCV, priority: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Count the live tickers whose newest bar is older than `expected`, naming the ones that matter most."""
    empty: Dict[str, Any] = {"available": False, "expected": expected, "tickers": 0, "behind": 0, "behind_share": None,
                             "priority_behind": [], "missing_sessions": [], "holes": {}, "with_holes": 0}
    full = repo_path(ohlcv_db)
    if not expected or not os.path.isfile(full):
        return empty
    key = (full, expected, tuple(priority) if priority is not None else None)
    with _lock:
        hit = _cache.get(key)
        if hit is not None and time.monotonic() - hit[0] < _TTL_S:
            return dict(hit[1])
    from src.equity_playbooks.backtest import OHLCV_TICKERS_CTE

    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=5.0)) as con:
            last = {str(tk).upper(): str(day)[:10] for tk, day in con.execute(
                OHLCV_TICKERS_CTE + "SELECT tk, (SELECT MAX(date) FROM ohlcv WHERE ticker = t.tk) FROM t WHERE tk IS NOT NULL"
            ) if day}
            floor = (dt.date.fromisoformat(expected) - dt.timedelta(days=HOLE_LOOKBACK_DAYS)).isoformat()
            dead = (dt.date.fromisoformat(expected) - dt.timedelta(days=DEAD_AFTER_DAYS)).isoformat()
            live = {tk: day for tk, day in last.items() if day >= dead}
            gaps = _holes(con, live, floor, expected)
    except (sqlite3.Error, ValueError):
        return empty
    by_day: Dict[str, int] = {}
    for days in gaps.values():
        for d in days:
            by_day[d] = by_day.get(d, 0) + 1
    # A halted stock has a gap of its own. A day most tickers lack was left out by the price feed.
    market_wide = sorted(d for d, n in by_day.items() if n > BEHIND_SHARE_WARN * len(live) or "SPY" in gaps and d in gaps["SPY"])
    behind = {tk: day for tk, day in live.items() if day < last_session(tk, expected)}
    wanted = priority_tickers() if priority is None else list(priority)
    out = {
        "available": bool(live), "expected": expected, "tickers": len(live), "behind": len(behind),
        "behind_share": round(len(behind) / len(live), 4) if live else None,
        "priority_behind": [{"ticker": tk, "last": last.get(tk)} for tk in wanted
                            if tk in behind or (tk in last and tk not in live)],
        # Sessions the provider left out for SPY or for a large share of tickers although newer bars are stored.
        "missing_sessions": market_wide,
        "holes": {d: by_day[d] for d in sorted(by_day)}, "with_holes": len(gaps),
    }
    with _lock:
        _cache[key] = (time.monotonic(), out)
    return dict(out)


def clear_cache() -> None:
    with _lock:
        _cache.clear()


def coverage_notes(cov: Dict[str, Any]) -> List[str]:
    """Plain sentences for a badge: what is behind, and which days have no bar at all."""
    notes: List[str] = []
    lead = cov.get("priority_behind") or []
    if lead:
        names = ", ".join(r["ticker"] for r in lead[:6]) + (f" and {len(lead) - 6} more" if len(lead) > 6 else "")
        oldest = min((str(r["last"]) for r in lead if r.get("last")), default="unknown")
        notes.append(f"{names} (core sleeve or held) {'is' if len(lead) == 1 else 'are'} behind, oldest from {oldest}")
    if cov.get("behind"):
        notes.append(f"{cov['behind']} of {cov['tickers']} tickers do not have the {cov['expected']} close yet")
    if cov.get("missing_sessions"):
        holes = cov.get("holes") or {}
        named = ", ".join(f"{d} ({holes[d]} tickers)" if holes.get(d) else str(d) for d in cov["missing_sessions"])
        notes.append(f"The price feed left out {named}, so averages, RSI and volatility that cross it are wrong until prices are updated")
    return notes


__all__ = ["price_coverage", "tickers_with_holes", "priority_tickers", "fetch_order", "coverage_notes", "clear_cache",
           "DEFAULT_OHLCV", "BEHIND_SHARE_WARN"]
