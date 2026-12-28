"""One answer to "do I need to refresh anything before I use this?", shown at the top of every web page and in the terminal.

Each source the screens read is checked against the last finished New York session (crypto: against the clock) and gets a
plain sentence plus the button that fixes it. `act` means the numbers on screen are not good enough to buy from until it
is done; `note` means a side panel is old. Nothing here downloads anything: the buttons do.
"""
from __future__ import annotations

import datetime as dt
import json
import logging
import os
import sqlite3
import statistics
import subprocess
import threading
import time
from contextlib import closing, contextmanager
from typing import Any, Dict, Iterator, List, Optional, Sequence
from zoneinfo import ZoneInfo

from src.paths import repo_path

logger = logging.getLogger("data_status")
ET = ZoneInfo("America/New_York")
CRYPTO_OLD_S = 15 * 60
SIDE_PANEL_SESSIONS = 3         # filings, short volume and options volume arrive a day or two after the session
QUOTES_FROM = dt.time(9, 45)    # before this the feeds still return the previous session's option quotes
_REFRESH_LABEL = {"prices": "Stock prices", "options": "Options data"}
_lock = threading.Lock()
_running: Dict[str, float] = {}
_last_run: Dict[str, Dict[str, Any]] = {}
_finished = [0]


class RefreshBusy(RuntimeError):
    """The same refresh is already running, here or from another page."""


@contextmanager
def refreshing(kind: str) -> Iterator[None]:
    """Mark a refresh as running for every open page, refuse a second one, and remember how it ended."""
    with _lock:
        if kind in _running:
            raise RefreshBusy(f"{_REFRESH_LABEL.get(kind, kind)} are already being updated. This page will say when it is done.")
        _running[kind] = time.time()
    error = ""
    try:
        yield
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"[:200]
        raise
    finally:
        with _lock:
            _running.pop(kind, None)
            _last_run[kind] = {"at": time.time(), "error": error}
            _finished[0] += 1


def option_quotes_recordable(now: Optional[dt.datetime] = None) -> bool:
    """Whether a capture made now would hold today's quotes: a trading day, after the open has settled."""
    from src.data_quality import is_trading_day

    et = (now or dt.datetime.now(dt.timezone.utc)).astimezone(ET)
    return is_trading_day(et.date()) and et.time() >= QUOTES_FROM


def typical_chain_date(chain_db: str = "data/chain_archive.db", symbols: Optional[Sequence[str]] = None) -> Optional[str]:
    """The quote date of the middle symbol on the daily list. The newest date alone hides a run that saved one symbol."""
    full = repo_path(chain_db)
    if not os.path.isfile(full):
        return None
    if symbols is None:
        from src.alpha.options_for_shares import EXPANDED_CHAIN_UNIVERSE

        symbols = EXPANDED_CHAIN_UNIVERSE[:60]
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=5.0)) as con:
            days = [str(r[0])[:10] for s in dict.fromkeys(symbols)
                    if (r := con.execute("SELECT MAX(snap_date) FROM chain_snapshots WHERE symbol=?", (s,)).fetchone()) and r[0]]
    except sqlite3.Error:
        return None
    return statistics.median_low(days) if days else None


def _newest(db: str, sql: str) -> Optional[str]:
    full = repo_path(db)
    if not os.path.isfile(full):
        return None
    try:
        with closing(sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=2.0)) as con:
            row = con.execute(sql).fetchone()
        return str(row[0])[:10] if row and row[0] else None
    except sqlite3.Error:
        return None


def _macro_date(path: str = "data/macro_plumbing.json") -> Optional[str]:
    try:
        with open(repo_path(path), encoding="utf-8") as fh:
            raw = json.load(fh)
        stamp = str(raw.get("updated_at") or "")[:10]
        return stamp or dt.date.fromtimestamp(os.path.getmtime(repo_path(path))).isoformat()
    except (OSError, ValueError, AttributeError):
        return None


def _yields_date(path: str = "data/fred_cache.json") -> Optional[str]:
    try:
        with open(repo_path(path), encoding="utf-8") as fh:
            return str(json.load(fh)["T10Y2Y"]["obs"][-1][0])[:10]
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return None


def side_panel_dates() -> Dict[str, Optional[str]]:
    """The newest day in each side source that "Update options data" also refreshes."""
    return {
        "options volume": _newest("data/occ_oi.db", "SELECT MAX(trade_date) FROM occ_daily_oi"),
        "short volume": _newest("data/finra_flow.db", "SELECT MAX(trade_date) FROM regsho_daily"),
        "company filings": _newest("data/edgar_events.db", "SELECT MAX(fetched_at) FROM edgar_events"),
        "insider filings": _newest("data/insider_store.db", "SELECT MAX(as_of) FROM insider_rollup"),
        "VIX curve": _macro_date(),
    }


def _head() -> Optional[str]:
    try:
        r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo_path("."), capture_output=True, text=True, timeout=5)
        return r.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


_started_head = _head()


def _program_item() -> Optional[Dict[str, Any]]:
    now = _head()
    if not now or not _started_head or now == _started_head:
        return None
    return _item("program", "all", "act", "The program was updated after it was started",
                 "This window still runs the older version. Close it in the terminal (Ctrl+C) and start it again with: opt web")


def _item(key: str, scope: str, level: str, title: str, text: str, *, action: Optional[str] = None,
          button: str = "", wait: str = "", href: str = "") -> Dict[str, Any]:
    return {"key": key, "scope": scope, "level": level, "title": title, "text": text, "action": action, "button": button, "wait": wait,
            "href": href}


def _account_item() -> Optional[Dict[str, Any]]:
    from src.profile import account_is_default, load_profile

    if not account_is_default():
        return None
    prof = load_profile()
    return _item("account", "stocks", "note", "Your account size has not been entered",
                 f"Share counts and risk limits assume the built-in ${prof.tfsa_usd:,.0f} account and ${prof.risk_budget_usd:,.0f} "
                 "risk per trade, not yours.", button="Enter it", href="/desk#tab=book")


def _clock(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, tz=ET).strftime("%H:%M")


def _tried(kind: str) -> str:
    """What the last attempt from this program did, when the problem is still there after it."""
    last = _last_run.get(kind)
    if not last:
        return ""
    if last["error"]:
        return f" The update at {_clock(last['at'])} New York time failed: {last['error']}."
    return f" An update finished at {_clock(last['at'])} New York time and the source still did not have it."


def stock_items(banner: Dict[str, Any], *, recordable: bool, sides: Optional[Dict[str, Optional[str]]] = None,
                yields: Optional[str] = None) -> List[Dict[str, Any]]:
    """What the stock and option screens need, from the freshness verdict every badge uses."""
    from src.price_coverage import coverage_notes

    out: List[Dict[str, Any]] = []
    expected = banner["expected_session"]
    if banner["prices_need_update"]:
        gap, last = banner.get("ohlcv_sessions_behind"), banner.get("ohlcv_last")
        if gap is None:
            text = "No stock prices are stored on this computer yet, so the stock and option screens have nothing to work from."
        elif gap:
            text = (f"The newest close is {last} and {expected} is out ({gap} session{'s' if gap != 1 else ''} behind). Stock ideas, "
                    "odds, stops and share counts on every page use these prices.")
        else:
            text = "; ".join(coverage_notes(banner.get("coverage") or {})) + "."
        out.append(_item("prices", "stocks", "act", "Update stock prices before using this", text + _tried("prices"),
                         action="prices", button="Update prices", wait="usually 1 to 7 minutes"))
    if banner["alpha_need_update"]:
        gap, last = banner.get("chain_sessions_behind"), banner.get("chain_last")
        text = ("No option quotes are stored on this computer yet." if gap is None
                else f"The stored option quotes are from {last}, {gap} sessions behind {expected}. Premiums, spreads and costs come from them.")
        if recordable:
            out.append(_item("options", "stocks", "act", "Update option quotes before pricing an option", text + _tried("options"),
                             action="options", button="Update options data", wait="usually 3 to 6 minutes"))
        else:
            out.append(_item("options", "stocks", "act", "Option quotes are old",
                             text + " New ones can only be recorded on a trading day from 09:45 New York time. Until then tick "
                                    "Live CBOE on Check an idea, or read the price from your broker."))
    if yields and not banner["prices_need_update"] and sessions_behind(yields, expected) > SIDE_PANEL_SESSIONS:
        out.append(_item("yields", "stocks", "note", "Credit and yield-curve figures are old",
                         f"They are from {yields} and are updated together with the prices.{_tried('prices')}",
                         action="prices", button="Update prices", wait="usually 1 to 7 minutes"))
    behind = [f"{name} {day}" if day else f"{name} never" for name, day in (sides or {}).items()
              if day is None or sessions_behind(day, expected) > SIDE_PANEL_SESSIONS]
    if behind:
        out.append(_item("sides", "stocks", "note", "Some side panels are old", "Last updated: " + ", ".join(behind) + ".",
                         action="options", button="Update options data", wait="usually 3 to 6 minutes"))
    return out


def sessions_behind(day: str, expected: str) -> int:
    """Finished sessions after `day`, up to `expected`; 0 when it is current."""
    from src.data_quality import is_trading_day

    try:
        cur, end = dt.date.fromisoformat(day[:10]), dt.date.fromisoformat(expected[:10])
    except ValueError:
        return 99
    gap = 0
    while cur < end and gap < 99:
        cur += dt.timedelta(days=1)
        gap += is_trading_day(cur)
    return gap


def crypto_items(app: Any) -> List[Dict[str, Any]]:
    """What the crypto screens need: a scan at most fifteen minutes old, and every feed that scan relies on."""
    snap = getattr(app.desk, "last", None)
    if bool(getattr(app, "_refreshing", False)):
        return [] if snap is not None and app.desk.clock() - snap.asof_ms / 1000.0 <= CRYPTO_OLD_S else [
            _item("crypto", "crypto", "note", "Crypto market is being scanned",
                  "Prices appear when the scan ends: about a minute the first time, seconds after that.")]
    err = str(getattr(app, "_error", "") or "")
    failed = f" The last scan failed: {err}" if err else ""
    if snap is None:
        return [_item("crypto", "crypto", "act", "Scan the crypto market before using this",
                      "It has not been scanned since the program was started." + failed, action="scan", button="Scan now",
                      wait="about a minute the first time")]
    age = app.desk.clock() - snap.asof_ms / 1000.0
    if age > CRYPTO_OLD_S:
        when = f"{age / 60:.0f} minutes" if age < 7200 else f"{age / 3600:.0f} hours"
        return [_item("crypto", "crypto", "act", "Scan the crypto market before using this", f"Crypto prices are {when} old.{failed}",
                      action="scan", button="Scan now", wait="usually under a minute")]
    down = [str(p.name) for p in getattr(snap, "pipes", ()) if p.status == "error"]
    return [_item("crypto-feeds", "crypto", "note", "Part of the crypto scan is missing",
                  f"No answer from: {', '.join(down)}. Panels that use it are empty or older.", action="scan", button="Scan again",
                  wait="usually under a minute")] if down else []


def data_status(*, ohlcv_db: str = "data/equity_ohlcv.db", chain_db: str = "data/chain_archive.db", crypto_app: Any = None,
                now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Everything that needs a refresh, what is running now, and a stamp that changes when newer data has been stored."""
    from src.now_desk.positions import equity_marks
    from src.web_desk.freshness import build_freshness_banner

    spy = equity_marks(["SPY"], ohlcv_db).get("SPY")
    banner = build_freshness_banner(ohlcv_last=spy[1] if spy else None, chain_last=typical_chain_date(chain_db),
                                    ohlcv_db=ohlcv_db, now_utc=now)
    with _lock:
        running = [{"kind": k, "label": _REFRESH_LABEL.get(k, k), "since": _clock(t)} for k, t in _running.items()]
        done = _finished[0]
    items = stock_items(banner, recordable=option_quotes_recordable(now), sides=side_panel_dates(), yields=_yields_date())
    if crypto_app is not None:
        items += crypto_items(crypto_app)
    account = _account_item()
    if account:
        items.append(account)
    program = _program_item()
    busy = {r["kind"] for r in running}
    items = ([program] if program else []) + [i for i in items if i["action"] not in busy]
    return {
        "items": sorted(items, key=lambda i: i["level"] != "act"), "running": running, "expected_session": banner["expected_session"],
        "stamp": f"{banner['ohlcv_last']}|{banner['chain_last']}|{done}",
        "current": {"prices": banner["ohlcv_last"], "option_quotes": banner["chain_last"]},
    }


def terminal_lines(**kwargs: Any) -> List[str]:
    """The stock side of the same answer for the terminal desk; empty when nothing needs doing."""
    keys = {"prices": "press u", "options": "run: opt alpha archive-chains --limit 60"}
    return [f"{i['title']}. {i['text']}" + (f" To fix it, {keys[i['action']]}." if i["action"] in keys else "")
            for i in data_status(**kwargs)["items"]]


__all__ = ["RefreshBusy", "refreshing", "option_quotes_recordable", "typical_chain_date", "side_panel_dates", "sessions_behind",
           "stock_items", "crypto_items", "data_status", "terminal_lines"]
