"""One collection path for the research CLI and existing maintenance scheduler."""
from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path
from typing import Optional
from zoneinfo import ZoneInfo

from src.breakout.data import DEFAULT_DB
from src.breakout.refresh import OVERLAP_DAYS, completed_session, inactive_ohlcv_tickers, refresh_universe
from src.exchange_calendar import is_toronto, last_session, sessions
from src.paths import repo_path
from src.price_coverage import fetch_order
from .coverage import snapshot, write_report


def awaiting(prices_path: str, symbols: list[str], through: Optional[str]) -> list[str]:
    """The symbols whose prices for `through` still have to be fetched.

    A symbol is done when its last accepted answer came after that day's 18:00 ET cutoff, its newest bar is the
    session's, and none of the last `OVERLAP_DAYS` days' sessions is missing. The next session asks for every symbol
    again, so provider corrections are still found. Anything unreadable counts as not done.
    """
    if through is None or not Path(prices_path).is_file():
        return list(symbols)
    day = date.fromisoformat(through)
    cutoff = datetime.combine(day, time(18), ZoneInfo("America/New_York")).astimezone(timezone.utc)
    window = (day - timedelta(days=OVERLAP_DAYS)).isoformat()
    try:
        with closing(sqlite3.connect(Path(prices_path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
            answered = dict(con.execute("SELECT ticker,last_success FROM price_state").fetchall())
            held = {tk: (first, last, recent) for tk, first, last, recent in con.execute(
                "SELECT ticker,MIN(date),MAX(date),SUM(date>=?) FROM ohlcv GROUP BY ticker", (window,))}
    except sqlite3.Error:
        return list(symbols)
    expected = {toronto: sorted(sessions(".TO" if toronto else "SPY", window, day)) for toronto in (False, True)}

    def done(symbol: str) -> bool:
        if symbol not in answered or symbol not in held:
            return False
        first, last, recent = held[symbol]
        try:
            stamp = datetime.fromisoformat(answered[symbol])
        except (TypeError, ValueError):
            return False
        if stamp.tzinfo is None or stamp < cutoff or last != last_session(symbol, day):
            return False
        return recent >= sum(d >= first for d in expected[is_toronto(symbol)])
    return [s for s in symbols if not done(s)]


def collect(*, config_path: str = repo_path("configs/discovery_research_v1.json"),
            prices_path: str = DEFAULT_DB, news_path: str = repo_path("data/news_archive.db"),
            analysts_path: str = repo_path("data/estimates_archive.db"),
            output_dir: str = repo_path("reports/discovery"), update: bool = True,
            now: Optional[datetime] = None) -> dict:
    spec = json.loads(Path(config_path).read_text(encoding="utf-8"))
    explicit = [str(s).upper() for s in spec["universe"]]
    explicit_set = set(explicit)
    symbols = list(explicit)
    excluded_inactive: list[str] = []
    # Keep collecting existing active symbols instead of silently shrinking their history,
    # while skipping known delisted/acquired symbols and stale <=2-row delisted stubs.
    if Path(prices_path).exists():
        try:
            through = completed_session(now)
            inactive = inactive_ohlcv_tickers(prices_path, through=through)
            with closing(sqlite3.connect(Path(prices_path).resolve().as_uri() + "?mode=ro", uri=True)) as con:
                stored = [str(r[0]).upper() for r in con.execute("SELECT DISTINCT ticker FROM ohlcv ORDER BY ticker") if r[0]]
            excluded_inactive = sorted(tk for tk in stored if tk in inactive and tk not in explicit_set)
            active_extra = [tk for tk in stored if tk not in inactive or tk in explicit_set]
            symbols = list(dict.fromkeys(symbols + active_extra))
        except sqlite3.Error:
            # The coverage reader reports the actual schema/read error as
            # unknown, including when an existing file has no price table.
            pass
    result = None
    if update:
        # A later run the same evening asks only for what is still missing. The core sleeve's ETFs and anything held
        # come first, so a run that is cut short leaves out the tickers that matter least.
        waiting = fetch_order(awaiting(prices_path, symbols, completed_session(now)))
        result = (refresh_universe(prices_path, waiting, now=now) if waiting or not symbols else
                  {"through": completed_session(now), "symbols": {}, "complete": True, "inserted": 0, "revised": 0})
        result["already_current"] = len(symbols) - len(waiting)
    coverage = snapshot(prices_path, news_path, analysts_path, symbols, spec["evaluation"]["start"], now)
    if result is not None:
        coverage["collection"] = result
    write_report(coverage, output_dir)
    prices = coverage["prices"]
    covered = not prices.get("error") and bool(prices["symbols"]) and not any(row["retry"] for row in prices["symbols"])
    return {"complete": covered and (result is None or result["complete"]),
            "coverage": coverage, "collection": result, "excluded_inactive": excluded_inactive}


def due(state: dict, now: datetime) -> bool:
    from zoneinfo import ZoneInfo
    from src.data_quality import holiday_calendar_covers, is_trading_day
    et = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=et) if now.tzinfo is None else now.astimezone(et)
    return (local.hour >= 18 and holiday_calendar_covers(local.year) and is_trading_day(local) and
            state.get("last_discovery_prices") != local.date().isoformat())
