"""A dated, outcome-selected teaching example read from local historical caches."""
from __future__ import annotations

import datetime as dt
from contextlib import closing
from pathlib import Path

import pandas as pd

from src.data_quality import holiday_calendar_covers, is_trading_day
from src.paths import repo_path

from .expiry_replay import ReplayMark, ReplayQuote, _connect, _number

OPRA_DB = "data/databento_opra.db"
INTRADAY_DIR = "data/intraday"
_SYMBOL = "SPY"
_SESSIONS = ("2026-02-04", "2026-02-11")
LESSONS = {
    "Shares rose while one call lost value": (688, ("2026-02-17", "2026-03-06"), _SESSIONS[1]),
    "The bid–ask gap changed the result": (689, ("2026-02-27", "2026-03-06"), _SESSIONS[1]),
    "A missing quote leaves a gap": (688, ("2026-02-17", "2026-03-06"), "2026-02-05"),
}
_SOURCE = "OPRA consolidated quotes"
_CLOCK = "15:45"


def worked_example() -> tuple[tuple[ReplayQuote, ...], tuple[ReplayMark, ...], str]:
    """Small excerpt of the fixed OPRA/Alpaca lesson so it also works without the bulk caches."""
    entry, comparison = _SESSIONS
    entry_at, comparison_at = f"{entry}T20:45:00Z", f"{comparison}T20:45:00Z"
    quotes = (
        ReplayQuote("SPY", entry, "SPY260217C00688000", "call", "2026-02-17", 13, 688, 8.33, 8.36,
                    _SOURCE, entry_at, None, 687.82),
        ReplayQuote("SPY", entry, "SPY260306C00688000", "call", "2026-03-06", 30, 688, 13.57, 13.61,
                    _SOURCE, entry_at, None, 687.82),
    )
    marks = (
        ReplayMark(comparison, "2026-02-17", "Archived quote", 692.50, 7.32, 7.40, snapshot_at=comparison_at),
        ReplayMark(comparison, "2026-03-06", "Archived quote", 692.50, 13.93, 14.06, snapshot_at=comparison_at),
    )
    return quotes, marks, comparison


def load_historical_example(
    lesson: str, *, opra_db: str = OPRA_DB, intraday_dir: str = INTRADAY_DIR,
) -> tuple[tuple[ReplayQuote, ...], tuple[ReplayMark, ...]]:
    """Resolve an expired, fixed pair and the last stock minute ending at each snapshot."""
    entry = dt.date.fromisoformat(_SESSIONS[0])
    end = dt.date.fromisoformat(_SESSIONS[1])
    strike_value, expirations, _ = LESSONS[lesson]
    legs = tuple((f"{_SYMBOL}{dt.date.fromisoformat(expiry):%y%m%d}C{strike_value * 1000:08d}", expiry) for expiry in expirations)
    bars = pd.read_parquet(Path(repo_path(intraday_dir)) / _SYMBOL / f"{entry:%Y-%m}.parquet", columns=["t", "c"])
    stamps = pd.to_datetime(bars["t"], utc=True, errors="coerce")
    stocks: dict[str, float] = {}
    for day in _SESSIONS:
        clock = pd.Timestamp(f"{day} {_CLOCK}", tz="America/New_York")
        matches = bars.loc[stamps == clock - pd.Timedelta(minutes=1), "c"]
        price = _number(matches.iloc[0]) if len(matches) == 1 else None
        if price is None or price <= 0:
            raise ValueError("The matching stock bar is missing")
        stocks[day] = price

    with closing(_connect(opra_db)) as conn:
        rows = conn.execute(
            "SELECT date,ts_event,contract,expiration,strike,bid,ask FROM opra_chain "
            "WHERE symbol=? AND date IN (?,?) AND clock_et=? AND contract IN (?,?) "
            "AND dataset='OPRA.PILLAR' AND schema='cbbo-1m' AND LOWER(type)='call'",
            (_SYMBOL, *_SESSIONS, _CLOCK, legs[0][0], legs[1][0]),
        ).fetchall()
    quotes_by_key = {(day, contract): (stamp, expiry, strike, bid, ask) for day, stamp, contract, expiry, strike, bid, ask in rows}
    quotes = []
    marks = []
    for contract, expiry in legs:
        for i in range((end - entry).days + 1):
            date = entry + dt.timedelta(days=i)
            day = date.isoformat()
            if day not in stocks:
                if holiday_calendar_covers(date.year) and is_trading_day(date):
                    marks.append(ReplayMark(day, expiry, "No snapshot in this example"))
                continue
            stamp, stored_expiry, strike, raw_bid, raw_ask = quotes_by_key.get((day, contract), (None,) * 5)
            bid, ask = _number(raw_bid), _number(raw_ask)
            clock = pd.Timestamp(f"{day} {_CLOCK}", tz="America/New_York")
            if (stored_expiry != expiry or strike != strike_value or bid is None or ask is None or not 0 < bid <= ask
                    or pd.Timestamp(stamp) != clock):
                raise ValueError("The matching OPRA snapshot is missing or unusable")
            if date == entry:
                quotes.append(ReplayQuote(
                    _SYMBOL, day, contract, "call", expiry, (dt.date.fromisoformat(expiry) - entry).days,
                    float(strike_value), bid, ask, _SOURCE, str(stamp), None, stocks[day],
                ))
            marks.append(ReplayMark(day, expiry, "Entry snapshot" if date == entry else "Archived quote",
                                    stocks[day], bid, ask, snapshot_at=str(stamp)))
    return tuple(quotes), tuple(sorted(marks, key=lambda mark: (mark.day, mark.expiration)))
