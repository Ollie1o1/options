"""Which days a symbol's own exchange trades: New York by default, Toronto for `.TO` symbols.

New York uses the maintained list in `src/data_quality.py`. Toronto's closures follow fixed rules, so they are
computed. Checked 2026-12-13 against the ten `.TO` funds in `data/equity_ohlcv.db`: from 2008 (when Ontario's Family
Day began) to 2026-12-10 the stored bars match this calendar exactly, apart from two days in July 2010 for one fund.
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from typing import Union

from src.data_quality import is_trading_day

Day = Union[str, dt.date]


def _date(day: Day) -> dt.date:
    return dt.date.fromisoformat(day) if isinstance(day, str) else day


def _nth_monday(year: int, month: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    return first + dt.timedelta(days=-first.weekday() % 7 + 7 * (n - 1))


def _good_friday(year: int) -> dt.date:
    """Two days before Easter Sunday (the anonymous Gregorian computation)."""
    a, (b, c) = year % 19, divmod(year, 100)
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (a + 11 * h + 22 * m) // 451
    month, day = divmod(h + m - 7 * n + 114, 31)
    return dt.date(year, month, day + 1) - dt.timedelta(days=2)


def _monday_if_weekend(day: dt.date) -> dt.date:
    return day + dt.timedelta(days={5: 2, 6: 1}.get(day.weekday(), 0))


@lru_cache(maxsize=None)
def toronto_holidays(year: int) -> frozenset[dt.date]:
    victoria = dt.date(year, 5, 24)
    victoria -= dt.timedelta(days=victoria.weekday())         # the Monday on or before May 24
    christmas = _monday_if_weekend(dt.date(year, 12, 25))
    boxing = _monday_if_weekend(dt.date(year, 12, 26))
    if boxing <= christmas:
        boxing = christmas + dt.timedelta(days=1)
    return frozenset({
        _monday_if_weekend(dt.date(year, 1, 1)), _nth_monday(year, 2, 3), _good_friday(year), victoria,
        _monday_if_weekend(dt.date(year, 7, 1)), _nth_monday(year, 8, 1), _nth_monday(year, 9, 1),
        _nth_monday(year, 10, 2), christmas, boxing,
    })


def is_toronto(symbol: str) -> bool:
    return symbol.upper().endswith(".TO")


def is_session(symbol: str, day: Day) -> bool:
    """True when the exchange `symbol` trades on is open that day."""
    when = _date(day)
    if is_toronto(symbol):
        return when.weekday() < 5 and when not in toronto_holidays(when.year)
    return is_trading_day(when)


def last_session(symbol: str, through: Day) -> str:
    """The symbol's newest session on or before `through`."""
    when = _date(through)
    while not is_session(symbol, when):
        when -= dt.timedelta(days=1)
    return when.isoformat()


def previous_session(symbol: str, before: Day) -> str:
    """The symbol's newest session strictly before `before`."""
    return last_session(symbol, _date(before) - dt.timedelta(days=1))


def sessions(symbol: str, start: Day, end: Day) -> set[str]:
    """Every session of the symbol's exchange from `start` to `end`, both included."""
    first, last = _date(start), _date(end)
    return {d.isoformat() for d in (first + dt.timedelta(days=i) for i in range((last - first).days + 1))
            if is_session(symbol, d)}
