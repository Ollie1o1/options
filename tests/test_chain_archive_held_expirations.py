"""The fallback chain fetch keeps quoting every expiration a study is holding.

On 2026-11-25 the selector study entered bull puts expiring 2026-12-24. The yfinance fallback keeps the six
expirations nearest to fixed DTE targets, the choice rotated the next session, and the legs were never quoted
again: 12 marks `missing_leg`, including the 21-DTE exit mark on 2026-12-03.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path
from typing import List
from unittest.mock import MagicMock, patch

import pandas as pd

from src import chain_archive

TODAY = dt.date.today()


def _exp(days: int) -> str:
    return (TODAY + dt.timedelta(days=days)).isoformat()


def _ticker(expirations: List[str], requested: List[str]) -> MagicMock:
    tkr = MagicMock()
    tkr.history.return_value = pd.DataFrame({"Close": [100.0]})
    tkr.options = tuple(expirations)

    def chain(exp: str) -> MagicMock:
        requested.append(exp)
        frame = pd.DataFrame([{"strike": 95.0, "bid": 1.0, "ask": 1.1, "openInterest": 10, "volume": 1,
                               "contractSymbol": f"X{exp}P95", "impliedVolatility": 0.3}])
        out = MagicMock()
        out.calls, out.puts = frame.iloc[0:0], frame
        return out
    tkr.option_chain.side_effect = chain
    return tkr


def _fetch(expirations: List[str], keep: List[str]) -> List[str]:
    requested: List[str] = []
    with patch("yfinance.Ticker", return_value=_ticker(expirations, requested)), \
            patch("src.radar.wide_spread_rule.risk_free_rate", return_value=(0.04, "test")), \
            patch("src.structure.chain_data.cached_dividend_yield", return_value=0.0):
        chain_archive.fetch_yfinance_chain("XYZ", keep_expirations=keep)
    return requested


def test_a_held_expiration_is_quoted_even_when_the_targets_skip_it() -> None:
    listed = [_exp(d) for d in (3, 8, 15, 21, 29, 36, 43, 50, 64, 78, 92, 106, 113)]
    chosen_by_targets = _fetch(listed, keep=[])
    assert _exp(21) not in chosen_by_targets and len(chosen_by_targets) == 6
    assert _exp(21) in _fetch(listed, keep=[_exp(21)])


def test_a_held_expiration_the_provider_no_longer_lists_is_not_invented() -> None:
    listed = [_exp(d) for d in (3, 8, 15, 29, 36, 43, 50, 64, 78, 92, 106, 113)]
    assert _exp(21) not in _fetch(listed, keep=[_exp(21)])


def test_study_expirations_reads_open_selector_entries(tmp_path: Path) -> None:
    db = tmp_path / "selector.db"
    with sqlite3.connect(db) as con:
        con.execute("CREATE TABLE entries (entry_id INTEGER, symbol TEXT, expiration TEXT)")
        con.executemany("INSERT INTO entries VALUES (?,?,?)",
                        [(1, "SPY", "2026-12-24"), (2, "SPY", "2026-12-24"), (3, "QQQ", "2026-11-20")])
    held = chain_archive.study_expirations("2026-12-03", db_path=str(db))
    assert held == {"SPY": ["2026-12-24"]}
    assert chain_archive.study_expirations("2026-12-03", db_path=str(tmp_path / "absent.db")) == {}
