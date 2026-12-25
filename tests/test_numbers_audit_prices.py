"""Price gaps and old prices found in the 2026-12-24 numbers audit: each test fails on the code as it was then.

On 2026-12-23 Yahoo answered with 12-21 and 12-23 but no 12-22 for every New York symbol. The later bar was stored,
the tickers counted as current, and every average, RSI and volatility that crossed the day was wrong.
"""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import patch

import pytest

from src.breakout import refresh
from src.breakout.data import load_series
from src.price_coverage import clear_cache, coverage_notes, price_coverage, tickers_with_holes

UTC = dt.timezone.utc
WED_NIGHT = dt.datetime(2026, 12, 24, 0, 15, tzinfo=UTC)          # 19:15 ET on 2026-12-23
MON, TUE, WED = "2026-12-21", "2026-12-22", "2026-12-23"
BEFORE = ["2026-12-16", "2026-12-17", "2026-12-18", MON]


def _bars(days: List[str]) -> List[Dict[str, Any]]:
    out = []
    for d in days:
        px = 100.0 + int(d[-2:])
        out.append({"date": d, "close": px, "high": px + 1, "low": px - 1, "volume": 1000.0,
                    "source_close": px, "dividend": 0.0, "split": 0.0})
    return out


def _run(db: str, symbols: List[str], fetch: Any, now: dt.datetime = WED_NIGHT) -> Dict[str, Any]:
    return refresh.refresh_universe(db, symbols, now=now, fetcher=fetch, pause=0)


def _seed(db: str, symbols: List[str], days: Optional[List[str]] = None) -> None:
    days = days or BEFORE
    last = dt.date.fromisoformat(days[-1])
    _run(db, symbols, lambda s, start: _bars(days), dt.datetime(last.year, last.month, last.day, 23, 30, tzinfo=UTC))


def test_a_skipped_day_is_asked_for_again_and_then_holds_back_the_later_bar(tmp_path: Any) -> None:
    db = str(tmp_path / "p.db")
    _seed(db, ["SPY"])
    asked: List[str] = []
    out = _run(db, ["SPY"], lambda s, start: asked.append(s) or _bars([*BEFORE, WED]))
    row = out["symbols"]["SPY"]
    assert asked == ["SPY", "SPY"]
    assert row["status"] == "stale" and row["skipped"] == TUE and TUE in row["error"] and not out["complete"]
    assert load_series(db, "SPY").dates[-1] == MON


def test_the_second_answer_is_used_when_it_has_the_day(tmp_path: Any) -> None:
    db = str(tmp_path / "p.db")
    _seed(db, ["SPY"])
    answers = iter([_bars([*BEFORE, WED]), _bars([*BEFORE, TUE, WED])])
    out = _run(db, ["SPY"], lambda s, start: next(answers))
    assert out["complete"] and out["symbols"]["SPY"]["error"] is None
    assert load_series(db, "SPY").dates[-3:] == [MON, TUE, WED]


def test_a_stock_halted_for_more_than_a_week_is_not_stuck(tmp_path: Any) -> None:
    db = str(tmp_path / "p.db")
    _seed(db, ["HALT"], ["2026-12-01", "2026-12-02", "2026-12-03"])
    later = ["2026-12-15", "2026-12-16", "2026-12-17", "2026-12-18", MON, TUE, WED]
    out = _run(db, ["HALT"], lambda s, start: _bars(["2026-12-01", "2026-12-02", "2026-12-03", *later]))
    assert load_series(db, "HALT").dates[-1] == WED and out["symbols"]["HALT"]["status"] == "quality_review"


@pytest.mark.parametrize("field, day, full", [
    ("volume", MON, False), ("high", MON, False), ("close", MON, True), ("volume", "2026-12-17", True),
])
def test_only_a_real_revision_downloads_the_whole_history_again(tmp_path: Any, field: str, day: str, full: bool) -> None:
    db = str(tmp_path / "p.db")
    _seed(db, ["SPY"])
    starts: List[Optional[str]] = []

    def fetch(s: str, start: Optional[str]) -> List[Dict[str, Any]]:
        starts.append(start)
        rows = _bars([*BEFORE, TUE, WED])
        next(r for r in rows if r["date"] == day)[field] += 0.5
        return rows
    out = _run(db, ["SPY"], fetch)
    assert (None in starts) is full and out["complete"]
    with closing(sqlite3.connect(db)) as con:
        stored = con.execute(f"SELECT {field} FROM ohlcv WHERE date=?", (day,)).fetchone()[0]
    assert stored == next(r for r in _bars([day]))[field] + 0.5         # the correction itself is always kept


def test_a_page_reading_the_table_does_not_end_the_refresh(tmp_path: Any) -> None:
    from src.breakout.data import _conn

    with closing(_conn(str(tmp_path / "p.db"))) as con:
        assert con.execute("PRAGMA busy_timeout").fetchone()[0] >= 60_000


def _store(db: str, days_by_ticker: Dict[str, List[str]]) -> None:
    for tk, days in days_by_ticker.items():
        _seed(db, [tk], days)


def test_a_stored_gap_is_found_named_and_makes_the_prices_need_an_update(tmp_path: Any) -> None:
    from src.web_desk.freshness import build_freshness_banner

    clear_cache()
    db = str(tmp_path / "p.db")
    _store(db, {"SPY": [*BEFORE, WED], "AAPL": [*BEFORE, WED], "MSFT": [*BEFORE, TUE, WED]})
    assert tickers_with_holes(WED, ohlcv_db=db) == {"SPY": [TUE], "AAPL": [TUE]}
    cov = price_coverage(WED, ohlcv_db=db, priority=["SPY"])
    assert cov["missing_sessions"] == [TUE] and cov["holes"] == {TUE: 2} and cov["with_holes"] == 2
    note = coverage_notes(cov)[-1]
    assert "left out 2026-12-22 (2 tickers)" in note and "No prices were published" not in note
    banner = build_freshness_banner(ohlcv_last=WED, chain_last=WED, coverage=cov, now_utc=WED_NIGHT)
    assert banner["prices_need_update"] and banner["level"] != "FRESH" and TUE in banner["detail"]


def test_one_halted_stock_does_not_call_the_whole_table_out_of_date(tmp_path: Any) -> None:
    clear_cache()
    db = str(tmp_path / "p.db")
    names = {f"S{i:02d}": [*BEFORE, TUE, WED] for i in range(20)}
    _store(db, {"SPY": [*BEFORE, TUE, WED], **names, "HALT": [*BEFORE, WED]})
    cov = price_coverage(WED, ohlcv_db=db, priority=["SPY"])
    assert cov["missing_sessions"] == [] and cov["with_holes"] == 1


def test_the_refresh_asks_again_for_a_ticker_that_has_the_newest_close_but_a_gap(tmp_path: Any) -> None:
    from src.radar import live_options

    db = str(tmp_path / "p.db")
    _store(db, {"SPY": [*BEFORE, WED], "MSFT": [*BEFORE, TUE, WED]})
    asked: List[str] = []
    real = refresh.refresh_universe

    def fake(path: str, chunk: List[str], *, through: str, pause: float) -> Dict[str, Any]:
        asked.extend(chunk)
        return real(path, chunk, through=through, pause=0, now=WED_NIGHT, fetcher=lambda s, start: _bars([*BEFORE, TUE, WED]))
    with patch.object(refresh, "refresh_universe", fake):
        res = live_options.refresh_local_prices(db, through=WED)
    assert asked == ["SPY"] and res["holes_filled"] == 1 and res["holes_left"] == 0
    with closing(sqlite3.connect(db)) as con:
        assert con.execute("SELECT COUNT(*) FROM ohlcv WHERE date=?", (TUE,)).fetchone()[0] == 2


# ── Orders are never listed from old prices ──────────────────────────────

@pytest.mark.parametrize("extra, guard, want", [
    ({"prices_stale": True}, "OK", "STALE"), ({}, "PAUSE", "PAUSE"), ({}, "REVIEW", "REVIEW"), ({"due": False}, "OK", "HOLD"),
])
def test_no_order_is_listed_unless_there_is_something_to_do(extra: Dict[str, Any], guard: str, want: str) -> None:
    from src.core_sleeve import build_today_answer

    order = {"action": "BUY", "ticker": "XLE", "delta_shares": 10.0, "delta_usd": 600.0, "spot": 60.0}
    reb = {"orders": [order], "due": True, "account_usd": 5000.0, "prices_as_of": "2026-12-18", **extra}
    prof = SimpleNamespace(tfsa_usd=5000.0, core_holdings={"XLE": 1.0}, cash_etf="SGOV")
    ans = build_today_answer(reb, {"state": guard}, prof)
    assert ans["state"] == want and ans["orders"] == []
    ready = build_today_answer({**reb, "prices_stale": False, "due": True}, {"state": "OK"}, prof)
    assert ready["state"] == "REBALANCE" and len(ready["orders"]) == 1


@pytest.mark.parametrize("behind, stale", [(0, False), (1, False), (2, True), (4, True)])
def test_prices_are_stale_after_two_finished_sessions_not_five_days(behind: int, stale: bool) -> None:
    from src.equity_playbooks import rebalance as rb

    alloc = [{"ticker": "XLE", "target_weight": 0.3, "spot": 60.0, "as_of": "2026-12-18"}]
    with patch.object(rb, "_sessions_behind", return_value=behind):
        assert rb.compute_tfsa_rebalance(alloc, account_usd=5000.0).prices_stale is stale


def test_sessions_behind_skips_weekends_and_holidays() -> None:
    from src.equity_playbooks import rebalance as rb

    with patch.object(refresh, "completed_session", return_value="2026-12-28"):
        assert rb._sessions_behind("2026-12-24") == 1               # 12-25 is a holiday, then a weekend
        assert rb._sessions_behind("2026-12-22") == 3
        assert rb._sessions_behind("2026-12-28") == 0
