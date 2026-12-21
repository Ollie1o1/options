"""BTC/ETH trend rule through IBIT and ETHA, on paper (docs/PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md)."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Optional

import pandas as pd
import pytest

from src.crypto_desk import btc_trend_study as bts
from src.crypto_desk import trend_etf_paper as te
from src.crypto_desk import trend_paper as tp

UTC = dt.timezone.utc


def _coin(drift: float, days: int = 200, first: dt.date = dt.date(2026, 9, 1)) -> pd.DataFrame:
    rows, px = [], 100.0
    for i in range(days):
        o, px = px, px * (1.0 + drift)
        rows.append({"open_time_ms": tp._ms(first + dt.timedelta(days=i)), "open": o, "high": max(o, px) * 1.01,
                     "low": min(o, px) * 0.99, "close": px})
    return pd.DataFrame(rows)


def _fund(days: int = 60, *, crash: Optional[dt.date] = None, drop: Optional[dt.date] = None) -> pd.DataFrame:
    from src.exchange_calendar import is_session

    rows: Dict[dt.date, Dict[str, float]] = {}
    d, px = dt.date(2026, 12, 28), 50.0
    for i in range(days):
        day = d + dt.timedelta(days=i)
        if not is_session("SPY", day) or day == drop:
            continue
        px += 0.1
        rows[day] = {"open": px, "high": px + 0.3, "low": px * (0.5 if day == crash else 0.995), "close": px + 0.05}
    return pd.DataFrame.from_dict(rows, orient="index")


def _run(db: str, now: dt.datetime, coin: pd.DataFrame, fund: pd.DataFrame) -> Dict[str, Any]:
    return te.record(now, db_path=db, coin_bars=lambda _c: coin, fund_bars=lambda _f: fund)


def _row(db: str, day: str = "2026-12-27", coin: str = "BTC") -> Dict[str, Any]:
    with te.connect(db) as conn:
        return dict(conn.execute("SELECT * FROM weeks WHERE signal_day=? AND coin=?", (day, coin)).fetchone())


def test_nothing_is_recorded_before_the_first_sunday_is_complete(tmp_path):
    got = _run(str(tmp_path / "e.db"), dt.datetime(2026, 12, 27, 23, 0, tzinfo=UTC), _coin(0.002), _fund())
    assert got["status"] == "before_first_signal"


def test_a_long_buys_the_first_open_and_sells_the_next_weeks_first_open(tmp_path):
    db, fund = str(tmp_path / "e.db"), _fund()
    _run(db, dt.datetime(2026, 12, 30, 1, 0, tzinfo=UTC), _coin(0.002), fund)
    assert _row(db)["status"] == "open" and _row(db)["entry_day"] == "2026-12-28"
    _run(db, dt.datetime(2027, 1, 5, 1, 0, tzinfo=UTC), _coin(0.002), fund)
    r = _row(db)
    assert (r["status"], r["exit_reason"], r["exit_day"], r["fund"]) == ("closed", "time", "2027-01-04", "IBIT")
    entry = float(fund.loc[dt.date(2026, 12, 28), "open"])
    out = float(fund.loc[dt.date(2027, 1, 4), "open"])
    assert r["exit_px"] == pytest.approx(out)
    assert r["gross"] == pytest.approx(bts.weight(entry, entry * r["stop_frac"]) * (out / entry - 1.0))


def test_the_stop_is_the_coins_own_and_only_fills_in_a_session(tmp_path):
    db = str(tmp_path / "e.db")
    _run(db, dt.datetime(2026, 12, 31, 1, 0, tzinfo=UTC), _coin(0.002), _fund(crash=dt.date(2026, 12, 29)))
    r = _row(db)
    assert r["status"] == "closed" and r["exit_reason"] == "stop" and r["exit_day"] == "2026-12-29"
    assert r["exit_px"] == pytest.approx(r["entry_px"] * (1.0 - r["stop_frac"]))
    assert -0.0101 < r["gross"] < -0.0099                   # one percent of the fund's half at the stop


def test_a_session_still_open_is_never_used(tmp_path):
    db = str(tmp_path / "e.db")
    _run(db, dt.datetime(2026, 12, 28, 18, 0, tzinfo=UTC), _coin(0.002), _fund())       # Monday 13:00 ET
    assert _row(db)["entry_px"] is None and _row(db)["status"] == "open"


def test_a_downtrend_is_a_finished_week_in_cash_that_never_asks_for_prices(tmp_path):
    db = str(tmp_path / "e.db")

    def boom(_f: str) -> pd.DataFrame:
        raise AssertionError("no price is needed in cash")

    te.record(dt.datetime(2026, 12, 30, tzinfo=UTC), db_path=db, coin_bars=lambda _c: _coin(-0.002), fund_bars=boom)
    assert _row(db)["side"] == "flat" and te.counts(db_path=db)["completed_weeks"] == 1
    assert te.counts(db_path=db)["long_weeks"] == 0


def test_a_missing_session_leaves_the_week_out_instead_of_filling_it(tmp_path):
    db, fund = str(tmp_path / "e.db"), _fund(drop=dt.date(2026, 12, 30))
    _run(db, dt.datetime(2027, 1, 5, 1, 0, tzinfo=UTC), _coin(0.002), fund)
    assert _row(db)["status"] == "open"
    _run(db, dt.datetime(2027, 1, 12, 1, 0, tzinfo=UTC), _coin(0.002), fund)
    assert _row(db)["status"] == "missing"
    c = te.counts(db_path=db)
    assert c["missing"] == 1 and c["completed_weeks"] == 1          # the second week is whole


def test_a_late_run_gives_the_same_week_as_an_evening_one(tmp_path):
    a, b, fund, coin = str(tmp_path / "a.db"), str(tmp_path / "b.db"), _fund(), _coin(0.002)
    for day in range(28, 41):
        _run(a, dt.datetime(2026, 12, 1, 1, 40, tzinfo=UTC) + dt.timedelta(days=day), coin, fund)
    _run(b, dt.datetime(2027, 1, 9, 1, 40, tzinfo=UTC), coin, fund)
    drop = ("recorded_utc",)
    assert {k: v for k, v in _row(a).items() if k not in drop} == {k: v for k, v in _row(b).items() if k not in drop}


def test_the_read_is_locked_and_needs_its_sample(tmp_path):
    db = str(tmp_path / "e.db")
    with pytest.raises(te.ReadLocked):
        te.read(dt.date(2027, 3, 1), db_path=db)
    _run(db, dt.datetime(2027, 1, 5, 1, 0, tzinfo=UTC), _coin(0.002), _fund())
    got = te.read(dt.date(2027, 1, 6), db_path=db, interim=True)
    assert got["verdict"] == "WAITING_SAMPLE" and "mean_weekly" not in got and "t" not in got


def test_a_full_sample_is_read_net_of_costs(tmp_path):
    db = str(tmp_path / "e.db")
    _run(db, dt.datetime(2027, 4, 20, 1, 0, tzinfo=UTC), _coin(0.002, days=260), _fund(days=130))
    got = te.read(dt.date(2027, 6, 1), db_path=db)
    assert got["weeks"] >= te.MIN_WEEKS and got["verdict"] in ("PASS", "FAIL")
    assert got["mean_weekly_2x"] < got["mean_weekly"]


def test_counts_never_carry_a_result():
    assert not any(w in str(sorted(te.counts.__annotations__)) for w in ("pnl",))
    import inspect

    src = inspect.getsource(te.counts) + inspect.getsource(te.main)
    assert not any(w in src for w in ("gross", "mean_weekly", "exit_px"))
