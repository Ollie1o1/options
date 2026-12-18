"""Long BTC/ETH trend paper book (docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.crypto_desk import btc_trend_study as bts
from src.crypto_desk import trend_paper as tp

DAY = tp.DAY_MS


def _bars(first: dt.date, days: int, *, drift: float, crash_on: dt.date | None = None) -> pd.DataFrame:
    rows, px = [], 100.0
    for i in range(days):
        day = first + dt.timedelta(days=i)
        o = px
        px = px * (1.0 + drift)
        low = o * 0.99
        if crash_on is not None and day == crash_on:
            low = o * 0.5
        rows.append({"open_time_ms": tp._ms(day), "open": o, "high": max(o, px) * 1.01, "low": min(low, px),
                     "close": px})
    return pd.DataFrame(rows)


def test_uptrend_enters_long_and_closes_on_time(tmp_path):
    db = str(tmp_path / "t.db")
    bars = _bars(dt.date(2026, 8, 1), 160, drift=0.002)
    now = dt.datetime(2026, 12, 29, 1, 0, tzinfo=dt.timezone.utc)       # after Monday 12-28 opened
    got = tp.record(now, db_path=db, bars_loader=lambda _c: bars)
    assert got["status"] == "recorded" and got["signals"] == 2 * len(tp.COINS)
    with tp.connect(db) as conn:
        first = dict(conn.execute("SELECT * FROM weeks WHERE signal_day='2026-12-20' AND coin='BTC'").fetchone())
    assert first["side"] == "long" and first["status"] == "closed" and first["exit_reason"] == "time"
    week = [r for r in bars.to_dict("records") if tp._ms(dt.date(2026, 12, 21)) <= r["open_time_ms"]
            <= tp._ms(dt.date(2026, 12, 27))]
    nxt = float(bars.loc[bars["open_time_ms"] == tp._ms(dt.date(2026, 12, 28)), "open"].iloc[0])
    want = bts.trade(1, week, next_open=nxt, stop_dist=first["stop_dist"])
    assert first["long_gross"] == pytest.approx(want.gross) and first["long_cost"] == pytest.approx(want.cost)
    c = tp.counts(db_path=db)
    assert c["completed_weeks"] == 1 and c["long_weeks"] == 1


def test_stop_closes_mid_week(tmp_path):
    db = str(tmp_path / "t.db")
    bars = _bars(dt.date(2026, 8, 1), 145, drift=0.002, crash_on=dt.date(2026, 12, 22))
    now = dt.datetime(2026, 12, 23, 1, 0, tzinfo=dt.timezone.utc)
    tp.record(now, db_path=db, bars_loader=lambda _c: bars)
    with tp.connect(db) as conn:
        row = dict(conn.execute("SELECT * FROM weeks WHERE coin='ETH'").fetchone())
    assert row["status"] == "closed" and row["exit_reason"] == "stop" and row["long_gross"] < 0


def test_downtrend_is_flat_and_read_is_locked(tmp_path):
    db = str(tmp_path / "t.db")
    bars = _bars(dt.date(2026, 8, 1), 160, drift=-0.002)
    tp.record(dt.datetime(2026, 12, 29, 1, 0, tzinfo=dt.timezone.utc), db_path=db, bars_loader=lambda _c: bars)
    with tp.connect(db) as conn:
        sides = {r[0] for r in conn.execute("SELECT side FROM weeks")}
    assert sides == {"flat"}
    with pytest.raises(tp.ReadLocked):
        tp.read(dt.date(2027, 1, 10), db_path=db)
    r = tp.read(dt.date(2027, 1, 10), db_path=db, interim=True)
    assert r["verdict"] == "WAITING_SAMPLE" and "t" not in r


def test_nothing_before_the_first_signal(tmp_path):
    got = tp.record(dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc), db_path=str(tmp_path / "t.db"),
                    bars_loader=lambda _c: pd.DataFrame())
    assert got["status"] == "before_first_signal"


def test_read_with_a_full_sample_on_synthetic_weeks(tmp_path):
    db = str(tmp_path / "t.db")
    with tp.connect(db) as conn:
        for i in range(14):
            day = (tp.FIRST_SIGNAL + dt.timedelta(days=7 * i)).isoformat()
            for coin in tp.COINS:
                gross = 0.004 if i % 3 else -0.006
                conn.execute("INSERT INTO weeks (signal_day, coin, side, stop_dist, entry_px, status, exit_reason,"
                             " long_gross, long_cost, long_financing, recorded_utc) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (day, coin, "long" if i % 2 == 0 or coin == "BTC" else "flat", 5.0, 100.0, "closed",
                              "time", gross, 0.0002, 0.0001, "x"))
    r = tp.read(dt.date(2027, 6, 1), db_path=db)
    assert r["weeks"] == 14 and r["active_weeks"] == 14 and r["verdict"] in ("PASS", "FAIL")
    assert r["mean_weekly_2x"] < r["mean_weekly"]
