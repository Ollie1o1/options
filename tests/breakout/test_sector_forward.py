import datetime as dt
import sqlite3
from contextlib import closing

import pytest

from src.breakout import sector_forward as study
from src.data_quality import is_trading_day


def test_forward_study_uses_completed_week_and_waits_for_five_closes(tmp_path):
    market = str(tmp_path / "market.db")
    db = str(tmp_path / "research.db")
    dates = [dt.date(2026, 6, 1) + dt.timedelta(days=i) for i in range(192)]
    with closing(sqlite3.connect(market)) as conn, conn:
        conn.execute("CREATE TABLE ohlcv(ticker,date,close,PRIMARY KEY(ticker,date))")
        for day in dates:
            if is_trading_day(day):
                conn.executemany("INSERT INTO ohlcv VALUES (?,?,?)", [
                    (symbol, day.isoformat(), 102.0 if day == dt.date(2026, 12, 3) and symbol == "ABC" else 100.0)
                    for symbol in ("SPY", "ABC", "XLK")
                ])
    protocol = {"members": {"ABC": "XLK"}, "baseline": [.3] * 9, "sector_relative": [.4] * 18}
    assert study.record("2026-11-30", protocol, prices_db=market, db_path=db)["new_observations"] == 1
    assert study.record("2026-11-30", protocol, prices_db=market, db_path=db)["new_observations"] == 0
    assert study.record("2026-12-04", protocol, prices_db=market, db_path=db)["settled"] == 0
    assert study.record("2026-12-07", protocol, prices_db=market, db_path=db)["settled"] == 1
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT hit FROM sector_observations WHERE day='2026-11-30'").fetchone() == (1,)
    result = study.progress(db_path=db, today="2026-12-07")
    assert result["weeks_resolved"] == 1 and not result["ready"] and "skill" not in result
    with pytest.raises(ValueError, match="frozen sector study"):
        study.record("2026-12-07", {**protocol, "baseline": [.35] * 9}, prices_db=market, db_path=db)


def test_a_member_with_no_signal_is_skipped_and_does_not_lose_the_week(tmp_path):
    """2026-11-30: one name closed above its 20-day high, so its observation frame was empty. Assigning a full-length
    series to an empty frame makes pandas refill it with NaN rows, which crashed the whole week's record."""
    market, db = str(tmp_path / "market.db"), str(tmp_path / "research.db")
    days = [d for d in (dt.date(2026, 6, 1) + dt.timedelta(days=i) for i in range(183)) if is_trading_day(d)]
    with closing(sqlite3.connect(market)) as conn, conn:
        conn.execute("CREATE TABLE ohlcv(ticker,date,close,PRIMARY KEY(ticker,date))")
        for i, day in enumerate(days):
            conn.executemany("INSERT INTO ohlcv VALUES (?,?,?)", [
                ("SPY", day.isoformat(), 100.0), ("XLK", day.isoformat(), 100.0), ("ABC", day.isoformat(), 100.0),
                ("NEW", day.isoformat(), 100.0 + i),            # a new high every day: never an observation
            ])
    protocol = {"members": {"NEW": "XLK", "ABC": "XLK"}, "baseline": [.3] * 9, "sector_relative": [.4] * 18}
    assert study.record("2026-11-30", protocol, prices_db=market, db_path=db)["new_observations"] == 1
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT symbol FROM sector_observations").fetchall() == [("ABC",)]
        assert conn.execute("SELECT available,planned FROM sector_weeks").fetchall() == [(2, 2)]
