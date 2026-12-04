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


def _market_with_tuesday_jump(path):
    days = [d for d in (dt.date(2026, 6, 1) + dt.timedelta(days=i) for i in range(200)) if is_trading_day(d)]
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE ohlcv(ticker,date,close,PRIMARY KEY(ticker,date))")
        for day in days:
            jump = 150.0 if day == dt.date(2026, 12, 8) else 100.0     # Tuesday after the week's first session
            conn.executemany("INSERT INTO ohlcv VALUES (?,?,?)", [
                ("SPY", day.isoformat(), 100.0), ("XLK", day.isoformat(), 100.0), ("ABC", day.isoformat(), jump)])


def test_a_missed_first_session_is_caught_up_that_week_from_its_own_closes(tmp_path):
    """Amendment 2026-12-03: when the week's first session was never captured (its bar unfinished at both evening
    runs), a later evening that week records it from closes through that session only, and says so."""
    market = str(tmp_path / "market.db")
    _market_with_tuesday_jump(market)
    protocol = {"members": {"ABC": "XLK"}, "baseline": [.3] * 9, "sector_relative": [.4] * 18}
    same_session, caught_up = str(tmp_path / "a.db"), str(tmp_path / "b.db")
    assert study.record("2026-12-07", protocol, prices_db=market, db_path=same_session)["new_observations"] == 1
    late = study.record("2026-12-08", protocol, prices_db=market, db_path=caught_up)
    assert late["new_observations"] == 1 and late["caught_up"] == "2026-12-07"
    assert study.record("2026-12-09", protocol, prices_db=market, db_path=caught_up)["new_observations"] == 0
    rows = "SELECT day, symbol, level, baseline, challenger FROM sector_observations"
    with closing(sqlite3.connect(same_session)) as a, closing(sqlite3.connect(caught_up)) as b:
        assert a.execute(rows).fetchall() == b.execute(rows).fetchall()     # Tuesday's 150 never reaches it
        assert a.execute("SELECT day, recorded_on FROM sector_weeks").fetchall() == [("2026-12-07", None)]
        assert b.execute("SELECT day, recorded_on FROM sector_weeks").fetchall() == [("2026-12-07", "2026-12-08")]


def test_weeks_before_the_amendment_are_not_caught_up(tmp_path):
    market, db = str(tmp_path / "market.db"), str(tmp_path / "research.db")
    _market_with_tuesday_jump(market)
    protocol = {"members": {"ABC": "XLK"}, "baseline": [.3] * 9, "sector_relative": [.4] * 18}
    result = study.record("2026-12-01", protocol, prices_db=market, db_path=db)
    assert result["new_observations"] == 0 and "caught_up" not in result
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM sector_weeks").fetchone() == (0,)


def test_an_existing_database_gains_the_recorded_on_column(tmp_path):
    market, db = str(tmp_path / "market.db"), str(tmp_path / "research.db")
    _market_with_tuesday_jump(market)
    with closing(sqlite3.connect(db)) as conn, conn:
        conn.execute("CREATE TABLE sector_weeks (day TEXT PRIMARY KEY, available INTEGER, planned INTEGER)")
        conn.execute("INSERT INTO sector_weeks VALUES ('2026-11-30', 1, 1)")
    protocol = {"members": {"ABC": "XLK"}, "baseline": [.3] * 9, "sector_relative": [.4] * 18}
    study.record("2026-12-07", protocol, prices_db=market, db_path=db)
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute("SELECT day, recorded_on FROM sector_weeks ORDER BY day").fetchall() == [
            ("2026-11-30", None), ("2026-12-07", None)]
