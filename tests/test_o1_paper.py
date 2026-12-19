"""O1 forward paper book (docs/PREREG_O1_PAPER_FORWARD_20261218.md): windows, fills, exits and the read lock."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional, Tuple

import pytest

from src import o1_paper as op

ET = op.ET


def _at(day: str, hh: int, mm: int) -> dt.datetime:
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(hh, mm), tzinfo=ET)


def _put(strike: float, bid: float, ask: float, delta: float) -> Dict[str, Any]:
    return {"strike": strike, "bid": bid, "ask": ask, "delta": delta, "iv": 0.2}


def _chain(spot: float = 600.0) -> Dict[str, Any]:
    # Short near -0.25 delta at 570, long 5% of spot (30) lower at 540.
    puts = [_put(540.0, 2.00, 2.10, -0.10), _put(555.0, 3.40, 3.55, -0.16), _put(570.0, 6.00, 6.20, -0.25),
            _put(585.0, 9.00, 9.30, -0.35)]
    return {"symbol": "SPY", "spot": spot, "expiration": "2027-03-19", "dte": 84, "puts": puts, "source": "test"}


def _expiry(rows: List[Dict[str, Any]], spot: Optional[float] = 610.0):
    def fetch(_exp: str) -> Tuple[Optional[float], List[Dict[str, Any]]]:
        return spot, rows
    return fetch


@pytest.fixture(autouse=True)
def _no_rates(monkeypatch):
    monkeypatch.setattr(op, "_rates", lambda: (0.04, 0.0))


def test_calendar_window_and_entry_day():
    assert op.early_close(dt.date(2026, 12, 24)) and not op.early_close(dt.date(2026, 12, 23))
    assert op.in_window(_at("2026-12-24", 12, 45)) and not op.in_window(_at("2026-12-24", 15, 45))
    assert op.in_window(_at("2027-01-08", 15, 45)) and not op.in_window(_at("2027-01-08", 12, 45))
    # Christmas Friday is a holiday: the week's entry is Thursday 12-24.
    assert op.entry_day(dt.date(2026, 12, 21)) == dt.date(2026, 12, 24)
    assert op.entry_day(dt.date(2027, 1, 4)) == dt.date(2027, 1, 8)


def test_limit_fills_match_the_step_two_estimator():
    # mid 6.10 - 0.35*0.10 = 6.065 sold; mid 2.05 + 0.35*0.05 = 2.0675 bought.
    assert op.entry_credit(6.0, 6.2, 2.0, 2.1) == pytest.approx(3.9975)
    assert op.close_debit(6.0, 6.2, 2.0, 2.1) == pytest.approx((6.1 + 0.035) - (2.05 - 0.0175))
    assert op.intrinsic(550.0, 570.0, 540.0) == 20.0 and op.intrinsic(600.0, 570.0, 540.0) == 0.0


def test_entry_take_profit_and_counts(tmp_path):
    db = str(tmp_path / "o1.db")
    no_close = lambda _d: None  # noqa: E731
    got = op.record(_at("2027-01-08", 15, 45), db_path=db, chain_fn=_chain, expiry_fn=_expiry([]), close_fn=no_close)
    assert got["entry"] == "entered"
    # A second run in the same window does not enter twice.
    again = op.record(_at("2027-01-08", 15, 50), db_path=db, chain_fn=_chain, expiry_fn=_expiry([]), close_fn=no_close)
    assert "entry" not in again
    with op.connect(db) as conn:
        pos = dict(conn.execute("SELECT * FROM positions").fetchone())
    assert (pos["k_short"], pos["k_long"], pos["s_delta"]) == (570.0, 540.0, -0.25)
    assert pos["credit"] == pytest.approx(3.9975)
    # Monday: an unquoted long leg means no decision that session.
    thin = [_put(570.0, 2.0, 2.1, -0.15)]
    got = op.record(_at("2027-01-11", 15, 45), db_path=db, chain_fn=_chain, expiry_fn=_expiry(thin), close_fn=no_close)
    assert got["unquoted"] == 1 and got["closed"] == 0
    # Tuesday: the spread costs well under half the credit to close -> take profit.
    cheap = [_put(570.0, 1.50, 1.60, -0.12), _put(540.0, 0.40, 0.45, -0.04)]
    got = op.record(_at("2027-01-12", 15, 45), db_path=db, chain_fn=_chain, expiry_fn=_expiry(cheap), close_fn=no_close)
    assert got["closed"] == 1
    with op.connect(db) as conn:
        pos = dict(conn.execute("SELECT * FROM positions").fetchone())
    assert pos["exit_reason"] == "tp50" and pos["pnl"] > 0
    c = op.counts(db_path=db)
    assert (c["entered"], c["closed"], c["open"]) == (1, 1, 0)


def test_missed_weeks_are_counted_never_back_filled(tmp_path):
    db = str(tmp_path / "o1.db")
    got = op.record(_at("2027-01-12", 10, 0), db_path=db, chain_fn=_chain, expiry_fn=_expiry([]),
                    close_fn=lambda _d: None)
    assert got["status"] == "outside_window"
    c = op.counts(db_path=db)
    # 12-24, 12-31 and 01-08 entry windows passed with no run.
    assert c["missed"] == 3 and c["entered"] == 0


def test_time_exit_and_expiry_settlement(tmp_path):
    db = str(tmp_path / "o1.db")
    op.record(_at("2027-01-08", 15, 45), db_path=db, chain_fn=_chain, expiry_fn=_expiry([]), close_fn=lambda _d: None)
    # 21 DTE before 2027-03-19 is 2027-02-26; a quote that is not cheap enough for take profit closes on time.
    rows = [_put(570.0, 5.0, 5.2, -0.24), _put(540.0, 1.5, 1.6, -0.09)]
    got = op.record(_at("2027-02-26", 15, 45), db_path=db, chain_fn=_chain, expiry_fn=_expiry(rows),
                    close_fn=lambda _d: None)
    assert got["closed"] == 1
    with op.connect(db) as conn:
        assert conn.execute("SELECT exit_reason FROM positions").fetchone()[0] == "dte21"

    db2 = str(tmp_path / "o1b.db")
    op.record(_at("2027-01-08", 15, 45), db_path=db2, chain_fn=_chain, expiry_fn=_expiry([]), close_fn=lambda _d: None)
    got = op.record(_at("2027-03-22", 10, 0), db_path=db2, chain_fn=_chain, expiry_fn=_expiry([]),
                    close_fn=lambda _d: 560.0)
    assert got["settled"] == 1
    with op.connect(db2) as conn:
        row = dict(conn.execute("SELECT * FROM positions").fetchone())
    assert row["exit_reason"] == "expiry" and row["close_debit"] == 10.0


def test_read_is_locked_and_waits_for_its_sample(tmp_path):
    db = str(tmp_path / "o1.db")
    with pytest.raises(op.ReadLocked):
        op.read(dt.date(2027, 2, 1), db_path=db)
    r = op.read(dt.date(2027, 2, 1), db_path=db, interim=True)
    assert r["verdict"] == "WAITING_SAMPLE" and "mean_excess" not in r


def test_read_with_a_full_sample_on_synthetic_trades(tmp_path):
    db = str(tmp_path / "o1.db")
    with op.connect(db) as conn:
        for i in range(10):
            week = (dt.date(2027, 1, 4) + dt.timedelta(days=7 * i)).isoformat()
            pnl = 150.0 if i % 5 else -300.0
            conn.execute(
                "INSERT INTO positions (week, entry_day, entry_utc, expiration, k_short, k_long, width, spot_entry,"
                " s_bid, s_ask, l_bid, l_ask, s_delta, l_delta, credit, capital_at_risk, friction, source, status,"
                " exit_day, spot_exit, close_debit, pnl, exit_reason) VALUES"
                " (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (week, week, week, "2027-06-18", 570.0, 540.0, 30.0, 600.0, 6.0, 6.2, 2.0, 2.1, -0.25, -0.10, 4.0,
                 2600.0, 0.1, "test", "closed", week, 600.0, 2.0, pnl, "tp50"))
    r = op.read(dt.date(2027, 6, 1), db_path=db)
    assert r["closed_weeks"] == 10 and r["verdict"] in ("PASS", "FAIL")
    lo, hi = r["excess_ci_95"]
    assert lo <= r["mean_excess"] <= hi and r["pf"] == pytest.approx(1200.0 / 600.0)
