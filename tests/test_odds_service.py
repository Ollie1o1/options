"""The stock-side Odds services on a temporary price archive (no network: tests run offline)."""
import datetime as dt
import sqlite3

import numpy as np
import pytest

from src.odds import service as sv
from src.odds.equity_odds import EquityOddsError


def _db(tmp_path, tickers=("SPY", "QQQ", "AAPL"), n=1200):
    path = str(tmp_path / "ohlcv.db")
    if (tmp_path / "ohlcv.db").exists():
        return path
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    dates, d = [], dt.date(2026, 12, 4)
    while len(dates) < n:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d -= dt.timedelta(days=1)
    dates.reverse()
    common = np.random.default_rng(0).standard_normal(n) * 0.008
    for j, t in enumerate(tickers):
        r = common + np.random.default_rng(j + 1).standard_normal(n) * 0.006
        c = 100 * np.exp(np.cumsum(r))
        con.executemany("INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
                        [(t, dates[i], c[i], c[i] * 1.004, c[i] * 0.996, 1e6) for i in range(n)])
    con.commit()
    con.close()
    return path


def test_stock_odds_runs_offline(tmp_path):
    o = sv.stock_odds("AAPL", ohlcv_db=_db(tmp_path), n_paths=3000, risk_budget_usd=300)
    assert o["asof"] == "2026-12-04" and o["sizing"]["budget_usd"] == 300
    assert "offline" in o["earnings_problem"]
    with pytest.raises(EquityOddsError):
        sv.stock_odds("ZZZ", ohlcv_db=_db(tmp_path))


def test_decision_hub_block_is_failure_safe_and_reads_the_spread(tmp_path):
    db = _db(tmp_path)
    bad = sv.decision_hub_odds("ZZZ", direction="bull", spot_px=100, horizon_days=10, stop_pct=0.05, target_pct=0.1,
                               ohlcv_db=db)
    assert bad["available"] is False and bad["reason"]
    veh = {"is_credit": True, "opt_type": "put", "short_strike": 95.0, "long_strike": 90.0, "entry_credit": 1.2,
           "contracts": 2, "chain_spot": 101.0, "expiration": "2027-01-15"}
    ok = sv.decision_hub_odds("SPY", direction="bull", spot_px=100, horizon_days=40, stop_pct=0.05, target_pct=0.1,
                              vehicle=veh, market_odds={"available": True, "target_expiration": "2027-01-15",
                                                        "odds": {"p_stop": 0.2}}, ohlcv_db=db)
    assert ok["available"] and ok["price"] == 101.0 and ok["end_date"] == "2027-01-15"
    assert ok["spread"]["contracts"] == 2 and ok["spread"]["breakeven"] == pytest.approx(93.8)
    assert any("Options market" in line for line in ok["lines"])


def test_book_bad_week_counts_co_movement(tmp_path):
    b = sv.book_bad_week({"SPY": 5000, "QQQ": 3000, "AAPL": 2000}, ohlcv_db=_db(tmp_path), n_paths=5000)
    assert 0 < b["joint_bad_week_usd"] <= b["sum_of_own_usd"]
    assert b["label"] == "descriptive" and set(b["own_bad_week_usd"]) == {"SPY", "QQQ", "AAPL"}
    with pytest.raises(EquityOddsError):
        sv.book_bad_week({}, ohlcv_db=_db(tmp_path))


def test_weather_reads_vix_against_the_model(tmp_path):
    w = sv.stock_weather(ohlcv_db=_db(tmp_path), vix=("2026-12-04", 20.0), n_paths=3000)
    assert w["vix_ratio"] and "VIX 20.0" in w["text"] and "SPY" in w["text"]
    assert sv.latest_vix() is None                      # offline in tests
