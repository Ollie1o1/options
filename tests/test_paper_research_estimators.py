"""Fixture checks for the two preregistered paper comparisons (no bulk archives needed)."""
import datetime as dt
import math
import sqlite3
from contextlib import closing
from types import SimpleNamespace

import numpy as np
from scipy.stats import norm

from scripts import paper_expiry_comparison as expiry
from scripts import paper_pullback_peers as peers

ENTRY, EXIT = dt.date(2025, 1, 8), dt.date(2025, 1, 15)
NEAR, FAR = "2025-02-07", "2025-04-08"


def _call(spot, strike, days, vol=0.2, rate=0.04):
    t = days / 365
    d1 = (math.log(spot / strike) + (rate + vol * vol / 2) * t) / (vol * math.sqrt(t))
    return spot * norm.cdf(d1) - strike * math.exp(-rate * t) * norm.cdf(d1 - vol * math.sqrt(t))


def _opra(tmp_path, *, drop_far_exit=False):
    path = str(tmp_path / "opra.db")
    rows = []
    for day, spot in ((ENTRY, 100.0), (EXIT, 102.0)):
        stamp = f"{day}T20:45:00Z"
        for exp in (NEAR, FAR):
            if drop_far_exit and day == EXIT and exp == FAR:
                continue
            for strike in (97, 98, 99, 100, 101, 102, 103):
                mid = _call(spot, strike, (dt.date.fromisoformat(exp) - day).days)
                contract = f"SPY{dt.date.fromisoformat(exp):%y%m%d}C{strike * 1000:08d}"
                rows.append(("SPY", day.isoformat(), "15:45", stamp, contract, exp, float(strike), "call",
                             round(mid - 0.05, 2), round(mid + 0.05, 2), 10.0, 10.0))
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("CREATE TABLE opra_chain (symbol,date,clock_et,ts_event,contract,expiration,strike,type,bid,ask,"
                     "bid_size,ask_size,dataset DEFAULT 'OPRA.PILLAR',schema DEFAULT 'cbbo-1m')")
        conn.executemany("INSERT INTO opra_chain (symbol,date,clock_et,ts_event,contract,expiration,strike,type,bid,ask,"
                         "bid_size,ask_size) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    return path


def test_later_expiry_case_matches_delta_and_shares_same_exit(tmp_path):
    spots = {ENTRY: 100.0, EXIT: 102.0}
    with closing(sqlite3.connect(_opra(tmp_path))) as conn:
        case = expiry._case(conn, "SPY", ENTRY, 7, spots)
    assert case["status"] == "matched" and case["exit_date"] == EXIT.isoformat()
    earlier, later = case["earlier"], case["later"]
    assert (earlier["entry"]["expiration"], earlier["entry"]["strike"]) == (NEAR, 100.0)
    assert later["entry"]["expiration"] == FAR
    assert abs(later["delta"] - earlier["delta"]) <= expiry.DELTA_TOLERANCE
    for arm in (earlier, later):
        entry, exit_ = arm["entry"], arm["exit"]
        assert math.isclose(arm["pnl"], 100 * (exit_["bid"] - entry["ask"]) - 2 * expiry.OPTION_FEE)
        assert math.isclose(arm["ret"], arm["pnl"] / (100 * entry["ask"] + expiry.OPTION_FEE))
        assert arm["stress_pnl"] < arm["pnl"]
    assert math.isclose(case["shares_ret"], (102 * (1 - 0.0005) - 100 * (1 + 0.0005)) / (100 * (1 + 0.0005)))
    summary = expiry.summarize([case], (ENTRY,))
    assert summary["matched_cases"] == 1 and summary["later_minus_earlier"]["ci95"] is None


def test_later_expiry_keeps_missing_exit_and_excluded_window(tmp_path):
    with closing(sqlite3.connect(_opra(tmp_path, drop_far_exit=True))) as conn:
        case = expiry._case(conn, "SPY", ENTRY, 7, {ENTRY: 100.0, EXIT: 102.0})
        assert case["status"] == "missing_exit_quote" and case["later"]["status"] == "missing_exit_quote"
        assert expiry._case(conn, "SPY", dt.date(2026, 1, 21), 21, {})["status"] == "excluded_exit"
    summary = expiry.summarize([case], (ENTRY,))
    assert summary["matched_cases"] == 0 and summary["coverage"] == {"missing_exit_quote": 1}


def _series(closes, volume=1e7):
    closes = np.asarray(closes, dtype=float)
    days = [(dt.date(2024, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(closes.size)]
    return peers.Series(days, closes, np.full(closes.size, volume))


def test_peers_use_pre_entry_volatility_and_skip_signalling_or_illiquid_names():
    rng = np.random.default_rng(7)
    n = 300

    def walk(vol, start=50.0):
        return start * np.exp(np.cumsum(rng.normal(0, vol, n)))

    pool = {"SIG": _series(walk(0.010)), "CLOSE": _series(walk(0.011)), "MID": _series(walk(0.02)),
            "FAR": _series(walk(0.04)), "FAR2": _series(walk(0.05)), "BUSY": _series(walk(0.010)),
            "CHEAP": _series(walk(0.010, start=2.0))}
    day = pool["SIG"].dates
    trade = SimpleNamespace(ticker="SIG", signal_date=day[280], entry_date=day[281], exit_date=day[286], net_return=0.01)
    result = peers._compare(trade, pool["SIG"], pool, {"SIG", "BUSY"}, {}, trend=False)
    assert result["status"] == "compared"
    assert result["peers"] == ["CLOSE", "MID", "FAR"]
    expected = np.mean([pool[t].closes[286] / pool[t].closes[281] - 1 - peers.RT_COST for t in result["peers"]])
    assert math.isclose(result["peer_return"], expected) and math.isclose(result["excess"], 0.01 - expected)
    lonely = peers._compare(trade, pool["SIG"], {"SIG": pool["SIG"]}, {"SIG"}, {}, trend=False)
    assert lonely == {"status": "no_peer"}


def test_peer_statistic_averages_within_date_then_across_dates():
    rows = [{"entry_date": day, "net_return": 0.0, "primary": {"status": "compared", "excess": x, "peer_return": 0.0}}
            for day, x in (("a", 0.02), ("a", 0.0), ("b", -0.01))]
    rows.append({"entry_date": "b", "net_return": 0.0, "primary": {"status": "no_peer"}})
    out = peers.summarize(rows, ["a", "b", "c"], "primary")
    assert out["coverage"] == {"compared": 3, "no_peer": 1}
    assert math.isclose(out["signal_minus_peer"]["mean"], (0.01 - 0.01) / 2, abs_tol=1e-12)
    assert out["signal_minus_peer"]["dates"] == 2
