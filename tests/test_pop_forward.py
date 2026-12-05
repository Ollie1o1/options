"""The screener PoP forward estimator on synthetic data only (the real outcomes stay unread until 2027-06-01)."""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from src.odds import pop_forward as pf

ORIGIN = "2026-12-07"            # a Monday, the first registered week
EXPIRY = "2027-01-08"            # 32 days later


def _put(contract, strike, delta, exp=EXPIRY, bid=1.0, ask=1.1, iv=0.3, spot=100.0):
    return {"contract": contract, "strike": strike, "expiration": exp, "bid": bid, "ask": ask, "iv": iv,
            "delta": delta, "spot": spot}


def test_origin_weeks_takes_first_session_of_each_week_and_only_complete_ones():
    snaps = ["2026-12-04", "2026-12-06", "2026-12-08", "2026-12-09", "2026-12-14", "2026-12-25", "2026-12-28"]
    got = pf.origin_weeks(snaps, today=dt.date(2026, 12, 28))
    # before FIRST_WEEK dropped; Sunday is not a session; Christmas is a holiday; 12-28 is not complete yet
    assert list(got.values()) == ["2026-12-08", "2026-12-14"]


def test_pick_contract_expiry_window_delta_and_ties():
    puts = [
        _put("A", 95, -0.25), _put("B", 96, -0.25),                       # tie on delta: higher strike wins
        _put("C", 90, -0.10), _put("D", 97, -0.26, bid=0.0),              # one-sided quote is not eligible
        _put("E", 95, -0.25, exp="2027-01-22"),                           # 46 days: outside the window
    ]
    c = pf.pick_contract(puts, ORIGIN)
    assert c is not None and c["contract"] == "B" and c["days"] == 32
    # equal distance from 35 days (30 and 40): the nearer expiration
    eq = [_put("N", 95, -0.25, exp="2027-01-06"), _put("F", 95, -0.25, exp="2027-01-16")]
    assert pf.pick_contract(eq, ORIGIN)["contract"] == "N"
    assert pf.pick_contract([_put("X", 95, -0.25, exp="2026-12-20")], ORIGIN) is None
    # an expiry whose puts all lack a quote gives no observation (no fallback to another expiry)
    assert pf.pick_contract([_put("Y", 95, -0.25, iv=None), _put("Z", 95, -0.25, exp="2027-01-15", iv=0.3)],
                            ORIGIN) is None


def test_market_odds_matches_black_scholes():
    p = pf.market_odds(100.0, 95.0, 0.3, 35)
    t = 35 / 365
    d2 = (math.log(100 / 95) - 0.045 * t) / (0.3 * math.sqrt(t))
    assert p == pytest.approx(0.5 * math.erfc(d2 / math.sqrt(2)))
    assert 0.2 < p < 0.35
    assert pf.market_odds(100.0, 200.0, 0.3, 35) > 0.99


def _history(end: str, n: int = 800, seed: int = 1):
    import pandas as pd

    days, d = [], dt.date.fromisoformat(end)
    while len(days) < n:
        if pf.is_session(d):
            days.append(d.isoformat())
        d -= dt.timedelta(days=1)
    days.reverse()
    r = np.random.default_rng(seed).normal(0, 0.012, n)
    close = 100 * np.exp(np.cumsum(r))
    return pd.DataFrame({"date": days, "close": close, "high": close * 1.005, "low": close * 0.995,
                         "volume": 1e6})


def test_history_odds_uses_origin_data_only_and_needs_origin_session():
    hist = _history("2027-01-08")
    c = {"expiration": EXPIRY, "strike": 95.0, "spot": 100.0}
    a = pf.history_odds("SPY", hist, ORIGIN, c, n_paths=2000)
    b = pf.history_odds("SPY", hist[hist["date"] <= ORIGIN], ORIGIN, c, n_paths=2000)
    assert a is not None and a == b                              # later sessions change nothing
    assert 0.05 < a["p"] < 0.5 and a["sessions"] == 22     # Christmas and New Year's Day closed
    assert pf.history_odds("SPY", hist[hist["date"] < ORIGIN], ORIGIN, c, n_paths=2000) is None


def test_history_odds_ignores_sec_filings_after_the_origin():
    hist = _history(ORIGIN)
    c = {"expiration": EXPIRY, "strike": 95.0, "spot": 100.0}
    before = pf.history_odds("AAPL", hist, ORIGIN, c, accepted=[], n_paths=2000)
    after = pf.history_odds("AAPL", hist, ORIGIN, c, accepted=["2026-12-20T21:00:00.000Z"], n_paths=2000)
    assert before == after
    funds = pf.history_odds("SPY", hist, ORIGIN, c, next_earnings="2026-12-15", n_paths=2000)
    assert funds is not None and not funds["earnings_inside"]


# ── record / counts / read on a tiny synthetic archive ───────────────────

def _archive(path: Path, rows):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE chain_snapshots (symbol TEXT, snap_date TEXT, contract TEXT, type TEXT, strike REAL, "
                "expiration TEXT, bid REAL, ask REAL, iv REAL, delta REAL, spot REAL)")
    con.execute("CREATE TABLE archive_earnings (symbol TEXT, snap_date TEXT, event_date TEXT, observed_at TEXT, "
                "source TEXT)")
    con.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def _ohlcv(path: Path, tickers):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    for i, t in enumerate(tickers):
        h = _history(ORIGIN, seed=i + 3)
        con.executemany("INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
                        [(t, r.date, r.close, r.high, r.low, r.volume) for r in h.itertuples()])
    con.commit()
    con.close()


def _setup(tmp_path):
    rows = [("SPY", ORIGIN, "SPYP95", "put", 95.0, EXPIRY, 1.0, 1.1, 0.25, -0.25, 100.0),
            ("AAPL", ORIGIN, "AAPLP90", "put", 90.0, EXPIRY, 1.0, 1.1, 0.35, -0.24, 100.0),
            ("NOQ", ORIGIN, "NOQP90", "put", 90.0, EXPIRY, 0.0, 1.1, 0.35, -0.24, 100.0),
            ("SPY", EXPIRY, "SPYC1", "call", 100.0, "2027-02-19", 1.0, 1.1, 0.2, 0.5, 94.0)]   # SPY finished below
    _archive(tmp_path / "a.db", rows)
    _ohlcv(tmp_path / "o.db", ["SPY", "AAPL"])
    return dict(archive_db=str(tmp_path / "a.db"), log_path=str(tmp_path / "log.jsonl"))


def test_record_is_idempotent_and_waits_for_sec(tmp_path):
    kw = _setup(tmp_path)
    ohlcv = str(tmp_path / "o.db")
    first = pf.record(dt.date(2026, 12, 8), ohlcv_db=ohlcv, accepted_for=lambda s: None, n_paths=500, **kw)
    assert first == {"logged": 1, "no_contract": 1, "no_history": 0, "waiting_for_sec": 1, "waiting_for_prices": 0}
    second = pf.record(dt.date(2026, 12, 9), ohlcv_db=ohlcv, accepted_for=lambda s: [], n_paths=500, **kw)
    assert second["logged"] == 1 and second["no_contract"] == 0               # only AAPL was new
    again = pf.record(dt.date(2026, 12, 10), ohlcv_db=ohlcv, accepted_for=lambda s: [], n_paths=500, **kw)
    assert again["logged"] == 0
    n = pf.counts(dt.date(2026, 12, 10), log_path=kw["log_path"])
    assert n["observations"] == 2 and n["origins"] == 1 and n["expired"] == 0 and n["no_contract"] == 1


def test_read_is_locked_before_the_read_date(tmp_path):
    kw = _setup(tmp_path)
    with pytest.raises(pf.ReadLocked):
        pf.read(dt.date(2027, 5, 31), **kw)


def test_read_scores_and_keeps_missing_outcomes_missing(tmp_path):
    kw = _setup(tmp_path)
    pf.record(dt.date(2026, 12, 8), ohlcv_db=str(tmp_path / "o.db"), accepted_for=lambda s: [], n_paths=500, **kw)
    out = pf.read(pf.READ_DATE, **kw)
    assert out["expired"] == 2 and out["outcome_missing"] == 1               # AAPL's expiry session not archived
    assert out["all"]["n"] == 1 and out["all"]["share_below"] == 1.0
    assert out["funds"]["n"] == 1 and out["stocks"] == {"n": 0}


def test_score_intervals_and_reliability():
    rng = np.random.default_rng(0)
    rows, ys = [], []
    for w in range(20):
        for k in range(30):
            p = rng.uniform(0.1, 0.4)
            rows.append({"origin": f"w{w:02d}", "market": p, "history": {"p": 0.25}})
            ys.append(int(rng.random() < p))
    s = pf.score(rows, ys)
    assert s["n"] == 600 and s["weeks"] == 20
    lo, hi = s["market"]["gap_ci"]
    assert lo < 0 < hi                                       # calibrated by construction
    assert s["brier_market_minus_history"]["value"] < 0      # the informative one wins
    assert sum(b["n"] for b in s["market"]["reliability"]) == 600
