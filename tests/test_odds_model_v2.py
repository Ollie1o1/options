"""Offline unit tests for Odds Engine v2 (GJR-GARCH + empirical OHLC wick replay)."""
from __future__ import annotations

import datetime as dt
import sqlite3
from pathlib import Path

import numpy as np

from src.odds import model_v2 as mv2
from src.odds import v2_study as vs


def test_gjr_ohlc_extract_fit_and_simulate_invariants():
    rng = np.random.default_rng(7)
    n = 800
    r = np.zeros(n)
    s2 = 0.0002
    for i in range(n):
        r[i] = np.sqrt(s2) * rng.standard_normal()
        s2 = 0.00001 + (0.04 + (0.14 if r[i] < 0 else 0.0)) * r[i] * r[i] + 0.85 * s2
    close = 100.0 * np.exp(np.cumsum(r))
    # Add realistic asymmetric wicks
    high = np.maximum(close, np.roll(close, 1)) * np.exp(np.abs(rng.normal(0.0, 0.008, n)))
    low = np.minimum(close, np.roll(close, 1)) * np.exp(-np.abs(rng.normal(0.0, 0.010, n)))
    high[0], low[0] = close[0] * 1.005, close[0] * 0.995

    rr, wu, wd = mv2.extract_ohlc_triples(close, high, low)
    assert len(rr) == n - 1
    assert np.all(wu >= 0.0) and np.all(wd >= 0.0)

    fit = mv2.fit_gjr_ohlc(rr, wu, wd)
    assert not fit.fallback and fit.g >= 0.0 and fit.s2_next > 0.0
    paths = mv2.simulate_v2(fit, horizon=5, n_paths=1000, seed=42, empirical_wicks=True)
    assert paths.close.shape == (1000, 5)
    # Path invariant: low <= close <= high at every step
    assert np.all(paths.low <= paths.close + 1e-12)
    assert np.all(paths.high >= paths.close - 1e-12)

    # lfilter variance path must match scalar recurrence to floating-point precision
    s2_vec = mv2._gjr_variance_path(rr, fit.a, fit.g, fit.b, fit.var_mean, fit.p_neg)
    s2_ref = np.empty_like(s2_vec)
    s2_ref[0] = fit.var_mean
    w_ref = max((1.0 - fit.a - fit.p_neg * fit.g - fit.b) * fit.var_mean, 1e-12)
    for i, ri in enumerate(rr):
        s2_ref[i + 1] = w_ref + (fit.a + (fit.g if ri < 0.0 else 0.0)) * ri * ri + fit.b * s2_ref[i]
    assert np.allclose(s2_vec, s2_ref, rtol=1e-13, atol=1e-15)


def test_weekend_vol_scale_bounds():
    dates = [(dt.date(2025, 1, 1) + dt.timedelta(days=i)).isoformat() for i in range(200)]
    z2 = np.array([0.5 if dt.date.fromisoformat(d).weekday() >= 5 else 1.2 for d in dates])
    wkdy, wknd = mv2.weekend_vol_scale(dates, z2)
    assert wkdy > 1.0 > wknd


def test_v2_study_runs_on_synthetic_db(tmp_path):
    rng = np.random.default_rng(55)
    dates = []
    cur = dt.date(2015, 12, 31)
    while len(dates) < 750:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()
    rets = rng.normal(0.0, 0.012, size=len(dates))
    closes = 100.0 * np.exp(np.cumsum(rets))
    highs = closes * 1.015
    lows = closes * 0.985

    odb = tmp_path / "ohlcv.db"
    con = sqlite3.connect(str(odb))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    con.executemany(
        "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
        [("XLE", d, float(c), float(h), float(lo), 1e6) for d, c, h, lo in zip(dates, closes, highs, lows)],
    )
    con.commit()
    con.close()

    out = vs.run_study(tickers=("XLE",), ohlcv_db=str(odb), end_date="2015-12-31", n_paths=400)
    assert out["windows"] > 30
    assert out["verdict"] in ("PASS", "FAIL")
    assert "rare_touch_0_10pct" in out["v2_gjr_ohlc"]
