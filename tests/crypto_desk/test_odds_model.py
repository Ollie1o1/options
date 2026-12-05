"""The Odds model: GARCH(1,1) filtered historical simulation with Brownian-bridge daily extremes."""
import dataclasses
import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from src.crypto_desk import odds_model as om

DAY = om.DAY_MS


def _garch_returns(n: int, a: float, b: float, var: float, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = (1 - a - b) * var
    s2, out = var, np.empty(n)
    for t in range(n):
        out[t] = math.sqrt(s2) * rng.standard_normal()
        s2 = w + a * out[t] ** 2 + b * s2
    return out


def _daily(closes, start_ms: int = 1_600_000_000_000 // DAY * DAY, volume=None) -> pd.DataFrame:
    n = len(closes)
    return pd.DataFrame({
        "open_time_ms": [start_ms + i * DAY for i in range(n)],
        "open": closes, "high": closes, "low": closes, "close": closes,
        "volume": volume if volume is not None else [1.0] * n,
    })


def test_fit_recovers_garch_parameters():
    r = _garch_returns(4000, 0.10, 0.85, 0.0009)
    fit = om.fit_garch(r)
    assert not fit.fallback
    assert abs(fit.a - 0.10) < 0.04 and abs(fit.b - 0.85) < 0.06
    # Variance targeting ties the constant to the sample's average squared return
    assert math.isclose(fit.w, (1 - fit.a - fit.b) * float(np.mean(r ** 2)), rel_tol=1e-9)


def test_fit_respects_the_stationarity_bound():
    fit = om.fit_garch(_garch_returns(1500, 0.05, 0.94, 0.001, seed=3))
    assert 0 <= fit.a <= 0.5 and 0 <= fit.b <= 0.999 and fit.a + fit.b <= 0.999 + 1e-12


def test_residual_pool_is_demeaned_and_unit_variance():
    fit = om.fit_garch(_garch_returns(1500, 0.1, 0.8, 0.001, seed=4))
    assert abs(float(np.mean(fit.residuals))) < 1e-12
    assert math.isclose(float(np.mean(fit.residuals ** 2)), 1.0, rel_tol=1e-9)


def test_a_failed_fit_uses_the_registered_default():
    fit = om.fit_garch(np.zeros(800))
    assert fit.fallback and (fit.a, fit.b) == (om.FALLBACK_A, om.FALLBACK_B)


def test_returns_spanning_a_missing_day_are_dropped():
    df = _daily([100.0, 110.0, 121.0, 133.1])
    df = df.drop(index=2)                                   # day 2 missing: 110 -> 133.1 spans two days
    r = om.daily_log_returns(df)
    assert len(r) == 1 and math.isclose(r[0], math.log(1.1))


def test_zero_volume_bars_count_as_missing():
    df = _daily([100.0, 110.0, 121.0], volume=[1.0, 0.0, 1.0])
    assert len(om.daily_log_returns(df)) == 0


def test_history_window_uses_only_completed_days_before_the_origin():
    closes = list(np.exp(np.cumsum(_garch_returns(2000, 0.1, 0.85, 0.001))))
    df = _daily(closes)
    origin = int(df["open_time_ms"].iloc[1500])
    got = om.history_returns(df, origin)
    assert len(got) == om.WINDOW_DAYS - 1
    last = np.log(df["close"].iloc[1499] / df["close"].iloc[1498])
    assert math.isclose(got[-1], last)


def test_too_little_history_gives_no_forecast():
    closes = list(np.exp(np.cumsum(_garch_returns(700, 0.1, 0.85, 0.001))))
    df = _daily(closes)
    origin = int(df["open_time_ms"].iloc[-1]) + DAY
    assert om.forecast(df, origin, horizon_days=7, seed=1) is None


def test_constant_volatility_touches_match_the_driftless_barrier_formula():
    # With a = b = 0 and normal shocks the paths are Brownian motion; daily bridge extremes make touches continuous.
    sig = 0.03
    fit = om.GarchFit(a=0.0, b=0.0, w=sig ** 2, var_mean=sig ** 2, s2_next=sig ** 2,
                      residuals=np.random.default_rng(0).standard_normal(200_000), fallback=False, n=0)
    fit = dataclasses.replace(fit, residuals=(fit.residuals - fit.residuals.mean()) / fit.residuals.std())
    paths = om.simulate(fit, 7, n_paths=40_000, seed=11)
    lvl = math.log(0.9)
    exact = 2 * norm.cdf(lvl / (sig * math.sqrt(7)))
    assert abs(om.prob_touch(paths, lvl) - exact) < 0.01
    assert abs(om.prob_touch(paths, -lvl) - exact) < 0.01


def test_paths_have_no_drift_and_are_reproducible():
    fit = om.fit_garch(_garch_returns(1500, 0.1, 0.85, 0.0009, seed=5))
    p1 = om.simulate(fit, 7, n_paths=20_000, seed=7)
    p2 = om.simulate(fit, 7, n_paths=20_000, seed=7)
    assert np.array_equal(p1.close, p2.close)
    assert abs(float(np.median(p1.close[:, -1]))) < 0.01
    prev = np.hstack([np.zeros((len(p1.close), 1)), p1.close[:, :-1]])
    assert np.all(p1.high >= np.maximum(p1.close, prev) - 1e-12)
    assert np.all(p1.low <= np.minimum(p1.close, prev) + 1e-12)


def test_band_and_first_touch():
    fit = om.fit_garch(_garch_returns(1500, 0.1, 0.85, 0.0009, seed=6))
    paths = om.simulate(fit, 7, n_paths=20_000, seed=8)
    lo, hi = om.band(paths, 0.8)
    inside = np.mean((paths.close[:, -1] >= lo) & (paths.close[:, -1] <= hi))
    assert abs(inside - 0.8) < 0.005
    up, down, neither = om.first_touch(paths, 0.05, -0.05, seed=1)
    assert math.isclose(up + down + neither, 1.0)
    # Symmetric barriers with no drift: about as likely to touch either one first
    assert abs(up - down) < 0.03
    assert om.prob_touch(paths, 0.05) >= up


def test_volatility_clusters_after_a_shock():
    r = _garch_returns(1500, 0.12, 0.85, 0.0009, seed=9)
    calm = om.fit_garch(np.concatenate([r, [0.0] * 5]))
    wild = om.fit_garch(np.concatenate([r, [0.0] * 4, [0.15]]))
    assert wild.s2_next > 2 * calm.s2_next
