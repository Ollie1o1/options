"""Unit tests for preregistered Session-Odds v2 challenger (`src/crypto_desk/session_odds_v2_study.py`)."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import session_odds_v2_study as v2


def _make_synthetic_hourly(n_hours: int = 2400, seed: int = 19, nu_true: float = 4.5) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    t_scale = math.sqrt((nu_true - 2.0) / nu_true)
    vm = 0.005 ** 2
    a, g, b = 0.06, 0.08, 0.84
    w = (1.0 - a - 0.5 * g - b) * vm
    v = vm
    cl = np.empty(n_hours, dtype=float)
    hi = np.empty(n_hours, dtype=float)
    lo = np.empty(n_hours, dtype=float)
    cl[0], hi[0], lo[0] = 100.0, 100.2, 99.8
    for i in range(1, n_hours):
        z = float(rng.standard_t(nu_true)) * t_scale
        r = math.sqrt(v) * z
        cl[i] = cl[i - 1] * math.exp(r)
        hi[i] = max(cl[i - 1], cl[i]) * math.exp(float(rng.exponential(0.35)) * math.sqrt(v))
        lo[i] = min(cl[i - 1], cl[i]) * math.exp(-float(rng.exponential(0.35)) * math.sqrt(v))
        v = w + (a + (g if r < 0.0 else 0.0)) * r * r + b * v
    start_ms = int(dt.datetime(2022, 4, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    ts = start_ms + np.arange(n_hours, dtype=np.int64) * v2.HOUR_MS
    return pd.DataFrame({
        "open_time_ms": ts,
        "open": np.r_[cl[0], cl[:-1]],
        "high": hi,
        "low": lo,
        "close": cl,
    })


def test_unread_origins_strictly_inside_2022_07_to_2023_05() -> None:
    origs = v2.unread_origins()
    assert len(origs) >= 320
    lo_bound = v2._ms("2022-07-01")
    hi_bound = v2._ms("2023-06-01")
    for t in origs:
        assert t >= lo_bound
        assert t + max(v2.REPORTED_HORIZONS) * v2.HOUR_MS <= hi_bound


def test_fit_and_simulate_v2_recovers_fat_tails_and_is_driftless() -> None:
    df = _make_synthetic_hourly(n_hours=2400, seed=123, nu_true=4.5)
    now_ms = int(df["open_time_ms"].iloc[-1]) + v2.HOUR_MS
    fit = v2.fit_intraday_v2(df, now_ms)
    assert fit is not None
    assert fit.fallback is False
    assert 3.2 <= fit.nu <= 8.0
    assert fit.a >= 0.005 and fit.b >= 0.50 and (fit.a + fit.p_neg * fit.g + fit.b) < v2.MAX_PERSISTENCE
    assert len(fit.z_sorted_up) == fit.n_returns

    paths = v2.simulate_v2(fit, now_ms=now_ms, horizon_hours=48, n_paths=4_000, seed=7)
    assert paths.close.shape == (4_000, 48)
    assert np.all(paths.high >= paths.close - 1e-12)
    assert np.all(paths.low <= paths.close + 1e-12)
    # Strictly driftless
    assert abs(float(np.mean(paths.close[:, -1]))) < 0.015


def test_evaluate_coin_runs_end_to_end_on_synthetic() -> None:
    df = _make_synthetic_hourly(n_hours=2400, seed=55, nu_true=5.0)
    # Pick 4 origins near the end with full 90d fit and 168h outcome
    ts = df["open_time_ms"].to_numpy(dtype=np.int64)
    origs = [int(ts[2200 + 24 * k]) for k in range(3)]
    res, rows = v2.evaluate_coin(df, "BTC", origs, n_paths=1_000)
    assert res["n_origins"] == 3
    assert len(rows) == 3
    assert "primary_4h_48h" in res
    assert set(res["horizons"].keys()) == {str(h) for h in v2.REPORTED_HORIZONS}
