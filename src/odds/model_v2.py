"""Odds Engine v2 candidate: Asymmetric GJR-GARCH(1,1) + Empirical OHLC Wick Replay.

Isolated challenger to the registered baseline (`src/odds/equity_model.py` and
`src/crypto_desk/odds_model.py`), designed specifically to test fixes for the two
measured defects from the 2026-12-04 calibration checks:
  1. Single-stock 1-week band narrowness and asymmetric crash-vol response.
  2. Rare stop/liquidation touch under-calling from Gaussian Brownian-bridge wicks.

Pure: no network, no disk. Uses only (close, high, low) already stored in OHLCV tables.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

from src.crypto_desk.odds_model import MAX_PERSISTENCE, MIN_RETURNS, Paths

START_GJR = (0.04, 0.08, 0.86)   # (a, g, b)
FALLBACK_GJR = (0.05, 0.08, 0.85)
MAX_A = 0.40
MAX_G = 0.40
MAX_B = 0.995
N_PATHS = 10_000


@dataclass(frozen=True)
class GjrFit:
    a: float
    g: float
    b: float
    w: float
    var_mean: float
    s2_next: float
    p_neg: float
    z_close: np.ndarray    # standardized close-to-close residuals (mean 0, var 1)
    z_up: np.ndarray       # standardized upper wick log(high / max(c0, c1)) / sqrt(s2) >= 0
    z_dn: np.ndarray       # standardized lower wick log(min(c0, c1) / low) / sqrt(s2) >= 0
    fallback: bool
    n_obs: int


def _gjr_variance_path(r: np.ndarray, a: float, g: float, b: float, var_mean: float, p_neg: float) -> np.ndarray:
    """Conditional variance path s2[0..n], where s2[n] is the one-step-ahead forecast (C lfilter)."""
    n = len(r)
    s2: np.ndarray = np.empty(n + 1, dtype=float)
    s2[0] = var_mean
    if n == 0:
        return s2
    w = max((1.0 - a - p_neg * g - b) * var_mean, 1e-12)
    r2 = r * r
    u = w + (a + g * (r < 0.0)) * r2
    y, _ = lfilter([1.0], [1.0, -b], u, zi=np.array([b * var_mean], dtype=float))
    s2[1:] = y
    return s2


def extract_ohlc_triples(
    close: np.ndarray,
    high: np.ndarray,
    low: np.ndarray,
    keep_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (r_close, wick_up, wick_dn) in log space from aligned close/high/low arrays.

    `wick_up[t] = max(0, log(high[t+1] / max(close[t], close[t+1])))`
    `wick_dn[t] = max(0, log(min(close[t], close[t+1]) / low[t+1]))`
    Guaranteed non-negative and finite; anomalous bars with non-positive prices are dropped.
    """
    c0 = close[:-1]
    c1 = close[1:]
    h1 = high[1:]
    l1 = low[1:]
    valid = (c0 > 0) & (c1 > 0) & (h1 > 0) & (l1 > 0) & np.isfinite(c0) & np.isfinite(c1) & np.isfinite(h1) & np.isfinite(l1)
    if keep_mask is not None:
        valid = valid & np.asarray(keep_mask, dtype=bool)
    c0, c1, h1, l1 = c0[valid], c1[valid], h1[valid], l1[valid]
    r = np.log(c1 / c0)
    hi_ref = np.maximum(c0, c1)
    lo_ref = np.minimum(c0, c1)
    w_up = np.maximum(0.0, np.log(np.maximum(h1, hi_ref) / hi_ref))
    w_dn = np.maximum(0.0, np.log(lo_ref / np.minimum(l1, lo_ref)))
    return r, w_up, w_dn


def fit_gjr_ohlc(
    r: np.ndarray,
    wick_up: np.ndarray,
    wick_dn: np.ndarray,
) -> GjrFit:
    """Fit variance-targeted GJR-GARCH(1,1) and extract paired standardized (z_close, z_up, z_dn)."""
    r = np.asarray(r, dtype=float)
    w_up = np.asarray(wick_up, dtype=float)
    w_dn = np.asarray(wick_dn, dtype=float)
    var_mean = float(np.mean(r * r)) if len(r) else 0.0
    p_neg = float(np.mean(r < 0.0)) if len(r) else 0.5
    if var_mean <= 0.0 or len(r) < 50:
        a, g, b = FALLBACK_GJR
        zeros: np.ndarray = np.zeros(1, dtype=float)
        return GjrFit(a, g, b, 0.0, 0.0, 0.0, p_neg, zeros, zeros, zeros, True, len(r))

    def nll(params: np.ndarray) -> float:
        a_v, g_v, b_v = float(params[0]), float(params[1]), float(params[2])
        if a_v < 0.0 or g_v < 0.0 or b_v < 0.0 or a_v + p_neg * g_v + b_v >= MAX_PERSISTENCE:
            return 1e12
        s2 = _gjr_variance_path(r, a_v, g_v, b_v, var_mean, p_neg)[:-1]
        if np.any(s2 <= 1e-18) or not np.all(np.isfinite(s2)):
            return 1e12
        return float(0.5 * np.sum(np.log(s2) + (r * r) / s2))

    res = minimize(
        nll,
        x0=np.array(START_GJR, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 400, "xatol": 1e-4, "fatol": 1e-4},
    )
    a, g, b = FALLBACK_GJR
    fallback = True
    if res.success and math.isfinite(float(res.fun)):
        ca, cg, cb = float(res.x[0]), float(res.x[1]), float(res.x[2])
        if 0.0 <= ca <= MAX_A and 0.0 <= cg <= MAX_G and 0.0 <= cb <= MAX_B and (ca + p_neg * cg + cb) < MAX_PERSISTENCE:
            a, g, b = ca, cg, cb
            fallback = False

    s2 = _gjr_variance_path(r, a, g, b, var_mean, p_neg)
    sig = np.sqrt(np.maximum(s2[:-1], 1e-18))
    z = r / sig
    z = z - float(np.mean(z))
    z_std = math.sqrt(float(np.mean(z * z)))
    if z_std > 0:
        z = z / z_std
    z_up = w_up / sig
    z_dn = w_dn / sig
    w = max((1.0 - a - p_neg * g - b) * var_mean, 1e-12)
    return GjrFit(a, g, b, w, var_mean, float(s2[-1]), p_neg, z, z_up, z_dn, fallback, len(r))


def simulate_v2(
    fit: GjrFit,
    horizon: int,
    *,
    n_paths: int = N_PATHS,
    seed: int,
    empirical_wicks: bool = True,
) -> Paths:
    """Driftless GJR-GARCH(1,1) FHS paths using paired empirical OHLC wick tuples (or Brownian bridge if disabled)."""
    h = int(horizon)
    if h < 1:
        raise ValueError("horizon must be at least 1")
    rng = np.random.default_rng(seed)
    n_pool = len(fit.z_close)
    close = np.empty((n_paths, h))
    high = np.empty((n_paths, h))
    low = np.empty((n_paths, h))
    var = np.empty((n_paths, h))

    s2: np.ndarray = np.full(n_paths, fit.s2_next, dtype=float)
    x0: np.ndarray = np.zeros(n_paths, dtype=float)
    for d in range(h):
        idx = rng.integers(0, n_pool, n_paths)
        sig = np.sqrt(np.maximum(s2, 1e-18))
        r = sig * fit.z_close[idx]
        x1 = x0 + r
        if empirical_wicks:
            high[:, d] = np.maximum(x0, x1) + sig * fit.z_up[idx]
            low[:, d] = np.minimum(x0, x1) - sig * fit.z_dn[idx]
        else:
            u_hi = np.clip(rng.random(n_paths), 1e-300, 1.0)
            u_lo = np.clip(rng.random(n_paths), 1e-300, 1.0)
            span = (x1 - x0) ** 2
            high[:, d] = 0.5 * (x0 + x1 + np.sqrt(span - 2.0 * s2 * np.log(u_hi)))
            low[:, d] = 0.5 * (x0 + x1 - np.sqrt(span - 2.0 * s2 * np.log(u_lo)))
        close[:, d] = x1
        var[:, d] = s2
        coeff = fit.a + np.where(r < 0.0, fit.g, 0.0)
        s2 = fit.w + coeff * r * r + fit.b * s2
        x0 = x1
    return Paths(close, high, low, var)


def weekend_vol_scale(dates_iso: Iterable[str], z_sq: np.ndarray) -> Tuple[float, float]:
    """Empirical (weekday_scale, weekend_scale) variance multipliers for 24/7 crypto short horizons."""
    import datetime as dt

    is_wknd = np.array([dt.date.fromisoformat(str(d)[:10]).weekday() >= 5 for d in dates_iso], dtype=bool)
    if int(np.sum(is_wknd)) < 30 or int(np.sum(~is_wknd)) < 60:
        return 1.0, 1.0
    m_all = float(np.mean(z_sq))
    if m_all <= 0:
        return 1.0, 1.0
    wkdy = float(np.clip(np.mean(z_sq[~is_wknd]) / m_all, 0.6, 1.4))
    wknd = float(np.clip(np.mean(z_sq[is_wknd]) / m_all, 0.4, 1.4))
    return wkdy, wknd
