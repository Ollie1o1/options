"""How far and how fast a coin may move: GARCH(1,1) filtered historical simulation (registered model).

Fixed by docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md. The Odds screen and its calibration check both call this
module, so the live numbers come from the tested code:

1. Log close-to-close returns of the `WINDOW_DAYS` most recent completed UTC days before the origin; a return that
   spans a missing (or zero-volume) day is dropped. At least `MIN_RETURNS` are required.
2. GARCH(1,1) with zero mean and variance targeting, fitted by Gaussian likelihood.
3. Standardised residuals, demeaned and rescaled to unit variance, are drawn with replacement (real crashes stay in).
4. Paths have no drift in log price: the model says nothing about direction.
5. Each day's high and low are the exact Brownian-bridge extremes between its two closes, so a stop or a liquidation
   level touched within a day counts.

Pure: no network, no disk.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter

DAY_MS = 86_400_000
WINDOW_DAYS = 1460
MIN_RETURNS = 730
N_PATHS = 20_000
START = (0.08, 0.90)
FALLBACK_A, FALLBACK_B = 0.10, 0.85
MAX_A, MAX_B, MAX_PERSISTENCE = 0.5, 0.999, 0.999


@dataclass(frozen=True)
class GarchFit:
    a: float
    b: float
    w: float
    var_mean: float          # mean squared return: the long-run daily variance
    s2_next: float           # one-day-ahead variance from the last return
    residuals: np.ndarray    # standardised, demeaned, unit variance
    fallback: bool           # the optimiser failed and the registered default was used
    n: int                   # returns fitted

    @property
    def daily_vol_next(self) -> float:
        return math.sqrt(self.s2_next)

    @property
    def daily_vol_long_run(self) -> float:
        return math.sqrt(self.var_mean)


@dataclass(frozen=True)
class Paths:
    """Log price relative to the start, per path (rows) and day (columns)."""
    close: np.ndarray
    high: np.ndarray
    low: np.ndarray
    daily_var: np.ndarray    # the variance each day was drawn with


def seed_for(coin: str, origin_ms: int) -> int:
    """The fixed seed for one coin and forecast origin."""
    return zlib.crc32(f"odds|{coin.upper()}|{int(origin_ms)}".encode())


def _clean_days(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    d["open_time_ms"] = pd.to_numeric(d["open_time_ms"], errors="coerce")
    d["close"] = pd.to_numeric(d["close"], errors="coerce")
    d = d[np.isfinite(d["open_time_ms"]) & np.isfinite(d["close"]) & (d["close"] > 0)]
    if "volume" in d.columns:
        d = d[pd.to_numeric(d["volume"], errors="coerce").fillna(0.0) > 0.0]
    d = d.drop_duplicates("open_time_ms", keep="last").sort_values("open_time_ms")
    d["day"] = (d["open_time_ms"] // DAY_MS).astype(np.int64)
    return d


def daily_log_returns(df: pd.DataFrame) -> np.ndarray:
    """Close-to-close log returns between consecutive UTC days; a return across a missing day is dropped."""
    d = _clean_days(df)
    if len(d) < 2:
        return np.empty(0)
    day = d["day"].to_numpy()
    lc = np.log(d["close"].to_numpy(dtype=float))
    keep = np.diff(day) == 1
    return np.diff(lc)[keep]


def history_returns(df: pd.DataFrame, origin_ms: int, window_days: int = WINDOW_DAYS) -> np.ndarray:
    """Returns from the `window_days` completed days before `origin_ms` (bars that ended by the origin)."""
    d = _clean_days(df)
    first = int(origin_ms) - window_days * DAY_MS
    d = d[(d["open_time_ms"] >= first) & (d["open_time_ms"] + DAY_MS <= int(origin_ms))]
    return daily_log_returns(d)


def _variance_path(r: np.ndarray, a: float, b: float, var_mean: float) -> np.ndarray:
    """s2[0] = var_mean; s2[t] = w + a*r[t-1]^2 + b*s2[t-1], for t = 0..n (the last entry is the forecast)."""
    w = (1.0 - a - b) * var_mean
    x = w + a * r * r
    tail, _ = lfilter([1.0], [1.0, -b], x, zi=[b * var_mean])
    return np.concatenate([[var_mean], tail])


def _nll(params: np.ndarray, r: np.ndarray, var_mean: float) -> float:
    a, b = float(params[0]), float(params[1])
    if a < 0 or b < 0 or a + b > MAX_PERSISTENCE:
        return 1e18
    s2 = _variance_path(r, a, b, var_mean)[:-1]
    if not np.all(np.isfinite(s2)) or np.any(s2 <= 0):
        return 1e18
    return float(0.5 * np.sum(np.log(s2) + r * r / s2))


def fit_garch(returns: np.ndarray) -> GarchFit:
    """Zero-mean GARCH(1,1) with variance targeting; the registered default when the fit fails."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    var_mean = float(np.mean(r * r)) if len(r) else 0.0
    a, b, fallback = FALLBACK_A, FALLBACK_B, True
    if len(r) >= 2 and var_mean > 0.0:
        res = minimize(
            _nll, np.array(START), args=(r, var_mean), method="SLSQP",
            bounds=[(0.0, MAX_A), (0.0, MAX_B)],
            constraints=[{"type": "ineq", "fun": lambda p: MAX_PERSISTENCE - p[0] - p[1]}],
        )
        if res.success and np.all(np.isfinite(res.x)) and _nll(res.x, r, var_mean) < 1e17:
            a = float(min(max(res.x[0], 0.0), MAX_A))
            b = float(min(max(res.x[1], 0.0), MAX_B))
            if a + b > MAX_PERSISTENCE:
                b = MAX_PERSISTENCE - a
            fallback = False
    if var_mean <= 0.0:
        return GarchFit(a, b, 0.0, 0.0, 0.0, np.zeros(1), True, len(r))
    s2 = _variance_path(r, a, b, var_mean)
    z = r / np.sqrt(s2[:-1])
    z = z - z.mean()
    z = z / math.sqrt(float(np.mean(z * z)))
    return GarchFit(a, b, (1.0 - a - b) * var_mean, var_mean, float(s2[-1]), z, fallback, len(r))


def conditional_variance(returns: np.ndarray, fit: GarchFit) -> np.ndarray:
    """The fitted daily variance on each day of the history (excluding the one-day-ahead forecast)."""
    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    return _variance_path(r, fit.a, fit.b, fit.var_mean)[:-1]


def simulate(fit: GarchFit, horizon_days: int, *, n_paths: int = N_PATHS, seed: int) -> Paths:
    """Driftless filtered-historical-simulation paths with Brownian-bridge daily highs and lows."""
    h = int(horizon_days)
    if h < 1:
        raise ValueError("horizon_days must be at least 1")
    rng = np.random.default_rng(seed)
    pool = fit.residuals
    close = np.empty((n_paths, h))
    high = np.empty((n_paths, h))
    low = np.empty((n_paths, h))
    var = np.empty((n_paths, h))
    s2 = np.full(n_paths, fit.s2_next)
    x0 = np.zeros(n_paths)
    for d in range(h):
        z = pool[rng.integers(0, len(pool), n_paths)]
        r = np.sqrt(s2) * z
        x1 = x0 + r
        u_hi = np.clip(rng.random(n_paths), 1e-300, 1.0)
        u_lo = np.clip(rng.random(n_paths), 1e-300, 1.0)
        span = (x1 - x0) ** 2
        high[:, d] = 0.5 * (x0 + x1 + np.sqrt(span - 2.0 * s2 * np.log(u_hi)))
        low[:, d] = 0.5 * (x0 + x1 - np.sqrt(span - 2.0 * s2 * np.log(u_lo)))
        close[:, d] = x1
        var[:, d] = s2
        s2 = fit.w + fit.a * r * r + fit.b * s2
        x0 = x1
    return Paths(close, high, low, var)


def forecast(df: pd.DataFrame, origin_ms: int, *, horizon_days: int, seed: int,
             n_paths: int = N_PATHS) -> Optional[Tuple[GarchFit, Paths]]:
    """Fit on the history before `origin_ms` and simulate `horizon_days`; None with too little history."""
    r = history_returns(df, origin_ms)
    if len(r) < MIN_RETURNS:
        return None
    fit = fit_garch(r)
    return fit, simulate(fit, horizon_days, n_paths=n_paths, seed=seed)


def _upto(arr: np.ndarray, days: Optional[int]) -> np.ndarray:
    return arr if days is None else arr[:, : int(days)]


def prob_touch(paths: Paths, level_log: float, days: Optional[int] = None) -> float:
    """Chance the price touches `exp(level_log)` x start within `days` (all days if None)."""
    if level_log >= 0:
        return float(np.mean(_upto(paths.high, days).max(axis=1) >= level_log))
    return float(np.mean(_upto(paths.low, days).min(axis=1) <= level_log))


def prob_close_above(paths: Paths, level_log: float, days: Optional[int] = None) -> float:
    return float(np.mean(_upto(paths.close, days)[:, -1] > level_log))


def band(paths: Paths, coverage: float, days: Optional[int] = None) -> Tuple[float, float]:
    """Central `coverage` interval of the final close, in log price relative to the start."""
    tail = (1.0 - float(coverage)) / 2.0
    end = _upto(paths.close, days)[:, -1]
    return float(np.quantile(end, tail)), float(np.quantile(end, 1.0 - tail))


def first_touch(paths: Paths, up_log: float, down_log: float, *, seed: int,
                days: Optional[int] = None) -> Tuple[float, float, float]:
    """(up first, down first, neither) for an upper and a lower level; a day touching both is a coin flip."""
    hi = _upto(paths.high, days) >= up_log
    lo = _upto(paths.low, days) <= down_log
    n_days = hi.shape[1]
    never = n_days + 1
    d_up = np.where(hi.any(axis=1), hi.argmax(axis=1), never)
    d_dn = np.where(lo.any(axis=1), lo.argmax(axis=1), never)
    flip = np.random.default_rng(seed).random(len(d_up)) < 0.5
    up_first = (d_up < d_dn) | ((d_up == d_dn) & (d_up < never) & flip)
    dn_first = (d_dn < d_up) | ((d_up == d_dn) & (d_dn < never) & ~flip)
    p_up, p_dn = float(np.mean(up_first)), float(np.mean(dn_first))
    return p_up, p_dn, 1.0 - p_up - p_dn


__all__ = [
    "DAY_MS", "FALLBACK_A", "FALLBACK_B", "GarchFit", "MIN_RETURNS", "N_PATHS", "Paths", "WINDOW_DAYS", "band",
    "conditional_variance",
    "daily_log_returns", "first_touch", "fit_garch", "forecast", "history_returns", "prob_close_above", "prob_touch",
    "seed_for", "simulate",
]
