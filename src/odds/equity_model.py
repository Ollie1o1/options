"""The registered stock and ETF Odds model (docs/PREREG_EQUITY_ODDS_CALIBRATION_20261204.md).

The same engine as the checked crypto model (`src.crypto_desk.odds_model`: zero-mean GARCH(1,1) with variance
targeting, filtered historical simulation, Brownian-bridge daily extremes, no drift), on trading sessions:

- History is the `SESSIONS` most recent stored sessions up to and including the origin's close. A return across a gap
  of more than `MAX_GAP_DAYS` calendar days (a missing session) is dropped.
- For single stocks, earnings reaction sessions are dropped from the fit and the residual pool. When one falls inside
  the horizon, that session's return is drawn from the stock's own last `JUMP_HISTORY` reactions, each with a random
  sign, and the variance is not updated on it.

Pure apart from `load_history`, which reads `data/equity_ohlcv.db` (split and dividend adjusted closes: only
percentage moves are used here, never a stored level against a strike).
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
import zlib
from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import odds_model as core

SESSIONS = 1000
MIN_RETURNS = 500
MAX_GAP_DAYS = 4
JUMP_HISTORY = 12
MIN_JUMPS = 4
N_PATHS = 20_000           # the screen; the registered check used 10,000
DEFAULT_DB = "data/equity_ohlcv.db"


def load_history(ticker: str, db_path: str = DEFAULT_DB) -> pd.DataFrame:
    """Stored sessions for `ticker`: date (ISO), close, high, low, volume, oldest first."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        df = pd.read_sql_query(
            "SELECT date, close, high, low, volume FROM ohlcv WHERE ticker = ? ORDER BY date", con, params=(ticker,)
        )
    finally:
        con.close()
    df["date"] = df["date"].astype(str).str[:10]
    return df[np.isfinite(df["close"].astype(float)) & (df["close"].astype(float) > 0)].reset_index(drop=True)


def seed_for(ticker: str, origin: str) -> int:
    return zlib.crc32(f"equity-odds|{ticker.upper()}|{origin}".encode())


def _days(dates: Sequence[str]) -> np.ndarray:
    return np.array([dt.date.fromisoformat(d).toordinal() for d in dates], dtype=np.int64)


def fit_returns(df: pd.DataFrame, origin_idx: int, reaction_idx: Iterable[int] = ()) -> np.ndarray:
    """Log returns for the fit: the `SESSIONS` sessions ending at `origin_idx`, without gaps or reaction sessions."""
    lo = max(0, origin_idx - SESSIONS + 1)
    close = df["close"].to_numpy(dtype=float)[lo:origin_idx + 1]
    days = _days(df["date"].tolist()[lo:origin_idx + 1])
    r = np.diff(np.log(close))
    keep = np.diff(days) <= MAX_GAP_DAYS
    skip = {i - lo - 1 for i in reaction_idx if lo < i <= origin_idx}      # return i-1 -> i is index i-lo-1
    if skip:
        keep[[k for k in skip if 0 <= k < len(keep)]] = False
    return r[keep]


def reaction_returns(df: pd.DataFrame, origin_idx: int, reaction_idx: Iterable[int]) -> np.ndarray:
    """The last `JUMP_HISTORY` reaction-session log returns at or before the origin (oldest first)."""
    close = df["close"].to_numpy(dtype=float)
    days = _days(df["date"].tolist())
    got = []
    for i in sorted(set(reaction_idx)):
        if 0 < i <= origin_idx and days[i] - days[i - 1] <= MAX_GAP_DAYS:
            got.append(math.log(close[i] / close[i - 1]))
    return np.array(got[-JUMP_HISTORY:], dtype=float)


def simulate(fit: core.GarchFit, horizon: int, *, n_paths: int, seed: int, jump_day: Optional[int] = None,
             jump_pool: Optional[np.ndarray] = None) -> core.Paths:
    """The crypto engine's paths; with a jump, that session's return comes from the reaction pool with a random sign."""
    if jump_day is None or jump_pool is None or len(jump_pool) < MIN_JUMPS:
        return core.simulate(fit, horizon, n_paths=n_paths, seed=seed)
    rng = np.random.default_rng(seed)
    pool, jumps = fit.residuals, np.abs(np.asarray(jump_pool, dtype=float))
    close, high, low, var = (np.empty((n_paths, horizon)) for _ in range(4))
    s2 = np.full(n_paths, fit.s2_next)
    x0 = np.zeros(n_paths)
    for d in range(horizon):
        if d == jump_day:
            r = jumps[rng.integers(0, len(jumps), n_paths)] * np.where(rng.random(n_paths) < 0.5, -1.0, 1.0)
        else:
            r = np.sqrt(s2) * pool[rng.integers(0, len(pool), n_paths)]
        x1 = x0 + r
        span = (x1 - x0) ** 2
        u_hi = np.clip(rng.random(n_paths), 1e-300, 1.0)
        u_lo = np.clip(rng.random(n_paths), 1e-300, 1.0)
        high[:, d] = 0.5 * (x0 + x1 + np.sqrt(span - 2.0 * s2 * np.log(u_hi)))
        low[:, d] = 0.5 * (x0 + x1 - np.sqrt(span - 2.0 * s2 * np.log(u_lo)))
        close[:, d] = x1
        var[:, d] = s2
        if d != jump_day:
            s2 = fit.w + fit.a * r * r + fit.b * s2
        x0 = x1
    return core.Paths(close, high, low, var)


@dataclass(frozen=True)
class Forecast:
    fit: core.GarchFit
    paths: core.Paths
    jump_day: Optional[int]          # session index inside the horizon (0 = first session), when a jump was drawn
    jump_short: bool                 # a reaction is inside the horizon but there were too few past ones to draw from
    fit_returns: np.ndarray


def forecast(df: pd.DataFrame, origin_idx: int, horizon: int, *, seed: int, n_paths: int = N_PATHS,
             reaction_idx: Sequence[int] = (), future_reaction: Optional[int] = None) -> Optional[Forecast]:
    """Fit at `origin_idx` and simulate `horizon` sessions. `future_reaction` is the horizon session (0-based) of an
    earnings reaction, if any. None when there is too little history."""
    r = fit_returns(df, origin_idx, reaction_idx)
    if len(r) < MIN_RETURNS:
        return None
    fit = core.fit_garch(r)
    pool = reaction_returns(df, origin_idx, reaction_idx) if future_reaction is not None else None
    use_jump = future_reaction is not None and pool is not None and len(pool) >= MIN_JUMPS
    paths = simulate(fit, horizon, n_paths=n_paths, seed=seed, jump_day=future_reaction if use_jump else None,
                     jump_pool=pool if use_jump else None)
    return Forecast(fit, paths, future_reaction if use_jump else None, future_reaction is not None and not use_jump, r)


# ── Trading calendar for the live screen ─────────────────────────────────

def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    d = dt.date(year, month, 1)
    d += dt.timedelta(days=(weekday - d.weekday()) % 7)
    return d + dt.timedelta(weeks=n - 1)


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    d = dt.date(year, month + 1, 1) - dt.timedelta(days=1) if month < 12 else dt.date(year, 12, 31)
    return d - dt.timedelta(days=(d.weekday() - weekday) % 7)


def _observed(d: dt.date) -> dt.date:
    return d - dt.timedelta(days=1) if d.weekday() == 5 else d + dt.timedelta(days=1) if d.weekday() == 6 else d


def _easter(year: int) -> dt.date:
    a, b, c = year % 19, year // 100, year % 100
    d, e = b // 4, b % 4
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    j, k = c // 4, c % 4
    m = (a + 11 * h) // 319
    r = (2 * e + 2 * j - k - h + m + 32) % 7
    month = (h - m + r + 90) // 25
    return dt.date(year, month, (h - m + r + month + 19) % 32)


def nyse_holidays(year: int) -> Set[dt.date]:
    """Full-day NYSE closures under the current rules (no one-off closures)."""
    days = {
        _observed(dt.date(year, 1, 1)), _nth_weekday(year, 1, 0, 3), _nth_weekday(year, 2, 0, 3),
        _easter(year) - dt.timedelta(days=2), _last_weekday(year, 5, 0), _observed(dt.date(year, 7, 4)),
        _nth_weekday(year, 9, 0, 1), _nth_weekday(year, 11, 3, 4), _observed(dt.date(year, 12, 25)),
    }
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))
    return {d for d in days if d.year == year}


def sessions_between(start: dt.date, end: dt.date) -> List[dt.date]:
    """Trading sessions after `start` up to and including `end`."""
    out: List[dt.date] = []
    hol: Set[dt.date] = set()
    for y in range(start.year, end.year + 1):
        hol |= nyse_holidays(y)
    d = start + dt.timedelta(days=1)
    while d <= end:
        if d.weekday() < 5 and d not in hol:
            out.append(d)
        d += dt.timedelta(days=1)
    return out


__all__ = [
    "DEFAULT_DB", "Forecast", "JUMP_HISTORY", "MAX_GAP_DAYS", "MIN_JUMPS", "MIN_RETURNS", "N_PATHS", "SESSIONS",
    "fit_returns", "forecast", "load_history", "nyse_holidays", "reaction_returns", "seed_for", "sessions_between",
    "simulate",
]
