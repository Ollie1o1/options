"""Short-horizon (4h, 12h, 24h, 48h) intraday session-volatility Odds model for higher-leverage trades.

Pure, zero-I/O filtered historical simulation on completed 1-hour candles:
  1. Estimates empirical UTC hour-of-day (0..23) and weekend volatility seasonality, shrunk toward 1.0.
  2. Runs a deseasonalized hourly EWMA volatility filter (`lambda = 0.94`) and extracts real standardized
     hourly residuals (fat tails and wicks stay in).
  3. Simulates driftless 48-hour paths starting at the exact current UTC clock hour (re-applying future
     session seasonality hour-by-hour, with exact Brownian-bridge intra-hour highs and lows).

Honesty rule:
  - Move size and touch odds only; paths have zero drift and NEVER forecast direction.
  - Strictly labelled `unchecked` until calibrated on unread intraday history (unlike 7-day Crypto Odds).
"""
from __future__ import annotations

import datetime as dt
import math
import zlib
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.pricing import isolated_liquidation_price

HOUR_MS = 3_600_000
MIN_RETURNS = 168                 # at least 7 days of hourly returns
HORIZONS: Tuple[int, ...] = (4, 12, 24, 48)
MAX_HORIZON = max(HORIZONS)
EWMA_LAMBDA = 0.94                # ~11-hour half-life on hourly bars
HOUR_SHRINK_K = 10.0
WKND_SHRINK_K = 48.0
N_PATHS = 8_000
LEVERAGE_STEPS: Tuple[int, ...] = (3, 5, 10, 20)

SESSIONS: Tuple[Tuple[str, Tuple[int, ...]], ...] = (
    ("Asia (00–07 UTC)", tuple(range(0, 8))),
    ("London (08–12 UTC)", tuple(range(8, 13))),
    ("US Open (13–16 UTC)", tuple(range(13, 17))),
    ("US PM (17–20 UTC)", tuple(range(17, 21))),
    ("Late (21–23 UTC)", tuple(range(21, 24))),
)


@dataclass(frozen=True)
class IntradayFit:
    hour_mult: np.ndarray          # length 24, RMS-normalized around 1.0
    weekend_mult: float
    var_mean: float                # long-run deseasonalized hourly variance
    v_next: float                  # one-hour-ahead deseasonalized variance
    residuals: np.ndarray          # demeaned, unit-variance hourly shocks
    n_returns: int

    @property
    def vol_regime_ratio(self) -> float:
        return math.sqrt(self.v_next / self.var_mean) if self.var_mean > 0 else 1.0


@dataclass(frozen=True)
class IntradayPaths:
    close: np.ndarray              # shape (n_paths, horizon_hours), log relative to start
    high: np.ndarray
    low: np.ndarray
    step_mult: np.ndarray          # length horizon_hours, seasonality applied to each future hour


def seed_for(coin: str, now_ms: int) -> int:
    hour_bucket = int(now_ms) // HOUR_MS
    return zlib.crc32(f"intraday_odds|{coin.upper()}|{hour_bucket}".encode())


def _session_for_hour(utc_hour: int) -> str:
    h = int(utc_hour) % 24
    for name, hrs in SESSIONS:
        if h in hrs:
            return name
    return SESSIONS[0][0]


def _clean_hourly(df: Optional[pd.DataFrame], now_ms: int) -> Optional[pd.DataFrame]:
    if df is None or df.empty or "open_time_ms" not in df.columns or "close" not in df.columns:
        return None
    d = df[["open_time_ms", "close"]].apply(pd.to_numeric, errors="coerce")
    ok = (
        np.isfinite(d.to_numpy(dtype=float)).all(axis=1)
        & (d["close"].to_numpy(dtype=float) > 0.0)
        & (d["open_time_ms"].to_numpy(dtype=np.int64) + HOUR_MS <= int(now_ms))
    )
    d = d[ok].drop_duplicates("open_time_ms", keep="last").sort_values("open_time_ms").reset_index(drop=True)
    return d if len(d) >= MIN_RETURNS + 1 else None


def fit_intraday(df: Optional[pd.DataFrame], now_ms: int) -> Optional[IntradayFit]:
    """Fit UTC hour-of-day + weekend seasonality and deseasonalized hourly EWMA filter. Pure."""
    d = _clean_hourly(df, now_ms)
    if d is None:
        return None
    ts = d["open_time_ms"].to_numpy(dtype=np.int64)
    lc = np.log(d["close"].to_numpy(dtype=float))
    keep = np.diff(ts) == HOUR_MS
    rets = np.diff(lc)[keep]
    end_ts = ts[1:][keep]
    if len(rets) < MIN_RETURNS:
        return None

    r2 = rets * rets
    base_v = float(np.mean(r2))
    if not (math.isfinite(base_v) and base_v > 0.0):
        return None

    hours = ((end_ts // HOUR_MS) % 24).astype(np.int64)
    # 1970-01-01 was Thursday (weekday=3); Monday=0 .. Saturday=5, Sunday=6
    weekdays = (((end_ts // 86_400_000) + 3) % 7).astype(np.int64)
    is_wknd = weekdays >= 5

    # Empirical weekend vs weekday multiplier, shrunk toward 1.0
    wk_r2 = r2[~is_wknd]
    we_r2 = r2[is_wknd]
    wk_v = float(np.mean(wk_r2)) if len(wk_r2) else base_v
    if len(we_r2) and wk_v > 0.0:
        we_shrunk = (float(np.sum(we_r2)) + WKND_SHRINK_K * wk_v) / (len(we_r2) + WKND_SHRINK_K)
        weekend_mult = float(np.clip(math.sqrt(we_shrunk / wk_v), 0.55, 1.35))
    else:
        weekend_mult = 1.0

    # Deseasonalize weekend effect before estimating 24-hour clock curve
    wk_scale = np.where(is_wknd, weekend_mult, 1.0)
    r2_nowe = r2 / (wk_scale * wk_scale)
    base_nowe = float(np.mean(r2_nowe))
    h_mult: np.ndarray = np.ones(24, dtype=float)
    for h in range(24):
        m = hours == h
        cnt = int(np.sum(m))
        if cnt > 0 and base_nowe > 0.0:
            hv = (float(np.sum(r2_nowe[m])) + HOUR_SHRINK_K * base_nowe) / (cnt + HOUR_SHRINK_K)
            h_mult[h] = float(np.clip(math.sqrt(hv / base_nowe), 0.55, 1.85))
    # Normalize RMS of hourly multipliers to 1.0
    rms_h = math.sqrt(float(np.mean(h_mult * h_mult)))
    if rms_h > 0:
        h_mult = h_mult / rms_h

    season = h_mult[hours] * wk_scale
    u = rets / np.maximum(season, 1e-6)
    var_mean = float(np.mean(u * u))
    if not (math.isfinite(var_mean) and var_mean > 0.0):
        return None

    # Hourly EWMA variance filter with gentle floor/cap against single-bar glitches
    v: np.ndarray = np.empty(len(u) + 1, dtype=float)
    v[0] = var_mean
    v_lo, v_hi = 0.15 * var_mean, 12.0 * var_mean
    a = 1.0 - EWMA_LAMBDA
    for i in range(len(u)):
        nxt = EWMA_LAMBDA * v[i] + a * (u[i] * u[i])
        v[i + 1] = min(max(nxt, v_lo), v_hi)

    z = u / np.sqrt(v[:-1])
    z = z - float(np.mean(z))
    z_sd = math.sqrt(float(np.mean(z * z)))
    if z_sd > 0:
        z = z / z_sd
    return IntradayFit(h_mult, weekend_mult, var_mean, float(v[-1]), z, len(rets))


def simulate(
    fit: IntradayFit,
    *,
    now_ms: int,
    horizon_hours: int = MAX_HORIZON,
    n_paths: int = N_PATHS,
    seed: int = 1,
    fair_price: bool = False,
) -> IntradayPaths:
    """Driftless hourly FHS paths with future UTC session seasonality and Brownian-bridge wicks.

    The registered model has no drift in the log price, so its average price rises by half the variance: harmless for
    how far price moves, but a free gain for a long and a loss for a short. `fair_price=True` takes that out, so the
    average future price is today's; use it whenever money is averaged over the paths.
    """
    h = max(1, int(horizon_hours))
    rng = np.random.default_rng(seed)
    pool = fit.residuals
    close: np.ndarray = np.empty((n_paths, h), dtype=float)
    high: np.ndarray = np.empty((n_paths, h), dtype=float)
    low: np.ndarray = np.empty((n_paths, h), dtype=float)
    step_mult: np.ndarray = np.empty(h, dtype=float)

    v: np.ndarray = np.full(n_paths, fit.v_next, dtype=float)
    v_lo, v_hi = 0.15 * fit.var_mean, 12.0 * fit.var_mean
    a = 1.0 - EWMA_LAMBDA
    x0: np.ndarray = np.zeros(n_paths, dtype=float)
    base_hour_ms = (int(now_ms) // HOUR_MS) * HOUR_MS

    for step in range(h):
        fut_ms = base_hour_ms + (step + 1) * HOUR_MS
        utc_h = int((fut_ms // HOUR_MS) % 24)
        wkday = int(((fut_ms // 86_400_000) + 3) % 7)
        s_mult = float(fit.hour_mult[utc_h] * (fit.weekend_mult if wkday >= 5 else 1.0))
        step_mult[step] = s_mult

        z = pool[rng.integers(0, len(pool), n_paths)]
        u = np.sqrt(v) * z
        r = u * s_mult
        x1 = x0 + r
        s2_eff = v * (s_mult * s_mult)
        if fair_price:
            r = r - 0.5 * s2_eff
            x1 = x0 + r
        u_hi = np.clip(rng.random(n_paths), 1e-300, 1.0)
        u_lo = np.clip(rng.random(n_paths), 1e-300, 1.0)
        span = r * r
        high[:, step] = 0.5 * (x0 + x1 + np.sqrt(span - 2.0 * s2_eff * np.log(u_hi)))
        low[:, step] = 0.5 * (x0 + x1 - np.sqrt(span - 2.0 * s2_eff * np.log(u_lo)))
        close[:, step] = x1

        v = np.clip(EWMA_LAMBDA * v + a * (u * u), v_lo, v_hi)
        x0 = x1

    return IntradayPaths(close, high, low, step_mult)


def prob_touch(paths: IntradayPaths, level_log: float, *, hours: int) -> float:
    h = min(int(hours), paths.close.shape[1])
    if level_log >= 0.0:
        return float(np.mean(paths.high[:, :h].max(axis=1) >= level_log))
    return float(np.mean(paths.low[:, :h].min(axis=1) <= level_log))


def first_touch(
    paths: IntradayPaths,
    up_log: float,
    down_log: float,
    *,
    hours: int,
    seed: int = 1,
) -> Tuple[float, float, float]:
    """(up first, down first, neither) within `hours`; same-hour dual touch breaks 50/50."""
    h = min(int(hours), paths.close.shape[1])
    hi = paths.high[:, :h] >= up_log
    lo = paths.low[:, :h] <= down_log
    any_hi = hi.any(axis=1)
    any_lo = lo.any(axis=1)
    t_hi = np.where(any_hi, np.argmax(hi, axis=1), h + 1)
    t_lo = np.where(any_lo, np.argmax(lo, axis=1), h + 1)
    up_first = t_hi < t_lo
    dn_first = t_lo < t_hi
    ties = (t_hi == t_lo) & any_hi
    if ties.any():
        rng = np.random.default_rng(seed)
        coin = rng.random(int(np.sum(ties))) < 0.5
        up_tie = np.zeros_like(ties)
        dn_tie = np.zeros_like(ties)
        up_tie[ties] = coin
        dn_tie[ties] = ~coin
        up_first = up_first | up_tie
        dn_first = dn_first | dn_tie
    p_up = float(np.mean(up_first))
    p_dn = float(np.mean(dn_first))
    return p_up, p_dn, max(0.0, 1.0 - p_up - p_dn)


def _stop_for_hit_rate(paths: IntradayPaths, *, hours: int, hit_rate: float = 0.20) -> Tuple[float, float]:
    """(downside_stop_frac, upside_stop_frac) touched by `hit_rate` of paths within `hours`."""
    h = min(int(hours), paths.close.shape[1])
    min_log = paths.low[:, :h].min(axis=1)
    max_log = paths.high[:, :h].max(axis=1)
    dn_q = float(np.quantile(min_log, hit_rate))
    up_q = float(np.quantile(max_log, 1.0 - hit_rate))
    return max(0.0, 1.0 - math.exp(dn_q)), max(0.0, math.exp(up_q) - 1.0)


def build_intraday_odds(
    coin: str,
    hourly_df: Optional[pd.DataFrame],
    *,
    price: float,
    now_ms: int,
    max_leverage: int = 20,
    margin_table: Any = None,
    side: Optional[str] = None,
    stop_px: Optional[float] = None,
    target_px: Optional[float] = None,
    n_paths: int = N_PATHS,
) -> Optional[Dict[str, Any]]:
    """Short-horizon (4h/12h/24h/48h) session-vol ranges, stop-noise floors, and liquidation odds. Pure."""
    if not (math.isfinite(price) and price > 0.0):
        return None
    fit = fit_intraday(hourly_df, now_ms)
    if fit is None:
        return None
    seed = seed_for(coin, now_ms)
    paths = simulate(fit, now_ms=now_ms, horizon_hours=MAX_HORIZON, n_paths=n_paths, seed=seed)

    now_dt = dt.datetime.fromtimestamp(int(now_ms) / 1000.0, tz=dt.timezone.utc)
    cur_session = _session_for_hour(now_dt.hour)
    is_wknd_now = now_dt.weekday() >= 5

    session_rows: List[Dict[str, Any]] = []
    for name, hrs in SESSIONS:
        mult = math.sqrt(float(np.mean(fit.hour_mult[list(hrs)] ** 2)))
        session_rows.append({"session": name, "mult": mult, "active": name == cur_session})

    horizon_rows: List[Dict[str, Any]] = []
    for h in HORIZONS:
        end_c = paths.close[:, h - 1]
        b50 = (math.expm1(float(np.quantile(end_c, 0.25))), math.expm1(float(np.quantile(end_c, 0.75))))
        b80 = (math.expm1(float(np.quantile(end_c, 0.10))), math.expm1(float(np.quantile(end_c, 0.90))))
        b95 = (math.expm1(float(np.quantile(end_c, 0.025))), math.expm1(float(np.quantile(end_c, 0.975))))
        dn20, up20 = _stop_for_hit_rate(paths, hours=h, hit_rate=0.20)
        horizon_rows.append({
            "hours": h,
            "session_mult": float(np.mean(paths.step_mult[:h])),
            "band_50": [b50[0], b50[1]],
            "band_80": [b80[0], b80[1]],
            "band_95": [b95[0], b95[1]],
            "stop_20pct_dn": dn20,
            "stop_20pct_up": up20,
        })

    lev_rows: List[Dict[str, Any]] = []
    for lev in LEVERAGE_STEPS:
        if lev > int(max_leverage):
            continue
        row: Dict[str, Any] = {"leverage": lev}
        for s_name in ("long", "short"):
            try:
                liq = isolated_liquidation_price(
                    price, s_name, float(lev), notional_usd=10_000.0,
                    margin_table=margin_table, max_leverage=int(max_leverage),
                ).liq_px
                l_log = math.log(liq / price)
                row[s_name] = {
                    "liq_px": liq,
                    "dist_frac": abs(liq - price) / price,
                    "p_24h": prob_touch(paths, l_log, hours=24),
                    "p_48h": prob_touch(paths, l_log, hours=48),
                }
            except (ValueError, ZeroDivisionError):
                row[s_name] = None
        lev_rows.append(row)

    trade_check: Optional[Dict[str, Any]] = None
    if side in ("long", "short") and stop_px and stop_px > 0:
        s_log = math.log(stop_px / price)
        tc: Dict[str, Any] = {
            "side": side,
            "stop_px": stop_px,
            "target_px": target_px,
            "p_stop": {str(h): prob_touch(paths, s_log, hours=h) for h in HORIZONS},
        }
        if target_px and target_px > 0:
            t_log = math.log(target_px / price)
            for h in (24, 48):
                if side == "long":
                    pu, pdn, pno = first_touch(paths, t_log, s_log, hours=h, seed=seed + h)
                    tc[f"first_{h}h"] = {"target": pu, "stop": pdn, "neither": pno}
                else:
                    pu, pdn, pno = first_touch(paths, s_log, t_log, hours=h, seed=seed + h)
                    tc[f"first_{h}h"] = {"target": pdn, "stop": pu, "neither": pno}
        trade_check = tc

    h4, h24 = horizon_rows[0], horizon_rows[2]
    next_4h_mult = h4["session_mult"]
    vol_ratio = fit.vol_regime_ratio
    lines = [
        f"Intraday session vol ({coin}, unchecked): now in {cur_session}"
        f"{' (weekend)' if is_wknd_now else ''}; next 4h seasonality {next_4h_mult:.2f}x typical, "
        f"short-term vol {vol_ratio:.2f}x its {fit.n_returns // 24}-day baseline.",
        f"Noise stop floors (hit <= 20% of paths by ordinary wicks): "
        f"4h {h4['stop_20pct_dn'] * 100:.1f}% / {h4['stop_20pct_up'] * 100:.1f}%, "
        f"24h {h24['stop_20pct_dn'] * 100:.1f}% / {h24['stop_20pct_up'] * 100:.1f}% (down / up).",
    ]
    return {
        "coin": coin,
        "price": price,
        "asof_ms": int(now_ms),
        "bars_used": fit.n_returns,
        "current_session": cur_session,
        "is_weekend_now": is_wknd_now,
        "weekend_mult": fit.weekend_mult,
        "next_4h_mult": next_4h_mult,
        "vol_regime_ratio": vol_ratio,
        "sessions": session_rows,
        "horizons": horizon_rows,
        "leverage_table": lev_rows,
        "trade_check": trade_check,
        "lines": lines,
        "evidence": _evidence(),
        "_paths": paths,  # stripped before JSON serialization by callers if desired
    }


def _evidence() -> Dict[str, Any]:
    """The registered check's verdict on this model (docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md)."""
    from src.crypto_desk import report_cards as rc

    card = rc.lookup("session_odds")
    return {"label": str(card["grade"]).lower(), "grade": card["grade"], "text": card["sentence"]}


def attach_sweep_stop_odds(sweeps: Sequence[Dict[str, Any]], paths: Optional[IntradayPaths], price: float) -> List[Dict[str, Any]]:
    """Attach 4h and 24h unchecked wick-touch probabilities for each sweep's tight stop."""
    out: List[Dict[str, Any]] = []
    for s in sweeps:
        row = dict(s)
        if paths is not None and price > 0 and s.get("stop") and float(s["stop"]) > 0:
            s_log = math.log(float(s["stop"]) / price)
            row["p_stop_4h"] = prob_touch(paths, s_log, hours=4)
            row["p_stop_24h"] = prob_touch(paths, s_log, hours=24)
        out.append(row)
    return out


__all__ = [
    "HORIZONS", "IntradayFit", "IntradayPaths", "SESSIONS", "attach_sweep_stop_odds",
    "build_intraday_odds", "first_touch", "fit_intraday", "prob_touch", "seed_for", "simulate",
]
