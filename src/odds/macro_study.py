"""Pre-2016 Equity Macro-Day Odds study (docs/PREREG_MACRO_DAYS_ODDS_20261205.md).

Evaluates whether 5-session SPY/QQQ/IWM windows (1994-2015, strictly before the spent 2016+ grid)
that contain an FOMC, CPI, or NFP release move more than the baseline GARCH(1,1) FHS Odds model
allows, and whether a walk-forward event-day variance multiplier `k_event` fixes coverage and
beats the baseline on touch Brier skill.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import odds_model as core
from src.odds import equity_model as em
from src.odds import macro_calendar as mc
from src.odds.equity_study import BANDS, TOUCH, complete, levels
from src.paths import repo_path

TICKERS: Tuple[str, ...] = ("SPY", "QQQ", "IWM")
END_DATE = "2015-12-31"
HORIZON = 5
N_PATHS = 10_000
N_BOOT = 10_000
BOOT_SEED = 20261205
TOL_Z = 2.5
MIN_MACRO_DAYS = 12
MAX_K_EVENT = 3.0


def trailing_macro_variance_ratio(
    returns: np.ndarray,
    return_dates: Sequence[str],
    fit: core.GarchFit,
    macro_dates: Set[str],
    *,
    min_macro_days: int = MIN_MACRO_DAYS,
    max_k: float = MAX_K_EVENT,
) -> float:
    """Walk-forward ratio mean(z_macro^2) / mean(z_nonmacro^2), clipped to [1.0, max_k]."""
    if len(returns) != len(return_dates) or len(returns) < em.MIN_RETURNS or fit.var_mean <= 0:
        return 1.0
    s2 = core.conditional_variance(returns, fit)
    if len(s2) != len(returns):
        return 1.0
    z2 = (returns * returns) / np.maximum(s2, 1e-12)
    is_m = np.array([d in macro_dates for d in return_dates], dtype=bool)
    n_m = int(np.sum(is_m))
    n_nm = int(np.sum(~is_m))
    if n_m < min_macro_days or n_nm < min_macro_days:
        return 1.0
    m_var = float(np.mean(z2[is_m]))
    nm_var = float(np.mean(z2[~is_m]))
    if not (math.isfinite(m_var) and math.isfinite(nm_var) and nm_var > 0):
        return 1.0
    ratio = m_var / nm_var
    return float(min(max(ratio, 1.0), max_k))


def simulate_with_macro_days(
    fit: core.GarchFit,
    horizon_sessions: int,
    *,
    event_steps: Set[int],
    k_event: float,
    n_paths: int = N_PATHS,
    seed: int,
) -> core.Paths:
    """Driftless GARCH(1,1) FHS paths scaling conditional variance by `k_event` on macro steps."""
    h = int(horizon_sessions)
    rng = np.random.default_rng(seed)
    pool = fit.residuals
    close = np.empty((n_paths, h))
    high = np.empty((n_paths, h))
    low = np.empty((n_paths, h))
    var = np.empty((n_paths, h))
    s2 = np.full(n_paths, fit.s2_next)
    x0 = np.zeros(n_paths)
    for d in range(h):
        mult = k_event if d in event_steps else 1.0
        s2_step = s2 * mult
        z = pool[rng.integers(0, len(pool), n_paths)]
        r = np.sqrt(s2_step) * z
        x1 = x0 + r
        u_hi = np.clip(rng.random(n_paths), 1e-300, 1.0)
        u_lo = np.clip(rng.random(n_paths), 1e-300, 1.0)
        span = (x1 - x0) ** 2
        high[:, d] = 0.5 * (x0 + x1 + np.sqrt(span - 2.0 * s2_step * np.log(u_hi)))
        low[:, d] = 0.5 * (x0 + x1 - np.sqrt(span - 2.0 * s2_step * np.log(u_lo)))
        close[:, d] = x1
        var[:, d] = s2_step
        # Feed unscaled innovation back into persistent GARCH state so one-day event variance does not persist.
        r_base = np.sqrt(s2) * z
        s2 = fit.w + fit.a * r_base * r_base + fit.b * s2
        x0 = x1
    return core.Paths(close, high, low, var)


def _window_returns_and_dates(df: pd.DataFrame, origin_idx: int) -> Tuple[np.ndarray, List[str]]:
    lo = max(0, origin_idx - em.SESSIONS + 1)
    closes = df["close"].to_numpy(dtype=float)[lo:origin_idx + 1]
    dates = df["date"].tolist()[lo:origin_idx + 1]
    days = np.array([dt.date.fromisoformat(s).toordinal() for s in dates], dtype=np.int64)
    keep = np.diff(days) <= em.MAX_GAP_DAYS
    log_r = np.diff(np.log(closes))
    out_r: List[float] = []
    out_d: List[str] = []
    for k, ok in enumerate(keep):
        if ok and math.isfinite(float(log_r[k])):
            out_r.append(float(log_r[k]))
            out_d.append(str(dates[k + 1]))
    return np.array(out_r, dtype=float), out_d


def _summarize_paths(paths: core.Paths, lv: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    end = paths.close[:, -1]
    hi = paths.high.max(axis=1)
    lo = paths.low.min(axis=1)
    return {
        "bands": {c: (float(np.quantile(end, (1 - c) / 2)), float(np.quantile(end, 1 - (1 - c) / 2))) for c in BANDS},
        "touch": {name: float(np.mean(hi >= val)) if val >= 0 else float(np.mean(lo <= val)) for name, val in lv},
    }


def _weekly_origins(dates: Sequence[str], end_date: str, horizon: int) -> List[int]:
    weeks: Dict[Tuple[int, int], int] = {}
    for i, d in enumerate(dates):
        if i + horizon >= len(dates):
            continue
        if dates[i + horizon] > end_date:
            continue
        iso = dt.date.fromisoformat(d).isocalendar()
        weeks[(iso[0], iso[1])] = i
    return [weeks[k] for k in sorted(weeks)]


def _score_subset(
    rows: Sequence[Mapping[str, Any]],
    model_key: str,
    ref_key: str,
    lv: Sequence[Tuple[str, float]],
) -> Dict[str, Any]:
    if not rows:
        return {"windows": 0, "dates": 0}
    dates = [str(r["origin"]) for r in rows]
    uniq = sorted(set(dates))
    by_day = {d: np.where(np.array(dates) == d)[0] for d in uniq}
    rng = np.random.default_rng(BOOT_SEED)
    draws = [np.concatenate([by_day[uniq[j]] for j in rng.choice(len(uniq), size=len(uniq), replace=True)]) for _ in range(N_BOOT)]

    bands_out: Dict[str, Any] = {}
    all_bands_pass = True
    for c in BANDS:
        hit = np.array([
            1.0 if r[model_key]["bands"][c][0] <= r["end_log"] <= r[model_key]["bands"][c][1] else 0.0
            for r in rows
        ], dtype=float)
        cov = float(np.mean(hit))
        boot_cov = np.array([float(np.mean(hit[idx])) for idx in draws])
        se = float(np.std(boot_cov, ddof=1))
        tol = TOL_Z * se
        ok = abs(cov - c) <= tol
        if not ok:
            all_bands_pass = False
        bands_out[f"{int(c * 100)}"] = {
            "coverage": round(cov, 4),
            "nominal": c,
            "se": round(se, 4),
            "tol": round(tol, 4),
            "pass": bool(ok),
        }

    # Touch Brier score & skill vs. reference model
    bs_m = np.array([
        float(np.mean([(r[model_key]["touch"][n] - r["touched"][n]) ** 2 for n, _ in lv]))
        for r in rows
    ], dtype=float)
    bs_r = np.array([
        float(np.mean([(r[ref_key]["touch"][n] - r["touched"][n]) ** 2 for n, _ in lv]))
        for r in rows
    ], dtype=float)
    skill = float(1.0 - np.mean(bs_m) / np.mean(bs_r)) if np.mean(bs_r) > 0 else 0.0
    boot_sk = np.array([
        float(1.0 - np.mean(bs_m[idx]) / np.mean(bs_r[idx])) if np.mean(bs_r[idx]) > 0 else 0.0
        for idx in draws
    ])
    sk_lo, sk_hi = float(np.quantile(boot_sk, 0.025)), float(np.quantile(boot_sk, 0.975))
    return {
        "windows": len(rows),
        "dates": len(uniq),
        "bands": bands_out,
        "all_bands_pass": all_bands_pass,
        "brier": round(float(np.mean(bs_m)), 6),
        "ref_brier": round(float(np.mean(bs_r)), 6),
        "brier_skill": round(skill, 5),
        "skill_ci_95": [round(sk_lo, 5), round(sk_hi, 5)],
        "skill_pass": bool(sk_lo > 0.0),
    }


def run_study(
    *,
    tickers: Sequence[str] = TICKERS,
    ohlcv_db: Optional[str] = None,
    calendar_path: Optional[str] = None,
    end_date: str = END_DATE,
    n_paths: int = N_PATHS,
) -> Dict[str, Any]:
    """Execute the preregistered pre-2016 FOMC/CPI/NFP Equity Odds check."""
    odb = ohlcv_db or repo_path(em.DEFAULT_DB)
    macro_dates = mc.macro_dates_set(mc.PRIMARY_KINDS, calendar_path=calendar_path)
    lv = levels(HORIZON)

    all_rows: List[Dict[str, Any]] = []
    macro_abs_moves: List[float] = []
    nonmacro_abs_moves: List[float] = []
    k_values: List[float] = []

    for ticker in tickers:
        df = em.load_history(ticker, odb)
        df = df[df["date"] <= end_date].reset_index(drop=True)
        if df.empty:
            continue
        dates = df["date"].tolist()
        close = df["close"].to_numpy(dtype=float)
        high = df["high"].to_numpy(dtype=float)
        low = df["low"].to_numpy(dtype=float)
        days = np.array([dt.date.fromisoformat(s).toordinal() for s in dates], dtype=np.int64)

        # Descriptive single-day move comparison strictly inside pre-2016 history.
        for j in range(1, len(dates)):
            if days[j] - days[j - 1] <= em.MAX_GAP_DAYS and close[j - 1] > 0 and close[j] > 0:
                mv = abs(close[j] / close[j - 1] - 1.0)
                if dates[j] in macro_dates:
                    macro_abs_moves.append(mv)
                else:
                    nonmacro_abs_moves.append(mv)

        for i in _weekly_origins(dates, end_date, HORIZON):
            if not complete(days, i, HORIZON):
                continue
            r_hist, d_hist = _window_returns_and_dates(df, i)
            if len(r_hist) < em.MIN_RETURNS:
                continue
            fit = core.fit_garch(r_hist)
            horizon_dates = dates[i + 1: i + HORIZON + 1]
            ev_steps = {idx for idx, d in enumerate(horizon_dates) if d in macro_dates}
            k_ev = trailing_macro_variance_ratio(r_hist, d_hist, fit, macro_dates) if ev_steps else 1.0
            if ev_steps:
                k_values.append(k_ev)

            seed = em.seed_for(ticker, dates[i]) + HORIZON
            base_paths = core.simulate(fit, HORIZON, n_paths=n_paths, seed=seed)
            adj_paths = (
                simulate_with_macro_days(fit, HORIZON, event_steps=ev_steps, k_event=k_ev, n_paths=n_paths, seed=seed)
                if ev_steps else base_paths
            )

            c0 = close[i]
            end_log = math.log(close[i + HORIZON] / c0)
            hi_log = math.log(float(np.max(high[i + 1: i + HORIZON + 1])) / c0)
            lo_log = math.log(float(np.min(low[i + 1: i + HORIZON + 1])) / c0)
            touched = {n: (1.0 if hi_log >= val else 0.0) if val >= 0 else (1.0 if lo_log <= val else 0.0) for n, val in lv}

            all_rows.append({
                "ticker": ticker,
                "origin": dates[i],
                "has_macro": bool(ev_steps),
                "n_macro_days": len(ev_steps),
                "k_event": round(k_ev, 4),
                "end_log": end_log,
                "touched": touched,
                "base": _summarize_paths(base_paths, lv),
                "adj": _summarize_paths(adj_paths, lv),
            })

    macro_rows = [r for r in all_rows if r["has_macro"]]
    nonmacro_rows = [r for r in all_rows if not r["has_macro"]]

    base_on_macro = _score_subset(macro_rows, "base", "base", lv)
    adj_on_macro = _score_subset(macro_rows, "adj", "base", lv)
    base_on_nonmacro = _score_subset(nonmacro_rows, "base", "base", lv)

    passed = bool(adj_on_macro.get("all_bands_pass") and adj_on_macro.get("skill_pass"))
    macro_med = float(np.median(macro_abs_moves)) if macro_abs_moves else None
    nonmacro_med = float(np.median(nonmacro_abs_moves)) if nonmacro_abs_moves else None
    macro_mean = float(np.mean(macro_abs_moves)) if macro_abs_moves else None
    nonmacro_mean = float(np.mean(nonmacro_abs_moves)) if nonmacro_abs_moves else None

    return {
        "registration": "docs/PREREG_MACRO_DAYS_ODDS_20261205.md",
        "tickers": list(tickers),
        "end_date": end_date,
        "total_windows": len(all_rows),
        "macro_windows": len(macro_rows),
        "nonmacro_windows": len(nonmacro_rows),
        "k_event_median": round(float(np.median(k_values)), 4) if k_values else 1.0,
        "k_event_mean": round(float(np.mean(k_values)), 4) if k_values else 1.0,
        "descriptive_day_moves": {
            "macro_days_n": len(macro_abs_moves),
            "nonmacro_days_n": len(nonmacro_abs_moves),
            "macro_median_abs": round(macro_med, 5) if macro_med is not None else None,
            "nonmacro_median_abs": round(nonmacro_med, 5) if nonmacro_med is not None else None,
            "macro_mean_abs": round(macro_mean, 5) if macro_mean is not None else None,
            "nonmacro_mean_abs": round(nonmacro_mean, 5) if nonmacro_mean is not None else None,
            "mean_ratio": round(macro_mean / nonmacro_mean, 4) if (macro_mean and nonmacro_mean) else None,
        },
        "baseline_on_nonmacro": base_on_nonmacro,
        "baseline_on_macro": base_on_macro,
        "adjusted_on_macro": adj_on_macro,
        "verdict": "PASS" if passed else "FAIL",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--run" not in args:
        print("Pass --run to execute the registered pre-2016 macro-days study once.")
        return 0
    res = run_study()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
