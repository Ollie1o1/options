"""Registered challenger study: Odds Engine v2 (GJR-GARCH + Empirical OHLC Wicks) vs. v1 baseline.

Registration: docs/PREREG_ODDS_V2_WICKS_GJR_20261205.md.

Runs strictly on 10 unread pre-2016 non-index ETFs (`TLT`, `GLD`, `XLE`, `XLF`, `XLK`, `XLV`,
`EEM`, `VNQ`, `SMH`, `XBI` through `2015-12-31`) — zero overlap with `equity-odds-calibration`
(2016-2026) and zero overlap with `macro-days-odds-equity` (SPY/QQQ/IWM 1994-2015).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import odds_model as core
from src.odds import equity_model as em
from src.odds import model_v2 as mv2
from src.odds.equity_study import BANDS, complete, levels
from src.paths import repo_path

TICKERS: Tuple[str, ...] = ("TLT", "GLD", "XLE", "XLF", "XLK", "XLV", "EEM", "VNQ", "SMH", "XBI")
END_DATE = "2015-12-31"
HORIZON = 5
N_PATHS = 5_000
N_BOOT = 10_000
BOOT_SEED = 20261207
TOL_Z = 2.5


def _weekly_origins(dates: Sequence[str], end_date: str, horizon: int) -> List[int]:
    weeks: Dict[Tuple[int, int], int] = {}
    for i, d in enumerate(dates):
        if i + horizon >= len(dates) or dates[i + horizon] > end_date:
            continue
        iso = dt.date.fromisoformat(d).isocalendar()
        weeks[(iso[0], iso[1])] = i
    return [weeks[k] for k in sorted(weeks)]


def _summarize(paths: core.Paths, lv: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    end = paths.close[:, -1]
    hi = paths.high.max(axis=1)
    lo = paths.low.min(axis=1)
    return {
        "bands": {c: (float(np.quantile(end, (1 - c) / 2)), float(np.quantile(end, 1 - (1 - c) / 2))) for c in BANDS},
        "touch": {name: float(np.mean(hi >= val)) if val >= 0 else float(np.mean(lo <= val)) for name, val in lv},
    }


def _rare_touch_calibration(rows: Sequence[Mapping[str, Any]], key: str, lv: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    """Reliability in the 0-10% predicted touch bucket (where Brownian-bridge wicks under-called)."""
    said: List[float] = []
    happened: List[float] = []
    for r in rows:
        for name, _ in lv:
            p = float(r[key]["touch"][name])
            if p < 0.10:
                said.append(p)
                happened.append(float(r["touched"][name]))
    if not said:
        return {"n": 0, "avg_said": None, "happened": None}
    return {
        "n": len(said),
        "avg_said": round(float(np.mean(said)), 4),
        "happened": round(float(np.mean(happened)), 4),
        "gap": round(float(np.mean(happened) - np.mean(said)), 4),
    }


def _score_against(
    rows: Sequence[Mapping[str, Any]],
    model_key: str,
    ref_key: str,
    lv: Sequence[Tuple[str, float]],
) -> Dict[str, Any]:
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
        se = float(np.std([float(np.mean(hit[idx])) for idx in draws], ddof=1))
        tol = TOL_Z * se
        ok = abs(cov - c) <= tol
        if not ok:
            all_bands_pass = False
        bands_out[f"{int(c * 100)}"] = {"coverage": round(cov, 4), "se": round(se, 4), "tol": round(tol, 4), "pass": bool(ok)}

    bs_m = np.array([float(np.mean([(r[model_key]["touch"][n] - r["touched"][n]) ** 2 for n, _ in lv])) for r in rows], dtype=float)
    bs_r = np.array([float(np.mean([(r[ref_key]["touch"][n] - r["touched"][n]) ** 2 for n, _ in lv])) for r in rows], dtype=float)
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
        "brier_skill_vs_v1": round(skill, 5),
        "skill_ci_95": [round(sk_lo, 5), round(sk_hi, 5)],
        "skill_pass": bool(sk_lo > 0.0),
        "rare_touch_0_10pct": _rare_touch_calibration(rows, model_key, lv),
    }


def run_study(
    *,
    tickers: Sequence[str] = TICKERS,
    ohlcv_db: Optional[str] = None,
    end_date: str = END_DATE,
    n_paths: int = N_PATHS,
) -> Dict[str, Any]:
    """Run the registered v2 (GJR-GARCH + empirical OHLC wicks) vs. v1 study on unread pre-2016 ETFs."""
    odb = ohlcv_db or repo_path(em.DEFAULT_DB)
    lv = levels(HORIZON)
    rows: List[Dict[str, Any]] = []
    v2_fallbacks = 0
    v1_fallbacks = 0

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

        for i in _weekly_origins(dates, end_date, HORIZON):
            if not complete(days, i, HORIZON):
                continue
            lo_idx = max(0, i - em.SESSIONS + 1)
            c_win = close[lo_idx:i + 1]
            h_win = high[lo_idx:i + 1]
            l_win = low[lo_idx:i + 1]
            d_win = days[lo_idx:i + 1]
            keep = np.diff(d_win) <= em.MAX_GAP_DAYS
            r, w_up, w_dn = mv2.extract_ohlc_triples(c_win, h_win, l_win, keep_mask=keep)
            if len(r) < em.MIN_RETURNS:
                continue

            fit_v1 = core.fit_garch(r)
            fit_v2 = mv2.fit_gjr_ohlc(r, w_up, w_dn)
            if fit_v1.fallback:
                v1_fallbacks += 1
            if fit_v2.fallback:
                v2_fallbacks += 1

            seed = em.seed_for(ticker, dates[i]) + HORIZON
            p_v1 = core.simulate(fit_v1, HORIZON, n_paths=n_paths, seed=seed)
            p_v2 = mv2.simulate_v2(fit_v2, HORIZON, n_paths=n_paths, seed=seed, empirical_wicks=True)
            p_gjr_bb = mv2.simulate_v2(fit_v2, HORIZON, n_paths=n_paths, seed=seed, empirical_wicks=False)

            c0 = close[i]
            end_log = math.log(close[i + HORIZON] / c0)
            hi_log = math.log(float(np.max(high[i + 1: i + HORIZON + 1])) / c0)
            lo_log = math.log(float(np.min(low[i + 1: i + HORIZON + 1])) / c0)
            touched = {n: (1.0 if hi_log >= val else 0.0) if val >= 0 else (1.0 if lo_log <= val else 0.0) for n, val in lv}

            rows.append({
                "ticker": ticker,
                "origin": dates[i],
                "end_log": end_log,
                "touched": touched,
                "v1": _summarize(p_v1, lv),
                "v2": _summarize(p_v2, lv),
                "gjr_bb": _summarize(p_gjr_bb, lv),
            })

    s_v1 = _score_against(rows, "v1", "v1", lv)
    s_v2 = _score_against(rows, "v2", "v1", lv)
    s_gjr = _score_against(rows, "gjr_bb", "v1", lv)
    passed = bool(s_v2["all_bands_pass"] and s_v2["skill_pass"])
    return {
        "registration": "docs/PREREG_ODDS_V2_WICKS_GJR_20261205.md",
        "tickers": list(tickers),
        "end_date": end_date,
        "windows": len(rows),
        "v1_fallbacks": v1_fallbacks,
        "v2_fallbacks": v2_fallbacks,
        "v1_baseline": s_v1,
        "v2_gjr_ohlc": s_v2,
        "ablation_gjr_brownian": s_gjr,
        "verdict": "PASS" if passed else "FAIL",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if "--run" not in args:
        print("Pass --run to execute the registered Odds v2 study once.")
        return 0
    print(json.dumps(run_study(), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
