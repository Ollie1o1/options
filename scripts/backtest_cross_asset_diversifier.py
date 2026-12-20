"""Preregistered estimator for Study A: Cross-Asset Defensive Diversifier Sleeve.

Registration: docs/PREREG_CROSS_ASSET_DIVERSIFIER_20261220.md.
Run once against local `data/equity_ohlcv.db` without tuning.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.equity_playbooks.backtest import load_equity_ohlcv

CROSS_ASSET_UNIVERSE: Tuple[str, ...] = (
    "EFA", "EEM", "IEF", "SHY", "DBC", "HYG", "LQD", "UUP", "SLV", "VNQ",
)
VM_OUTLOOK_UNIVERSE: Tuple[str, ...] = (
    "XLK", "XLF", "XLE", "XLV", "XLI", "XLC", "XLY", "XLP",
    "XLRE", "XLU", "XLB", "SMH", "QQQ", "IWM", "GLD", "TLT",
)

REBAL_STEP = 21
COST_BPS_SIDE = 5.0
CASH_YIELD_ANN = 0.0
CROSS_TARGET_VOL = 0.10
VM_TARGET_VOL = 0.14
SANITY_START = "2007-06-01"
SANITY_END = "2015-12-31"
HOLDOUT_START = "2016-01-04"
HOLDOUT_END = "2026-12-03"
BOOT_RESAMPLES = 10_000
BOOT_BLOCK_LEN = 6
BOOT_SEED = 20261220


def _align_to_spy(
    ohlcv: Dict[str, Tuple[List[str], np.ndarray, np.ndarray]],
    symbols: Sequence[str],
) -> Tuple[List[str], Dict[str, np.ndarray]]:
    spy_dates = ohlcv["SPY"][0]
    n = len(spy_dates)
    idx_map = {d: i for i, d in enumerate(spy_dates)}
    panel: Dict[str, np.ndarray] = {}
    for sym in symbols:
        arr = np.full(n, np.nan, dtype=float)
        if sym in ohlcv:
            ds, cs, _ = ohlcv[sym]
            for d, c in zip(ds, cs):
                pos = idx_map.get(d)
                if pos is not None and math.isfinite(float(c)) and float(c) > 0.0:
                    arr[pos] = float(c)
        panel[sym] = arr
    return spy_dates, panel


def _rv20_at(arr: np.ndarray, t: int) -> Optional[float]:
    if t < 20:
        return None
    seg = arr[t - 20 : t + 1]
    if not np.all(np.isfinite(seg)) or np.any(seg <= 0.0):
        return None
    rets = seg[1:] / seg[:-1] - 1.0
    return float(np.std(rets, ddof=1) * math.sqrt(252.0))


def _basket_rv20_at(panel: Dict[str, np.ndarray], picks: Sequence[str], t: int) -> Optional[float]:
    if not picks or t < 20:
        return None
    cols: List[np.ndarray] = []
    for sym in picks:
        seg = panel[sym][t - 20 : t + 1]
        if not np.all(np.isfinite(seg)) or np.any(seg <= 0.0):
            return None
        cols.append(seg[1:] / seg[:-1] - 1.0)
    mat = np.column_stack(cols)
    basket_rets = np.mean(mat, axis=1)
    return float(np.std(basket_rets, ddof=1) * math.sqrt(252.0))


def _perf(rets: np.ndarray) -> Dict[str, float]:
    n = len(rets)
    eq = np.cumprod(1.0 + rets)
    years = n / 12.0
    cagr = float(eq[-1] ** (1.0 / max(years, 1e-6)) - 1.0)
    sd = float(np.std(rets, ddof=1)) if n > 1 else 0.0
    ann_vol = sd * math.sqrt(12.0)
    sharpe = (float(np.mean(rets)) / max(sd, 1e-12)) * math.sqrt(12.0)
    peaks = np.maximum.accumulate(eq)
    max_dd = float(np.min(eq / peaks - 1.0))
    return {
        "n_months": int(n),
        "cagr": cagr,
        "ann_vol": ann_vol,
        "sharpe": sharpe,
        "max_dd": max_dd,
        "total_return": float(eq[-1] - 1.0),
    }


def _sharpe_vec(mat: np.ndarray) -> np.ndarray:
    means = mat.mean(axis=1)
    sds = mat.std(axis=1, ddof=1)
    return (means / np.maximum(sds, 1e-12)) * math.sqrt(12.0)


def _max_dd_vec(mat: np.ndarray) -> np.ndarray:
    eq = np.cumprod(1.0 + mat, axis=1)
    peaks = np.maximum.accumulate(eq, axis=1)
    return np.min(eq / peaks - 1.0, axis=1)


def _mbb_indices(n: int, block_len: int, n_boot: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n_blocks = int(math.ceil(n / block_len))
    max_start = max(1, n - block_len + 1)
    starts = rng.integers(0, max_start, size=(n_boot, n_blocks))
    offsets = np.arange(block_len, dtype=int)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, n_blocks * block_len)[:, :n]
    return idx


def run_study(db_path: str = "data/equity_ohlcv.db") -> Dict[str, Any]:
    all_syms = sorted(set(CROSS_ASSET_UNIVERSE) | set(VM_OUTLOOK_UNIVERSE) | {"SPY"})
    ohlcv = load_equity_ohlcv(db_path=db_path, symbols=all_syms)
    dates, panel = _align_to_spy(ohlcv, all_syms)

    # Start stepping from first date >= 2007-06-01 that has >= 252 prior SPY bars
    start_idx = next(i for i, d in enumerate(dates) if d >= SANITY_START and i >= 252)

    prev_cross: Dict[str, float] = {}
    prev_vm: Dict[str, float] = {}
    rows: List[Dict[str, Any]] = []

    t = start_idx
    while t + 1 + REBAL_STEP < len(dates):
        sig_date = dates[t]
        exec_idx = t + 1
        exit_idx = exec_idx + REBAL_STEP
        exec_date = dates[exec_idx]
        exit_date = dates[exit_idx]

        # 1. Cross-Asset Diversifier weights at signal close t
        cross_scored: List[Tuple[float, str]] = []
        for sym in CROSS_ASSET_UNIVERSE:
            arr = panel[sym]
            c_t = arr[t]
            c_21 = arr[t - 21]
            c_252 = arr[t - 252]
            if not (math.isfinite(c_t) and math.isfinite(c_21) and math.isfinite(c_252) and c_252 > 0):
                continue
            sma200_seg = arr[t - 199 : t + 1]
            if not np.all(np.isfinite(sma200_seg)):
                continue
            sma200 = float(np.mean(sma200_seg))
            mom = float(c_21 / c_252 - 1.0)
            rv20 = _rv20_at(arr, t)
            if rv20 is None or rv20 <= 0.0:
                continue
            if mom > 0.0 and c_t > sma200:
                score = mom / max(rv20, 0.05)
                cross_scored.append((score, sym))
        cross_scored.sort(reverse=True)
        cross_picks = [s for _, s in cross_scored[:3]]
        if cross_picks:
            b_rv = _basket_rv20_at(panel, cross_picks, t) or 0.10
            c_scale = float(np.clip(CROSS_TARGET_VOL / max(b_rv, 0.04), 0.25, 1.00))
            w_cross = {s: (1.0 / 3.0) * c_scale for s in cross_picks}
        else:
            c_scale = 0.0
            w_cross = {}

        # 2. VM_OUTLOOK_TOP3 weights at signal close t
        vm_scored: List[Tuple[float, str]] = []
        for sym in VM_OUTLOOK_UNIVERSE:
            arr = panel[sym]
            c_21 = arr[t - 21]
            c_252 = arr[t - 252]
            if not (math.isfinite(c_21) and math.isfinite(c_252) and c_252 > 0):
                continue
            # Also require valid execution/exit prices & trailing 20d prices
            if not (math.isfinite(arr[exec_idx]) and math.isfinite(arr[exit_idx])):
                continue
            if _rv20_at(arr, t) is None:
                continue
            vm_scored.append((float(c_21 / c_252 - 1.0), sym))
        vm_scored.sort(reverse=True)
        vm_picks = [s for _, s in vm_scored[:3]]
        vm_brv = _basket_rv20_at(panel, vm_picks, t) or 0.14
        vm_scale = float(np.clip(VM_TARGET_VOL / max(vm_brv, 0.04), 0.25, 1.00))
        w_vm = {s: vm_scale / len(vm_picks) for s in vm_picks}

        # Turnover & net returns over [exec_idx, exit_idx]
        c_turn = sum(abs(w_cross.get(k, 0.0) - prev_cross.get(k, 0.0)) for k in set(w_cross) | set(prev_cross))
        v_turn = sum(abs(w_vm.get(k, 0.0) - prev_vm.get(k, 0.0)) for k in set(w_vm) | set(prev_vm))

        r_cross_gross = sum(
            w * float(panel[s][exit_idx] / panel[s][exec_idx] - 1.0)
            for s, w in w_cross.items()
        )
        r_vm_gross = sum(
            w * float(panel[s][exit_idx] / panel[s][exec_idx] - 1.0)
            for s, w in w_vm.items()
        )
        r_cross = r_cross_gross - c_turn * (COST_BPS_SIDE / 10_000.0)
        r_vm = r_vm_gross - v_turn * (COST_BPS_SIDE / 10_000.0)
        r_blend = 0.70 * r_vm + 0.30 * r_cross
        r_spy = float(panel["SPY"][exit_idx] / panel["SPY"][exec_idx] - 1.0)

        rows.append(
            {
                "signal_date": sig_date,
                "exec_date": exec_date,
                "exit_date": exit_date,
                "cross_picks": cross_picks,
                "cross_invested": round(sum(w_cross.values()), 4),
                "vm_picks": vm_picks,
                "vm_invested": round(sum(w_vm.values()), 4),
                "r_cross": r_cross,
                "r_vm": r_vm,
                "r_blend": r_blend,
                "r_spy": r_spy,
                "c_turn": c_turn,
                "v_turn": v_turn,
            }
        )
        prev_cross = w_cross
        prev_vm = w_vm
        t += REBAL_STEP

    sanity_rows = [r for r in rows if SANITY_START <= r["signal_date"] <= SANITY_END]
    holdout_rows = [r for r in rows if HOLDOUT_START <= r["signal_date"] <= HOLDOUT_END]

    def _summarize_window(wrows: List[Dict[str, Any]], with_boot: bool) -> Dict[str, Any]:
        rc = np.array([r["r_cross"] for r in wrows], dtype=float)
        rv = np.array([r["r_vm"] for r in wrows], dtype=float)
        rb = np.array([r["r_blend"] for r in wrows], dtype=float)
        rs = np.array([r["r_spy"] for r in wrows], dtype=float)
        corr = float(np.corrcoef(rc, rv)[0, 1]) if len(rc) > 2 else float("nan")
        out: Dict[str, Any] = {
            "start_signal": wrows[0]["signal_date"],
            "end_exit": wrows[-1]["exit_date"],
            "n_months": len(wrows),
            "avg_cross_invested": round(float(np.mean([r["cross_invested"] for r in wrows])), 4),
            "avg_vm_invested": round(float(np.mean([r["vm_invested"] for r in wrows])), 4),
            "corr_cross_vs_vm": round(corr, 4),
            "cross_asset": _perf(rc),
            "vm_outlook": _perf(rv),
            "blend_70_30": _perf(rb),
            "spy_bh": _perf(rs),
        }
        if with_boot:
            idx = _mbb_indices(len(rc), BOOT_BLOCK_LEN, BOOT_RESAMPLES, BOOT_SEED)
            rc_b = rc[idx]
            rv_b = rv[idx]
            rb_b = rb[idx]
            sh_c = _sharpe_vec(rc_b)
            sh_v = _sharpe_vec(rv_b)
            sh_b = _sharpe_vec(rb_b)
            dd_v = _max_dd_vec(rv_b)
            dd_b = _max_dd_vec(rb_b)
            d_sh = sh_b - sh_v
            d_dd = dd_b - dd_v  # positive = less severe drawdown (e.g. -0.10 - (-0.15) = +0.05)

            sh_c_ci = [float(np.quantile(sh_c, 0.025)), float(np.quantile(sh_c, 0.975))]
            d_sh_ci = [float(np.quantile(d_sh, 0.025)), float(np.quantile(d_sh, 0.975))]
            d_dd_ci = [float(np.quantile(d_dd, 0.025)), float(np.quantile(d_dd, 0.975))]
            point_d_sh = float(out["blend_70_30"]["sharpe"] - out["vm_outlook"]["sharpe"])
            point_d_dd = float(out["blend_70_30"]["max_dd"] - out["vm_outlook"]["max_dd"])

            h1_pass = bool(sh_c_ci[0] > 0.0 and out["cross_asset"]["max_dd"] > -0.15)
            h2_pass = bool(
                point_d_sh > 0.0
                and point_d_dd > 0.0
                and (d_sh_ci[0] > 0.0 or d_dd_ci[0] > 0.0)
                and corr < 0.70
            )
            if h1_pass and h2_pass:
                verdict = "VALIDATED"
            elif (d_dd_ci[0] > 0.0 and corr < 0.70 and point_d_sh >= 0.0) or h1_pass:
                verdict = "LEAD"
            else:
                verdict = "CLOSED"

            out["bootstrap"] = {
                "n_resamples": BOOT_RESAMPLES,
                "block_len": BOOT_BLOCK_LEN,
                "seed": BOOT_SEED,
                "cross_sharpe_ci95": [round(x, 4) for x in sh_c_ci],
                "delta_sharpe_point": round(point_d_sh, 4),
                "delta_sharpe_ci95": [round(x, 4) for x in d_sh_ci],
                "delta_maxdd_point": round(point_d_dd, 4),
                "delta_maxdd_ci95": [round(x, 4) for x in d_dd_ci],
            }
            out["tests"] = {"H1_pass": h1_pass, "H2_pass": h2_pass, "verdict": verdict}
        return out

    return {
        "study_id": "cross-asset-diversifier-tfsa",
        "prereg": "docs/PREREG_CROSS_ASSET_DIVERSIFIER_20261220.md",
        "sanity_pre2016": _summarize_window(sanity_rows, with_boot=False),
        "holdout_2016_2026": _summarize_window(holdout_rows, with_boot=True),
    }


def main() -> int:
    res = run_study()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
