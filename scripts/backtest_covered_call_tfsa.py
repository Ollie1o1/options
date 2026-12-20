"""Preregistered estimator for Study B: Conditional Covered-Call Overwrite on Real Dolt Chains.

Registration: docs/PREREG_COVERED_CALL_TFSA_20261220.md.
Run once against local `data/dolt_options.db` without tuning.
"""
from __future__ import annotations

import bisect
import datetime as dt
import json
import math
import sqlite3
from contextlib import closing
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

UNIVERSE_15: Tuple[str, ...] = (
    "XLV", "XLI", "MSFT", "META", "AMD", "UNH", "QCOM",
    "TMO", "WM", "LMT", "DUK", "T", "CF", "WELL", "IDXX",
)
TFSA_ETFS: Tuple[str, ...] = ("XLV", "XLI")

START_MONTH = "2020-03"
END_MONTH = "2026-05"
TARGET_DTE = 35
MIN_DTE = 28
MAX_DTE = 49
TARGET_DELTA = 0.25
MIN_DELTA = 0.15
MAX_DELTA = 0.32
MAX_ASK_OVER_MID = 2.5
VRP_THRESHOLD = 1.15
FEE_PER_SHARE = 0.0065  # $0.65 per 100-share contract
PRIMARY_K = 0.35
SENSITIVITY_KS: Tuple[float, ...] = (0.20, 0.35, 0.50)
BOOT_RESAMPLES = 10_000
BOOT_SEED = 20261220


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


def _select_contract(
    chain_rows: Sequence[Tuple[str, float, float, float, Optional[float], Optional[float]]],
    entry_date: dt.date,
    spot: float,
) -> Optional[Dict[str, Any]]:
    """Select ~35 DTE, ~0.25 delta liquid call and compute ATM IV."""
    by_exp: Dict[str, List[Tuple[float, float, float, Optional[float], Optional[float]]]] = {}
    for exp_s, strike, bid, ask, iv, delta in chain_rows:
        try:
            dte = (dt.date.fromisoformat(exp_s) - entry_date).days
        except ValueError:
            continue
        if MIN_DTE <= dte <= MAX_DTE:
            by_exp.setdefault(exp_s, []).append((strike, bid, ask, iv, delta))
    if not by_exp:
        return None

    # Choose expiration closest to TARGET_DTE that contains a valid 0.15-0.32 delta liquid call
    ordered_exps = sorted(
        by_exp.keys(),
        key=lambda e: (abs((dt.date.fromisoformat(e) - entry_date).days - TARGET_DTE), e),
    )
    for exp_s in ordered_exps:
        rows = by_exp[exp_s]
        cands: List[Tuple[float, float, float, float, float, float]] = []
        for strike, bid, ask, iv, delta in rows:
            if bid is None or ask is None or bid <= 0.0 or ask < bid or delta is None:
                continue
            mid = 0.5 * (bid + ask)
            if mid <= 0.0 or (ask / mid) > MAX_ASK_OVER_MID:
                continue
            if MIN_DELTA <= delta <= MAX_DELTA:
                cands.append((abs(delta - TARGET_DELTA), strike, bid, ask, mid, delta))
        if not cands:
            continue
        cands.sort(key=lambda x: (x[0], x[1]))
        _, strike, bid, ask, mid, delta = cands[0]

        # ATM IV from calls in chosen expiration with 0.40 <= delta <= 0.60
        atm_ivs = [
            float(iv)
            for _k, _b, _a, iv, dlt in rows
            if iv is not None and iv > 0.01 and iv < 4.0 and dlt is not None and 0.40 <= dlt <= 0.60
        ]
        if atm_ivs:
            atm_iv = float(np.mean(atm_ivs))
        else:
            fallback = [
                (abs(k - spot), float(iv))
                for k, _b, _a, iv, _dlt in rows
                if iv is not None and iv > 0.01 and iv < 4.0
            ]
            fallback.sort()
            atm_iv = fallback[0][1] if fallback else None

        return {
            "expiration": exp_s,
            "dte": (dt.date.fromisoformat(exp_s) - entry_date).days,
            "strike": float(strike),
            "bid": float(bid),
            "ask": float(ask),
            "mid": float(mid),
            "delta": float(delta),
            "atm_iv": atm_iv,
        }
    return None


def _summarize_portfolio(
    cycles_by_month: Dict[str, List[Dict[str, Any]]],
    *,
    symbols_filter: Optional[Sequence[str]] = None,
    k_val: float = PRIMARY_K,
    with_boot: bool = True,
) -> Dict[str, Any]:
    sym_set = set(symbols_filter) if symbols_filter is not None else None
    months = sorted(cycles_by_month.keys())
    m_bh: List[float] = []
    m_aw: List[float] = []
    m_cond: List[float] = []
    total_obs = 0
    aw_writes = 0
    cond_writes = 0
    assigned_aw = 0
    assigned_cond = 0

    for ym in months:
        obs = [c for c in cycles_by_month[ym] if sym_set is None or c["symbol"] in sym_set]
        if not obs:
            continue
        r_bhs: List[float] = []
        r_aws: List[float] = []
        r_cds: List[float] = []
        for c in obs:
            total_obs += 1
            s0 = c["s0"]
            sT = c["sT"]
            r_bh = (sT - s0) / s0
            r_bhs.append(r_bh)
            if c["has_call"]:
                aw_writes += 1
                credit = max(0.0, c["mid"] - k_val * (c["ask"] - c["bid"]) - FEE_PER_SHARE)
                payoff = max(0.0, sT - c["strike"])
                r_aw = (sT - s0 + credit - payoff) / s0
                if sT > c["strike"]:
                    assigned_aw += 1
                r_aws.append(r_aw)
                if c["vrp_pass"]:
                    cond_writes += 1
                    if sT > c["strike"]:
                        assigned_cond += 1
                    r_cds.append(r_aw)
                else:
                    r_cds.append(r_bh)
            else:
                r_aws.append(r_bh)
                r_cds.append(r_bh)
        m_bh.append(float(np.mean(r_bhs)))
        m_aw.append(float(np.mean(r_aws)))
        m_cond.append(float(np.mean(r_cds)))

    arr_bh = np.asarray(m_bh, dtype=float)
    arr_aw = np.asarray(m_aw, dtype=float)
    arr_cd = np.asarray(m_cond, dtype=float)
    p_bh = _perf(arr_bh)
    p_aw = _perf(arr_aw)
    p_cd = _perf(arr_cd)
    write_rate = cond_writes / max(total_obs, 1)

    out: Dict[str, Any] = {
        "k": k_val,
        "n_months": len(arr_bh),
        "total_symbol_months": total_obs,
        "aw_write_rate": round(aw_writes / max(total_obs, 1), 4),
        "cond_write_rate": round(write_rate, 4),
        "aw_assignment_rate": round(assigned_aw / max(aw_writes, 1), 4),
        "cond_assignment_rate": round(assigned_cond / max(cond_writes, 1), 4),
        "buy_and_hold": p_bh,
        "always_write": p_aw,
        "conditional_vrp": p_cd,
    }
    if with_boot:
        rng = np.random.default_rng(BOOT_SEED)
        n_m = len(arr_bh)
        idx = rng.integers(0, n_m, size=(BOOT_RESAMPLES, n_m))
        sh_bh = _sharpe_vec(arr_bh[idx])
        sh_aw = _sharpe_vec(arr_aw[idx])
        sh_cd = _sharpe_vec(arr_cd[idx])
        d_sh_cd_bh = sh_cd - sh_bh
        d_sh_cd_aw = sh_cd - sh_aw
        # Annualized mean monthly excess return COND - BH
        ex_cd_bh = (arr_cd[idx] - arr_bh[idx]).mean(axis=1) * 12.0
        ex_cd_aw = (arr_cd[idx] - arr_aw[idx]).mean(axis=1) * 12.0

        d_sh_ci = [float(np.quantile(d_sh_cd_bh, 0.025)), float(np.quantile(d_sh_cd_bh, 0.975))]
        d_sh_aw_ci = [float(np.quantile(d_sh_cd_aw, 0.025)), float(np.quantile(d_sh_cd_aw, 0.975))]
        ex_bh_ci = [float(np.quantile(ex_cd_bh, 0.025)), float(np.quantile(ex_cd_bh, 0.975))]
        ex_aw_ci = [float(np.quantile(ex_cd_aw, 0.025)), float(np.quantile(ex_cd_aw, 0.975))]

        pt_d_sh = float(p_cd["sharpe"] - p_bh["sharpe"])
        pt_ex_bh = float(np.mean(arr_cd - arr_bh) * 12.0)
        cond1 = bool((d_sh_ci[0] > 0.0) or (pt_d_sh > 0.0 and ex_bh_ci[0] > 0.0))
        cond2 = bool(p_cd["cagr"] > p_aw["cagr"] and p_cd["sharpe"] > p_aw["sharpe"])
        cond3 = bool(0.15 <= write_rate <= 0.85)
        if cond1 and cond2 and cond3:
            verdict = "VALIDATED"
        elif cond2 and pt_d_sh > 0.0 and p_cd["max_dd"] > p_bh["max_dd"]:
            verdict = "LEAD"
        else:
            verdict = "CLOSED"

        out["bootstrap"] = {
            "n_resamples": BOOT_RESAMPLES,
            "seed": BOOT_SEED,
            "delta_sharpe_cond_vs_bh": round(pt_d_sh, 4),
            "delta_sharpe_cond_vs_bh_ci95": [round(x, 4) for x in d_sh_ci],
            "ann_excess_cond_vs_bh": round(pt_ex_bh, 4),
            "ann_excess_cond_vs_bh_ci95": [round(x, 4) for x in ex_bh_ci],
            "delta_sharpe_cond_vs_aw": round(float(p_cd["sharpe"] - p_aw["sharpe"]), 4),
            "delta_sharpe_cond_vs_aw_ci95": [round(x, 4) for x in d_sh_aw_ci],
            "ann_excess_cond_vs_aw": round(float(np.mean(arr_cd - arr_aw) * 12.0), 4),
            "ann_excess_cond_vs_aw_ci95": [round(x, 4) for x in ex_aw_ci],
        }
        out["tests"] = {
            "cond1_beats_bh": cond1,
            "cond2_beats_aw": cond2,
            "cond3_selective": cond3,
            "verdict": verdict,
        }
    return out


def run_study(db_path: str = "data/dolt_options.db") -> Dict[str, Any]:
    cycles_by_month: Dict[str, List[Dict[str, Any]]] = {}

    with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as con:
        for sym in UNIVERSE_15:
            # 1. Load raw unadjusted stocks_close for symbol
            srows = con.execute(
                "SELECT date, close FROM stocks_close WHERE symbol = ? ORDER BY date ASC",
                (sym,),
            ).fetchall()
            if len(srows) < 60:
                continue
            sdates = [str(r[0]) for r in srows if r[1] is not None and float(r[1]) > 0]
            scloses = np.asarray([float(r[1]) for r in srows if r[1] is not None and float(r[1]) > 0], dtype=float)
            s_idx = {d: i for i, d in enumerate(sdates)}

            # 2. Find first available dolt_fetched date per calendar month in [START_MONTH, END_MONTH]
            frows = con.execute(
                "SELECT DISTINCT date FROM dolt_fetched WHERE symbol = ? AND date >= '2020-03-01' AND date <= '2026-05-31' ORDER BY date ASC",
                (sym,),
            ).fetchall()
            first_by_ym: Dict[str, str] = {}
            for (d,) in frows:
                ds = str(d)
                ym = ds[:7]
                if START_MONTH <= ym <= END_MONTH and ym not in first_by_ym and ds in s_idx:
                    first_by_ym[ym] = ds

            for ym, entry_s in sorted(first_by_ym.items()):
                pos = s_idx[entry_s]
                if pos < 20:
                    continue
                seg = scloses[pos - 20 : pos + 1]
                rets = seg[1:] / seg[:-1] - 1.0
                rv20 = float(np.std(rets, ddof=1) * math.sqrt(252.0))
                s0 = float(scloses[pos])
                if rv20 <= 1e-6 or s0 <= 0.0:
                    continue

                # Query only this symbol + single entry date (uses indexed PK!)
                crows = con.execute(
                    "SELECT expiration, strike, bid, ask, iv, delta FROM dolt_chain "
                    "WHERE symbol = ? AND date = ? AND LOWER(type) = 'call'",
                    (sym, entry_s),
                ).fetchall()
                contract = _select_contract(crows, dt.date.fromisoformat(entry_s), s0)
                if contract is not None:
                    exp_s = str(contract["expiration"])
                    exit_pos = bisect.bisect_right(sdates, exp_s) - 1
                    if exit_pos <= pos:
                        continue
                    sT = float(scloses[exit_pos])
                    atm_iv = contract["atm_iv"]
                    vrp = (float(atm_iv) / rv20) if (atm_iv is not None and rv20 > 1e-6) else None
                    vrp_pass = bool(vrp is not None and vrp >= VRP_THRESHOLD)
                    cycles_by_month.setdefault(ym, []).append(
                        {
                            "symbol": sym,
                            "entry_date": entry_s,
                            "exit_date": sdates[exit_pos],
                            "expiration": exp_s,
                            "s0": s0,
                            "sT": sT,
                            "rv20": rv20,
                            "atm_iv": atm_iv,
                            "vrp": vrp,
                            "vrp_pass": vrp_pass,
                            "has_call": True,
                            "strike": contract["strike"],
                            "bid": contract["bid"],
                            "ask": contract["ask"],
                            "mid": contract["mid"],
                            "delta": contract["delta"],
                        }
                    )
                else:
                    # Fallback 35-day horizon for bare hold if no valid call quote on entry_s
                    target_exit = (dt.date.fromisoformat(entry_s) + dt.timedelta(days=TARGET_DTE)).isoformat()
                    exit_pos = bisect.bisect_right(sdates, target_exit) - 1
                    if exit_pos <= pos:
                        continue
                    cycles_by_month.setdefault(ym, []).append(
                        {
                            "symbol": sym,
                            "entry_date": entry_s,
                            "exit_date": sdates[exit_pos],
                            "expiration": target_exit,
                            "s0": s0,
                            "sT": float(scloses[exit_pos]),
                            "rv20": rv20,
                            "atm_iv": None,
                            "vrp": None,
                            "vrp_pass": False,
                            "has_call": False,
                            "strike": 0.0,
                            "bid": 0.0,
                            "ask": 0.0,
                            "mid": 0.0,
                            "delta": 0.0,
                        }
                    )

    primary = _summarize_portfolio(cycles_by_month, symbols_filter=None, k_val=PRIMARY_K, with_boot=True)
    tfsa_etfs = _summarize_portfolio(cycles_by_month, symbols_filter=TFSA_ETFS, k_val=PRIMARY_K, with_boot=True)
    sens = {
        f"k_{k:.2f}": _summarize_portfolio(cycles_by_month, symbols_filter=None, k_val=k, with_boot=False)
        for k in SENSITIVITY_KS
    }
    return {
        "study_id": "covered-call-tfsa-dolt",
        "prereg": "docs/PREREG_COVERED_CALL_TFSA_20261220.md",
        "universe_15": list(UNIVERSE_15),
        "tfsa_etfs": list(TFSA_ETFS),
        "primary_15_k35": primary,
        "tfsa_etfs_k35": tfsa_etfs,
        "k_sensitivity_15": sens,
    }


def main() -> int:
    res = run_study()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
