"""Point-in-time Historical Analogue Matcher for equities and crypto.

Finds the N most similar past market dates to today (matched on standardized trailing return,
realized volatility, and distance to moving average) with strict non-overlapping outcome spacing,
and reports what actually happened next—including empirical stop-wick rate.

Descriptive context only: never claims statistical forecasting power from N=10 analogues.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np


def _norm_direction(direction: str) -> str:
    d = str(direction or "").strip().lower()
    if d in ("bull", "bullish", "long", "up", "buy", "call"):
        return "bull"
    if d in ("bear", "bearish", "short", "down", "sell", "put"):
        return "bear"
    raise ValueError(f"direction must be bull/long or bear/short (got {direction!r})")


def find_historical_analogues(
    closes: Sequence[float] | np.ndarray,
    *,
    dates: Sequence[str],
    highs: Optional[Sequence[float] | np.ndarray] = None,
    lows: Optional[Sequence[float] | np.ndarray] = None,
    horizon_bars: int = 7,
    direction: str = "bull",
    stop_dist_frac: Optional[float] = None,
    target_dist_frac: Optional[float] = None,
    n_analogues: int = 10,
    ann_days: float = 252.0,
) -> Dict[str, Any]:
    """Find the closest non-overlapping historical analogues and summarize their realized forward paths."""
    dir_norm = _norm_direction(direction)
    sign = 1.0 if dir_norm == "bull" else -1.0
    h_bars = max(1, int(horizon_bars))
    k_want = max(1, min(20, int(n_analogues)))

    c = np.asarray(closes, dtype=float)
    n = len(c)
    if n != len(dates):
        raise ValueError("closes and dates must have equal length")

    ma_win = 50 if n >= 70 + h_bars else 20
    ret_win = 20
    min_start = max(ma_win, ret_win)
    if n < min_start + h_bars + 5:
        return {
            "available": False,
            "reason": f"Need at least {min_start + h_bars + 5} bars of history (have {n}).",
            "n_found": 0,
            "analogues": [],
        }

    if not np.all(np.isfinite(c)) or np.any(c <= 0.0):
        valid = np.isfinite(c) & (c > 0.0)
        if int(np.sum(valid)) < min_start + h_bars + 5:
            return {
                "available": False,
                "reason": "Too few valid positive price bars.",
                "n_found": 0,
                "analogues": [],
            }
        idx_v = np.where(valid)[0]
        c = c[idx_v]
        dates = [dates[int(i)] for i in idx_v]
        highs = np.asarray(highs, dtype=float)[idx_v] if highs is not None and len(highs) == n else None
        lows = np.asarray(lows, dtype=float)[idx_v] if lows is not None and len(lows) == n else None
        n = len(c)

    use_hl = (
        highs is not None
        and lows is not None
        and len(highs) == n
        and len(lows) == n
        and bool(np.all(np.isfinite(np.asarray(highs, dtype=float))))
        and bool(np.all(np.isfinite(np.asarray(lows, dtype=float))))
    )
    hi = np.asarray(highs, dtype=float) if use_hl and highs is not None else c
    lo = np.asarray(lows, dtype=float) if use_hl and lows is not None else c

    # Strictly point-in-time feature matrix at every bar i in [min_start, n - 1]
    log_rets = np.diff(np.log(c))
    ann_sqrt = math.sqrt(float(ann_days))

    n_feat = n - min_start
    feats: np.ndarray = np.empty((n_feat, 3), dtype=float)
    for offset in range(n_feat):
        i = min_start + offset
        ret20 = c[i] / c[i - ret_win] - 1.0
        rv20 = float(np.std(log_rets[i - ret_win : i], ddof=1)) * ann_sqrt
        ma_val = float(np.mean(c[i - ma_win + 1 : i + 1]))
        vs_ma = c[i] / ma_val - 1.0
        feats[offset, 0] = ret20
        feats[offset, 1] = rv20
        feats[offset, 2] = vs_ma

    # Standardize using only history up to today (inclusive)
    mu = np.mean(feats, axis=0)
    sd = np.std(feats, axis=0, ddof=1)
    sd = np.where(sd > 1e-9, sd, 1.0)
    z_all = (feats - mu) / sd
    z_today = z_all[-1]

    # Eligible historical candidates must have completed forward windows of `h_bars`
    max_cand_offset = n_feat - 1 - h_bars
    if max_cand_offset <= 0:
        return {
            "available": False,
            "reason": "Insufficient completed forward windows for this horizon.",
            "n_found": 0,
            "analogues": [],
        }

    dists = np.linalg.norm(z_all[:max_cand_offset] - z_today, axis=1)
    order = np.argsort(dists)
    min_gap = max(h_bars, 7)

    picked_offsets: List[int] = []
    for off_np in order:
        off = int(off_np)
        if all(abs(off - prev) >= min_gap for prev in picked_offsets):
            picked_offsets.append(off)
            if len(picked_offsets) >= k_want:
                break

    if not picked_offsets:
        return {
            "available": False,
            "reason": "No non-overlapping historical analogues available.",
            "n_found": 0,
            "analogues": [],
        }

    rows: List[Dict[str, Any]] = []
    fwd_rets: List[float] = []
    fav_rets: List[float] = []
    mfes: List[float] = []
    maes: List[float] = []
    stop_hits = 0
    tgt_first_hits = 0

    for off in picked_offsets:
        i = min_start + off
        p0 = float(c[i])
        end_px = float(c[i + h_bars])
        h_ret = end_px / p0 - 1.0
        f_ret = sign * h_ret

        win_hi = hi[i + 1 : i + h_bars + 1]
        win_lo = lo[i + 1 : i + h_bars + 1]
        if dir_norm == "bull":
            mfe = max(0.0, float(np.max(win_hi)) / p0 - 1.0)
            mae = max(0.0, 1.0 - float(np.min(win_lo)) / p0)
        else:
            mfe = max(0.0, 1.0 - float(np.min(win_lo)) / p0)
            mae = max(0.0, float(np.max(win_hi)) / p0 - 1.0)

        # Conservative path check: adverse stop beats target inside the same bar
        hit_stop = False
        hit_tgt_first = False
        if stop_dist_frac is not None or target_dist_frac is not None:
            for step in range(h_bars):
                b_hi = float(win_hi[step])
                b_lo = float(win_lo[step])
                adv_frac = (1.0 - b_lo / p0) if dir_norm == "bull" else (b_hi / p0 - 1.0)
                fav_frac = (b_hi / p0 - 1.0) if dir_norm == "bull" else (1.0 - b_lo / p0)
                if stop_dist_frac is not None and adv_frac >= stop_dist_frac:
                    hit_stop = True
                    break
                if target_dist_frac is not None and fav_frac >= target_dist_frac:
                    hit_tgt_first = True
                    break

        if hit_stop:
            stop_hits += 1
        if hit_tgt_first:
            tgt_first_hits += 1

        fwd_rets.append(h_ret)
        fav_rets.append(f_ret)
        mfes.append(mfe)
        maes.append(mae)

        dist_val = float(dists[off])
        rows.append({
            "date": str(dates[i]),
            "similarity": float(math.exp(-0.5 * dist_val)),
            "distance": dist_val,
            "state": {
                "ret20": float(feats[off, 0]),
                "rv20": float(feats[off, 1]),
                "vs_ma": float(feats[off, 2]),
            },
            "horizon_ret": h_ret,
            "favorable_ret": f_ret,
            "mfe_frac": mfe,
            "mae_frac": mae,
            "stop_hit": hit_stop if stop_dist_frac is not None else None,
            "target_first": hit_tgt_first if target_dist_frac is not None else None,
        })

    # Sort displayed rows chronologically (most recent analogue first)
    rows.sort(key=lambda r: r["date"], reverse=True)

    arr_ret = np.asarray(fwd_rets, dtype=float)
    arr_fav = np.asarray(fav_rets, dtype=float)
    n_found = len(rows)

    return {
        "available": True,
        "direction": dir_norm,
        "horizon_bars": h_bars,
        "ma_window": ma_win,
        "intraday_extremes_used": use_hl,
        "n_found": n_found,
        "today_state": {
            "date": str(dates[-1]),
            "ret20": float(feats[-1, 0]),
            "rv20": float(feats[-1, 1]),
            "vs_ma": float(feats[-1, 2]),
        },
        "summary": {
            "median_ret": float(np.median(arr_ret)),
            "p10_ret": float(np.quantile(arr_ret, 0.10)),
            "p90_ret": float(np.quantile(arr_ret, 0.90)),
            "median_favorable_ret": float(np.median(arr_fav)),
            "favorable_hit_rate": float(np.mean(arr_fav > 0.0)),
            "stop_wick_rate": (stop_hits / n_found) if stop_dist_frac is not None else None,
            "target_first_rate": (tgt_first_hits / n_found) if target_dist_frac is not None else None,
            "median_mfe": float(np.median(mfes)),
            "median_mae": float(np.median(maes)),
        },
        "analogues": rows,
        "honest_note": (
            f"Descriptive context from the {n_found} closest non-overlapping historical regimes "
            f"(matched on 20-bar return, volatility, and {ma_win}-bar MA gap). Small sample, not a forecast."
        ),
    }


__all__ = ["find_historical_analogues"]
