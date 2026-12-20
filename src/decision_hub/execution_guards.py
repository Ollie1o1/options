"""Validated execution & geometry guards wired into `/decide` Evaluate (`src/decision_hub/execution_guards.py`).

Turns already-validated ledger findings into concrete, money-saving pre-trade coaching:
  1. Crypto intraday line geometry (`RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md`):
     - Flags stops trapped right inside yesterday's high/low (`BREAKS -5.7 pts`).
     - Suggests snapping take-profit limit orders just inside round-number magnets (`DRAW +4.2 pts`)
       so exits fill passively as Maker (1.5 bps) instead of crossing Taker (4.5 bps).
     - Quantifies Maker vs Taker round-trip fee drag and fee-adjusted target-first breakeven.
  2. Equity options H4 spread-cost & ~90 DTE tail guards (`RESULT_H4_INTRADAY_OPTIONS_EXEC_20261127.md`,
     `RESULT_LATER_EXPIRY_20261128.md`):
     - Quantifies the dollar spread penalty of trading options during wide 09:30-10:30 ET open hours.
     - Flags <45 DTE long options with the measured 90d vs 30d bad-week tail reduction (-36% vs -59%).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional


def _round_step(price: float) -> float:
    if price >= 20_000:
        return 1000.0
    if price >= 2000:
        return 100.0
    if price >= 200:
        return 10.0
    if price >= 20:
        return 5.0
    if price >= 2:
        return 0.5
    return 0.05


def evaluate_crypto_line_geometry(
    *,
    coin: str,
    side: str,
    entry_px: float,
    stop_px: float,
    target_px: Optional[float],
    daily_df: Any = None,
    maker_bps: float = 1.5,
    taker_bps: float = 4.5,
) -> Dict[str, Any]:
    """Check a crypto trade plan against validated intraday line geometry and fee breakeven."""
    side_l = "long" if str(side).lower() in ("long", "bull", "buy") else "short"
    entry = float(entry_px)
    stop = float(stop_px)
    target = float(target_px) if (target_px is not None and float(target_px) > 0) else None
    risk_dist = abs(entry - stop)
    risk_frac = risk_dist / entry if entry > 0 else 0.0

    warnings: List[Dict[str, Any]] = []
    suggestions: List[str] = []

    # 1. Yesterday's High/Low stop-trap check (BREAKS -5.7 pts in holdout)
    prev_high: Optional[float] = None
    prev_low: Optional[float] = None
    try:
        if daily_df is not None and len(daily_df) >= 2:
            row = daily_df.iloc[-2]
            prev_high = float(row["high"])
            prev_low = float(row["low"])
    except Exception:
        prev_high = prev_low = None

    stop_trap = False
    suggested_stop: Optional[float] = None
    if side_l == "long" and prev_low is not None and prev_low > 0 and stop > 0:
        # Parked at or just above yesterday's low (or right inside a 0.6% band around it)
        if prev_low * 0.996 <= stop <= prev_low * 1.008:
            stop_trap = True
            suggested_stop = round(prev_low * 0.992, 6 if entry < 10 else 2)
            warnings.append({
                "code": "YESTERDAY_HL_STOP_TRAP",
                "severity": "WARN",
                "title": "Stop parked at yesterday's low (BREAKS −5.7 pts)",
                "detail": (
                    f"Stop ${stop:,.2f} sits right on yesterday's low (${prev_low:,.2f}), which broke through more often "
                    f"once touched in the 49-week holdout. Consider pushing stop past it (~${suggested_stop:,.2f}) and resizing down."
                ),
            })
            suggestions.append(f"Move long stop past yesterday's low (${prev_low:,.2f}) to ~${suggested_stop:,.2f} and reduce size to keep risk fixed.")
    elif side_l == "short" and prev_high is not None and prev_high > 0 and stop > 0:
        if prev_high * 0.992 <= stop <= prev_high * 1.004:
            stop_trap = True
            suggested_stop = round(prev_high * 1.008, 6 if entry < 10 else 2)
            warnings.append({
                "code": "YESTERDAY_HL_STOP_TRAP",
                "severity": "WARN",
                "title": "Stop parked at yesterday's high (BREAKS −5.7 pts)",
                "detail": (
                    f"Stop ${stop:,.2f} sits right on yesterday's high (${prev_high:,.2f}), which broke through more often "
                    f"once touched in holdout. Consider pushing stop past it (~${suggested_stop:,.2f}) and resizing down."
                ),
            })
            suggestions.append(f"Move short stop past yesterday's high (${prev_high:,.2f}) to ~${suggested_stop:,.2f} and reduce size.")

    # 2. Round-number take-profit draw snap (DRAW +4.2 pts in holdout)
    step = _round_step(entry)
    suggested_tp: Optional[float] = None
    tp_magnet: Optional[float] = None
    if target is not None and step > 0 and entry > 0:
        if side_l == "long" and target > entry:
            # Largest round multiple strictly between entry and target
            mag = math.floor(target / step) * step
            if mag > entry and (target - mag) / entry <= 0.018:
                tp_magnet = round(mag, 4)
                suggested_tp = round(mag - step * 0.08, 6 if entry < 10 else 2)
                if suggested_tp > entry:
                    warnings.append({
                        "code": "ROUND_NUMBER_TP_SNAP",
                        "severity": "INFO",
                        "title": f"Snap resting TP just inside ${tp_magnet:,.0f} round-number magnet (+4.2 pts DRAW)",
                        "detail": (
                            f"Target ${target:,.2f} sits just past ${tp_magnet:,.2f}. Placing a passive Maker limit TP at "
                            f"~${suggested_tp:,.2f} improves fill odds and saves ~{taker_bps - maker_bps:.1f} bps exit fee."
                        ),
                    })
                    suggestions.append(f"Place resting Maker limit TP at ~${suggested_tp:,.2f} (just inside ${tp_magnet:,.2f} magnet).")
        elif side_l == "short" and target < entry:
            mag = math.ceil(target / step) * step
            if mag < entry and (mag - target) / entry <= 0.018:
                tp_magnet = round(mag, 4)
                suggested_tp = round(mag + step * 0.08, 6 if entry < 10 else 2)
                if suggested_tp < entry:
                    warnings.append({
                        "code": "ROUND_NUMBER_TP_SNAP",
                        "severity": "INFO",
                        "title": f"Snap resting TP just inside ${tp_magnet:,.0f} round-number magnet (+4.2 pts DRAW)",
                        "detail": (
                            f"Target ${target:,.2f} sits just beyond ${tp_magnet:,.2f}. Placing a passive Maker limit TP at "
                            f"~${suggested_tp:,.2f} improves fill odds and saves ~{taker_bps - maker_bps:.1f} bps exit fee."
                        ),
                    })
                    suggestions.append(f"Place resting Maker limit TP at ~${suggested_tp:,.2f} (just inside ${tp_magnet:,.2f} magnet).")

    # 3. Maker vs Taker fee drag & breakeven target-first rate
    r_mult: Optional[float] = None
    geom_be: Optional[float] = None
    maker_be: Optional[float] = None
    taker_be: Optional[float] = None
    maker_fee_r: Optional[float] = None
    taker_fee_r: Optional[float] = None
    if target is not None and risk_dist > 0 and risk_frac > 0:
        reward_dist = abs(target - entry)
        r_mult = round(reward_dist / risk_dist, 2)
        geom_be = round(1.0 / (1.0 + r_mult), 4)
        maker_rt_frac = (2.0 * maker_bps) / 10_000.0
        taker_rt_frac = (2.0 * taker_bps) / 10_000.0
        maker_fee_r = round(maker_rt_frac / risk_frac, 4)
        taker_fee_r = round(taker_rt_frac / risk_frac, 4)
        maker_be = round(min(0.99, (1.0 + maker_fee_r) / (1.0 + r_mult)), 4)
        taker_be = round(min(0.99, (1.0 + taker_fee_r) / (1.0 + r_mult)), 4)
        if taker_fee_r >= 0.06:
            suggestions.append(
                f"Tight stop ({risk_frac*100:.2f}%) makes Taker fees eat {taker_fee_r*100:.1f}% of 1R vs {maker_fee_r*100:.1f}% Maker ALO — use post-only limits."
            )

    return {
        "coin": coin.upper(),
        "side": side_l,
        "evidence": "LEAD (RESULT_CRYPTO_INTRADAY_LEVELS_20261210)",
        "prev_day_high": prev_high,
        "prev_day_low": prev_low,
        "stop_trap": stop_trap,
        "suggested_stop_px": suggested_stop,
        "tp_round_magnet": tp_magnet,
        "suggested_tp_px": suggested_tp,
        "r_multiple": r_mult,
        "breakeven_geometry_p": geom_be,
        "breakeven_maker_p": maker_be,
        "breakeven_taker_p": taker_be,
        "maker_fee_r": maker_fee_r,
        "taker_fee_r": taker_fee_r,
        "maker_vs_taker_bps_saved": round(2.0 * (taker_bps - maker_bps), 1),
        "warnings": warnings,
        "suggestions": suggestions,
    }


def evaluate_equity_execution_guards(
    *,
    selected_vehicle: Mapping[str, Any],
    window_code: str,
    risk_usd: float,
    spread_bps: Optional[float] = None,
) -> Dict[str, Any]:
    """Apply validated H4 intraday spread-cost and ~90 DTE tail-loss guards to equity option plans."""
    vid = str(selected_vehicle.get("id") or "")
    is_opt = vid not in ("shares", "stock", "etf", "")
    dte = selected_vehicle.get("dte")
    dte_i = int(dte) if isinstance(dte, (int, float)) and math.isfinite(float(dte)) else None
    is_credit = bool(selected_vehicle.get("is_credit"))

    warnings: List[Dict[str, Any]] = []
    extra_open_cost_usd: Optional[float] = None

    if is_opt and str(window_code).upper() == "OPEN_WIDE":
        # Conservative +40% spread widening at 09:30-10:30 ET vs midday/close H4 windows
        base_bps = float(spread_bps) if (spread_bps is not None and spread_bps > 0) else 60.0
        extra_open_cost_usd = round(max(1.0, float(risk_usd) * (base_bps * 0.40 / 10_000.0)), 2)
        warnings.append({
            "code": "H4_OPEN_WIDE_PENALTY",
            "severity": "WARN",
            "title": "Wide morning option spreads (H4 VALIDATED)",
            "detail": (
                f"09:30–10:30 ET spreads are measurably wider than 12:00 / 15:45 ET (est. ~${extra_open_cost_usd:.2f} "
                "extra drag on this ticket). Wait for the midday (11:30–13:30 ET) or close (15:15–15:50 ET) H4 window."
            ),
        })

    if is_opt and not is_credit and dte_i is not None and dte_i < 45:
        warnings.append({
            "code": "SHORT_DTE_TAIL_RISK",
            "severity": "INFO",
            "title": f"Short expiry ({dte_i} DTE) — ~90 DTE cuts bad-week tail loss",
            "detail": (
                "Measured OPRA comparison (RESULT_LATER_EXPIRY_20261128): ~90 DTE calls earned the same per dollar as "
                "~30 DTE calls while cutting 10th-percentile bad-week loss from −59% to −36%."
            ),
        })

    return {
        "is_option": is_opt,
        "window_code": str(window_code),
        "est_open_wide_extra_usd": extra_open_cost_usd,
        "dte": dte_i,
        "warnings": warnings,
    }
