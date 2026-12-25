"""Plan card: a trade's chance of hitting its target before its stop, against the numbers that need no edge.

For an entry, stop, target and holding time the card shows:

- **Geometry:** with no lean, price reaches the target first in stop / (stop + target) of decided trades. A 3R trade
  wins 25% of the time with no edge at all.
- **No-lean odds:** target first / stop first / neither within the hold, from the session-odds paths
  (`intraday_odds`) with the average future price held at today's, which add the time limit and the current volatility.
- **Expected R with no edge:** minus the fees, for a long and a short alike. Any other figure would come from the paths,
  not from the trade.
- **Break-even after fees:** the share of decided trades the target must win for zero expected R, with fees and slippage
  counted in R (cost / stop distance). Tight stops make fees a large share of the risk.
- **Measured:** the report card for this kind of setup (`report_cards`), or UNTESTED.
- **Size:** risk in dollars covering the stop and the fees, position as a multiple of the account, and the most
  isolated leverage that keeps liquidation at least 3 stop-distances away. Untested setups cap risk at 0.5%.

Pure and deterministic for a given `now_ms` (seeded paths). Paths start at the entry, i.e. "if filled at the entry".
Funding is not included (it depends on the hold; Trade Lab prices it).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

from src.crypto_desk import intraday_odds as io
from src.crypto_desk import report_cards as rc
from src.crypto_desk.pricing import (
    HL_PERP_TIER0_MAKER,
    HL_PERP_TIER0_TAKER,
    isolated_liquidation_price,
    max_safe_leverage,
)

MAX_HOLD_HOURS = 168.0
UNPROVEN_RISK_PCT = 0.5
LIQ_BUFFER = 3.0


class PlanError(ValueError):
    """The plan's inputs cannot describe a trade (wrong-side stop, bad numbers, hold too long)."""


@dataclass(frozen=True)
class PlanInputs:
    coin: str
    side: str
    entry: float
    stop: float
    target: float
    hold_hours: float = 72.0
    risk_pct: float = 0.5
    equity_usd: float = 10_000.0
    order_mode: str = "maker_alo"
    slip_bps: float = 2.0
    context_key: Optional[str] = None
    target_key: Optional[str] = None


def _check(inp: PlanInputs) -> int:
    side = str(inp.side).lower()
    if side not in ("long", "short"):
        raise PlanError("side must be long or short.")
    for name in ("entry", "stop", "target", "equity_usd", "risk_pct", "hold_hours"):
        v = float(getattr(inp, name))
        if not math.isfinite(v) or v <= 0.0:
            raise PlanError(f"{name} must be a positive number.")
    if not (0.0 <= float(inp.slip_bps) < 500.0):
        raise PlanError("slip_bps must be between 0 and 500.")
    if inp.order_mode not in ("maker_alo", "taker"):
        raise PlanError("order_mode must be maker_alo or taker.")
    if float(inp.hold_hours) > MAX_HOLD_HOURS:
        raise PlanError(f"hold_hours must be at most {MAX_HOLD_HOURS:.0f} (7 days).")
    sign = 1 if side == "long" else -1
    if sign * (inp.stop - inp.entry) >= 0:
        raise PlanError(f"For a {side} the stop must be {'below' if sign > 0 else 'above'} the entry.")
    if sign * (inp.target - inp.entry) <= 0:
        raise PlanError(f"For a {side} the target must be {'above' if sign > 0 else 'below'} the entry.")
    return sign


def _no_lean(inp: PlanInputs, sign: int, hourly: Optional[pd.DataFrame], now_ms: int, n_paths: int,
             cost_r: float, reward_r: float, stop_dist: float) -> Dict[str, Any]:
    fit = io.fit_intraday(hourly, now_ms)
    if fit is None:
        return {"available": False, "reason": "Needs at least 7 days of completed 1h candles."}
    hours = int(math.ceil(float(inp.hold_hours)))
    seed = io.seed_for(inp.coin, now_ms)
    paths = io.simulate(fit, now_ms=now_ms, horizon_hours=hours, n_paths=n_paths, seed=seed, fair_price=True)
    t_log = math.log(inp.target / inp.entry)
    s_log = math.log(inp.stop / inp.entry)
    up, dn = (t_log, s_log) if sign > 0 else (s_log, t_log)
    p_up, p_dn, p_nei = io.first_touch(paths, up, dn, hours=hours, seed=seed)
    p_t, p_s = (p_up, p_dn) if sign > 0 else (p_dn, p_up)
    hi = paths.high[:, :hours].max(axis=1) >= up
    lo = paths.low[:, :hours].min(axis=1) <= dn
    neither = ~hi & ~lo
    mean_r_nei = 0.0
    if neither.any():
        moves = sign * (np.exp(paths.close[neither, hours - 1]) - 1.0)
        mean_r_nei = float(np.mean(moves)) / stop_dist
    decided = p_t + p_s
    return {
        "available": True,
        "p_target": p_t,
        "p_stop": p_s,
        "p_neither": p_nei,
        "win_share_decided": (p_t / decided) if decided > 0 else None,
        "mean_r_if_neither": mean_r_nei,
        # A fair price makes every stop and target worth zero before fees; the paths' own average only adds noise.
        "expected_r": -float(cost_r),
        "gross_r_paths": p_t * reward_r - p_s + p_nei * mean_r_nei,
        "hours": hours,
        "seed": seed,
        "n_paths": int(n_paths),
        "vol_regime_ratio": fit.vol_regime_ratio,
    }


def _size(inp: PlanInputs, sign: int, stop_dist: float, cost_frac: float, measured: Dict[str, Any],
          max_leverage: int, margin_table: Any) -> Dict[str, Any]:
    capped = (not rc.has_edge(measured)) and float(inp.risk_pct) > UNPROVEN_RISK_PCT
    risk_pct = min(float(inp.risk_pct), UNPROVEN_RISK_PCT) if not rc.has_edge(measured) else float(inp.risk_pct)
    risk_usd = float(inp.equity_usd) * risk_pct / 100.0
    notional = risk_usd / (stop_dist + cost_frac)
    side = "long" if sign > 0 else "short"
    safe = max_safe_leverage(stop_dist, side, liq_buffer=LIQ_BUFFER, notional_usd=max(notional, 1.0),
                             margin_table=margin_table, max_leverage=max_leverage)
    liq_px: Optional[float] = None
    use_lev: Optional[float] = None
    if safe >= 1.0:
        use_lev = float(math.floor(safe))
        est = isolated_liquidation_price(inp.entry, side, use_lev, notional_usd=max(notional, 1.0),
                                         margin_table=margin_table, max_leverage=max_leverage)
        liq_px = None if est.is_unliquidatable else float(est.liq_px)
    return {
        "risk_pct": risk_pct,
        "risk_usd": risk_usd,
        "risk_capped": capped,
        "notional_usd": notional,
        "qty": notional / inp.entry,
        "account_multiple": notional / float(inp.equity_usd),
        "safe_leverage": safe,
        "leverage_used_for_liq": use_lev,
        "liq_px_at_safe": liq_px,
        "margin_at_safe_usd": (notional / use_lev) if use_lev else None,
    }


def _verdict(measured: Dict[str, Any], no_lean: Dict[str, Any], break_even: float, geometry: float) -> str:
    grade = str(measured.get("grade"))
    ev = no_lean.get("expected_r") if no_lean.get("available") else None
    ev_txt = f" With no edge it expects {ev:+.2f}R a trade after fees." if ev is not None else ""
    if ev is not None and no_lean.get("grade") == "FAILED":
        ev_txt += " (The session model is too narrow on history, so read its odds as rough and lean on the geometry.)"
    if grade in ("UNTESTED", "UNCHECKED", "None"):
        return (f"No lean measured for this setup, so its odds are the geometry's: the target wins about "
                f"{geometry:.0%} of decided trades and needs {break_even:.0%} to cover fees.{ev_txt}")
    if grade == "NO DIFFERENCE":
        return (f"Measured: this kind of line or setup behaved like any other price, so the odds are the geometry's "
                f"({geometry:.0%}; break-even {break_even:.0%}).{ev_txt}")
    if grade == "FAILED":
        return f"This setup failed its test; treat it as no edge, risk capped.{ev_txt}"
    if str(measured.get("key") or "").startswith("line:"):
        return (f"Measured for this kind of line (history only): {measured.get('sentence')} The trade itself has no "
                f"measured edge: the target wins about {geometry:.0%} of decided trades and needs {break_even:.0%} "
                f"to cover fees.{ev_txt}")
    lo = measured.get("low")
    if lo is not None and float(lo) <= 0.0:
        return f"Measured edge is smaller than its error range: paper only.{ev_txt}"
    return f"Measured edge on history ({grade}), paper only until a forward check confirms it.{ev_txt}"


def _target_note(card: Optional[Dict[str, Any]]) -> str:
    """History about the target's line, shown beside the odds and never folded into them."""
    if not card or str(card.get("grade")) in ("UNTESTED", "UNCHECKED"):
        return ""
    return f" Target line ({card.get('label')}): {card.get('sentence')}"


def build_plan_card(
    inp: PlanInputs,
    *,
    hourly: Optional[pd.DataFrame],
    now_ms: int,
    max_leverage: int = 20,
    margin_table: Any = None,
    n_paths: int = io.N_PATHS,
) -> Dict[str, Any]:
    """The plan card for one trade idea. Raises PlanError on inputs that cannot describe a trade."""
    sign = _check(inp)
    stop_dist = abs(inp.entry - inp.stop) / inp.entry
    target_dist = abs(inp.target - inp.entry) / inp.entry
    reward_r = target_dist / stop_dist
    p_geo = stop_dist / (stop_dist + target_dist)

    entry_fee = HL_PERP_TIER0_MAKER if inp.order_mode == "maker_alo" else HL_PERP_TIER0_TAKER
    cost_frac = entry_fee + HL_PERP_TIER0_TAKER + 2.0 * float(inp.slip_bps) / 10_000.0
    cost_r = cost_frac / stop_dist
    be = (1.0 + cost_r) / (1.0 + reward_r)

    measured = rc.lookup(inp.context_key)
    measured_target = rc.lookup(inp.target_key) if inp.target_key else None
    no_lean = _no_lean(inp, sign, hourly, now_ms, n_paths, cost_r, reward_r, stop_dist)
    model = rc.lookup("session_odds")
    no_lean["grade"] = model["grade"]
    size = _size(inp, sign, stop_dist, cost_frac, measured, max_leverage, margin_table)

    return {
        "inputs": asdict(inp),
        "geometry": {
            "stop_dist": stop_dist,
            "target_dist": target_dist,
            "reward_r": reward_r,
            "p_target_no_lean": p_geo,
        },
        "no_lean": no_lean,
        "break_even": {
            "cost_frac": cost_frac,
            "cost_r": cost_r,
            "win_share": be,
            "fees_share_of_risk": cost_r,
        },
        "measured": measured,
        "size": size,
        "measured_target": measured_target,
        "verdict": _verdict(measured, no_lean, be, p_geo) + _target_note(measured_target),
        "provenance": {
            "as_of_ms": int(now_ms),
            "seed": int(no_lean.get("seed") or io.seed_for(inp.coin, now_ms)),
            "n_paths": int(n_paths),
            "model": "intraday_odds: driftless hourly FHS with UTC session seasonality, paths start at the entry",
            "model_grade": model["grade"],
            "model_study": model["study"],
            "measured_study": measured.get("study"),
            "fees": f"Hyperliquid tier 0: entry {entry_fee * 1e4:.1f} bps, stop exit "
                    f"{HL_PERP_TIER0_TAKER * 1e4:.1f} bps, slippage {inp.slip_bps:.1f} bps a side",
            "excluded": "funding (depends on the hold; Trade Lab prices it)",
        },
    }
