"""5-Scenario x 3-Checkpoint Dollar Payoff Matrix across Risk-Matched Vehicles.

Shows exact net USD P&L across five plain-English market paths (-2 sigma, -1 sigma, 0% chop,
+1 sigma, +2 sigma) at Day 1, Mid-Hold, and Exit for up to three risk-matched vehicles:
  - Equities: Shares, ~90 DTE Long Option (Black-Scholes), Defined-Risk Debit Spread ([TAXABLE_ONLY] in TFSA)
  - Crypto:   1x Spot, Safe-Leverage Isolated Perp, Deribit Option / Debit Vertical (Black-76)
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.crypto_desk.vehicle import black76_greeks, deribit_option_fee_usd
from src.decision_hub.chain_loader import option_commission_per_contract
from src.structure.chain_data import days_left
from src.structure.execution_plan import build_walk_away_ladder, calibrated_limit_k

DERIBIT_ORDER_STEP: Dict[str, float] = {"BTC": 0.1, "ETH": 1.0}     # smallest option order, and the step above it

RISK_FREE_RATE: float = 0.045
EQUITY_MULT: float = 100.0
DEFAULT_OPTION_COMM: float = 0.65
DEFAULT_OPTION_SLIP_PER_SHARE: float = 0.05
SHOCK_SIGMAS: Tuple[Tuple[str, float], ...] = (
    ("Big down (-2σ)", -2.0),
    ("Mild down (-1σ)", -1.0),
    ("Flat / chop (0%)", 0.0),
    ("Mild up (+1σ)", 1.0),
    ("Big up (+2σ)", 2.0),
)


def _ncdf(x: float) -> float:
    """Normal distribution function; the same value as scipy's to the last digit or so, many times faster."""
    return 0.5 * math.erfc(-x / math.sqrt(2.0))


def bs_option_price(
    opt_type: str,
    spot: float,
    strike: float,
    T_years: float,
    r: float,
    sigma: float,
) -> float:
    """Exact Black-Scholes European option price (`opt_type` in {'call', 'put'})."""
    ot = str(opt_type).strip().lower()
    s = max(1e-9, float(spot))
    k = max(1e-9, float(strike))
    t = max(0.0, float(T_years))
    sig = max(1e-4, float(sigma))
    intrinsic = max(0.0, s - k) if ot == "call" else max(0.0, k - s)
    if t <= 1e-8:
        return intrinsic
    sqrt_t = math.sqrt(t)
    vol_t = sig * sqrt_t
    d1 = (math.log(s / k) + (r + 0.5 * sig * sig) * t) / vol_t
    d2 = d1 - vol_t
    disc = math.exp(-r * t)
    if ot == "call":
        val = s * _ncdf(d1) - k * disc * _ncdf(d2)
    else:
        val = k * disc * _ncdf(-d2) - s * _ncdf(-d1)
    return max(intrinsic, float(val))


def _round_strike(px: float) -> float:
    if px >= 500.0:
        return round(px / 5.0) * 5.0
    if px >= 50.0:
        return round(px)
    if px >= 10.0:
        return round(px * 2.0) / 2.0
    return round(px, 2)


def hold_sigma(sigma_annual: float, horizon_days: float, *, sessions_per_year: float = 252.0) -> float:
    """One standard deviation of the price over a hold given in calendar days.

    A stock trades 252 days a year, so 30 calendar days hold about 21 sessions, not 30; the shortest stock hold is one
    full session. Coins trade every day (`sessions_per_year=365`).
    """
    sessions = float(horizon_days) * sessions_per_year / 365.0
    least = 1.0 if sessions_per_year < 365.0 else 0.25
    return float(sigma_annual) * math.sqrt(max(least, sessions) / sessions_per_year)


def cost_drag(cost_usd: float, flat_pnl_usd: float, gain_1sd_usd: float) -> float:
    """What the trade gives up if the price stands still (round trip and decay), as % of its gain on a 1 sigma move.

    One definition for every vehicle, because the smallest figure becomes the recommendation. `flat_pnl_usd` is already
    after costs; a trade that earns decay still pays its round trip. 100 is the cap and means the move does not pay.
    """
    if gain_1sd_usd <= 0.0:
        return 100.0
    return min(100.0, max(float(cost_usd), -float(flat_pnl_usd), 0.0) / float(gain_1sd_usd) * 100.0)


def _scenario_columns(spot: float, sigma_annual: float, horizon_days: float, ann_days: float) -> List[Dict[str, Any]]:
    sig_h = max(0.001, hold_sigma(sigma_annual, horizon_days, sessions_per_year=ann_days))
    cols: List[Dict[str, Any]] = []
    for label, z in SHOCK_SIGMAS:
        proj_px = spot * math.exp(z * sig_h)
        move_frac = proj_px / spot - 1.0
        cols.append({
            "label": label,
            "z": z,
            "move_frac": move_frac,
            "price": proj_px,
        })
    return cols


def _time_checkpoints(horizon_days: float) -> List[Dict[str, Any]]:
    h = max(1.0, float(horizon_days))
    day1 = min(1.0, h * 0.25) if h < 3.0 else 1.0
    mid = h * 0.5
    return [
        {"label": f"Day {day1:g}" if day1 >= 1.0 else f"{day1 * 24:.0f}h", "elapsed_days": day1},
        {"label": f"Mid ({mid:.0f}d)" if mid >= 2.0 else f"Mid ({mid * 24:.0f}h)", "elapsed_days": mid},
        {"label": f"Exit ({h:.0f}d)" if h >= 2.0 else f"Exit ({h * 24:.0f}h)", "elapsed_days": h},
    ]


def _ladder_dict(
    *,
    structure: str,
    is_credit: bool,
    p_mid: float,
    p_cross: float,
    k_val: float,
    quote_source: str,
) -> Dict[str, Any]:
    lad = build_walk_away_ladder(
        structure=structure,
        is_credit=is_credit,
        p_mid=p_mid,
        p_cross=p_cross,
        max_concession_k=k_val,
    )
    out = dataclasses.asdict(lad)
    out["available"] = True
    out["calibrated_k"] = round(float(k_val), 3)
    out["quote_source"] = quote_source
    return out


def build_long_option_vehicle(
    *,
    symbol: str,
    direction: str,
    spot: float,
    iv_default: float,
    horizon_days: float,
    risk_usd: float,
    comm: float,
    k_val: float,
    cols: Sequence[Mapping[str, Any]],
    ckpts: Sequence[Mapping[str, Any]],
    fav_idx: int,
    adv_idx: int,
    option_quote_long: Optional[Mapping[str, Any]] = None,
    option_slip_per_share: float = DEFAULT_OPTION_SLIP_PER_SHARE,
    vehicle_id: str = "long_option_90d",
) -> Dict[str, Any]:
    """Build a single-leg long call/put vehicle dict with 5x3 grid, real quotes (or BS fallback) and ladder."""
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    sign = 1.0 if is_bull else -1.0
    opt_type = "call" if is_bull else "put"
    has_real_long = bool(
        option_quote_long is not None
        and float(option_quote_long.get("bid") or 0.0) > 0.0
        and float(option_quote_long.get("ask") or 0.0) >= float(option_quote_long.get("bid") or 0.0)
        and float(option_quote_long.get("strike") or 0.0) > 0.0
        and int(option_quote_long.get("dte") or 0) > 0
    )

    if has_real_long and option_quote_long is not None:
        q_l = option_quote_long
        opt_spot = float(q_l.get("chain_spot") or q_l.get("spot") or spot)
        k_atm = float(q_l["strike"])
        opt_dte = float(q_l["dte"])
        opt_exp = str(q_l.get("expiration") or "")
        opt_contract = str(q_l.get("contract") or "")
        opt_bid = float(q_l["bid"])
        opt_ask = float(q_l["ask"])
        opt_mid = float(q_l.get("mid") or (0.5 * (opt_bid + opt_ask)))
        opt_half_sp = max(0.005, 0.5 * (opt_ask - opt_bid))
        raw_sp_bps = q_l.get("spread_bps")
        opt_spread_bps: Optional[float] = (
            float(raw_sp_bps) if raw_sp_bps is not None else ((opt_ask - opt_bid) / opt_mid * 10_000.0)
        )
        opt_iv_used = float(q_l["iv"]) if (q_l.get("iv") is not None and 0.02 <= float(q_l["iv"]) <= 4.0) else iv_default
        opt_oi: Optional[int] = int(q_l.get("open_interest") or 0)
        opt_delta = float(q_l["delta"]) if q_l.get("delta") is not None else None
        opt_theta = float(q_l["theta"]) if q_l.get("theta") is not None else None
        opt_qsrc = str(q_l.get("quote_source") or "archived_chain")
        opt_asof = str(q_l.get("quote_as_of") or q_l.get("snap_date") or "") or None

        t0 = opt_dte / 365.0
        bs_at_entry = bs_option_price(opt_type, opt_spot, k_atm, t0, RISK_FREE_RATE, opt_iv_used)
        bs_bias = opt_mid - bs_at_entry

        one_contract_rt_cost = ((k_val + 1.0) * opt_half_sp * EQUITY_MULT) + 2.0 * comm
        one_contract_in = (opt_mid + k_val * opt_half_sp) * EQUITY_MULT + comm
        opt_ladder: Optional[Dict[str, Any]] = _ladder_dict(
            structure=f"Long {symbol} {opt_exp} {k_atm:g} {opt_type}",
            is_credit=False,
            p_mid=opt_mid,
            p_cross=opt_ask,
            k_val=k_val,
            quote_source=opt_qsrc,
        )
    else:
        opt_spot = spot
        opt_dte = max(90.0, horizon_days + 30.0)
        opt_exp = ""
        opt_contract = ""
        k_atm = _round_strike(spot)
        opt_iv_used = iv_default
        opt_mid = bs_option_price(opt_type, opt_spot, k_atm, opt_dte / 365.0, RISK_FREE_RATE, opt_iv_used)
        opt_bid = max(0.01, opt_mid - option_slip_per_share)
        opt_ask = opt_mid + option_slip_per_share
        opt_half_sp = option_slip_per_share
        opt_spread_bps = None  # Never fabricate a real spread for theoretical BS
        opt_oi = None
        opt_delta = None
        opt_theta = None
        opt_qsrc = "theoretical_bs"
        opt_asof = None
        t0 = opt_dte / 365.0
        bs_bias = 0.0
        one_contract_prem = opt_mid * EQUITY_MULT
        one_contract_rt_cost = 2.0 * (option_slip_per_share * EQUITY_MULT + comm)
        one_contract_in = one_contract_prem + 0.5 * one_contract_rt_cost
        opt_ladder = None

    n_opt = max(1, int(round(risk_usd / max(one_contract_in, 1.0))))
    opt_cap = n_opt * one_contract_in
    opt_cost = n_opt * one_contract_rt_cost
    opt_over_budget = opt_cap > risk_usd * 1.35

    opt_grid: List[List[float]] = []
    for ck in ckpts:
        t_rem = max(0.0, (opt_dte - float(ck["elapsed_days"])) / 365.0)
        bias_rem = bs_bias * (t_rem / t0) if t0 > 0.0 else 0.0
        row: List[float] = []
        for col in cols:
            proj_opt_s = opt_spot * (1.0 + float(col["move_frac"]))
            val_sh = max(0.0, bs_option_price(opt_type, proj_opt_s, k_atm, t_rem, RISK_FREE_RATE, opt_iv_used) + bias_rem)
            net = n_opt * (val_sh * EQUITY_MULT - opt_mid * EQUITY_MULT - one_contract_rt_cost)
            row.append(max(-opt_cap, float(net)))
        opt_grid.append(row)

    opt_gain_1sd = opt_grid[-1][fav_idx]
    opt_drag = cost_drag(opt_cost, opt_grid[-1][2], opt_gain_1sd)
    be_opt = (
        (k_atm + opt_mid + one_contract_rt_cost / EQUITY_MULT)
        if is_bull
        else max(0.0, k_atm - opt_mid - one_contract_rt_cost / EQUITY_MULT)
    )
    exp_tag = _expiry_words(opt_exp, opt_dte)
    src_note = (
        f"Real {opt_qsrc.replace('_', ' ')} quote (bid ${opt_bid:.2f} / ask ${opt_ask:.2f}, OI {opt_oi:,})."
        if has_real_long and opt_oi is not None
        else "Theoretical Black-Scholes estimate (no live/archived chain quote found)."
    )
    return {
        "id": vehicle_id,
        "vehicle_kind": "long_option",
        "name": f"Long {k_atm:g} {opt_type} ({exp_tag}, {n_opt}x)",
        "available": True,
        "tfsa_blocked": False,
        "tfsa_note": "",
        "over_budget": opt_over_budget,
        "is_credit": False,
        "quote_source": opt_qsrc,
        "is_real_quote": has_real_long,
        "quote_as_of": opt_asof,
        "contract": opt_contract or None,
        "expiration": opt_exp or None,
        "dte": int(round(opt_dte)),
        "strike": k_atm,
        "opt_type": opt_type,
        "contracts": n_opt,
        "bid": opt_bid if has_real_long else None,
        "ask": opt_ask if has_real_long else None,
        "mid": opt_mid,
        "half_spread": opt_half_sp if has_real_long else None,
        "spread_bps": opt_spread_bps,
        "iv": opt_iv_used,
        "delta": opt_delta,
        "theta": opt_theta,
        "open_interest": opt_oi,
        "chain_spot": opt_spot,
        "one_contract_cost_usd": one_contract_in,
        "one_contract_rt_cost_usd": one_contract_rt_cost,
        "walk_away_ladder": opt_ladder,
        "capital_required_usd": opt_cap,
        "max_loss_usd": opt_cap,
        "cost_usd": opt_cost,
        "cost_drag_pct": opt_drag,
        "breakeven_px": be_opt,
        "breakeven_move_frac": sign * (be_opt - opt_spot) / opt_spot,
        "chop_loss_usd": opt_grid[-1][2],
        "right_1sd_usd": opt_gain_1sd,
        "wrong_1sd_usd": opt_grid[-1][adv_idx],
        "grid": opt_grid,
        "summary": (
            f"Defined risk with zero stop-out wicks. {src_note}"
            + (f" Note: 1 contract costs ${opt_cap:,.0f} (above your ${risk_usd:,.0f} risk budget)." if opt_over_budget else "")
        ),
    }


def build_debit_vertical_vehicle(
    *,
    symbol: str,
    direction: str,
    spot: float,
    iv_default: float,
    horizon_days: float,
    risk_usd: float,
    tgt_d: float,
    is_tfsa: bool,
    comm: float,
    k_val: float,
    cols: Sequence[Mapping[str, Any]],
    ckpts: Sequence[Mapping[str, Any]],
    fav_idx: int,
    adv_idx: int,
    option_quote_spread: Optional[Mapping[str, Any]] = None,
    option_slip_per_share: float = DEFAULT_OPTION_SLIP_PER_SHARE,
    vehicle_id: str = "debit_vertical",
) -> Dict[str, Any]:
    """Build a defined-risk call/put debit vertical vehicle dict with 5x3 grid and ladder."""
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    sign = 1.0 if is_bull else -1.0
    opt_type = "call" if is_bull else "put"
    has_real_sp = bool(
        option_quote_spread is not None
        and float(option_quote_spread.get("net_mid") or 0.0) > 0.0
        and float(option_quote_spread.get("long_strike") or 0.0) > 0.0
        and float(option_quote_spread.get("short_strike") or 0.0) > 0.0
        and int(option_quote_spread.get("dte") or 0) > 0
    )

    if has_real_sp and option_quote_spread is not None:
        qs = option_quote_spread
        sp_spot = float(qs.get("chain_spot") or spot)
        sp_dte = float(qs["dte"])
        sp_exp = str(qs.get("expiration") or "")
        k_long = float(qs["long_strike"])
        k_short = float(qs["short_strike"])
        width = abs(k_short - k_long)
        net_debit = float(qs["net_mid"])
        sp_net_bid = float(qs.get("net_bid") or max(0.0, net_debit - float(qs.get("half_spread") or 0.05)))
        sp_net_ask = float(qs.get("net_ask") or qs.get("net_cross") or (net_debit + float(qs.get("half_spread") or 0.05)))
        sp_half_sp = max(0.005, float(qs.get("half_spread") or (sp_net_ask - net_debit)))
        raw_vsp_bps = qs.get("spread_bps")
        sp_spread_bps: Optional[float] = (
            float(raw_vsp_bps) if raw_vsp_bps is not None else ((2.0 * sp_half_sp / net_debit) * 10_000.0)
        )
        sp_iv_used = float(qs["iv"]) if (qs.get("iv") is not None and 0.02 <= float(qs["iv"]) <= 4.0) else iv_default
        sp_oi: Optional[int] = int(qs.get("open_interest") or 0)
        sp_qsrc = str(qs.get("quote_source") or "archived_chain")
        sp_asof = str(qs.get("quote_as_of") or qs.get("snap_date") or "") or None
        sp_t0 = sp_dte / 365.0
        bs_sp_entry = (
            bs_option_price(opt_type, sp_spot, k_long, sp_t0, RISK_FREE_RATE, sp_iv_used)
            - bs_option_price(opt_type, sp_spot, k_short, sp_t0, RISK_FREE_RATE, sp_iv_used)
        )
        sp_bias = net_debit - bs_sp_entry
        sp_rt_cost = ((k_val + 1.0) * sp_half_sp * EQUITY_MULT) + 4.0 * comm
        sp_in_1 = (net_debit + k_val * sp_half_sp) * EQUITY_MULT + 2.0 * comm
        sp_ladder: Optional[Dict[str, Any]] = _ladder_dict(
            structure=f"{symbol} {sp_exp} {k_long:g}/{k_short:g} {opt_type} debit spread",
            is_credit=False,
            p_mid=net_debit,
            p_cross=sp_net_ask,
            k_val=k_val,
            quote_source=sp_qsrc,
        )
    else:
        sp_spot = spot
        sp_dte = max(45.0, horizon_days + 15.0)
        sp_exp = ""
        k_long = _round_strike(spot)
        raw_short = spot * (1.0 + sign * max(0.04, min(0.25, tgt_d)))
        k_short = _round_strike(raw_short)
        if abs(k_short - k_long) < max(1.0, spot * 0.02):
            k_short = _round_strike(k_long * (1.0 + sign * 0.05))
        if (is_bull and k_short <= k_long) or (not is_bull and k_short >= k_long):
            k_short = k_long + sign * max(1.0, round(spot * 0.05))
        sp_iv_used = iv_default
        p_long = bs_option_price(opt_type, sp_spot, k_long, sp_dte / 365.0, RISK_FREE_RATE, sp_iv_used)
        p_short = bs_option_price(opt_type, sp_spot, k_short, sp_dte / 365.0, RISK_FREE_RATE, sp_iv_used)
        net_debit = max(0.05, p_long - p_short)
        width = abs(k_short - k_long)
        sp_net_bid = max(0.01, net_debit - 2.0 * option_slip_per_share)
        sp_net_ask = net_debit + 2.0 * option_slip_per_share
        sp_half_sp = 2.0 * option_slip_per_share
        sp_spread_bps = None
        sp_oi = None
        sp_qsrc = "theoretical_bs"
        sp_asof = None
        sp_t0 = sp_dte / 365.0
        sp_bias = 0.0
        sp_rt_cost = 4.0 * (option_slip_per_share * EQUITY_MULT + comm)
        sp_in_1 = net_debit * EQUITY_MULT + 0.5 * sp_rt_cost
        sp_ladder = None

    n_sp = max(1, int(round(risk_usd / max(sp_in_1, 1.0))))
    sp_cap = n_sp * sp_in_1
    sp_cost = n_sp * sp_rt_cost
    sp_over_budget = sp_cap > risk_usd * 1.35
    sp_max_gain = max(0.0, n_sp * ((width - net_debit) * EQUITY_MULT - sp_rt_cost))

    sp_grid: List[List[float]] = []
    for ck in ckpts:
        t_rem = max(0.0, (sp_dte - float(ck["elapsed_days"])) / 365.0)
        b_rem = sp_bias * (t_rem / sp_t0) if sp_t0 > 0.0 else 0.0
        row: List[float] = []
        for col in cols:
            proj_sp_s = sp_spot * (1.0 + float(col["move_frac"]))
            v_l = bs_option_price(opt_type, proj_sp_s, k_long, t_rem, RISK_FREE_RATE, sp_iv_used)
            v_s = bs_option_price(opt_type, proj_sp_s, k_short, t_rem, RISK_FREE_RATE, sp_iv_used)
            val_sp = max(0.0, min(width, (v_l - v_s) + b_rem))
            net = n_sp * ((val_sp - net_debit) * EQUITY_MULT - sp_rt_cost)
            row.append(max(-sp_cap, min(sp_max_gain, float(net))))
        sp_grid.append(row)

    sp_gain_1sd = sp_grid[-1][fav_idx]
    sp_drag = cost_drag(sp_cost, sp_grid[-1][2], sp_gain_1sd)
    be_sp = (
        (k_long + net_debit + sp_rt_cost / EQUITY_MULT)
        if is_bull
        else max(0.0, k_long - net_debit - sp_rt_cost / EQUITY_MULT)
    )
    sp_exp_tag = _expiry_words(sp_exp, sp_dte)
    sp_src_note = (
        f"Real {sp_qsrc.replace('_', ' ')} quotes (mid ${net_debit:.2f}, natural ${sp_net_ask:.2f})."
        if has_real_sp
        else "Theoretical Black-Scholes estimate (no live/archived spread quotes found)."
    )
    return {
        "id": vehicle_id,
        "vehicle_kind": "debit_vertical",
        "name": f"{k_long:g}/{k_short:g} {opt_type} spread ({sp_exp_tag}, {n_sp}x)",
        "available": not is_tfsa,
        "tfsa_blocked": is_tfsa,
        "tfsa_note": "[TAXABLE_ONLY] Multi-leg option spreads are not permitted in a CRA TFSA." if is_tfsa else "",
        "over_budget": sp_over_budget,
        "is_credit": False,
        "quote_source": sp_qsrc,
        "is_real_quote": has_real_sp,
        "quote_as_of": sp_asof,
        "expiration": sp_exp or None,
        "dte": int(round(sp_dte)),
        "long_strike": k_long,
        "short_strike": k_short,
        "width": width,
        "opt_type": opt_type,
        "contracts": n_sp,
        "bid": sp_net_bid if has_real_sp else None,
        "ask": sp_net_ask if has_real_sp else None,
        "mid": net_debit,
        "half_spread": sp_half_sp if has_real_sp else None,
        "spread_bps": sp_spread_bps,
        "iv": sp_iv_used,
        "open_interest": sp_oi,
        "chain_spot": sp_spot,
        "one_contract_cost_usd": sp_in_1,
        "one_contract_rt_cost_usd": sp_rt_cost,
        "walk_away_ladder": sp_ladder,
        "capital_required_usd": sp_cap,
        "max_loss_usd": sp_cap,
        "max_gain_usd": sp_max_gain,
        "cost_usd": sp_cost,
        "cost_drag_pct": sp_drag,
        "breakeven_px": be_sp,
        "breakeven_move_frac": sign * (be_sp - sp_spot) / sp_spot,
        "chop_loss_usd": sp_grid[-1][2],
        "right_1sd_usd": sp_gain_1sd,
        "wrong_1sd_usd": sp_grid[-1][adv_idx],
        "grid": sp_grid,
        "summary": f"Cuts option premium and theta bleed by capping upside at {k_short:g}. {sp_src_note}",
    }


def build_credit_spread_vehicle(
    *,
    symbol: str,
    spot: float,
    iv_default: float,
    risk_usd: float,
    is_tfsa: bool,
    comm: float,
    k_val: float,
    cols: Sequence[Mapping[str, Any]],
    ckpts: Sequence[Mapping[str, Any]],
    fav_idx: int,
    adv_idx: int,
    option_quote_credit: Mapping[str, Any],
    vehicle_id: str = "bull_put_spread",
    is_o1_rule: bool = False,
) -> Dict[str, Any]:
    """Build a real-quote Bull Put (`put`) or Bear Call (`call`) Credit Spread vehicle dict."""
    qb = option_quote_credit
    opt_type = str(qb.get("type") or "put").strip().lower()
    is_bull_put = opt_type == "put"
    sign = 1.0 if is_bull_put else -1.0

    bp_spot = float(qb.get("chain_spot") or spot)
    bp_dte = float(qb["dte"])
    bp_exp = str(qb.get("expiration") or "")
    bp_ks = float(qb["short_strike"])
    bp_kl = float(qb["long_strike"])
    bp_width = float(qb.get("width") or abs(bp_ks - bp_kl))
    cr_mid = float(qb["credit_mid"])
    cr_cross = float(qb["credit_cross"])
    cr_ask = float(qb.get("credit_ask") or (cr_mid + float(qb.get("half_spread") or 0.05)))
    bp_half = max(0.005, float(qb.get("half_spread") or (cr_mid - cr_cross)))
    bp_fric = float(qb.get("friction_pct") or ((2.0 * bp_half) / max(cr_cross, 0.01)))
    bp_spread_bps = float(qb.get("spread_bps") or ((2.0 * bp_half / cr_mid) * 10_000.0))
    bp_iv_used = float(qb["iv"]) if (qb.get("iv") is not None and 0.02 <= float(qb["iv"]) <= 4.0) else iv_default
    bp_oi: Optional[int] = int(qb.get("open_interest") or 0)
    bp_sdelta = float(qb["short_delta"]) if qb.get("short_delta") is not None else None
    bp_qsrc = str(qb.get("quote_source") or "archived_chain")
    bp_asof = str(qb.get("quote_as_of") or qb.get("snap_date") or "") or None

    bp_t0 = bp_dte / 365.0
    bs_bp_entry = (
        bs_option_price(opt_type, bp_spot, bp_ks, bp_t0, RISK_FREE_RATE, bp_iv_used)
        - bs_option_price(opt_type, bp_spot, bp_kl, bp_t0, RISK_FREE_RATE, bp_iv_used)
    )
    bp_bias = cr_mid - bs_bp_entry
    entry_cr = max(cr_cross, cr_mid - k_val * bp_half)
    bp_rt_cost = ((k_val + 1.0) * bp_half * EQUITY_MULT) + 4.0 * comm
    one_bp_max_loss = max(1.0, (bp_width - entry_cr) * EQUITY_MULT + 2.0 * comm)
    one_bp_max_gain = max(0.0, cr_mid * EQUITY_MULT - bp_rt_cost)
    n_bp = max(1, int(risk_usd // one_bp_max_loss))
    bp_over_budget = one_bp_max_loss > risk_usd * 1.35
    bp_max_loss = n_bp * one_bp_max_loss
    bp_max_gain = n_bp * one_bp_max_gain
    bp_cost = n_bp * bp_rt_cost

    bp_grid: List[List[float]] = []
    for ck in ckpts:
        t_rem = max(0.0, (bp_dte - float(ck["elapsed_days"])) / 365.0)
        b_rem = bp_bias * (t_rem / bp_t0) if bp_t0 > 0.0 else 0.0
        row: List[float] = []
        for col in cols:
            proj_s = bp_spot * (1.0 + float(col["move_frac"]))
            v_s = bs_option_price(opt_type, proj_s, bp_ks, t_rem, RISK_FREE_RATE, bp_iv_used)
            v_l = bs_option_price(opt_type, proj_s, bp_kl, t_rem, RISK_FREE_RATE, bp_iv_used)
            val_bp = max(0.0, min(bp_width, (v_s - v_l) + b_rem))
            net = n_bp * ((cr_mid - val_bp) * EQUITY_MULT - bp_rt_cost)
            row.append(max(-bp_max_loss, min(bp_max_gain, float(net))))
        bp_grid.append(row)

    bp_gain_1sd = bp_grid[-1][fav_idx]
    bp_drag = cost_drag(bp_cost, bp_grid[-1][2], bp_gain_1sd)
    if is_bull_put:
        be_bp = bp_ks - entry_cr + (4.0 * comm / EQUITY_MULT)
        ot_ch = "P"
        kind_lbl = "bull put"
    else:
        be_bp = bp_ks + entry_cr - (4.0 * comm / EQUITY_MULT)
        ot_ch = "C"
        kind_lbl = "bear call"
    bp_exp_tag = _expiry_words(bp_exp, bp_dte)
    prefix = "O1 " if is_o1_rule else ""
    bp_ladder = _ladder_dict(
        structure=f"{prefix}{symbol} {bp_exp} {bp_ks:g}/{bp_kl:g}{ot_ch} {kind_lbl}",
        is_credit=True,
        p_mid=cr_mid,
        p_cross=cr_cross,
        k_val=k_val,
        quote_source=bp_qsrc,
    )
    summary_head = (
        f"60-120 DTE 5%-wide bull put (TP50 / 21 DTE, k<={k_val:.2f} limit). "
        if is_o1_rule
        else f"Defined-risk {kind_lbl} credit spread (earns theta in chop; k<={k_val:.2f} limit). "
    )
    return {
        "id": vehicle_id,
        "vehicle_kind": "bull_put_spread" if is_o1_rule else "credit_spread",
        "is_o1_rule": is_o1_rule,
        "name": f"Short {bp_ks:g}/{bp_kl:g}{ot_ch} credit ({bp_exp_tag}, {n_bp}x)",
        "available": not is_tfsa,
        "tfsa_blocked": is_tfsa,
        "tfsa_note": "[TAXABLE_ONLY] Credit spreads are not permitted in a CRA TFSA." if is_tfsa else "",
        "over_budget": bp_over_budget,
        "is_credit": True,
        "quote_source": bp_qsrc,
        "is_real_quote": True,
        "quote_as_of": bp_asof,
        "expiration": bp_exp or None,
        "dte": int(round(bp_dte)),
        "short_strike": bp_ks,
        "long_strike": bp_kl,
        "width": bp_width,
        "opt_type": opt_type,
        "contracts": n_bp,
        "bid": cr_cross,
        "ask": cr_ask,
        "mid": cr_mid,
        "credit_mid": cr_mid,
        "credit_cross": cr_cross,
        "entry_credit": entry_cr,
        "half_spread": bp_half,
        "spread_bps": bp_spread_bps,
        "friction_pct": bp_fric,
        "short_delta": bp_sdelta,
        "iv": bp_iv_used,
        "open_interest": bp_oi,
        "chain_spot": bp_spot,
        "one_contract_cost_usd": one_bp_max_loss,
        "one_contract_rt_cost_usd": bp_rt_cost,
        "walk_away_ladder": bp_ladder,
        "capital_required_usd": bp_max_loss,
        "max_loss_usd": bp_max_loss,
        "max_gain_usd": bp_max_gain,
        "cost_usd": bp_cost,
        "cost_drag_pct": bp_drag,
        "breakeven_px": be_bp,
        "breakeven_move_frac": sign * (be_bp - bp_spot) / bp_spot,
        "chop_loss_usd": bp_grid[-1][2],
        "right_1sd_usd": bp_gain_1sd,
        "wrong_1sd_usd": bp_grid[-1][adv_idx],
        "grid": bp_grid,
        "summary": (
            f"{summary_head}"
            f"Real {bp_qsrc.replace('_', ' ')} quotes (mid ${cr_mid:.2f}, natural ${cr_cross:.2f}, fric {bp_fric * 100:.1f}%)."
            + (f" Note: 1 spread risks ${one_bp_max_loss:,.0f} (above your ${risk_usd:,.0f} risk budget)." if bp_over_budget else "")
        ),
    }


def _expiry_words(expiration: Any, quoted_dte: float, *, today: Optional[dt.date] = None) -> str:
    """An option's expiry as a person reads it. `quoted_dte` counts from the day of the quote and stays for the pricing."""
    if not expiration:
        return f"about {quoted_dte:.0f} days"
    left = days_left(expiration, int(round(quoted_dte)), today=today)
    return f"{expiration}, {left} day{'' if left == 1 else 's'} left"


def build_equity_scenario_matrix(
    *,
    symbol: str,
    direction: str,
    spot_px: float,
    sigma_annual: float,
    horizon_days: float = 21.0,
    risk_budget_usd: float = 200.0,
    max_capital_usd: float = 5_000.0,
    stop_dist_frac: float = 0.05,
    target_dist_frac: Optional[float] = None,
    account_type: str = "tfsa",
    option_iv: Optional[float] = None,
    broker: str = "wealthsimple_usd",
    commission_per_contract: Optional[float] = None,
    option_slip_per_share: float = DEFAULT_OPTION_SLIP_PER_SHARE,
    share_rt_slip_bps: float = 6.0,
    option_quote_long: Optional[Mapping[str, Any]] = None,
    option_quote_spread: Optional[Mapping[str, Any]] = None,
    option_quote_bull_put: Optional[Mapping[str, Any]] = None,
    limit_k: Optional[float] = None,
    extra_vehicles: Optional[Sequence[Mapping[str, Any]]] = None,
) -> Dict[str, Any]:
    """Compare Shares, ~90 DTE Option, Defined-Risk Debit Vertical, O1 Bull Put & Ranked Contracts on one 5x3 grid.

    Uses real listed two-sided option quotes when provided (`option_quote_long`, `option_quote_spread`,
    `option_quote_bull_put`, `extra_vehicles`), falling back gracefully to theoretical Black-Scholes only
    when no real quote exists, and explicitly labels quote provenance on every vehicle.
    """
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    sign = 1.0 if is_bull else -1.0
    is_tfsa = str(account_type or "tfsa").strip().lower() == "tfsa"

    spot = float(spot_px)
    sig = max(0.001, min(10.0, float(sigma_annual)))
    iv_default = max(0.01, min(10.0, float(option_iv))) if (option_iv is not None and option_iv > 0.0) else sig
    h_days = max(1.0, float(horizon_days))
    risk_usd = max(25.0, float(risk_budget_usd))
    max_cap = max(risk_usd, float(max_capital_usd))
    stop_d = max(0.01, min(0.50, float(stop_dist_frac)))
    tgt_d = float(target_dist_frac) if (target_dist_frac is not None and target_dist_frac > 0.0) else max(2.0 * stop_d, hold_sigma(sig, h_days))
    comm = (
        float(commission_per_contract)
        if commission_per_contract is not None
        else option_commission_per_contract(broker, symbol)
    )
    k_val = float(limit_k) if limit_k is not None else calibrated_limit_k()

    cols = _scenario_columns(spot, sig, h_days, ann_days=252.0)
    ckpts = _time_checkpoints(h_days)
    fav_idx = 3 if is_bull else 1  # +1 sigma for bull, -1 sigma for bear
    adv_idx = 1 if is_bull else 3

    vehicles: List[Dict[str, Any]] = []

    # ── 1. Shares ─────────────────────────────────────────────────────────
    # The round trip is part of what the stop loses, so it comes out of the same budget.
    raw_notional = risk_usd / (stop_d + share_rt_slip_bps / 10_000.0)
    sh_notional = min(raw_notional, max_cap)
    sh_qty = sh_notional / spot
    sh_cost = sh_notional * (share_rt_slip_bps / 10_000.0)
    stop_px = spot * (1.0 - sign * stop_d)
    sh_max_loss = sh_notional * stop_d + sh_cost

    sh_grid: List[List[float]] = []
    for _ in ckpts:
        row: List[float] = []
        for col in cols:
            p = float(col["price"])
            if (is_bull and p <= stop_px) or (not is_bull and p >= stop_px):
                pnl = -sh_max_loss
            else:
                pnl = sign * sh_qty * (p - spot) - sh_cost
            row.append(float(pnl))
        sh_grid.append(row)

    sh_gain_1sd = sh_grid[-1][fav_idx]
    sh_drag = cost_drag(sh_cost, sh_grid[-1][2], sh_gain_1sd)
    vehicles.append({
        "id": "shares",
        "vehicle_kind": "shares",
        "name": f"{'Long' if is_bull else 'Short'} shares ({sh_qty:.1f} sh)",
        "available": is_bull or not is_tfsa,
        "tfsa_blocked": (not is_bull) and is_tfsa,
        "tfsa_note": "Short selling shares is not permitted in a CRA TFSA." if ((not is_bull) and is_tfsa) else "",
        "quote_source": "equity_ohlcv",
        "is_real_quote": True,
        "quote_as_of": None,
        "shares_qty": sh_qty,
        "spread_bps": float(share_rt_slip_bps),
        "walk_away_ladder": None,
        "capital_required_usd": sh_notional,
        "max_loss_usd": sh_max_loss,
        "cost_usd": sh_cost,
        "cost_drag_pct": sh_drag,
        "breakeven_px": spot * (1.0 + sign * (share_rt_slip_bps / 10_000.0)),
        "breakeven_move_frac": share_rt_slip_bps / 10_000.0,
        "chop_loss_usd": sh_grid[-1][2],
        "right_1sd_usd": sh_gain_1sd,
        "wrong_1sd_usd": sh_grid[-1][adv_idx],
        "grid": sh_grid,
        "summary": "Zero time decay in chop; requires more upfront capital and a disciplined stop.",
    })

    # ── 2. ~90 DTE Long Option (Real Listed Quote or Theoretical BS Fallback) ──
    long_v = build_long_option_vehicle(
        symbol=symbol, direction=direction, spot=spot, iv_default=iv_default,
        horizon_days=h_days, risk_usd=risk_usd, comm=comm, k_val=k_val,
        cols=cols, ckpts=ckpts, fav_idx=fav_idx, adv_idx=adv_idx,
        option_quote_long=option_quote_long, option_slip_per_share=option_slip_per_share,
        vehicle_id="long_option_90d",
    )
    vehicles.append(long_v)
    has_real_long = bool(long_v["is_real_quote"])
    opt_spot = float(long_v["chain_spot"])
    opt_iv_used = float(long_v["iv"])
    opt_qsrc = str(long_v["quote_source"])
    opt_asof = long_v.get("quote_as_of")

    # ── 3. Defined-Risk Debit Vertical Spread ([TAXABLE_ONLY] in TFSA) ────
    vert_v = build_debit_vertical_vehicle(
        symbol=symbol, direction=direction, spot=opt_spot if has_real_long else spot, iv_default=iv_default,
        horizon_days=h_days, risk_usd=risk_usd, tgt_d=tgt_d, is_tfsa=is_tfsa, comm=comm, k_val=k_val,
        cols=cols, ckpts=ckpts, fav_idx=fav_idx, adv_idx=adv_idx,
        option_quote_spread=option_quote_spread, option_slip_per_share=option_slip_per_share,
        vehicle_id="debit_vertical",
    )
    vehicles.append(vert_v)
    has_real_sp = bool(vert_v["is_real_quote"])
    sp_spot = float(vert_v["chain_spot"])
    sp_qsrc = str(vert_v["quote_source"])
    sp_asof = vert_v.get("quote_as_of")

    # ── 4. 60-120 DTE 5%-Wide Bull Put Credit Spread (O1 Structure, Real Quotes Only) ──
    has_real_bp = bool(
        is_bull
        and option_quote_bull_put is not None
        and float(option_quote_bull_put.get("credit_mid") or 0.0) > 0.05
        and float(option_quote_bull_put.get("credit_cross") or 0.0) > 0.0
        and float(option_quote_bull_put.get("width") or 0.0) > float(option_quote_bull_put.get("credit_mid") or 0.0)
        and int(option_quote_bull_put.get("dte") or 0) > 0
    )
    bp_qsrc = "theoretical_bs"
    bp_asof: Optional[str] = None
    bp_spot = opt_spot
    if has_real_bp and option_quote_bull_put is not None:
        bp_v = build_credit_spread_vehicle(
            symbol=symbol, spot=opt_spot, iv_default=iv_default, risk_usd=risk_usd,
            is_tfsa=is_tfsa, comm=comm, k_val=k_val, cols=cols, ckpts=ckpts,
            fav_idx=fav_idx, adv_idx=adv_idx, option_quote_credit=option_quote_bull_put,
            vehicle_id="bull_put_spread", is_o1_rule=True,
        )
        vehicles.append(bp_v)
        bp_spot = float(bp_v["chain_spot"])
        bp_qsrc = str(bp_v["quote_source"])
        bp_asof = bp_v.get("quote_as_of")

    if extra_vehicles:
        seen_ids = {str(v["id"]) for v in vehicles}
        for ev in extra_vehicles:
            eid = str(ev.get("id") or "")
            if eid and eid not in seen_ids:
                vehicles.append(dict(ev))
                seen_ids.add(eid)

    # Recommend the cleanest available vehicle for this thesis & account
    eligible = [v for v in vehicles if v["available"] and not v["tfsa_blocked"] and not v.get("over_budget")]
    if not eligible:
        eligible = [v for v in vehicles if v["available"] and not v["tfsa_blocked"]]
    recommended = min(eligible, key=lambda v: v["cost_drag_pct"])["id"] if eligible else "shares"

    return {
        "asset_class": "equity",
        "symbol": symbol,
        "direction": "bull" if is_bull else "bear",
        "spot_px": spot,
        "chain_spot_px": opt_spot if has_real_long else (sp_spot if has_real_sp else (bp_spot if has_real_bp else None)),
        "sigma_annual": sig,
        "option_iv": opt_iv_used,
        "broker": broker,
        "commission_per_contract": comm,
        "calibrated_limit_k": k_val,
        "quote_source": opt_qsrc if has_real_long else (sp_qsrc if has_real_sp else (bp_qsrc if has_real_bp else "theoretical_bs")),
        "quote_as_of": opt_asof or sp_asof or bp_asof,
        "horizon_days": h_days,
        "columns": cols,
        "checkpoints": ckpts,
        "vehicles": vehicles,
        "recommended_id": recommended,
    }


def _hold_break_even(net: Callable[[float], float], *, limit: float = 0.60) -> Optional[float]:
    """The smallest favourable move at which `net(move)` is not a loss; None when no move up to `limit` is enough."""
    lo, hi = -0.30, limit
    if net(hi) < 0.0:
        return None
    if net(lo) >= 0.0:
        return lo
    for _ in range(60):
        m = 0.5 * (lo + hi)
        lo, hi = (lo, m) if net(m) >= 0.0 else (m, hi)
    return hi


def _deribit_option_vehicle(
    *, coin: str, lo: Mapping[str, Any], is_bull: bool, spot: float, risk_usd: float,
    cols: Sequence[Mapping[str, Any]], ckpts: Sequence[Mapping[str, Any]], fav_idx: int, adv_idx: int,
) -> Dict[str, Any]:
    """A long Deribit call or put: bought at the ask, sold at the bid, a fee each way, in sizes Deribit accepts.

    Without both a bid and an ask the spread is unavailable (`spread_bps` None) and only the fees are counted."""
    sign = 1.0 if is_bull else -1.0
    opt_type = "call" if is_bull else "put"
    k, dte, iv = float(lo["strike"]), float(lo["dte_days"]), float(lo["iv"])
    bid, ask = float(lo.get("bid_usd") or 0.0), float(lo.get("ask_usd") or 0.0)
    quoted = 0.0 < bid <= ask
    paid = ask if quoted else float(lo["premium_usd"])
    mid = 0.5 * (bid + ask) if quoted else paid
    half = paid - mid
    fee_in = deribit_option_fee_usd(spot, paid)
    unit_in = paid + fee_in
    step = DERIBIT_ORDER_STEP.get(coin, 0.0)
    qty = risk_usd / unit_in
    if step > 0.0:
        qty = round(max(step, math.floor(qty / step + 1e-9) * step), 6)
    max_loss = qty * unit_in
    bias = mid - black76_greeks(opt_type, spot, k, dte / 365.0, iv)["price"]

    def pnl(move: float, days: float) -> float:
        left = max(0.0, dte - days)
        px = spot * (1.0 + move)
        worth = black76_greeks(opt_type, px, k, left / 365.0, iv)["price"] + (bias * left / dte if dte > 0.0 else 0.0)
        out = max(0.0, worth - half)
        return qty * (out - deribit_option_fee_usd(px, out) - unit_in)

    grid = [[max(-max_loss, pnl(float(c["price"]) / spot - 1.0, float(ck["elapsed_days"]))) for c in cols] for ck in ckpts]
    hold = float(ckpts[-1]["elapsed_days"])
    cost = qty * (2.0 * half + fee_in + deribit_option_fee_usd(spot, max(0.0, mid - half)))
    gain = grid[-1][fav_idx]
    over = max_loss > risk_usd * 1.35
    be_px = k + sign * unit_in
    qty_txt = f"{qty:g} {coin}"
    ladder = _ladder_dict(
        structure=f"Long {coin} {k:g} {opt_type} on Deribit, US$ per 1 {coin}", is_credit=False, p_mid=mid, p_cross=ask,
        k_val=calibrated_limit_k(), quote_source="deribit",
    ) if quoted else None
    return {
        "id": "deribit_option",
        "vehicle_kind": "long_option",
        "name": f"Deribit {lo['label']}, {qty_txt}",
        "available": True,
        "tfsa_blocked": False,
        "tfsa_note": "",
        "over_budget": over,
        "is_credit": False,
        "is_real_quote": quoted,
        "quote_source": "deribit",
        "contract": str(lo.get("instrument") or "") or None,
        "strike": k,
        "opt_type": opt_type,
        "option_dte_days": dte,
        "qty": qty,
        "bid": bid if quoted else None,
        "ask": ask if quoted else None,
        "mid": mid,
        "forward_px": lo.get("forward_px"),
        "spread_bps": (ask - bid) / mid * 10_000.0 if quoted else None,
        "iv": iv,
        "walk_away_ladder": ladder,
        "delta_notional_usd": abs(float(lo.get("delta") or 0.0)) * qty * spot,
        "capital_required_usd": max_loss,
        "max_loss_usd": max_loss,
        "cost_usd": cost,
        "cost_drag_pct": cost_drag(cost, grid[-1][2], gain),
        "breakeven_px": be_px,
        "breakeven_move_frac": sign * (be_px - spot) / spot,
        "breakeven_hold_move_frac": _hold_break_even(lambda m: pnl(sign * m, hold)),
        "chop_loss_usd": grid[-1][2],
        "right_1sd_usd": gain,
        "wrong_1sd_usd": grid[-1][adv_idx],
        "grid": grid,
        "summary": (
            "Zero liquidation and cannot be wicked out on intraday spikes; pays theta if price chops."
            + (f" The smallest order ({qty_txt}) costs ${max_loss:,.0f}, above your ${risk_usd:,.0f} risk budget." if over else "")
        ),
    }


def build_crypto_scenario_matrix(
    *,
    sim_result: Mapping[str, Any],
) -> Dict[str, Any]:
    """Build the identical 5x3 USD PnL grid for Crypto from a `trade_lab.simulate_trade_lab` output."""
    p = sim_result["primary"]
    pl = p["plan"]
    rq = p["required_edge"]
    mc = p["models"]["monte_carlo"]
    veh_data = sim_result.get("vehicles") or {}

    coin = str(sim_result["coin"])
    is_bull = str(pl["side"]) == "long"
    sign = 1.0 if is_bull else -1.0
    spot = float(pl["entry_px"])
    sig = max(0.15, float(mc.get("sigma_view") or sim_result.get("rv20") or 0.70))
    h_hours = max(1.0, float(pl["hold_hours"]))
    h_days = h_hours / 24.0
    risk_usd = max(1.0, float(pl["risk_usd"]))
    stop_d = float(pl["stop_dist_frac"])

    cols = _scenario_columns(spot, sig, h_days, ann_days=365.0)
    ckpts = _time_checkpoints(h_days)
    fav_idx = 3 if is_bull else 1
    adv_idx = 1 if is_bull else 3

    vehicles: List[Dict[str, Any]] = []

    # ── 1. 1x Spot (Unleveraged, long only) ───────────────────────────────
    if is_bull:
        sp_notional = float(pl["notional_usd"])
        sp_qty = sp_notional / spot if spot > 0.0 else 0.0
        sp_fee_rt = sp_notional * 0.0008  # 8 bps Hyperliquid spot maker round trip
        sp_stop_px = float(pl["stop_px"])
        sp_max_loss = sp_notional * stop_d + sp_fee_rt
        sp_grid: List[List[float]] = []
        for _ in ckpts:
            row: List[float] = []
            for col in cols:
                pr = float(col["price"])
                if pr <= sp_stop_px:
                    pnl = -sp_max_loss
                else:
                    pnl = sp_qty * (pr - spot) - sp_fee_rt
                row.append(float(pnl))
            sp_grid.append(row)
        sp_gain_1sd = sp_grid[-1][fav_idx]
        vehicles.append({
            "id": "spot_1x",
            "name": f"1x Spot {coin} (no leverage)",
            "available": True,
            "tfsa_blocked": False,
            "tfsa_note": "",
            "quote_source": "hyperliquid_live",
            "is_real_quote": True,
            "notional_usd": sp_notional,
            "qty": sp_qty,
            "leverage": 1.0,
            "margin_usd": sp_notional,
            "order_mode": "maker_alo",
            "capital_required_usd": sp_notional,
            "max_loss_usd": sp_max_loss,
            "cost_usd": sp_fee_rt,
            "cost_drag_pct": cost_drag(sp_fee_rt, sp_grid[-1][2], sp_gain_1sd),
            "breakeven_px": spot * 1.0008,
            "breakeven_move_frac": 0.0008,
            "chop_loss_usd": sp_grid[-1][2],
            "right_1sd_usd": sp_gain_1sd,
            "wrong_1sd_usd": sp_grid[-1][adv_idx],
            "grid": sp_grid,
            "summary": "Zero liquidation risk and zero funding bleed; ties up full notional capital.",
        })

    # ── 2. Isolated Hyperliquid Perp ──────────────────────────────────────
    ntl = float(pl["notional_usd"])
    margin = float(pl["margin_usd"])
    lev = float(pl["leverage"])
    stop_px = float(pl["stop_px"])
    liq_px = pl.get("liq_px")
    rt_fee_slip = float(rq["round_trip_fee_usd"]) + float(rq["round_trip_slip_usd"])
    full_funding_usd = float(rq["funding_cost_usd"])  # signed (+cost, -earn) over full hold_hours
    liq_floor = -(margin + 0.5 * rt_fee_slip)

    perp_grid: List[List[float]] = []
    for ck in ckpts:
        frac_t = min(1.0, float(ck["elapsed_days"]) / max(h_days, 1e-6))
        f_cost = full_funding_usd * frac_t
        row = []
        for col in cols:
            pr = float(col["price"])
            hit_liq = liq_px is not None and ((is_bull and pr <= float(liq_px)) or (not is_bull and pr >= float(liq_px)))
            hit_stop = (is_bull and pr <= stop_px) or (not is_bull and pr >= stop_px)
            if hit_liq and pl.get("liq_trap"):
                pnl = liq_floor
            elif hit_stop:
                pnl = -float(rq["loss_at_stop_usd"]) - (f_cost - 0.5 * full_funding_usd)
                if liq_px is not None:
                    pnl = max(liq_floor, pnl)
            elif hit_liq:
                pnl = liq_floor
            else:
                pnl = ntl * sign * (pr / spot - 1.0) - rt_fee_slip - f_cost
                if liq_px is not None:
                    pnl = max(liq_floor, pnl)
            row.append(float(pnl))
        perp_grid.append(row)

    perp_gain_1sd = perp_grid[-1][fav_idx]
    perp_eff_cost = max(0.0, float(rq["total_friction_usd"]))
    perp_drag = cost_drag(perp_eff_cost, perp_grid[-1][2], perp_gain_1sd)
    vehicles.append({
        "id": "hl_perp",
        "name": f"Hyperliquid Perp ({lev:.1f}x isolated)",
        "available": True,
        "tfsa_blocked": False,
        "tfsa_note": "",
        "quote_source": "hyperliquid_live",
        "is_real_quote": True,
        "notional_usd": ntl,
        "qty": float(pl["qty"]),
        "leverage": lev,
        "margin_usd": margin,
        "liq_px": float(liq_px) if liq_px is not None else None,
        "order_mode": str(pl.get("order_mode") or "maker_alo"),
        "liq_trap": bool(pl.get("liq_trap")),
        "capital_required_usd": margin,
        # The stop's loss is priced at half the hold; held to the end it also pays the rest of the funding.
        "max_loss_usd": max(float(rq["loss_at_stop_usd"]), -min(min(r) for r in perp_grid)),
        "cost_usd": float(rq["total_friction_usd"]),
        "cost_drag_pct": perp_drag,
        "breakeven_px": float(rq["breakeven_px"]),
        "breakeven_move_frac": float(rq["breakeven_move_frac"]),
        "chop_loss_usd": perp_grid[-1][2],
        "right_1sd_usd": perp_gain_1sd,
        "wrong_1sd_usd": perp_grid[-1][adv_idx],
        "grid": perp_grid,
        "summary": (
            f"Uses ${margin:,.0f} margin for ${ntl:,.0f} exposure; funding "
            f"{'pays you' if rq['funding_is_tailwind'] else 'costs'} ${abs(full_funding_usd):,.2f} over {h_hours:.0f}h."
        ),
    })

    # ── 3. Deribit Long Option (when chain available) ─────────────────────
    if veh_data.get("available") and veh_data.get("long_option"):
        vehicles.append(_deribit_option_vehicle(
            coin=coin, lo=veh_data["long_option"], is_bull=is_bull, spot=spot, risk_usd=risk_usd,
            cols=cols, ckpts=ckpts, fav_idx=fav_idx, adv_idx=adv_idx,
        ))
    deribit_v = next((v for v in vehicles if v["id"] == "deribit_option"), None)

    # Recommended vehicle
    if deribit_v is not None and not deribit_v["over_budget"] and veh_data.get("verdict") == "DERIBIT_OPTION":
        rec = "deribit_option"
    elif pl.get("liq_trap") and any(v["id"] == "spot_1x" for v in vehicles):
        rec = "spot_1x"
    elif is_bull and not rq["funding_is_tailwind"] and float(rq["funding_cost_usd"]) > 0.08 * risk_usd:
        rec = "spot_1x"
    else:
        rec = "hl_perp"

    return {
        "asset_class": "crypto",
        "symbol": coin,
        "direction": "bull" if is_bull else "bear",
        "spot_px": spot,
        "sigma_annual": sig,
        "horizon_days": h_days,
        "columns": cols,
        "checkpoints": ckpts,
        "vehicles": vehicles,
        "recommended_id": rec,
    }


__all__ = [
    "bs_option_price",
    "build_credit_spread_vehicle",
    "build_crypto_scenario_matrix",
    "build_debit_vertical_vehicle",
    "build_equity_scenario_matrix",
    "build_long_option_vehicle",
]
