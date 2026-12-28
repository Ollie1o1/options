"""Phase 2 — Crypto-Native Hyperliquid Perp vs Deribit Option Risk-Matched Switcher.

Strictly separate from Option A's equity `src/leverage_selector.py` (which remains
untouched). Built from first principles for 24/7 crypto derivatives:
  - Contract multiplier = 1.0 (1 BTC / 1 ETH per Deribit option, NOT 100 shares).
  - 365-day calendar (`HOURS_PER_YEAR = 8760`, `sqrt(365)` daily vol scaling).
  - Black-76 (`S = F, r = 0`) option pricing, delta, gamma, vega, and exact
    holding-period time-decay repricing.
  - Signed Hyperliquid hourly funding carry over the hold horizon (positive = cost,
    negative = carry tailwind earned).
  - Exact Hyperliquid tiered-MMR asymmetric isolated liquidation price and `3.0x`
    stop-to-liq safety check (`LIQ_TRAP`) reusing `src.crypto_desk.pricing`.
  - Decision rule combining `IV / RV` richness (`> 1.20` RICH, `< 0.90` CHEAP)
    with the Phase 2 Macro Catalyst Throttle (`BINARY_CATALYST_RISK`).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from scipy.stats import norm

from src.crypto_desk.pricing import (
    DAYS_PER_YEAR,
    FeeSchedule,
    HOURS_PER_YEAR,
    LiquidationEstimate,
    MarginTable,
    isolated_liquidation_price,
    max_safe_leverage,
    oracle_ratio,
)
from src.utils import signed_usd

IV_RV_RICH_THRESHOLD: float = 1.20
IV_RV_CHEAP_THRESHOLD: float = 0.90
DERIBIT_OPTION_FEE_RATE: float = 0.0003      # 0.03% of underlying
DERIBIT_OPTION_FEE_CAP_FRAC: float = 0.125   # Capped at 12.5% of option premium


def _cost_usd(x: float) -> str:
    """A cost in dollars; one you are paid reads ``-$1``, never ``$-1``."""
    return signed_usd(x).lstrip("+")


def _check_positive_finite(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f <= 0.0:
        raise ValueError(f"{name} must be finite and > 0 (got {val!r})")
    return f


def _check_non_negative_finite(name: str, val: float) -> float:
    f = float(val)
    if not math.isfinite(f) or f < 0.0:
        raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
    return f


def _normalize_option_type(option_type: str) -> str:
    ot = str(option_type or "").strip().lower()
    if ot in ("call", "c", "long", "buy"):
        return "call"
    if ot in ("put", "p", "short", "sell"):
        return "put"
    raise ValueError(f"Invalid option_type {option_type!r}; expected 'call' or 'put'.")


# ── Black-76 Crypto Option Math (multiplier = 1.0, 365d calendar) ─────────

def black76_greeks(
    option_type: str,
    forward_px: float,
    strike_px: float,
    T_years: float,
    iv: float,
) -> Dict[str, float]:
    """Exact Black-76 (`r = 0`, `multiplier = 1.0`, `365d`) option price & Greeks."""
    opt = _normalize_option_type(option_type)
    f = _check_positive_finite("forward_px", forward_px)
    k = _check_positive_finite("strike_px", strike_px)
    t = _check_non_negative_finite("T_years", T_years)
    sig = _check_positive_finite("iv", iv)

    intrinsic = max(0.0, f - k) if opt == "call" else max(0.0, k - f)
    if t <= 1e-10:
        if opt == "call":
            delta = 1.0 if f > k else (0.5 if f == k else 0.0)
        else:
            delta = -1.0 if f < k else (-0.5 if f == k else 0.0)
        return {
            "price": intrinsic,
            "intrinsic": intrinsic,
            "extrinsic": 0.0,
            "delta": delta,
            "gamma": 0.0,
            "vega_per_100pct": 0.0,
            "vega_per_vol_pt": 0.0,
            "theta_per_day": 0.0,
            "d1": math.inf if f > k else -math.inf,
            "d2": math.inf if f > k else -math.inf,
        }

    sqrt_t = math.sqrt(t)
    vol_t = sig * sqrt_t
    d1 = (math.log(f / k) + 0.5 * sig * sig * t) / vol_t
    d2 = d1 - vol_t
    pdf_d1 = float(norm.pdf(d1))

    if opt == "call":
        price = f * float(norm.cdf(d1)) - k * float(norm.cdf(d2))
        delta = float(norm.cdf(d1))
    else:
        price = k * float(norm.cdf(-d2)) - f * float(norm.cdf(-d1))
        delta = float(norm.cdf(d1)) - 1.0

    price = max(intrinsic, price)
    gamma = pdf_d1 / (f * vol_t)
    vega_100 = f * pdf_d1 * sqrt_t
    theta_day = -(f * pdf_d1 * sig) / (2.0 * sqrt_t * DAYS_PER_YEAR)

    return {
        "price": price,
        "intrinsic": intrinsic,
        "extrinsic": max(0.0, price - intrinsic),
        "delta": delta,
        "gamma": gamma,
        "vega_per_100pct": vega_100,
        "vega_per_vol_pt": vega_100 / 100.0,
        "theta_per_day": theta_day,
        "d1": d1,
        "d2": d2,
    }


def deribit_option_fee_usd(
    spot_px: float,
    option_premium_usd: float,
    *,
    fee_rate: float = DERIBIT_OPTION_FEE_RATE,
    cap_frac: float = DERIBIT_OPTION_FEE_CAP_FRAC,
) -> float:
    """Deribit option fee per 1.0 contract: `min(0.03% * spot, 12.5% * premium)`."""
    if fee_rate <= 0.0:
        return 0.0
    return min(float(fee_rate) * float(spot_px), float(cap_frac) * float(option_premium_usd))


# ── Risk-Matched Comparison Model ─────────────────────────────────────────

@dataclass(frozen=True)
class CryptoVehicleComparison:
    """Complete risk-matched Hyperliquid Perp vs Deribit Option decision report."""

    coin: str
    direction: str                           # "long" or "short"
    option_type: str                         # "call" or "put"
    spot_px: float
    forward_px: float
    strike_px: float
    dte_days: float
    hold_hours: float
    contracts: float                         # Crypto multiplier = 1.0 (e.g. 0.5 BTC)

    # Option metrics
    option_iv: float                         # Decimal (e.g. 0.65)
    benchmark_iv: float                      # DVOL / 30d IV if provided, else option_iv
    rv_annual: Optional[float]
    iv_rv_ratio: Optional[float]             # benchmark_iv / rv_annual
    option_iv_rv_ratio: Optional[float]      # option_iv / rv_annual
    vol_regime: str                          # "RICH", "CHEAP", "FAIR", "UNKNOWN"
    option_premium_per_unit_usd: float
    option_premium_total_usd: float          # Dollars at risk (risk-matched anchor)
    option_fee_usd: float
    option_total_cost_usd: float
    option_delta: float
    option_gamma: float
    option_vega_per_vol_pt_usd: float        # Total USD P&L per +1 vol pt
    option_theta_daily_usd: float            # Instantaneous daily bleed (negative)
    option_theta_drag_hold_usd: float        # Exact Black-76 decay over hold_hours (positive cost)
    vol_tax_usd: Optional[float]             # Option premium minus fair Black-76 price at RV
    option_breakeven_px: float
    option_breakeven_move_frac: float        # Favorable move needed at expiry

    # Risk-matched Hyperliquid Perp metrics
    perp_notional_usd: float                 # |delta| * contracts * spot_px
    risk_matched_margin_usd: float           # = option_premium_total_usd
    implied_leverage: float                  # |delta| * spot_px / option_premium_per_unit_usd
    effective_leverage: float                # min(implied_leverage, tier_max_leverage)
    leverage_capped: bool
    actual_perp_margin_usd: float            # perp_notional_usd / effective_leverage
    tier_max_leverage: int
    liq_estimate: LiquidationEstimate
    stop_dist_frac: float
    stop_source: str                         # "explicit" or "implied_2sigma_daily"
    liq_buffer_required: float
    stop_to_liq_ratio: float
    max_safe_leverage_3x: float
    safe_perp_leverage: Optional[float]
    safe_perp_margin_usd: Optional[float]
    liq_daily_sigma: Optional[float]         # liq_dist / (vol / sqrt(365))
    liq_trap: bool

    # Signed carry & friction metrics
    order_mode: str
    hourly_funding_rate: float
    funding_apr_simple: float
    funding_cost_frac: float                 # Signed: +cost (pay), -benefit (earn)
    funding_cost_usd: float
    perp_fees_and_slip_usd: float
    perp_total_carry_and_cost_usd: float
    perp_breakeven_px: float
    perp_breakeven_move_frac: float          # Can be negative when earning carry > fees

    # Macro catalyst & final verdict
    binary_catalyst_risk: bool
    verdict: str                             # HYPERLIQUID_PERP / DERIBIT_OPTION / PERP_IF_TIGHT_STOP / TOSS_UP
    verdict_reason: str
    warnings: Tuple[str, ...]
    summary_line: str


def compare_perp_vs_option(
    *,
    coin: str,
    option_type: str,
    spot_px: float,
    strike_px: float,
    dte_days: float,
    option_iv: float,
    hourly_funding_rate: float,
    rv_annual: Optional[float] = None,
    dvol_annual: Optional[float] = None,
    forward_px: Optional[float] = None,
    option_premium_usd: Optional[float] = None,
    option_delta: Optional[float] = None,
    contracts: float = 1.0,
    risk_budget_usd: Optional[float] = None,
    hold_hours: Optional[float] = None,
    stop_dist_frac: Optional[float] = None,
    stop_px: Optional[float] = None,
    liq_buffer: float = 3.0,
    margin_table: Optional[MarginTable] = None,
    asset_max_leverage: int = 40,
    fee_schedule: Optional[FeeSchedule] = None,
    order_mode: str = "maker_alo",
    perp_slippage_rt_bps: float = 0.0,
    deribit_fee_rate: float = DERIBIT_OPTION_FEE_RATE,
    binary_catalyst_risk: bool = False,
    iv_rv_rich_threshold: float = IV_RV_RICH_THRESHOLD,
    iv_rv_cheap_threshold: float = IV_RV_CHEAP_THRESHOLD,
    oracle_px: Optional[float] = None,
) -> CryptoVehicleComparison:
    """Risk-matched Hyperliquid Perp vs Deribit Option comparison at identical dollars-at-risk."""
    opt = _normalize_option_type(option_type)
    direction = "long" if opt == "call" else "short"
    side_sign = 1 if direction == "long" else -1

    spot = _check_positive_finite("spot_px", spot_px)
    fwd = _check_positive_finite("forward_px", forward_px) if forward_px is not None else spot
    strike = _check_positive_finite("strike_px", strike_px)
    dte = _check_positive_finite("dte_days", dte_days)
    iv = _check_positive_finite("option_iv", option_iv)
    if iv > 5.0:
        # Guard against accidentally passing percent (e.g. 65.0 instead of 0.65)
        raise ValueError(
            f"option_iv ({iv}) appears to be in percent rather than decimal (expected <= 5.0, e.g. 0.65 for 65%)"
        )

    f_hr = float(hourly_funding_rate)
    if not math.isfinite(f_hr):
        raise ValueError(f"hourly_funding_rate must be finite (got {hourly_funding_rate!r})")

    buf = _check_positive_finite("liq_buffer", liq_buffer)
    t_years = dte / DAYS_PER_YEAR
    hrs = _check_non_negative_finite("hold_hours", hold_hours) if hold_hours is not None else (dte * 24.0)

    rv_clean: Optional[float] = None
    if rv_annual is not None:
        rv_val = _check_positive_finite("rv_annual", rv_annual)
        if rv_val > 5.0:
            raise ValueError(
                f"rv_annual ({rv_val}) appears to be in percent rather than decimal (expected <= 5.0)"
            )
        rv_clean = rv_val

    bench_iv = iv
    if dvol_annual is not None:
        dv_val = _check_positive_finite("dvol_annual", dvol_annual)
        if dv_val > 5.0:
            raise ValueError(
                f"dvol_annual ({dv_val}) appears to be in percent rather than decimal (expected <= 5.0)"
            )
        bench_iv = dv_val

    # 1. Option Black-76 pricing & Greeks (multiplier = 1.0)
    greeks = black76_greeks(opt, fwd, strike, t_years, iv)
    prem_unit = (
        _check_positive_finite("option_premium_usd", option_premium_usd)
        if option_premium_usd is not None
        else _check_positive_finite("black76_price", greeks["price"])
    )
    opt_fee_unit = deribit_option_fee_usd(spot, prem_unit, fee_rate=deribit_fee_rate)

    if risk_budget_usd is not None:
        budget = _check_positive_finite("risk_budget_usd", risk_budget_usd)
        qty_contracts = budget / (prem_unit + opt_fee_unit)      # the fee is part of what can be lost
    else:
        qty_contracts = _check_positive_finite("contracts", contracts)

    if option_delta is not None:
        d_raw = float(option_delta)
        if not math.isfinite(d_raw) or abs(d_raw) <= 0.0 or abs(d_raw) > 1.0:
            raise ValueError(f"option_delta must be finite with |delta| in (0, 1] (got {option_delta!r})")
        delta = abs(d_raw) if opt == "call" else -abs(d_raw)
    else:
        delta = greeks["delta"]
        if abs(delta) <= 1e-9:
            raise ValueError("Option delta is effectively zero; cannot delta-match perp notional.")

    abs_delta = abs(delta)
    prem_total = prem_unit * qty_contracts
    opt_fee_total = opt_fee_unit * qty_contracts
    opt_total_cost = prem_total + opt_fee_total
    vega_pt_total = greeks["vega_per_vol_pt"] * qty_contracts
    theta_daily_total = greeks["theta_per_day"] * qty_contracts

    # Exact holding-period Black-76 time decay at unchanged forward & IV
    t_rem = max(0.0, t_years - (hrs / HOURS_PER_YEAR))
    rem_price = black76_greeks(opt, fwd, strike, t_rem, iv)["price"]
    theta_drag_hold = max(0.0, (greeks["price"] - rem_price) * qty_contracts)

    # IV/RV richness & exact Black-76 dollar vol tax
    iv_rv_ratio: Optional[float] = (bench_iv / rv_clean) if rv_clean is not None else None
    opt_iv_rv_ratio: Optional[float] = (iv / rv_clean) if rv_clean is not None else None
    # The verdict compares the coin's 30-day volatility index with what the coin did, not this one option's own figure, so
    # the text names both: "0.99" stood beside the option's 60% against 64%, which is 0.94.
    ratio_txt = "" if iv_rv_ratio is None else f"IV/RV = {iv_rv_ratio:.2f}" + (
        f", index {bench_iv:.0%} against {rv_clean:.0%}" if abs(bench_iv - iv) > 0.005 and rv_clean is not None else "")
    vol_tax_usd: Optional[float] = None
    if rv_clean is not None:
        fair_at_rv = black76_greeks(opt, fwd, strike, t_years, rv_clean)["price"] * qty_contracts
        vol_tax_usd = prem_total - fair_at_rv

    if iv_rv_ratio is None:
        vol_regime = "UNKNOWN"
    elif iv_rv_ratio > iv_rv_rich_threshold:
        vol_regime = "RICH"
    elif iv_rv_ratio < iv_rv_cheap_threshold:
        vol_regime = "CHEAP"
    else:
        vol_regime = "FAIR"

    # Option breakeven at expiry
    if opt == "call":
        opt_be_px = strike + prem_unit + opt_fee_unit
    else:
        opt_be_px = max(0.0, strike - prem_unit - opt_fee_unit)
    opt_be_move_frac = float(side_sign) * (opt_be_px - spot) / spot

    # 2. Risk-matched Hyperliquid Perp side (exact delta notional, margin = option premium)
    perp_notional = abs_delta * qty_contracts * spot
    risk_matched_margin = prem_total
    implied_lev = perp_notional / risk_matched_margin  # = |delta| * spot / prem_unit

    fees = fee_schedule if fee_schedule is not None else FeeSchedule()
    table = (
        margin_table
        if margin_table is not None
        else MarginTable.from_max_leverage(asset_max_leverage)
    )
    tier_max_lev, _, _ = table.lookup(perp_notional)
    capped = implied_lev > float(tier_max_lev)
    eff_lev = min(implied_lev, float(tier_max_lev))
    actual_perp_margin = perp_notional / eff_lev

    # Resolve stop distance for 3.0x stop-to-liq audit
    vol_for_sigma = rv_clean if rv_clean is not None else bench_iv
    if stop_dist_frac is not None:
        stop_d = _check_positive_finite("stop_dist_frac", stop_dist_frac)
        stop_src = "explicit"
    elif stop_px is not None:
        spx = _check_positive_finite("stop_px", stop_px)
        if side_sign == 1 and spx >= spot:
            raise ValueError(f"Long stop_px ({spx}) must be strictly below spot_px ({spot})")
        if side_sign == -1 and spx <= spot:
            raise ValueError(f"Short stop_px ({spx}) must be strictly above spot_px ({spot})")
        stop_d = abs(spot - spx) / spot
        stop_src = "explicit"
    else:
        # Realistic 24/7 2-sigma daily stop fallback when user doesn't specify one
        stop_d = min(0.50, max(0.005, 2.0 * vol_for_sigma / math.sqrt(DAYS_PER_YEAR)))
        stop_src = "implied_2sigma_daily"

    liq_est = isolated_liquidation_price(
        spot,
        direction,
        eff_lev,
        notional_usd=perp_notional,
        margin_table=table,
        max_leverage=asset_max_leverage,
        taker_close_fee=fees.effective_perp_taker,
    )
    safe_max_lev = max_safe_leverage(
        stop_d,
        direction,
        liq_buffer=buf,
        notional_usd=perp_notional,
        margin_table=table,
        max_leverage=asset_max_leverage,
        taker_close_fee=fees.effective_perp_taker,
    )
    stop_to_liq_ratio = liq_est.liq_dist_frac / stop_d if stop_d > 0.0 else 0.0
    liq_trap = (
        not liq_est.is_unliquidatable
        and (
            safe_max_lev < 1.0
            or eff_lev > safe_max_lev + 1e-9
            or stop_to_liq_ratio < buf - 1e-9
            or liq_est.immediately_liquidatable
        )
    )
    safe_perp_lev: Optional[float] = (
        max(1.0, math.floor(safe_max_lev * 100.0) / 100.0) if safe_max_lev >= 1.0 else None
    )
    safe_perp_margin: Optional[float] = (
        (perp_notional / safe_perp_lev) if safe_perp_lev is not None else None
    )
    daily_sigma = vol_for_sigma / math.sqrt(DAYS_PER_YEAR)
    liq_daily_sigma: Optional[float] = (
        (liq_est.liq_dist_frac / daily_sigma) if daily_sigma > 0.0 else None
    )

    # 3. Signed Hyperliquid hourly funding & execution friction over hold_hours
    mode_norm = str(order_mode or "maker_alo").strip().lower()
    perp_fee_rt_frac = fees.perp_round_trip(mode_norm)
    perp_slip_rt_frac = (
        0.0
        if mode_norm == "maker_alo"
        else _check_non_negative_finite("perp_slippage_rt_bps", perp_slippage_rt_bps) / 10_000.0
    )
    funding_cost_frac = float(side_sign) * f_hr * hrs * oracle_ratio(oracle_px, spot)
    funding_cost_usd = perp_notional * funding_cost_frac
    perp_fees_slip_usd = perp_notional * (perp_fee_rt_frac + perp_slip_rt_frac)
    perp_total_cost_usd = funding_cost_usd + perp_fees_slip_usd

    perp_be_move_frac = perp_fee_rt_frac + perp_slip_rt_frac + funding_cost_frac
    perp_be_px = spot * (1.0 + float(side_sign) * perp_be_move_frac)
    funding_apr = f_hr * HOURS_PER_YEAR

    # 4. Decision Switch & Warnings
    warnings: List[str] = []
    if rv_clean is None:
        warnings.append("RV_UNAVAILABLE: Realized vol missing; IV/RV richness could not be evaluated.")
    if capped:
        warnings.append(
            f"LEVERAGE_CAPPED: Risk-matched {implied_lev:.2f}x exceeds venue tier cap {tier_max_lev}x; "
            f"perp requires ${actual_perp_margin:,.2f} margin vs ${prem_total:,.2f} option premium."
        )
    if liq_trap:
        safe_txt = (
            f"reduce perp leverage to <= {safe_perp_lev:.2f}x (${safe_perp_margin:,.0f} margin) or use option"
            if (safe_perp_lev is not None and safe_perp_margin is not None)
            else "stop is too wide even for 1x; use defined-risk Deribit option"
        )
        warnings.append(
            f"LIQ_TRAP: Risk-matched {eff_lev:.2f}x gives {stop_to_liq_ratio:.2f}x stop-to-liq "
            f"(< {buf:.1f}x required for {stop_d * 100.0:.1f}% stop); {safe_txt}."
        )
    if liq_daily_sigma is not None and liq_daily_sigma < 2.0 and not liq_est.is_unliquidatable:
        warnings.append(
            f"TIGHT_LIQ_SIGMA: Perp liq sits only {liq_daily_sigma:.2f} daily sigmas away (24/7 sqrt(365))."
        )

    if binary_catalyst_risk:
        verdict = "DERIBIT_OPTION"
        verdict_reason = (
            "BINARY_CATALYST_RISK active: macro/event gap risk makes perp stops vulnerable to wicks; "
            "Deribit option provides convex defined risk with zero liquidation."
        )
    elif vol_regime == "CHEAP":
        verdict = "DERIBIT_OPTION"
        verdict_reason = (
            f"IV is CHEAP ({ratio_txt}; cheap is under {iv_rv_cheap_threshold:.2f}): "
            "buy Deribit option convexity + defined risk with zero liquidation wick."
        )
    elif vol_regime == "RICH":
        if vol_tax_usd is not None and vol_tax_usd > 0.0 and perp_total_cost_usd > vol_tax_usd:
            verdict = "TOSS_UP"
            warnings.append(
                f"FUNDING_EXCEEDS_VOL_TAX: Perp carry+fees ({_cost_usd(perp_total_cost_usd)}) exceed "
                f"option vol tax (${vol_tax_usd:,.0f}) over {hrs / 24.0:.1f}d hold."
            )
            verdict_reason = (
                f"IV is RICH ({ratio_txt}), but punishing perp funding+fees "
                f"({_cost_usd(perp_total_cost_usd)}) eat the ${vol_tax_usd:,.0f} vol tax."
            )
        else:
            verdict = "HYPERLIQUID_PERP"
            verdict_reason = (
                f"IV is RICH ({ratio_txt}; rich is over {iv_rv_rich_threshold:.2f}) with no binary "
                f"macro catalyst: skip the option vol tax via Hyperliquid perp"
                + (" (WARNING: de-lever risk-matched size to clear LIQ_TRAP)." if liq_trap else ".")
            )
    else:
        # Neutral / FAIR IV regime (0.90 <= IV/RV <= 1.20) or RV missing
        if (not liq_trap) and stop_d <= 0.05 and perp_total_cost_usd < 0.5 * theta_drag_hold:
            verdict = "PERP_IF_TIGHT_STOP"
            verdict_reason = (
                f"IV is FAIR ({ratio_txt}) with tight {stop_d * 100.0:.1f}% stop "
                f"({stop_to_liq_ratio:.1f}x liq buffer) and lower carry ({_cost_usd(perp_total_cost_usd)}) "
                f"than option theta drag ({_cost_usd(theta_drag_hold)})."
                if iv_rv_ratio is not None
                else "Tight stop with safe liq buffer and lower perp carry than option theta drag."
            )
        else:
            verdict = "TOSS_UP"
            iv_txt = ratio_txt if iv_rv_ratio is not None else "IV/RV unavailable"
            verdict_reason = (
                f"Vol regime {vol_regime} ({iv_txt}): weigh Deribit option defined-risk convexity "
                f"(theta drag {_cost_usd(theta_drag_hold)}) against Hyperliquid perp carry ({_cost_usd(perp_total_cost_usd)})."
            )

    funding_dir_lbl = "pay" if funding_cost_usd >= 0.0 else "earn"
    summary_line = (
        f"{coin.upper()} {direction.upper()} | Verdict: {verdict} | "
        f"Risk-matched ${prem_total:,.0f} = {eff_lev:.2f}x HL perp (liq ${liq_est.liq_px:,.2f}, "
        f"{stop_to_liq_ratio:.1f}x stop-to-liq{' [LIQ_TRAP]' if liq_trap else ''}) | "
        f"Perp BE {perp_be_move_frac * 100.0:+.2f}% ({funding_dir_lbl} ${abs(funding_cost_usd):,.0f} funding) "
        f"vs Option BE {opt_be_move_frac * 100.0:+.2f}% (theta drag {_cost_usd(theta_drag_hold)})"
    )

    return CryptoVehicleComparison(
        coin=coin.strip().upper(),
        direction=direction,
        option_type=opt,
        spot_px=spot,
        forward_px=fwd,
        strike_px=strike,
        dte_days=dte,
        hold_hours=hrs,
        contracts=qty_contracts,
        option_iv=iv,
        benchmark_iv=bench_iv,
        rv_annual=rv_clean,
        iv_rv_ratio=iv_rv_ratio,
        option_iv_rv_ratio=opt_iv_rv_ratio,
        vol_regime=vol_regime,
        option_premium_per_unit_usd=prem_unit,
        option_premium_total_usd=prem_total,
        option_fee_usd=opt_fee_total,
        option_total_cost_usd=opt_total_cost,
        option_delta=delta,
        option_gamma=greeks["gamma"],
        option_vega_per_vol_pt_usd=vega_pt_total,
        option_theta_daily_usd=theta_daily_total,
        option_theta_drag_hold_usd=theta_drag_hold,
        vol_tax_usd=vol_tax_usd,
        option_breakeven_px=opt_be_px,
        option_breakeven_move_frac=opt_be_move_frac,
        perp_notional_usd=perp_notional,
        risk_matched_margin_usd=risk_matched_margin,
        implied_leverage=implied_lev,
        effective_leverage=eff_lev,
        leverage_capped=capped,
        actual_perp_margin_usd=actual_perp_margin,
        tier_max_leverage=tier_max_lev,
        liq_estimate=liq_est,
        stop_dist_frac=stop_d,
        stop_source=stop_src,
        liq_buffer_required=buf,
        stop_to_liq_ratio=stop_to_liq_ratio,
        max_safe_leverage_3x=safe_max_lev,
        safe_perp_leverage=safe_perp_lev,
        safe_perp_margin_usd=safe_perp_margin,
        liq_daily_sigma=liq_daily_sigma,
        liq_trap=liq_trap,
        order_mode=mode_norm,
        hourly_funding_rate=f_hr,
        funding_apr_simple=funding_apr,
        funding_cost_frac=funding_cost_frac,
        funding_cost_usd=funding_cost_usd,
        perp_fees_and_slip_usd=perp_fees_slip_usd,
        perp_total_carry_and_cost_usd=perp_total_cost_usd,
        perp_breakeven_px=perp_be_px,
        perp_breakeven_move_frac=perp_be_move_frac,
        binary_catalyst_risk=bool(binary_catalyst_risk),
        verdict=verdict,
        verdict_reason=verdict_reason,
        warnings=tuple(warnings),
        summary_line=summary_line,
    )


def select_deribit_option_for_view(
    chain_df: pd.DataFrame,
    direction: str,
    *,
    target_dte_days: float = 30.0,
    target_abs_delta: float = 0.50,
    min_dte_days: float = 3.0,
) -> Optional[Dict[str, Any]]:
    """Select the liquid Deribit option closest to `(target_dte_days, target_abs_delta)`."""
    if chain_df is None or chain_df.empty:
        return None
    opt_type = "call" if str(direction).strip().lower() in ("long", "call", "buy") else "put"
    df = chain_df.copy()
    if "type" not in df.columns or "strike" not in df.columns or "dte" not in df.columns:
        return None

    df = df[df["type"].astype(str).str.lower() == opt_type]
    df = df[pd.to_numeric(df["dte"], errors="coerce") >= float(min_dte_days)]
    df = df[pd.to_numeric(df["mark_iv"], errors="coerce") > 0.0]
    df = df[pd.to_numeric(df["underlying_price"], errors="coerce") > 0.0]
    if df.empty:
        return None

    # Normalize percent vs decimal IV defensively
    iv_vals = pd.to_numeric(df["mark_iv"], errors="coerce")
    iv_scale = 0.01 if float(iv_vals.median()) > 5.0 else 1.0

    # Pick expiry closest to target_dte_days
    df["_dte_err"] = (pd.to_numeric(df["dte"], errors="coerce") - float(target_dte_days)).abs()
    best_dte = float(df.loc[df["_dte_err"].idxmin(), "dte"])
    exp_slice = df[(pd.to_numeric(df["dte"], errors="coerce") - best_dte).abs() <= 0.25]
    if exp_slice.empty:
        return None

    best_row: Optional[Dict[str, Any]] = None
    best_delta_err = math.inf
    for _, row in exp_slice.iterrows():
        fwd = float(row["underlying_price"])
        strike = float(row["strike"])
        dte = float(row["dte"])
        iv = float(row["mark_iv"]) * iv_scale
        if not (fwd > 0.0 and strike > 0.0 and dte > 0.0 and 0.01 <= iv <= 5.0):
            continue
        ask_p = float(row["ask_price"]) if ("ask_price" in row and pd.notna(row["ask_price"]) and float(row["ask_price"]) > 0.0) else 0.0
        mid_p = float(row["mid_price"]) if ("mid_price" in row and pd.notna(row["mid_price"]) and float(row["mid_price"]) > 0.0) else 0.0
        mark_p = float(row["mark_price"]) if ("mark_price" in row and pd.notna(row["mark_price"]) and float(row["mark_price"]) > 0.0) else 0.0
        # Prefer realistic executable ask when tight, else mark/mid
        prem = ask_p if (ask_p > 0.0 and (mark_p <= 0.0 or ask_p <= 1.25 * mark_p)) else (mid_p or mark_p)
        if prem <= 0.0:
            continue

        g = black76_greeks(opt_type, fwd, strike, dte / DAYS_PER_YEAR, iv)
        d_err = abs(abs(g["delta"]) - float(target_abs_delta))
        if d_err < best_delta_err:
            best_delta_err = d_err
            best_row = {
                "instrument_name": str(row.get("instrument_name") or ""),
                "option_type": opt_type,
                "forward_px": fwd,
                "strike_px": strike,
                "dte_days": dte,
                "option_iv": iv,
                "option_premium_usd": prem,
                "option_delta": g["delta"],
                "mark_price": mark_p,
                "ask_price": ask_p,
                "bid_price": float(row["bid_price"]) if ("bid_price" in row and pd.notna(row["bid_price"]) and float(row["bid_price"]) > 0.0) else 0.0,
                "mid_price": mid_p,
            }
    return best_row


__all__ = [
    "CryptoVehicleComparison",
    "DERIBIT_OPTION_FEE_CAP_FRAC",
    "DERIBIT_OPTION_FEE_RATE",
    "IV_RV_CHEAP_THRESHOLD",
    "IV_RV_RICH_THRESHOLD",
    "black76_greeks",
    "compare_perp_vs_option",
    "deribit_option_fee_usd",
    "select_deribit_option_for_view",
]
