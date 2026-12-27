"""Full-Chain Equity Contract Ranker & Hyperliquid Crypto Structure Ranker.

Pure, zero-I/O structuring engine powering `/decide` ("Evaluate My Idea"):
  1. `rank_equity_chain`: scans all liquid two-sided listed contracts and defined-risk spreads
     across expirations (21-180 DTE) and strikes (0.20-0.80 |delta|), rejects illiquid/dead/
     TFSA-banned/over-budget contracts with a transparent Rejection Ledger, scores survivors on
     5 transparent factors (Execution Friction, Payoff Efficiency, IV & Term-Structure Value,
     SVI Breakeven Odds, Budget & Account Fit), and outputs the #1 structure score + top 2-3 diverse
     runner-ups with plain-English explanations.
  2. `rank_crypto_structures`: ranks 1x Spot vs Isolated Hyperliquid Perp (checking liq > 3x stop)
     vs Deribit Option (when available for BTC/ETH) with a plain-English "Best Structure & Why"
     block covering Maker ALO limit placement, L2 wall / stop-sweep clearance, funding drag over
     the exact hold window, and the exact breakeven move hurdle.

Strict trust contract (docs/PICK_TRUST.md C1-C6):
  - Structuring selects the cleanest contract/vehicle for a directional thesis; it NEVER proves
    directional alpha and NEVER upgrades a discretionary or crypto trade past `PAPER_ONLY`.
  - Never fabricates missing/one-sided option quotes, SVI fits, or unavailable Deribit chains.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.decision_hub.market_odds import (
    IV_CHEAP_RATIO,
    IV_RICH_RATIO,
    compute_vehicle_svi_breakeven_prob,
)
from src.decision_hub.scenarios import (
    EQUITY_MULT,
    RISK_FREE_RATE,
    bs_option_price,
    build_credit_spread_vehicle,
    build_debit_vertical_vehicle,
    build_long_option_vehicle,
    hold_sigma,
)
from src.structure.execution_plan import calibrated_limit_k
from src.utils import signed_usd

MIN_RANK_DTE: int = 21
MAX_RANK_DTE: int = 180
MIN_ABS_DELTA: float = 0.20
MAX_ABS_DELTA: float = 0.80
MIN_OPEN_INTEREST: int = 25
MAX_SINGLE_SPREAD_BPS: float = 600.0
MAX_DEBIT_SPREAD_BPS: float = 1000.0
MAX_CREDIT_FRICTION: float = 0.25


def _finite(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _clamp(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def _strike_slug(k: float) -> str:
    txt = f"{float(k):g}"
    return txt.replace(".", "p").replace("-", "m")


def long_vehicle_id(expiration: str, strike: float, opt_type: str) -> str:
    """The id of one exact long option, as the ranking and the cost board name it."""
    return f"rank_long_{expiration.replace('-', '')}_{_strike_slug(float(strike))}{opt_type[0]}"


def find_long_contract(vehicle_id: str, by_exp: Mapping[str, Sequence[Dict[str, Any]]]) -> Optional[Dict[str, Any]]:
    """The quoted contract a `rank_long_` id names; None when it is not quoted now."""
    return next((c for exp, rows in by_exp.items() for c in rows if long_vehicle_id(exp, float(c["strike"]), str(c["type"])) == vehicle_id), None)


def _fmt_px(px: Optional[float]) -> str:
    if px is None or not math.isfinite(px):
        return "n/a"
    if px >= 1000.0:
        return f"${px:,.2f}"
    if px >= 1.0:
        return f"${px:,.4g}"
    return f"${px:.6g}"


def _eval_target_pnl(
    *,
    vehicle: Mapping[str, Any],
    direction: str,
    target_dist_frac: Optional[float],
    horizon_days: float,
) -> float:
    """Estimate net USD P&L at `target_dist_frac` at Exit (falls back to `right_1sd_usd`)."""
    if target_dist_frac is None or target_dist_frac <= 0.0:
        return float(vehicle.get("right_1sd_usd") or 0.0)
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    sign = 1.0 if is_bull else -1.0
    kind = str(vehicle.get("vehicle_kind") or vehicle.get("id") or "").lower()
    spot = float(vehicle.get("chain_spot") or 0.0)
    if kind == "shares":
        notional = float(vehicle.get("capital_required_usd") or 0.0)
        cost = float(vehicle.get("cost_usd") or 0.0)
        return float(notional * float(target_dist_frac) - cost)
    if spot <= 0.0:
        return float(vehicle.get("right_1sd_usd") or 0.0)
    proj_s = spot * (1.0 + sign * float(target_dist_frac))
    dte = float(vehicle.get("dte") or 0.0)
    t_rem = max(0.0, (dte - horizon_days) / 365.0)
    iv = float(vehicle.get("iv") or 0.30)
    n_c = int(vehicle.get("contracts") or 1)
    rt_cost = float(vehicle.get("one_contract_rt_cost_usd") or 0.0)
    max_loss = float(vehicle.get("max_loss_usd") or 0.0)
    ot = str(vehicle.get("opt_type") or ("call" if is_bull else "put"))

    if kind in ("long_option", "long_option_90d"):
        k = float(vehicle.get("strike") or spot)
        mid = float(vehicle.get("mid") or 0.0)
        val = bs_option_price(ot, proj_s, k, t_rem, RISK_FREE_RATE, iv)
        return max(-max_loss, float(n_c * ((val - mid) * EQUITY_MULT - rt_cost)))
    if kind == "debit_vertical":
        kl = float(vehicle.get("long_strike") or spot)
        ks = float(vehicle.get("short_strike") or spot)
        width = abs(ks - kl)
        mid = float(vehicle.get("mid") or 0.0)
        max_gain = float(vehicle.get("max_gain_usd") or 0.0)
        v_l = bs_option_price(ot, proj_s, kl, t_rem, RISK_FREE_RATE, iv)
        v_s = bs_option_price(ot, proj_s, ks, t_rem, RISK_FREE_RATE, iv)
        val = max(0.0, min(width, v_l - v_s))
        return max(-max_loss, min(max_gain, float(n_c * ((val - mid) * EQUITY_MULT - rt_cost))))
    if kind in ("bull_put_spread", "credit_spread") or vehicle.get("is_credit"):
        ks = float(vehicle.get("short_strike") or spot)
        kl = float(vehicle.get("long_strike") or spot)
        width = abs(ks - kl)
        cr_mid = float(vehicle.get("credit_mid") or vehicle.get("mid") or 0.0)
        max_gain = float(vehicle.get("max_gain_usd") or 0.0)
        v_s = bs_option_price(ot, proj_s, ks, t_rem, RISK_FREE_RATE, iv)
        v_l = bs_option_price(ot, proj_s, kl, t_rem, RISK_FREE_RATE, iv)
        val = max(0.0, min(width, v_s - v_l))
        return max(-max_loss, min(max_gain, float(n_c * ((cr_mid - val) * EQUITY_MULT - rt_cost))))
    return float(vehicle.get("right_1sd_usd") or 0.0)


def _score_equity_candidate(
    *,
    vehicle: Mapping[str, Any],
    family: str,
    direction: str,
    rv20: float,
    risk_budget_usd: float,
    max_capital_usd: float,
    horizon_days: float,
    target_dist_frac: Optional[float],
    exp_surface: Optional[Mapping[str, Any]],
    svi_density: Optional[Any],
    svi_fit_quality: Optional[float],
    svi_spot: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute the transparent 5-factor (0-100) score for one candidate equity structure."""
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    is_credit = bool(vehicle.get("is_credit")) or family == "credit_spread"
    drag = float(vehicle.get("cost_drag_pct") or 100.0)
    max_loss = max(1.0, float(vehicle.get("max_loss_usd") or risk_budget_usd))
    cap_req = max(1.0, float(vehicle.get("capital_required_usd") or max_loss))
    chop = float(vehicle.get("chop_loss_usd") or 0.0)
    payoff_fav = _eval_target_pnl(
        vehicle=vehicle, direction=direction, target_dist_frac=target_dist_frac, horizon_days=horizon_days
    )

    # 1. Execution Friction (0..25 pts)
    if family == "shares":
        p_exec = 19.0
        exec_det = "No option bid-ask spread; live share spread unavailable (C4)."
    elif is_credit:
        fric = float(vehicle.get("friction_pct") or 0.25)
        fric_score = _clamp(1.0 - (fric - 0.04) / 0.21, 0.0, 1.0)
        drag_score = _clamp(1.0 - (drag - 6.0) / 30.0, 0.0, 1.0)
        p_exec = round((0.60 * fric_score + 0.40 * drag_score) * 25.0, 2)
        exec_det = f"Credit friction {fric * 100:.1f}% of credit, cost drag {drag:.1f}%."
    else:
        sp_bps = _finite(vehicle.get("spread_bps"))
        sp_cap = MAX_DEBIT_SPREAD_BPS if family == "debit_vertical" else MAX_SINGLE_SPREAD_BPS
        sp_score = (
            _clamp(1.0 - (sp_bps - 40.0) / max(sp_cap - 40.0, 100.0), 0.0, 1.0)
            if sp_bps is not None
            else 0.3
        )
        drag_score = _clamp(1.0 - (drag - 6.0) / 34.0, 0.0, 1.0)
        p_exec = round((0.55 * sp_score + 0.45 * drag_score) * 25.0, 2)
        sp_txt = f"{sp_bps / 100.0:.2f}% ({sp_bps:.0f} bps)" if sp_bps is not None else "n/a"
        exec_det = f"Bid-ask {sp_txt}, cost+theta drag {drag:.1f}%."

    # 2. Payoff Efficiency (0..25 pts): favorable net P&L vs max loss + chop preservation
    rr = payoff_fav / max_loss
    if is_credit:
        # Credit spreads cap upside by design; credit/risk ratio of 0.15-0.45 with positive chop theta is strong
        rr_score = _clamp((rr + 0.05) / 0.45, 0.0, 1.0)
        chop_score = 1.0 if chop >= 0.0 else _clamp(1.0 + chop / max_loss * 3.0, 0.0, 1.0)
    else:
        rr_score = _clamp(rr / 1.50, 0.0, 1.0)
        chop_bleed = max(0.0, -chop)
        denom = max(payoff_fav, max_loss * 0.5, 1.0)
        chop_score = _clamp(1.0 - chop_bleed / denom, 0.0, 1.0)
    p_payoff = round((0.65 * rr_score + 0.35 * chop_score) * 25.0, 2)
    payoff_lbl = "target" if (target_dist_frac is not None and target_dist_frac > 0.0) else "+1σ"
    payoff_det = f"{payoff_lbl} net {signed_usd(payoff_fav)} vs -${max_loss:,.0f} max loss (chop {signed_usd(chop)})."

    # 3. IV & Term-Structure Value (0..20 pts)
    atm_iv = _finite((exp_surface or {}).get("atm_iv")) or _finite(vehicle.get("iv"))
    skew_vp = _finite((exp_surface or {}).get("skew_25d_vp"))
    inflated = bool((exp_surface or {}).get("earnings_inflated"))
    iv_rv = (atm_iv / rv20) if (atm_iv is not None and rv20 > 0.0) else None

    if family == "shares":
        p_iv = 12.0
        iv_det = "Vol-agnostic (zero vega / IV-crush exposure)."
    elif is_credit:
        base_iv = 13.0
        if iv_rv is not None:
            if iv_rv >= IV_RICH_RATIO:
                base_iv = 18.0
            elif iv_rv >= 1.00:
                base_iv = 15.0
            elif iv_rv < IV_CHEAP_RATIO:
                base_iv = 8.0
        if skew_vp is not None:
            if is_bull and skew_vp >= 4.0:
                base_iv += 2.0  # selling rich put skew
            elif (not is_bull) and skew_vp <= -2.0:
                base_iv += 2.0  # selling rich call skew
        if inflated:
            base_iv -= 6.0  # binary gap hazard on short premium
        p_iv = round(_clamp(base_iv, 0.0, 20.0), 2)
        iv_det = (
            f"IV/RV {iv_rv:.2f}x" if iv_rv is not None else "IV/RV n/a"
        ) + (" · earnings-inflated expiry (gap risk)" if inflated else " · clean term structure")
    else:
        # Long premium (single-leg or debit vertical)
        base_iv = 13.0
        if iv_rv is not None:
            if iv_rv <= IV_CHEAP_RATIO:
                base_iv = 18.0
            elif iv_rv <= 1.10:
                base_iv = 14.5
            elif iv_rv <= IV_RICH_RATIO:
                base_iv = 11.5
            else:
                # Debit spreads partially neutralize rich IV via the short leg
                base_iv = 10.5 if family == "debit_vertical" else 7.0
        if skew_vp is not None:
            if is_bull and skew_vp >= 4.0:
                base_iv += 1.5  # calls relatively cheap vs puts
            elif (not is_bull) and skew_vp <= -2.0:
                base_iv += 1.5  # puts relatively cheap vs calls
            elif (not is_bull) and skew_vp >= 6.0 and family == "long_option":
                base_iv -= 1.5  # steep put skew makes naked puts pricier
        if inflated:
            base_iv -= 4.0 if family == "debit_vertical" else 8.0
        p_iv = round(_clamp(base_iv, 0.0, 20.0), 2)
        iv_det = (
            f"IV/RV {iv_rv:.2f}x" if iv_rv is not None else "IV/RV n/a"
        ) + (" · earnings-inflated expiry (IV crush risk)" if inflated else " · avoids event IV spike")

    # 4. SVI Market-Implied Breakeven Odds (0..20 pts, re-normalized if unavailable — NEVER fabricated)
    svi_prob = compute_vehicle_svi_breakeven_prob(
        svi_density, direction=direction, vehicle=vehicle, svi_spot=svi_spot
    )
    svi_renorm = svi_prob is None
    if svi_prob is not None:
        # Smooth curve: 15% -> ~2 pts, 45% -> ~12 pts, 75%+ -> 20 pts
        p_svi: Optional[float] = round(_clamp((svi_prob - 0.10) / 0.65, 0.0, 1.0) * 20.0, 2)
        fq_txt = f" (SVI fit {svi_fit_quality:.2f})" if svi_fit_quality is not None else ""
        svi_det = f"Market-implied (SVI) breakeven odds {svi_prob * 100:.1f}% at expiry{fq_txt}."
    else:
        p_svi = None
        svi_det = "SVI unavailable on this expiry (weight re-normalized across remaining 4 factors)."

    # 5. Budget & Account Fit (0..10 pts)
    over_budget = bool(vehicle.get("over_budget"))
    tfsa_blocked = bool(vehicle.get("tfsa_blocked"))
    if tfsa_blocked:
        p_bud = 0.0
        bud_det = "Blocked by CRA TFSA rule."
    elif over_budget:
        p_bud = 0.0
        bud_det = f"Exceeds risk budget (${max_loss:,.0f} vs ${risk_budget_usd:,.0f})."
    else:
        ratio_rk = max_loss / max(risk_budget_usd, 1.0)
        cap_share = cap_req / max(max_capital_usd, 1.0)
        if ratio_rk <= 1.05 and cap_share <= 0.75:
            p_bud = 10.0
            bud_det = f"Fits risk budget (${max_loss:,.0f} / ${risk_budget_usd:,.0f}) and capital cleanly."
        elif ratio_rk <= 1.05:
            p_bud = 7.5
            bud_det = f"Fits risk budget, uses {cap_share * 100:.0f}% of account capital (${cap_req:,.0f})."
        else:
            p_bud = 6.5
            bud_det = f"Slightly above target risk budget (${max_loss:,.0f} vs ${risk_budget_usd:,.0f})."

    if p_svi is not None:
        total = round(p_exec + p_payoff + p_iv + p_svi + p_bud, 1)
    else:
        total = round((p_exec + p_payoff + p_iv + p_bud) / 80.0 * 100.0, 1)

    return {
        "score_total": total,
        "svi_renormalized": svi_renorm,
        "svi_breakeven_prob": round(svi_prob, 4) if svi_prob is not None else None,
        "target_or_1sd_pnl_usd": round(payoff_fav, 2),
        "earnings_inflated": inflated,
        "iv_rv_ratio": round(iv_rv, 3) if iv_rv is not None else None,
        "score_breakdown": {
            "execution_friction": {"points": p_exec, "max": 25.0, "detail": exec_det},
            "payoff_efficiency": {"points": p_payoff, "max": 25.0, "detail": payoff_det},
            "iv_term_value": {"points": p_iv, "max": 20.0, "detail": iv_det},
            "svi_breakeven_odds": {"points": p_svi, "max": 20.0, "detail": svi_det},
            "budget_account_fit": {"points": p_bud, "max": 10.0, "detail": bud_det},
        },
    }


def _select_delta_anchors(
    contracts: Sequence[Mapping[str, Any]],
    targets: Sequence[float],
) -> List[Dict[str, Any]]:
    """Pick up to one liquid contract per delta anchor to keep spread enumeration fast on 500-strike chains."""
    picked: List[Dict[str, Any]] = []
    seen_k: set[float] = set()
    for tgt in targets:
        best = min(
            contracts,
            key=lambda c: (
                abs(abs(float(c["delta"])) - tgt),
                float(c.get("spread_bps") or 9999.0),
                -int(c.get("open_interest") or 0),
            ),
        )
        k = float(best["strike"])
        if k not in seen_k:
            seen_k.add(k)
            picked.append(dict(best))
    return picked


def rank_equity_chain(
    *,
    symbol: str,
    direction: str,
    spot_px: float,
    chain_spot: Optional[float],
    rv20: float,
    horizon_days: float,
    risk_budget_usd: float,
    max_capital_usd: float,
    target_dist_frac: Optional[float],
    account_type: str,
    broker: str,
    comm: float,
    cols: Sequence[Mapping[str, Any]],
    ckpts: Sequence[Mapping[str, Any]],
    shares_vehicle: Mapping[str, Any],
    by_exp_calls: Mapping[str, Sequence[Mapping[str, Any]]],
    by_exp_puts: Mapping[str, Sequence[Mapping[str, Any]]],
    svi_fits: Mapping[str, Mapping[str, Any]],
    expiry_surface: Sequence[Mapping[str, Any]],
    chain_stats: Optional[Mapping[str, Any]] = None,
    legacy_long_quote: Optional[Mapping[str, Any]] = None,
    legacy_debit_quote: Optional[Mapping[str, Any]] = None,
    legacy_bull_put_quote: Optional[Mapping[str, Any]] = None,
    limit_k: Optional[float] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Scan all liquid listed contracts & spreads and return `(ranking_payload, shortlist_vehicles)`.

    `shortlist_vehicles` contains the complete scenario-ready vehicle dicts for every shortlisted
    contract so clicking any ranked card in `/decide` immediately updates the 5x3 matrix, Pre-Buy Gate,
    3-Step Walk-Away Limit Ladder, and copyable broker ticket.
    """
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    is_tfsa = str(account_type or "tfsa").strip().lower() == "tfsa"
    opt_type = "call" if is_bull else "put"
    fav_idx = 3 if is_bull else 1
    adv_idx = 1 if is_bull else 3
    k_val = float(limit_k) if limit_k is not None else calibrated_limit_k()
    eff_spot = float(chain_spot) if (chain_spot is not None and chain_spot > 0.0) else float(spot_px)

    min_dte = max(MIN_RANK_DTE, int(round(horizon_days + 7.0)))
    max_dte = max(MAX_RANK_DTE, int(round(horizon_days + 60.0)))
    tgt_d = (
        float(target_dist_frac)
        if (target_dist_frac is not None and target_dist_frac > 0.0)
        else max(0.08, hold_sigma(rv20, horizon_days))
    )

    surf_by_exp: Dict[str, Mapping[str, Any]] = {str(r["expiration"]): r for r in expiry_surface}

    # Rejection ledger counters & examples
    rej_counts: Dict[str, int] = {
        "one_sided_quotes": int((chain_stats or {}).get("dropped_one_sided") or 0),
        "dte_out_of_range": 0,
        "delta_out_of_range": 0,
        "low_oi": 0,
        "wide_spread": 0,
        "tfsa_spread_blocked": 0,
        "tfsa_short_blocked": 0,
        "over_budget": 0,
    }
    rej_examples: Dict[str, List[str]] = {k: [] for k in rej_counts}

    def _note_rej(code: str, n: int = 1, example: str = "") -> None:
        rej_counts[code] = rej_counts.get(code, 0) + n
        if example and len(rej_examples[code]) < 3 and example not in rej_examples[code]:
            rej_examples[code].append(example)

    dir_by_exp = by_exp_calls if is_bull else by_exp_puts
    credit_opt_type = "put" if is_bull else "call"
    credit_by_exp = by_exp_puts if is_bull else by_exp_calls

    in_budget_pool: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    over_budget_pool: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    scanned_single = 0
    scanned_spreads = 0

    def _matches_legacy_long(c: Mapping[str, Any]) -> bool:
        if not legacy_long_quote:
            return False
        return (
            str(c.get("expiration") or "") == str(legacy_long_quote.get("expiration") or "")
            and abs(float(c.get("strike") or 0.0) - float(legacy_long_quote.get("strike") or -1.0)) < 1e-6
            and str(c.get("type") or "") == str(legacy_long_quote.get("type") or "")
        )

    def _matches_legacy_debit(exp: str, kl: float, ks: float, ot: str) -> bool:
        if not legacy_debit_quote:
            return False
        return (
            exp == str(legacy_debit_quote.get("expiration") or "")
            and abs(kl - float(legacy_debit_quote.get("long_strike") or -1.0)) < 1e-6
            and abs(ks - float(legacy_debit_quote.get("short_strike") or -1.0)) < 1e-6
            and ot == str(legacy_debit_quote.get("type") or "")
        )

    def _matches_legacy_bp(exp: str, ks: float, kl: float, ot: str) -> bool:
        if not legacy_bull_put_quote or ot != "put":
            return False
        return (
            exp == str(legacy_bull_put_quote.get("expiration") or "")
            and abs(ks - float(legacy_bull_put_quote.get("short_strike") or -1.0)) < 1e-6
            and abs(kl - float(legacy_bull_put_quote.get("long_strike") or -1.0)) < 1e-6
        )

    # ── 1. Scan Single-Leg Long Options & Debit Verticals across all expiries ──
    for exp, contracts in sorted(dir_by_exp.items()):
        if not contracts:
            continue
        dte = int(contracts[0].get("dte") or 0)
        if dte < min_dte or dte > max_dte:
            why_dte = f"{exp} ({dte} DTE < {min_dte}d floor)" if dte < min_dte else f"{exp} ({dte} DTE > {max_dte}d cap)"
            _note_rej("dte_out_of_range", len(contracts), why_dte)
            continue

        liquid_for_exp: List[Dict[str, Any]] = []
        fit_exp = svi_fits.get(exp) or {}
        svi_dens = fit_exp.get("density") if fit_exp.get("available") else None
        svi_fq = _finite(fit_exp.get("fit_quality")) if fit_exp.get("available") else None
        surf_exp = surf_by_exp.get(exp)

        for c in contracts:
            scanned_single += 1
            dl = _finite(c.get("delta"))
            if dl is None or not (MIN_ABS_DELTA <= abs(dl) <= MAX_ABS_DELTA):
                _note_rej("delta_out_of_range", 1, f"{exp} ${float(c['strike']):g}{opt_type[0].upper()}")
                continue
            oi = int(c.get("open_interest") or 0)
            if oi < MIN_OPEN_INTEREST:
                _note_rej("low_oi", 1, f"{exp} ${float(c['strike']):g}{opt_type[0].upper()} (OI {oi})")
                continue
            sp_bps = _finite(c.get("spread_bps"))
            if sp_bps is None or sp_bps > MAX_SINGLE_SPREAD_BPS:
                sp_str = f"{sp_bps / 100.0:.1f}%" if sp_bps is not None else "n/a"
                _note_rej("wide_spread", 1, f"{exp} ${float(c['strike']):g}{opt_type[0].upper()} ({sp_str} spread)")
                continue

            c_with_spot = dict(c)
            c_with_spot["chain_spot"] = eff_spot
            liquid_for_exp.append(c_with_spot)

            vid = (
                "long_option_90d"
                if _matches_legacy_long(c_with_spot)
                else long_vehicle_id(exp, float(c["strike"]), opt_type)
            )
            veh = build_long_option_vehicle(
                symbol=symbol, direction=direction, spot=eff_spot, iv_default=rv20,
                horizon_days=horizon_days, risk_usd=risk_budget_usd, comm=comm, k_val=k_val,
                cols=cols, ckpts=ckpts, fav_idx=fav_idx, adv_idx=adv_idx,
                option_quote_long=c_with_spot, vehicle_id=vid,
            )
            sc = _score_equity_candidate(
                vehicle=veh, family="long_option", direction=direction, rv20=rv20,
                risk_budget_usd=risk_budget_usd, max_capital_usd=max_capital_usd,
                horizon_days=horizon_days, target_dist_frac=target_dist_frac,
                exp_surface=surf_exp, svi_density=svi_dens, svi_fit_quality=svi_fq,
            )
            if veh.get("over_budget"):
                _note_rej(
                    "over_budget", 1,
                    f"{exp} ${float(c['strike']):g}{opt_type[0].upper()} (${float(veh['capital_required_usd']):,.0f} > ${risk_budget_usd:,.0f})",
                )
                over_budget_pool.append(("long_option", veh, sc))
            else:
                in_budget_pool.append(("long_option", veh, sc))

        # Debit verticals on this expiry
        if is_tfsa:
            if len(liquid_for_exp) >= 2:
                _note_rej("tfsa_spread_blocked", len(liquid_for_exp), f"{exp} debit spreads (TFSA)")
        elif len(liquid_for_exp) >= 2:
            long_candidates = [c for c in liquid_for_exp if 0.35 <= abs(float(c["delta"])) <= 0.75]
            long_anchors = _select_delta_anchors(long_candidates, (0.40, 0.50, 0.60, 0.70)) if long_candidates else []
            otm_all = [
                dict(c, chain_spot=eff_spot)
                for c in contracts
                if int(c.get("open_interest") or 0) >= MIN_OPEN_INTEREST
                and (_finite(c.get("spread_bps")) or 9999.0) <= 800.0
            ]
            for l_leg in long_anchors:
                kl = float(l_leg["strike"])
                shorts_side = [
                    s for s in otm_all
                    if (is_bull and float(s["strike"]) > kl) or ((not is_bull) and float(s["strike"]) < kl)
                ]
                if not shorts_side:
                    continue
                # Sample up to 4 sensible widths (3%, 5%, 8%, target/12%)
                sign = 1.0 if is_bull else -1.0
                width_targets = sorted({0.03, 0.05, 0.08, min(0.20, max(0.04, tgt_d))})
                chosen_shorts: List[Dict[str, Any]] = []
                seen_ks: set[float] = set()
                for wf in width_targets:
                    want_k = kl + sign * max(1.0, eff_spot * wf)
                    s_pick = min(shorts_side, key=lambda c: abs(float(c["strike"]) - want_k))
                    ks_v = float(s_pick["strike"])
                    if ks_v not in seen_ks:
                        seen_ks.add(ks_v)
                        chosen_shorts.append(s_pick)
                for s_leg in chosen_shorts:
                    scanned_spreads += 1
                    ks = float(s_leg["strike"])
                    width = abs(ks - kl)
                    net_mid = float(l_leg["mid"]) - float(s_leg["mid"])
                    if width < max(1.0, eff_spot * 0.015) or width > eff_spot * 0.25 or not (0.10 <= net_mid < 0.85 * width):
                        continue
                    net_bid = max(0.0, float(l_leg["bid"]) - float(s_leg["ask"]))
                    net_ask = float(l_leg["ask"]) - float(s_leg["bid"])
                    half_sp = max(0.005, net_ask - net_mid)
                    sp_bps = ((2.0 * half_sp) / net_mid) * 10_000.0 if net_mid > 0.0 else 9999.0
                    if sp_bps > MAX_DEBIT_SPREAD_BPS:
                        _note_rej("wide_spread", 1, f"{exp} {kl:g}/{ks:g} debit ({sp_bps / 100.0:.1f}%)")
                        continue
                    iv_vals = [x for x in (l_leg.get("iv"), s_leg.get("iv")) if x is not None]
                    sp_quote: Dict[str, Any] = {
                        "type": opt_type,
                        "expiration": exp,
                        "dte": dte,
                        "long_leg": l_leg,
                        "short_leg": s_leg,
                        "long_strike": kl,
                        "short_strike": ks,
                        "width": width,
                        "net_bid": net_bid,
                        "net_ask": net_ask,
                        "net_mid": net_mid,
                        "net_cross": net_ask,
                        "half_spread": half_sp,
                        "spread_bps": sp_bps,
                        "iv": sum(float(x) for x in iv_vals) / len(iv_vals) if iv_vals else None,
                        "open_interest": min(int(l_leg["open_interest"]), int(s_leg["open_interest"])),
                        "chain_spot": eff_spot,
                        "snap_date": l_leg.get("snap_date"),
                        "quote_as_of": l_leg.get("quote_as_of"),
                        "quote_source": l_leg.get("quote_source"),
                    }
                    vid = (
                        "debit_vertical"
                        if _matches_legacy_debit(exp, kl, ks, opt_type)
                        else f"rank_debit_{exp.replace('-', '')}_{_strike_slug(kl)}_{_strike_slug(ks)}{opt_type[0]}"
                    )
                    veh = build_debit_vertical_vehicle(
                        symbol=symbol, direction=direction, spot=eff_spot, iv_default=rv20,
                        horizon_days=horizon_days, risk_usd=risk_budget_usd, tgt_d=tgt_d,
                        is_tfsa=False, comm=comm, k_val=k_val, cols=cols, ckpts=ckpts,
                        fav_idx=fav_idx, adv_idx=adv_idx, option_quote_spread=sp_quote, vehicle_id=vid,
                    )
                    sc = _score_equity_candidate(
                        vehicle=veh, family="debit_vertical", direction=direction, rv20=rv20,
                        risk_budget_usd=risk_budget_usd, max_capital_usd=max_capital_usd,
                        horizon_days=horizon_days, target_dist_frac=target_dist_frac,
                        exp_surface=surf_exp, svi_density=svi_dens, svi_fit_quality=svi_fq,
                    )
                    if veh.get("over_budget"):
                        _note_rej("over_budget", 1, f"{exp} {kl:g}/{ks:g} debit")
                        over_budget_pool.append(("debit_vertical", veh, sc))
                    else:
                        in_budget_pool.append(("debit_vertical", veh, sc))

    # ── 2. Scan Credit Spreads (Taxable Only; preserves exact O1 `bull_put_spread`) ──
    seen_credit_keys: set[Tuple[str, float, float, str]] = set()
    if is_tfsa:
        if any(len(v) >= 2 for v in credit_by_exp.values()):
            _note_rej("tfsa_spread_blocked", 1, "Credit spreads blocked in CRA TFSA")
    else:
        # First include the exact registered O1 bull put spread if available
        if is_bull and legacy_bull_put_quote is not None:
            exp_o1 = str(legacy_bull_put_quote.get("expiration") or "")
            ks_o1 = float(legacy_bull_put_quote["short_strike"])
            kl_o1 = float(legacy_bull_put_quote["long_strike"])
            seen_credit_keys.add((exp_o1, ks_o1, kl_o1, "put"))
            fit_o1 = svi_fits.get(exp_o1) or {}
            svi_d_o1 = fit_o1.get("density") if fit_o1.get("available") else None
            svi_fq_o1 = _finite(fit_o1.get("fit_quality")) if fit_o1.get("available") else None
            veh_o1 = build_credit_spread_vehicle(
                symbol=symbol, spot=eff_spot, iv_default=rv20, risk_usd=risk_budget_usd,
                is_tfsa=False, comm=comm, k_val=k_val, cols=cols, ckpts=ckpts,
                fav_idx=fav_idx, adv_idx=adv_idx, option_quote_credit=legacy_bull_put_quote,
                vehicle_id="bull_put_spread", is_o1_rule=True,
            )
            sc_o1 = _score_equity_candidate(
                vehicle=veh_o1, family="credit_spread", direction=direction, rv20=rv20,
                risk_budget_usd=risk_budget_usd, max_capital_usd=max_capital_usd,
                horizon_days=horizon_days, target_dist_frac=target_dist_frac,
                exp_surface=surf_by_exp.get(exp_o1), svi_density=svi_d_o1, svi_fit_quality=svi_fq_o1,
            )
            if veh_o1.get("over_budget"):
                _note_rej("over_budget", 1, f"O1 {exp_o1} {ks_o1:g}/{kl_o1:g}P")
                over_budget_pool.append(("credit_spread", veh_o1, sc_o1))
            else:
                in_budget_pool.append(("credit_spread", veh_o1, sc_o1))

        # Scan broader liquid credit spreads across [min_dte, max_dte]
        for exp, contracts in sorted(credit_by_exp.items()):
            if len(contracts) < 2:
                continue
            dte = int(contracts[0].get("dte") or 0)
            if dte < min_dte or dte > max_dte:
                continue
            fit_exp = svi_fits.get(exp) or {}
            svi_dens = fit_exp.get("density") if fit_exp.get("available") else None
            svi_fq = _finite(fit_exp.get("fit_quality")) if fit_exp.get("available") else None
            surf_exp = surf_by_exp.get(exp)

            short_pool = [
                dict(c, chain_spot=eff_spot)
                for c in contracts
                if float(c["bid"]) >= 0.05
                and int(c.get("open_interest") or 0) >= MIN_OPEN_INTEREST
                and _finite(c.get("delta")) is not None
                and 0.18 <= abs(float(c["delta"])) <= 0.40
                and ((is_bull and float(c["strike"]) <= eff_spot) or ((not is_bull) and float(c["strike"]) >= eff_spot))
            ]
            if not short_pool:
                continue
            short_anchors = _select_delta_anchors(short_pool, (0.20, 0.25, 0.35))
            long_all = [
                dict(c, chain_spot=eff_spot)
                for c in contracts
                if float(c["bid"]) >= 0.02 and int(c.get("open_interest") or 0) >= MIN_OPEN_INTEREST
            ]
            for s_leg in short_anchors:
                ks = float(s_leg["strike"])
                wing_side = [
                    l for l in long_all
                    if (is_bull and float(l["strike"]) < ks) or ((not is_bull) and float(l["strike"]) > ks)
                ]
                if not wing_side:
                    continue
                wing_sign = -1.0 if is_bull else 1.0
                seen_kl: set[float] = set()
                for wf in (0.03, 0.05, 0.08):
                    want_kl = ks + wing_sign * max(1.0, eff_spot * wf)
                    l_pick = min(wing_side, key=lambda c: abs(float(c["strike"]) - want_kl))
                    kl = float(l_pick["strike"])
                    if kl in seen_kl:
                        continue
                    seen_kl.add(kl)
                    key = (exp, ks, kl, credit_opt_type)
                    if key in seen_credit_keys:
                        continue
                    scanned_spreads += 1
                    width = abs(ks - kl)
                    cr_mid = float(s_leg["mid"]) - float(l_pick["mid"])
                    cr_cross = float(s_leg["bid"]) - float(l_pick["ask"])
                    cr_ask = float(s_leg["ask"]) - float(l_pick["bid"])
                    if width < max(1.0, eff_spot * 0.015) or cr_mid <= 0.10 or cr_cross <= 0.0 or cr_mid >= 0.85 * width:
                        continue
                    rt = (float(s_leg["ask"]) - float(s_leg["bid"])) + (float(l_pick["ask"]) - float(l_pick["bid"]))
                    fric = rt / cr_cross
                    if fric > MAX_CREDIT_FRICTION:
                        _note_rej("wide_spread", 1, f"{exp} {ks:g}/{kl:g}{credit_opt_type[0].upper()} credit ({fric * 100:.0f}% fric)")
                        continue
                    seen_credit_keys.add(key)
                    half_sp = max(0.005, 0.5 * rt)
                    iv_vals = [x for x in (s_leg.get("iv"), l_pick.get("iv")) if x is not None]
                    cr_quote: Dict[str, Any] = {
                        "type": credit_opt_type,
                        "expiration": exp,
                        "dte": dte,
                        "short_leg": s_leg,
                        "long_leg": l_pick,
                        "short_strike": ks,
                        "long_strike": kl,
                        "width": width,
                        "credit_mid": cr_mid,
                        "credit_cross": cr_cross,
                        "credit_ask": cr_ask,
                        "half_spread": half_sp,
                        "spread_bps": (rt / cr_mid) * 10_000.0,
                        "friction_pct": fric,
                        "short_delta": float(s_leg["delta"]),
                        "iv": sum(float(x) for x in iv_vals) / len(iv_vals) if iv_vals else None,
                        "open_interest": min(int(s_leg["open_interest"]), int(l_pick["open_interest"])),
                        "chain_spot": eff_spot,
                        "snap_date": s_leg.get("snap_date"),
                        "quote_as_of": s_leg.get("quote_as_of"),
                        "quote_source": s_leg.get("quote_source"),
                    }
                    is_o1 = _matches_legacy_bp(exp, ks, kl, credit_opt_type)
                    vid = (
                        "bull_put_spread"
                        if is_o1
                        else f"rank_credit_{exp.replace('-', '')}_{_strike_slug(ks)}_{_strike_slug(kl)}{credit_opt_type[0]}"
                    )
                    veh = build_credit_spread_vehicle(
                        symbol=symbol, spot=eff_spot, iv_default=rv20, risk_usd=risk_budget_usd,
                        is_tfsa=False, comm=comm, k_val=k_val, cols=cols, ckpts=ckpts,
                        fav_idx=fav_idx, adv_idx=adv_idx, option_quote_credit=cr_quote,
                        vehicle_id=vid, is_o1_rule=is_o1,
                    )
                    sc = _score_equity_candidate(
                        vehicle=veh, family="credit_spread", direction=direction, rv20=rv20,
                        risk_budget_usd=risk_budget_usd, max_capital_usd=max_capital_usd,
                        horizon_days=horizon_days, target_dist_frac=target_dist_frac,
                        exp_surface=surf_exp, svi_density=svi_dens, svi_fit_quality=svi_fq,
                    )
                    if veh.get("over_budget"):
                        _note_rej("over_budget", 1, f"{exp} {ks:g}/{kl:g}{credit_opt_type[0].upper()} credit")
                        over_budget_pool.append(("credit_spread", veh, sc))
                    else:
                        in_budget_pool.append(("credit_spread", veh, sc))

    # ── 3. Shares Baseline ──────────────────────────────────────────────────
    # Use the horizon-matched SVI fit for Shares breakeven odds (if available)
    valid_svi = [r for r in expiry_surface if r.get("svi_available")]
    sh_svi_row = (
        min(valid_svi, key=lambda r: abs(int(r["dte"]) - horizon_days)) if valid_svi else None
    )
    sh_fit = svi_fits.get(str(sh_svi_row["expiration"])) if sh_svi_row else None
    sh_dens = sh_fit.get("density") if (sh_fit and sh_fit.get("available")) else None
    sh_fq = _finite(sh_fit.get("fit_quality")) if (sh_fit and sh_fit.get("available")) else None

    if shares_vehicle.get("available") and not shares_vehicle.get("tfsa_blocked"):
        sh_sc = _score_equity_candidate(
            vehicle=shares_vehicle, family="shares", direction=direction, rv20=rv20,
            risk_budget_usd=risk_budget_usd, max_capital_usd=max_capital_usd,
            horizon_days=horizon_days, target_dist_frac=target_dist_frac,
            exp_surface=None, svi_density=sh_dens, svi_fit_quality=sh_fq, svi_spot=eff_spot,
        )
        in_budget_pool.append(("shares", dict(shares_vehicle), sh_sc))
    elif shares_vehicle.get("tfsa_blocked"):
        _note_rej("tfsa_short_blocked", 1, "Short selling shares is blocked in CRA TFSA")

    # ── 4. Sort & Build Diverse Shortlist (#1 + up to 3 runner-ups) ─────────
    def _sort_key(item: Tuple[str, Dict[str, Any], Dict[str, Any]]) -> Tuple[float, float, float]:
        _fam, v, s = item
        return (
            -float(s["score_total"]),
            float(v.get("cost_drag_pct") or 100.0),
            float(v.get("max_loss_usd") or 1e9),
        )

    in_budget_pool.sort(key=_sort_key)
    over_budget_pool.sort(key=_sort_key)

    has_in_budget_option = any(fam != "shares" for fam, _, _ in in_budget_pool)
    working_pool = list(in_budget_pool)
    used_over_budget_fallback = False
    if not has_in_budget_option and over_budget_pool:
        # Include the cleanest over-budget option as a flagged alternative (never ahead of in-budget items)
        working_pool.append(over_budget_pool[0])
        used_over_budget_fallback = True

    shortlist: List[Tuple[str, Dict[str, Any], Dict[str, Any]]] = []
    seen_vids: set[str] = set()
    if working_pool:
        shortlist.append(working_pool[0])
        seen_vids.add(str(working_pool[0][1]["id"]))

        # Best representative from each other family first
        for fam_want in ("long_option", "debit_vertical", "credit_spread", "shares"):
            if len(shortlist) >= 4:
                break
            if any(f == fam_want for f, _, _ in shortlist):
                continue
            cand = next((x for x in working_pool if x[0] == fam_want and str(x[1]["id"]) not in seen_vids), None)
            if cand is not None:
                shortlist.append(cand)
                seen_vids.add(str(cand[1]["id"]))

        # If fewer than 3 runner-ups (e.g., TFSA mode), add distinct expiry/delta option alternatives
        if len(shortlist) < 4:
            for cand in working_pool:
                if len(shortlist) >= 4:
                    break
                vid = str(cand[1]["id"])
                if vid in seen_vids or cand[0] == "shares":
                    continue
                # Ensure meaningful difference in expiration or strike/delta vs already shortlisted same-family items
                same_fam = [x[1] for x in shortlist if x[0] == cand[0]]
                if all(
                    str(cand[1].get("expiration") or "") != str(ex.get("expiration") or "")
                    or (
                        _finite(cand[1].get("delta")) is not None
                        and _finite(ex.get("delta")) is not None
                        and abs(abs(float(cand[1]["delta"])) - abs(float(ex["delta"]))) >= 0.12
                    )
                    for ex in same_fam
                ):
                    shortlist.append(cand)
                    seen_vids.add(vid)

    # ── 5. Format Ranked Cards & Plain-English "Why #1 Won" ─────────────────
    family_labels = {
        "long_option": "Single-Leg Option",
        "debit_vertical": "Debit Spread",
        "credit_spread": "Credit Spread",
        "shares": "Shares",
    }

    ranked_rows: List[Dict[str, Any]] = []
    shortlist_vehicles: List[Dict[str, Any]] = []
    for idx, (fam, veh, sc) in enumerate(shortlist, start=1):
        # Named for what the score measures: it has never been tested against outcomes (see honest_note).
        role = "#1 Structure Score" if idx == 1 else f"Runner-Up #{idx} ({family_labels.get(fam, fam)})"
        if fam == "credit_spread" and veh.get("is_o1_rule"):
            role = "#1 Structure Score (O1 Rule)" if idx == 1 else f"Runner-Up #{idx} (O1 Credit Spread)"
        if veh.get("over_budget"):
            role = f"{role} [OVER BUDGET]"

        ranked_rows.append({
            "rank": idx,
            "role": role,
            "family": fam,
            "family_label": family_labels.get(fam, fam),
            "vehicle_id": str(veh["id"]),
            "name": str(veh["name"]),
            "score_total": sc["score_total"],
            "svi_renormalized": sc["svi_renormalized"],
            "score_breakdown": sc["score_breakdown"],
            "expiration": veh.get("expiration"),
            "dte": veh.get("dte"),
            "strike": veh.get("strike"),
            "long_strike": veh.get("long_strike"),
            "short_strike": veh.get("short_strike"),
            "opt_type": veh.get("opt_type"),
            "delta": veh.get("delta") if veh.get("delta") is not None else veh.get("short_delta"),
            "iv": veh.get("iv"),
            "bid": veh.get("bid"),
            "ask": veh.get("ask"),
            "mid": veh.get("mid"),
            "spread_bps": veh.get("spread_bps"),
            "friction_pct": veh.get("friction_pct"),
            "open_interest": veh.get("open_interest"),
            "contracts": veh.get("contracts"),
            "capital_required_usd": veh.get("capital_required_usd"),
            "max_loss_usd": veh.get("max_loss_usd"),
            "cost_usd": veh.get("cost_usd"),
            "cost_drag_pct": veh.get("cost_drag_pct"),
            "chop_loss_usd": veh.get("chop_loss_usd"),
            "right_1sd_usd": veh.get("right_1sd_usd"),
            "target_or_1sd_pnl_usd": sc["target_or_1sd_pnl_usd"],
            "breakeven_px": veh.get("breakeven_px"),
            "breakeven_move_frac": veh.get("breakeven_move_frac"),
            "svi_breakeven_prob": sc["svi_breakeven_prob"],
            "earnings_inflated": sc["earnings_inflated"],
            "over_budget": bool(veh.get("over_budget")),
            "quote_source": veh.get("quote_source"),
            "is_o1_rule": bool(veh.get("is_o1_rule")),
        })
        if fam != "shares":
            shortlist_vehicles.append(veh)

    why_won: List[str] = []
    if ranked_rows:
        top = ranked_rows[0]
        sb = top["score_breakdown"]
        why_won.append(
            f"Top structure score ({top['score_total']:.1f}/100) for {symbol} {direction} over {horizon_days:.0f}d "
            f"in {account_type.upper()}: {top['name']}."
        )
        why_won.append(f"Execution: {sb['execution_friction']['detail']}")
        why_won.append(f"Payoff & chop: {sb['payoff_efficiency']['detail']}")
        why_won.append(f"Vol & term structure: {sb['iv_term_value']['detail']}")
        if top["svi_breakeven_prob"] is not None:
            why_won.append(
                f"SVI market-implied breakeven bar: {top['svi_breakeven_prob'] * 100:.1f}% risk-neutral odds "
                f"(breakeven {_fmt_px(top['breakeven_px'])})."
            )
        if len(ranked_rows) >= 2:
            r2 = ranked_rows[1]
            diff = top["score_total"] - r2["score_total"]
            why_won.append(
                f"Beat runner-up {r2['name']} ({r2['score_total']:.1f}/100) by +{diff:.1f} pts."
            )

    # Rejection ledger formatted for UI
    rej_labels = {
        "one_sided_quotes": "Missing / one-sided quotes",
        "dte_out_of_range": f"Outside {min_dte}-{max_dte} DTE window",
        "delta_out_of_range": f"Delta outside {MIN_ABS_DELTA:.2f}-{MAX_ABS_DELTA:.2f} (or missing)",
        "low_oi": f"Thin liquidity (OI < {MIN_OPEN_INTEREST})",
        "wide_spread": "Wide bid-ask spread / high credit friction",
        "tfsa_spread_blocked": "CRA TFSA rule (spreads disallowed)",
        "tfsa_short_blocked": "CRA TFSA rule (short shares disallowed)",
        "over_budget": f"Exceeds ${risk_budget_usd:,.0f} risk budget (>1.35x)",
    }
    rejections: List[Dict[str, Any]] = []
    for code, label in rej_labels.items():
        cnt = int(rej_counts.get(code) or 0)
        if cnt <= 0:
            continue
        exs = rej_examples.get(code) or []
        if code == "tfsa_spread_blocked":
            det = "Option spreads are blocked in a CRA TFSA; switch Account to Taxable to rank debit & credit spreads."
        elif code == "one_sided_quotes":
            det = f"{cnt} raw quotes had zero bid or ask < bid and were dropped (never fabricated)."
        else:
            det = f"Skipped {cnt} candidate(s)" + (f" (e.g., {', '.join(exs)})." if exs else ".")
        rejections.append({"code": code, "label": label, "count": cnt, "detail": det})

    best_opt = next((r for r in ranked_rows if r["family"] != "shares"), None)
    best_all = ranked_rows[0] if ranked_rows else None
    has_real_options = any(r["family"] != "shares" for r in ranked_rows)

    payload: Dict[str, Any] = {
        "available": bool(ranked_rows),
        "has_real_options": has_real_options,
        "used_over_budget_fallback": used_over_budget_fallback,
        "symbol": symbol,
        "direction": "bull" if is_bull else "bear",
        "account_type": account_type,
        "scan_window": {
            "min_dte": min_dte,
            "max_dte": max_dte,
            "min_abs_delta": MIN_ABS_DELTA,
            "max_abs_delta": MAX_ABS_DELTA,
            "min_oi": MIN_OPEN_INTEREST,
            "single_scanned": scanned_single,
            "spreads_scanned": scanned_spreads,
            "in_budget_survivors": len(in_budget_pool),
            "over_budget_survivors": len(over_budget_pool),
        },
        "best_vehicle_id": best_all["vehicle_id"] if best_all else None,
        "best_option_vehicle_id": best_opt["vehicle_id"] if best_opt else None,
        "ranked": ranked_rows,
        "why_winner_won": why_won,
        "rejections": rejections,
        "honest_note": (
            "Structuring ranker compares real quoted contracts on cost, payoff, vol, and SVI odds. "
            "A #1 rank means the highest structure score for your thesis — not proven directional alpha (stays "
            "PAPER_ONLY unless backed by a registered rule in docs/PICK_TRUST.md). The score's factors and weights "
            "have never been tested against outcomes; the last contract score of this kind (quality_score) did worse "
            "than taking every trade (docs/PROFITABILITY_FINDINGS.md)."
        ),
    }
    return payload, shortlist_vehicles


def rank_crypto_structures(
    *,
    sim_result: Mapping[str, Any],
    scenarios: Mapping[str, Any],
    direction: str,
) -> Dict[str, Any]:
    """Rank 1x Spot vs Isolated Hyperliquid Perp vs Deribit Option with a plain-English 'Best Structure & Why' block."""
    is_bull = str(direction).strip().lower() in ("bull", "bullish", "long", "up")
    coin = str(sim_result.get("coin") or scenarios.get("symbol") or "").upper()
    p = sim_result["primary"]
    pl = p["plan"]
    rq = p["required_edge"]
    ob = sim_result.get("orderbook") or {}
    veh_data = sim_result.get("vehicles") or {}
    scen_by_id: Dict[str, Mapping[str, Any]] = {str(v["id"]): v for v in (scenarios.get("vehicles") or [])}

    hold_hours = float(pl.get("hold_hours") or 24.0)
    risk_usd = max(1.0, float(pl.get("risk_usd") or 100.0))
    funding_usd = float(rq.get("funding_cost_usd") or 0.0)  # +cost, -earn
    funding_tailwind = bool(rq.get("funding_is_tailwind"))
    funding_apr = float(pl.get("funding_apr_simple") or 0.0)
    liq_trap = bool(pl.get("liq_trap"))
    stop_to_liq = float(pl.get("stop_to_liq_ratio") or 0.0)
    liq_safe = not liq_trap

    # L2 Maker ALO placement & hazard summary (pure execution intelligence)
    ob_avail = bool(ob.get("available"))
    alo = ob.get("maker_alo_suggestion") if (ob_avail and isinstance(ob.get("maker_alo_suggestion"), Mapping)) else None
    hazards = list(ob.get("hazards") or []) if ob_avail else []
    high_haz = [h for h in hazards if str(h.get("severity") or "").lower() == "high"]

    if alo and alo.get("suggested_px") is not None:
        maker_alo_text = (
            f"Post Maker ALO limit @ {_fmt_px(_finite(alo.get('suggested_px')))} — "
            f"{str(alo.get('note') or 'passive resting placement')}."
        )
    elif ob_avail:
        best_side = ob.get("best_bid") if is_bull else ob.get("best_ask")
        maker_alo_text = f"Post Maker ALO limit at passive touch ({_fmt_px(_finite(best_side))}) to earn maker fee tier."
    else:
        maker_alo_text = (
            f"L2 order book unavailable right now; post post-only Maker ALO limit near mark {_fmt_px(_finite(pl.get('entry_px')))} "
            "(never market-chase)."
        )

    if not ob_avail:
        l2_clearance_text = "L2 wall / stop-sweep clearance unavailable (no live L2 book snapshot cached)."
    elif hazards:
        hz_txt = "; ".join(f"{h.get('title', 'Hazard')}: {h.get('detail', '')}" for h in hazards[:2])
        l2_clearance_text = f"{len(hazards)} L2 book hazard(s) flagged — {hz_txt}"
    else:
        l2_clearance_text = (
            "Clear: no L2 stop-sweep shelf, target-stall wall, concentrated spoof wall, or air-pocket hazard detected."
        )

    funding_dir_word = "pays you" if funding_tailwind else "costs"
    funding_text = (
        f"Isolated perp funding {funding_dir_word} ${abs(funding_usd):,.2f} over {hold_hours:.0f}h "
        f"(annualized {funding_apr * 100:+.1f}% APR); 1x spot pays $0 funding."
    )

    perp_be_move = float(rq.get("breakeven_move_frac") or 0.0)
    perp_be_px = float(rq.get("breakeven_px") or pl.get("entry_px") or 0.0)
    zero_ev_drift = _finite(rq.get("breakeven_favorable_drift_pct"))
    be_hurdle_text = (
        f"Perp needs {perp_be_move * 100:+.2f}% move to {_fmt_px(perp_be_px)} to break even after fees + funding"
        + (f" (zero-EV drift hurdle {zero_ev_drift * 100:+.2f}% over {hold_hours:.0f}h)." if zero_ev_drift is not None else ".")
    )

    # Build & score the 3 structures: 1x Spot, Isolated Perp, Deribit Option
    entries: List[Dict[str, Any]] = []

    # 1. Isolated Hyperliquid Perp
    v_perp = scen_by_id.get("hl_perp")
    if v_perp is not None:
        perp_score = 78.0
        if liq_trap:
            perp_score -= 42.0
        elif stop_to_liq >= 3.0:
            perp_score += 8.0
        if funding_tailwind:
            perp_score += min(10.0, abs(funding_usd) / risk_usd * 40.0)
        else:
            perp_score -= min(22.0, max(0.0, funding_usd) / risk_usd * 80.0)
        if high_haz:
            perp_score -= 10.0
        elif hazards:
            perp_score -= 4.0
        perp_drag = float(v_perp.get("cost_drag_pct") or 0.0)
        perp_score -= min(12.0, max(0.0, perp_drag - 8.0) * 0.4)
        perp_score = round(_clamp(perp_score, 0.0, 100.0), 1)
        pros_p = [
            f"Capital-efficient: ${float(pl['margin_usd']):,.0f} margin for ${float(pl['notional_usd']):,.0f} notional ({float(pl['leverage']):.1f}x isolated).",
            (
                f"Safe liquidation buffer: liq at {_fmt_px(_finite(pl.get('liq_px')))} ({stop_to_liq:.1f}x stop distance > 3x rule)."
                if liq_safe
                else f"LIQ TRAP: liq at {_fmt_px(_finite(pl.get('liq_px')))} is only {stop_to_liq:.1f}x stop distance (< 3x rule)."
            ),
        ]
        if funding_tailwind:
            pros_p.append(f"Funding tailwind earns +${abs(funding_usd):,.2f} over {hold_hours:.0f}h.")
        cons_p = []
        if not funding_tailwind and funding_usd > 0.0:
            cons_p.append(f"Pays -${funding_usd:,.2f} funding over {hold_hours:.0f}h.")
        if liq_trap:
            cons_p.append(f"Lower leverage to <= {float(pl.get('max_safe_leverage') or 1.0):.1f}x or switch to 1x Spot.")
        if hazards:
            cons_p.append(f"{len(hazards)} L2 book hazard(s) near trade levels.")
        entries.append({
            "vehicle_id": "hl_perp",
            "name": str(v_perp["name"]),
            "available": True,
            "unavailable_reason": "",
            "score_total": perp_score,
            "capital_required_usd": float(v_perp["capital_required_usd"]),
            "max_loss_usd": float(v_perp["max_loss_usd"]),
            "cost_usd": float(v_perp["cost_usd"]),
            "cost_drag_pct": perp_drag,
            "breakeven_px": float(v_perp["breakeven_px"]),
            "breakeven_move_frac": float(v_perp["breakeven_move_frac"]),
            "funding_usd": round(funding_usd, 2),
            "funding_is_tailwind": funding_tailwind,
            "leverage": float(pl["leverage"]),
            "liq_px": _finite(pl.get("liq_px")),
            "stop_to_liq_ratio": round(stop_to_liq, 2),
            "liq_safe": liq_safe,
            "pros": pros_p,
            "cons": cons_p,
        })

    # 2. 1x Spot
    v_spot = scen_by_id.get("spot_1x")
    if v_spot is not None:
        spot_score = 74.0
        if liq_trap:
            spot_score += 12.0
        if (not funding_tailwind) and funding_usd > 0.08 * risk_usd:
            spot_score += 12.0
        elif funding_tailwind and abs(funding_usd) > 0.04 * risk_usd:
            spot_score -= 6.0  # gives up funding tailwind
        # Penalize heavy capital tie-up when margin is much smaller
        if v_perp is not None and float(v_spot["capital_required_usd"]) > float(v_perp["capital_required_usd"]) * 2.5:
            spot_score -= 6.0
        spot_score = round(_clamp(spot_score, 0.0, 100.0), 1)
        entries.append({
            "vehicle_id": "spot_1x",
            "name": str(v_spot["name"]),
            "available": True,
            "unavailable_reason": "",
            "score_total": spot_score,
            "capital_required_usd": float(v_spot["capital_required_usd"]),
            "max_loss_usd": float(v_spot["max_loss_usd"]),
            "cost_usd": float(v_spot["cost_usd"]),
            "cost_drag_pct": float(v_spot["cost_drag_pct"]),
            "breakeven_px": float(v_spot["breakeven_px"]),
            "breakeven_move_frac": float(v_spot["breakeven_move_frac"]),
            "funding_usd": 0.0,
            "funding_is_tailwind": False,
            "leverage": 1.0,
            "liq_px": None,
            "stop_to_liq_ratio": None,
            "liq_safe": True,
            "pros": [
                "Zero liquidation risk and $0 funding drag over any hold window.",
                f"Tiny breakeven hurdle ({float(v_spot['breakeven_move_frac']) * 100:+.2f}% to {_fmt_px(float(v_spot['breakeven_px']))}).",
            ],
            "cons": [
                f"Ties up ${float(v_spot['capital_required_usd']):,.0f} full notional capital (vs ${float(pl['margin_usd']):,.0f} perp margin).",
            ],
        })
    else:
        entries.append({
            "vehicle_id": "spot_1x",
            "name": f"1x Spot {coin}",
            "available": False,
            "unavailable_reason": "1x Spot is long-only (unavailable for short/bear setups).",
            "score_total": None,
            "capital_required_usd": None,
            "max_loss_usd": None,
            "cost_usd": None,
            "cost_drag_pct": None,
            "breakeven_px": None,
            "breakeven_move_frac": None,
            "funding_usd": 0.0,
            "funding_is_tailwind": False,
            "leverage": 1.0,
            "liq_px": None,
            "stop_to_liq_ratio": None,
            "liq_safe": True,
            "pros": [],
            "cons": ["Cannot express short direction on 1x spot."],
        })

    # 3. Deribit Option (only when real chain available for BTC/ETH; never fabricated)
    v_opt = scen_by_id.get("deribit_option")
    if v_opt is not None:
        opt_drag = float(v_opt.get("cost_drag_pct") or 50.0)
        opt_score = 72.0
        if str(veh_data.get("verdict") or "") == "DERIBIT_OPTION":
            opt_score += 18.0
        if liq_trap:
            opt_score += 8.0
        opt_score -= min(20.0, max(0.0, opt_drag - 15.0) * 0.5)
        if v_opt.get("over_budget"):
            opt_score -= 40.0
        opt_score = round(_clamp(opt_score, 0.0, 100.0), 1)
        entries.append({
            "vehicle_id": "deribit_option",
            "name": str(v_opt["name"]),
            "available": True,
            "unavailable_reason": "",
            "score_total": opt_score,
            "capital_required_usd": float(v_opt["capital_required_usd"]),
            "max_loss_usd": float(v_opt["max_loss_usd"]),
            "cost_usd": float(v_opt["cost_usd"]),
            "cost_drag_pct": opt_drag,
            "breakeven_px": float(v_opt["breakeven_px"]),
            "breakeven_move_frac": float(v_opt["breakeven_move_frac"]),
            "funding_usd": 0.0,
            "funding_is_tailwind": False,
            "leverage": None,
            "liq_px": None,
            "stop_to_liq_ratio": None,
            "liq_safe": True,
            "pros": [
                "Zero liquidation and cannot be stopped out by intraday wicks.",
                f"Bounded max loss (${float(v_opt['max_loss_usd']):,.0f}).",
            ],
            "cons": [
                f"Pays theta decay (${abs(float(v_opt.get('chop_loss_usd') or 0.0)):,.0f} in chop); breakeven {_fmt_px(float(v_opt['breakeven_px']))}.",
            ],
        })
    else:
        reason_opt = (
            f"Deribit option surface unavailable for {coin} (real option chains are BTC/ETH only — never fabricated)."
            if coin not in ("BTC", "ETH")
            else f"No live Deribit option surface loaded for {coin} right now (never fabricated)."
        )
        entries.append({
            "vehicle_id": "deribit_option",
            "name": f"Deribit Option ({coin})",
            "available": False,
            "unavailable_reason": reason_opt,
            "score_total": None,
            "capital_required_usd": None,
            "max_loss_usd": None,
            "cost_usd": None,
            "cost_drag_pct": None,
            "breakeven_px": None,
            "breakeven_move_frac": None,
            "funding_usd": None,
            "funding_is_tailwind": False,
            "leverage": None,
            "liq_px": None,
            "stop_to_liq_ratio": None,
            "liq_safe": True,
            "pros": [],
            "cons": [reason_opt],
        })

    # Order available structures by score (tie-breaking on scenarios['recommended_id']), unavailable last
    rec_id = str(scenarios.get("recommended_id") or "hl_perp")
    entries.sort(
        key=lambda e: (
            0 if e["available"] else 1,
            -(float(e["score_total"]) if e["score_total"] is not None else -1.0),
            0 if e["vehicle_id"] == rec_id else 1,
        )
    )
    for i, e in enumerate(entries, start=1):
        e["rank"] = i if e["available"] else None

    best = next((e for e in entries if e["available"]), None)
    best_vid = str(best["vehicle_id"]) if best else rec_id
    best_name = str(best["name"]) if best else rec_id

    why_bullets: List[str] = [
        f"Maker ALO limit placement: {maker_alo_text}",
        f"L2 wall / stop-sweep clearance: {l2_clearance_text}",
        f"Funding over {hold_hours:.0f}h hold: {funding_text}",
        f"Breakeven hurdle: {be_hurdle_text}",
    ]
    if best_vid == "hl_perp":
        why_bullets.insert(
            0,
            f"Isolated Perp wins ({float(pl['leverage']):.1f}x, liq {stop_to_liq:.1f}x stop > 3x rule): "
            f"uses ${float(pl['margin_usd']):,.0f} margin vs ${float(pl['notional_usd']):,.0f} spot notional.",
        )
    elif best_vid == "spot_1x":
        why_spot = (
            "avoids the perp LIQ TRAP (liq < 3x stop)"
            if liq_trap
            else f"avoids ${funding_usd:,.2f} perp funding drag over {hold_hours:.0f}h"
        )
        why_bullets.insert(0, f"1x Spot wins: {why_spot} with $0 liquidation risk and $0 funding bleed.")
    elif best_vid == "deribit_option":
        why_bullets.insert(
            0,
            f"Deribit Option wins: IV/RV pricing favors defined-risk convexity with zero liquidation or wick stop-outs.",
        )

    return {
        "available": best is not None,
        "coin": coin,
        "direction": "bull" if is_bull else "bear",
        "venue": "Hyperliquid",
        "best_vehicle_id": best_vid,
        "best_name": best_name,
        "ranked": entries,
        "best_structure_why": {
            "headline": f"Best structure: {best_name} (Hyperliquid paper-only desk)",
            "maker_alo_placement": maker_alo_text,
            "l2_clearance": l2_clearance_text,
            "funding_drag": funding_text,
            "breakeven_hurdle": be_hurdle_text,
            "why_bullets": why_bullets,
        },
        "paper_only_note": (
            "Crypto desk stays paper-only (docs/PICK_TRUST.md C2); Hyperliquid remains the crypto venue. "
            "Structure ranking optimizes execution & risk geometry — not a directional forecast."
        ),
    }


__all__ = [
    "MAX_ABS_DELTA",
    "MAX_CREDIT_FRICTION",
    "MAX_DEBIT_SPREAD_BPS",
    "MAX_RANK_DTE",
    "MAX_SINGLE_SPREAD_BPS",
    "MIN_ABS_DELTA",
    "MIN_OPEN_INTEREST",
    "MIN_RANK_DTE",
    "rank_crypto_structures",
    "rank_equity_chain",
]
