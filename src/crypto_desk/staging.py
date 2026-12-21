"""Leverage and carry tickets: signal -> exact, venue-valid order plan with every gate spelled out.

A ticket is a plan only. Nothing here can place an order.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from decimal import ROUND_CEILING, ROUND_FLOOR, Decimal
from typing import Any, Dict, List, Optional, Tuple

from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext, SpotAssetContext
from src.crypto_desk.pricing import (
    FeeSchedule,
    HL_MIN_NOTIONAL_USD,
    HOURS_PER_YEAR,
    LiquidityAssessment,
    compute_net_ev,
    isolated_liquidation_price,
    size_perp_position,
)
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import (
    CarryOpportunity,
    LeverageShout,
    credited_funding_hours,
    estimate_conservative_slippage_bps,
)

HOUR_MS = 3_600_000
SIGNAL_TTL_MS: int = 30 * 60_000          # a signal older than this must be re-scanned
ORDER_TTL_MS: int = 4 * HOUR_MS           # resting ladder orders expire after this
MAX_PRICE_DRIFT_FRAC: float = 0.35        # share of the stop distance price may move before a re-scan
MAX_GROSS_LEVERAGE: float = 3.0           # total open notional / equity
CORRELATED_HEAT_SHARE: float = 0.60       # same-direction share of the heat budget that triggers a warning
LADDER: Tuple[Tuple[float, float], ...] = ((0.0, 0.50), (0.12, 0.30), (0.25, 0.20))  # (stop-distance offset, weight)
CARRY_REBALANCE_FRAC: float = 0.75        # top up margin after 75% of the distance to liquidation

# Gates that protect the account. Paper trades may override the others with a written reason, never these.
HARD_GATES: frozenset[str] = frozenset(
    {
        "LIQ_TRAP",
        "STOP_CROSSED",
        "BELOW_MIN_NOTIONAL",
        "INSUFFICIENT_BANKROLL_MARGIN",
        "EXCEEDS_VENUE_MAX_LEVERAGE",
        "EXCEEDS_USER_LEVERAGE_CAP",
        "LEVERAGE_BELOW_1X",
        "DAILY_LOSS_LIMIT",
        "PORTFOLIO_HEAT",
        "DUPLICATE_POSITION",
        "GROSS_EXPOSURE_CAP",
        "UNOBSERVED_SPOT_PRICE",
        "IMMEDIATELY_LIQUIDATABLE",
        "RESEARCH_CLOSED",                 # not an account limit: the idea's own test is closed (research_gate.py)
    }
)
# Signal gates that describe the strategy or venue rather than this account's current size
_POLICY_GATES: frozenset[str] = frozenset({
    "STRATEGY_DEAD", "MACRO_HEDGED_ONLY", "WIDE_IMPACT_SPREAD", "SKEW_NOT_CONFIRMED", "SKEW_UNKNOWN", "BTC_TREND_EXPANSION",
})


@dataclass(frozen=True)
class OpenExposure:
    coin: str
    side: str                 # long / short / carry
    notional_usd: float
    risk_usd: float


@dataclass(frozen=True)
class BookState:
    """What the book already holds; every size decision is made against this."""

    equity_usd: float
    open_risk_usd: float = 0.0
    daily_pnl_usd: float = 0.0
    exposures: Tuple[OpenExposure, ...] = ()

    @property
    def gross_notional_usd(self) -> float:
        return sum(e.notional_usd for e in self.exposures)


@dataclass(frozen=True)
class LadderRung:
    px: float
    qty: float
    notional_usd: float
    frac: float


@dataclass(frozen=True)
class LeverageTicket:
    ticket_id: str
    created_ms: int
    orders_expire_ms: int
    playbook_id: str
    playbook_name: str
    coin: str
    side: str
    order_mode: str
    ref_px: float
    rungs: Tuple[LadderRung, ...]
    qty: float
    notional_usd: float
    avg_entry_px: float
    leverage: float
    max_safe_leverage: float
    margin_usd: float
    stop_px: float
    stop_dist_frac: float
    target_px: Optional[float]
    time_exit_ms: int
    liq_px: float
    liq_dist_frac: float
    stop_to_liq_ratio: float
    risk_usd: float
    risk_pct: float
    maker_net_ev_usd: float
    taker_net_ev_usd: float
    expected_move_frac: float
    ev_source: str
    round_trip_cost_bps: float
    funding_apr: float
    carry_breakeven_hours: Optional[float]
    edge_life_hours: Optional[float]
    heat_before_usd: float
    heat_after_usd: float
    heat_limit_usd: float
    entry_slippage_bps: Optional[float]
    exit_slippage_bps: Optional[float]
    validation_status: str
    validation_note: str
    signal_score: float
    signal_asof_ms: int
    gates: Tuple[str, ...]
    hard_gates: Tuple[str, ...]
    stageable: bool
    warnings: Tuple[str, ...]
    tags: Tuple[str, ...]
    checklist: Tuple[Tuple[str, bool, str], ...]
    rationale: str
    summary_text: str


@dataclass(frozen=True)
class CarryTicket:
    ticket_id: str
    created_ms: int
    playbook_id: str
    coin: str
    side: str
    order_mode: str
    spot_venue: str
    spot_pair: Optional[str]
    spot_px: Optional[float]
    spot_qty: float
    perp_px: float
    perp_qty: float
    notional_usd: float
    perp_leverage: float
    perp_margin_usd: float
    capital_usd: float
    basis_bps: float
    funding_apr: float
    net_capital_apr: float
    breakeven_hours: float
    round_trip_cost_bps: float
    round_trip_cost_usd: float
    perp_liq_px: float
    rebalance_px: float
    exit_rules: Tuple[str, ...]
    validation_status: str
    validation_note: str
    signal_asof_ms: int
    gates: Tuple[str, ...]
    hard_gates: Tuple[str, ...]
    stageable: bool
    warnings: Tuple[str, ...]
    tags: Tuple[str, ...]
    rationale: str
    summary_text: str


# ── Venue rounding ────────────────────────────────────────────────────────

def round_perp_px(px: float, sz_decimals: int, direction: str) -> float:
    """Round to Hyperliquid's perp tick: 5 significant figures, at most `6 - szDecimals` decimals.

    Integer prices are always valid. `direction` is "down" or "up".
    """
    if not math.isfinite(px) or px <= 0.0:
        return 0.0
    d = Decimal(repr(float(px)))
    mode = ROUND_FLOOR if direction == "down" else ROUND_CEILING
    decimals = min(4 - int(d.adjusted()), 6 - int(sz_decimals))
    return float(d.quantize(Decimal(1).scaleb(-max(0, decimals)), rounding=mode))


def round_size(qty: float, sz_decimals: int) -> float:
    """Round a size down to the venue lot, tolerating binary representation of exact lots."""
    if not math.isfinite(qty) or qty <= 0.0:
        return 0.0
    step = 10.0 ** int(sz_decimals)
    return math.floor(qty * step * (1.0 + 1e-12) + 1e-9) / step


# ── Directional tickets ───────────────────────────────────────────────────

def signed_usd(x: float, decimals: int = 2) -> str:
    """`+$4.06` / `-$2.79`."""
    return f"{'-' if x < 0 else '+'}${abs(x):,.{decimals}f}"


def _fmt_px(px: float) -> str:
    if px >= 1000:
        return f"${px:,.2f}"
    return f"${px:,.6g}"


def _build_rungs(
    *,
    side: str,
    order_mode: str,
    qty: float,
    asset: PerpAssetContext,
    l2_book: Optional[L2BookSnapshot],
    liquidity: Optional[LiquidityAssessment],
    ref_px: float,
    stop_px: float,
) -> Tuple[LadderRung, ...]:
    long = side == "long"
    szd = asset.sz_decimals
    if order_mode == "taker":
        vwap = liquidity.entry_fill.vwap_px if liquidity is not None else None
        px = round_perp_px(vwap if vwap is not None else ref_px, szd, "up" if long else "down")
        q = round_size(qty, szd)
        return (LadderRung(px, q, px * q, 1.0),) if q > 0.0 and px * q >= HL_MIN_NOTIONAL_USD else ()

    touch = ref_px
    if l2_book is not None:
        side_touch = l2_book.best_bid if long else l2_book.best_ask
        touch = side_touch if side_touch is not None else ref_px
    stop_dist = abs(touch - stop_px)
    raw: List[Tuple[float, float]] = []
    for offset, weight in LADDER:
        target = touch - offset * stop_dist if long else touch + offset * stop_dist
        px = round_perp_px(target, szd, "down" if long else "up")
        q = round_size(qty * weight, szd)
        if q > 0.0 and px * q >= HL_MIN_NOTIONAL_USD and (px > stop_px if long else px < stop_px):
            raw.append((px, q))
    total = sum(q for _, q in raw)
    # Lots too coarse or size too small for a ladder: one resting order at the touch
    if not raw or total < 0.90 * qty:
        px = round_perp_px(touch, szd, "down" if long else "up")
        q = round_size(qty, szd)
        raw = [(px, q)] if q > 0.0 and px * q >= HL_MIN_NOTIONAL_USD else []
        total = q
    return tuple(LadderRung(px, q, px * q, q / total) for px, q in raw)


def build_leverage_ticket(
    shout: LeverageShout,
    asset: PerpAssetContext,
    profile: CryptoProfile,
    *,
    book_state: BookState,
    now_ms: int,
    l2_book: Optional[L2BookSnapshot] = None,
    risk_pct: Optional[float] = None,
    leverage: Optional[float] = None,
    order_mode: Optional[str] = None,
    fee_schedule: Optional[FeeSchedule] = None,
) -> LeverageTicket:
    """Re-price, re-size and gate a signal against the live book and the current portfolio."""
    side = shout.side
    sign = 1.0 if side == "long" else -1.0
    mode = order_mode if order_mode in ("maker_alo", "taker") else profile.default_order_mode
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)
    mid = l2_book.mid_px if l2_book is not None else None
    ref_px = float(mid if mid is not None else asset.mark_px)
    stop_px = round_perp_px(shout.stop_px, asset.sz_decimals, "down" if side == "long" else "up")
    equity = max(1.0, float(book_state.equity_usd))
    throttle = float(shout.metrics.get("combined_throttle_mult") or 1.0)
    base_risk = profile.risk_per_trade_pct if risk_pct is None else max(0.05, min(5.0, float(risk_pct)))
    eff_risk = max(0.05, base_risk * throttle)

    gates: List[str] = [g for g in shout.gates if g in _POLICY_GATES]
    warnings: List[str] = []
    heat_limit = equity * profile.max_portfolio_heat_pct / 100.0
    exit_plan: Dict[str, Any] = dict(shout.metrics.get("exit_plan") or {})
    time_exit_ms = int(now_ms + float(exit_plan.get("time_exit_hours") or shout.horizon_hours) * HOUR_MS)

    if now_ms - shout.asof_ms > SIGNAL_TTL_MS:
        gates.append("STALE_SIGNAL")
    if any(e.coin == shout.coin for e in book_state.exposures):
        gates.append("DUPLICATE_POSITION")

    crossed = sign * (ref_px - stop_px) <= 0.0
    if crossed:
        gates.append("STOP_CROSSED")
    signal_stop_dist = abs(shout.entry_px - shout.stop_px)
    if not crossed and abs(ref_px - shout.entry_px) > MAX_PRICE_DRIFT_FRAC * signal_stop_dist:
        gates.append("PRICE_MOVED")

    common: Dict[str, Any] = dict(
        ticket_id=f"L-{uuid.uuid4().hex[:10]}",
        created_ms=int(now_ms),
        orders_expire_ms=int(now_ms + ORDER_TTL_MS),
        playbook_id=shout.playbook_id,
        playbook_name=shout.playbook_name,
        coin=shout.coin,
        side=side,
        order_mode=mode,
        ref_px=ref_px,
        stop_px=stop_px,
        time_exit_ms=time_exit_ms,
        risk_pct=eff_risk,
        expected_move_frac=shout.expected_move_frac,
        ev_source=str(shout.metrics.get("ev_calibration_source") or "unknown"),
        funding_apr=asset.funding_apr_simple,
        heat_before_usd=book_state.open_risk_usd,
        heat_limit_usd=heat_limit,
        validation_status=shout.validation_status,
        validation_note=shout.validation_note,
        signal_score=shout.signal_score,
        signal_asof_ms=shout.asof_ms,
        tags=shout.tags,
        rationale=shout.rationale,
    )
    if crossed:
        g = tuple(dict.fromkeys(gates))
        return LeverageTicket(
            **common, rungs=(), qty=0.0, notional_usd=0.0, avg_entry_px=ref_px, leverage=0.0, max_safe_leverage=0.0,
            margin_usd=0.0, stop_dist_frac=0.0, target_px=None, liq_px=0.0, liq_dist_frac=0.0, stop_to_liq_ratio=0.0,
            risk_usd=0.0, maker_net_ev_usd=0.0, taker_net_ev_usd=0.0, round_trip_cost_bps=0.0,
            carry_breakeven_hours=None, edge_life_hours=None, heat_after_usd=book_state.open_risk_usd,
            entry_slippage_bps=None, exit_slippage_bps=None, gates=g,
            hard_gates=tuple(x for x in g if x in HARD_GATES), stageable=False,
            warnings=("Price is already through the stop; this signal is over.",),
            checklist=(("Price is on the right side of the stop", False, f"{_fmt_px(ref_px)} vs {_fmt_px(stop_px)}"),),
            summary_text=f"{shout.coin} {side.upper()}: price is already through the stop.",
        )

    def _size(liq: Optional[LiquidityAssessment]) -> Any:
        return size_perp_position(
            side=side,
            entry_px=ref_px,
            bankroll_usd=equity,
            stop_px=stop_px,
            rv_annual=shout.rv_20_annual,
            risk_per_trade_pct=eff_risk,
            target_annual_vol=max(0.05, profile.target_annual_vol * throttle),
            requested_leverage=leverage,
            default_isolated_leverage=max(1.0, min(profile.max_leverage_cap, 3.0 * throttle)),
            margin_table=asset.margin_table,
            asset_max_leverage=asset.max_leverage,
            user_leverage_cap=profile.max_leverage_cap,
            liq_buffer=profile.liq_safety_buffer,
            fee_schedule=fees,
            order_mode=mode,
            liquidity=liq,
            open_portfolio_risk_usd=book_state.open_risk_usd,
            max_portfolio_heat_pct=profile.max_portfolio_heat_pct,
            daily_pnl_usd=book_state.daily_pnl_usd,
            daily_loss_limit_pct=profile.daily_loss_limit_pct,
        )

    plan = _size(None)
    liquidity: Optional[LiquidityAssessment] = None
    if l2_book is not None:
        liquidity = l2_book.assess_liquidity(side, max(plan.notional_usd, HL_MIN_NOTIONAL_USD))
        plan = _size(liquidity)
        if liquidity.illiquid_book:
            warnings.extend(f"Book: {r}" for r in liquidity.reasons)
    else:
        gates.append("NO_L2_BOOK")

    fallback = estimate_conservative_slippage_bps(asset, max(plan.notional_usd, HL_MIN_NOTIONAL_USD))
    entry_slip = liquidity.entry_fill.slippage_from_mid_bps if liquidity is not None else None
    exit_slip = liquidity.exit_fill.slippage_from_mid_bps if liquidity is not None else None
    e_bps = float(entry_slip) if entry_slip is not None else fallback[0]
    x_bps = float(exit_slip) if exit_slip is not None else fallback[1]

    rungs = _build_rungs(
        side=side, order_mode=mode, qty=plan.qty, asset=asset, l2_book=l2_book, liquidity=liquidity,
        ref_px=ref_px, stop_px=stop_px,
    )
    qty = sum(r.qty for r in rungs)
    notional = sum(r.notional_usd for r in rungs)
    avg_entry = notional / qty if qty > 0.0 else ref_px
    gates.extend(plan.gates)
    if not rungs:
        gates.append("BELOW_MIN_NOTIONAL")
    if book_state.gross_notional_usd + notional > MAX_GROSS_LEVERAGE * equity + 1e-6:
        gates.append("GROSS_EXPOSURE_CAP")

    ev_notional = max(notional, HL_MIN_NOTIONAL_USD)
    tailwind = sign * asset.funding_hourly < 0.0
    p_win = float(shout.metrics.get("assumed_win_rate") or 0.35)
    ev = compute_net_ev(
        side=side,
        notional_usd=ev_notional,
        expected_move_frac=shout.expected_move_frac,
        hold_hours=credited_funding_hours(shout.horizon_hours, favourable=tailwind),
        hourly_funding_rate=asset.funding_hourly,
        entry_slippage_bps=e_bps,
        exit_slippage_bps=x_bps,
        fee_schedule=fees,
        stop_exit_prob=1.0 - p_win,
        entry_px=avg_entry,
        oracle_px=asset.oracle_px,
    )
    if not (ev.positive_ev_maker if mode == "maker_alo" else ev.positive_ev_taker):
        gates.append("NEGATIVE_NET_EV")
    cost_usd = (
        ev.maker_fees_usd + ev.maker_slippage_usd if mode == "maker_alo" else ev.taker_fees_usd + ev.taker_slippage_usd
    )
    cost_frac = cost_usd / ev_notional
    hourly = abs(asset.funding_hourly)
    carry_be = cost_frac / hourly if tailwind and hourly > 0.0 else None
    edge_life: Optional[float] = None
    if not tailwind and hourly > 0.0:
        edge_life = max(0.0, (shout.expected_move_frac - cost_frac) / hourly)
        if edge_life < shout.horizon_hours:
            warnings.append(
                f"Funding cost uses up the expected edge after about {edge_life:.0f}h of a {shout.horizon_hours:.0f}h plan."
            )

    risk_usd = notional * plan.effective_stop_loss_frac
    same_dir = sum(e.risk_usd for e in book_state.exposures if e.side == side) + risk_usd
    if same_dir > CORRELATED_HEAT_SHARE * heat_limit and len(book_state.exposures) > 0:
        warnings.append(
            f"Correlated risk: {side} positions would hold ${same_dir:,.0f} of the ${heat_limit:,.0f} heat budget, "
            "and alts fall together with Bitcoin."
        )
    warnings.extend(plan.warnings)
    if throttle < 0.999:
        warnings.append(f"Size cut to {throttle:.2f}x by macro, crowding and regime throttles.")

    target_px: Optional[float] = None
    if bool(exit_plan.get("take_profit", True)):
        rr = float(shout.metrics.get("reward_risk_ratio") or 2.0)
        target_px = round_perp_px(
            ref_px + sign * rr * abs(ref_px - stop_px), asset.sz_decimals, "down" if side == "long" else "up"
        )

    dedup = tuple(dict.fromkeys(gates))
    hard = tuple(g for g in dedup if g in HARD_GATES)
    liq = plan.liq_estimate
    checklist: Tuple[Tuple[str, bool, str], ...] = (
        ("Liquidation at least "
         f"{profile.liq_safety_buffer:.0f}x further than the stop", "LIQ_TRAP" not in dedup,
         "cannot be liquidated" if liq.is_unliquidatable else f"{plan.stop_to_liq_ratio:.1f}x"),
        ("Order book can absorb the stop", liquidity is not None and not liquidity.illiquid_book,
         f"{liquidity.exit_depth_multiple:.1f}x exit depth, {x_bps:.0f} bps exit slippage" if liquidity else "no book"),
        ("Portfolio heat within budget", "PORTFOLIO_HEAT" not in dedup,
         f"${book_state.open_risk_usd + risk_usd:,.0f} of ${heat_limit:,.0f}"),
        ("Daily loss limit not hit", "DAILY_LOSS_LIMIT" not in dedup, f"today {signed_usd(book_state.daily_pnl_usd)}"),
        ("Positive expected value after costs", "NEGATIVE_NET_EV" not in dedup,
         f"resting {signed_usd(ev.maker_net_ev_usd)} / crossing {signed_usd(ev.taker_net_ev_usd)}"),
        ("Strategy not ruled out by its walk-forward test", "STRATEGY_DEAD" not in dedup, shout.validation_status),
        ("No macro block", "MACRO_HEDGED_ONLY" not in dedup, shout.macro_posture),
        ("Signal is fresh and price has not run", not ({"STALE_SIGNAL", "PRICE_MOVED"} & set(dedup)),
         f"{max(0.0, (now_ms - shout.asof_ms) / 60_000):.0f} min old"),
    )
    ladder_txt = "; ".join(f"{r.qty:g} @ {_fmt_px(r.px)}" for r in rungs) or "none"
    liq_txt = "none (1x long)" if liq.is_unliquidatable else f"{_fmt_px(liq.liq_px)} ({liq.liq_dist_frac * 100:.1f}% away)"
    tp_txt = f" | take profit {_fmt_px(target_px)}" if target_px is not None else ""
    summary = (
        f"{shout.coin} {side.upper()} {plan.active_leverage:.2f}x isolated | "
        f"{'post-only' if mode == 'maker_alo' else 'market'}: {ladder_txt} | "
        f"stop {_fmt_px(stop_px)} ({plan.stop_dist_frac * 100:.1f}%){tp_txt} | liq {liq_txt} | "
        f"exit by clock after {(time_exit_ms - now_ms) / HOUR_MS:.0f}h | risk ${risk_usd:,.0f}"
    )
    return LeverageTicket(
        **common,
        rungs=rungs,
        qty=qty,
        notional_usd=notional,
        avg_entry_px=avg_entry,
        leverage=plan.active_leverage,
        max_safe_leverage=plan.max_safe_leverage,
        margin_usd=notional / plan.active_leverage if plan.active_leverage > 0 else 0.0,
        stop_dist_frac=plan.stop_dist_frac,
        target_px=target_px,
        liq_px=liq.liq_px,
        liq_dist_frac=liq.liq_dist_frac,
        stop_to_liq_ratio=plan.stop_to_liq_ratio,
        risk_usd=risk_usd,
        maker_net_ev_usd=ev.maker_net_ev_usd,
        taker_net_ev_usd=ev.taker_net_ev_usd,
        round_trip_cost_bps=cost_frac * 10_000.0,
        carry_breakeven_hours=carry_be,
        edge_life_hours=edge_life,
        heat_after_usd=book_state.open_risk_usd + risk_usd,
        entry_slippage_bps=e_bps,
        exit_slippage_bps=x_bps,
        gates=dedup,
        hard_gates=hard,
        stageable=len(dedup) == 0,
        warnings=tuple(dict.fromkeys(warnings)),
        checklist=checklist,
        summary_text=summary,
    )


# ── Carry tickets ─────────────────────────────────────────────────────────

def build_carry_ticket(
    opp: CarryOpportunity,
    asset: PerpAssetContext,
    spot: Optional[SpotAssetContext],
    profile: CryptoProfile,
    *,
    book_state: BookState,
    now_ms: int,
    fee_schedule: Optional[FeeSchedule] = None,
) -> CarryTicket:
    """Two-leg delta-neutral plan: long spot, short the same quantity of perp."""
    fees = fee_schedule if fee_schedule is not None else FeeSchedule.for_profile(profile)
    mult = float(opp.spot_unit_multiplier)
    perp_px = float(asset.mark_px)
    spot_px = (
        float(spot.mid_px if spot.mid_px else spot.mark_px)
        if spot is not None and opp.spot_venue_tag == "HL_NATIVE_SPOT"
        else None
    )
    gates: List[str] = list(opp.gates)
    warnings: List[str] = []
    if now_ms - opp.asof_ms > SIGNAL_TTL_MS:
        gates.append("STALE_SIGNAL")
    if any(e.coin == opp.coin for e in book_state.exposures):
        gates.append("DUPLICATE_POSITION")
    if spot_px is None:
        gates.append("UNOBSERVED_SPOT_PRICE")

    # Both legs must fit inside available equity: spot cost plus perp margin
    per_unit_capital = (spot_px * mult if spot_px is not None else perp_px) + perp_px / opp.perp_leverage
    budget = min(book_state.equity_usd, opp.total_deployed_capital_usd)
    qty = round_size(min(opp.notional_usd / perp_px, budget / per_unit_capital), asset.sz_decimals)
    spot_qty = round_size(qty * mult, spot.sz_decimals) if spot is not None else qty * mult
    # A coarser spot lot decides the hedge; shrink the perp so the legs still match
    if spot_qty + 1e-12 < qty * mult:
        qty = round_size(spot_qty / mult, asset.sz_decimals)
        spot_qty = qty * mult
    notional = qty * perp_px
    if notional < HL_MIN_NOTIONAL_USD:
        gates.append("BELOW_MIN_NOTIONAL")
    margin = notional / opp.perp_leverage
    spot_cost = spot_qty * spot_px if spot_px is not None else notional
    liq = isolated_liquidation_price(
        perp_px, "short", opp.perp_leverage, notional_usd=max(notional, HL_MIN_NOTIONAL_USD),
        margin_table=asset.margin_table, max_leverage=asset.max_leverage, taker_close_fee=fees.effective_perp_taker,
    )
    rebalance_px = perp_px + CARRY_REBALANCE_FRAC * (liq.liq_px - perp_px)
    cost_usd = notional * opp.total_round_trip_cost_bps / 10_000.0
    if opp.funding_7d_avg_apr is not None and opp.effective_funding_hourly * HOURS_PER_YEAR > 2 * opp.funding_7d_avg_apr:
        warnings.append("Current funding is more than twice its 7-day average; expect it to fall.")

    dedup = tuple(dict.fromkeys(gates))
    hard = tuple(g for g in dedup if g in HARD_GATES)
    exit_rules = (
        "Unwind both legs when predicted funding turns non-positive.",
        f"Unwind when the net yield falls below the {opp.tbill_hurdle_apr * 100:.1f}% T-bill hurdle.",
        f"Add perp margin or cut both legs if the perp trades {_fmt_px(rebalance_px)}.",
    )
    spot_txt = f"{spot_qty:g} {opp.spot_pair} @ {_fmt_px(spot_px)}" if spot_px is not None else f"{spot_qty:g} on a DEX"
    return CarryTicket(
        ticket_id=f"C-{uuid.uuid4().hex[:10]}",
        created_ms=int(now_ms),
        playbook_id=opp.playbook_id,
        coin=opp.coin,
        side="carry",
        order_mode=opp.order_mode,
        spot_venue=opp.spot_venue_tag,
        spot_pair=opp.spot_pair,
        spot_px=spot_px,
        spot_qty=spot_qty,
        perp_px=perp_px,
        perp_qty=qty,
        notional_usd=notional,
        perp_leverage=opp.perp_leverage,
        perp_margin_usd=margin,
        capital_usd=spot_cost + margin,
        basis_bps=opp.spot_perp_basis_bps,
        funding_apr=opp.gross_notional_apr,
        net_capital_apr=opp.capital_adjusted_apr,
        breakeven_hours=opp.breakeven_hours,
        round_trip_cost_bps=opp.total_round_trip_cost_bps,
        round_trip_cost_usd=cost_usd,
        perp_liq_px=liq.liq_px,
        rebalance_px=rebalance_px,
        exit_rules=exit_rules,
        validation_status=opp.validation_status,
        validation_note=opp.validation_note,
        signal_asof_ms=opp.asof_ms,
        gates=dedup,
        hard_gates=hard,
        stageable=len(dedup) == 0,
        warnings=tuple(warnings),
        tags=opp.tags,
        rationale=opp.rationale,
        summary_text=(
            f"{opp.coin} CARRY | buy {spot_txt} | short {qty:g} perp {opp.perp_leverage:.1f}x @ {_fmt_px(perp_px)} | "
            f"capital ${spot_cost + margin:,.0f} | net {opp.capital_adjusted_apr * 100:+.1f}% APR | "
            f"top up at {_fmt_px(rebalance_px)}, liq {_fmt_px(liq.liq_px)}"
        ),
    )


__all__ = [
    "BookState",
    "CARRY_REBALANCE_FRAC",
    "CarryTicket",
    "HARD_GATES",
    "LadderRung",
    "LeverageTicket",
    "MAX_GROSS_LEVERAGE",
    "ORDER_TTL_MS",
    "OpenExposure",
    "SIGNAL_TTL_MS",
    "build_carry_ticket",
    "build_leverage_ticket",
    "round_perp_px",
    "round_size",
    "signed_usd",
]
