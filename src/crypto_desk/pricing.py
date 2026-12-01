"""Exact Hyperliquid derivatives, L2 slippage, liquidation, sizing & carry pricing engine.

100% pure mathematical core — zero network calls, zero disk I/O. Every formula is
derived directly from Hyperliquid protocol mechanics and audited for long/short
asymmetry, multi-tier maintenance margin deductions, taker close fees, L2 order
book fill impact, and signed hourly funding carry.

Key guarantees:
  - Perp Tier 0: 1.5 bps Maker ALO / 4.5 bps Taker (3.0 vs 9.0 bps round-trip).
  - Spot Tier 0: 4.0 bps Maker ALO / 7.0 bps Taker (8.0 vs 14.0 bps round-trip).
  - Exact 1h Hyperliquid funding:
      F_h = clamp((P + clamp(0.0001 - P, -0.0005, 0.0005)) / 8, -0.005, 0.005)
  - Exact piecewise-linear tiered isolated liquidation price:
      P_liq = (q*P0 - s*(M + D_k)) / (q * (1 - s*(MMR_k + f_close)))
    capturing true long/short asymmetry (shorts liquidate closer than longs at the
    same leverage because notional & maintenance margin grow as price rises).
  - Asymmetric `max_safe_leverage` enforcing `liq_dist >= 3.0 * stop_dist` with
    red `LIQ_TRAP` gate if user leverage breaches safety.
  - Volatility-targeted ATR sizing that smoothly sizes volatile alts at 1.0x-2.0x
    isolated leverage instead of forcing 2x+ minimums.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

# ── Hyperliquid Protocol Constants (Tier 0) ───────────────────────────────

HL_PERP_TIER0_MAKER: float = 0.00015   # 1.5 bps
HL_PERP_TIER0_TAKER: float = 0.00045   # 4.5 bps
HL_SPOT_TIER0_MAKER: float = 0.00040   # 4.0 bps
HL_SPOT_TIER0_TAKER: float = 0.00070   # 7.0 bps

HL_INTEREST_RATE_8H: float = 0.0001    # 0.01% per 8h (~10.95% simple APR / ~11.57% APY)
HL_FUNDING_CLAMP_BAND: float = 0.0005  # +-0.05% clamp on (I - Premium)
HL_FUNDING_CAP_HOURLY: float = 0.005   # +-0.5% per hour protocol cap

HL_MIN_NOTIONAL_USD: float = 10.0      # Hyperliquid minimum order notional
HOURS_PER_YEAR: float = 8760.0         # 365 * 24 (24/7 crypto market)
DAYS_PER_YEAR: float = 365.0

STANDARD_SLIPPAGE_NOTIONALS: Tuple[float, ...] = (2_000.0, 10_000.0, 25_000.0, 50_000.0)

# Hyperliquid 14d-volume fee tiers 0-6: (perp taker, perp maker, spot taker, spot maker)
HL_FEE_TIERS: Tuple[Tuple[float, float, float, float], ...] = (
    (0.00045, 0.00015, 0.00070, 0.00040),
    (0.00040, 0.00012, 0.00060, 0.00030),
    (0.00035, 0.00008, 0.00050, 0.00020),
    (0.00030, 0.00004, 0.00040, 0.00010),
    (0.00028, 0.00000, 0.00035, 0.00000),
    (0.00026, 0.00000, 0.00030, 0.00000),
    (0.00024, 0.00000, 0.00025, 0.00000),
)


def _normalize_side(side: str) -> Tuple[str, int]:
    """Return `(canonical_side, sign)` where long -> +1 and short -> -1."""
    s = str(side or "").strip().lower()
    if s in ("long", "buy", "b", "+1", "1"):
        return "long", 1
    if s in ("short", "sell", "s", "-1"):
        return "short", -1
    raise ValueError(f"Invalid position side {side!r}; expected 'long' or 'short'.")


def _normalize_order_mode(order_mode: str) -> str:
    mode = str(order_mode or "").strip().lower()
    if mode not in ("maker_alo", "taker"):
        raise ValueError(
            f"Invalid order_mode {order_mode!r}; expected 'maker_alo' or 'taker'."
        )
    return mode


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


# ── Fee Schedule ──────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FeeSchedule:
    """Venue fee schedule for Hyperliquid Perp, Hyperliquid Spot, and optional DEX spot."""

    perp_maker: float = HL_PERP_TIER0_MAKER
    perp_taker: float = HL_PERP_TIER0_TAKER
    spot_maker: float = HL_SPOT_TIER0_MAKER
    spot_taker: float = HL_SPOT_TIER0_TAKER
    staking_discount_pct: float = 0.0      # 0-40% HYPE staking discount
    dex_swap_fee_one_way: float = 0.0015   # 15 bps default for Phantom/Jupiter/EVM DEX spot leg
    dex_fixed_gas_usd: float = 0.50        # Fixed gas/priority fee round-trip in USD

    @classmethod
    def for_profile(cls, profile: Any) -> "FeeSchedule":
        """Fee schedule for a profile's 14d-volume tier (`hl_fee_tier`) and HYPE staking discount."""
        tier = max(0, min(len(HL_FEE_TIERS) - 1, int(getattr(profile, "hl_fee_tier", 0) or 0)))
        perp_t, perp_m, spot_t, spot_m = HL_FEE_TIERS[tier]
        return cls(
            perp_maker=perp_m,
            perp_taker=perp_t,
            spot_maker=spot_m,
            spot_taker=spot_t,
            staking_discount_pct=float(getattr(profile, "hl_staking_discount_pct", 0.0) or 0.0),
        )

    @property
    def discount_multiplier(self) -> float:
        disc = max(0.0, min(40.0, float(self.staking_discount_pct)))
        return 1.0 - disc / 100.0

    @property
    def effective_perp_maker(self) -> float:
        return self.perp_maker * self.discount_multiplier

    @property
    def effective_perp_taker(self) -> float:
        return self.perp_taker * self.discount_multiplier

    @property
    def effective_spot_maker(self) -> float:
        return self.spot_maker * self.discount_multiplier

    @property
    def effective_spot_taker(self) -> float:
        return self.spot_taker * self.discount_multiplier

    def perp_round_trip(self, order_mode: str = "maker_alo") -> float:
        mode = _normalize_order_mode(order_mode)
        if mode == "taker":
            return 2.0 * self.effective_perp_taker
        return 2.0 * self.effective_perp_maker

    def spot_round_trip(self, order_mode: str = "maker_alo") -> float:
        mode = _normalize_order_mode(order_mode)
        if mode == "taker":
            return 2.0 * self.effective_spot_taker
        return 2.0 * self.effective_spot_maker


# ── Tiered Maintenance Margin Tables ──────────────────────────────────────

@dataclass(frozen=True)
class MarginTier:
    """Single notional tier inside a Hyperliquid margin table."""

    lower_bound_usd: float
    max_leverage: int

    def __post_init__(self) -> None:
        if not math.isfinite(self.lower_bound_usd) or self.lower_bound_usd < 0.0:
            raise ValueError(f"lower_bound_usd must be >= 0 (got {self.lower_bound_usd!r})")
        if int(self.max_leverage) < 1:
            raise ValueError(f"max_leverage must be >= 1 (got {self.max_leverage!r})")

    @property
    def imr(self) -> float:
        """Initial margin rate at tier's maximum leverage."""
        return 1.0 / float(self.max_leverage)

    @property
    def mmr(self) -> float:
        """Hyperliquid rule: MMR = half of initial margin rate at max leverage."""
        return 1.0 / (2.0 * float(self.max_leverage))


@dataclass(frozen=True)
class MarginTable:
    """Piecewise-linear Hyperliquid margin table with continuous maintenance deductions."""

    table_id: int
    description: str
    tiers: Tuple[MarginTier, ...]

    def __post_init__(self) -> None:
        if not self.tiers:
            raise ValueError("MarginTable requires at least one MarginTier")
        ordered = tuple(sorted(self.tiers, key=lambda t: t.lower_bound_usd))
        for prev, curr in zip(ordered, ordered[1:]):
            if abs(curr.lower_bound_usd - prev.lower_bound_usd) <= 1e-12:
                raise ValueError(
                    f"MarginTable has duplicate tier lower_bound_usd={curr.lower_bound_usd}"
                )
        if ordered[0].lower_bound_usd > 0.0:
            ordered = (MarginTier(0.0, ordered[0].max_leverage),) + ordered
        object.__setattr__(self, "tiers", ordered)

    @classmethod
    def from_max_leverage(cls, max_leverage: int, table_id: int = 0) -> "MarginTable":
        """Build a standard single-tier table from an asset's `maxLeverage`."""
        lev = max(1, int(max_leverage))
        return cls(
            table_id=table_id,
            description=f"flat_{lev}x",
            tiers=(MarginTier(lower_bound_usd=0.0, max_leverage=lev),),
        )

    def tier_schedule(self) -> Tuple[Tuple[float, float, int, float, float], ...]:
        """Return `(lower_bound, upper_bound, max_lev, mmr, deduction_usd)` per tier.

        Hyperliquid deduction recursion guarantees continuous maintenance margin:
          deduction_0 = 0
          deduction_k = deduction_{k-1} + lower_bound_k * (mmr_k - mmr_{k-1})
        """
        out: List[Tuple[float, float, int, float, float]] = []
        prev_ded = 0.0
        prev_mmr = self.tiers[0].mmr
        n = len(self.tiers)
        for idx, tier in enumerate(self.tiers):
            mmr = tier.mmr
            if idx == 0:
                ded = 0.0
            else:
                ded = prev_ded + tier.lower_bound_usd * (mmr - prev_mmr)
            upper = self.tiers[idx + 1].lower_bound_usd if idx + 1 < n else math.inf
            out.append((tier.lower_bound_usd, upper, int(tier.max_leverage), mmr, ded))
            prev_ded = ded
            prev_mmr = mmr
        return tuple(out)

    def lookup(self, notional_usd: float) -> Tuple[int, float, float]:
        """Return `(tier_max_leverage, mmr, deduction_usd)` for `notional_usd`."""
        ntl = max(0.0, float(notional_usd))
        schedule = self.tier_schedule()
        chosen = schedule[0]
        for row in schedule:
            lower, upper, _, _, _ = row
            if ntl >= lower and ntl < upper:
                chosen = row
                break
            if ntl >= lower:
                chosen = row
        _, _, max_lev, mmr, ded = chosen
        return max_lev, mmr, ded

    def maintenance_margin(self, notional_usd: float) -> float:
        """Exact continuous maintenance margin in USD for `notional_usd`."""
        ntl = max(0.0, float(notional_usd))
        _, mmr, ded = self.lookup(ntl)
        return max(0.0, ntl * mmr - ded)


# ── Exact Hyperliquid 1-Hour Funding ──────────────────────────────────────

@dataclass(frozen=True)
class FundingQuote:
    """Result of Hyperliquid's exact 1-hour funding rate equation."""

    premium_index: float
    hourly_rate: float
    rate_8h: float
    apr_simple: float
    apy_compounded: float
    capped: bool
    in_clamp_deadzone: bool


def annualize_hourly_funding(hourly_rate: float) -> Tuple[float, float]:
    """Return `(apr_simple, apy_compounded)` for an hourly funding fraction."""
    r = float(hourly_rate)
    if not math.isfinite(r):
        raise ValueError(f"hourly_rate must be finite (got {hourly_rate!r})")
    apr_simple = r * HOURS_PER_YEAR
    if r <= -1.0:
        apy_compounded = -1.0
    else:
        # Use log1p + expm1 for numerical stability on tiny hourly rates
        log_growth = HOURS_PER_YEAR * math.log1p(r)
        if log_growth > 700.0:
            apy_compounded = math.inf
        else:
            apy_compounded = math.expm1(log_growth)
    return apr_simple, apy_compounded


def normalize_funding_to_hourly(rate: float, interval_hours: float) -> float:
    """Normalize a periodic venue funding rate to per-1-hour equivalent."""
    iv = _check_positive_finite("interval_hours", interval_hours)
    r = float(rate)
    if not math.isfinite(r):
        raise ValueError(f"rate must be finite (got {rate!r})")
    return r / iv


def funding_payment_usd(*, side: str, position_size: float, oracle_px: float, hourly_rate: float) -> float:
    """Cash one hourly funding print pays the position (positive = received).

    Hyperliquid settles `position_size * oracle_px * hourly_rate`: the notional is taken at the spot oracle
    price, not at the mark. A positive rate moves cash from longs to shorts. A `carry` position is short the perp.
    """
    size = _check_non_negative_finite("position_size", position_size)
    oracle = _check_positive_finite("oracle_px", oracle_px)
    rate = float(hourly_rate)
    if not math.isfinite(rate):
        raise ValueError(f"hourly_rate must be finite (got {hourly_rate!r})")
    sign = -1 if str(side).strip().lower() == "carry" else _normalize_side(side)[1]
    return -float(sign) * size * oracle * rate


def oracle_ratio(oracle_px: Optional[float], ref_px: Optional[float]) -> float:
    """Oracle price over the price a notional was measured at; 1.0 when either is unknown."""
    if oracle_px is None or ref_px is None:
        return 1.0
    o, r = float(oracle_px), float(ref_px)
    return o / r if math.isfinite(o) and math.isfinite(r) and o > 0.0 and r > 0.0 else 1.0


def compute_hl_hourly_funding(
    premium_index: float,
    *,
    interest_rate_8h: float = HL_INTEREST_RATE_8H,
    clamp_band: float = HL_FUNDING_CLAMP_BAND,
    cap_hourly: float = HL_FUNDING_CAP_HOURLY,
) -> FundingQuote:
    """Compute exact 1-hour Hyperliquid funding rate from `premium_index`.

    Formula:
      F_hourly = clamp(
          (1 / 8) * (Premium_Index + clamp(I - Premium_Index, -0.0005, 0.0005)),
          -0.005, 0.005
      )
    where I = 0.0001 (0.01% per 8h -> 0.00125%/hr -> 10.95% simple APR / 11.57% APY).
    """
    p = float(premium_index)
    if not math.isfinite(p):
        raise ValueError(f"premium_index must be finite (got {premium_index!r})")
    band = _check_non_negative_finite("clamp_band", clamp_band)
    cap = _check_positive_finite("cap_hourly", cap_hourly)

    diff = interest_rate_8h - p
    in_deadzone = (-band <= diff <= band)
    clamped_diff = max(-band, min(band, diff))
    raw_hourly = (p + clamped_diff) / 8.0
    capped = abs(raw_hourly) > cap
    hourly = max(-cap, min(cap, raw_hourly))
    apr_simple, apy_compounded = annualize_hourly_funding(hourly)
    return FundingQuote(
        premium_index=p,
        hourly_rate=hourly,
        rate_8h=hourly * 8.0,
        apr_simple=apr_simple,
        apy_compounded=apy_compounded,
        capped=capped,
        in_clamp_deadzone=in_deadzone,
    )


# ── Real L2 Book VWAP Slippage & Stop-Fill Liquidity Gate ─────────────────

@dataclass(frozen=True)
class BookFillEstimate:
    """Exact VWAP fill simulation walking an L2 order book for a USD notional."""

    order_side: str                  # "buy" (walks asks) or "sell" (walks bids)
    notional_usd: float
    filled_usd: float
    filled_qty: float
    filled_frac: float
    fully_filled: bool
    best_bid: float
    best_ask: float
    mid_px: float
    spread_bps: float
    vwap_px: Optional[float]
    slippage_from_mid_bps: Optional[float]
    impact_beyond_touch_bps: Optional[float]
    visible_depth_usd: float
    levels_consumed: int


@dataclass(frozen=True)
class LiquidityAssessment:
    """Two-sided liquidity evaluation + standard $2k/$10k/$25k/$50k slippage ladder."""

    position_side: str
    staged_notional_usd: float
    entry_fill: BookFillEstimate
    exit_fill: BookFillEstimate
    round_trip_slippage_bps: Optional[float]
    spread_bps: float
    exit_depth_multiple: float
    illiquid_book: bool
    reasons: Tuple[str, ...]
    notional_ladder: Dict[float, Dict[str, Any]] = field(default_factory=dict)


def _clean_book_levels(
    levels: Sequence[Tuple[float, float]],
    *,
    descending: bool,
) -> List[Tuple[float, float]]:
    cleaned: List[Tuple[float, float]] = []
    for item in levels:
        if len(item) < 2:
            continue
        px = float(item[0])
        sz = float(item[1])
        if math.isfinite(px) and math.isfinite(sz) and px > 0.0 and sz > 0.0:
            cleaned.append((px, sz))
    cleaned.sort(key=lambda pair: pair[0], reverse=descending)
    return cleaned


def estimate_book_fill(
    bids: Sequence[Tuple[float, float]],
    asks: Sequence[Tuple[float, float]],
    order_side: str,
    notional_usd: float,
) -> BookFillEstimate:
    """Simulate crossing the L2 book for `notional_usd` and compute exact VWAP impact.

    `order_side="buy"` walks ascending `asks`.
    `order_side="sell"` walks descending `bids`.
    """
    side_norm = str(order_side or "").strip().lower()
    if side_norm not in ("buy", "sell"):
        raise ValueError(f"order_side must be 'buy' or 'sell' (got {order_side!r})")
    ntl = _check_positive_finite("notional_usd", notional_usd)

    clean_bids = _clean_book_levels(bids, descending=True)
    clean_asks = _clean_book_levels(asks, descending=False)
    if not clean_bids or not clean_asks:
        return BookFillEstimate(
            order_side=side_norm,
            notional_usd=ntl,
            filled_usd=0.0,
            filled_qty=0.0,
            filled_frac=0.0,
            fully_filled=False,
            best_bid=clean_bids[0][0] if clean_bids else 0.0,
            best_ask=clean_asks[0][0] if clean_asks else 0.0,
            mid_px=0.0,
            spread_bps=math.inf,
            vwap_px=None,
            slippage_from_mid_bps=None,
            impact_beyond_touch_bps=None,
            visible_depth_usd=0.0,
            levels_consumed=0,
        )

    best_bid = clean_bids[0][0]
    best_ask = clean_asks[0][0]
    if best_ask < best_bid:
        # Crossed/corrupted book — refuse to fabricate prices
        return BookFillEstimate(
            order_side=side_norm,
            notional_usd=ntl,
            filled_usd=0.0,
            filled_qty=0.0,
            filled_frac=0.0,
            fully_filled=False,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_px=0.0,
            spread_bps=math.inf,
            vwap_px=None,
            slippage_from_mid_bps=None,
            impact_beyond_touch_bps=None,
            visible_depth_usd=0.0,
            levels_consumed=0,
        )

    mid = 0.5 * (best_bid + best_ask)
    spread_bps = ((best_ask - best_bid) / mid) * 10_000.0
    book_side = clean_asks if side_norm == "buy" else clean_bids
    touch_px = best_ask if side_norm == "buy" else best_bid

    visible_depth_usd = sum(px * sz for px, sz in book_side)
    remaining = ntl
    filled_usd = 0.0
    filled_qty = 0.0
    levels_consumed = 0

    for px, sz in book_side:
        if remaining <= 1e-12:
            break
        lvl_usd = px * sz
        levels_consumed += 1
        if remaining <= lvl_usd:
            take_usd = remaining
            take_qty = take_usd / px
            filled_usd += take_usd
            filled_qty += take_qty
            remaining = 0.0
            break
        filled_usd += lvl_usd
        filled_qty += sz
        remaining -= lvl_usd

    fully_filled = remaining <= 1e-9
    filled_frac = min(1.0, filled_usd / ntl)
    if filled_qty <= 0.0:
        return BookFillEstimate(
            order_side=side_norm,
            notional_usd=ntl,
            filled_usd=0.0,
            filled_qty=0.0,
            filled_frac=0.0,
            fully_filled=False,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_px=mid,
            spread_bps=spread_bps,
            vwap_px=None,
            slippage_from_mid_bps=None,
            impact_beyond_touch_bps=None,
            visible_depth_usd=visible_depth_usd,
            levels_consumed=levels_consumed,
        )

    vwap = filled_usd / filled_qty
    if side_norm == "buy":
        slip_mid_bps = max(0.0, ((vwap - mid) / mid) * 10_000.0)
        impact_touch_bps = max(0.0, ((vwap - touch_px) / touch_px) * 10_000.0)
    else:
        slip_mid_bps = max(0.0, ((mid - vwap) / mid) * 10_000.0)
        impact_touch_bps = max(0.0, ((touch_px - vwap) / touch_px) * 10_000.0)

    return BookFillEstimate(
        order_side=side_norm,
        notional_usd=ntl,
        filled_usd=filled_usd,
        filled_qty=filled_qty,
        filled_frac=filled_frac,
        fully_filled=fully_filled,
        best_bid=best_bid,
        best_ask=best_ask,
        mid_px=mid,
        spread_bps=spread_bps,
        vwap_px=vwap,
        slippage_from_mid_bps=slip_mid_bps,
        impact_beyond_touch_bps=impact_touch_bps,
        visible_depth_usd=visible_depth_usd,
        levels_consumed=levels_consumed,
    )


def assess_l2_liquidity(
    bids: Sequence[Tuple[float, float]],
    asks: Sequence[Tuple[float, float]],
    position_side: str,
    staged_notional_usd: float,
    *,
    notional_ladder: Sequence[float] = STANDARD_SLIPPAGE_NOTIONALS,
    stop_depth_multiple: float = 3.0,
    max_spread_bps: float = 30.0,
    max_one_way_slippage_bps: float = 50.0,
) -> LiquidityAssessment:
    """Evaluate two-sided L2 execution quality & stop-fillability for a perp position.

    Flags `illiquid_book=True` if book is empty/crossed, cannot fully fill either
    leg, lacks `stop_depth_multiple`x visible exit-side depth for stop-loss fills,
    has spread > `max_spread_bps`, or one-way slippage > `max_one_way_slippage_bps`.
    """
    pos_side, _ = _normalize_side(position_side)
    staged = _check_positive_finite("staged_notional_usd", staged_notional_usd)
    depth_mult_req = _check_positive_finite("stop_depth_multiple", stop_depth_multiple)

    entry_order = "buy" if pos_side == "long" else "sell"
    exit_order = "sell" if pos_side == "long" else "buy"

    entry_fill = estimate_book_fill(bids, asks, entry_order, staged)
    exit_fill = estimate_book_fill(bids, asks, exit_order, staged)

    reasons: List[str] = []
    if entry_fill.mid_px <= 0.0 or exit_fill.mid_px <= 0.0:
        reasons.append("EMPTY_OR_CROSSED_BOOK")
    else:
        if not entry_fill.fully_filled or not exit_fill.fully_filled:
            reasons.append("PARTIAL_BOOK_FILL")
        exit_depth_mult = exit_fill.visible_depth_usd / staged
        if exit_depth_mult < depth_mult_req:
            reasons.append(
                f"INSUFFICIENT_EXIT_DEPTH ({exit_depth_mult:.2f}x < {depth_mult_req:.1f}x required)"
            )
        if entry_fill.spread_bps > max_spread_bps:
            reasons.append(
                f"WIDE_SPREAD ({entry_fill.spread_bps:.1f} bps > {max_spread_bps:.1f} bps)"
            )
        e_slip = entry_fill.slippage_from_mid_bps
        x_slip = exit_fill.slippage_from_mid_bps
        if (e_slip is not None and e_slip > max_one_way_slippage_bps) or (
            x_slip is not None and x_slip > max_one_way_slippage_bps
        ):
            worst = max(e_slip or 0.0, x_slip or 0.0)
            reasons.append(
                f"HIGH_SLIPPAGE ({worst:.1f} bps > {max_one_way_slippage_bps:.1f} bps)"
            )

    exit_depth_multiple = (exit_fill.visible_depth_usd / staged) if staged > 0.0 else 0.0
    if (
        entry_fill.fully_filled
        and exit_fill.fully_filled
        and entry_fill.slippage_from_mid_bps is not None
        and exit_fill.slippage_from_mid_bps is not None
    ):
        rt_slip: Optional[float] = (
            entry_fill.slippage_from_mid_bps + exit_fill.slippage_from_mid_bps
        )
    else:
        rt_slip = None

    ladder_out: Dict[float, Dict[str, Any]] = {}
    for bucket in notional_ladder:
        b = float(bucket)
        if b <= 0.0:
            continue
        ef = estimate_book_fill(bids, asks, entry_order, b)
        xf = estimate_book_fill(bids, asks, exit_order, b)
        rt_b = (
            (ef.slippage_from_mid_bps + xf.slippage_from_mid_bps)
            if (
                ef.fully_filled
                and xf.fully_filled
                and ef.slippage_from_mid_bps is not None
                and xf.slippage_from_mid_bps is not None
            )
            else None
        )
        ladder_out[b] = {
            "entry_slippage_bps": ef.slippage_from_mid_bps,
            "exit_slippage_bps": xf.slippage_from_mid_bps,
            "round_trip_slippage_bps": rt_b,
            "fully_filled": ef.fully_filled and xf.fully_filled,
            "exit_depth_multiple": xf.visible_depth_usd / b,
        }

    return LiquidityAssessment(
        position_side=pos_side,
        staged_notional_usd=staged,
        entry_fill=entry_fill,
        exit_fill=exit_fill,
        round_trip_slippage_bps=rt_slip,
        spread_bps=entry_fill.spread_bps,
        exit_depth_multiple=exit_depth_multiple,
        illiquid_book=len(reasons) > 0,
        reasons=tuple(reasons),
        notional_ladder=ladder_out,
    )


# ── Exact Tiered Isolated Liquidation Price & Asymmetric Max Safe Leverage ─

@dataclass(frozen=True)
class LiquidationEstimate:
    """Exact isolated-margin liquidation breakdown under Hyperliquid tiered MMR."""

    side: str
    entry_px: float
    leverage: float
    notional_usd: float
    qty: float
    isolated_margin_usd: float
    tier_max_leverage: int
    mmr_at_liq: float
    maintenance_deduction_usd: float
    protocol_liq_px: float          # Exact HL trigger (taker_close_fee = 0)
    liq_px: float                   # Conservative trigger incl. taker_close_fee
    protocol_liq_dist_frac: float
    liq_dist_frac: float
    is_unliquidatable: bool
    immediately_liquidatable: bool


def _solve_tiered_liq(
    entry_px: float,
    side_sign: int,
    qty: float,
    margin_usd: float,
    table: MarginTable,
    close_fee: float,
) -> Tuple[float, float, float, bool, bool]:
    """Solve `M + s*q*(P - P0) = q*P*(MMR(q*P) + close_fee) - D(q*P)` exactly.

    Returns `(liq_px, mmr_at_liq, ded_at_liq, is_unliquidatable, immediately_liquidatable)`.
    """
    notional_0 = qty * entry_px
    _, mmr_0, ded_0 = table.lookup(notional_0)
    req_0 = notional_0 * (mmr_0 + close_fee) - ded_0
    if margin_usd <= req_0 + 1e-12:
        return entry_px, mmr_0, ded_0, False, True

    # For a long, equity at P=0 is M - N0 and required MM at P=0 is 0.
    # If M >= N0 (e.g. leverage <= 1x), liquidation is impossible (P_liq = 0).
    if side_sign == 1 and margin_usd >= notional_0 - 1e-12:
        _, mmr_low, ded_low = table.lookup(0.0)
        return 0.0, mmr_low, ded_low, True, False

    schedule = table.tier_schedule()
    best_px: Optional[float] = None
    best_mmr = mmr_0
    best_ded = ded_0

    for lower, upper, _, mmr_k, ded_k in schedule:
        eff_rate = mmr_k + close_fee
        denom = qty * (1.0 - side_sign * eff_rate)
        if denom <= 0.0:
            continue
        px_k = (notional_0 - side_sign * (margin_usd + ded_k)) / denom
        if px_k < 0.0:
            continue
        ntl_k = qty * px_k
        tol = max(1e-6, 1e-9 * max(notional_0, ntl_k, 1.0))
        if ntl_k >= lower - tol and (math.isinf(upper) or ntl_k <= upper + tol):
            # Sanity check direction: long liq must be <= entry, short liq >= entry
            if (side_sign == 1 and px_k <= entry_px + tol) or (
                side_sign == -1 and px_k >= entry_px - tol
            ):
                best_px = max(0.0, px_k)
                best_mmr = mmr_k
                best_ded = ded_k
                break

    if best_px is None:
        # Numerical boundary fallback via bisection on strictly monotonic surplus g(P)
        def _surplus(price: float) -> float:
            ntl = qty * price
            _, m_r, d_r = table.lookup(ntl)
            eq = margin_usd + side_sign * qty * (price - entry_px)
            req = ntl * (m_r + close_fee) - d_r
            return eq - req

        if side_sign == 1:
            lo, hi = 0.0, entry_px
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if _surplus(mid) > 0.0:
                    hi = mid
                else:
                    lo = mid
            best_px = 0.5 * (lo + hi)
        else:
            lo = entry_px
            hi = entry_px * 2.0
            while _surplus(hi) > 0.0 and hi < entry_px * 1e9:
                hi *= 2.0
            for _ in range(100):
                mid = 0.5 * (lo + hi)
                if _surplus(mid) > 0.0:
                    lo = mid
                else:
                    hi = mid
            best_px = 0.5 * (lo + hi)
        _, best_mmr, best_ded = table.lookup(qty * best_px)

    return best_px, best_mmr, best_ded, False, False


def isolated_liquidation_price(
    entry_px: float,
    side: str,
    leverage: float,
    *,
    notional_usd: float = 10_000.0,
    margin_table: Optional[MarginTable] = None,
    max_leverage: int = 20,
    taker_close_fee: float = HL_PERP_TIER0_TAKER,
    extra_margin_usd: float = 0.0,
) -> LiquidationEstimate:
    """Compute exact Hyperliquid isolated-margin liquidation price.

    Evaluates BOTH:
      - `protocol_liq_px`: Hyperliquid's exact protocol trigger (`taker_close_fee=0`)
      - `liq_px`: conservative liquidation price including `taker_close_fee`

    Accounts for multi-tier `MarginTable` maintenance deductions and the true
    long/short asymmetry (`1 - m` vs `1 + m` denominator).
    """
    canon_side, s = _normalize_side(side)
    p0 = _check_positive_finite("entry_px", entry_px)
    lev = _check_positive_finite("leverage", leverage)
    ntl = _check_positive_finite("notional_usd", notional_usd)
    close_fee = _check_non_negative_finite("taker_close_fee", taker_close_fee)
    extra = float(extra_margin_usd)
    if not math.isfinite(extra):
        raise ValueError(f"extra_margin_usd must be finite (got {extra_margin_usd!r})")

    table = margin_table if margin_table is not None else MarginTable.from_max_leverage(max_leverage)
    tier_max_lev, _, _ = table.lookup(ntl)

    qty = ntl / p0
    isolated_margin = (ntl / lev) + extra

    proto_px, _, _, _, _ = _solve_tiered_liq(p0, s, qty, isolated_margin, table, 0.0)
    cons_px, mmr_liq, ded_liq, unliq, immed = _solve_tiered_liq(
        p0, s, qty, isolated_margin, table, close_fee
    )

    if s == 1:
        proto_dist = max(0.0, (p0 - proto_px) / p0)
        cons_dist = max(0.0, (p0 - cons_px) / p0)
    else:
        proto_dist = max(0.0, (proto_px - p0) / p0)
        cons_dist = max(0.0, (cons_px - p0) / p0)

    return LiquidationEstimate(
        side=canon_side,
        entry_px=p0,
        leverage=lev,
        notional_usd=ntl,
        qty=qty,
        isolated_margin_usd=isolated_margin,
        tier_max_leverage=tier_max_lev,
        mmr_at_liq=mmr_liq,
        maintenance_deduction_usd=ded_liq,
        protocol_liq_px=proto_px,
        liq_px=cons_px,
        protocol_liq_dist_frac=proto_dist,
        liq_dist_frac=cons_dist,
        is_unliquidatable=unliq,
        immediately_liquidatable=immed,
    )


def max_safe_leverage(
    stop_dist_frac: float,
    side: str,
    *,
    liq_buffer: float = 3.0,
    notional_usd: float = 10_000.0,
    margin_table: Optional[MarginTable] = None,
    max_leverage: int = 20,
    taker_close_fee: float = HL_PERP_TIER0_TAKER,
    user_leverage_cap: Optional[float] = None,
) -> float:
    """Compute exact asymmetric maximum safe leverage enforcing `liq_dist >= liq_buffer * stop_dist`.

    Exact closed-form inversion of the tiered isolated liquidation equation:
      1 / L_safe = m_req + D_req * (1 - s * m_req) - D_k(N_req) / N_0
    where:
      - D_req = liq_buffer * stop_dist_frac
      - N_req = max(0, N_0 * (1 - s * D_req))
      - m_req = MMR(N_req) + taker_close_fee
      - s = +1 (long) or -1 (short)

    Notice: for equal `stop_dist_frac`, `max_safe_leverage(short) < max_safe_leverage(long)`
    because shorts face rising notional & maintenance margin on adverse moves.
    Returns a value `< 1.0` if the stop is too wide to satisfy `liq_buffer` even at 1x.
    """
    _, s = _normalize_side(side)
    stop_d = _check_positive_finite("stop_dist_frac", stop_dist_frac)
    buf = _check_positive_finite("liq_buffer", liq_buffer)
    ntl = _check_positive_finite("notional_usd", notional_usd)
    close_fee = _check_non_negative_finite("taker_close_fee", taker_close_fee)

    table = margin_table if margin_table is not None else MarginTable.from_max_leverage(max_leverage)
    tier_max_entry, _, _ = table.lookup(ntl)

    d_req = buf * stop_d
    # For a long, 1.0x isolated margin has P_liq = 0 (unliquidatable at entry),
    # while any L > 1.0 has P_liq > 0 (liq_dist < 1.0). Thus when d_req >= 1.0
    # and stop_d < 1.0, the continuous maximum safe leverage is exactly 1.0x.
    if s == 1 and d_req >= 1.0:
        safe = 1.0 if stop_d < 1.0 else 0.0
    else:
        ntl_req = max(0.0, ntl * (1.0 - s * d_req))
        _, mmr_req, ded_req = table.lookup(ntl_req)
        m_req = mmr_req + close_fee

        inv_lev = m_req + d_req * (1.0 - s * m_req) - (ded_req / ntl)
        if inv_lev <= 0.0:
            safe = float(tier_max_entry)
        else:
            safe = 1.0 / inv_lev

    cap = float(tier_max_entry)
    if user_leverage_cap is not None and math.isfinite(float(user_leverage_cap)):
        cap = min(cap, max(1.0, float(user_leverage_cap)))
    return min(safe, cap)


# ── Realized Volatility Helper (24/7 Crypto) ──────────────────────────────

def realized_vol_annualized(
    closes: Sequence[float],
    *,
    window: int = 20,
    periods_per_year: float = DAYS_PER_YEAR,
) -> Optional[float]:
    """Annualized log-return realized volatility (sample std * sqrt(periods_per_year)).

    Defaults to `window=20` daily bars and `sqrt(365)` for 24/7 crypto markets.
    Returns None if fewer than `max(5, window)` valid return observations exist.
    """
    vals = [float(c) for c in closes if c is not None and math.isfinite(float(c)) and float(c) > 0.0]
    if len(vals) < max(6, window + 1):
        return None
    tail = vals[-(window + 1):]
    log_rets = [math.log(tail[i] / tail[i - 1]) for i in range(1, len(tail))]
    n = len(log_rets)
    if n < 2:
        return None
    mean_r = sum(log_rets) / float(n)
    var = sum((r - mean_r) ** 2 for r in log_rets) / float(n - 1)
    if var < 0.0:
        return None
    return math.sqrt(var) * math.sqrt(periods_per_year)


# ── Volatility-Targeted ATR Position Sizing & Hard Risk Gates ─────────────

@dataclass(frozen=True)
class PositionSizingPlan:
    """Complete risk-sized, liquidation-checked Hyperliquid isolated perp ticket plan."""

    side: str
    entry_px: float
    stop_px: float
    stop_dist_frac: float
    stop_friction_frac: float
    effective_stop_loss_frac: float
    bankroll_usd: float
    risk_budget_usd: float
    effective_risk_budget_usd: float
    risk_notional_usd: float
    vol_notional_usd: Optional[float]
    rv_annual: Optional[float]
    target_annual_vol: float
    notional_usd: float
    qty: float
    account_effective_leverage: float
    requested_leverage: Optional[float]
    active_leverage: float
    suggested_leverage: float
    max_safe_leverage: float
    asset_max_leverage: int
    isolated_margin_usd: float
    liq_estimate: LiquidationEstimate
    stop_to_liq_ratio: float
    liq_buffer_required: float
    liq_trap: bool
    gates: Tuple[str, ...]
    safe_to_stage: bool
    warnings: Tuple[str, ...]


def size_perp_position(
    *,
    side: str,
    entry_px: float,
    bankroll_usd: float,
    stop_px: Optional[float] = None,
    atr_value: Optional[float] = None,
    atr_mult: float = 2.0,
    rv_annual: Optional[float] = None,
    risk_per_trade_pct: float = 2.0,
    target_annual_vol: float = 0.40,
    requested_leverage: Optional[float] = None,
    default_isolated_leverage: float = 3.0,
    margin_table: Optional[MarginTable] = None,
    asset_max_leverage: int = 20,
    user_leverage_cap: float = 10.0,
    liq_buffer: float = 3.0,
    fee_schedule: Optional[FeeSchedule] = None,
    order_mode: str = "maker_alo",
    liquidity: Optional[LiquidityAssessment] = None,
    open_portfolio_risk_usd: float = 0.0,
    max_portfolio_heat_pct: float = 10.0,
    daily_pnl_usd: float = 0.0,
    daily_loss_limit_pct: float = 6.0,
    rv_floor: float = 0.15,
    max_vol_leverage: float = 3.0,
) -> PositionSizingPlan:
    """Size an isolated perp position via fixed-risk ATR stop + volatility targeting.

    Enforces ALL hard Option B guardrails:
      1. Exact tiered isolated liquidation safety (`liq_dist >= liq_buffer * stop_dist`)
         with red `LIQ_TRAP` gate if `requested_leverage` exceeds `max_safe_leverage`
         or if the stop is so wide that even 1x fails the safety buffer.
      2. Smooth `1.0x–2.0x` sizing on high-vol alts (no artificial 2x floor).
      3. Stop execution friction (entry fee + taker stop close fee + L2 exit slippage)
         folded into `effective_stop_loss_frac` so realized stop risk respects budget.
      4. Portfolio heat cap, UTC daily loss circuit breaker, L2 `ILLIQUID_BOOK` gate,
         and Hyperliquid `$10` minimum notional check.
    """
    canon_side, s = _normalize_side(side)
    p0 = _check_positive_finite("entry_px", entry_px)
    bankroll = _check_positive_finite("bankroll_usd", bankroll_usd)
    risk_pct = _check_positive_finite("risk_per_trade_pct", risk_per_trade_pct)
    target_vol = _check_positive_finite("target_annual_vol", target_annual_vol)
    buf = _check_positive_finite("liq_buffer", liq_buffer)
    fees = fee_schedule if fee_schedule is not None else FeeSchedule()

    # Resolve stop price (either explicit or calibrated ATR multiple)
    if stop_px is not None:
        spx = _check_positive_finite("stop_px", stop_px)
    elif atr_value is not None:
        atr = _check_positive_finite("atr_value", atr_value)
        mult = _check_positive_finite("atr_mult", atr_mult)
        spx = p0 - s * mult * atr
        if spx <= 0.0:
            raise ValueError(
                f"ATR stop ({atr_mult} * {atr}) produces non-positive stop price {spx:.4f} for entry {p0:.4f}"
            )
    else:
        raise ValueError("Provide either `stop_px` or `atr_value` to size a position.")

    if s == 1 and spx >= p0:
        raise ValueError(f"Long stop_px ({spx}) must be strictly below entry_px ({p0}).")
    if s == -1 and spx <= p0:
        raise ValueError(f"Short stop_px ({spx}) must be strictly above entry_px ({p0}).")

    stop_dist_frac = abs(p0 - spx) / p0
    if s == 1 and stop_dist_frac >= 1.0:
        raise ValueError("Stop distance cannot reach or exceed 100% on a long position.")

    # Realistic stop-loss friction: entry leg + taker stop trigger + L2 slippage
    mode_norm = _normalize_order_mode(order_mode)
    is_taker_entry = mode_norm == "taker"
    entry_fee = fees.effective_perp_taker if is_taker_entry else fees.effective_perp_maker
    exit_stop_fee = fees.effective_perp_taker  # Stop-loss triggers are market/taker orders
    entry_slip_frac = 0.0
    exit_slip_frac = 0.0
    if liquidity is not None:
        if is_taker_entry and liquidity.entry_fill.slippage_from_mid_bps is not None:
            entry_slip_frac = liquidity.entry_fill.slippage_from_mid_bps / 10_000.0
        if liquidity.exit_fill.slippage_from_mid_bps is not None:
            exit_slip_frac = liquidity.exit_fill.slippage_from_mid_bps / 10_000.0
    stop_friction_frac = entry_fee + exit_stop_fee + entry_slip_frac + exit_slip_frac
    effective_stop_loss_frac = stop_dist_frac + stop_friction_frac

    gates: List[str] = []
    warnings: List[str] = []

    # Daily loss limit circuit breaker
    daily_limit_usd = -abs(bankroll * (daily_loss_limit_pct / 100.0))
    if daily_pnl_usd <= daily_limit_usd:
        gates.append("DAILY_LOSS_LIMIT")

    # Portfolio heat budget
    max_heat_usd = bankroll * (max_portfolio_heat_pct / 100.0)
    remaining_heat_usd = max(0.0, max_heat_usd - max(0.0, float(open_portfolio_risk_usd)))
    risk_budget_usd = bankroll * (risk_pct / 100.0)
    if remaining_heat_usd <= 1e-9:
        gates.append("PORTFOLIO_HEAT")
        effective_risk_budget_usd = 0.0
    else:
        effective_risk_budget_usd = min(risk_budget_usd, remaining_heat_usd)
        if effective_risk_budget_usd < risk_budget_usd - 1e-6:
            warnings.append(
                f"Risk trimmed from ${risk_budget_usd:,.2f} to ${effective_risk_budget_usd:,.2f} by portfolio heat cap"
            )

    risk_notional_usd = (
        effective_risk_budget_usd / effective_stop_loss_frac
        if effective_risk_budget_usd > 0.0
        else 0.0
    )

    # Volatility targeting leg (target_vol / rv_20)
    vol_notional_usd: Optional[float] = None
    rv_clean: Optional[float] = None
    if rv_annual is not None:
        rv_val = _check_non_negative_finite("rv_annual", rv_annual)
        rv_clean = rv_val
        vol_scale = min(max_vol_leverage, target_vol / max(rv_clean, rv_floor))
        vol_notional_usd = bankroll * vol_scale

    raw_notional = (
        min(risk_notional_usd, vol_notional_usd)
        if vol_notional_usd is not None
        else risk_notional_usd
    )

    user_cap = max(1.0, _check_positive_finite("user_leverage_cap", user_leverage_cap))
    table = (
        margin_table
        if margin_table is not None
        else MarginTable.from_max_leverage(asset_max_leverage)
    )

    # Floor helper so suggested leverage NEVER rounds upward past safety/policy caps
    def _floor_2dp(val: float) -> float:
        return math.floor(val * 100.0) / 100.0

    # Converge notional and tier-aware liquidation-safe leverage cleanly (handles multi-tier drops)
    notional_usd = raw_notional
    notional_capped_warned = False
    liq_max_safe = 0.0
    tier_max_lev = asset_max_leverage
    for _ in range(4):
        eval_notional = max(notional_usd, HL_MIN_NOTIONAL_USD)
        liq_max_safe = max_safe_leverage(
            stop_dist_frac,
            canon_side,
            liq_buffer=buf,
            notional_usd=eval_notional,
            margin_table=table,
            max_leverage=asset_max_leverage,
            taker_close_fee=fees.effective_perp_taker,
            user_leverage_cap=None,
        )
        tier_max_lev, _, _ = table.lookup(eval_notional)
        policy_safe = min(liq_max_safe, user_cap)
        if policy_safe >= 1.0:
            cap_floored = max(1.0, _floor_2dp(policy_safe))
            max_bankroll_notional = bankroll * cap_floored
            next_notional = min(notional_usd, max_bankroll_notional)
            if next_notional < raw_notional - 1e-6 and not notional_capped_warned:
                warnings.append(
                    f"Notional capped at ${max_bankroll_notional:,.2f} to stay within {cap_floored:.2f}x leverage cap"
                )
                notional_capped_warned = True
        else:
            # Even 1x violates stop-to-liq buffer — preserve diagnostic notional <= bankroll
            next_notional = min(notional_usd, bankroll)
        if abs(next_notional - notional_usd) <= 1e-6:
            notional_usd = next_notional
            break
        notional_usd = next_notional

    # Final exact tier lookup at converged notional_usd
    final_eval_notional = max(notional_usd, HL_MIN_NOTIONAL_USD)
    liq_max_safe = max_safe_leverage(
        stop_dist_frac,
        canon_side,
        liq_buffer=buf,
        notional_usd=final_eval_notional,
        margin_table=table,
        max_leverage=asset_max_leverage,
        taker_close_fee=fees.effective_perp_taker,
        user_leverage_cap=None,
    )
    tier_max_lev, _, _ = table.lookup(final_eval_notional)
    policy_safe = min(liq_max_safe, user_cap)

    if policy_safe >= 1.0:
        safe_floored = max(1.0, _floor_2dp(policy_safe))
        min_req_lev = max(1.0, notional_usd / bankroll) if notional_usd > 0.0 else 1.0
        target_iso = max(min_req_lev, min(float(default_isolated_leverage), safe_floored))
        suggested_lev = min(target_iso, safe_floored)
    else:
        suggested_lev = _floor_2dp(max(0.0, policy_safe))

    if requested_leverage is not None:
        active_lev = _check_positive_finite("requested_leverage", requested_leverage)
    else:
        active_lev = max(1.0, suggested_lev)

    liq_est = isolated_liquidation_price(
        p0,
        canon_side,
        active_lev,
        notional_usd=final_eval_notional,
        margin_table=table,
        max_leverage=asset_max_leverage,
        taker_close_fee=fees.effective_perp_taker,
    )

    stop_to_liq_ratio = (
        liq_est.liq_dist_frac / stop_dist_frac if stop_dist_frac > 0.0 else 0.0
    )

    if liq_est.is_unliquidatable and buf * stop_dist_frac >= 1.0:
        warnings.append(
            "1x isolated long is unliquidatable at entry (liq=$0), but ongoing positive funding "
            "can erode isolated margin over extended holds."
        )

    liq_trap = (
        not liq_est.is_unliquidatable
        and (
            liq_max_safe < 1.0
            or active_lev > liq_max_safe + 1e-9
            or stop_to_liq_ratio < buf - 1e-9
            or liq_est.immediately_liquidatable
        )
    )
    if liq_trap:
        gates.append("LIQ_TRAP")
    if active_lev < 1.0 - 1e-9:
        gates.append("LEVERAGE_BELOW_1X")
    if active_lev > float(tier_max_lev) + 1e-9:
        gates.append("EXCEEDS_VENUE_MAX_LEVERAGE")
    if active_lev > user_cap + 1e-9:
        gates.append("EXCEEDS_USER_LEVERAGE_CAP")
    if notional_usd < HL_MIN_NOTIONAL_USD:
        gates.append("BELOW_MIN_NOTIONAL")
    if liquidity is not None:
        if liquidity.illiquid_book:
            gates.append("ILLIQUID_BOOK")
        if notional_usd > 1.5 * liquidity.staged_notional_usd:
            warnings.append(
                f"Computed notional (${notional_usd:,.0f}) exceeds L2 liquidity snapshot bucket "
                f"(${liquidity.staged_notional_usd:,.0f}); re-check L2 book impact at staged size."
            )

    isolated_margin_usd = (notional_usd / active_lev) if (notional_usd > 0.0 and active_lev > 0.0) else 0.0
    if isolated_margin_usd > bankroll + 1e-6:
        gates.append("INSUFFICIENT_BANKROLL_MARGIN")

    qty = notional_usd / p0 if notional_usd > 0.0 else 0.0
    acct_eff_lev = notional_usd / bankroll if bankroll > 0.0 else 0.0

    return PositionSizingPlan(
        side=canon_side,
        entry_px=p0,
        stop_px=spx,
        stop_dist_frac=stop_dist_frac,
        stop_friction_frac=stop_friction_frac,
        effective_stop_loss_frac=effective_stop_loss_frac,
        bankroll_usd=bankroll,
        risk_budget_usd=risk_budget_usd,
        effective_risk_budget_usd=effective_risk_budget_usd,
        risk_notional_usd=risk_notional_usd,
        vol_notional_usd=vol_notional_usd,
        rv_annual=rv_clean,
        target_annual_vol=target_vol,
        notional_usd=notional_usd,
        qty=qty,
        account_effective_leverage=acct_eff_lev,
        requested_leverage=requested_leverage,
        active_leverage=active_lev,
        suggested_leverage=suggested_lev,
        max_safe_leverage=liq_max_safe,
        asset_max_leverage=tier_max_lev,
        isolated_margin_usd=isolated_margin_usd,
        liq_estimate=liq_est,
        stop_to_liq_ratio=stop_to_liq_ratio,
        liq_buffer_required=buf,
        liq_trap=liq_trap,
        gates=tuple(gates),
        safe_to_stage=len(gates) == 0,
        warnings=tuple(warnings),
    )


# ── True Net Expected Profit (Maker ALO vs Taker Crossing) ────────────────

@dataclass(frozen=True)
class NetEVBreakdown:
    """Exact Net Expected Profit breakdown net of fees, L2 slippage, and signed funding."""

    side: str
    notional_usd: float
    hold_hours: float
    expected_move_frac: float
    expected_move_usd: float
    hourly_funding_rate: float
    funding_cost_frac: float          # Positive = trader pays; negative = trader earns
    funding_cost_usd: float
    maker_fees_usd: float
    maker_slippage_usd: float
    maker_net_ev_usd: float
    maker_net_ev_bps: float
    maker_entry_taker_stop_cost_usd: float
    taker_fees_usd: float
    taker_slippage_usd: float
    taker_net_ev_usd: float
    taker_net_ev_bps: float
    maker_savings_usd: float
    positive_ev_maker: bool
    positive_ev_taker: bool
    stop_exit_prob: float = 0.0       # Share of exits assumed to be taker stop-outs on the maker path


def compute_net_ev(
    *,
    side: str,
    notional_usd: float,
    expected_move_frac: float,
    hold_hours: float,
    hourly_funding_rate: float,
    entry_slippage_bps: float = 0.0,
    exit_slippage_bps: float = 0.0,
    fee_schedule: Optional[FeeSchedule] = None,
    stop_exit_prob: float = 0.0,
    entry_px: Optional[float] = None,
    oracle_px: Optional[float] = None,
) -> NetEVBreakdown:
    """Compute exact Net EV for both Maker ALO and Taker Crossing execution paths.

    Formula:
      Net EV = Expected Move - Round-Trip Fees - L2 Slippage(notional) - Projected Funding(hold_hours)

    Sign conventions:
      - `expected_move_frac`: signed expected return in the favorable direction of `side`
        (e.g. `+0.02` means +2% favorable price move for a long OR -2% favorable drop for a short).
      - `funding_cost_frac = side_sign * hourly_funding_rate * hold_hours`
      - Long with positive funding -> positive cost (reduces Net EV)
      - Long with negative funding -> negative cost (increases Net EV, "paid to be long")
      - Short with positive funding -> negative cost (increases Net EV, carry tailwind)
      - Short with negative funding -> positive cost (reduces Net EV)
      - Funding settles on the oracle price, so pass `entry_px` and `oracle_px` when both are known.
    """
    canon_side, s = _normalize_side(side)
    ntl = _check_positive_finite("notional_usd", notional_usd)
    hrs = _check_non_negative_finite("hold_hours", hold_hours)
    exp_move = float(expected_move_frac)
    if not math.isfinite(exp_move):
        raise ValueError(f"expected_move_frac must be finite (got {expected_move_frac!r})")
    f_hr = float(hourly_funding_rate)
    if not math.isfinite(f_hr):
        raise ValueError(f"hourly_funding_rate must be finite (got {hourly_funding_rate!r})")
    e_slip = _check_non_negative_finite("entry_slippage_bps", entry_slippage_bps) / 10_000.0
    x_slip = _check_non_negative_finite("exit_slippage_bps", exit_slippage_bps) / 10_000.0

    fees = fee_schedule if fee_schedule is not None else FeeSchedule()

    expected_move_usd = ntl * exp_move
    funding_cost_frac = float(s) * f_hr * hrs * oracle_ratio(oracle_px, entry_px)
    funding_cost_usd = ntl * funding_cost_frac

    # Path 1: Maker ALO entry; the stopped share of exits crosses the book as a taker order,
    # the rest exits passively. A resting limit cannot close a position that is running away.
    p_stop = max(0.0, min(1.0, float(stop_exit_prob)))
    maker_fees_usd = ntl * (
        fees.effective_perp_maker
        + (1.0 - p_stop) * fees.effective_perp_maker
        + p_stop * fees.effective_perp_taker
    )
    maker_slippage_usd = ntl * p_stop * x_slip
    maker_net_ev_usd = expected_move_usd - maker_fees_usd - maker_slippage_usd - funding_cost_usd
    maker_net_ev_bps = (maker_net_ev_usd / ntl) * 10_000.0

    # Realistic stop-out friction when entering Maker ALO but exiting via Taker stop
    maker_entry_taker_stop_cost_usd = ntl * (
        fees.effective_perp_maker + fees.effective_perp_taker + x_slip
    )

    # Path 2: Taker entry + Taker exit (crossing both sides of the L2 book)
    taker_fees_usd = ntl * fees.perp_round_trip("taker")
    taker_slippage_usd = ntl * (e_slip + x_slip)
    taker_net_ev_usd = expected_move_usd - taker_fees_usd - taker_slippage_usd - funding_cost_usd
    taker_net_ev_bps = (taker_net_ev_usd / ntl) * 10_000.0

    maker_savings_usd = (taker_fees_usd + taker_slippage_usd) - (maker_fees_usd + maker_slippage_usd)

    return NetEVBreakdown(
        side=canon_side,
        notional_usd=ntl,
        hold_hours=hrs,
        expected_move_frac=exp_move,
        expected_move_usd=expected_move_usd,
        hourly_funding_rate=f_hr,
        funding_cost_frac=funding_cost_frac,
        funding_cost_usd=funding_cost_usd,
        maker_fees_usd=maker_fees_usd,
        maker_slippage_usd=maker_slippage_usd,
        maker_net_ev_usd=maker_net_ev_usd,
        maker_net_ev_bps=maker_net_ev_bps,
        maker_entry_taker_stop_cost_usd=maker_entry_taker_stop_cost_usd,
        taker_fees_usd=taker_fees_usd,
        taker_slippage_usd=taker_slippage_usd,
        taker_net_ev_usd=taker_net_ev_usd,
        taker_net_ev_bps=taker_net_ev_bps,
        maker_savings_usd=maker_savings_usd,
        positive_ev_maker=maker_net_ev_usd > 0.0,
        positive_ev_taker=taker_net_ev_usd > 0.0,
        stop_exit_prob=p_stop,
    )


# ── Delta-Neutral Carry & Spot-Perp Basis Breakeven ───────────────────────

@dataclass(frozen=True)
class CarryBreakevenBreakdown:
    """Exact breakeven hold hours, capital-adjusted APR & short liq safety for cash-and-carry."""

    venue_mode: str                   # "hl_spot" or "dex_spot"
    order_mode: str                   # "maker_alo" or "taker"
    notional_usd: float
    perp_leverage: float
    total_deployed_capital_usd: float
    hourly_funding_rate: float
    notional_apr_simple: float
    capital_adjusted_apr_simple: float
    perp_fees_bps: float
    spot_or_dex_fees_bps: float
    slippage_bps: float
    fixed_gas_bps: float
    total_round_trip_cost_bps: float
    total_round_trip_cost_usd: float
    breakeven_hours: float
    breakeven_days: float
    basis_frac: float                 # (perp_px - spot_px * spot_unit_multiplier) / (spot_px * spot_unit_multiplier)
    basis_adjusted_breakeven_hours: float
    perp_short_liq_px: Optional[float]
    perp_short_liq_dist_frac: Optional[float]
    viable: bool
    reasons: Tuple[str, ...]
    spot_unit_multiplier: float = 1.0


def compute_carry_breakeven(
    *,
    notional_usd: float,
    hourly_funding_rate: float,
    venue_mode: str = "hl_spot",
    order_mode: str = "maker_alo",
    perp_slippage_rt_bps: float = 0.0,
    spot_slippage_rt_bps: float = 0.0,
    perp_px: Optional[float] = None,
    spot_px: Optional[float] = None,
    spot_unit_multiplier: float = 1.0,
    perp_leverage: float = 2.0,
    margin_table: Optional[MarginTable] = None,
    asset_max_leverage: int = 20,
    fee_schedule: Optional[FeeSchedule] = None,
    max_breakeven_hours: float = 168.0,
    min_short_liq_dist_frac: float = 0.20,
    oracle_px: Optional[float] = None,
) -> CarryBreakevenBreakdown:
    """Compute exact Breakeven Hold Hours for Long Spot + Short Perp funding carry.

    Supports both:
      - `venue_mode="hl_spot"`: Hyperliquid Spot (4.0/7.0 bps Tier 0) + Hyperliquid Perp (1.5/4.5 bps)
      - `venue_mode="dex_spot"`: Cross-venue Phantom/Solana/EVM DEX spot swap + fixed gas + HL Perp

    For 1,000x `k`-prefixed Hyperliquid perps (e.g. `kBONK`) paired against 1x spot tokens
    (e.g. `UBONK/USDC`), pass `spot_unit_multiplier=perp_to_spot_multiplier(perp_coin, spot)`
    (1000.0) with raw `spot_px`, OR pass pre-scaled `spot_px_for_perp(perp_coin, spot)` with
    the default `spot_unit_multiplier=1.0`.

    Also reports capital-adjusted Return on Deployed Capital (`1 / (1 + 1/L_perp)`),
    symmetric basis-adjusted breakeven (positive basis helps, negative basis hurts),
    and the short perp leg's exact liquidation safety (`min_short_liq_dist_frac`, venue max
    leverage, and immediate-liquidation checks).
    """
    ntl = _check_positive_finite("notional_usd", notional_usd)
    f_hr = float(hourly_funding_rate)
    if not math.isfinite(f_hr):
        raise ValueError(f"hourly_funding_rate must be finite (got {hourly_funding_rate!r})")
    f_hr *= oracle_ratio(oracle_px, perp_px)      # funding is paid on oracle notional, costs on perp notional
    plev = _check_positive_finite("perp_leverage", perp_leverage)
    spot_mult = _check_positive_finite("spot_unit_multiplier", spot_unit_multiplier)
    min_liq_dist = _check_non_negative_finite("min_short_liq_dist_frac", min_short_liq_dist_frac)

    v_mode = str(venue_mode or "hl_spot").strip().lower()
    if v_mode not in ("hl_spot", "dex_spot"):
        raise ValueError(f"venue_mode must be 'hl_spot' or 'dex_spot' (got {venue_mode!r})")
    o_mode = _normalize_order_mode(order_mode)

    fees = fee_schedule if fee_schedule is not None else FeeSchedule()

    perp_fee_rt = fees.perp_round_trip(o_mode)
    if v_mode == "hl_spot":
        spot_fee_rt = fees.spot_round_trip(o_mode)
        fixed_gas_frac = 0.0
    else:
        spot_fee_rt = 2.0 * _check_non_negative_finite(
            "dex_swap_fee_one_way", fees.dex_swap_fee_one_way
        )
        fixed_gas_frac = _check_non_negative_finite("dex_fixed_gas_usd", fees.dex_fixed_gas_usd) / ntl

    p_slip_frac = (
        0.0
        if o_mode == "maker_alo"
        else _check_non_negative_finite("perp_slippage_rt_bps", perp_slippage_rt_bps) / 10_000.0
    )
    s_slip_frac = (
        0.0
        if (v_mode == "hl_spot" and o_mode == "maker_alo")
        else _check_non_negative_finite("spot_slippage_rt_bps", spot_slippage_rt_bps) / 10_000.0
    )
    slippage_frac = p_slip_frac + s_slip_frac

    total_cost_frac = perp_fee_rt + spot_fee_rt + slippage_frac + fixed_gas_frac
    total_cost_usd = ntl * total_cost_frac

    basis_frac = 0.0
    if perp_px is not None and spot_px is not None and perp_px > 0.0 and spot_px > 0.0:
        scaled_spot_px = float(spot_px) * spot_mult
        basis_frac = (float(perp_px) - scaled_spot_px) / scaled_spot_px

    deployed_capital = ntl * (1.0 + 1.0 / plev)
    notional_apr = f_hr * HOURS_PER_YEAR
    cap_eff = ntl / deployed_capital  # 1 / (1 + 1/L_perp)
    capital_adjusted_apr = notional_apr * cap_eff

    # Liquidation distance fraction is price-invariant, so always audit short perp safety
    has_perp_px = perp_px is not None and math.isfinite(float(perp_px)) and float(perp_px) > 0.0
    ref_px = float(perp_px) if has_perp_px and perp_px is not None else 1.0
    liq = isolated_liquidation_price(
        ref_px,
        "short",
        plev,
        notional_usd=ntl,
        margin_table=margin_table,
        max_leverage=asset_max_leverage,
        taker_close_fee=fees.effective_perp_taker,
    )
    perp_short_liq_px: Optional[float] = liq.liq_px if has_perp_px else None
    perp_short_liq_dist: Optional[float] = liq.liq_dist_frac

    reasons: List[str] = []
    if plev < 1.0 - 1e-9:
        reasons.append("LEVERAGE_BELOW_1X")
    if plev > float(liq.tier_max_leverage) + 1e-9:
        reasons.append(f"EXCEEDS_VENUE_MAX_LEVERAGE ({plev:.2f}x > {liq.tier_max_leverage}x)")
    if liq.immediately_liquidatable:
        reasons.append("IMMEDIATELY_LIQUIDATABLE")
    elif liq.liq_dist_frac < min_liq_dist - 1e-9:
        reasons.append(
            f"TIGHT_SHORT_LIQ_BUFFER ({liq.liq_dist_frac * 100.0:.1f}% < {min_liq_dist * 100.0:.0f}% min)"
        )

    if f_hr <= 0.0:
        breakeven_hours = math.inf
        basis_adj_be = math.inf
        reasons.append("NON_POSITIVE_FUNDING")
    else:
        breakeven_hours = total_cost_frac / f_hr
        # Symmetric basis adjustment: positive basis reduces cost, negative basis adds drag
        net_after_basis = max(0.0, total_cost_frac - basis_frac)
        basis_adj_be = net_after_basis / f_hr
        if breakeven_hours > max_breakeven_hours:
            reasons.append(
                f"SLOW_BREAKEVEN ({breakeven_hours:.1f}h > {max_breakeven_hours:.0f}h cap)"
            )
    if basis_frac < -0.0025:
        reasons.append(f"NEGATIVE_BASIS_ENTRY ({basis_frac * 10_000:.1f} bps)")

    return CarryBreakevenBreakdown(
        venue_mode=v_mode,
        order_mode=o_mode,
        notional_usd=ntl,
        perp_leverage=plev,
        total_deployed_capital_usd=deployed_capital,
        hourly_funding_rate=f_hr,
        notional_apr_simple=notional_apr,
        capital_adjusted_apr_simple=capital_adjusted_apr,
        perp_fees_bps=perp_fee_rt * 10_000.0,
        spot_or_dex_fees_bps=spot_fee_rt * 10_000.0,
        slippage_bps=slippage_frac * 10_000.0,
        fixed_gas_bps=fixed_gas_frac * 10_000.0,
        total_round_trip_cost_bps=total_cost_frac * 10_000.0,
        total_round_trip_cost_usd=total_cost_usd,
        breakeven_hours=breakeven_hours,
        breakeven_days=(breakeven_hours / 24.0) if math.isfinite(breakeven_hours) else math.inf,
        basis_frac=basis_frac,
        basis_adjusted_breakeven_hours=basis_adj_be,
        perp_short_liq_px=perp_short_liq_px,
        perp_short_liq_dist_frac=perp_short_liq_dist,
        viable=len(reasons) == 0,
        reasons=tuple(reasons),
        spot_unit_multiplier=spot_mult,
    )
