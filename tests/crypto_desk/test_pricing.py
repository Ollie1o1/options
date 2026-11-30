"""Exhaustive mathematical & edge-case tests for `src.crypto_desk.pricing`."""
from __future__ import annotations

import math

import pytest

from src.crypto_desk.pricing import (
    FeeSchedule,
    HL_PERP_TIER0_MAKER,
    HL_PERP_TIER0_TAKER,
    HL_SPOT_TIER0_MAKER,
    HL_SPOT_TIER0_TAKER,
    MarginTable,
    MarginTier,
    STANDARD_SLIPPAGE_NOTIONALS,
    assess_l2_liquidity,
    compute_carry_breakeven,
    compute_hl_hourly_funding,
    compute_net_ev,
    estimate_book_fill,
    isolated_liquidation_price,
    max_safe_leverage,
    normalize_funding_to_hourly,
    realized_vol_annualized,
    size_perp_position,
)


# ── 1. Fee Schedule Tests ─────────────────────────────────────────────────

def test_tier0_fee_schedule_and_staking_discount() -> None:
    fs = FeeSchedule()
    assert fs.effective_perp_maker == pytest.approx(0.00015)
    assert fs.effective_perp_taker == pytest.approx(0.00045)
    assert fs.effective_spot_maker == pytest.approx(0.00040)
    assert fs.effective_spot_taker == pytest.approx(0.00070)
    assert fs.perp_round_trip("maker_alo") == pytest.approx(0.00030)  # 3.0 bps
    assert fs.perp_round_trip("taker") == pytest.approx(0.00090)      # 9.0 bps
    assert fs.spot_round_trip("maker_alo") == pytest.approx(0.00080)  # 8.0 bps
    assert fs.spot_round_trip("taker") == pytest.approx(0.00140)      # 14.0 bps

    # 20% HYPE staking discount -> 0.80x multiplier; >40% clamped to 40%
    fs20 = FeeSchedule(staking_discount_pct=20.0)
    assert fs20.effective_perp_taker == pytest.approx(0.00045 * 0.80)
    fs99 = FeeSchedule(staking_discount_pct=99.0)
    assert fs99.discount_multiplier == pytest.approx(0.60)


# ── 2. Hyperliquid 1-Hour Funding Formula Tests ───────────────────────────

def test_hl_funding_deadzone_boundaries_and_caps() -> None:
    # Neutral (premium = 0): baseline interest 0.01%/8h = 0.00125%/hr
    q0 = compute_hl_hourly_funding(0.0)
    assert q0.in_clamp_deadzone is True
    assert q0.capped is False
    assert q0.hourly_rate == pytest.approx(0.0001 / 8.0)
    assert q0.apr_simple == pytest.approx((0.0001 / 8.0) * 8760.0)       # 10.95%
    assert q0.apy_compounded == pytest.approx((1.0 + 0.0001 / 8.0) ** 8760 - 1.0, rel=1e-6)  # ~11.57%

    # Exact edges of clamp deadzone: I - P = +-0.0005 => P in [-0.0004, +0.0006]
    for p_edge in (-0.0004, 0.0001, 0.0006):
        q = compute_hl_hourly_funding(p_edge)
        assert q.in_clamp_deadzone is True
        assert q.hourly_rate == pytest.approx(0.0000125, abs=1e-12)

    # Above deadzone: P = +0.0010 -> I - P = -0.0009 -> clamped to -0.0005 -> (0.0010 - 0.0005)/8
    q_pos = compute_hl_hourly_funding(0.0010)
    assert q_pos.in_clamp_deadzone is False
    assert q_pos.hourly_rate == pytest.approx(0.0005 / 8.0)

    # Below deadzone: P = -0.0010 -> I - P = +0.0011 -> clamped to +0.0005 -> (-0.0010 + 0.0005)/8
    q_neg = compute_hl_hourly_funding(-0.0010)
    assert q_neg.in_clamp_deadzone is False
    assert q_neg.hourly_rate == pytest.approx(-0.0005 / 8.0)

    # Extreme positive/negative premium -> capped at +-0.5%/hr (0.005)
    q_hi = compute_hl_hourly_funding(0.10)
    assert q_hi.capped is True
    assert q_hi.hourly_rate == pytest.approx(0.005)

    q_lo = compute_hl_hourly_funding(-0.10)
    assert q_lo.capped is True
    assert q_lo.hourly_rate == pytest.approx(-0.005)

    # Interval normalization
    assert normalize_funding_to_hourly(0.0008, 8.0) == pytest.approx(0.0001)
    assert normalize_funding_to_hourly(0.0004, 4.0) == pytest.approx(0.0001)
    assert normalize_funding_to_hourly(0.0001, 1.0) == pytest.approx(0.0001)


# ── 3. Tiered Margin Table Continuity & Exact Deduction Tests ─────────────

def test_tiered_margin_table_continuity() -> None:
    # Realistic multi-tier Hyperliquid table: 50x up to $3M, 25x up to $10M, 10x above
    table = MarginTable(
        table_id=50,
        description="BTC_tiered",
        tiers=(
            MarginTier(0.0, 50),            # MMR = 1.0%
            MarginTier(3_000_000.0, 25),    # MMR = 2.0%, ded = 3M * (0.02 - 0.01) = $30,000
            MarginTier(10_000_000.0, 10),   # MMR = 5.0%, ded = 30k + 10M * (0.05 - 0.02) = $330,000
        ),
    )
    sched = table.tier_schedule()
    assert sched[0][3] == pytest.approx(0.01)
    assert sched[0][4] == pytest.approx(0.0)
    assert sched[1][3] == pytest.approx(0.02)
    assert sched[1][4] == pytest.approx(30_000.0)
    assert sched[2][3] == pytest.approx(0.05)
    assert sched[2][4] == pytest.approx(330_000.0)

    # Exact continuity across BOTH tier boundaries
    for boundary in (3_000_000.0, 10_000_000.0):
        left = table.maintenance_margin(boundary - 1e-4)
        right = table.maintenance_margin(boundary + 1e-4)
        assert abs(right - left) < 1e-2


# ── 4. Exact Rational Isolated Liquidation Price (Asymmetry + Tiers) ──────

def test_liquidation_conservation_identity_across_grid() -> None:
    """At solved P_liq, isolated equity MUST equal MM(q*P_liq) + taker_close_fee*q*P_liq."""
    multi_table = MarginTable(
        table_id=50,
        description="tiered",
        tiers=(
            MarginTier(0.0, 40),
            MarginTier(3_000_000.0, 20),
            MarginTier(10_000_000.0, 10),
        ),
    )
    tables = [
        MarginTable.from_max_leverage(40),
        MarginTable.from_max_leverage(3),
        multi_table,
    ]
    for table in tables:
        for side in ("long", "short"):
            for ntl in (10_000.0, 2_800_000.0, 6_000_000.0):
                tier_max, _, _ = table.lookup(ntl)
                for lev in (1.5, 2.0, min(5.0, float(tier_max)), float(tier_max)):
                    est = isolated_liquidation_price(
                        entry_px=100.0,
                        side=side,
                        leverage=lev,
                        notional_usd=ntl,
                        margin_table=table,
                        taker_close_fee=HL_PERP_TIER0_TAKER,
                    )
                    assert not est.immediately_liquidatable
                    assert not est.is_unliquidatable
                    s = 1 if side == "long" else -1
                    eq_at_liq = est.isolated_margin_usd + s * est.qty * (est.liq_px - 100.0)
                    req_at_liq = table.maintenance_margin(est.qty * est.liq_px) + (
                        HL_PERP_TIER0_TAKER * est.qty * est.liq_px
                    )
                    assert eq_at_liq == pytest.approx(req_at_liq, rel=1e-7, abs=1e-5)

                    # Protocol trigger (f_close = 0) must also satisfy exact equity == MM
                    eq_proto = est.isolated_margin_usd + s * est.qty * (est.protocol_liq_px - 100.0)
                    req_proto = table.maintenance_margin(est.qty * est.protocol_liq_px)
                    assert eq_proto == pytest.approx(req_proto, rel=1e-7, abs=1e-5)

                    # Conservative liq must always be strictly closer to entry than protocol liq
                    assert est.liq_dist_frac < est.protocol_liq_dist_frac


def test_short_vs_long_liquidation_asymmetry_and_1x_behavior() -> None:
    # 3x max-leverage meme alt: MMR = 1 / 6 = 16.6667%
    meme_table = MarginTable.from_max_leverage(3)
    long_2x = isolated_liquidation_price(10.0, "long", 2.0, margin_table=meme_table)
    short_2x = isolated_liquidation_price(10.0, "short", 2.0, margin_table=meme_table)

    # Exact closed-form verification
    m = (1.0 / 6.0) + HL_PERP_TIER0_TAKER
    assert long_2x.liq_dist_frac == pytest.approx((0.5 - m) / (1.0 - m), rel=1e-9)
    assert short_2x.liq_dist_frac == pytest.approx((0.5 - m) / (1.0 + m), rel=1e-9)
    # Short gets liquidated >11 percentage points closer than long!
    assert short_2x.liq_dist_frac < long_2x.liq_dist_frac - 0.11

    # 1x isolated LONG is unliquidatable (liq_px = 0.0); 1x isolated SHORT IS liquidatable!
    long_1x = isolated_liquidation_price(10.0, "long", 1.0, margin_table=meme_table)
    short_1x = isolated_liquidation_price(10.0, "short", 1.0, margin_table=meme_table)
    assert long_1x.is_unliquidatable is True
    assert long_1x.liq_px == 0.0
    assert long_1x.liq_dist_frac == 1.0
    assert short_1x.is_unliquidatable is False
    assert short_1x.liq_dist_frac == pytest.approx((1.0 - m) / (1.0 + m), rel=1e-9)

    # Short crossing into higher margin tier at liquidation ($2.8M entry -> crosses $3M tier)
    tiered = MarginTable(
        table_id=40,
        description="cross_tier",
        tiers=(MarginTier(0.0, 40), MarginTier(3_000_000.0, 20)),
    )
    short_cross = isolated_liquidation_price(
        100.0, "short", 5.0, notional_usd=2_800_000.0, margin_table=tiered
    )
    assert short_cross.qty * short_cross.liq_px > 3_000_000.0
    assert short_cross.mmr_at_liq == pytest.approx(1.0 / 40.0)  # Tier 1 MMR (20x -> 2.5%)
    assert short_cross.maintenance_deduction_usd == pytest.approx(3_000_000.0 * (0.025 - 0.0125))


def test_max_safe_leverage_exact_roundtrip_and_asymmetry() -> None:
    tiered = MarginTable(
        table_id=40,
        description="BTC",
        tiers=(MarginTier(0.0, 40), MarginTier(3_000_000.0, 20)),
    )
    for stop_dist in (0.01, 0.03, 0.05, 0.10, 0.15, 0.25):
        l_long = max_safe_leverage(stop_dist, "long", liq_buffer=3.0, margin_table=tiered)
        l_short = max_safe_leverage(stop_dist, "short", liq_buffer=3.0, margin_table=tiered)
        # Strict asymmetry: short max safe leverage is always tighter than long
        assert l_short < l_long

        for side, lev in (("long", l_long), ("short", l_short)):
            if lev >= 1.0:
                est = isolated_liquidation_price(
                    100.0, side, lev, notional_usd=10_000.0, margin_table=tiered
                )
                assert est.liq_dist_frac >= 3.0 * stop_dist - 1e-9
                # Pushing 1% past max_safe_leverage (when below tier cap) breaches 3.0x buffer
                if lev < 39.0:
                    est_over = isolated_liquidation_price(
                        100.0, side, lev * 1.01, notional_usd=10_000.0, margin_table=tiered
                    )
                    assert est_over.liq_dist_frac < 3.0 * stop_dist

    # Wide 35% stop on a short -> even 1x fails 3x buffer (max_safe < 1.0)
    assert max_safe_leverage(0.35, "short", liq_buffer=3.0, max_leverage=20) < 1.0


# ── 5. Real L2 Book VWAP Slippage & ILLIQUID_BOOK Gate Tests ──────────────

def test_l2_book_vwap_math_and_liquidity_gates() -> None:
    # Unsorted input to verify defensive sorting
    bids = [(99.5, 50.0), (99.9, 100.0), (99.0, 200.0)]  # Sorted: 99.9 (9990), 99.5 (4975), 99.0 (19800)
    asks = [(100.5, 50.0), (100.1, 100.0), (101.0, 200.0)]  # Sorted: 100.1 (10010), 100.5 (5025), 101.0 (20200)
    # Mid = 100.0, spread = 20 bps
    fill_buy = estimate_book_fill(bids, asks, "buy", 15_035.0)
    assert fill_buy.fully_filled is True
    assert fill_buy.levels_consumed == 2
    expected_qty = 100.0 + 50.0
    expected_vwap = 15_035.0 / expected_qty
    assert fill_buy.vwap_px == pytest.approx(expected_vwap)
    assert fill_buy.spread_bps == pytest.approx(20.0)
    assert fill_buy.slippage_from_mid_bps == pytest.approx((expected_vwap - 100.0) / 100.0 * 10_000.0)

    # Liquid $10k long: exit depth = 9990 + 4975 + 19800 = $34,765 >= 3 * $10k -> passes!
    liq_ok = assess_l2_liquidity(bids, asks, "long", 10_000.0)
    assert liq_ok.illiquid_book is False
    assert liq_ok.exit_depth_multiple >= 3.0
    assert set(liq_ok.notional_ladder.keys()) == set(STANDARD_SLIPPAGE_NOTIONALS)
    # Slippage rises monotonically from $2k -> $10k -> $25k
    assert (
        liq_ok.notional_ladder[2_000.0]["round_trip_slippage_bps"]
        <= liq_ok.notional_ladder[10_000.0]["round_trip_slippage_bps"]
        <= liq_ok.notional_ladder[25_000.0]["round_trip_slippage_bps"]
    )
    # $50k exceeds total book depth (~$35k) -> partial fill flagged in ladder
    assert liq_ok.notional_ladder[50_000.0]["fully_filled"] is False

    # Insufficient exit depth for $20k (exit depth $34.7k < 3 * $20k = $60k) -> ILLIQUID_BOOK
    liq_thin = assess_l2_liquidity(bids, asks, "long", 20_000.0)
    assert liq_thin.illiquid_book is True
    assert any("INSUFFICIENT_EXIT_DEPTH" in r for r in liq_thin.reasons)

    # Crossed book & empty book -> ILLIQUID_BOOK
    assert assess_l2_liquidity([(101.0, 100.0)], [(100.0, 100.0)], "long", 1_000.0).illiquid_book is True
    assert assess_l2_liquidity([], [(100.0, 100.0)], "long", 1_000.0).illiquid_book is True

    # Wide spread (> 30 bps) -> ILLIQUID_BOOK
    wide = assess_l2_liquidity([(99.0, 1000.0)], [(101.0, 1000.0)], "long", 2_000.0)
    assert wide.illiquid_book is True
    assert any("WIDE_SPREAD" in r for r in wide.reasons)


# ── 6. Volatility-Targeted ATR Sizing & Hard Risk Gates ───────────────────

def test_size_perp_position_volatile_alt_allows_1x_to_2x() -> None:
    # Volatile alt: 120% RV, 15% ATR stop, 10x max leverage, $10k bankroll
    plan = size_perp_position(
        side="long",
        entry_px=10.0,
        bankroll_usd=10_000.0,
        atr_value=0.75,
        atr_mult=2.0,                # 15% stop ($8.50)
        rv_annual=1.20,
        risk_per_trade_pct=2.0,
        target_annual_vol=0.40,
        asset_max_leverage=10,
    )
    assert plan.safe_to_stage is True
    assert plan.liq_trap is False
    assert plan.gates == ()
    assert 1.0 <= plan.suggested_leverage <= 2.2
    assert plan.account_effective_leverage < 0.5  # Vol-targeted down to ~0.13x of bankroll
    assert plan.stop_to_liq_ratio >= 3.0 - 1e-9
    assert plan.isolated_margin_usd <= plan.bankroll_usd


def test_size_perp_position_liq_trap_and_circuit_breakers() -> None:
    # User dials 15x on a 5% stop -> LIQ_TRAP red gate
    plan_trap = size_perp_position(
        side="short",
        entry_px=100.0,
        stop_px=105.0,
        bankroll_usd=10_000.0,
        requested_leverage=15.0,
        asset_max_leverage=40,
    )
    assert plan_trap.liq_trap is True
    assert "LIQ_TRAP" in plan_trap.gates
    assert plan_trap.safe_to_stage is False
    assert plan_trap.stop_to_liq_ratio < 3.0
    assert plan_trap.max_safe_leverage < 7.0

    # Wide 35% stop on short: even auto-leverage triggers LIQ_TRAP
    plan_wide = size_perp_position(
        side="short",
        entry_px=100.0,
        stop_px=135.0,
        bankroll_usd=10_000.0,
        asset_max_leverage=20,
    )
    assert plan_wide.liq_trap is True
    assert "LIQ_TRAP" in plan_wide.gates

    # Daily loss circuit breaker (-$650 on $10k > 6% cap)
    plan_daily = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=95.0,
        bankroll_usd=10_000.0,
        daily_pnl_usd=-650.0,
        daily_loss_limit_pct=6.0,
    )
    assert "DAILY_LOSS_LIMIT" in plan_daily.gates
    assert plan_daily.safe_to_stage is False

    # Portfolio heat exhausted ($1,000 open risk on 10% cap of $10k)
    plan_heat = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=95.0,
        bankroll_usd=10_000.0,
        open_portfolio_risk_usd=1_000.0,
        max_portfolio_heat_pct=10.0,
    )
    assert "PORTFOLIO_HEAT" in plan_heat.gates
    assert plan_heat.notional_usd == 0.0

    # Illiquid book triggers ILLIQUID_BOOK gate
    bad_book = assess_l2_liquidity([(99.9, 1.0)], [(100.1, 1.0)], "long", 5_000.0)
    plan_ill = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=96.0,
        bankroll_usd=10_000.0,
        liquidity=bad_book,
    )
    assert "ILLIQUID_BOOK" in plan_ill.gates
    assert plan_ill.safe_to_stage is False

    # Rounding edge case: auto-sized plan NEVER violates INSUFFICIENT_BANKROLL_MARGIN
    for stop_pct in (0.005, 0.01, 0.02, 0.04, 0.08, 0.111, 0.15):
        p_auto = size_perp_position(
            side="long",
            entry_px=100.0,
            stop_px=100.0 * (1.0 - stop_pct),
            bankroll_usd=10_000.0,
            risk_per_trade_pct=5.0,
            asset_max_leverage=20,
            user_leverage_cap=20.0,
        )
        assert "INSUFFICIENT_BANKROLL_MARGIN" not in p_auto.gates
        assert p_auto.safe_to_stage is True

    # Wrong stop direction raises ValueError
    with pytest.raises(ValueError):
        size_perp_position(side="long", entry_px=100.0, stop_px=105.0, bankroll_usd=10_000.0)
    with pytest.raises(ValueError):
        size_perp_position(side="short", entry_px=100.0, stop_px=95.0, bankroll_usd=10_000.0)


# ── 7. True Net Expected Profit (Maker vs Taker + Signed Funding) ─────────

def test_net_ev_maker_vs_taker_and_signed_funding() -> None:
    # Long with positive funding (pays funding)
    ev = compute_net_ev(
        side="long",
        notional_usd=10_000.0,
        expected_move_frac=0.02,       # +$200 gross
        hold_hours=48.0,
        hourly_funding_rate=0.0001,    # +0.01%/hr * 48h = 0.48% = $48 cost
        entry_slippage_bps=5.0,
        exit_slippage_bps=7.0,
    )
    assert ev.expected_move_usd == pytest.approx(200.0)
    assert ev.funding_cost_usd == pytest.approx(48.0)
    assert ev.maker_fees_usd == pytest.approx(3.0)     # 3 bps on $10k
    assert ev.maker_slippage_usd == 0.0
    assert ev.maker_net_ev_usd == pytest.approx(200.0 - 3.0 - 48.0)
    assert ev.taker_fees_usd == pytest.approx(9.0)     # 9 bps on $10k
    assert ev.taker_slippage_usd == pytest.approx(12.0)  # 12 bps on $10k
    assert ev.taker_net_ev_usd == pytest.approx(200.0 - 9.0 - 12.0 - 48.0)
    assert ev.maker_savings_usd == pytest.approx(18.0)
    # Maker entry (1.5 bps) + Taker stop (4.5 bps) + exit slip (7 bps) = 13 bps = $13
    assert ev.maker_entry_taker_stop_cost_usd == pytest.approx(13.0)

    # "Paid-to-Be-Long" (negative funding adds to Net EV)
    ev_paid_long = compute_net_ev(
        side="long",
        notional_usd=10_000.0,
        expected_move_frac=0.005,       # +$50
        hold_hours=48.0,
        hourly_funding_rate=-0.0002,    # Earns +$96!
    )
    assert ev_paid_long.funding_cost_usd == pytest.approx(-96.0)
    assert ev_paid_long.maker_net_ev_usd == pytest.approx(50.0 - 3.0 + 96.0)

    # Short with positive funding earns funding; short with negative funding pays
    ev_short_earn = compute_net_ev(
        side="short",
        notional_usd=10_000.0,
        expected_move_frac=0.0,
        hold_hours=24.0,
        hourly_funding_rate=0.0001,
    )
    assert ev_short_earn.funding_cost_usd == pytest.approx(-24.0)
    assert ev_short_earn.maker_net_ev_usd == pytest.approx(24.0 - 3.0)


# ── 8. Delta-Neutral Carry Breakeven (HL Spot vs Cross-Venue DEX) ─────────

def test_carry_breakeven_hl_spot_and_dex_spot() -> None:
    # HL-native Spot + HL Perp Maker ALO: 3 bps + 8 bps = 11 bps = 0.0011
    c_hl_maker = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.0001,     # 1 bp/hr = 87.6% APR
        venue_mode="hl_spot",
        order_mode="maker_alo",
        perp_px=100.2,
        spot_px=100.0,                  # +20 bps positive basis
        perp_leverage=2.0,
        asset_max_leverage=20,
    )
    assert c_hl_maker.total_round_trip_cost_bps == pytest.approx(11.0)
    assert c_hl_maker.breakeven_hours == pytest.approx(11.0)
    assert c_hl_maker.basis_adjusted_breakeven_hours == pytest.approx(0.0)  # 20 bps basis > 11 bps cost
    assert c_hl_maker.total_deployed_capital_usd == pytest.approx(15_000.0)
    assert c_hl_maker.capital_adjusted_apr_simple == pytest.approx(c_hl_maker.notional_apr_simple * (2.0 / 3.0))
    assert c_hl_maker.perp_short_liq_px is not None and c_hl_maker.perp_short_liq_px > 140.0
    assert c_hl_maker.viable is True

    # HL-native Taker: 9 + 14 + 4 + 6 = 33 bps -> 33 hours
    c_hl_taker = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.0001,
        venue_mode="hl_spot",
        order_mode="taker",
        perp_slippage_rt_bps=4.0,
        spot_slippage_rt_bps=6.0,
    )
    assert c_hl_taker.total_round_trip_cost_bps == pytest.approx(33.0)
    assert c_hl_taker.breakeven_hours == pytest.approx(33.0)

    # Cross-venue DEX Spot (Phantom/Jupiter) + HL Perp Maker:
    # 3 bps perp + 30 bps DEX RT + $2.00 fixed gas on $2,000 (= 10 bps) = 43 bps -> 43h
    fees = FeeSchedule(dex_swap_fee_one_way=0.0015, dex_fixed_gas_usd=2.0)
    c_dex = compute_carry_breakeven(
        notional_usd=2_000.0,
        hourly_funding_rate=0.0001,
        venue_mode="dex_spot",
        order_mode="maker_alo",
        fee_schedule=fees,
    )
    assert c_dex.fixed_gas_bps == pytest.approx(10.0)
    assert c_dex.total_round_trip_cost_bps == pytest.approx(43.0)
    assert c_dex.breakeven_hours == pytest.approx(43.0)

    # Non-positive funding -> infinite breakeven, not viable
    c_bad = compute_carry_breakeven(notional_usd=10_000.0, hourly_funding_rate=0.0)
    assert math.isinf(c_bad.breakeven_hours)
    assert c_bad.viable is False
    assert "NON_POSITIVE_FUNDING" in c_bad.reasons


# ── 9. Realized Vol Helper ────────────────────────────────────────────────

def test_realized_vol_annualized() -> None:
    # Realized vol helper
    # Constant prices -> 0.0 vol
    assert realized_vol_annualized([100.0] * 25, window=20) == pytest.approx(0.0)
    # Insufficient data -> None
    assert realized_vol_annualized([100.0] * 5, window=20) is None
    # Alternating +-2% daily moves -> finite positive annualized vol
    closes = [100.0 * (1.02 if i % 2 == 0 else 0.98) for i in range(25)]
    rv = realized_vol_annualized(closes, window=20)
    assert rv is not None and 0.5 < rv < 1.0


# ── 10. Adversarial Edge Cases & Real-World Hand-Checked Audit ────────────

def test_adversarial_liquidation_sizing_carry_and_input_guards() -> None:
    # 1. Under-margined at entry (50x on 20x asset => 1/50=2% < MMR=2.5%) -> immediately liquidatable
    immed = isolated_liquidation_price(100.0, "long", 50.0, max_leverage=20)
    assert immed.immediately_liquidatable is True
    assert immed.liq_px == pytest.approx(100.0)
    assert immed.liq_dist_frac == pytest.approx(0.0)

    # 2. Extra margin pushes liquidation further away and preserves equity==MM+fee identity
    base = isolated_liquidation_price(100.0, "short", 5.0, notional_usd=10_000.0, max_leverage=20)
    padded = isolated_liquidation_price(
        100.0, "short", 5.0, notional_usd=10_000.0, max_leverage=20, extra_margin_usd=500.0
    )
    assert padded.liq_px > base.liq_px
    eq_p = padded.isolated_margin_usd - padded.qty * (padded.liq_px - 100.0)
    req_p = padded.qty * padded.liq_px * (padded.mmr_at_liq + HL_PERP_TIER0_TAKER)
    assert eq_p == pytest.approx(req_p, rel=1e-9)

    # 3. MarginTable with unsorted tiers and missing 0.0 lowerBound auto-normalizes
    mt = MarginTable(1, "unsorted", (MarginTier(5_000_000.0, 10), MarginTier(1_000_000.0, 20)))
    assert mt.tiers[0].lower_bound_usd == 0.0
    assert mt.lookup(500_000.0)[0] == 20
    assert mt.lookup(6_000_000.0)[0] == 10

    # 4. Malformed L2 levels (NaN, 0, negative) filtered safely
    fill = estimate_book_fill(
        bids=[(float("nan"), 10.0), (-5.0, 10.0), (99.9, 100.0)],
        asks=[(0.0, 10.0), (100.1, 100.0)],
        order_side="buy",
        notional_usd=1_000.0,
    )
    assert fill.fully_filled is True
    assert fill.vwap_px == pytest.approx(100.1)

    # 5. NaN / inf funding raises ValueError
    with pytest.raises(ValueError):
        compute_hl_hourly_funding(float("nan"))

    # 6. Sizing gates: LEVERAGE_BELOW_1X, EXCEEDS_VENUE_MAX_LEVERAGE, BELOW_MIN_NOTIONAL, partial heat trim
    p_low_lev = size_perp_position(
        side="long", entry_px=100.0, stop_px=95.0, bankroll_usd=10_000.0, requested_leverage=0.5
    )
    assert "LEVERAGE_BELOW_1X" in p_low_lev.gates
    assert p_low_lev.safe_to_stage is False

    p_over_venue = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=99.0,
        bankroll_usd=10_000.0,
        requested_leverage=25.0,
        asset_max_leverage=10,
    )
    assert "EXCEEDS_VENUE_MAX_LEVERAGE" in p_over_venue.gates
    assert "LIQ_TRAP" in p_over_venue.gates

    p_tiny = size_perp_position(
        side="long", entry_px=100.0, stop_px=80.0, bankroll_usd=100.0, risk_per_trade_pct=0.5
    )
    assert "BELOW_MIN_NOTIONAL" in p_tiny.gates
    assert p_tiny.safe_to_stage is False

    p_partial_heat = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=95.0,
        bankroll_usd=10_000.0,
        risk_per_trade_pct=2.0,
        open_portfolio_risk_usd=900.0,
        max_portfolio_heat_pct=10.0,  # Only $100 heat left instead of $200
    )
    assert p_partial_heat.safe_to_stage is True
    assert p_partial_heat.effective_risk_budget_usd == pytest.approx(100.0)
    assert len(p_partial_heat.warnings) >= 1

    # 7. Carry negative basis & slow breakeven rejections
    c_slow = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.000002,  # 11 bps / 0.2 bps/hr = 550h > 168h
        perp_px=99.5,
        spot_px=100.0,                 # -50 bps negative basis
    )
    assert c_slow.viable is False
    assert any("SLOW_BREAKEVEN" in r for r in c_slow.reasons)
    assert any("NEGATIVE_BASIS_ENTRY" in r for r in c_slow.reasons)


def test_review_regressions_long_1x_user_cap_carry_safety_and_strict_modes() -> None:
    # 1. Invalid order_mode raises ValueError instead of silently returning cheaper Maker fee
    fs = FeeSchedule()
    with pytest.raises(ValueError):
        fs.perp_round_trip("market")
    with pytest.raises(ValueError):
        fs.spot_round_trip("takr")
    with pytest.raises(ValueError):
        size_perp_position(
            side="long", entry_px=100.0, stop_px=95.0, bankroll_usd=10_000.0, order_mode="market"
        )

    # 2. MarginTable rejects duplicate lower_bound_usd tiers
    with pytest.raises(ValueError):
        MarginTable(1, "dup", (MarginTier(0.0, 40), MarginTier(0.0, 20)))

    # 3. Unliquidatable 1x isolated LONG with wide 35% stop is NOT a LIQ_TRAP,
    #    whereas 1.2x long or 1x short on the same 35% stop IS a LIQ_TRAP!
    assert max_safe_leverage(0.35, "long", liq_buffer=3.0, max_leverage=10) == pytest.approx(1.0)
    assert max_safe_leverage(0.35, "short", liq_buffer=3.0, max_leverage=10) < 1.0

    p_1x_long = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=65.0,
        bankroll_usd=10_000.0,
        requested_leverage=1.0,
        asset_max_leverage=10,
    )
    assert p_1x_long.liq_estimate.is_unliquidatable is True
    assert p_1x_long.liq_estimate.liq_px == 0.0
    assert p_1x_long.liq_trap is False
    assert p_1x_long.safe_to_stage is True
    assert p_1x_long.gates == ()
    assert any("funding" in w.lower() for w in p_1x_long.warnings)

    p_12x_long = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=65.0,
        bankroll_usd=10_000.0,
        requested_leverage=1.2,
        asset_max_leverage=10,
    )
    assert p_12x_long.liq_trap is True
    assert "LIQ_TRAP" in p_12x_long.gates

    # 4. Policy user_leverage_cap breach is separated from LIQ_TRAP when 3x buffer holds
    p_cap = size_perp_position(
        side="long",
        entry_px=100.0,
        stop_px=98.0,                 # 2% stop -> true max_safe ~13.7x
        bankroll_usd=10_000.0,
        requested_leverage=8.0,
        user_leverage_cap=5.0,
        asset_max_leverage=40,
    )
    assert p_cap.stop_to_liq_ratio >= 3.0
    assert p_cap.max_safe_leverage > 10.0
    assert p_cap.liq_trap is False
    assert "LIQ_TRAP" not in p_cap.gates
    assert "EXCEEDS_USER_LEVERAGE_CAP" in p_cap.gates
    assert p_cap.safe_to_stage is False

    # 5. Negative / NaN rv_annual raises ValueError
    with pytest.raises(ValueError):
        size_perp_position(
            side="long", entry_px=100.0, stop_px=95.0, bankroll_usd=10_000.0, rv_annual=-0.5
        )

    # 6. Carry trade safety gates & symmetric negative-basis breakeven drag
    c_immed = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.0001,
        perp_px=100.0,
        spot_px=100.0,
        perp_leverage=50.0,
        asset_max_leverage=20,
    )
    assert c_immed.viable is False
    assert "IMMEDIATELY_LIQUIDATABLE" in c_immed.reasons
    assert any("EXCEEDS_VENUE_MAX_LEVERAGE" in r for r in c_immed.reasons)

    c_tight = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.0001,
        perp_leverage=10.0,           # No perp_px passed; still checks price-invariant liq dist!
        asset_max_leverage=20,
    )
    assert c_tight.perp_short_liq_px is None
    assert c_tight.perp_short_liq_dist_frac is not None and c_tight.perp_short_liq_dist_frac < 0.10
    assert c_tight.viable is False
    assert any("TIGHT_SHORT_LIQ_BUFFER" in r for r in c_tight.reasons)

    c_neg_basis = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.0001,   # 1 bp/hr
        perp_px=99.8,
        spot_px=100.0,                # -20 bps negative basis
        perp_leverage=2.0,
        asset_max_leverage=20,
    )
    # 11 bps fees + 20 bps negative basis headwind = 31 bps / 1 bp/hr = 31.0h
    assert c_neg_basis.breakeven_hours == pytest.approx(11.0)
    assert c_neg_basis.basis_adjusted_breakeven_hours == pytest.approx(31.0)


