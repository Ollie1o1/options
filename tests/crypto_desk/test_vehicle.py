"""Exhaustive offline unit tests for Phase 2 `src.crypto_desk.vehicle` (HL Perp vs Deribit Option)."""
from __future__ import annotations

import math

import pandas as pd
import pytest

from src.crypto_desk.pricing import (
    FeeSchedule,
    HL_PERP_TIER0_TAKER,
    MarginTable,
    MarginTier,
    isolated_liquidation_price,
)
from src.crypto_desk.vehicle import (
    black76_greeks,
    compare_perp_vs_option,
    deribit_option_fee_usd,
    select_deribit_option_for_view,
)


# ── 1. Black-76 Crypto Option Math (multiplier = 1.0, 365d calendar) ──────

def test_black76_put_call_parity_and_greeks_invariants() -> None:
    F, K, T, iv = 95_000.0, 100_000.0, 30.0 / 365.0, 0.60
    c = black76_greeks("call", F, K, T, iv)
    p = black76_greeks("put", F, K, T, iv)

    # Exact Black-76 (r = 0) put-call parity: C - P = F - K
    assert (c["price"] - p["price"]) == pytest.approx(F - K, abs=1e-8)
    # Delta parity: delta_call - delta_put = 1.0
    assert (c["delta"] - p["delta"]) == pytest.approx(1.0, abs=1e-12)
    # Gamma, vega, and theta (for r=0) are identical for call & put at same strike
    assert c["gamma"] == pytest.approx(p["gamma"], rel=1e-12)
    assert c["vega_per_vol_pt"] == pytest.approx(p["vega_per_vol_pt"], rel=1e-12)
    assert c["theta_per_day"] == pytest.approx(p["theta_per_day"], rel=1e-12)
    assert c["theta_per_day"] < 0.0
    assert c["vega_per_vol_pt"] > 0.0

    # At T = 0, returns exact intrinsic value and zero extrinsic/theta
    c_exp = black76_greeks("call", 105_000.0, 100_000.0, 0.0, iv)
    p_exp = black76_greeks("put", 95_000.0, 100_000.0, 0.0, iv)
    assert c_exp["price"] == pytest.approx(5_000.0)
    assert p_exp["price"] == pytest.approx(5_000.0)
    assert c_exp["theta_per_day"] == 0.0

    # Deribit fee cap check: min(0.03% * spot, 12.5% * premium)
    assert deribit_option_fee_usd(100_000.0, 5_000.0) == pytest.approx(30.0)  # 0.03% * 100k = $30 < 12.5% * 5k
    assert deribit_option_fee_usd(100_000.0, 100.0) == pytest.approx(12.5)    # Capped at 12.5% of cheap option


# ── 2. Risk-Matched Multiplier=1.0 Math, Tiered Liquidation & 3x LIQ_TRAP ─

def test_risk_matched_multiplier_one_and_tiered_liquidation_asymmetry() -> None:
    btc_table = MarginTable(
        table_id=56,
        description="BTC_tiered",
        tiers=(MarginTier(0.0, 40), MarginTier(150_000_000.0, 20)),
    )
    spot = 90_000.0
    res_call = compare_perp_vs_option(
        coin="BTC",
        option_type="call",
        spot_px=spot,
        strike_px=90_000.0,
        dte_days=30.0,
        option_iv=0.72,
        rv_annual=0.50,              # IV/RV = 1.44 -> RICH
        hourly_funding_rate=0.0000125,  # 10.95% APR
        contracts=1.0,
        stop_dist_frac=0.03,         # 3% stop -> 3x buffer needs 9% liq dist
        margin_table=btc_table,
        asset_max_leverage=40,
        deribit_fee_rate=0.0,
    )
    # Crypto multiplier = 1.0: perp notional = |delta| * 1.0 * spot
    assert res_call.perp_notional_usd == pytest.approx(abs(res_call.option_delta) * spot, rel=1e-9)
    assert res_call.risk_matched_margin_usd == pytest.approx(res_call.option_premium_total_usd, rel=1e-9)
    assert res_call.implied_leverage == pytest.approx(
        abs(res_call.option_delta) * spot / res_call.option_premium_per_unit_usd, rel=1e-9
    )
    # Liquidation must match exact Phase 1 pricing.isolated_liquidation_price identically
    direct_liq = isolated_liquidation_price(
        spot,
        "long",
        res_call.effective_leverage,
        notional_usd=res_call.perp_notional_usd,
        margin_table=btc_table,
        taker_close_fee=HL_PERP_TIER0_TAKER,
    )
    assert res_call.liq_estimate.liq_px == pytest.approx(direct_liq.liq_px, rel=1e-12)
    assert res_call.verdict == "HYPERLIQUID_PERP"
    assert res_call.liq_trap is False
    assert res_call.stop_to_liq_ratio >= 3.0

    # Same option scaled to user risk_budget_usd = $1,000 -> identical implied leverage, $1k margin!
    res_budget = compare_perp_vs_option(
        coin="BTC",
        option_type="call",
        spot_px=spot,
        strike_px=90_000.0,
        dte_days=30.0,
        option_iv=0.72,
        rv_annual=0.50,
        hourly_funding_rate=0.0000125,
        risk_budget_usd=1_000.0,
        stop_dist_frac=0.03,
        margin_table=btc_table,
        asset_max_leverage=40,
        deribit_fee_rate=0.0,
    )
    assert res_budget.option_premium_total_usd == pytest.approx(1_000.0, rel=1e-9)
    assert res_budget.risk_matched_margin_usd == pytest.approx(1_000.0, rel=1e-9)
    assert res_budget.implied_leverage == pytest.approx(res_call.implied_leverage, rel=1e-9)

    # Wide 6% stop with risk-matched ~6.5x leverage -> breaches 3x stop-to-liq (needs >=18% liq dist) -> LIQ_TRAP!
    res_trap = compare_perp_vs_option(
        coin="BTC",
        option_type="call",
        spot_px=spot,
        strike_px=90_000.0,
        dte_days=30.0,
        option_iv=0.72,
        rv_annual=0.50,
        hourly_funding_rate=0.0000125,
        stop_dist_frac=0.06,
        margin_table=btc_table,
        asset_max_leverage=40,
    )
    assert res_trap.liq_trap is True
    assert res_trap.stop_to_liq_ratio < 3.0
    assert any("LIQ_TRAP" in w for w in res_trap.warnings)
    assert res_trap.safe_perp_leverage is not None and res_trap.safe_perp_leverage < res_trap.effective_leverage
    assert res_trap.safe_perp_margin_usd is not None and res_trap.safe_perp_margin_usd > res_trap.risk_matched_margin_usd


# ── 3. Signed Hyperliquid Funding Carry (All 4 Quadrants) & Breakevens ────

def test_signed_funding_carry_quadrants_and_exact_theta_drag() -> None:
    spot = 3_000.0
    # 1. SHORT (put) with POSITIVE funding -> trader EARNS funding (negative cost & negative BE move!)
    short_pos_f = compare_perp_vs_option(
        coin="ETH",
        option_type="put",
        spot_px=spot,
        strike_px=3_000.0,
        dte_days=30.0,
        option_iv=0.80,
        rv_annual=0.60,              # IV/RV = 1.33 -> RICH
        hourly_funding_rate=0.00003,  # +26.28% APR -> short earns +2.16% over 30d!
        order_mode="maker_alo",      # 3 bps RT fees << 216 bps funding earned
        stop_dist_frac=0.03,
        asset_max_leverage=25,
    )
    assert short_pos_f.direction == "short"
    assert short_pos_f.funding_cost_usd < 0.0               # Short EARNS positive funding!
    assert short_pos_f.perp_breakeven_move_frac < 0.0       # Makes money even if ETH stays flat!
    assert short_pos_f.perp_breakeven_px > spot             # Short breakeven sits ABOVE entry!
    assert short_pos_f.option_breakeven_px < spot           # Long put breakeven sits BELOW entry!
    assert short_pos_f.option_breakeven_move_frac > 0.0     # Needs favorable drop to break even
    # Exact Black-76 holding theta drag over full DTE equals full ATM option extrinsic value
    assert short_pos_f.option_theta_drag_hold_usd == pytest.approx(
        short_pos_f.option_premium_total_usd, rel=1e-6
    )

    # Shorter 7-day hold (168h) has strictly less theta drag than full 30-day DTE
    short_7d = compare_perp_vs_option(
        coin="ETH",
        option_type="put",
        spot_px=spot,
        strike_px=3_000.0,
        dte_days=30.0,
        hold_hours=168.0,
        option_iv=0.80,
        rv_annual=0.60,
        hourly_funding_rate=0.00003,
        stop_dist_frac=0.03,
        asset_max_leverage=25,
    )
    assert 0.0 < short_7d.option_theta_drag_hold_usd < short_pos_f.option_theta_drag_hold_usd

    # 2. LONG (call) with NEGATIVE funding -> trader EARNS funding!
    long_neg_f = compare_perp_vs_option(
        coin="ETH",
        option_type="call",
        spot_px=spot,
        strike_px=3_000.0,
        dte_days=14.0,
        option_iv=0.80,
        rv_annual=0.60,
        hourly_funding_rate=-0.00004,
        stop_dist_frac=0.03,
        asset_max_leverage=25,
    )
    assert long_neg_f.funding_cost_usd < 0.0
    assert long_neg_f.perp_breakeven_px < spot

    # 3. SHORT (put) with NEGATIVE funding -> trader PAYS funding!
    short_neg_f = compare_perp_vs_option(
        coin="ETH",
        option_type="put",
        spot_px=spot,
        strike_px=3_000.0,
        dte_days=14.0,
        option_iv=0.80,
        rv_annual=0.60,
        hourly_funding_rate=-0.00004,
        stop_dist_frac=0.03,
        asset_max_leverage=25,
    )
    assert short_neg_f.funding_cost_usd > 0.0


# ── 4. Verdict Switch Rules (RICH / CHEAP / BINARY_CATALYST_RISK / FAIR) ─

def test_vehicle_verdict_rules_and_binary_catalyst_override() -> None:
    common = dict(
        coin="BTC",
        option_type="call",
        spot_px=100_000.0,
        strike_px=100_000.0,
        dte_days=30.0,
        hourly_funding_rate=0.0000125,
        stop_dist_frac=0.03,
        asset_max_leverage=40,
    )

    # 1. RICH (IV/RV > 1.20) + no binary catalyst -> HYPERLIQUID_PERP
    r_rich = compare_perp_vs_option(option_iv=0.72, rv_annual=0.55, binary_catalyst_risk=False, **common)
    assert r_rich.vol_regime == "RICH"
    assert r_rich.verdict == "HYPERLIQUID_PERP"
    assert r_rich.vol_tax_usd is not None and r_rich.vol_tax_usd > 0.0

    # 2. RICH (IV/RV > 1.20) + BINARY_CATALYST_RISK=True -> DERIBIT_OPTION overrides!
    r_bin = compare_perp_vs_option(option_iv=0.72, rv_annual=0.55, binary_catalyst_risk=True, **common)
    assert r_bin.vol_regime == "RICH"
    assert r_bin.verdict == "DERIBIT_OPTION"
    assert "BINARY_CATALYST_RISK" in r_bin.verdict_reason

    # 3. CHEAP (IV/RV < 0.90) -> DERIBIT_OPTION
    r_cheap = compare_perp_vs_option(option_iv=0.42, rv_annual=0.55, binary_catalyst_risk=False, **common)
    assert r_cheap.vol_regime == "CHEAP"
    assert r_cheap.verdict == "DERIBIT_OPTION"
    assert r_cheap.vol_tax_usd is not None and r_cheap.vol_tax_usd < 0.0

    # 4. DVOL benchmark used when supplied (DVOL=70% vs RV=50% -> 1.40 RICH even if wing option IV=60%)
    r_dvol = compare_perp_vs_option(
        option_iv=0.60, dvol_annual=0.70, rv_annual=0.50, binary_catalyst_risk=False, **common
    )
    assert r_dvol.iv_rv_ratio == pytest.approx(1.40)
    assert r_dvol.verdict == "HYPERLIQUID_PERP"

    # 5. FAIR IV (0.90 <= IV/RV <= 1.20) with tight safe stop -> PERP_IF_TIGHT_STOP
    r_tight = compare_perp_vs_option(option_iv=0.55, rv_annual=0.52, binary_catalyst_risk=False, **common)
    assert r_tight.vol_regime == "FAIR"
    assert r_tight.verdict == "PERP_IF_TIGHT_STOP"

    # 6. FAIR IV with wide stop causing LIQ_TRAP -> TOSS_UP
    r_wide_fair = compare_perp_vs_option(
        coin="BTC",
        option_type="call",
        spot_px=100_000.0,
        strike_px=100_000.0,
        dte_days=30.0,
        option_iv=0.55,
        rv_annual=0.52,
        hourly_funding_rate=0.0000125,
        stop_dist_frac=0.08,
        asset_max_leverage=40,
    )
    assert r_wide_fair.verdict == "TOSS_UP"
    assert r_wide_fair.liq_trap is True

    # 7. RICH IV, but extreme funding (150% APR against long) eats entire vol tax -> TOSS_UP + warning!
    r_punish = compare_perp_vs_option(
        coin="BTC",
        option_type="call",
        spot_px=100_000.0,
        strike_px=100_000.0,
        dte_days=30.0,
        option_iv=0.62,
        rv_annual=0.50,                  # IV/RV = 1.24 (RICH)
        hourly_funding_rate=0.00017,     # ~149% APR -> ~$6,400 funding drag >> ~$1,300 vol tax!
        stop_dist_frac=0.03,
        asset_max_leverage=40,
    )
    assert r_punish.verdict == "TOSS_UP"
    assert any("FUNDING_EXCEEDS_VOL_TAX" in w for w in r_punish.warnings)


def test_vehicle_caps_input_guards_and_chain_selector() -> None:
    # Venue leverage cap (tiny OTM option -> implied leverage > 10x -> clamped to 10x, higher margin required)
    res_cap = compare_perp_vs_option(
        coin="SOL",
        option_type="call",
        spot_px=200.0,
        strike_px=250.0,
        dte_days=14.0,
        option_iv=0.70,
        rv_annual=0.55,
        hourly_funding_rate=0.0000125,
        asset_max_leverage=10,
    )
    assert res_cap.leverage_capped is True
    assert res_cap.effective_leverage == pytest.approx(10.0)
    assert res_cap.actual_perp_margin_usd > res_cap.risk_matched_margin_usd
    assert any("LEVERAGE_CAPPED" in w for w in res_cap.warnings)

    # Guard against accidentally passing percent IV (e.g. 65.0 instead of 0.65)
    with pytest.raises(ValueError, match="percent"):
        compare_perp_vs_option(
            coin="BTC",
            option_type="call",
            spot_px=100_000.0,
            strike_px=100_000.0,
            dte_days=30.0,
            option_iv=65.0,
            hourly_funding_rate=0.0,
        )

    # Guard against wrong-side stop_px
    with pytest.raises(ValueError, match="below spot_px"):
        compare_perp_vs_option(
            coin="BTC",
            option_type="call",
            spot_px=100_000.0,
            strike_px=100_000.0,
            dte_days=30.0,
            option_iv=0.60,
            hourly_funding_rate=0.0,
            stop_px=105_000.0,
        )

    # Deribit chain selector picks closest expiry & target delta cleanly
    chain_rows = []
    for dte in (7.0, 28.0, 60.0):
        for strike in (80_000.0, 90_000.0, 100_000.0, 110_000.0, 120_000.0):
            g = black76_greeks("call", 100_000.0, strike, dte / 365.0, 0.60)
            chain_rows.append(
                {
                    "instrument_name": f"BTC-{int(dte)}D-{int(strike)}-C",
                    "type": "call",
                    "dte": dte,
                    "underlying_price": 100_000.0,
                    "strike": strike,
                    "mark_iv": 0.60,
                    "mark_price": g["price"],
                    "mid_price": g["price"],
                    "ask_price": g["price"] * 1.02,
                }
            )
    sel = select_deribit_option_for_view(pd.DataFrame(chain_rows), "long", target_dte_days=30.0, target_abs_delta=0.50)
    assert sel is not None
    assert sel["dte_days"] == pytest.approx(28.0)
    assert sel["strike_px"] == pytest.approx(100_000.0)
    assert sel["option_premium_usd"] == pytest.approx(sel["ask_price"])
