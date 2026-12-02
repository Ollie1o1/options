"""Mathematical invariant and integration tests for `src.crypto_desk.trade_lab`."""
from __future__ import annotations

import dataclasses
import json
import math
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext
from src.crypto_desk.payload import clean
from src.crypto_desk.pred_bridge import build_deribit_surface, gbm_one_touch_lower, gbm_one_touch_upper
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.trade_lab import (
    BookPositionInput,
    _build_mc_shocks,
    _eval_mc_paths,
    build_evidence_compass,
    build_trade_plan,
    compare_vehicles_for_plan,
    deribit_view_analysis,
    empirical_barrier_replay,
    estimate_btc_beta,
    fit_student_t_df,
    gbm_one_touch_shifted,
    kelly_growth_curve,
    portfolio_btc_stress,
    simulate_trade_lab,
    solve_breakeven_drift,
    survival_frontier,
)
from src.crypto_desk.vehicle import black76_greeks
from tests.crypto_desk.test_scanners import _make_btc_bull_candles, _make_daily_candles, _make_deep_book, _make_perp

DAY_MS = 86_400_000
NOW_MS = 1_760_000_000_000 - (1_760_000_000_000 % DAY_MS) + 12 * 3_600_000
TODAY_MS = NOW_MS - NOW_MS % DAY_MS


def _make_deribit_chain(spot: float = 60_000.0, now_ms: int = NOW_MS) -> pd.DataFrame:
    """Clean Black-76 Deribit chain across 7d and 30d expiries with realistic put skew."""
    rows: List[Dict[str, Any]] = []
    for dte in (7.0, 30.0):
        t_yr = dte / 365.0
        exp_ms = int(now_ms + dte * DAY_MS)
        fwd = spot * (1.0 + 0.05 * t_yr)
        for mult in (0.75, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.25):
            strike = round(spot * mult / 500.0) * 500.0
            k = math.log(strike / fwd)
            iv = max(0.30, 0.55 - 0.25 * k + 0.35 * k * k)
            for opt_type in ("call", "put"):
                g = black76_greeks(opt_type, fwd, strike, t_yr, iv)
                px = max(5.0, float(g["price"]))
                rows.append({
                    "instrument_name": f"BTC-{int(dte)}D-{int(strike)}-{'C' if opt_type == 'call' else 'P'}",
                    "type": opt_type,
                    "strike": float(strike),
                    "dte": dte,
                    "expiration_timestamp_ms": exp_ms,
                    "underlying_price": fwd,
                    "mark_iv": iv,
                    "bid_price": px * 0.98,
                    "ask_price": px * 1.02,
                    "mid_price": px,
                    "mark_price": px,
                })
    return pd.DataFrame(rows)


def test_gbm_one_touch_shifted_reduces_to_risk_neutral_exact() -> None:
    s, sig, t = 100.0, 0.70, 7.0 / 365.0
    m_q = -0.5 * sig * sig
    assert gbm_one_touch_shifted(s, 112.0, sig, t, m_q) == pytest.approx(gbm_one_touch_upper(s, 112.0, sig, t), abs=1e-12)
    assert gbm_one_touch_shifted(s, 88.0, sig, t, m_q) == pytest.approx(gbm_one_touch_lower(s, 88.0, sig, t), abs=1e-12)
    # Positive drift strictly increases upper-barrier touch and decreases lower-barrier touch
    assert gbm_one_touch_shifted(s, 112.0, sig, t, m_q + 1.0) > gbm_one_touch_shifted(s, 112.0, sig, t, m_q)
    assert gbm_one_touch_shifted(s, 88.0, sig, t, m_q + 1.0) < gbm_one_touch_shifted(s, 88.0, sig, t, m_q)


def test_fit_student_t_df_distinguishes_gaussian_vs_fat_tails() -> None:
    rng = np.random.default_rng(7)
    gauss = rng.normal(0.0, 0.03, size=500)
    fat = rng.standard_t(3.5, size=500) * 0.02
    assert fit_student_t_df(gauss) > 15.0
    assert 3.2 <= fit_student_t_df(fat) < 10.0
    assert fit_student_t_df([0.01, -0.01]) == 5.0


def test_empirical_barrier_replay_respects_precedence_and_skips_gaps() -> None:
    asset = _make_perp("BTC", 100.0, max_leverage=40)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    plan = build_trade_plan(asset, profile, side="long", stop_px=95.0, target_px=110.0, hold_hours=48.0)

    # Synthetic 40 daily bars where every single bar hits BOTH stop (-6%) and target (+12%)
    rows = []
    for i in range(40):
        t = TODAY_MS - (41 - i) * DAY_MS
        rows.append({"open_time_ms": t, "open": 100.0, "high": 112.0, "low": 94.0, "close": 100.0, "volume": 1e6})
    df = pd.DataFrame(rows)
    res = empirical_barrier_replay(plan, daily=df, asof_ms=NOW_MS)
    assert res["available"] is True
    ah = res["all_history"]
    # Conservative intra-bar rule: stop MUST beat target when both are inside the same bar
    assert ah["p_stop"] == pytest.approx(1.0)
    assert ah["p_target"] == pytest.approx(0.0)
    assert ah["p_target"] + ah["p_stop"] + ah["p_liq"] + ah["p_time_exit"] == pytest.approx(1.0)

    # Introduce a 5-day gap in the middle: affected windows spanning the gap must be dropped
    df_gap = df.drop(index=[20, 21, 22, 23, 24]).reset_index(drop=True)
    res_gap = empirical_barrier_replay(plan, daily=df_gap, asof_ms=NOW_MS)
    assert res_gap["all_history"]["n_windows"] < ah["n_windows"] - 5


def test_monte_carlo_invariants_determinism_and_liq_trap() -> None:
    asset = dataclasses.replace(_make_perp("BTC", 60_000.0, max_leverage=40), funding_hourly=0.0)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    plan = build_trade_plan(asset, profile, side="long", stop_px=57_000.0, target_px=66_000.0, hold_hours=72.0, leverage=3.0)
    shocks = _build_mc_shocks(coin="BTC", side="long", hold_hours=72.0, df_t=5.0)

    r1, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=0.60, drift_horizon_pct=0.0)
    r2, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=0.60, drift_horizon_pct=0.0)
    assert r1 == r2  # strictly deterministic
    assert r1["p_target"] + r1["p_stop"] + r1["p_liq"] + r1["p_time_exit"] == pytest.approx(1.0)

    r_bull, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=0.60, drift_horizon_pct=0.08)
    r_bear, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=0.60, drift_horizon_pct=-0.08)
    assert r_bull["ev_usd"] > r1["ev_usd"] > r_bear["ev_usd"]
    assert r_bull["p_profit"] > r1["p_profit"] > r_bear["p_profit"]

    r_hi_vol, _, _ = _eval_mc_paths(plan, shocks, sigma_annual=1.20, drift_horizon_pct=0.0)
    assert r_hi_vol["p_stop"] > r1["p_stop"]

    # Extreme leverage (25x with 5% stop -> liq ~3.8% away < 5% stop) must register liq_trap and p_liq > 0
    trap_plan = build_trade_plan(asset, profile, side="long", stop_px=57_000.0, target_px=66_000.0, hold_hours=72.0, leverage=25.0)
    assert trap_plan.liq_trap is True
    r_trap, _, _ = _eval_mc_paths(trap_plan, shocks, sigma_annual=0.60, drift_horizon_pct=0.0)
    assert r_trap["p_liq"] > 0.05
    assert r_trap["p_target"] + r_trap["p_stop"] + r_trap["p_liq"] + r_trap["p_time_exit"] == pytest.approx(1.0)


def test_breakeven_drift_inverts_ev_and_captures_funding_asymmetry() -> None:
    # High positive funding (~50% APR): longs pay heavily, shorts receive carry tailwind
    high_funding_hr = 0.50 / 8760.0
    asset = dataclasses.replace(_make_perp("ETH", 3_000.0, max_leverage=25), funding_hourly=high_funding_hr)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)

    long_plan = build_trade_plan(asset, profile, side="long", stop_pct=0.05, target_r=2.0, hold_hours=120.0)
    short_plan = build_trade_plan(asset, profile, side="short", stop_pct=0.05, target_r=2.0, hold_hours=120.0)
    assert long_plan.funding_cost_usd > 0.0
    assert short_plan.funding_cost_usd < 0.0
    assert short_plan.max_safe_leverage < long_plan.max_safe_leverage

    sh_l = _build_mc_shocks(coin="ETH", side="long", hold_hours=120.0, df_t=5.0)
    sh_s = _build_mc_shocks(coin="ETH", side="short", hold_hours=120.0, df_t=5.0)
    be_l = solve_breakeven_drift(long_plan, sh_l, sigma_annual=0.65)
    be_s = solve_breakeven_drift(short_plan, sh_s, sigma_annual=0.65)
    assert be_l is not None and be_s is not None

    # Verify EV at the solved breakeven drift is ~0
    ev_at_be_l, _, _ = _eval_mc_paths(long_plan, sh_l, sigma_annual=0.65, drift_horizon_pct=be_l)
    ev_at_be_s, _, _ = _eval_mc_paths(short_plan, sh_s, sigma_annual=0.65, drift_horizon_pct=be_s)
    assert abs(ev_at_be_l["ev_usd"]) < 1.0
    assert abs(ev_at_be_s["ev_usd"]) < 1.0

    # Favorable move needed is strictly smaller for Short because funding pays shorts
    fav_l = be_l
    fav_s = -be_s
    assert fav_s < fav_l


def test_kelly_zero_on_negative_ev_and_peaks_on_positive_ev() -> None:
    neg_r = np.array([-1.0] * 600 + [1.2] * 400, dtype=float)  # EV = -0.12R
    k_neg = kelly_growth_curve(neg_r, current_risk_pct=1.0)
    assert k_neg["available"] is True
    assert k_neg["full_kelly_risk_pct"] == 0.0
    assert k_neg["overbetting"] is True

    pos_r = np.array([-1.0] * 500 + [2.0] * 500, dtype=float)  # EV = +0.50R, exact binary Kelly = 25%
    k_pos = kelly_growth_curve(pos_r, current_risk_pct=2.0)
    assert k_pos["available"] is True
    assert k_pos["full_kelly_risk_pct"] == pytest.approx(25.0, abs=0.5)
    assert k_pos["half_kelly_risk_pct"] == pytest.approx(k_pos["full_kelly_risk_pct"] * 0.5, abs=1e-6)
    assert k_pos["quarter_kelly_risk_pct"] == pytest.approx(k_pos["full_kelly_risk_pct"] * 0.25, abs=1e-6)
    assert k_pos["overbetting"] is False
    # Drawdown risk rises monotonically with risk%
    dds = [pt["p_dd_20_in_25"] for pt in k_pos["curve"]]
    assert dds[-1] > dds[0]


def test_survival_frontier_monotonic_and_asymmetric() -> None:
    asset = _make_perp("BTC", 60_000.0, max_leverage=40)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    f_l = survival_frontier(asset, profile, side="long", entry_px=60_000.0, active_leverage=3.0, sigma_annual=0.60, df_t=5.0, atr14=1800.0)
    f_s = survival_frontier(asset, profile, side="short", entry_px=60_000.0, active_leverage=3.0, sigma_annual=0.60, df_t=5.0, atr14=1800.0)

    # Wider stops survive more often; longer horizons survive less often
    row_72 = next(r for r in f_l["rows"] if r["hold_hours"] == 72.0)
    survs = [c["p_survive_stop"] for c in row_72["cells"]]
    assert survs == sorted(survs) and survs[-1] > survs[0]

    surv_12 = next(r for r in f_l["rows"] if r["hold_hours"] == 12.0)["cells"][2]["p_survive_stop"]
    surv_168 = next(r for r in f_l["rows"] if r["hold_hours"] == 168.0)["cells"][2]["p_survive_stop"]
    assert surv_12 > surv_168

    # Short max_safe_leverage <= Long max_safe_leverage at every stop distance
    row_72_s = next(r for r in f_s["rows"] if r["hold_hours"] == 72.0)
    for cl, cs in zip(row_72["cells"], row_72_s["cells"]):
        assert cs["max_safe_leverage"] <= cl["max_safe_leverage"] + 1e-9


def test_deribit_view_analysis_and_debit_vertical_vehicle_comparison() -> None:
    chain = _make_deribit_chain(spot=60_000.0, now_ms=NOW_MS)
    surface = build_deribit_surface(chain, currency="BTC", now_ms=NOW_MS, spot_px=60_000.0)
    asset = _make_perp("BTC", 60_000.0, max_leverage=40)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=2.0)
    plan = build_trade_plan(asset, profile, side="long", stop_px=57_000.0, target_px=66_000.0, hold_hours=168.0)

    d_info, mkt_d, view_d = deribit_view_analysis(plan, surface, view_drift_pct=0.06, view_vol_mult=1.0)
    assert d_info["available"] is True and mkt_d is not None and view_d is not None
    assert d_info["view_p"]["p_profit_terminal"] > d_info["market_q"]["p_profit_terminal"]
    assert d_info["view_p"]["p_touch_stop"] < d_info["market_q"]["p_touch_stop"]
    assert d_info["skew_25d"] > 0.0  # synthetic chain had positive put skew

    # Far horizon outside 1.25x longest expiry (30d) must be unavailable, never extrapolated
    plan_far = build_trade_plan(asset, profile, side="long", stop_px=55_000.0, hold_hours=90.0 * 24.0)
    d_far, _, _ = deribit_view_analysis(plan_far, surface)
    assert d_far["available"] is False

    veh = compare_vehicles_for_plan(
        plan, asset=asset, profile=profile, chain_df=chain, surface=surface, rv20=0.55, dvol=0.55,
        macro=None, view_drift_pct=0.06, view_vol_mult=1.0,
    )
    assert veh["available"] is True
    assert veh["long_option"]["ev_view_p_usd"] > veh["long_option"]["ev_market_q_usd"]
    assert veh["debit_spread"] is not None
    assert veh["debit_spread"]["max_loss_usd"] == pytest.approx(plan.risk_usd, rel=1e-4)
    assert veh["debit_spread"]["ev_view_p_usd"] > veh["debit_spread"]["ev_market_q_usd"]


def test_evidence_compass_marks_missing_data_unavailable() -> None:
    asset = dataclasses.replace(_make_perp("SOL", 150.0), funding_hourly=0.30 / 8760.0)
    comp = build_evidence_compass(
        asset, daily=None, asof_ms=NOW_MS, btc_gate=None, btc_corr=None, micro=None,
        deribit_info={"available": False}, rv20=None, divergence=None,
    )
    by_id = {p["id"]: p for p in comp["pillars"]}
    assert by_id["funding"]["lean"] == "short"  # +30% APR funding pays shorts
    assert by_id["trend"]["lean"] == "unavailable"
    assert by_id["oi_range"]["lean"] == "unavailable"
    assert by_id["orderbook"]["lean"] == "unavailable"
    assert by_id["options_pred"]["lean"] == "unavailable"


def test_portfolio_btc_stress_caps_stop_and_liq() -> None:
    asset = _make_perp("ETH", 3_000.0, max_leverage=25)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    plan = build_trade_plan(asset, profile, side="long", stop_px=2_850.0, target_px=3_300.0, hold_hours=72.0)

    existing = [
        BookPositionInput(coin="BTC", side="long", source="paper", qty=0.1, mark_px=60_000.0, margin_usd=2_000.0, stop_px=57_000.0, liq_px=45_000.0),
        BookPositionInput(coin="SOL", side="carry", source="paper", qty=10.0, mark_px=150.0, margin_usd=750.0, stop_px=None, liq_px=220.0),
    ]
    stress = portfolio_btc_stress(plan, existing=existing, betas={"ETH": 1.3, "SOL": 1.5}, equity_usd=10_000.0)
    shock_m15 = next(s for s in stress["shocks"] if s["btc_shock_pct"] == -0.15)
    # BTC long hits its -5% stop (-$300), not full -15% (-$900); carry stays flat on drop
    assert shock_m15["existing_pnl_usd"] == pytest.approx(-300.0)
    assert any(ev["coin"] == "BTC" and ev["event"] == "stop" for ev in shock_m15["events"])
    assert any(ev["coin"] == "ETH" and ev["source"] == "proposed" and ev["event"] == "stop" for ev in shock_m15["events"])


def test_simulate_trade_lab_end_to_end_mirror_and_strict_json() -> None:
    btc_df = _make_btc_bull_candles(end_ms=TODAY_MS)
    eth_df = _make_daily_candles(120, 3_000.0, 0.001, end_ms=TODAY_MS, seed=11)
    mark = float(eth_df["close"].iloc[-1])
    asset = dataclasses.replace(_make_perp("ETH", mark, max_leverage=25), funding_hourly=0.15 / 8760.0, sz_decimals=3)
    book = _make_deep_book("ETH", mark)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)

    beta, corr = estimate_btc_beta(eth_df, btc_df, asof_ms=NOW_MS)
    assert beta is not None and corr is not None

    out = simulate_trade_lab(
        asset=asset, profile=profile, side="long", compare_both=True,
        stop_pct=0.05, target_r=2.0, hold_hours=72.0, view_drift_pct=0.03, view_vol_mult=1.1,
        daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS, book=book,
    )
    assert out["primary"]["plan"]["side"] == "long"
    assert out["mirror"]["plan"]["side"] == "short"
    assert out["mirror_summary"] is not None
    assert len(out["primary"]["rail_distribution"]["points"]) > 20
    # Must serialize strictly with zero NaN or Infinity
    dumped = json.dumps(clean(out), allow_nan=False)
    assert "NaN" not in dumped and "Infinity" not in dumped

    # Extreme short stop > 100% must still succeed with mirror clamped safely
    extreme = simulate_trade_lab(
        asset=asset, profile=profile, side="short", compare_both=True,
        stop_px=mark * 2.2, target_px=mark * 0.5, hold_hours=72.0,
        daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS, book=book,
    )
    assert extreme["mirror"]["plan"]["stop_dist_frac"] == pytest.approx(0.95)


def test_hourly_empirical_replay_and_clock_exit_only_plan() -> None:
    rng = np.random.default_rng(19)
    hour_ms = 3_600_000
    n_bars = 420
    px = 100.0
    rows = []
    for i in range(n_bars):
        ret = float(rng.normal(0.0, 0.008))
        o = px
        c = px * math.exp(ret)
        h = max(o, c) * (1.0 + abs(float(rng.normal(0.0, 0.004))))
        lo = min(o, c) * (1.0 - abs(float(rng.normal(0.0, 0.004))))
        t = (NOW_MS - (NOW_MS % hour_ms)) - (n_bars + 1 - i) * hour_ms
        rows.append({"open_time_ms": t, "open": o, "high": h, "low": lo, "close": c, "volume": 1e5})
        px = c
    hourly = pd.DataFrame(rows)
    asset = dataclasses.replace(_make_perp("SOL", px, max_leverage=20), funding_hourly=0.0)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)

    # Clock-exit-only trade (target_px=None, target_r=None) on 24h horizon
    out = simulate_trade_lab(
        asset=asset, profile=profile, side="long", compare_both=False,
        stop_pct=0.04, target_px=None, target_r=None, hold_hours=24.0,
        hourly=hourly, asof_ms=NOW_MS,
    )
    emp = out["primary"]["models"]["empirical"]
    assert emp["available"] is True and emp["bar_interval"] == "1h"
    assert emp["all_history"]["p_target"] == 0.0
    assert emp["all_history"]["p_stop"] + emp["all_history"]["p_liq"] + emp["all_history"]["p_time_exit"] == pytest.approx(1.0)
    mc = out["primary"]["models"]["monte_carlo"]["zero_drift"]
    assert mc["p_target"] == 0.0
    assert mc["p_stop"] + mc["p_liq"] + mc["p_time_exit"] == pytest.approx(1.0)
    assert out["primary"]["required_edge"]["breakeven_win_rate"] is None
    assert out["primary"]["required_edge"]["breakeven_drift_pct"] is not None
    assert out["mirror"] is None

