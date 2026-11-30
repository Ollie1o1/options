"""Regression tests for the 2026-11-30 live audit of Phases 2-3 (each one reproduced a real defect)."""
from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import validation as validation_mod
from src.crypto_desk.db import init_db, insert_oi_snapshots
from src.crypto_desk.feeds import get_historical_oi
from src.crypto_desk.hyperliquid import SpotAssetContext, match_spot_for_perp
from src.crypto_desk.pred_bridge import assess_macro_catalyst_throttle
from src.crypto_desk.pricing import FeeSchedule, HOURS_PER_YEAR, compute_net_ev
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import (
    HORIZON_HOURS,
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    _compute_oi_change_window,
    credited_funding_hours,
    drop_incomplete_bars,
    run_all_playbooks,
    scan_funding_carry,
    scan_neg_funding_squeeze,
    scan_oi_washout,
    scan_xsect_momentum,
    shrink_oos_edge_bps,
)
from src.crypto_desk.validation import (
    BacktestCostModel,
    assign_validation_tier,
    backtest_playbook,
)
from tests.crypto_desk.test_scanners import (
    _make_btc_bull_candles,
    _make_daily_candles,
    _make_perp,
    _make_washout_4h_candles,
)
from tests.crypto_desk.test_validation import _make_daily_series, _make_hourly_funding

ASOF = 1_760_000_000_000


def _spot(base: str, px: float, *, vlm: float = 5_000_000.0, idx: int = 9) -> SpotAssetContext:
    return SpotAssetContext(
        pair_name=f"@{idx}", display_pair=f"{base}/USDC", base_token=base, canonical_coin=base,
        quote_token="USDC", spot_index=idx, asset_id=10_000 + idx, sz_decimals=2, mark_px=px, mid_px=px,
        prev_day_px=px, day_ntl_vlm=vlm, day_base_vlm=vlm / px, circulating_supply=1.0, is_canonical=False,
    )


def _momentum_shout() -> Any:
    candles = {
        "BTC": _make_btc_bull_candles(),
        "AAA": _make_daily_candles(60, 10.0, 0.02, seed=3),
        "BBB": _make_daily_candles(60, 10.0, 0.001, seed=4),
    }
    assets = {c: _make_perp(c, float(df["close"].iloc[-1])) for c, df in candles.items()}
    return next(s for s in scan_xsect_momentum(assets, candles, asof_ms=ASOF) if s.side == "long")


# ── A1: same-ticker imposter spot tokens ──────────────────────────────────

def test_spot_match_rejects_imposter_token_whose_price_does_not_track_the_perp() -> None:
    fake, real = _spot("TRUMP", 0.00044, vlm=9e9, idx=9), _spot("TRUMP", 0.7012, idx=10)
    assert match_spot_for_perp("TRUMP", [fake], perp_px=0.70188) is None
    assert match_spot_for_perp("TRUMP", [fake, real], perp_px=0.70188) is real


def test_carry_never_prices_basis_against_an_imposter_spot_even_when_it_is_liquid() -> None:
    perp = _make_perp("TRUMP", 0.70188, funding_apr=0.60)
    opp = scan_funding_carry({"TRUMP": perp}, [_spot("TRUMP", 0.00044, vlm=9e7)], asof_ms=ASOF)[0]
    assert opp.spot_venue_tag.startswith("CROSS_VENUE_SPOT")
    assert opp.spot_perp_basis_bps == 0.0
    assert opp.spot_pair is None


# ── A5: profile fee tier ──────────────────────────────────────────────────

def test_fee_schedule_honours_profile_volume_tier_and_staking_discount() -> None:
    t0 = FeeSchedule.for_profile(CryptoProfile())
    assert (t0.effective_perp_maker, t0.effective_perp_taker) == pytest.approx((0.00015, 0.00045))
    t2 = FeeSchedule.for_profile(CryptoProfile(hl_fee_tier=2, hl_staking_discount_pct=10.0))
    assert t2.effective_perp_taker == pytest.approx(0.00035 * 0.9)
    assert t2.effective_perp_maker == pytest.approx(0.00008 * 0.9)
    assert t2.effective_spot_taker == pytest.approx(0.00050 * 0.9)
    assert FeeSchedule.for_profile(CryptoProfile(hl_fee_tier=6)).effective_perp_maker == 0.0


# ── A6: maker EV must pay taker + slippage on the stop-out path ───────────

def test_maker_net_ev_charges_taker_exit_and_slippage_on_the_stopped_fraction() -> None:
    base: Dict[str, Any] = dict(
        side="long", notional_usd=10_000.0, expected_move_frac=0.01, hold_hours=0.0,
        hourly_funding_rate=0.0, exit_slippage_bps=20.0,
    )
    never = compute_net_ev(**base)
    often = compute_net_ev(**base, stop_exit_prob=0.6)
    # 60% of exits pay (4.5 - 1.5) bps more in fees plus 20 bps slippage = 13.8 bps of $10k = $13.80
    assert never.maker_net_ev_usd - often.maker_net_ev_usd == pytest.approx(13.80)
    assert often.taker_net_ev_usd == pytest.approx(never.taker_net_ev_usd)


def test_shout_ev_gate_uses_the_blended_maker_exit_cost() -> None:
    shout = _momentum_shout()
    assert shout.net_ev.stop_exit_prob == pytest.approx(1.0 - shout.metrics["assumed_win_rate"])
    assert shout.net_ev.maker_slippage_usd > 0.0


# ── Funding extrapolation: tailwinds decay, costs do not ──────────────────

def test_favourable_funding_is_credited_with_decay_and_adverse_funding_in_full() -> None:
    assert credited_funding_hours(96.0, favourable=False) == 96.0
    credit = credited_funding_hours(96.0, favourable=True)
    assert credit == pytest.approx((24.0 / math.log(2.0)) * (1.0 - 2.0 ** (-4.0)))
    assert credited_funding_hours(1.0, favourable=True) < 1.0


def test_squeeze_ev_does_not_extrapolate_extreme_negative_funding_over_the_whole_hold() -> None:
    candles = {"BTC": _make_btc_bull_candles(), "XMR": _make_daily_candles(80, 100.0, 0.012, seed=9)}
    assets = {
        c: _make_perp(c, float(df["close"].iloc[-1]), funding_apr=(-2.86 if c == "XMR" else 0.1))
        for c, df in candles.items()
    }
    shout = scan_neg_funding_squeeze(assets, candles, btc_regime_override="bull", asof_ms=ASOF)[0]
    full_hold_credit = 2.86 / HOURS_PER_YEAR * shout.horizon_hours
    assert 0.0 < -shout.net_ev.funding_cost_frac < 0.5 * full_hold_credit


# ── A7: profile liquidity floors drive the desk universe ──────────────────

def test_run_all_playbooks_uses_profile_liquidity_floors_by_default() -> None:
    assets = {
        "BTC": _make_perp("BTC", 60_000.0, day_ntl_vlm=2e9, open_interest_usd=1e9),
        "MID": _make_perp("MID", 2.0, day_ntl_vlm=6e6, open_interest_usd=2e6),
    }
    kwargs: Dict[str, Any] = dict(
        assets=assets, spot_contexts=[], candles_by_coin={}, validation_tiers={}, asof_ms=ASOF
    )
    assert run_all_playbooks(**kwargs, profile=CryptoProfile()).universe_size == 2
    strict = CryptoProfile(min_24h_volume_usd=10e6, min_oi_usd=5e6)
    assert run_all_playbooks(**kwargs, profile=strict).universe_size == 1


# ── A11: noisy OOS means must not become confident EV ─────────────────────

def test_oos_edge_shrinks_toward_zero_by_its_standard_error() -> None:
    assert shrink_oos_edge_bps(100.0, 200.0) == 0.0                  # noise: SE exceeds the mean
    assert shrink_oos_edge_bps(100.0, 50.0) == pytest.approx(75.0)   # 100 * (1 - (50/100)^2)
    assert shrink_oos_edge_bps(-40.0, 10.0) == -40.0                 # losses are never shrunk away
    assert shrink_oos_edge_bps(100.0, None) == pytest.approx(75.0)   # unknown SE: 25% haircut


# ── A14: a 4h reclaim needs a completed 4h bar ────────────────────────────

def test_drop_incomplete_bars_removes_only_the_bar_still_forming() -> None:
    df = _make_daily_candles(5, 10.0, 0.0, end_ms=ASOF)
    assert len(drop_incomplete_bars(df, ASOF + 86_400_000)) == 5
    assert len(drop_incomplete_bars(df, ASOF + 86_399_999)) == 4
    assert len(drop_incomplete_bars(df, ASOF)) == 4


def test_washout_ignores_reclaim_on_a_bar_that_has_not_closed() -> None:
    candles = _make_washout_4h_candles(ASOF, reclaim=True)
    last_open = int(candles["open_time_ms"].iloc[-1])
    closed_at = last_open + 4 * 3_600_000
    times = pd.DatetimeIndex(candles.index)
    levels = np.full(len(candles), 100.0)
    levels[-2:] = 80.0
    oi = pd.DataFrame({"oi_base": levels}, index=times)
    px = float(candles["close"].iloc[-1])
    assets = {"SOL": _make_perp("SOL", px, funding_apr=-0.05), "BTC": _make_perp("BTC", 60_000.0)}
    run: Dict[str, Any] = dict(
        oi_history_by_coin={"SOL": {"source": "hyperliquid", "is_proxy": False, "df": oi}},
        btc_regime_override="chop",
    )
    assert len(scan_oi_washout(assets, {"SOL": candles}, asof_ms=closed_at, **run)) == 1
    assert scan_oi_washout(assets, {"SOL": candles}, asof_ms=closed_at - 60_000, **run) == []


# ── A17: live horizons equal the horizons that were validated ─────────────

def test_live_shout_horizons_match_the_backtested_holding_periods() -> None:
    def default(fn: Any, name: str) -> float:
        return float(inspect.signature(fn).parameters[name].default)

    v = validation_mod
    assert HORIZON_HOURS[PLAYBOOK_OI_WASHOUT] == default(v._run_oi_washout_window, "hold_days") * 24.0
    assert HORIZON_HOURS[PLAYBOOK_NEG_FUNDING_SQUEEZE] == default(v._run_neg_funding_squeeze_window, "hold_days") * 24.0
    assert HORIZON_HOURS[PLAYBOOK_XSECT_MOMENTUM] == default(v._run_xsect_momentum_window, "rebalance_days") * 24.0
    for fn, pid in (
        (scan_oi_washout, PLAYBOOK_OI_WASHOUT),
        (scan_neg_funding_squeeze, PLAYBOOK_NEG_FUNDING_SQUEEZE),
        (scan_xsect_momentum, PLAYBOOK_XSECT_MOMENTUM),
    ):
        assert default(fn, "horizon_hours") == HORIZON_HOURS[pid]


def test_momentum_exit_plan_matches_backtest_with_no_profit_target() -> None:
    assert _momentum_shout().metrics["exit_plan"] == {"take_profit": False, "time_exit_hours": 120.0}


# ── A21: short OI history is not a 4h-24h deleveraging window ─────────────

def test_oi_change_window_is_unavailable_until_history_spans_the_minimum_window() -> None:
    idx = pd.date_range(pd.Timestamp(ASOF - 3_600_000, unit="ms", tz="UTC"), periods=30, freq="2min")
    ser = pd.Series(np.linspace(100.0, 80.0, 30), index=idx)
    assert _compute_oi_change_window(ser, asof_ms=ASOF) is None


def test_native_oi_needs_a_day_of_span_before_it_replaces_the_proxy(tmp_path: Path) -> None:
    db = str(tmp_path / "m.db")
    init_db(db)
    insert_oi_snapshots(
        [{"coin": "SOL", "ts_ms": ASOF - i * 60_000, "oi_base": 1.0, "oi_usd": 1.0} for i in range(40)],
        venue="hyperliquid", db_path=db,
    )
    bybit = {
        "retCode": 0,
        "result": {"list": [
            {"timestamp": str(ASOF - 14_400_000), "openInterest": "10"},
            {"timestamp": str(ASOF), "openInterest": "9"},
        ]},
    }
    res = get_historical_oi(
        "SOL", days=7, end_ms=ASOF, coinalyze_api_key="", db_path=db, get_transport=lambda *a: bybit
    )
    assert res["source"] == "bybit_proxy"


# ── B1: no macro data must not mean "all clear" ───────────────────────────

def test_macro_throttle_fails_closed_to_half_size_without_quotes() -> None:
    m = assess_macro_catalyst_throttle([], now_ms=ASOF)
    assert (m.posture, m.leverage_multiplier, m.data_status) == ("HALF_SIZE", 0.5, "DEGRADED")
    assert m.binary_catalyst_risk is False


# ── A2/A3/A18: carry backtest honesty ─────────────────────────────────────

def _carry_inputs(premium_fn: Any = None) -> Dict[str, Any]:
    start, n = 1_749_945_600_000, 110
    candles = {
        c: _make_daily_series(n, start, start_px=100.0, returns=np.zeros(n), daily_dollar_vlm=np.full(n, 6e7))
        for c in ("BTC", "AAA")
    }
    funding: Dict[str, pd.DataFrame] = {}
    for c in candles:
        apr = 0.80 if c == "AAA" else 0.05
        f = _make_hourly_funding(n, start, lambda h, _apr=apr: _apr / HOURS_PER_YEAR)
        if premium_fn is not None:
            f["premium"] = [premium_fn(h) for h in range(len(f))]
        funding[c] = f
    return {"candles_by_coin": candles, "funding_by_coin": funding}


def test_carry_backtest_charges_dex_costs_unless_the_coin_has_native_spot() -> None:
    inp = _carry_inputs()
    dex = backtest_playbook(PLAYBOOK_FUNDING_CARRY, **inp)
    native = backtest_playbook(PLAYBOOK_FUNDING_CARRY, **inp, playbook_kwargs={"hl_spot_coins": {"AAA"}})
    cm = BacktestCostModel()
    assert dex.trades and native.trades
    assert dex.trades[0].maker_cost_ret == pytest.approx(cm.carry_costs(6e7, hl_native_spot=False)[0])
    assert native.trades[0].maker_cost_ret == pytest.approx(cm.carry_costs(6e7, hl_native_spot=True)[0])
    assert dex.trades[0].maker_cost_ret > 3 * native.trades[0].maker_cost_ret


def test_carry_backtest_books_basis_widening_as_a_loss() -> None:
    flat = backtest_playbook(PLAYBOOK_FUNDING_CARRY, **_carry_inputs(lambda h: 0.001))
    widening = backtest_playbook(PLAYBOOK_FUNDING_CARRY, **_carry_inputs(lambda h: 0.00001 * h))
    assert all(t.gross_price_ret == pytest.approx(0.0, abs=1e-12) for t in flat.trades)
    t = widening.trades[0]
    hours = (t.exit_ts_ms - t.entry_ts_ms) / 3_600_000
    assert t.gross_price_ret == pytest.approx(-0.00001 * hours, rel=1e-6)
    assert t.gross_total_ret == pytest.approx(t.gross_price_ret + t.funding_pnl_ret)
    assert widening.windows[0].gross_return_pct < flat.windows[0].gross_return_pct


# ── A4: maker-only or insignificant edges are not leads ───────────────────

_STRONG: Dict[str, Any] = dict(
    oos_windows=10, oos_passing_maker=8, net_sharpe_maker=1.6, avg_net_bps_maker=40.0, stress2x_sharpe_maker=1.4,
    avg_stress2x_bps_maker=37.0, max_drawdown_pct_maker=12.0, total_trades=80, oos_passing_stress2x_maker=8,
)


def test_lead_requires_positive_taker_ev_and_a_significant_daily_return_series() -> None:
    ok = assign_validation_tier(**_STRONG, avg_net_bps_taker=20.0, net_tstat_maker=2.1)
    assert ok[0] == "LEAD"
    maker_only = assign_validation_tier(**_STRONG, avg_net_bps_taker=-1.0, net_tstat_maker=2.1)
    assert maker_only[0] == "SPECULATIVE" and "MAKER_ONLY_EDGE" in maker_only[1]
    noisy = assign_validation_tier(**_STRONG, avg_net_bps_taker=20.0, net_tstat_maker=1.2)
    assert noisy[0] == "SPECULATIVE" and "NOT_SIGNIFICANT" in noisy[1]


def test_report_exposes_daily_tstat_and_clustered_price_edge_se() -> None:
    n, start = 160, 1_749_945_600_000
    rng = np.random.default_rng(5)
    drifts = {"BTC": 0.001, "AAA": 0.006, "BBB": -0.006, "CCC": 0.0}
    candles = {
        c: _make_daily_series(
            n, start, start_px=50.0, returns=d + rng.normal(0, 0.02, n), daily_dollar_vlm=np.full(n, 6e7)
        )
        for c, d in drifts.items()
    }
    funding = {c: _make_hourly_funding(n, start, lambda h: 0.1 / HOURS_PER_YEAR) for c in candles}
    rep = backtest_playbook(PLAYBOOK_XSECT_MOMENTUM, candles, funding)
    assert rep.oos_days > 100
    assert rep.net_tstat_maker == pytest.approx(rep.net_sharpe_maker * math.sqrt(rep.oos_days / 365.0), rel=1e-9)
    by_entry: Dict[int, List[float]] = {}
    for t in rep.trades:
        by_entry.setdefault(t.entry_ts_ms, []).append(t.gross_price_ret * 1e4)
    means = np.array([np.mean(v) for v in by_entry.values()])
    assert len(means) > 5
    assert rep.se_gross_price_bps == pytest.approx(means.std(ddof=1) / math.sqrt(len(means)), rel=1e-9)


# ── B2: a contract far past the last Deribit expiry cannot be actionable ──

@pytest.mark.parametrize("ratio,expect_tag", [(1.1, False), (1.4, True)])
def test_deep_long_extrapolation_is_suppressed(ratio: float, expect_tag: bool) -> None:
    from src.crypto_desk import pred_bridge as bridge

    strikes = [40_000.0, 50_000.0, 55_000.0, 60_000.0, 65_000.0, 70_000.0, 80_000.0, 100_000.0]
    day = 86_400_000
    chain = pd.DataFrame([
        {"strike": k, "type": side, "underlying_price": 60_000.0, "mark_iv": 0.5,
         "expiration_timestamp_ms": ASOF + dte * day, "dte": float(dte)}
        for dte in (30, 100) for k in strikes for side in ("call", "put")
    ])
    surface = bridge.build_deribit_surface(chain, currency="BTC", now_ms=ASOF, spot_px=60_000.0, iv_is_percent=False)
    contract = bridge.PredMarketContract(
        venue="polymarket", market_id="x", series_or_tag="btc", category="crypto", title="Bitcoin hits $100k",
        underlying="BTC", yes_bid=0.89, yes_ask=0.91, spread=0.02, mid=0.90, prev_mid=None, shift_24h=None,
        shift_source="none", volume_24h=None, open_interest=None, expiration_iso=None,
        expiration_ms=int(ASOF + 100 * ratio * day), rule_type="ONE_TOUCH_UPPER", strike_low=100_000.0, strike_high=None,
    )
    sig = bridge.scan_pred_vs_deribit([contract], {"BTC": surface}, now_ms=ASOF).signals[0]
    assert ("DEEP_LONG_EXTRAP" in sig.tags) is expect_tag
    assert sig.actionable is (not expect_tag)
