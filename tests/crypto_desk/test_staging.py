"""Offline tests for `src.crypto_desk.staging` (leverage + carry ticket builder)."""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, Optional

import pytest

from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import CarryOpportunity, LeverageShout, scan_funding_carry
from src.crypto_desk.staging import (
    HARD_GATES,
    BookState,
    OpenExposure,
    build_carry_ticket,
    build_leverage_ticket,
    round_perp_px,
    round_size,
)
from tests.crypto_desk.test_phase3_audit import ASOF, _momentum_shout, _spot
from tests.crypto_desk.test_scanners import _make_deep_book, _make_perp, _make_thin_book

PROFILE = CryptoProfile()


def _case(**shout_over: Any) -> Dict[str, Any]:
    shout: LeverageShout = _momentum_shout()
    asset: PerpAssetContext = dataclasses.replace(_make_perp(shout.coin, shout.entry_px), sz_decimals=1)
    book: L2BookSnapshot = _make_deep_book(shout.coin, shout.entry_px)
    if shout_over:
        shout = dataclasses.replace(shout, **shout_over)
    return {"shout": shout, "asset": asset, "profile": PROFILE, "book_state": BookState(equity_usd=10_000.0),
            "l2_book": book, "now_ms": ASOF + 60_000}


# ── Hyperliquid tick and lot rules ────────────────────────────────────────

@pytest.mark.parametrize("px,szd,side,expected", [
    (60123.456, 5, "down", 60123.0),   # five significant figures
    (60123.456, 5, "up", 60124.0),
    (123456.7, 5, "down", 123456.0),   # integer prices are always allowed
    (1.234567, 1, "down", 1.2345),     # five significant figures
    (0.0123456, 0, "down", 0.012345),  # at most 6 - szDecimals decimals
    (0.0123456, 2, "up", 0.0124),
])
def test_perp_price_rounding_follows_hyperliquid_tick_rules(px: float, szd: int, side: str, expected: float) -> None:
    assert round_perp_px(px, szd, side) == pytest.approx(expected, rel=1e-12)


def test_size_rounds_down_so_a_ticket_never_exceeds_its_risk() -> None:
    assert round_size(1.2399, 2) == pytest.approx(1.23)
    assert round_size(0.3, 1) == pytest.approx(0.3)   # binary 0.3 must not floor to 0.2
    assert round_size(7.99, 0) == 7.0


# ── Ticket construction ───────────────────────────────────────────────────

def test_maker_ladder_is_post_only_valid_and_between_stop_and_touch() -> None:
    c = _case()
    t = build_leverage_ticket(**c)
    assert t.order_mode == "maker_alo" and len(t.rungs) == 3
    prices = [r.px for r in t.rungs]
    assert prices == sorted(prices, reverse=True)
    assert all(t.stop_px < p < c["l2_book"].best_ask for p in prices)
    assert prices[0] <= c["l2_book"].best_bid
    assert sum(r.frac for r in t.rungs) == pytest.approx(1.0, abs=0.02)
    for r in t.rungs:
        assert round_size(r.qty, c["asset"].sz_decimals) == r.qty
        assert round_perp_px(r.px, c["asset"].sz_decimals, "down") == r.px


def test_short_ladder_rests_above_the_touch_and_below_the_stop() -> None:
    c = _case()
    s = c["shout"]
    e = s.entry_px
    c["shout"] = dataclasses.replace(s, side="short", stop_px=e * (2.0 - s.stop_px / e), target_px=e * 0.9)
    t = build_leverage_ticket(**c)
    prices = [r.px for r in t.rungs]
    assert prices == sorted(prices)
    assert all(c["l2_book"].best_bid < p < t.stop_px for p in prices)


def test_loss_at_stop_including_fees_and_slippage_stays_inside_the_risk_budget() -> None:
    t = build_leverage_ticket(**_case())
    loss = sum(r.qty * (r.px - t.stop_px) for r in t.rungs)
    assert loss < t.risk_usd <= PROFILE.bankroll_usd * PROFILE.risk_per_trade_pct / 100.0 + 1e-6


def test_risk_scales_with_book_equity_not_the_profile_starting_bankroll() -> None:
    c = _case()
    full = build_leverage_ticket(**c)
    c["book_state"] = BookState(equity_usd=5_000.0)
    half = build_leverage_ticket(**c)
    assert half.risk_usd == pytest.approx(full.risk_usd / 2, rel=0.02)


def test_taker_ticket_is_one_marketable_rung_at_book_vwap() -> None:
    c = _case()
    t = build_leverage_ticket(**c, order_mode="taker")
    assert len(t.rungs) == 1
    assert t.rungs[0].px >= c["l2_book"].best_ask


def test_momentum_ticket_has_a_clock_exit_and_no_profit_target() -> None:
    c = _case()
    t = build_leverage_ticket(**c)
    assert t.target_px is None
    assert t.time_exit_ms == c["now_ms"] + 120 * 3_600_000
    with_tp = dataclasses.replace(c["shout"], metrics={**c["shout"].metrics,
                                  "exit_plan": {"take_profit": True, "time_exit_hours": 48.0}})
    t2 = build_leverage_ticket(**{**c, "shout": with_tp})
    assert t2.target_px is not None and t2.target_px > t2.ref_px


# ── Gates ─────────────────────────────────────────────────────────────────

def _gates(**over: Any) -> Any:
    c = {**_case(), **over}
    return build_leverage_ticket(**c)


def test_clean_signal_produces_a_stageable_ticket() -> None:
    t = _gates()
    assert t.gates == () and t.stageable


def test_requested_leverage_that_breaks_the_liquidation_buffer_is_a_hard_gate() -> None:
    t = _gates(leverage=10.0)
    assert "LIQ_TRAP" in t.gates and not t.stageable
    assert "LIQ_TRAP" in HARD_GATES
    assert t.stop_to_liq_ratio < 3.0


def test_stale_moved_and_crossed_signals_are_gated() -> None:
    c = _case()
    assert "STALE_SIGNAL" in _gates(now_ms=ASOF + 31 * 60_000).gates
    s: LeverageShout = c["shout"]
    moved_px = s.entry_px + 0.5 * (s.entry_px - s.stop_px)
    moved = {"asset": _make_perp(s.coin, moved_px), "l2_book": _make_deep_book(s.coin, moved_px)}
    assert "PRICE_MOVED" in _gates(**moved).gates
    crossed_px = s.stop_px * 0.99
    crossed = _gates(asset=_make_perp(s.coin, crossed_px), l2_book=_make_deep_book(s.coin, crossed_px))
    assert "STOP_CROSSED" in crossed.gates and crossed.rungs == ()


def test_heat_daily_loss_duplicate_and_gross_exposure_gates() -> None:
    s: LeverageShout = _case()["shout"]
    assert "PORTFOLIO_HEAT" in _gates(book_state=BookState(equity_usd=10_000.0, open_risk_usd=1_000.0)).gates
    assert "DAILY_LOSS_LIMIT" in _gates(book_state=BookState(equity_usd=10_000.0, daily_pnl_usd=-600.0)).gates
    dup = BookState(equity_usd=10_000.0, exposures=(OpenExposure(s.coin, "long", 500.0, 50.0),))
    assert "DUPLICATE_POSITION" in _gates(book_state=dup).gates
    gross = BookState(equity_usd=10_000.0, exposures=(OpenExposure("ETH", "short", 29_900.0, 50.0),))
    assert "GROSS_EXPOSURE_CAP" in _gates(book_state=gross).gates


def test_same_direction_crowding_warns_because_alts_move_with_bitcoin() -> None:
    crowded = BookState(equity_usd=10_000.0, open_risk_usd=500.0,
                        exposures=(OpenExposure("ETH", "long", 5_000.0, 500.0),))
    t = _gates(book_state=crowded)
    assert any("correlated" in w.lower() for w in t.warnings)


def test_thin_book_is_gated_and_missing_book_is_disclosed() -> None:
    s: LeverageShout = _case()["shout"]
    assert "ILLIQUID_BOOK" in _gates(l2_book=_make_thin_book(s.coin, s.entry_px)).gates
    no_book = _gates(l2_book=None)
    assert "NO_L2_BOOK" in no_book.gates


def test_policy_gates_carry_over_and_size_gates_are_recomputed() -> None:
    t = _gates(**_case(gates=("STRATEGY_DEAD", "MACRO_HEDGED_ONLY", "PORTFOLIO_HEAT"), validation_status="DEAD"))
    assert {"STRATEGY_DEAD", "MACRO_HEDGED_ONLY"} <= set(t.gates)
    assert "PORTFOLIO_HEAT" not in t.gates


def test_breakeven_hours_when_paid_and_edge_life_when_paying() -> None:
    c = _case()
    paid = build_leverage_ticket(**{**c, "asset": dataclasses.replace(c["asset"], funding_hourly=-0.0001)})
    assert paid.carry_breakeven_hours is not None and paid.edge_life_hours is None
    assert paid.carry_breakeven_hours == pytest.approx(paid.round_trip_cost_bps / 1.0, rel=1e-6)  # 1 bp/hour income
    paying = build_leverage_ticket(**{**c, "asset": dataclasses.replace(c["asset"], funding_hourly=0.0001)})
    assert paying.carry_breakeven_hours is None and paying.edge_life_hours is not None


def test_checklist_and_summary_state_every_number_needed_to_place_the_order() -> None:
    t = build_leverage_ticket(**_case())
    assert all(isinstance(ok, bool) and label for label, ok, _ in t.checklist)
    for token in (t.coin, "LONG", "stop", "liq", "isolated"):
        assert token.lower() in t.summary_text.lower()


# ── Carry tickets ─────────────────────────────────────────────────────────

def _carry(spot_px: Optional[float] = 1.999, **kw: Any) -> Any:
    asset = dataclasses.replace(_make_perp("PUMP", 2.0, funding_apr=0.90), sz_decimals=0)
    spots = [dataclasses.replace(_spot("PUMP", spot_px, vlm=5e6), sz_decimals=1)] if spot_px else []
    opp: CarryOpportunity = scan_funding_carry({"PUMP": asset}, spots, asof_ms=ASOF)[0]
    args: Dict[str, Any] = dict(opp=opp, asset=asset, spot=spots[0] if spots else None, profile=PROFILE,
                                book_state=BookState(equity_usd=10_000.0), now_ms=ASOF + 60_000)
    args.update(kw)
    return build_carry_ticket(**args)


def test_carry_ticket_legs_are_delta_neutral_after_lot_rounding() -> None:
    t = _carry()
    assert t.perp_qty == round_size(t.perp_qty, 0)
    assert t.spot_qty == pytest.approx(t.perp_qty * 1.0)
    assert t.capital_usd <= 10_000.0 + 1e-6
    assert t.capital_usd == pytest.approx(t.spot_qty * t.spot_px + t.perp_margin_usd)


def test_carry_ticket_states_the_margin_top_up_price_before_liquidation() -> None:
    t = _carry()
    assert t.perp_px < t.rebalance_px < t.perp_liq_px


def test_cross_venue_carry_is_labelled_and_has_no_invented_spot_price() -> None:
    t = _carry(spot_px=None)
    assert t.spot_venue.startswith("CROSS_VENUE") and t.spot_px is None
    assert "UNOBSERVED_SPOT_PRICE" in t.gates


def test_carry_gates_follow_the_opportunity_and_the_book() -> None:
    assert "DUPLICATE_POSITION" in _carry(book_state=BookState(
        equity_usd=10_000.0, exposures=(OpenExposure("PUMP", "carry", 1_000.0, 0.0),))).gates
    assert "STALE_SIGNAL" in _carry(now_ms=ASOF + 3_600_000).gates
