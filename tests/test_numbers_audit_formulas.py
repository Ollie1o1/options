"""Formula and wording errors found in the 2026-12-24 numbers audit: each test fails on the code as it was then.

Every figure here is made up or worked out by hand; none is market data.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pandas as pd
import pytest

from src import portfolio_risk
from src.utils import bs_call, bs_put, is_short_position


# ── Check an idea: ranges, cost figure, evidence ───────────────────────────

def test_a_hold_in_calendar_days_is_scaled_to_trading_sessions() -> None:
    from src.decision_hub.scenarios import hold_sigma

    assert hold_sigma(0.20, 365) == pytest.approx(0.20)                              # a year holds 252 sessions, not 365
    assert hold_sigma(0.20, 30) == pytest.approx(0.20 * math.sqrt(30 / 365))
    assert hold_sigma(0.20, 1) == pytest.approx(0.20 / math.sqrt(252))               # never less than one full session
    assert hold_sigma(0.60, 7, sessions_per_year=365.0) == pytest.approx(0.60 * math.sqrt(7 / 365))


def test_the_one_sigma_column_is_not_widened_for_a_calm_fund() -> None:
    from src.decision_hub.scenarios import build_equity_scenario_matrix

    m = build_equity_scenario_matrix(symbol="SGOV", direction="bull", spot_px=100.0, sigma_annual=0.01, horizon_days=3)
    ends = [float(c["price"]) for c in m["columns"]]
    assert max(abs(px / 100.0 - 1.0) for px in ends) < 0.005                # the outer columns were 4% away or more


def test_the_cost_figure_means_the_same_for_every_vehicle() -> None:
    from src.decision_hub.scenarios import cost_drag

    assert cost_drag(10.0, -10.0, 100.0) == pytest.approx(10.0)                      # shares: only the round trip
    assert cost_drag(10.0, -40.0, 100.0) == pytest.approx(40.0)                      # a long option also loses its decay
    assert cost_drag(10.0, +25.0, 100.0) == pytest.approx(10.0)                      # a credit earns decay, still pays to trade
    assert cost_drag(10.0, -10.0, 0.0) == 100.0 and cost_drag(500.0, -10.0, 100.0) == 100.0


def test_a_core_sleeve_target_is_not_a_holding() -> None:
    from src.topdown.portfolio_fit import is_target_only

    assert is_target_only("core sleeve (target)") and not is_target_only("core sleeve")


def test_a_warning_list_is_an_argument_against_buying() -> None:
    from src.topdown.lenses import LensRow, lens_hit_sides

    def listed(lens_id: str, title: str, *rows: LensRow) -> Any:
        return SimpleNamespace(lens=SimpleNamespace(id=lens_id, title=title, label="WATCHLIST"), rows=list(rows))

    def row(side: str) -> LensRow:
        return LensRow(ticker="AAA", sector_etf=None, why="", metric_label="m", metric=0.0, side=side)

    sides = lens_hit_sides("AAA", [listed("pullbacks", "Pullbacks", row("neutral")), listed("avoid", "Avoid", row("bear")),
                                   listed("mixed", "Mixed", row("bull"), row("bear"))])
    assert [sides[(t, "WATCHLIST")] for t in ("Pullbacks", "Avoid", "Mixed")] == ["bull", "bear", "neutral"]


def _find(node: Any, key: str) -> Any:
    """The first value stored under `key` anywhere in a nested result."""
    if not isinstance(node, dict):
        return None
    return node[key] if key in node else next((v for v in (_find(c, key) for c in node.values()) if v is not None), None)


# ── Crypto ─────────────────────────────────────────────────────────────────

def _hourly(n: int = 720, sd: float = 0.012) -> pd.DataFrame:
    now = 1_765_000_000_000 // 3_600_000 * 3_600_000
    px = 100.0 * np.exp(np.cumsum(np.random.default_rng(3).normal(0.0, sd, n)))
    t = now - (n + 1) * 3_600_000 + np.arange(n) * 3_600_000
    return pd.DataFrame({"open_time_ms": t, "open": px, "high": px, "low": px, "close": px})


@pytest.mark.parametrize("side,stop,target", [("long", 97.0, 109.0), ("short", 103.0, 91.0)])
def test_with_no_edge_a_long_and_a_short_both_expect_to_lose_the_fees(side: str, stop: float, target: float) -> None:
    from src.crypto_desk import plan_card as pc

    card = pc.build_plan_card(
        pc.PlanInputs(coin="BTC", side=side, entry=100.0, stop=stop, target=target, hold_hours=168.0, risk_pct=0.5, equity_usd=10_000.0),
        hourly=_hourly(), now_ms=1_765_000_000_000 // 3_600_000 * 3_600_000, n_paths=8000)
    assert _find(card, "expected_r") < 0
    assert abs(_find(card, "gross_r_paths")) < 0.12                                         # the paths themselves favour neither side


def _macro(days_out: float, shift: float) -> Any:
    from src.crypto_desk.pred_bridge import PredMarketContract

    now = 1_760_000_000_000
    return PredMarketContract(
        venue="kalshi", market_id="KXCPI-X", series_or_tag="KXCPI", category="macro", title="CPI above 0.1%", underlying=None,
        yes_bid=0.62, yes_ask=0.64, spread=0.02, mid=0.63, prev_mid=0.63 - shift, shift_24h=shift, shift_source="kalshi_prev_book",
        volume_24h=1000.0, open_interest=5000.0, expiration_iso=None, expiration_ms=now + int(days_out * 86_400_000),
        rule_type="MACRO_BINARY", strike_low=None, strike_high=None)


def test_a_jump_in_a_market_ten_months_out_does_not_stop_trading() -> None:
    from src.crypto_desk.pred_bridge import assess_macro_catalyst_throttle as assess

    assert assess([_macro(320, 0.265)], now_ms=1_760_000_000_000).posture == "DEPLOY"
    assert assess([_macro(20, 0.265)], now_ms=1_760_000_000_000).posture == "HEDGED_ONLY"


def test_fed_days_of_2027_follow_the_published_calendar() -> None:
    from src import macro_analyzer

    events = next(v for v in vars(macro_analyzer).values()
                  if isinstance(v, list) and v and isinstance(v[0], dict) and "date" in v[0] and "name" in v[0])
    fed = [e["date"] for e in events if e["name"] == "FOMC" and e["date"].startswith("2027")]
    assert fed == ["2027-01-27", "2027-03-17", "2027-04-28", "2027-06-09", "2027-07-28", "2027-09-15", "2027-10-27", "2027-11-17"]


# ── Option formulas ────────────────────────────────────────────────────────

def _tree(kind: str, S: float, K: float, T: float, r: float, sigma: float, q: float, n: int = 800) -> float:
    h = T / n
    u = math.exp(sigma * math.sqrt(h))
    p = (math.exp((r - q) * h) - 1 / u) / (u - 1 / u)
    disc = math.exp(-r * h)
    sign = 1.0 if kind == "call" else -1.0
    v = np.maximum(sign * (S * u ** (2.0 * np.arange(n + 1) - n) - K), 0.0)
    for step in range(n - 1, -1, -1):
        px = S * u ** (2.0 * np.arange(step + 1) - step)
        v = np.maximum(disc * (p * v[1:] + (1 - p) * v[:-1]), sign * (px - K))
    return float(v[0])


@pytest.mark.parametrize("kind,S,K,q", [("put", 90.0, 100.0, 0.0), ("put", 100.0, 100.0, 0.02), ("call", 110.0, 100.0, 0.08),
                                         ("call", 100.0, 100.0, 0.06)])
def test_american_prices_match_a_binomial_tree(kind: str, S: float, K: float, q: float) -> None:
    from src.utils import baw_american_call, baw_american_put

    fn = baw_american_call if kind == "call" else baw_american_put
    assert float(fn(S, K, 0.5, 0.05, 0.30, q)) == pytest.approx(_tree(kind, S, K, 0.5, 0.05, 0.30, q), abs=0.06)


def test_vanna_allows_for_dividends() -> None:
    from src.utils import bs_vanna

    S, K, T, r, v, q, h = 100.0, 105.0, 1.0, 0.04, 0.25, 0.05, 1e-4

    def delta(vol: float) -> float:
        return (float(bs_call(S + 0.01, K, T, r, vol, q)) - float(bs_call(S - 0.01, K, T, r, vol, q))) / 0.02

    assert float(bs_vanna(S, K, T, r, v, q)) == pytest.approx((delta(v + h) - delta(v - h)) / (2 * h), abs=2e-3)


def test_the_gamma_flip_is_the_crossing_nearest_the_price() -> None:
    from src.utils import nearest_gamma_flip

    net = {80.0: -1.0, 85.0: 2.0, 90.0: -3.0, 95.0: -1.0, 100.0: 5.0, 105.0: 1.0}
    assert nearest_gamma_flip(net, 100.0) == pytest.approx(98.0)                     # cumulative: -1, 1, -2, -3, 2, 3
    assert nearest_gamma_flip({90.0: -1.0, 100.0: -2.0}, 100.0) is None


def test_the_ledgers_credit_spread_names_count_as_short() -> None:
    assert is_short_position("Bull Put") and is_short_position("Bear Call")
    assert not is_short_position("Long Call") and not is_short_position("Bear Put")


# ── Book risk ──────────────────────────────────────────────────────────────

class _Book(portfolio_risk.RiskAggregator):
    def __init__(self, trades: List[dict], **kw: Any) -> None:
        super().__init__(db_path=":memory:", **kw)
        self._trades = trades

    def _load_open_trades(self) -> List[dict]:
        return list(self._trades)

    def _fetch_spot_uncached(self, ticker: str) -> float:
        return 100.0

    def _get_current_iv(self, ticker: str, expiration: str, strike: float, opt_type: str) -> Any:
        return 0.30, "market"


def _spread(**kw: Any) -> dict:
    row = {"ticker": "AAA", "expiration": (dt.date.today() + dt.timedelta(days=45)).isoformat(), "strike": 95.0, "long_strike": 90.0,
           "short_strike": 95.0, "type": "put", "strategy_name": "Bull Put", "quantity": 1.0, "entry_price": 1.2}
    return {**row, **kw}


def test_a_credit_spread_is_not_measured_as_a_naked_put() -> None:
    portfolio_risk.reset_spot_cache()
    greeks = _Book([_spread()]).get_portfolio_greeks(rfr=0.04)
    from src.utils import bs_delta

    T = 45 / 365
    want = -float(bs_delta("put", 100.0, 95.0, T, 0.04, 0.30)) + float(bs_delta("put", 100.0, 90.0, T, 0.04, 0.30))
    assert greeks["portfolio_delta"] == pytest.approx(want, abs=0.02) and want < 0.2


def test_a_spread_with_an_unknown_wing_is_left_out_not_guessed() -> None:
    portfolio_risk.reset_spot_cache()
    assert _Book([_spread(long_strike=None)]).get_portfolio_greeks(rfr=0.04).get("portfolio_delta", 0.0) == pytest.approx(0.0)


# ── Units, unknowns and dates ──────────────────────────────────────────────

def test_a_small_dividend_yield_is_still_a_percentage() -> None:
    """0.08 from the provider is 0.08%. The size test read it as 8% and moved every price that uses it."""
    import inspect

    from src import data_fetching

    src = inspect.getsource(data_fetching)
    assert "dividend_yield > 0.20" not in src and src.count("dividend_yield /= 100.0") == 1


def test_a_cost_that_was_never_recorded_is_not_shown_as_cheap() -> None:
    from src.radar import scanners, schema

    assert scanners.FRICTION_UNKNOWN == schema.FRICTION_UNKNOWN > 1.0


def test_the_newest_vix_wins_whichever_file_holds_it(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.odds import service

    monkeypatch.setenv(service.OFFLINE_ENV, "1")
    (tmp_path / "plumb.json").write_text(json.dumps({"updated_at": "2026-12-20T18:14:24Z", "vix_curve": {"vix": 30.0}}))
    (tmp_path / "rates.json").write_text(json.dumps({"as_of": {"VIXCLS": "2026-12-24"}, "vixcls": 20.0}))
    kw = dict(cache_path=str(tmp_path / "out.json"), plumbing_path=str(tmp_path / "plumb.json"), vol_db=str(tmp_path / "no.db"))
    assert service.refresh_vix_cache(rates_path=str(tmp_path / "rates.json"), **kw) == ("2026-12-24", 20.0)
    # Alone, a file written on a Sunday holds Friday's close, so it is dated Friday.
    assert service.refresh_vix_cache(rates_path=str(tmp_path / "none.json"), **kw) == ("2026-12-18", 30.0)


@pytest.mark.parametrize("when,window", [
    ((2026, 12, 25, 10, 0), "AFTER_HOURS"),            # Christmas Day, a Friday
    ((2026, 12, 24, 14, 0), "AFTER_HOURS"),            # closed at 13:00
    ((2026, 12, 24, 12, 0), "OPTIMAL_OPRA_WINDOW"),
    ((2026, 12, 28, 10, 0), "OPEN_WIDE"),
])
def test_the_option_clock_knows_holidays_and_early_closes(when: Any, window: str) -> None:
    from src.radar.live_options import options_execution_window_guidance

    assert options_execution_window_guidance(dt.datetime(*when))["window"] == window


def test_a_one_day_change_needs_the_day_before(tmp_path: Any) -> None:
    from src.occ_archive import _session_before

    assert _session_before("2026-12-28") == "2026-12-24" and _session_before("2026-12-24") == "2026-12-23"


def test_put_call_parity_still_holds() -> None:
    c, p = float(bs_call(100, 95, 0.5, 0.04, 0.3)), float(bs_put(100, 95, 0.5, 0.04, 0.3))
    assert c - p == pytest.approx(100 - 95 * math.exp(-0.02), abs=1e-9)


# ── Orders: sizes, prices and break-evens a person would act on ─────────────

def _coin_scenarios(side: str = "long", *, risk: float = 200.0, bid: float = 990.0, ask: float = 1010.0, coin: str = "BTC") -> Any:
    """A made-up coin at $50,000 with one at-the-money option quoted in US$ per coin."""
    from src.crypto_desk.vehicle import black76_greeks
    from src.decision_hub.scenarios import build_crypto_scenario_matrix

    kind = "call" if side == "long" else "put"
    sign = 1.0 if side == "long" else -1.0
    delta = black76_greeks(kind, 50_000.0, 50_000.0, 7 / 365, 0.40)["delta"]
    plan = {"side": side, "entry_px": 50_000.0, "stop_px": 50_000.0 * (1 - sign * 0.05), "stop_dist_frac": 0.05, "hold_hours": 72.0,
            "risk_usd": risk, "notional_usd": 4_000.0, "qty": 0.08, "leverage": 2.0, "margin_usd": 2_000.0, "liq_px": None,
            "liq_trap": False, "order_mode": "maker_alo", "side_sign": sign}
    edge = {"funding_cost_usd": 0.0, "funding_is_tailwind": False, "loss_at_stop_usd": risk, "total_friction_usd": 2.0,
            "round_trip_fee_usd": 2.0, "round_trip_slip_usd": 0.0,
            "breakeven_px": 50_010.0, "breakeven_move_frac": 0.0002}
    option = {"label": f"50000 {kind} (7d)", "strike": 50_000.0, "dte_days": 7.0, "iv": 0.40, "contracts": risk / 1_000.0,
              "instrument": "TEST-7D-50000", "option_type": kind, "delta": delta, "forward_px": 50_000.0,
              "premium_usd": ask or 1_000.0, "bid_usd": bid or None, "ask_usd": ask or None, "max_loss_usd": risk,
              "theta_drag_hold_usd": 30.0, "breakeven_px": 51_000.0, "breakeven_move_frac": 0.02}
    sim = {"coin": coin, "rv20": 0.40, "primary": {"plan": plan, "required_edge": edge, "models": {"monte_carlo": {"sigma_view": 0.40}}},
           "vehicles": {"available": True, "verdict": "DERIBIT_OPTION", "long_option": option}}
    m = build_crypto_scenario_matrix(sim_result=sim)
    return m, next(v for v in m["vehicles"] if v["id"] == "deribit_option")


def test_a_coin_option_costs_its_spread_and_a_fee_each_way() -> None:
    _, v = _coin_scenarios()
    assert v["qty"] == pytest.approx(0.1)                                            # sizes step by 0.1 BTC
    assert v["max_loss_usd"] == pytest.approx(0.1 * (1_010.0 + 15.0))                # the ask and one fee of 0.03%
    assert v["cost_usd"] == pytest.approx(0.1 * (20.0 + 15.0 + 15.0))
    assert v["spread_bps"] == pytest.approx(200.0)
    assert min(min(row) for row in v["grid"]) >= -v["max_loss_usd"] - 1e-9


def test_a_coin_option_smaller_than_one_order_is_over_budget_and_not_recommended() -> None:
    m, v = _coin_scenarios(risk=40.0)
    assert v["qty"] == pytest.approx(0.1) and v["over_budget"] is True
    assert m["recommended_id"] != "deribit_option"


def test_the_exit_day_break_even_is_nearer_than_the_one_at_expiry() -> None:
    _, v = _coin_scenarios()
    assert 0.0 < v["breakeven_hold_move_frac"] < v["breakeven_move_frac"]


def _coin_gate(v: Any, direction: str) -> Any:
    from src.decision_hub.gate import evaluate_prebuy_gate

    return evaluate_prebuy_gate(
        asset_class="crypto", symbol="BTC", direction=direction, spot_px=50_000.0, stop_px=47_500.0 if direction == "bull" else 52_500.0,
        target_px=None, horizon_days=3, risk_usd=200.0, equity_usd=10_000.0, selected_vehicle=v, all_vehicles=[v],
        spread_or_slip_bps=v.get("spread_bps"), execution_window_note="", broker="hyperliquid", asof_date=dt.date(2026, 3, 2),
    )


@pytest.mark.parametrize("side,direction", [("long", "bull"), ("short", "bear")])
def test_a_coin_option_is_bought_at_the_option_price_not_the_coin_price(side: str, direction: str) -> None:
    _, v = _coin_scenarios(side)
    g = _coin_gate(v, direction)
    assert 1_000.0 <= g["walk_away_plan"]["walk_away_limit_px"] <= 1_010.0
    text = g["order_ticket"]["plain_text"]
    assert "Deribit" in text and "BUY TO OPEN 0.1 BTC" in text and "SELL LIMIT" not in text


def test_a_coin_option_without_two_sides_has_no_spread_and_no_limit_price() -> None:
    _, v = _coin_scenarios(bid=0.0)
    assert v["spread_bps"] is None and v["is_real_quote"] is False
    g = _coin_gate(v, "bull")
    assert g["walk_away_plan"]["walk_away_limit_px"] is None
    assert "unavailable" in next(c["headline"] for c in g["checks"] if c["id"] == "execution_liquidity")


def test_shares_at_the_stop_lose_what_was_asked_for() -> None:
    from src.decision_hub.scenarios import build_equity_scenario_matrix

    m = build_equity_scenario_matrix(symbol="AAA", direction="bull", spot_px=100.0, sigma_annual=0.2, horizon_days=5,
                                     stop_dist_frac=0.05, risk_budget_usd=200.0, max_capital_usd=50_000.0)
    assert next(v for v in m["vehicles"] if v["id"] == "shares")["max_loss_usd"] == pytest.approx(200.0)


def test_an_option_is_exposed_by_its_delta_but_never_past_its_price() -> None:
    from src.decision_hub.cost_check import delta_notional_usd
    from src.decision_hub.engine import _cap_book_impact

    v = {"strike": 100.0, "opt_type": "call", "chain_spot": 100.0, "iv": 0.20, "dte": 90, "contracts": 2}
    assert 100.0 * 200 * 0.5 < delta_notional_usd(v) < 100.0 * 200 * 0.65               # half to two thirds of 200 shares
    capped = _cap_book_impact({"available": True, "before_bad_week_usd": 50.0, "after_bad_week_usd": 950.0, "after_total_usd": 10_000.0,
                               "marginal_bad_week_usd": 900.0, "before_bad_week_pct": 0.01}, 300.0)
    assert (capped["marginal_bad_week_usd"], capped["after_bad_week_usd"]) == (300.0, 350.0)


def test_the_exit_day_break_even_runs_from_the_quote_and_counts_every_contract() -> None:
    from src.decision_hub.cost_check import break_even_move, hold_break_even

    v = {"is_real_quote": True, "strike": 100.0, "opt_type": "put", "chain_spot": 100.0, "iv": 0.20, "dte": 30, "contracts": 3, "mid": 2.2,
         "half_spread": 0.05, "quote_as_of": "2026-03-05"}
    got = hold_break_even(v, direction="bear", today=dt.date(2026, 3, 6), exit_day=dt.date(2026, 3, 12), sessions=4, commission=0.0)
    move, flat = break_even_move(v, sign=-1.0, elapsed_days=7, commission=0.0)
    assert got is not None and got["move_frac"] == pytest.approx(-move) and got["flat_usd"] == pytest.approx(3 * flat, abs=0.01)
