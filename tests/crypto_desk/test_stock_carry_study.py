"""Offline tests for the registered stock-perp carry study, against hand-computed cases."""
from __future__ import annotations

import datetime as dt
from typing import Dict, List

import numpy as np
import pytest

from src.crypto_desk import stock_carry_study as st

H, D, B = st.HOUR_MS, st.DAY_MS, st.BAR_MS


def ms(day: str, hour: int = 0) -> int:
    return int(dt.datetime.fromisoformat(day).replace(hour=hour, tzinfo=dt.timezone.utc).timestamp() * 1000)


def trading_days(a: str = "2025-12-22", b: str = "2026-11-28") -> List[int]:
    return [d for d in range(ms(a), ms(b), D) if dt.datetime.fromtimestamp(d / 1000, dt.timezone.utc).weekday() < 5]


T0, T1 = ms("2026-02-02", 16), ms("2026-02-09", 16)
BILLS: Dict[int, float] = {d: 0.04 for d in trading_days()}


def market(apr: float = 0.20, *, px: float = 100.0, volume: float = 2e6, symbol: str = "AAA", growth: bool = True) -> st.Market:
    end = ms("2026-11-28")
    return st.Market(
        symbol, growth, {t: (px, px, volume) for t in range(ms("2025-12-22"), end, B)},
        {t: apr / 8760.0 for t in range(ms("2025-12-22"), end, H)}, {d + 16 * H: px for d in trading_days()},
    )


def test_decisions_are_the_first_trading_day_of_each_week_plus_one_close() -> None:
    days = [d for d in trading_days() if d != ms("2026-01-19")]      # a Monday holiday
    got = st.decision_times(days)
    assert got[0] == ms("2026-01-05", 16) and ms("2026-01-20", 16) in got and ms("2026-01-19", 16) not in got
    assert got[-2] == ms("2026-11-16", 16) and got[-1] == ms("2026-11-23", 16) and len(got) == 47


def test_trailing_funding_needs_the_prints_and_uses_none_after_the_decision() -> None:
    m = market(0.20)
    for h in list(m.funding):
        if h > T0:
            m.funding[h] = 9.0
    assert st.trailing_apr(m, T0) == pytest.approx(0.20)
    for k in range(9):
        del m.funding[T0 - k * H]
    assert st.trailing_apr(m, T0) is None


def test_eligibility_needs_volume_and_a_price_near_the_stock() -> None:
    assert st.eligible_apr(market(), T0) == pytest.approx(0.20)
    assert st.eligible_apr(market(volume=0.8e6), T0) is None         # 4.8M a day
    clash = market()
    clash.stock[T0] = 30.0
    assert st.eligible_apr(clash, T0) is None


def test_a_flat_week_earns_funding_only() -> None:
    got = st.hold(market(0.20), T0, T1, trading_days())
    assert got is not None and got.reason == "carried" and not got.closed and got.days == 7.0
    assert got.gross == pytest.approx(0.20 / 8760 * 168) and got.funding == pytest.approx(got.gross)


def test_price_moves_cancel_and_a_wider_gap_loses() -> None:
    m = market(0.0)
    m.bars[T1 - B], m.stock[T1] = (111.0, 111.0, 2e6), 110.0
    got = st.hold(m, T0, T1, trading_days())
    assert got is not None and got.gross == pytest.approx(0.10 - 0.11)


def test_funding_is_credited_on_the_last_close_before_the_print() -> None:
    m = market(0.0)
    m.bars[T0] = (120.0, 120.0, 2e6)                 # closes at T0 + 4h
    m.funding[T0 + 4 * H], m.funding[T0 + 5 * H] = 0.001, 0.001
    got = st.hold(m, T0, T1, trading_days())
    assert got is not None and got.funding == pytest.approx(0.001 * 1.0 + 0.001 * 1.2)


def test_liquidation_loses_the_whole_margin_and_stops_funding() -> None:
    m = market(0.20)
    m.bars[T0 + 8 * H] = (140.0, 100.0, 2e6)
    m.stock[T1] = 130.0
    got = st.hold(m, T0, T1, trading_days())
    assert got is not None and got.reason == "liquidated" and got.closed
    assert got.gross == pytest.approx(0.30 - 0.5 + 8 * 0.20 / 8760)


def test_a_spike_after_the_exit_is_not_a_liquidation() -> None:
    m = market(0.20)
    m.bars[T1] = (500.0, 100.0, 2e6)
    got = st.hold(m, T0, T1, trading_days())
    assert got is not None and got.reason == "carried"


def test_a_missing_close_exits_on_the_last_earlier_day_with_both_prices() -> None:
    m = market(0.20)
    for d in ("2026-02-05", "2026-02-06", "2026-02-09"):
        del m.stock[ms(d, 16)]
    got = st.hold(m, T0, T1, trading_days())
    assert got is not None and got.reason == "missing" and got.closed and got.days == 2.0
    for d in ("2026-02-03", "2026-02-04"):
        del m.stock[ms(d, 16)]
    assert st.hold(m, T0, T1, trading_days()) is None


def test_no_position_is_held_over_a_split() -> None:
    m = market(0.20)
    m.splits.add(ms("2026-02-05"))
    weeks = {r["t0"] for r in st.simulate({"AAA": m}, trading_days(), BILLS)["rows"]}
    assert T0 not in weeks and T1 in weeks and T0 - 7 * D in weeks


def test_entry_and_exit_thresholds_and_costs() -> None:
    m = market(0.08)
    assert st.simulate({"AAA": m}, trading_days(), BILLS)["rows"] == []           # below the opening level
    for h in m.funding:
        if h <= T0:
            m.funding[h] = 0.12 / 8760
    rows = st.simulate({"AAA": m}, trading_days(), BILLS)["rows"]
    # the first week has no 20 complete volume days behind it, so 45 of 46 weeks; 8% is enough to keep
    assert len(rows) == 45 and rows[0]["cost"] == pytest.approx(8.9e-4) and rows[1]["cost"] == 0.0
    assert rows[-1]["cost"] == pytest.approx(8.9e-4)
    for h in m.funding:
        if h > T0:
            m.funding[h] = 0.05 / 8760
    rows = st.simulate({"AAA": m}, trading_days(), BILLS)["rows"]
    assert rows[-1]["t0"] == T0 and rows[-1]["cost"] == pytest.approx(8.9e-4)       # closed at the next decision


def test_full_fee_markets_pay_more() -> None:
    assert st.side_cost(market(growth=False)) == pytest.approx(17e-4)


def test_ten_slots_go_to_the_highest_funding_and_holders_keep_theirs() -> None:
    book = {f"S{i:02d}": market(0.20 + i / 100, symbol=f"S{i:02d}") for i in range(12)}
    rows = st.simulate(book, trading_days(), BILLS)["rows"]
    first = {r["symbol"] for r in rows if r["week"] == 1}
    assert first == {f"S{i:02d}" for i in range(2, 12)}
    for h in book["S00"].funding:
        if h > ms("2026-01-13"):
            book["S00"].funding[h] = 0.90 / 8760
    rows = st.simulate(book, trading_days(), BILLS)["rows"]
    assert {r["symbol"] for r in rows if r["week"] == 20} == first


def test_excess_charges_the_bill_on_all_the_capital() -> None:
    row = {"gross": 0.0060, "cost": 0.0009, "financing": 0.04 * 7 / 365}
    assert st.excess(row) == pytest.approx(((0.0060 - 0.0009) / 1.5 - 0.04 * 7 / 365) / 10)
    assert st.excess(row, 2.0) < st.excess(row)


def test_bill_yield_is_dated_before_the_decision_day() -> None:
    assert st._bill({ms("2026-01-30"): 0.04, ms("2026-02-02"): 0.99}, T0) == 0.04


def test_newey_west_matches_a_direct_sum() -> None:
    x = np.array([0.1, -0.2, 0.3, 0.05, 0.0, 0.2, -0.1])
    e, n = x - x.mean(), len(x)
    v = sum(e * e) / n + 2 * sum((1 - k / 5) * sum(e[i] * e[i - k] for i in range(k, n)) / n for k in range(1, 5))
    assert st.newey_west_t(x) == pytest.approx(x.mean() / np.sqrt(v / n))


def _book(apr: float, n: int = 8, late: float = -1.0) -> Dict[str, st.Market]:
    """Noisy perps around a flat stock; `late` replaces the funding from two weeks before August 3."""
    rng, out = np.random.default_rng(3), {}
    for i in range(n):
        m = market(apr, symbol=f"S{i}")
        for t in m.stock:
            px = 100.0 * float(np.exp(rng.normal(0, 0.0007)))
            m.bars[t - B] = (px, px, 2e6)
        if late >= 0.0:
            for h in m.funding:
                if h > st.RECENT - 14 * D:
                    m.funding[h] = late / 8760
        out[f"S{i}"] = m
    return out


def test_verdicts() -> None:
    assert st.evaluate(_book(0.25), trading_days(), BILLS)["verdict"] == "PASS"
    faded = st.evaluate(_book(0.15, late=0.061), trading_days(), {d: 0.05 for d in BILLS})
    assert faded["verdict"] == "FAIL" and not faded["checks"]["recent_mean"]
    assert st.evaluate(_book(0.25, n=3), trading_days(), BILLS)["verdict"] == "INCONCLUSIVE"
    assert st.evaluate(_book(0.25, late=0.01), trading_days(), BILLS)["verdict"] == "INCONCLUSIVE"
    assert st.evaluate({}, trading_days(), BILLS)["verdict"] == "INCONCLUSIVE"


def test_the_best_symbol_is_removed_for_the_fourth_check() -> None:
    book = _book(0.101)
    for t in book["S0"].funding:
        book["S0"].funding[t] = 3.0 / 8760
    got = st.evaluate(book, trading_days(), BILLS)
    assert got["best"] == "S0" and got["without_best"] < got["mean_weekly"]


def test_parsers_round_stamps_and_pick_the_last_minute_before_four() -> None:
    from src.crypto_desk import stock_carry_data as data

    assert data.parse_funding([{"time_ms": T0 + 47, "funding_rate": 0.1}, {"time_ms": T0 + H, "funding_rate": 0.2}]) == {
        T0: 0.1, T0 + H: 0.2}
    assert data.parse_bars([{"open_time_ms": 5, "high": 3.0, "close": 2.0, "volume": 10.0}]) == {5: (3.0, 2.0, 20.0)}
    day = ms("2026-02-02")
    bars = [{"t": f"2026-02-02T15:{m}:00Z", "c": c, "v": v} for m, c, v in
            (("54", 1.0, 9), ("55", 2.0, 9), ("58", 3.0, 9), ("59", 4.0, 0))]
    assert data.stock_at_decision(bars, day) == {T0: 3.0} and data.stock_at_decision(bars[:1], day) == {}
