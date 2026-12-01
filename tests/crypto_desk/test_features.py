"""Offline tests for the microstructure layer: interval normalization, oracle funding, book slippage, triggers."""
from __future__ import annotations

import dataclasses
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import db as market_db
from src.crypto_desk import features as ft
from src.crypto_desk import paper_book as pb
from src.crypto_desk.hyperliquid import (
    HL_CANDLE_PAGE_LIMIT,
    HyperliquidClient,
    L2BookSnapshot,
    oldest_candle_ms,
    parse_predicted_fundings,
    sync_predicted_fundings,
)
from src.crypto_desk.pricing import FeeSchedule, compute_carry_breakeven, compute_net_ev, funding_payment_usd
from src.crypto_desk.sync import sync_candles
from tests.crypto_desk.test_paper_book import FIRST_BAR, HOUR, T0, _bars, _one, _ticket
from tests.crypto_desk.test_scanners import _make_perp

DAY = 86_400_000
ASOF = 1_760_000_000_000 - 1_760_000_000_000 % DAY + 10 * HOUR


def _venue(rate: float, hours: Optional[float]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"fundingRate": str(rate), "nextFundingTime": ASOF + HOUR}
    if hours is not None:
        out["fundingIntervalHours"] = hours
    return out


def _funding(rates: Sequence[float], *, end: int = ASOF - ASOF % HOUR, jitter_ms: int = 0) -> pd.DataFrame:
    n = len(rates)
    return pd.DataFrame({
        "time_ms": [end - (n - 1 - i) * HOUR + jitter_ms for i in range(n)], "funding_rate": list(rates),
        "interval_hours": [1.0] * n,
    })


# ── Cross-venue interval normalization ────────────────────────────────────

@pytest.mark.parametrize("hours", [1, 4, 8])
def test_the_same_hourly_rate_reads_the_same_at_every_settlement_interval(hours: int) -> None:
    got = parse_predicted_fundings([["BTC", [["BinPerp", _venue(0.00002 * hours, hours)]]]])
    q = got["BTC"]["BinPerp"]
    assert q.funding_rate_hourly == pytest.approx(0.00002) and q.interval_hours == float(hours)
    assert q.apr_simple == pytest.approx(0.00002 * 8760)


def test_the_same_raw_rate_is_eight_times_larger_hourly_at_1h_than_at_8h() -> None:
    got = parse_predicted_fundings([["X", [["BinPerp", _venue(0.0008, 1)], ["BybitPerp", _venue(0.0008, 8)]]]])["X"]
    assert got["BinPerp"].funding_rate_hourly == pytest.approx(8 * got["BybitPerp"].funding_rate_hourly)


@pytest.mark.parametrize("hours", [None, 0, -4])
def test_a_cex_rate_without_a_usable_interval_is_dropped_not_assumed_8h(hours: Optional[float]) -> None:
    got = parse_predicted_fundings([["X", [["HlPerp", _venue(1e-5, None)], ["BinPerp", _venue(0.0008, hours)]]]])["X"]
    assert set(got) == {"HlPerp"} and got["HlPerp"].interval_hours == 1.0


def test_cross_venue_spread_compares_hourly_rates_and_needs_hyperliquid() -> None:
    raw = [["X", [["HlPerp", _venue(5e-5, 1)], ["BinPerp", _venue(8e-5, 4)], ["BybitPerp", _venue(8e-5, 8)]]]]
    quotes = parse_predicted_fundings(raw)["X"]
    spread, by_venue = ft.cross_venue_spreads(quotes)
    assert by_venue["BinPerp"] == pytest.approx((5e-5 - 2e-5) * 8760)
    assert by_venue["BybitPerp"] == pytest.approx((5e-5 - 1e-5) * 8760)
    assert spread == pytest.approx(sum(by_venue.values()) / 2)
    assert ft.cross_venue_spreads({k: v for k, v in quotes.items() if k != "HlPerp"}) == (None, {})
    assert ft.cross_venue_spreads({"HlPerp": quotes["HlPerp"]}) == (None, {})


def test_predicted_funding_is_persisted_with_its_interval(tmp_path: Path) -> None:
    path = str(tmp_path / "m.db")
    quotes = parse_predicted_fundings([["kPEPE", [["HlPerp", _venue(1e-5, 1)], ["BinPerp", _venue(8e-5, 4)]]]])
    assert sync_predicted_fundings(quotes, ts_ms=ASOF, db_path=path) == 2
    assert sync_predicted_fundings(quotes, ts_ms=ASOF, db_path=path) == 2          # same reading, no duplicate rows
    df = market_db.load_predicted_fundings("kPEPE", db_path=path)
    assert list(df["venue"]) == ["BinPerp", "HlPerp"]
    assert df.loc[0, "rate_hourly"] == pytest.approx(2e-5) and df.loc[0, "interval_hours"] == 4.0


# ── Funding z-score ───────────────────────────────────────────────────────

def test_funding_z_is_measured_against_the_trailing_30_days_only() -> None:
    rng = np.random.default_rng(1)
    rates = rng.normal(2e-5, 1e-5, 24 * 45)
    rates[: 24 * 15] = 9e-4                                     # older than 30 days: must not count
    got = ft.funding_stats(8e-5, _funding(rates), asof_ms=ASOF)
    last = rates[-24 * 30:]
    assert got is not None and got.prints == 720
    assert got.z == pytest.approx((8e-5 - last.mean()) / last.std(ddof=1))


def test_funding_after_asof_is_never_read() -> None:
    base = _funding(np.random.default_rng(2).normal(2e-5, 1e-5, 720))
    future = pd.DataFrame({"time_ms": [ASOF + HOUR], "funding_rate": [0.5], "interval_hours": [1.0]})
    assert ft.funding_stats(5e-5, pd.concat([base, future]), asof_ms=ASOF) == ft.funding_stats(5e-5, base, asof_ms=ASOF)


def test_funding_z_is_unavailable_without_two_thirds_of_the_window() -> None:
    assert ft.funding_stats(5e-5, _funding([1e-5] * 479), asof_ms=ASOF) is None
    assert ft.funding_stats(5e-5, _funding([1e-5] * 480), asof_ms=ASOF) is not None
    assert ft.funding_stats(5e-5, None, asof_ms=ASOF) is None
    assert ft.funding_stats(math.nan, _funding([1e-5] * 720), asof_ms=ASOF) is None


def test_a_history_that_stopped_hours_ago_gives_no_z_score() -> None:
    rates = list(np.random.default_rng(3).normal(2e-5, 1e-5, 700))
    hour = ASOF - ASOF % HOUR
    assert ft.funding_stats(5e-5, _funding(rates, end=hour - 3 * HOUR), asof_ms=hour) is not None
    assert ft.funding_stats(5e-5, _funding(rates, end=hour - 4 * HOUR), asof_ms=hour) is None


def test_a_flat_history_cannot_turn_a_trivial_move_into_an_extreme() -> None:
    got = ft.funding_stats(1.3e-5, _funding([1.25e-5] * 720), asof_ms=ASOF)
    assert got is not None and got.std_hourly == pytest.approx(0.0, abs=1e-15) and abs(got.z) < 1.0


def test_prints_stamped_just_after_the_hour_are_not_lost_or_counted_twice() -> None:
    rates = [1e-5] * 720
    assert len(ft.funding_prints(_funding(rates, jitter_ms=48), start_ms=0, end_ms=ASOF)[0]) == 720
    both = pd.concat([_funding(rates), _funding(rates, jitter_ms=48)])
    assert len(ft.funding_prints(both, start_ms=0, end_ms=ASOF)[0]) == 720


def test_a_coarser_print_is_normalized_by_its_own_interval() -> None:
    df = _funding([8e-5] * 3)
    df["interval_hours"] = [1.0, 4.0, 8.0]
    assert list(ft.funding_prints(df, start_ms=0, end_ms=ASOF)[1]) == pytest.approx([8e-5, 2e-5, 1e-5])


def test_recent_funding_ratio_reads_fading_and_rising() -> None:
    assert ft.recent_funding_ratio(np.array([4e-5] * 24 + [2e-5] * 3)) == pytest.approx(0.5)
    assert ft.recent_funding_ratio(np.array([4e-5] * 24 + [6e-5] * 3)) == pytest.approx(1.5)
    assert ft.recent_funding_ratio(np.array([4e-5] * 26)) is None
    assert ft.recent_funding_ratio(np.array([-4e-5] * 24 + [6e-5] * 3)) is None
    assert [ft.carry_is_persistent(x) for x in (None, 0.79, 0.80, 1.4)] == [None, False, True, True]


# ── Carry break-even ──────────────────────────────────────────────────────

def test_tier_0_round_trips_are_11_3_and_9_bps() -> None:
    got = ft.round_trip_cost_bps(FeeSchedule())
    assert got["spot_perp_maker"] == pytest.approx(11.0)
    assert got["perp_maker"] == pytest.approx(3.0) and got["perp_taker"] == pytest.approx(9.0)


def test_breakeven_hours_are_cost_over_rate_and_never_negative() -> None:
    got = ft.breakeven_hours(0.0011 / 36)
    assert got["spot_perp_maker"] == pytest.approx(36.0) and got["perp_maker"] == pytest.approx(36.0 * 3 / 11)
    for bad in (0.0, -1e-5, None, math.nan):
        assert set(ft.breakeven_hours(bad).values()) == {None}


# ── Oracle-price accrual ──────────────────────────────────────────────────

@pytest.mark.parametrize("side, sign", [("long", -1.0), ("short", 1.0), ("carry", 1.0)])
def test_funding_is_size_times_oracle_times_rate(side: str, sign: float) -> None:
    got = funding_payment_usd(side=side, position_size=10.0, oracle_px=99.0, hourly_rate=2e-4)
    assert got == pytest.approx(sign * 10.0 * 99.0 * 2e-4)
    back = funding_payment_usd(side=side, position_size=10.0, oracle_px=99.0, hourly_rate=-2e-4)
    assert back == pytest.approx(-got)


@pytest.mark.parametrize("kw", [{"oracle_px": 0.0}, {"oracle_px": math.nan}, {"position_size": -1.0}, {"hourly_rate": math.inf}])
def test_funding_refuses_an_unusable_input_instead_of_charging_zero(kw: Dict[str, float]) -> None:
    with pytest.raises(ValueError):
        funding_payment_usd(**{"side": "long", "position_size": 1.0, "oracle_px": 1.0, "hourly_rate": 1e-5, **kw})  # type: ignore[arg-type]


def _accruals(path: str) -> List[Tuple[float, str, float]]:
    with sqlite3.connect(path) as conn:
        return [(r[0], r[1], r[2]) for r in conn.execute(
            "SELECT oracle_px, px_source, usd FROM funding_accruals ORDER BY time_ms")]


def _run_book(tmp_path: Path, funding: pd.DataFrame, oracle: Optional[pd.DataFrame], side: str = "long") -> str:
    path = str(tmp_path / "p.db")
    over: Dict[str, Any] = {} if side == "long" else dict(side="short", stop_px=105.0, target_px=90.0, liq_px=148.0)
    pb.open_ticket(_ticket(order_mode="taker", **over), now_ms=T0, db_path=path)
    bars = _bars(*([(102.0, 102.5, 101.5, 102.0)] * 8))
    pb.process_book({"AAA": bars}, {"AAA": funding}, now_ms=FIRST_BAR + 8 * 900_000,
                    oracle_by_coin={"AAA": oracle} if oracle is not None else None, db_path=path)
    return path


PRINT = FIRST_BAR + 900_000


def test_paper_book_settles_on_the_recorded_oracle_price_not_the_mark(tmp_path: Path) -> None:
    funding = pd.DataFrame({"time_ms": [PRINT], "funding_rate": [1e-4], "premium": [0.01]})
    oracle = pd.DataFrame({"ts_ms": [PRINT - 60_000, PRINT + HOUR], "oracle_px": [100.5, 250.0]})
    path = _run_book(tmp_path, funding, oracle)
    assert _accruals(path) == [(100.5, "oracle", pytest.approx(-10.0 * 100.5 * 1e-4))]
    assert _one(path)["funding_usd"] == pytest.approx(-0.1005)


def test_paper_book_recovers_the_oracle_from_the_premium_when_none_was_recorded_nearby(tmp_path: Path) -> None:
    funding = pd.DataFrame({"time_ms": [PRINT], "funding_rate": [1e-4], "premium": [0.02]})
    far = pd.DataFrame({"ts_ms": [PRINT - pb.ORACLE_MATCH_MS - 1], "oracle_px": [5.0]})
    px, source, usd = _accruals(_run_book(tmp_path, funding, far))[0]
    assert source == "premium" and px == pytest.approx(102.0 / 1.02) and usd == pytest.approx(-10.0 * 100.0 * 1e-4)


def test_paper_book_labels_a_mark_price_fallback(tmp_path: Path) -> None:
    funding = pd.DataFrame({"time_ms": [PRINT], "funding_rate": [1e-4], "premium": [math.nan]})
    px, source, usd = _accruals(_run_book(tmp_path, funding, None, side="short"))[0]
    assert (px, source) == (102.0, "mark_proxy") and usd == pytest.approx(10.0 * 102.0 * 1e-4)


def test_a_print_is_charged_once_even_if_a_better_oracle_price_arrives_later(tmp_path: Path) -> None:
    funding = pd.DataFrame({"time_ms": [PRINT], "funding_rate": [1e-4], "premium": [0.02]})
    path = _run_book(tmp_path, funding, None)
    bars = _bars(*([(102.0, 102.5, 101.5, 102.0)] * 9))
    oracle = pd.DataFrame({"ts_ms": [PRINT], "oracle_px": [80.0]})
    pb.process_book({"AAA": bars}, {"AAA": funding}, now_ms=FIRST_BAR + 9 * 900_000, oracle_by_coin={"AAA": oracle}, db_path=path)
    assert len(_accruals(path)) == 1 and _accruals(path)[0][1] == "premium"


def test_a_paper_database_from_before_oracle_accrual_is_upgraded_in_place(tmp_path: Path) -> None:
    path = str(tmp_path / "p.db")
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE funding_accruals (position_id INTEGER, time_ms INTEGER, rate REAL, notional_usd REAL, "
                     "usd REAL, PRIMARY KEY (position_id, time_ms))")
        conn.execute("INSERT INTO funding_accruals VALUES (99, 1, 0.1, 1.0, -0.1)")
    pb.list_positions(db_path=path)
    with sqlite3.connect(path) as conn:
        cols = [r[1] for r in conn.execute("PRAGMA table_info(funding_accruals)")]
        assert cols[-2:] == ["oracle_px", "px_source"]
        assert conn.execute("SELECT usd, oracle_px FROM funding_accruals").fetchall() == [(-0.1, None)]


def test_projected_funding_and_carry_breakeven_use_oracle_notional() -> None:
    kw: Dict[str, Any] = dict(side="long", notional_usd=1000.0, expected_move_frac=0.0, hold_hours=10.0, hourly_funding_rate=1e-4)
    assert compute_net_ev(**kw, entry_px=100.0, oracle_px=98.0).funding_cost_usd == pytest.approx(0.98)
    assert compute_net_ev(**kw).funding_cost_usd == pytest.approx(1.0)
    c: Dict[str, Any] = dict(notional_usd=1000.0, hourly_funding_rate=1e-4, perp_px=100.0, spot_px=100.0)
    assert compute_carry_breakeven(**c, oracle_px=100.0).breakeven_hours == pytest.approx(11.0)
    assert compute_carry_breakeven(**c, oracle_px=110.0).breakeven_hours == pytest.approx(10.0)


# ── Book slippage and skew ────────────────────────────────────────────────

def _book(bid_usd: float, ask_usd: float, *, levels: int = 5, deep_usd: float = 0.0) -> L2BookSnapshot:
    """$100 mid, 1 bp half-spread, one bp between levels, plus optional depth beyond the fifth level."""
    b = [(99.99 - 0.01 * i, bid_usd / (99.99 - 0.01 * i)) for i in range(levels)]
    a = [(100.01 + 0.01 * i, ask_usd / (100.01 + 0.01 * i)) for i in range(levels)]
    if deep_usd:
        b.append((99.0, deep_usd / 99.0))
        a.append((101.0, deep_usd / 101.0))
    return L2BookSnapshot("X", ASOF, tuple(b), tuple(a))


def test_slippage_walks_the_book_level_by_level() -> None:
    got = ft.book_features(_book(10_000.0, 10_000.0), 20_000.0)
    assert got is not None
    vwap = 20_000.0 / (10_000.0 / 100.01 + 10_000.0 / 100.02)
    assert got.buy_slippage_bps == pytest.approx((vwap - 100.0) / 100.0 * 10_000.0)
    assert got.sell_slippage_bps == pytest.approx(got.buy_slippage_bps, rel=1e-3)
    assert got.spread_bps == pytest.approx(2.0) and got.slippage_bps("long") == got.buy_slippage_bps
    assert got.slippage_bps("short") == got.slippage_bps("carry") == got.sell_slippage_bps


def test_depth_beyond_the_top_five_levels_never_fills_the_target() -> None:
    got = ft.book_features(_book(1_000.0, 1_000.0, deep_usd=1_000_000.0), 10_000.0)
    assert got is not None and got.buy_slippage_bps is None and got.sell_slippage_bps is None
    assert got.bid_depth_usd == pytest.approx(5_000.0)


def test_imbalance_is_signed_toward_the_heavier_side() -> None:
    heavy_bid, heavy_ask = ft.book_features(_book(3000.0, 1000.0), 100.0), ft.book_features(_book(1000.0, 3000.0), 100.0)
    assert heavy_bid is not None and heavy_bid.imbalance == pytest.approx(0.5)
    assert heavy_ask is not None and heavy_ask.imbalance == pytest.approx(-0.5)
    assert ft.skew_confirms("short", heavy_ask.imbalance) is True and ft.skew_confirms("short", heavy_bid.imbalance) is False
    assert ft.skew_confirms("long", heavy_bid.imbalance) is True and ft.skew_confirms("long", None) is None


def test_a_missing_one_sided_or_crossed_book_has_no_features() -> None:
    ok = _book(1000.0, 1000.0)
    assert ft.book_features(None, 100.0) is None
    assert ft.book_features(dataclasses.replace(ok, asks=()), 100.0) is None
    assert ft.book_features(dataclasses.replace(ok, bids=((101.0, 1.0),)), 100.0) is None


def test_book_summary_round_trips_through_the_database(tmp_path: Path) -> None:
    path = str(tmp_path / "m.db")
    b = ft.book_features(_book(1_000.0, 2_000.0), 8_000.0)
    assert b is not None and market_db.insert_book_snapshots([ft.book_row("X", ASOF, b)], db_path=path) == 1
    row = market_db.load_book_snapshots("X", db_path=path).iloc[0]
    assert row["imbalance"] == pytest.approx(-1 / 3) and pd.isna(row["sell_slippage_bps"]) and row["buy_slippage_bps"] > 0


# ── Open interest, range and the squeeze trigger ──────────────────────────

def _oi(values: Sequence[float], *, step_h: int = 4, end: int = ASOF - 2 * HOUR) -> pd.Series:
    n = len(values)
    return pd.Series(list(values), index=pd.to_datetime([end - (n - 1 - i) * step_h * HOUR for i in range(n)], unit="ms", utc=True))


def test_oi_change_compares_observations_24_hours_apart() -> None:
    assert ft.oi_change(_oi([50, 100, 101, 102, 103, 104, 105, 112]), asof_ms=ASOF) == pytest.approx(0.12)


def test_oi_change_is_unavailable_when_stale_short_or_gapped() -> None:
    s = _oi([100, 101, 102, 103, 104, 105, 112])
    assert ft.oi_change(s, asof_ms=ASOF + 5 * HOUR) is None               # newest observation over 6h old
    assert ft.oi_change(s.iloc[-3:], asof_ms=ASOF) is None                # no observation 24h back
    old = pd.concat([_oi([100], end=ASOF - 40 * HOUR), _oi([110])])
    assert ft.oi_change(old, asof_ms=ASOF) is None                        # nearest one is 38h back, not 24h
    assert ft.oi_change(None, asof_ms=ASOF) is None


def _hourly(n: int = 30, high: float = 101.0, low: float = 99.0) -> pd.DataFrame:
    last = (ASOF // HOUR - 1) * HOUR
    return pd.DataFrame({"open_time_ms": [last - (n - 1 - i) * HOUR for i in range(n)], "high": high, "low": low, "close": 100.0})


def test_range_uses_the_last_24_completed_hours_and_every_one_must_exist() -> None:
    df = _hourly()
    df.loc[0:5, "high"] = 500.0                                            # older than 24h
    forming = pd.DataFrame({"open_time_ms": [ASOF // HOUR * HOUR], "high": [900.0], "low": [1.0], "close": [100.0]})
    got = ft.range_stats(pd.concat([df, forming]), 4.0, asof_ms=ASOF, px=100.0)
    assert got is not None and (got.high, got.low) == (101.0, 99.0) and got.ratio == pytest.approx(0.5)
    assert ft.range_stats(df.drop(index=15), 4.0, asof_ms=ASOF, px=100.0) is None
    assert ft.range_stats(df, None, asof_ms=ASOF, px=100.0) is None


def test_a_live_price_outside_the_range_widens_it() -> None:
    got = ft.range_stats(_hourly(), 4.0, asof_ms=ASOF, px=103.0)
    assert got is not None and got.high == 103.0 and got.ratio == pytest.approx(1.0)


GOOD: Dict[str, Any] = dict(z=2.5, funding_hourly=9e-5, oi_change_24h=0.15, range_atr=0.9)


def test_squeeze_fades_the_crowded_side() -> None:
    assert ft.squeeze_side(**GOOD) == "short"
    assert ft.squeeze_side(**{**GOOD, "z": -2.5, "funding_hourly": -9e-5}) == "long"


@pytest.mark.parametrize("change", [
    {"z": 1.99}, {"z": None}, {"oi_change_24h": 0.0999}, {"oi_change_24h": None}, {"oi_change_24h": -0.3},
    {"range_atr": 1.5}, {"range_atr": None}, {"funding_hourly": ft.NEUTRAL_FUNDING_HOURLY},
    {"z": -2.5}, {"z": -2.5, "funding_hourly": 0.0},
])
def test_squeeze_needs_every_condition_and_a_crowd_on_that_side(change: Dict[str, Any]) -> None:
    assert ft.squeeze_side(**{**GOOD, **change}) is None


def test_build_features_names_everything_it_could_not_compute() -> None:
    bare = ft.build_features(_make_perp("X", 100.0), asof_ms=ASOF)
    assert set(bare.missing) == {"funding_history_30d", "predicted_funding", "cross_venue_funding", "oi_24h", "range_24h", "l2_book"}
    assert bare.funding_z is None and bare.compression is None and bare.predicted_ratio is None
    quotes = parse_predicted_fundings([["X", [["HlPerp", _venue(5e-5, 1)], ["BinPerp", _venue(8e-5, 4)]]]])["X"]
    full = ft.build_features(
        _make_perp("X", 100.0, funding_apr=0.876), asof_ms=ASOF, funding_df=_funding([1e-5] * 720), predicted=quotes,
        oi_series=_oi([100, 101, 102, 103, 104, 105, 112]), oi_source="bybit_proxy", oi_is_proxy=True, hourly=_hourly(),
        atr_daily=4.0, book=_book(50_000.0, 50_000.0), target_notional_usd=10_000.0,
    )
    assert full.missing == () and full.compression == pytest.approx(0.12 / 0.5)
    assert full.predicted_ratio == pytest.approx(5e-5 / 1e-4)
    assert full.breakeven_hours["spot_perp_maker"] == pytest.approx(22.0) and (full.funding_z or 0) > 2


# ── Request budget ────────────────────────────────────────────────────────

def test_candle_requests_never_reach_past_the_5000_bar_cap(tmp_path: Path) -> None:
    starts: List[int] = []

    def transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        starts.append(int(payload["req"]["startTime"]))
        return []

    client = HyperliquidClient(transport=transport)
    sync_candles(client, "X", "1h", lookback_days=3650, now_ms=ASOF, db_path=str(tmp_path / "m.db"))
    assert starts and min(starts) == oldest_candle_ms("1h", ASOF)
    assert (ASOF - ASOF % HOUR - min(starts)) // HOUR + 1 == HL_CANDLE_PAGE_LIMIT
