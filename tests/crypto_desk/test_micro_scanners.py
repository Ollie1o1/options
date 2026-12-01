"""Offline tests for the OI-compression squeeze, persistent carry, the BTC regime gate and the published evidence."""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from src.crypto.regime import Regime
from src.crypto_desk import features as ft
from src.crypto_desk import paper_book as pb
from src.crypto_desk import scanners as sc
from src.crypto_desk.evidence import desk_scoreboard, registered_rows
from src.crypto_desk.hyperliquid import L2BookSnapshot, PredictedFundingQuote
from src.crypto_desk.pricing import FeeSchedule, MarginTable, MarginTier
from src.crypto_desk.profile import CryptoProfile
from tests.crypto_desk.test_features import ASOF, HOUR, _book, _funding, _hourly, _oi
from tests.crypto_desk.test_live import NOW_MS, env  # noqa: F401  (pytest fixture)
from tests.crypto_desk.test_phase3_audit import _spot
from tests.crypto_desk.test_scanners import _make_daily_candles, _make_macro, _make_perp

NEUTRAL = sc.BtcRegimeGate("neutral", "flat", "chop", 0.5, 0.2)
TREND = sc.BtcRegimeGate("trend_expansion", "up", "bull", 0.8, 1.6)
CALM = sc.BtcRegimeGate("compressed", "flat", "bull", 0.2, 0.1)


# ── Regime gate ───────────────────────────────────────────────────────────

def _gate(rvol_pct: float, ret14: float, rvol: float = 0.50) -> sc.BtcRegimeGate:
    closes = [100.0] * 15 + [100.0 * (1.0 + ret14)]
    return sc.classify_btc_gate(Regime("bull", rvol, rvol_pct, True, 100.0, 90.0), closes)


ONE_SD = 0.50 * math.sqrt(14 / 365)


@pytest.mark.parametrize("pct, ret, state, direction", [
    (0.60, ONE_SD * 1.01, "trend_expansion", "up"),
    (0.90, -ONE_SD * 1.01, "trend_expansion", "down"),
    (0.59, ONE_SD * 1.01, "neutral", "up"),              # trending, but volatility is not expanding
    (0.90, ONE_SD * 0.99, "neutral", "flat"),            # volatile, but going nowhere
    (0.40, ONE_SD * 0.50, "compressed", "flat"),
    (0.40, ONE_SD * 1.50, "neutral", "up"),              # quiet trend is not a range
    (0.41, 0.0, "neutral", "flat"),
])
def test_regime_states_need_both_volatility_and_trend(pct: float, ret: float, state: str, direction: str) -> None:
    g = _gate(pct, ret)
    assert (g.state, g.direction) == (state, direction)


def test_unknown_regime_is_never_read_as_calm() -> None:
    assert sc.classify_btc_gate(None, [100.0] * 300).state == "unknown"
    assert sc.assess_btc_gate(None, asof_ms=ASOF).state == "unknown"
    assert sc.assess_btc_gate(_make_daily_candles(199, 100.0, 0.0), asof_ms=1_760_000_000_000 + 86_400_000).state == "unknown"
    assert {sc.regime_action(sc.BtcRegimeGate("unknown", "flat", "unknown"), p) for p in sc.RANGE_PLAYBOOKS} == {"neutral"}
    assert "unknown" in sc.BtcRegimeGate("unknown", "flat", "unknown").text


def test_regime_gate_ignores_the_bar_still_forming() -> None:
    df = _make_daily_candles(260, 100.0, 0.0, end_ms=ASOF - ASOF % 86_400_000)
    base = sc.assess_btc_gate(df, asof_ms=ASOF)
    crash = df.copy()
    crash.loc[crash.index[-1], "close"] = 1.0
    assert sc.assess_btc_gate(crash, asof_ms=ASOF) == base and base.state != "unknown"


def test_fades_are_suppressed_in_a_trend_and_range_setups_prioritized_when_compressed() -> None:
    assert {p: sc.regime_action(TREND, p) for p in sc.FADE_PLAYBOOKS} == {p: "suppress" for p in sc.FADE_PLAYBOOKS}
    assert sc.PLAYBOOK_OI_WASHOUT in sc.FADE_PLAYBOOKS and sc.PLAYBOOK_OI_COMPRESSION in sc.FADE_PLAYBOOKS
    for p in (sc.PLAYBOOK_XSECT_MOMENTUM, sc.PLAYBOOK_NEG_FUNDING_SQUEEZE, sc.PLAYBOOK_PERSISTENT_CARRY):
        assert sc.regime_action(TREND, p) == "neutral"
    for p in (sc.PLAYBOOK_OI_COMPRESSION, sc.PLAYBOOK_PERSISTENT_CARRY, sc.PLAYBOOK_FUNDING_CARRY):
        assert sc.regime_action(CALM, p) == "prioritize"
    assert sc.regime_action(CALM, sc.PLAYBOOK_XSECT_MOMENTUM) == "neutral"


# ── OI-compression squeeze ────────────────────────────────────────────────

RATES = np.random.default_rng(5).normal(1.25e-5, 5e-6, 720)


def _features(funding_apr: float = 0.80, **over: Any) -> ft.MicroFeatures:
    kw: Dict[str, Any] = dict(
        asof_ms=ASOF, funding_df=_funding(RATES), oi_series=_oi([100, 101, 102, 103, 104, 105, 115]),
        oi_source="bybit_proxy", oi_is_proxy=True, hourly=_hourly(), atr_daily=4.0, book=_book(40_000.0, 90_000.0),
    )
    return ft.build_features(_make_perp("XYZ", 100.0, funding_apr=funding_apr), **{**kw, **over})


def _squeeze(f: ft.MicroFeatures, gate: sc.BtcRegimeGate = NEUTRAL, *, apr: float = 0.80, **kw: Any) -> List[sc.LeverageShout]:
    return sc.scan_oi_compression_squeeze(
        {"XYZ": _make_perp("XYZ", 100.0, funding_apr=apr)}, {"XYZ": f}, {"XYZ": _make_daily_candles(60, 100.0, 0.0)},
        btc_gate=gate, asof_ms=ASOF, **kw,
    )


def test_crowded_longs_produce_a_short_with_the_registered_levels() -> None:
    got = _squeeze(_features())
    assert len(got) == 1
    s = got[0]
    assert (s.side, s.playbook_id, s.horizon_hours) == ("short", "oi_compression_squeeze", 72.0)
    # the range is 99 to 101 and ATR is 4: the 24h high plus a quarter ATR is $2 away, as is half an ATR
    assert s.stop_px == pytest.approx(102.0) and s.target_px == pytest.approx(96.0)
    assert s.metrics["funding_z_30d"] > 2 and s.metrics["oi_change_24h"] == pytest.approx(0.15)
    assert s.metrics["exit_plan"] == {"take_profit": True, "time_exit_hours": 72.0}
    assert "SKEW_CONFIRMED" in s.tags and "OI_CROSS_VENUE_PROXY" in s.tags
    assert not set(s.gates) & {"SKEW_NOT_CONFIRMED", "SKEW_UNKNOWN", "BTC_TREND_EXPANSION"}


def test_crowded_shorts_produce_a_long() -> None:
    f = _features(-0.80, book=_book(90_000.0, 40_000.0))
    s = _squeeze(f, apr=-0.80)[0]
    assert s.side == "long" and s.stop_px == pytest.approx(98.0) and s.target_px == pytest.approx(104.0)
    assert "SKEW_CONFIRMED" in s.tags


def test_the_stop_is_beyond_the_crowds_extreme_and_never_closer_than_half_an_atr() -> None:
    rng = ft.RangeStats(high=106.0, low=99.0, range_frac=0.07, atr_frac=0.04, ratio=1.75)
    assert sc.squeeze_levels("short", 100.0, rng, 4.0) == (pytest.approx(107.0), pytest.approx(86.0))
    assert sc.squeeze_levels("long", 100.0, rng, 4.0) == (pytest.approx(98.0), pytest.approx(104.0))


def test_an_untested_rule_claims_no_price_edge() -> None:
    s = _squeeze(_features())[0]
    assert s.expected_move_frac == 0.0 and s.validation_status == "SPECULATIVE" and "UNVALIDATED_EV_PRIOR" in s.tags


@pytest.mark.parametrize("book, gate", [(_book(90_000.0, 40_000.0), "SKEW_NOT_CONFIRMED"), (None, "SKEW_UNKNOWN")])
def test_skew_that_does_not_confirm_is_kept_visible_but_blocked(book: Optional[L2BookSnapshot], gate: str) -> None:
    s = _squeeze(_features(book=book))[0]
    assert gate in s.gates and not s.actionable


def test_trend_expansion_blocks_the_fade_and_compression_marks_it() -> None:
    assert "BTC_TREND_EXPANSION" in _squeeze(_features(), TREND)[0].gates
    calm = _squeeze(_features(), CALM)[0]
    assert "BTC_TREND_EXPANSION" not in calm.gates and "REGIME_PRIORITY" in calm.tags


def test_squeeze_is_silent_without_the_trigger_or_its_inputs() -> None:
    assert _squeeze(_features(oi_series=None)) == []
    assert _squeeze(_features(hourly=None)) == []
    assert _squeeze(_features(funding_df=None)) == []
    assert _squeeze(_features(0.10), apr=0.10) == []
    assert sc.scan_oi_compression_squeeze({}, {}, {}, btc_gate=NEUTRAL) == []


def test_a_dead_rule_and_a_macro_block_still_gate_the_squeeze() -> None:
    dead = _squeeze(_features(), validation_tiers={"oi_compression_squeeze": {"status": "DEAD", "note": "x"}})[0]
    assert "STRATEGY_DEAD" in dead.gates and not dead.actionable
    assert "MACRO_HEDGED_ONLY" in _squeeze(_features(), macro_assessment=_make_macro("HEDGED_ONLY"))[0].gates


# ── Persistent carry ──────────────────────────────────────────────────────

APR = 0.60


def _quote(apr: float, venue: str = "HlPerp") -> PredictedFundingQuote:
    h = apr / 8760
    return PredictedFundingQuote("XYZ", venue, h, 1.0, h, 8 * h, apr, apr, 0)


def _carry(
    *, apr: float = APR, pred: Optional[float] = APR, hist: Optional[List[float]] = None, spot: bool = True,
    max_leverage: int = 20, **kw: Any,
) -> List[sc.CarryOpportunity]:
    asset = _make_perp("XYZ", 100.0, funding_apr=apr, max_leverage=max_leverage)
    df = _funding(hist if hist is not None else [apr / 8760] * 720)
    quotes = {"HlPerp": _quote(pred)} if pred is not None else {}
    f = ft.build_features(asset, asof_ms=ASOF, funding_df=df, predicted=quotes)
    return sc.scan_persistent_carry(
        {"XYZ": asset}, [_spot("XYZ", 100.0)] if spot else [], {"XYZ": f}, predicted_fundings={"XYZ": quotes},
        funding_history_by_coin={"XYZ": df}, asof_ms=ASOF, **kw,
    )


def test_stable_carry_that_repays_its_costs_is_clear() -> None:
    o = _carry()[0]
    assert o.playbook_id == "persistent_carry" and o.gates == () and o.actionable and sc.carry_triggered(o)
    assert o.breakeven_hours == pytest.approx(0.0011 / (APR / 8760))
    assert o.total_round_trip_cost_bps == pytest.approx(11.0)


def test_leverage_comes_from_the_coins_own_limit_and_raises_the_return_on_capital() -> None:
    hi, lo = _carry(max_leverage=20)[0], _carry(max_leverage=3)[0]
    assert hi.perp_leverage == 4.0 and (hi.perp_short_liq_dist_frac or 0) >= sc.CARRY_MIN_LIQ_DIST
    assert lo.perp_leverage < hi.perp_leverage and lo.capital_adjusted_apr < hi.capital_adjusted_apr


@pytest.mark.parametrize("max_lev, cap, want", [(20, 10.0, 4.0), (20, 2.5, 2.0), (3, 10.0, 2.0), (1, 10.0, 1.0)])
def test_carry_leverage_respects_venue_cap_and_liquidation_distance(max_lev: int, cap: float, want: float) -> None:
    a = _make_perp("XYZ", 100.0, max_leverage=max_lev)
    assert sc.carry_leverage(a, 10_000.0, cap=cap, fees=FeeSchedule()) == want


def test_carry_leverage_reads_the_tier_for_its_own_size() -> None:
    table = MarginTable(9, "tiered", (MarginTier(0.0, 20), MarginTier(50_000.0, 2)))
    a = dataclasses.replace(_make_perp("XYZ", 100.0), margin_table=table)
    assert sc.carry_leverage(a, 10_000.0, cap=10.0, fees=FeeSchedule()) == 4.0
    assert sc.carry_leverage(a, 500_000.0, cap=10.0, fees=FeeSchedule()) <= 2.0


def test_a_predicted_fall_or_a_fading_history_blocks_carry() -> None:
    falling = _carry(pred=APR * 0.79)[0]
    assert "FUNDING_DECAYING" in falling.gates and not sc.carry_triggered(falling)
    assert "FUNDING_DECAYING" not in _carry(pred=APR * 0.81)[0].gates
    fading = _carry(hist=[APR / 8760] * 717 + [APR / 8760 * 0.5] * 3)[0]
    assert "FUNDING_DECAYING" in fading.gates and not fading.actionable


def test_unknown_stability_is_not_stability() -> None:
    no_pred, no_hist = _carry(pred=None)[0], _carry(hist=[APR / 8760] * 100)
    assert "FUNDING_STABILITY_UNKNOWN" in no_pred.gates and not sc.carry_triggered(no_pred)
    assert "FUNDING_STABILITY_UNKNOWN" not in no_hist[0].gates                  # 100 prints are enough for the ratio
    assert "FUNDING_STABILITY_UNKNOWN" in _carry(hist=[APR / 8760] * 20)[0].gates


def test_slow_breakeven_is_blocked_even_when_funding_is_stable() -> None:
    o = _carry(apr=0.262, pred=0.262)[0]
    assert o.breakeven_hours == pytest.approx(0.0011 / (0.262 / 8760)) and o.breakeven_hours > 36
    assert "SLOW_CARRY_BREAKEVEN" in o.gates and not sc.carry_triggered(o)
    assert "SLOW_CARRY_BREAKEVEN" not in _carry(apr=0.27, pred=0.27)[0].gates


def test_a_negative_prediction_is_an_exit_not_a_signal() -> None:
    o = _carry(pred=-0.10)[0]
    assert o.auto_exit_triggered and not o.actionable and not sc.carry_triggered(o)


def test_return_below_the_hurdle_is_blocked() -> None:
    o = _carry(hurdle_apr=5.0)[0]
    assert "RETURN_BELOW_HURDLE" in o.gates


def test_the_original_carry_playbook_is_unchanged_by_the_new_parameters() -> None:
    asset = _make_perp("XYZ", 100.0, funding_apr=APR)
    df = _funding([APR / 8760] * 720)
    o = sc.scan_funding_carry({"XYZ": asset}, [_spot("XYZ", 100.0)], predicted_fundings={"XYZ": {"HlPerp": _quote(APR)}},
                              funding_history_by_coin={"XYZ": df}, asof_ms=ASOF, perp_leverage=9.0)[0]
    assert o.playbook_id == "funding_carry" and o.perp_leverage == 2.0


# ── Engine ────────────────────────────────────────────────────────────────

def test_without_features_the_bundle_holds_only_the_original_playbooks() -> None:
    b = sc.run_all_playbooks(assets={}, spot_contexts=[], candles_by_coin={}, asof_ms=ASOF, db_path=None)
    assert b.oi_compression == () and b.persistent_carry == () and b.features == {} and b.btc_gate.state == "unknown"


def _squeeze_market(env: Dict[str, Any]) -> Any:  # noqa: F811
    """BBB has crowded longs: extreme funding, open interest up 15% in a day, a quiet tape and an ask-heavy book."""
    desk, client = env["desk"], env["client"]
    client.assets["BBB"] = dataclasses.replace(client.assets["BBB"], funding_hourly=2.0 / 8760)
    last = NOW_MS - NOW_MS % (4 * HOUR)
    values = [100, 101, 102, 103, 104, 105, 115]
    df = pd.DataFrame({"ts_ms": [last - (6 - i) * 4 * HOUR for i in range(7)], "oi_base": [float(v) for v in values], "oi_usd": 0.0})
    df.index = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    desk.feeds.oi_history = lambda c: {"df": df if c == "BBB" else pd.DataFrame(), "source": "bybit_proxy", "is_proxy": True}
    return desk


def test_the_engine_finds_the_squeeze_records_the_book_and_logs_it_forward(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.db import load_book_snapshots, load_predicted_fundings

    desk = _squeeze_market(env)
    snap = desk.refresh()
    assert [(s.coin, s.side) for s in snap.bundle.oi_compression] == [("BBB", "short")]
    assert snap.shadow["by_playbook"]["oi_compression_squeeze"]["total"] == 1
    assert len(load_book_snapshots("BBB", db_path=desk.market_db)) == 1
    assert load_predicted_fundings("AAA", db_path=desk.market_db).empty
    assert desk.stage("oi_compression_squeeze", "BBB").playbook_id == "oi_compression_squeeze"


def test_the_regime_gate_never_removes_a_signal_of_the_registered_playbooks(
    env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch  # noqa: F811
) -> None:
    desk = env["desk"]
    calm = [s.coin for s in desk.refresh().bundle.xsect_momentum]
    monkeypatch.setattr(sc, "assess_btc_gate", lambda *a, **k: TREND)
    env["clock"]["t"] += 60
    snap = desk.refresh(force=True)
    assert snap.bundle.btc_gate is TREND and [s.coin for s in snap.bundle.xsect_momentum] == calm
    assert snap.shadow["by_playbook"]["xsect_momentum"]["total"] == len(calm)


def test_thirty_day_funding_is_backfilled_a_few_coins_at_a_time(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from src.crypto_desk import live

    monkeypatch.setattr(live, "HYDRATE_PER_SCAN", 1)
    desk, client = env["desk"], env["client"]
    desk.record_shadow = False
    seen: List[str] = []
    real = client.get_funding_history
    client.get_funding_history = lambda coin, *a, **k: (seen.append(coin), real(coin, *a, **k))[1]
    for _ in range(3):
        before = len(set(seen))
        desk.refresh(force=True)
        env["clock"]["t"] += 60
        assert len(set(seen)) == before + 1          # one new coin per scan, and finished ones are not asked again


def test_open_interest_near_the_trigger_is_what_spends_hourly_candles(env: Dict[str, Any]) -> None:  # noqa: F811
    desk, client = env["desk"], env["client"]
    asked: List[str] = []
    real = client.get_candle_snapshot
    client.get_candle_snapshot = lambda coin, interval, *a: (asked.append(f"{coin} {interval}"), real(coin, interval, *a))[1]
    desk.record_shadow = False
    desk.refresh()
    assert not [x for x in asked if x.endswith("1h")]
    _squeeze_market(env)
    desk._oi.clear()
    env["clock"]["t"] += 60
    desk.refresh(force=True)
    assert [x for x in asked if x.endswith("1h")] == ["BBB 1h"]


# ── Published evidence ────────────────────────────────────────────────────

def test_published_results_block_failed_playbooks_where_the_study_never_ran(tmp_path: Any) -> None:
    tiers = sc.load_validation_tiers(rows=desk_scoreboard(db_path=str(tmp_path / "empty.db")))
    assert {p: tiers[p]["status"] for p in ("xsect_momentum", "oi_washout_reversal", "neg_funding_squeeze", "funding_carry")} == {
        "xsect_momentum": "DEAD", "oi_washout_reversal": "DEAD", "neg_funding_squeeze": "DEAD", "funding_carry": "SPECULATIVE"}


def test_a_local_scoreboard_row_beats_the_published_one(tmp_path: Any) -> None:
    from src.crypto_desk.db import record_validation_result

    path = str(tmp_path / "m.db")
    record_validation_result("xsect_momentum", universe_size=1, horizon="1d", oos_windows=3, oos_passing=3, status="LEAD", db_path=path)
    rows = {r["strategy_id"]: r for r in desk_scoreboard(db_path=path)}
    assert rows["xsect_momentum"]["status"] == "LEAD" and rows["funding_carry"]["status"] == "SPECULATIVE"
    assert {r["strategy_id"] for r in desk_scoreboard(db_path=path, registry_path=None)} == {"xsect_momentum"}


def test_every_published_row_names_its_result_document() -> None:
    from pathlib import Path

    from src.paths import repo_path

    for r in registered_rows():
        assert Path(repo_path(r["details"]["source"])).is_file() and r["status"] in ("LEAD", "SPECULATIVE", "DEAD")
        day = dt.datetime.fromtimestamp(r["run_ts"], tz=dt.timezone.utc).date()
        assert dt.date(2026, 11, 29) <= day <= dt.date(2026, 12, 31)


def test_a_missing_evidence_file_is_an_error_not_an_all_clear(tmp_path: Any) -> None:
    with pytest.raises(OSError):
        desk_scoreboard(db_path=str(tmp_path / "m.db"), registry_path=str(tmp_path / "none.json"))
