"""Offline tests for `src.crypto_desk.live` (shared desk engine)."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import pytest

from src.crypto_desk import paper_book as pb
from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext, SpotAssetContext
from src.crypto_desk.live import (
    MACRO_MAX_AGE_SEC,
    CryptoDesk,
    DeskError,
    DeskFeeds,
    _exit_vwap,
    _merge_books,
    leverage_curve,
    overlay_mark,
)
from src.crypto_desk.profile import CryptoProfile, save_crypto_profile
from src.crypto_desk.staging import LeverageTicket
from tests.crypto_desk.test_phase3_audit import _spot
from tests.crypto_desk.test_scanners import _make_btc_bull_candles, _make_daily_candles, _make_deep_book, _make_perp

DAY = 86_400_000
NOW_MS = 1_760_000_000_000 - (1_760_000_000_000 % DAY) + 9 * 3_600_000
TODAY = NOW_MS - NOW_MS % DAY


class FakeClient:
    def __init__(self) -> None:
        self.candles: Dict[str, pd.DataFrame] = {
            "BTC": _make_btc_bull_candles(end_ms=TODAY),
            "ETH": _make_daily_candles(80, 2000.0, 0.001, end_ms=TODAY, seed=8),
            "AAA": _make_daily_candles(80, 10.0, 0.02, end_ms=TODAY, seed=3),
            "BBB": _make_daily_candles(80, 10.0, 0.001, end_ms=TODAY, seed=4),
        }
        self.assets: Dict[str, PerpAssetContext] = {
            c: dataclasses.replace(_make_perp(c, float(df["close"].iloc[-1])), sz_decimals=2)
            for c, df in self.candles.items()
        }
        self.spots: List[SpotAssetContext] = []
        self.fail: set[str] = set()
        self.calls: Dict[str, int] = {}
        self.thin: set[str] = set()

    def _hit(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if name in self.fail:
            raise RuntimeError(f"{name} down")

    def get_meta_and_asset_ctxs(self, **_: Any) -> Any:
        self._hit("meta")
        return dict(self.assets), {}

    def get_spot_meta_and_asset_ctxs(self) -> Any:
        self._hit("spot")
        return list(self.spots)

    def get_predicted_fundings(self) -> Any:
        self._hit("predicted")
        return {"AAA": {}}

    def get_candle_snapshot(self, coin: str, interval: str, start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
        self._hit("candles")
        if interval == "1d":
            df = self.candles.get(coin)
            if df is None:
                return []
            return [
                {"coin": coin, "interval": "1d", "open_time_ms": int(r["open_time_ms"]),
                 "close_time_ms": int(r["open_time_ms"]) + DAY - 1, "open": r["open"], "high": r["high"],
                 "low": r["low"], "close": r["close"], "volume": r["volume"], "trades": 1}
                for r in df.to_dict("records") if start_ms <= int(r["open_time_ms"]) <= end_ms
            ]
        bar = {"5m": 300_000, "15m": 900_000, "1h": 3_600_000, "4h": 14_400_000}[interval]
        px = self.assets[coin].mark_px
        first = start_ms + (-start_ms) % bar
        return [
            {"coin": coin, "interval": interval, "open_time_ms": t, "close_time_ms": t + bar - 1, "open": px,
             "high": px * 1.001, "low": px * 0.999, "close": px, "volume": 1.0, "trades": 1}
            for t in range(first, end_ms, bar)
        ]

    def get_funding_history(self, coin: str, start_ms: int, end_ms: int, *, max_pages: int = 20) -> List[Dict[str, Any]]:
        self._hit("funding")
        hour = 3_600_000
        first = start_ms + (-start_ms) % hour
        return [{"coin": coin, "time_ms": t, "funding_rate": 1e-5, "premium": 0.0, "interval_hours": 1.0}
                for t in range(first, end_ms + 1, hour)]

    def get_l2_book(self, coin: str, **_: Any) -> L2BookSnapshot:
        self._hit("book")
        if coin in self.thin:
            return L2BookSnapshot(coin, NOW_MS, ((1.0, 0.01),), ((1.01, 0.01),))
        px = self.assets[coin].mark_px if coin in self.assets else self.spots[0].mark_px
        return _make_deep_book(coin, px)

    def get_clearinghouse_state(self, user: str) -> Any:
        raise RuntimeError("no account in tests")


@pytest.fixture()
def env(tmp_path: Path) -> Dict[str, Any]:
    client = FakeClient()
    clock = {"t": NOW_MS / 1000.0}
    feeds_state: Dict[str, Any] = {"macro_fail": False}

    def macro() -> List[Any]:
        if feeds_state["macro_fail"]:
            raise RuntimeError("kalshi down")
        from tests.crypto_desk.test_pred_bridge import _macro_contract

        return [_macro_contract("KXFED", "KXFED", "Fed holds", 0.95, 0.97, 0.0, NOW_MS + 500 * 3_600_000)]

    feeds = DeskFeeds(
        client=client,  # type: ignore[arg-type]
        macro=macro,
        crypto_contracts=lambda: [],
        deribit_chain=lambda c: pd.DataFrame(),
        oi_history=lambda c: {"df": pd.DataFrame(), "source": "unavailable"},
        kraken=lambda: {},
        context=lambda: {"fear_greed": {"value": 20}},
    )
    prof_path = str(tmp_path / "crypto_profile.json")
    save_crypto_profile(CryptoProfile(), prof_path)
    desk = CryptoDesk(feeds, market_db=str(tmp_path / "m.db"), paper_db=str(tmp_path / "p.db"),
                      profile_path=prof_path, clock=lambda: clock["t"], evidence_path=None,
                      closed_research=dict)          # ticket mechanics; the ledger gate has its own tests
    return {"desk": desk, "client": client, "clock": clock, "feeds": feeds_state, "paper_db": str(tmp_path / "p.db"),
            "profile_path": prof_path}


# ── Pure helpers ──────────────────────────────────────────────────────────

def test_overlay_updates_only_the_forming_bar_and_never_bridges_a_gap() -> None:
    df = _make_daily_candles(5, 10.0, 0.0, end_ms=TODAY)
    top = float(df["high"].max()) * 2
    up = overlay_mark(df, top, NOW_MS)
    assert float(up["close"].iloc[-1]) == top and float(up["high"].iloc[-1]) == top
    assert float(up["close"].iloc[-2]) == float(df["close"].iloc[-2])
    assert float(df["close"].iloc[-1]) != top                          # input untouched
    nxt = overlay_mark(df, 11.0, NOW_MS + DAY)
    assert len(nxt) == 6 and int(nxt["open_time_ms"].iloc[-1]) == TODAY + DAY
    assert len(overlay_mark(df, 11.0, NOW_MS + 3 * DAY)) == 5


def test_leverage_curve_falls_with_stop_distance_and_is_lower_for_shorts() -> None:
    rows = leverage_curve(_make_perp("BTC", 60_000.0, max_leverage=40), buffer=3.0)
    longs = [r["long"] for r in rows]
    assert longs == sorted(longs, reverse=True)
    assert all(r["short"] <= r["long"] + 1e-9 for r in rows)
    assert next(r for r in rows if r["stop_pct"] == 5.0)["long"] < 7.0


def test_exit_vwap_walks_the_book_and_refuses_a_partial_fill() -> None:
    book = L2BookSnapshot("X", 0, ((100.0, 1.0), (99.0, 1.0)), ((101.0, 1.0),))
    assert _exit_vwap(book, "sell", 2.0) == pytest.approx(99.5)
    assert _exit_vwap(book, "sell", 2.1) is None
    assert _exit_vwap(book, "buy", 0.5) == pytest.approx(101.0)


def test_merged_book_never_counts_the_same_depth_twice() -> None:
    fine = L2BookSnapshot("X", 0, ((100.0, 1.0), (99.9, 1.0)), ((100.1, 1.0), (100.2, 1.0)))
    wide = L2BookSnapshot("X", 0, ((100.0, 2.0), (99.0, 5.0), (98.0, 7.0)), ((101.0, 5.0), (102.0, 7.0)))
    m = _merge_books(fine, wide)
    assert [p for p, _ in m.bids] == [100.0, 99.9, 98.0]
    assert [p for p, _ in m.asks] == [100.1, 100.2, 102.0]


# ── Refresh ───────────────────────────────────────────────────────────────

def test_refresh_builds_a_snapshot_and_reuses_it_for_seconds(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    snap = desk.refresh()
    assert set(snap.universe) == {"BTC", "ETH", "AAA", "BBB"}
    assert snap.macro.posture == "DEPLOY"
    assert any(s.coin == "AAA" and s.slippage_source == "l2_book" for s in snap.bundle.xsect_momentum)
    n = env["client"].calls["meta"]
    assert desk.refresh() is snap and env["client"].calls["meta"] == n
    env["clock"]["t"] += 25
    assert desk.refresh() is not snap


def test_second_refresh_does_not_redownload_history(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    desk.record_shadow = False
    desk.refresh()
    n = env["client"].calls["candles"]
    env["clock"]["t"] += 60
    desk.refresh(force=True)
    assert env["client"].calls["candles"] == n


def test_core_market_outage_raises_and_preserves_the_last_snapshot(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    snap = desk.refresh()
    env["client"].fail.add("meta")
    env["clock"]["t"] += 60
    with pytest.raises(DeskError, match="unavailable"):
        desk.refresh()
    assert desk.last is snap


def test_optional_feed_outages_degrade_visibly_instead_of_failing(env: Dict[str, Any]) -> None:
    env["client"].fail.update({"spot", "predicted"})
    snap = env["desk"].refresh()
    by = {p.name: p for p in snap.pipes}
    assert by["Hyperliquid spot"].status == "error" and by["predicted funding"].status == "error"
    assert by["Deribit BTC"].status == "error"
    assert snap.status == "DEGRADED"


def test_stale_macro_odds_expire_into_half_size(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    assert desk.refresh().macro.posture == "DEPLOY"
    env["feeds"]["macro_fail"] = True
    env["clock"]["t"] += 700
    mid = desk.refresh()
    assert mid.macro.posture == "DEPLOY"
    assert {p.name: p.status for p in mid.pipes}["macro odds"] == "stale"
    env["clock"]["t"] += MACRO_MAX_AGE_SEC
    late = desk.refresh()
    assert late.macro.posture == "HALF_SIZE" and late.macro.data_status == "DEGRADED"


def test_profile_liquidity_floor_controls_the_universe(env: Dict[str, Any]) -> None:
    save_crypto_profile(CryptoProfile(min_24h_volume_usd=1e12), env["profile_path"])
    assert env["desk"].refresh().universe == ()


# ── Tickets and paper ─────────────────────────────────────────────────────

def _stage(env: Dict[str, Any], **kw: Any) -> LeverageTicket:
    desk: CryptoDesk = env["desk"]
    desk.refresh()
    t = desk.stage("xsect_momentum", "AAA", **kw)
    assert isinstance(t, LeverageTicket)
    return t


def test_staging_then_opening_lands_in_the_desk_book_and_reserves_heat(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    t = _stage(env)
    pid = desk.open_paper(t.ticket_id, override_reason="test" if t.gates else None)
    assert desk.last is not None
    assert [r["id"] for r in desk.last.paper_rows] == [pid]
    assert desk.last.book_state.open_risk_usd == pytest.approx(t.risk_usd)
    again = desk.stage("xsect_momentum", "AAA")
    assert "DUPLICATE_POSITION" in again.gates


def test_unknown_signal_and_unknown_ticket_are_refused(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    with pytest.raises(DeskError, match="Scan"):
        desk.stage("xsect_momentum", "AAA")
    desk.refresh()
    with pytest.raises(DeskError, match="No current"):
        desk.stage("oi_washout_reversal", "AAA")
    with pytest.raises(DeskError, match="no longer"):
        desk.open_paper("L-missing")


def test_closing_uses_the_live_book_and_refuses_when_it_cannot_fill(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    t = _stage(env, order_mode="taker")
    pid = desk.open_paper(t.ticket_id, override_reason="test")
    env["client"].thin.add("AAA")
    with pytest.raises(DeskError, match="cannot fill"):
        desk.close_paper(pid)
    env["client"].fail.add("book")
    with pytest.raises(DeskError, match="No live order book"):
        desk.close_paper(pid)
    env["client"].fail.clear()
    env["client"].thin.clear()
    out = desk.close_paper(pid, tag="good_process")
    assert out["status"] == "closed" and out["exit_px"] < t.ref_px     # sold into the bid
    assert desk.last is not None and desk.last.paper_rows == ()


def test_manual_idea_is_sized_and_gated_but_never_claims_an_edge(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    desk.refresh()
    px = env["client"].assets["ETH"].mark_px
    t = desk.stage_manual("ETH", "long", stop_px=px * 0.95)
    assert "NEGATIVE_NET_EV" in t.gates and not t.stageable and not t.hard_gates
    assert t.risk_usd <= 200.0 + 1e-6 and t.target_px is None
    with pytest.raises(pb.PaperBookError, match="reason"):
        desk.open_paper(t.ticket_id)
    assert desk.open_paper(t.ticket_id, override_reason="range low") > 0
    with pytest.raises(DeskError, match="below"):
        desk.stage_manual("ETH", "long", stop_px=px * 1.05)
    with pytest.raises(DeskError, match="not an active"):
        desk.stage_manual("NOPE", "long", stop_px=1.0)


def test_shadow_sample_records_signals_once_and_ignores_the_desk_book(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    snap = desk.refresh()
    n = len(snap.bundle.xsect_momentum)
    assert n > 0 and snap.shadow["total"] == n
    env["clock"]["t"] += 60
    assert desk.refresh().shadow["total"] == n
    assert desk.last is not None and desk.last.paper_rows == ()


def test_shadow_recording_can_be_switched_off(env: Dict[str, Any]) -> None:
    env["desk"].record_shadow = False
    assert env["desk"].refresh().shadow["total"] == 0


def test_coin_detail_returns_chart_depth_and_leverage_data(env: Dict[str, Any]) -> None:
    d = env["desk"].coin_detail("AAA")
    assert d["candles"][-1]["c"] == pytest.approx(env["client"].assets["AAA"].mark_px)
    assert d["leverage_curve"] and d["slippage"] and d["rv20"] > 0
    with pytest.raises(DeskError):
        env["desk"].coin_detail("NOPE")


def test_carry_signal_stages_a_two_leg_ticket(env: Dict[str, Any]) -> None:
    client: FakeClient = env["client"]
    px = client.assets["BBB"].mark_px
    client.assets["BBB"] = dataclasses.replace(client.assets["BBB"], funding_hourly=0.9 / 8760)
    client.spots = [dataclasses.replace(_spot("BBB", px * 0.999), sz_decimals=2)]
    desk: CryptoDesk = env["desk"]
    snap = desk.refresh()
    assert [o.coin for o in snap.bundle.funding_carry] == ["BBB"]
    t: Any = desk.stage("funding_carry", "BBB")
    assert t.side == "carry" and t.spot_px == pytest.approx(px * 0.999)


# ── Request budget ────────────────────────────────────────────────────────

def test_shadow_positions_do_not_cost_requests_on_every_refresh(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    assert desk.refresh().shadow["open"] > 0
    env["clock"]["t"] += 60
    desk.refresh(force=True)
    before = dict(env["client"].calls)
    env["clock"]["t"] += 60
    desk.refresh(force=True)
    after = env["client"].calls
    assert after["candles"] == before["candles"] and after.get("funding", 0) == before.get("funding", 0)
    env["clock"]["t"] += 1900
    desk.refresh(force=True)
    assert env["client"].calls["candles"] > before["candles"]


def test_desk_positions_are_advanced_on_every_refresh(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    desk.record_shadow = False
    t = _stage(env, order_mode="taker")
    desk.open_paper(t.ticket_id, override_reason="test")
    for _ in range(2):
        before = env["client"].calls["candles"]
        env["clock"]["t"] += 60
        desk.refresh(force=True)
        assert env["client"].calls["candles"] == before + 1


def test_funding_is_requested_at_most_once_per_hour_per_coin(env: Dict[str, Any]) -> None:
    desk: CryptoDesk = env["desk"]
    base = NOW_MS - NOW_MS % 3_600_000 + 10 * 60_000
    for minutes in (0, 5, 20, 45):
        desk._funding("AAA", 2.0, base + minutes * 60_000)
    assert env["client"].calls["funding"] == 1
    df = desk._funding("AAA", 2.0, base + 48 * 60_000)
    assert int(df["time_ms"].max()) == base - 10 * 60_000        # the print on the hour is included
    desk._funding("AAA", 2.0, base + 60 * 60_000)
    assert env["client"].calls["funding"] == 2


def test_staging_does_not_wait_for_a_scan_in_progress(env: Dict[str, Any]) -> None:
    import threading

    desk: CryptoDesk = env["desk"]
    desk.refresh()
    gate = threading.Event()
    done: List[Any] = []
    with desk._lock:                       # a scan holds this for seconds
        th = threading.Thread(target=lambda: (done.append(desk.stage("xsect_momentum", "AAA")), gate.set()))
        th.start()
        assert gate.wait(10.0)
    th.join()
    assert done and done[0].coin == "AAA"


def test_oi_snapshots_skip_illiquid_coins(env: Dict[str, Any]) -> None:
    from src.crypto_desk.db import load_oi_snapshots

    client: FakeClient = env["client"]
    client.assets["BBB"] = dataclasses.replace(client.assets["BBB"], open_interest_usd=50_000.0)
    env["desk"].refresh()
    assert len(load_oi_snapshots("AAA", db_path=env["desk"].market_db)) == 1
    assert load_oi_snapshots("BBB", db_path=env["desk"].market_db).empty
