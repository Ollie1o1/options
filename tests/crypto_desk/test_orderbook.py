"""Unit & invariant tests for Hyperliquid L2 n-count parsing, wall/spoof/air-pocket analyzer & persistence."""
from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

from src.crypto_desk.db import insert_l2_depth_snapshots, load_l2_depth_snapshots
from src.crypto_desk.hyperliquid import L2BookSnapshot, parse_l2_book
from src.crypto_desk.live import CryptoDesk, DeskFeeds, _merge_books
from src.crypto_desk.orderbook import analyze_order_book, classify_wall, l2_depth_snapshot_row
from src.crypto_desk.profile import CryptoProfile, save_crypto_profile
from src.crypto_desk.trade_lab import build_evidence_compass, simulate_trade_lab
from tests.crypto_desk.test_live import FakeClient, NOW_MS, TODAY
from tests.crypto_desk.test_scanners import _make_btc_bull_candles, _make_daily_candles, _make_perp


def _make_rich_macro_book(
    coin: str = "ETH",
    mid: float = 100.0,
    *,
    ts_ms: int = NOW_MS,
) -> Tuple[L2BookSnapshot, L2BookSnapshot]:
    """Fine book (±0.4%) + Macro book (±6%) with explicit structural shelves, spoof wall, and air-pocket."""
    fine_bids = tuple((mid * (1.0 - 0.0002 * (i + 1)), 120.0) for i in range(15))
    fine_asks = tuple((mid * (1.0 + 0.0002 * (i + 1)), 120.0) for i in range(15))
    fine_bn = tuple(8 for _ in range(15))
    fine_an = tuple(8 for _ in range(15))
    fine = L2BookSnapshot(coin, ts_ms, fine_bids, fine_asks, bid_counts=fine_bn, ask_counts=fine_an)

    # Macro book covering 94.0 .. 106.0 in 0.5 steps
    # Bid side:
    #   99.5..98.5 normal (~$20k each), 98.5 has CONCENTRATED/SPOOFABLE whale wall ($300k, n=2)
    #   97.5 is an AIR-POCKET ($500 only!)
    #   97.0 has a MAJOR STRUCTURAL SHELF ($280k, n=25)
    #   96.5..94.0 normal ($20k each, n=12)
    m_bids_raw: List[Tuple[float, float, int]] = [
        (99.5, 250.0, 14),
        (99.0, 220.0, 12),
        (98.5, 3050.0, 2),   # concentrated spoofable wall (~$300k, n=2)
        (98.0, 210.0, 11),
        (97.5, 5.0, 1),      # air pocket around $97.5 (~$487)
        (97.0, 2900.0, 25),  # major structural shelf (~$281k, n=25)
        (96.5, 220.0, 12),
        (96.0, 210.0, 11),
        (95.5, 200.0, 10),
        (95.0, 220.0, 12),
        (94.5, 200.0, 10),
        (94.0, 210.0, 11),
    ]
    # Ask side:
    #   104.0 has MAJOR STRUCTURAL ASK WALL ($290k, n=22) blocking target at 105.0
    m_asks_raw: List[Tuple[float, float, int]] = [
        (100.5, 220.0, 12),
        (101.0, 210.0, 11),
        (101.5, 200.0, 10),
        (102.0, 210.0, 12),
        (102.5, 200.0, 10),
        (103.0, 210.0, 11),
        (103.5, 200.0, 10),
        (104.0, 2800.0, 22),  # major structural ask wall (~$291k, n=22)
        (104.5, 200.0, 10),
        (105.0, 210.0, 11),
        (105.5, 200.0, 10),
        (106.0, 210.0, 11),
    ]
    macro = L2BookSnapshot(
        coin=coin,
        time_ms=ts_ms,
        bids=tuple((p, s) for p, s, _ in m_bids_raw),
        asks=tuple((p, s) for p, s, _ in m_asks_raw),
        bid_counts=tuple(n for _, _, n in m_bids_raw),
        ask_counts=tuple(n for _, _, n in m_asks_raw),
    )
    return fine, macro


def test_parse_l2_book_preserves_order_counts_and_merge_books_compat() -> None:
    payload = {
        "coin": "ETH",
        "time": 1700000000000,
        "levels": [
            [{"px": "3048.0", "sz": "50.0", "n": 18}, {"px": "3049.5", "sz": "20.0", "n": 2}],
            [{"px": "3052.0", "sz": "40.0", "n": 15}, {"px": "3050.5", "sz": "10.0", "n": 1}],
        ],
    }
    book = parse_l2_book(payload)
    # Bids sorted desc, asks asc; counts remain aligned to sorted prices
    assert book.bids == ((3049.5, 20.0), (3048.0, 50.0))
    assert book.bid_counts == (2, 18)
    assert book.asks == ((3050.5, 10.0), (3052.0, 40.0))
    assert book.ask_counts == (1, 15)
    assert book.has_order_counts is True

    # Missing `n` remains backwards compatible
    legacy_payload = {
        "coin": "ETH",
        "time": 1700000000000,
        "levels": [
            [{"px": "3049.5", "sz": "20.0"}],
            [{"px": "3050.5", "sz": "10.0"}],
        ],
    }
    legacy = parse_l2_book(legacy_payload)
    assert legacy.bid_counts == () and legacy.ask_counts == () and legacy.has_order_counts is False

    # _merge_books preserves order counts cleanly
    fine = L2BookSnapshot("X", 0, ((100.0, 1.0), (99.9, 1.0)), ((100.1, 1.0), (100.2, 1.0)), (3, 4), (5, 6))
    wide = L2BookSnapshot("X", 0, ((100.0, 2.0), (99.0, 5.0), (98.0, 7.0)), ((101.0, 5.0), (102.0, 7.0)), (10, 12, 20), (11, 19))
    merged = _merge_books(fine, wide)
    assert [p for p, _ in merged.bids] == [100.0, 99.9, 98.0]
    assert merged.bid_counts == (3, 4, 20)
    assert [p for p, _ in merged.asks] == [100.1, 100.2, 102.0]
    assert merged.ask_counts == (5, 6, 19)


def test_orderbook_multi_band_walls_spoof_hazards_and_maker_alo() -> None:
    assert classify_wall(100_000.0, 15)[0] == "structural_shelf"
    assert classify_wall(100_000.0, 2)[0] == "concentrated_spoofable"
    assert classify_wall(100_000.0, 2)[2] is True
    assert classify_wall(100_000.0, 6)[0] == "mixed_cluster"
    assert classify_wall(100_000.0, None)[0] == "unknown_n"

    fine, macro = _make_rich_macro_book("ETH", 100.0)
    # Long entry 100, stop 97.5 (in front of 97.0 structural shelf AND inside air-pocket!), target 105 (behind 104.0 ask wall!)
    res = analyze_order_book(
        fine,
        macro,
        side="long",
        entry_px=100.0,
        stop_px=97.5,
        target_px=105.0,
        liq_px=80.0,
        notional_usd=5_000.0,
        asof_ms=NOW_MS,
    )
    assert res["available"] is True
    assert res["has_order_counts"] is True
    assert len(res["bands"]) == 3
    b50 = next(b for b in res["bands"] if b["band_pct"] == 0.05)
    assert b50["covered"] is True and b50["bid_orders_n"] > 50

    bid_by_px = {w["px"]: w for w in res["bid_walls"]}
    ask_by_px = {w["px"]: w for w in res["ask_walls"]}
    assert bid_by_px[97.0]["classification"] == "structural_shelf" and bid_by_px[97.0]["spoof_risk"] is False
    assert bid_by_px[98.5]["classification"] == "concentrated_spoofable" and bid_by_px[98.5]["spoof_risk"] is True
    assert ask_by_px[104.0]["classification"] == "structural_shelf"

    codes = {h["code"] for h in res["hazards"]}
    assert "STOP_SWEEP_RISK" in codes
    assert "SPOOF_WALL_RELIANCE" in codes
    assert "TARGET_WALL_STALL" in codes
    assert "STOP_AIR_POCKET" in codes

    # Maker ALO must NEVER lean on the spoofable $98.5 wall; with no structural shelf within 2.5% (97.0 is 3% away),
    # it falls back to passive top-of-book! Now test when structural shelf sits at 98.0 (within 2.5%).
    assert res["maker_alo_suggestion"]["basis"] == "top_of_book"

    macro_near = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=((99.5, 200.0), (98.5, 2500.0), (98.0, 200.0), (97.0, 200.0)),
        asks=((100.5, 200.0), (101.5, 200.0), (102.5, 200.0), (103.5, 200.0)),
        bid_counts=(12, 22, 10, 10),
        ask_counts=(12, 10, 10, 10),
    )
    res_alo = analyze_order_book(fine, macro_near, side="long", entry_px=100.0, stop_px=95.0, asof_ms=NOW_MS)
    assert res_alo["maker_alo_suggestion"]["basis"] == "structural_shelf"
    assert res_alo["maker_alo_suggestion"]["anchor_shelf_px"] == pytest.approx(98.5)
    assert res_alo["maker_alo_suggestion"]["suggested_px"] <= float(fine.best_bid or 100.0)


def test_l2_depth_snapshots_persistence_roundtrip(tmp_path: Path) -> None:
    db = str(tmp_path / "market.db")
    fine, macro = _make_rich_macro_book("ETH", 100.0, ts_ms=NOW_MS)

    # Archive 3 prior snapshots 10m, 20m, 30m earlier containing the $97.0 structural bid wall (but NOT a $101.5 ask wall)
    prior_rows = []
    for k in (1, 2, 3):
        t_prev = NOW_MS - k * 600_000
        a_prev = analyze_order_book(fine, macro, asof_ms=t_prev)
        row = l2_depth_snapshot_row(a_prev, ts_ms=t_prev)
        assert row is not None
        prior_rows.append(row)
    assert insert_l2_depth_snapshots(prior_rows, db_path=db) == 3

    loaded = load_l2_depth_snapshots("ETH", limit=10, db_path=db)
    assert len(loaded) == 3

    # Add a brand new flashing ask wall at 101.5 in the live book
    flashing_macro = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=macro.bids,
        asks=((100.5, 200.0), (101.5, 3500.0), *macro.asks[2:]),
        bid_counts=macro.bid_counts,
        ask_counts=(12, 2, *macro.ask_counts[2:]),
    )
    live = analyze_order_book(fine, flashing_macro, recent_snapshots=loaded, asof_ms=NOW_MS)
    w_97 = next(w for w in live["bid_walls"] if w["px"] == 97.0)
    w_1015 = next(w for w in live["ask_walls"] if w["px"] == 101.5)
    assert w_97["persistence_status"] == "persistent" and w_97["persistence_hits"] == 3
    assert w_1015["persistence_status"] == "new_or_flashing" and w_1015["persistence_hits"] == 0


def test_strict_honesty_orderbook_skew_never_alters_model_probabilities() -> None:
    btc_df = _make_btc_bull_candles(end_ms=TODAY)
    eth_df = _make_daily_candles(120, 3_000.0, 0.001, end_ms=TODAY, seed=19)
    mark = float(eth_df["close"].iloc[-1])
    asset = dataclasses.replace(_make_perp("ETH", mark, max_leverage=25), funding_hourly=0.05 / 8760.0)
    prof = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)

    # Identical top-of-book touch (so entry_px and slippage are 100% identical)
    fine = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=tuple((mark * (1.0 - 0.0002 * (i + 1)), 200.0) for i in range(10)),
        asks=tuple((mark * (1.0 + 0.0002 * (i + 1)), 200.0) for i in range(10)),
        bid_counts=tuple(15 for _ in range(10)),
        ask_counts=tuple(15 for _ in range(10)),
    )
    # Massive bid-heavy macro vs massive ask-heavy macro
    macro_bid_heavy = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=tuple((mark * (1.0 - 0.005 * (i + 1)), 5000.0) for i in range(10)),
        asks=tuple((mark * (1.0 + 0.005 * (i + 1)), 100.0) for i in range(10)),
        bid_counts=tuple(20 for _ in range(10)),
        ask_counts=tuple(20 for _ in range(10)),
    )
    macro_ask_heavy = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=tuple((mark * (1.0 - 0.005 * (i + 1)), 100.0) for i in range(10)),
        asks=tuple((mark * (1.0 + 0.005 * (i + 1)), 5000.0) for i in range(10)),
        bid_counts=tuple(20 for _ in range(10)),
        ask_counts=tuple(20 for _ in range(10)),
    )

    sim_b = simulate_trade_lab(
        asset=asset, profile=prof, side="long", compare_both=False, stop_pct=0.05, target_r=2.0,
        hold_hours=72.0, daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS,
        book=fine, fine_book=fine, macro_book=macro_bid_heavy,
    )
    sim_a = simulate_trade_lab(
        asset=asset, profile=prof, side="long", compare_both=False, stop_pct=0.05, target_r=2.0,
        hold_hours=72.0, daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS,
        book=fine, fine_book=fine, macro_book=macro_ask_heavy,
    )

    # STRICT HONESTY: MC and Empirical probabilities & EV must be bit-for-bit identical!
    for key in ("p_profit", "p_target", "p_stop", "ev_usd"):
        assert sim_b["primary"]["models"]["monte_carlo"]["zero_drift"][key] == pytest.approx(
            sim_a["primary"]["models"]["monte_carlo"]["zero_drift"][key], abs=1e-12
        )
        assert sim_b["primary"]["models"]["empirical"]["all_history"][key] == pytest.approx(
            sim_a["primary"]["models"]["empirical"]["all_history"][key], abs=1e-12
        )

    # Compass Book pillar reflects real structural imbalance
    pil_b = next(p for p in sim_b["compass"]["pillars"] if p["id"] == "orderbook")
    pil_a = next(p for p in sim_a["compass"]["pillars"] if p["id"] == "orderbook")
    assert pil_b["lean"] == "long" and pil_a["lean"] == "short"

    # Spoofable/concentrated wall ONLY (n=1) forces Compass Book pillar lean to NEUTRAL!
    spoof_only_macro = L2BookSnapshot(
        "ETH", NOW_MS,
        bids=((mark * 0.995, 50.0), (mark * 0.99, 5000.0), (mark * 0.985, 50.0), (mark * 0.98, 50.0)),
        asks=((mark * 1.005, 50.0), (mark * 1.01, 50.0), (mark * 1.015, 50.0), (mark * 1.02, 50.0)),
        bid_counts=(5, 1, 5, 5),
        ask_counts=(5, 5, 5, 5),
    )
    ob_spoof = analyze_order_book(fine, spoof_only_macro, asof_ms=NOW_MS)
    comp_spoof = build_evidence_compass(
        asset, daily=eth_df, asof_ms=NOW_MS, btc_gate=None, btc_corr=None, micro=None,
        deribit_info={"available": False}, rv20=0.6, divergence=None, orderbook=ob_spoof,
    )
    pil_s = next(p for p in comp_spoof["pillars"] if p["id"] == "orderbook")
    assert pil_s["lean"] == "neutral" and "spoof" in pil_s["detail"].lower()


def test_fetch_dual_books_degrades_gracefully_when_macro_fails(tmp_path: Path) -> None:
    class _DualClient(FakeClient):
        def __init__(self) -> None:
            super().__init__()
            self.fail_macro = False
            self.seen_sig_figs: List[Any] = []

        def get_l2_book(self, coin: str, *, n_sig_figs: Any = None, mantissa: Any = None) -> L2BookSnapshot:
            self.seen_sig_figs.append(n_sig_figs)
            if n_sig_figs is not None and self.fail_macro:
                raise RuntimeError("macro endpoint timeout")
            fine, macro = _make_rich_macro_book(coin, self.assets[coin].mark_px)
            return fine if n_sig_figs is None else macro

    cli = _DualClient()
    feeds = DeskFeeds(
        client=cli,  # type: ignore[arg-type]
        macro=lambda: [], crypto_contracts=lambda: [], deribit_chain=lambda c: __import__("pandas").DataFrame(),
        oi_history=lambda c: {"df": __import__("pandas").DataFrame(), "source": "unavailable"},
        kraken=lambda: {}, context=lambda: {},
    )
    pp = str(tmp_path / "p.json")
    save_crypto_profile(CryptoProfile(), pp)
    desk = CryptoDesk(feeds, market_db=str(tmp_path / "m.db"), paper_db=str(tmp_path / "p.db"), profile_path=pp, clock=lambda: NOW_MS / 1000.0, evidence_path=None)

    fine, macro = desk.fetch_dual_books("ETH")
    assert fine is not None and macro is not None
    assert None in cli.seen_sig_figs and 3 in cli.seen_sig_figs

    # Macro outage degrades to (fine, None) cleanly
    cli.fail_macro = True
    fine2, macro2 = desk.fetch_dual_books("ETH")
    assert fine2 is not None and macro2 is None
