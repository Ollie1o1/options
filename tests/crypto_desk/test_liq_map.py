"""Hyperliquid liquidation map: account sample, parsing, binning and clusters (no network)."""
from __future__ import annotations

import pytest

from src.crypto_desk import liq_map as lm


def addr(i: int) -> str:
    return "0x" + f"{i:040x}"


def row(i, value, week_vlm):
    return {"ethAddress": addr(i), "accountValue": str(value),
            "windowPerformances": [["day", {"vlm": "1"}], ["week", {"vlm": str(week_vlm)}]]}


def test_pick_accounts_value_then_volume_without_repeats():
    rows = [row(1, 100, 1), row(2, 90, 1000), row(3, 1, 5000), row(4, 2, 10), {"ethAddress": "nope"}, row(1, 100, 1)]
    got = lm.pick_accounts(rows, top_value=2, top_volume=2)
    assert got == [addr(1), addr(2), addr(3), addr(4)]
    assert len(set(got)) == len(got)


def test_parse_state_keeps_open_positions():
    raw = {"assetPositions": [
        {"position": {"coin": "BTC", "szi": "0.5", "positionValue": "25000", "liquidationPx": "40000"}},
        {"position": {"coin": "ETH", "szi": "-3", "positionValue": "4500", "liquidationPx": None}},
        {"position": {"coin": "SOL", "szi": "0", "positionValue": "0", "liquidationPx": "1"}},
    ]}
    ps = lm.parse_state(raw)
    assert [(p.coin, p.long, p.value_usd, p.liq_px) for p in ps] == [("BTC", True, 25000.0, 40000.0),
                                                                    ("ETH", False, 4500.0, None)]
    assert lm.parse_state("junk") == []


def test_build_map_bins_clusters_and_coverage():
    P = lm.Position
    ps = [
        P("BTC", True, 3_000_000, 49_000),     # 1000 below = 0.5 ATR -> long bin 2 (width 500)
        P("BTC", True, 1_000_000, 48_900),     # same bin
        P("BTC", False, 200_000, 50_600),      # short bin 1, under the floor
        P("BTC", True, 500_000, 10_000),       # beyond 6 ATR
        P("BTC", False, 700_000, None),        # no liquidation price
        P("BTC", True, 100_000, 51_000),       # long with a liquidation above the price: wrong side
    ]
    m = lm.build_map("BTC", ps, price=50_000.0, atr=2_000.0, oi_usd=100_000_000.0)
    assert m["sampled_usd"] == pytest.approx(5_500_000)
    assert m["sampled_by_side"]["long"] == pytest.approx(4_600_000)
    assert m["sampled_by_side"]["short"] == pytest.approx(900_000)
    assert m["coverage"] == pytest.approx(0.055)
    assert m["cluster_floor_usd"] == pytest.approx(1_000_000)
    longs = [b for b in m["bins"] if b["side"] == "long"]
    assert len(longs) == 1 and longs[0]["value_usd"] == pytest.approx(4_000_000) and longs[0]["cluster"]
    assert longs[0]["px"] == pytest.approx((3e6 * 49_000 + 1e6 * 48_900) / 4e6)
    assert longs[0]["lo_px"] == pytest.approx(48_500) and longs[0]["hi_px"] == pytest.approx(49_000)
    shorts = [b for b in m["bins"] if b["side"] == "short"]
    assert len(shorts) == 1 and not shorts[0]["cluster"]
    assert [c["side"] for c in m["clusters"]] == ["long"]
    assert m["beyond_usd"]["long"] == pytest.approx(500_000)
    assert m["no_liq_usd"] == pytest.approx(700_000)
    assert m["wrong_side_usd"] == pytest.approx(100_000)


def test_build_map_without_open_interest_marks_no_clusters():
    m = lm.build_map("X", [lm.Position("X", True, 9e9, 90.0)], price=100.0, atr=5.0, oi_usd=None)
    assert m["coverage"] is None and m["clusters"] == [] and m["bins"]


def test_sweep_counts_failures_and_groups_by_coin():
    states = {
        addr(1): {"assetPositions": [{"position": {"coin": "BTC", "szi": "1", "positionValue": "10", "liquidationPx": "5"}}]},
        addr(2): {"assetPositions": [{"position": {"coin": "ETH", "szi": "-1", "positionValue": "7", "liquidationPx": "9"}},
                                     {"position": {"coin": "BTC", "szi": "-2", "positionValue": "3", "liquidationPx": "20"}}]},
    }

    def fetch(a):
        if a not in states:
            raise RuntimeError("boom")
        return states[a]

    seen = []
    sw = lm.sweep([addr(1), addr(2), addr(3)], fetch, now_ms=123, max_per_sec=0, progress=lambda n, t: seen.append((n, t)))
    assert (sw.accounts, sw.read, sw.failed) == (3, 2, 1)
    assert len(sw.for_coin("BTC")) == 2 and len(sw.for_coin("ETH")) == 1 and sw.for_coin("SOL") == ()
    assert sorted(seen)[-1] == (3, 3)
