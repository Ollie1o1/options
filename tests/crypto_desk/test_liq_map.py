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


def test_parse_state_reads_entry_upnl_leverage_margin_and_cohort():
    raw = {"assetPositions": [
        {"position": {
            "coin": "BTC", "szi": "2.0", "positionValue": "100000", "liquidationPx": "42000",
            "entryPx": "52000", "unrealizedPnl": "-4000", "marginUsed": "10000",
            "leverage": {"type": "isolated", "value": 10},
        }},
    ]}
    ps = lm.parse_state(raw, cohort="whale")
    assert len(ps) == 1
    p = ps[0]
    assert p.entry_px == pytest.approx(52_000.0) and p.unrealized_pnl == pytest.approx(-4_000.0)
    assert p.leverage == pytest.approx(10.0) and p.margin_used == pytest.approx(10_000.0)
    assert p.is_cross is False and p.cohort == "whale"


def test_extract_hlp_addresses_and_build_positioning_cohorts_pain_and_hlp():
    child1, child2 = addr(10), addr(11)
    addrs = lm.extract_hlp_addresses({"relationship": {"data": {"childAddresses": [child1, "bad", child2, child1]}}})
    assert addrs == [lm.HLP_VAULT_ADDRESS, child1, child2]

    P = lm.Position
    ps = [
        # Whales net long $20M, underwater (entered above 50k at 52k)
        P("BTC", True, 16_000_000, 35_000, entry_px=52_100, unrealized_pnl=-650_000, leverage=3.0, cohort="whale"),
        P("BTC", True, 4_000_000, 36_000, entry_px=52_200, unrealized_pnl=-170_000, leverage=4.0, cohort="whale"),
        P("BTC", False, 2_000_000, 62_000, entry_px=51_000, unrealized_pnl=40_000, leverage=2.0, cohort="whale"),
        # Active traders net short $15M at 14x, trapped underwater below 50k at 48.2k
        P("BTC", False, 15_000_000, 53_000, entry_px=48_200, unrealized_pnl=-560_000, leverage=14.0, cohort="active"),
        P("BTC", True, 2_000_000, 46_000, entry_px=49_500, unrealized_pnl=20_000, leverage=12.0, cohort="active"),
    ]
    hlp_ps = [P("BTC", True, 8_000_000, None, entry_px=49_800, unrealized_pnl=32_000, cohort="hlp")]
    pos = lm.build_positioning("BTC", ps, price=50_000.0, atr=2_000.0, oi_usd=200_000_000.0,
                               hlp_positions=hlp_ps, hlp_vaults_read=3)
    assert pos["divergence"] == "whales_long_active_short"
    assert pos["cohorts"]["whale"]["net_usd"] == pytest.approx(18_000_000)
    assert pos["cohorts"]["active"]["net_usd"] == pytest.approx(-13_000_000)
    assert pos["cohorts"]["active"]["avg_leverage_short"] == pytest.approx(14.0)
    sides = {z["side"] for z in pos["pain_zones"]}
    assert sides == {"long", "short"}
    assert any(z["side"] == "long" and z["above"] and z["value_usd"] == pytest.approx(20_000_000) for z in pos["pain_zones"])
    assert any(z["side"] == "short" and not z["above"] and z["value_usd"] == pytest.approx(15_000_000) for z in pos["pain_zones"])
    assert pos["hlp"]["side"] == "long" and pos["hlp"]["net_usd"] == pytest.approx(8_000_000)
    assert pos["hlp"]["oi_share"] == pytest.approx(0.04) and pos["hlp"]["vaults_read"] == 3


def test_sweep_keeps_hlp_separate_from_registered_sample():
    states = {
        addr(1): {"assetPositions": [{"position": {"coin": "BTC", "szi": "1", "positionValue": "10", "liquidationPx": "5"}}]},
        addr(99): {"assetPositions": [{"position": {"coin": "BTC", "szi": "-5", "positionValue": "50", "liquidationPx": None}}]},
    }
    sw = lm.sweep([addr(1)], lambda a: states[a], now_ms=10, max_per_sec=0,
                  cohorts={addr(1): "whale"}, hlp_addresses=[addr(99)])
    assert sw.accounts == 1 and sw.read == 1
    assert len(sw.for_coin("BTC")) == 1 and sw.for_coin("BTC")[0].cohort == "whale"
    assert len(sw.hlp_for_coin("BTC")) == 1 and sw.hlp_for_coin("BTC")[0].cohort == "hlp"
    assert sw.hlp_vaults_read == 1 and sw.hlp_vaults_total == 1


def test_a_finished_read_round_trips_through_json_unchanged():
    import json

    states = {
        addr(1): {"assetPositions": [
            {"position": {"coin": "BTC", "szi": "1", "positionValue": "10", "liquidationPx": "5", "entryPx": "9",
                          "unrealizedPnl": "-1", "leverage": {"type": "isolated", "value": 3}, "marginUsed": "3"}},
            {"position": {"coin": "ETH", "szi": "-2", "positionValue": "40", "liquidationPx": None}},
        ]},
        addr(2): RuntimeError("unreadable"),
        addr(99): {"assetPositions": [
            {"position": {"coin": "BTC", "szi": "-5", "positionValue": "50", "liquidationPx": "70"}}]},
    }

    def fetch(a):
        got = states[a]
        if isinstance(got, Exception):
            raise got
        return got

    sw = lm.sweep([addr(1), addr(2)], fetch, now_ms=1_700_000_000_000, max_per_sec=0,
                  cohorts={addr(1): "whale", addr(2): "active"}, hlp_addresses=[addr(99)])
    back = lm.sweep_from_payload(json.loads(json.dumps(lm.sweep_to_payload(sw))))
    assert back == sw


def test_a_saved_read_in_another_layout_is_ignored():
    assert lm.sweep_from_payload(None) is None
    assert lm.sweep_from_payload({"v": 0}) is None
    assert lm.sweep_from_payload({"v": 1, "fields": ["coin"], "asof_ms": 1}) is None
