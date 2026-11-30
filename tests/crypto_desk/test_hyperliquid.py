"""Offline unit tests for `src.crypto_desk.hyperliquid`."""
from __future__ import annotations

import math
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.crypto_desk.db import load_oi_snapshots
from src.crypto_desk.hyperliquid import (
    HL_FUNDING_PAGE_LIMIT,
    HyperliquidClient,
    TokenBucketRateLimiter,
    filter_liquid_universe,
    is_k_prefixed_perp,
    match_spot_for_perp,
    parse_margin_tables,
    parse_spot_meta_and_asset_ctxs,
    perp_to_spot_multiplier,
    resolve_unit_alias,
    spot_px_for_perp,
)
from src.crypto_desk.pricing import compute_carry_breakeven


class _FakeClock:
    def __init__(self, start: float = 0.0) -> None:
        self.now = start
        self.sleeps: List[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


def test_token_bucket_rate_limiter_enforces_900_wt_per_min() -> None:
    clk = _FakeClock(100.0)
    rl = TokenBucketRateLimiter(rate_per_min=900.0, capacity=900.0, clock=clk.time, sleeper=clk.sleep)

    # First 900 weight completes with zero sleeps (45 x 20 wt)
    for _ in range(45):
        assert rl.acquire(20.0) == 0.0
    assert clk.sleeps == []
    assert rl.available_tokens == pytest.approx(0.0)

    # Next 30 wt requires exactly 2.0s at 15 wt/sec (900 / 60)
    slept = rl.acquire(30.0)
    assert slept == pytest.approx(2.0)
    assert clk.sleeps == [pytest.approx(2.0)]

    # Post-response surcharge deducts tokens for subsequent requests
    rl.charge_extra(15.0)
    slept2 = rl.acquire(15.0)
    assert slept2 == pytest.approx(2.0)

    # Invalid rate above Hyperliquid hard limit rejected
    with pytest.raises(ValueError):
        TokenBucketRateLimiter(rate_per_min=1500.0)


def test_meta_and_asset_ctxs_margin_tables_and_oi_sync() -> None:
    fixture = [
        {
            "universe": [
                {"name": "BTC", "szDecimals": 5, "maxLeverage": 40, "marginTableId": 56},
                {"name": "MEME", "szDecimals": 0, "maxLeverage": 3, "marginTableId": 3, "onlyIsolated": True},
                {"name": "DEAD", "szDecimals": 2, "maxLeverage": 5, "isDelisted": True},
            ],
            "marginTables": [
                [
                    56,
                    {
                        "description": "btc_56",
                        "marginTiers": [
                            {"lowerBound": "0.0", "maxLeverage": 40},
                            {"lowerBound": "150000000.0", "maxLeverage": 20},
                        ],
                    },
                ],
            ],
        },
        [
            {
                "funding": "0.0000125",
                "openInterest": "10000.0",
                "prevDayPx": "95000.0",
                "dayNtlVlm": "5000000000.0",
                "oraclePx": "100000.0",
                "markPx": "100050.0",
                "midPx": "100025.0",
                "premium": "0.0005",
                "impactPxs": ["100010.0", "100040.0"],
            },
            {
                "funding": "-0.0002",
                "openInterest": "2000000.0",
                "prevDayPx": "1.0",
                "dayNtlVlm": "8000000.0",
                "oraclePx": "1.1",
                "markPx": "1.1",
                "midPx": "1.1",
            },
            {
                "funding": "0.0",
                "openInterest": "0.0",
                "prevDayPx": "1.0",
                "dayNtlVlm": "0.0",
                "oraclePx": "1.0",
                "markPx": "1.0",
            },
        ],
    ]
    client = HyperliquidClient(transport=lambda url, payload, timeout: fixture)
    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "market.db")
        assets, tables = client.get_meta_and_asset_ctxs(record_oi_db_path=db_file)

        assert "DEAD" not in assets
        assert set(assets.keys()) == {"BTC", "MEME"}
        assert 56 in tables
        btc = assets["BTC"]
        assert btc.max_leverage == 40
        assert btc.open_interest_usd == pytest.approx(1_000_000_000.0)
        assert btc.margin_table.lookup(200_000_000.0)[0] == 20  # Tier 2 leverage!
        assert assets["MEME"].only_isolated is True
        assert assets["MEME"].margin_table.lookup(10_000.0)[1] == pytest.approx(1.0 / 6.0)

        # Filter liquid universe
        liq = filter_liquid_universe(assets, min_day_vlm_usd=5_000_000.0, min_oi_usd=1_000_000.0)
        assert [a.coin for a in liq] == ["BTC", "MEME"]

        # Native HL OI snapshots persisted to SQLite
        btc_oi = load_oi_snapshots("BTC", venue="hyperliquid", db_path=db_file)
        assert len(btc_oi) == 1
        assert float(btc_oi["oi_usd"].iloc[0]) == pytest.approx(1_000_000_000.0)


def test_spot_meta_at_index_and_unit_token_aliases() -> None:
    # Ensure Unit aliases map properly WITHOUT mangling UNI / UMA / USDC
    assert resolve_unit_alias("UBTC") == "BTC"
    assert resolve_unit_alias("UETH") == "ETH"
    assert resolve_unit_alias("USOL") == "SOL"
    assert resolve_unit_alias("UNI") == "UNI"
    assert resolve_unit_alias("UMA") == "UMA"
    assert resolve_unit_alias("USDC") == "USDC"

    spot_fixture = [
        {
            "tokens": [
                {"name": "USDC", "szDecimals": 8, "index": 0},
                {"name": "UBTC", "szDecimals": 5, "index": 197},
                {"name": "UETH", "szDecimals": 4, "index": 221},
                {"name": "USOL", "szDecimals": 2, "index": 254},
                {"name": "UNI", "szDecimals": 2, "index": 300},
            ],
            "universe": [
                {"name": "@142", "tokens": [197, 0], "index": 142, "isCanonical": True},
                {"name": "@151", "tokens": [221, 0], "index": 151, "isCanonical": True},
                {"name": "@156", "tokens": [254, 0], "index": 156, "isCanonical": True},
                {"name": "@199", "tokens": [300, 0], "index": 199, "isCanonical": True},
            ],
        },
        [
            {"coin": "@142", "markPx": "100000.0", "midPx": "100005.0", "dayNtlVlm": "50000000.0"},
            {"coin": "@151", "markPx": "3500.0", "midPx": "3500.5", "dayNtlVlm": "30000000.0"},
            {"coin": "@156", "markPx": "200.0", "midPx": "200.1", "dayNtlVlm": "20000000.0"},
            {"coin": "@199", "markPx": "12.0", "midPx": "12.01", "dayNtlVlm": "1000000.0"},
        ],
    ]
    client = HyperliquidClient(transport=lambda url, payload, timeout: spot_fixture)
    spots = client.get_spot_meta_and_asset_ctxs()
    assert len(spots) == 4

    btc_spot = match_spot_for_perp("BTC", spots)
    assert btc_spot is not None
    assert btc_spot.pair_name == "@142"
    assert btc_spot.display_pair == "UBTC/USDC"
    assert btc_spot.canonical_coin == "BTC"
    assert btc_spot.asset_id == 10_142

    uni_spot = match_spot_for_perp("UNI", spots)
    assert uni_spot is not None
    assert uni_spot.canonical_coin == "UNI"
    assert match_spot_for_perp("NI", spots) is None


def test_predicted_fundings_interval_normalization() -> None:
    fixture = [
        [
            "BTC",
            [
                ["HlPerp", {"fundingRate": "0.00002", "nextFundingTime": 1700003600000, "fundingIntervalHours": 1}],
                ["BinPerp", {"fundingRate": "0.00016", "nextFundingTime": 1700028800000, "fundingIntervalHours": 8}],
                ["BybitPerp", {"fundingRate": "0.00008", "nextFundingTime": 1700014400000, "fundingIntervalHours": 4}],
            ],
        ],
        [
            "ALT",
            [
                ["HlPerp", {"fundingRate": "-0.0001", "nextFundingTime": 1700003600000, "fundingIntervalHours": 1}],
                ["BinPerp", None],
            ],
        ],
    ]
    client = HyperliquidClient(transport=lambda url, payload, timeout: fixture)
    pf = client.get_predicted_fundings()

    # All three BTC venues have identical 0.00002/hr rate after interval normalization!
    assert pf["BTC"]["HlPerp"].funding_rate_hourly == pytest.approx(0.00002)
    assert pf["BTC"]["BinPerp"].funding_rate_hourly == pytest.approx(0.00002)
    assert pf["BTC"]["BybitPerp"].funding_rate_hourly == pytest.approx(0.00002)
    assert pf["BTC"]["BybitPerp"].interval_hours == 4.0
    assert "BinPerp" not in pf["ALT"]
    assert pf["ALT"]["HlPerp"].funding_rate_hourly == pytest.approx(-0.0001)


def test_funding_history_500_row_pagination_and_item_weight() -> None:
    calls: List[Dict[str, Any]] = []
    base_ts = 1_700_000_000_000
    hour_ms = 3_600_000
    total_rows = 1_120  # 500 + 500 + 120 = 3 pages

    def transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        calls.append(payload)
        start = int(payload["startTime"])
        out = []
        for i in range(total_rows):
            ts = base_ts + i * hour_ms
            if ts >= start:
                out.append(
                    {
                        "coin": "BTC",
                        "fundingRate": "0.0000125",
                        "premium": "0.0001",
                        "time": ts,
                    }
                )
                if len(out) >= HL_FUNDING_PAGE_LIMIT:
                    break
        return out

    clk = _FakeClock(0.0)
    rl = TokenBucketRateLimiter(rate_per_min=900.0, capacity=900.0, clock=clk.time, sleeper=clk.sleep)
    client = HyperliquidClient(transport=transport, rate_limiter=rl)

    rows = client.get_funding_history("BTC", start_ms=base_ts)
    assert len(calls) == 3
    assert len(rows) == total_rows
    assert rows[0]["time_ms"] == base_ts
    assert rows[-1]["time_ms"] == base_ts + (total_rows - 1) * hour_ms
    # Weight charged: 3 * 20 base + ceil(500/20)=25 + ceil(500/20)=25 + ceil(120/20)=6 = 116
    assert rl.total_weight_charged == pytest.approx(60.0 + 25.0 + 25.0 + 6.0)


def test_candle_snapshot_and_l2_book_and_readonly_wallet_guards() -> None:
    def transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        t = payload["type"]
        if t == "candleSnapshot":
            return [
                {"t": 1700000000000, "T": 1700014399999, "s": "ETH", "i": "4h", "o": "3000", "h": "3100", "l": "2950", "c": "3050", "v": "1200", "n": 420}
            ]
        if t == "l2Book":
            return {
                "coin": "ETH",
                "time": 1700000000000,
                "levels": [
                    [{"px": "3049.5", "sz": "20.0", "n": 4}, {"px": "3048.0", "sz": "50.0", "n": 8}],
                    [{"px": "3050.5", "sz": "20.0", "n": 3}, {"px": "3052.0", "sz": "50.0", "n": 9}],
                ],
            }
        if t == "clearinghouseState":
            return {
                "marginSummary": {"accountValue": "12500.5", "totalNtlPos": "25000", "totalRawUsd": "12500.5", "totalMarginUsed": "5000"},
                "withdrawable": "7500.5",
                "assetPositions": [
                    {
                        "position": {
                            "coin": "ETH",
                            "szi": "5.0",
                            "entryPx": "3000.0",
                            "positionValue": "15250.0",
                            "unrealizedPnl": "250.0",
                            "returnOnEquity": "0.05",
                            "liquidationPx": "2500.0",
                            "marginUsed": "5000.0",
                            "leverage": {"type": "isolated", "value": 3},
                            "cumFunding": {"sinceOpen": "-12.5", "allTime": "-45.0"},
                        }
                    }
                ],
            }
        if t == "spotClearinghouseState":
            return {"balances": [{"coin": "UBTC", "token": 197, "total": "0.25", "hold": "0.05", "entryNtl": "24000.0"}]}
        if t == "userFunding":
            return [{"time": 1700003600000, "hash": "0x0", "delta": {"type": "funding", "coin": "ETH", "usdc": "-1.25", "szi": "5.0", "fundingRate": "0.0000125"}}]
        raise AssertionError(f"Unexpected payload type: {t}")

    client = HyperliquidClient(transport=transport)
    candles = client.get_candle_snapshot("ETH", "4h", 1700000000000, 1700014400000)
    assert len(candles) == 1
    assert candles[0]["close"] == pytest.approx(3050.0)

    with pytest.raises(ValueError):
        client.get_candle_snapshot("ETH", "7m", 0, 1000)

    book = client.get_l2_book("ETH")
    assert book.best_bid == pytest.approx(3049.5)
    assert book.best_ask == pytest.approx(3050.5)
    liq = book.assess_liquidity("long", 10_000.0)
    assert liq.illiquid_book is False

    valid_addr = "0x1234567890abcdef1234567890abcdef12345678"
    ch = client.get_clearinghouse_state(valid_addr)
    assert ch["margin_summary"]["account_value_usd"] == pytest.approx(12500.5)
    assert ch["positions"][0]["side"] == "long"

    spot_bal = client.get_spot_clearinghouse_state(valid_addr)
    assert spot_bal[0]["canonical_coin"] == "BTC"
    assert spot_bal[0]["available"] == pytest.approx(0.20)

    uf = client.get_user_funding(valid_addr, start_ms=1700000000000)
    assert uf[0]["usdc"] == pytest.approx(-1.25)

    # Private key (64 hex chars) MUST raise ValueError BEFORE touching transport
    called = False

    def fail_transport(*args: Any) -> Any:
        nonlocal called
        called = True
        raise AssertionError("Transport must not be invoked with a private key!")

    guarded = HyperliquidClient(transport=fail_transport)
    with pytest.raises(ValueError):
        guarded.get_clearinghouse_state("0x" + "ab" * 32)
    assert called is False


def test_funding_history_anti_infinite_loop_guard_and_zero_size_position_filter() -> None:
    # Server keeps returning 500 rows with stale timestamps -> anti-loop guard breaks cleanly
    stale_calls = 0

    def stale_transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        nonlocal stale_calls
        stale_calls += 1
        return [
            {"coin": "BTC", "fundingRate": "0.00001", "premium": "0.0", "time": 1_700_000_000_000}
            for _ in range(HL_FUNDING_PAGE_LIMIT)
        ]

    client = HyperliquidClient(transport=stale_transport)
    rows = client.get_funding_history("BTC", start_ms=1_700_000_000_000, max_pages=10)
    assert stale_calls == 2  # Page 1 advances cur to ts+1; page 2 sees max_ts < cur and stops
    assert len(rows) == 1

    # Clearinghouse state skips closed zero-szi positions
    zero_client = HyperliquidClient(
        transport=lambda url, payload, timeout: {
            "marginSummary": {"accountValue": "100.0"},
            "assetPositions": [{"position": {"coin": "BTC", "szi": "0.0"}}],
        }
    )
    st = zero_client.get_clearinghouse_state("0x" + "11" * 20)
    assert st["positions"] == []


def test_review_regressions_kbonk_spot_candle_gap_user_funding_and_mt_limiter() -> None:
    # 1. match_spot_for_perp finds UBONK/USDC for BOTH 'kBONK' and 'KBONK'
    spot_payload = [
        {
            "tokens": [
                {"name": "USDC", "index": 0, "szDecimals": 8},
                {"name": "UBONK", "index": 400, "szDecimals": 0},
                {"name": "ORPHAN", "index": 401, "szDecimals": 0},
            ],
            "universe": [
                {"name": "@200", "tokens": [400, 0], "index": 200, "isCanonical": True},
                {"name": "@201", "tokens": [401, 0], "index": 201, "isCanonical": True},
            ],
        },
        [
            {"coin": "@200", "markPx": "0.025", "midPx": "0.025", "dayNtlVlm": "5000000"},
            # Mismatched coin in slot 1 MUST NOT attach @999's price to @201
            {"coin": "@999", "markPx": "999.0", "midPx": "999.0", "dayNtlVlm": "1000000"},
        ],
    ]
    spots = parse_spot_meta_and_asset_ctxs(spot_payload)
    assert match_spot_for_perp("kBONK", spots) is not None
    assert match_spot_for_perp("KBONK", spots) is not None
    assert match_spot_for_perp("kBONK", spots).pair_name == "@200"  # type: ignore[union-attr]
    # @201 had mismatched ctx coin -> mark_px stays 0.0 instead of stealing @999's price
    orphan = [s for s in spots if s.pair_name == "@201"][0]
    assert orphan.mark_px == 0.0

    # 2. parse_margin_tables deduplicates duplicate lowerBound keeping stricter maxLeverage
    tables = parse_margin_tables(
        [
            [
                77,
                {
                    "description": "dup_test",
                    "marginTiers": [
                        {"lowerBound": "0", "maxLeverage": 40},
                        {"lowerBound": "0", "maxLeverage": 20},
                    ],
                },
            ]
        ]
    )
    assert tables[77].lookup(10_000.0)[0] == 20

    # 3. get_candle_snapshot empty-page advancement does NOT skip a candle launched at page_end + bar_ms // 2
    bar_ms = 14_400_000
    page1_end = (5000 - 1) * bar_ms
    coin_launch = page1_end + bar_ms // 2

    def candle_transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        req = payload["req"]
        if req["startTime"] <= coin_launch <= req["endTime"]:
            return [
                {
                    "t": coin_launch,
                    "T": coin_launch + bar_ms - 1,
                    "s": "NEW",
                    "i": "4h",
                    "o": "1",
                    "h": "2",
                    "l": "1",
                    "c": "1.5",
                    "v": "10",
                    "n": 5,
                }
            ]
        return []

    bars = HyperliquidClient(transport=candle_transport).get_candle_snapshot(
        "NEW", "4h", 0, page1_end + 10 * bar_ms
    )
    assert len(bars) == 1
    assert bars[0]["open_time_ms"] == coin_launch

    # 4. get_user_funding paginates >500 rows, keeps same-hour multi-coin events, and charges item weight
    base_ts = 1_700_000_000_000
    hour_ms = 3_600_000
    # 520 events across 260 hours (2 coins per hour at identical timestamps!)
    all_evts: List[Dict[str, Any]] = []
    for h in range(260):
        ts = base_ts + h * hour_ms
        all_evts.append({"time": ts, "hash": f"0x{h:x}a", "delta": {"coin": "BTC", "usdc": "-1.0", "szi": "1", "fundingRate": "0.00001"}})
        all_evts.append({"time": ts, "hash": f"0x{h:x}b", "delta": {"coin": "ETH", "usdc": "0.5", "szi": "-2", "fundingRate": "0.00002"}})

    uf_calls = 0

    def uf_transport(url: str, payload: Dict[str, Any], timeout: float) -> Any:
        nonlocal uf_calls
        uf_calls += 1
        st = int(payload["startTime"])
        return [e for e in all_evts if int(e["time"]) >= st][:HL_FUNDING_PAGE_LIMIT]

    clk = _FakeClock(0.0)
    rl = TokenBucketRateLimiter(rate_per_min=900.0, capacity=900.0, clock=clk.time, sleeper=clk.sleep)
    got = HyperliquidClient(transport=uf_transport, rate_limiter=rl).get_user_funding(
        "0x" + "11" * 20, start_ms=base_ts
    )
    assert uf_calls == 2
    assert len(got) == 520  # Both BTC and ETH at every identical timestamp preserved!
    # 2 * 20 base + ceil(500/20)=25 + ceil(20/20)=1 = 66
    assert rl.total_weight_charged == pytest.approx(40.0 + 25.0 + 1.0)

    # 5. Multi-threaded TokenBucketRateLimiter stress check (exact weight accounting & pacing)
    rl_mt = TokenBucketRateLimiter(rate_per_min=1200.0, capacity=100.0)
    t0 = time.monotonic()

    def mt_worker() -> None:
        for _ in range(5):
            rl_mt.acquire(3.0)

    threads = [threading.Thread(target=mt_worker) for _ in range(8)]  # 120 wt; 20 over cap @ 20/s = ~1.0s
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    elapsed = time.monotonic() - t0
    assert rl_mt.total_weight_charged == pytest.approx(120.0)
    assert elapsed >= 0.85


def test_k_prefix_1000x_spot_vs_perp_scaling_kbonk_regression() -> None:
    """Live bug regression: kBONK perp ($0.002065 = 1,000 BONK) vs UBONK/USDC ($2.06e-6 = 1 BONK)."""
    assert is_k_prefixed_perp("kBONK") is True
    assert is_k_prefixed_perp("KBONK") is True
    assert is_k_prefixed_perp("kPEPE") is True
    assert is_k_prefixed_perp("kWIF") is True
    # Native K-prefixed 1x assets must NEVER get 1000x scaled
    assert is_k_prefixed_perp("KAVA") is False
    assert is_k_prefixed_perp("KAS") is False
    assert is_k_prefixed_perp("BTC") is False

    spot_fixture = [
        {
            "tokens": [
                {"name": "USDC", "szDecimals": 8, "index": 0},
                {"name": "UBONK", "szDecimals": 0, "index": 401},
                {"name": "PEPE", "szDecimals": 0, "index": 402},
                {"name": "KAVA", "szDecimals": 2, "index": 403},
            ],
            "universe": [
                {"name": "@194", "tokens": [401, 0], "index": 194, "isCanonical": True},
                {"name": "@210", "tokens": [402, 0], "index": 210, "isCanonical": True},
                {"name": "@211", "tokens": [403, 0], "index": 211, "isCanonical": True},
            ],
        },
        [
            {"coin": "@194", "markPx": "0.00000206", "midPx": "0.000002061", "dayNtlVlm": "5000000.0"},
            {"coin": "@210", "markPx": "0.0000105", "midPx": "0.00001051", "dayNtlVlm": "3000000.0"},
            {"coin": "@211", "markPx": "0.45", "midPx": "0.451", "dayNtlVlm": "1000000.0"},
        ],
    ]
    spots = parse_spot_meta_and_asset_ctxs(spot_fixture)

    # 1. kBONK matches Unit-wrapped UBONK/USDC (@194) with 1000x multiplier
    bonk_spot = match_spot_for_perp("kBONK", spots)
    assert bonk_spot is not None
    assert bonk_spot.pair_name == "@194"
    assert bonk_spot.display_pair == "UBONK/USDC"
    assert perp_to_spot_multiplier("kBONK", bonk_spot) == pytest.approx(1000.0)
    assert perp_to_spot_multiplier("kBONK", "UBONK") == pytest.approx(1000.0)
    assert perp_to_spot_multiplier("kBONK", "kBONK") == pytest.approx(1.0)
    assert perp_to_spot_multiplier("kBONK", "1000BONK") == pytest.approx(1.0)

    scaled_px = spot_px_for_perp("kBONK", bonk_spot)
    assert scaled_px == pytest.approx(0.00206, rel=1e-9)
    assert spot_px_for_perp("kBONK", bonk_spot, use_mid=True) == pytest.approx(0.002061, rel=1e-9)

    # 2. Both ways of wiring into compute_carry_breakeven produce exact ~+24.27 bps basis (NOT +99,900%!)
    perp_px = 0.002065
    carry_via_mult = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.00005,
        perp_px=perp_px,
        spot_px=bonk_spot.mark_px,
        spot_unit_multiplier=perp_to_spot_multiplier("kBONK", bonk_spot),
        perp_leverage=2.0,
        asset_max_leverage=10,
    )
    carry_via_scaled = compute_carry_breakeven(
        notional_usd=10_000.0,
        hourly_funding_rate=0.00005,
        perp_px=perp_px,
        spot_px=scaled_px,
        perp_leverage=2.0,
        asset_max_leverage=10,
    )
    expected_basis = (0.002065 - 0.002060) / 0.002060  # +24.2718 bps
    assert carry_via_mult.basis_frac == pytest.approx(expected_basis, rel=1e-9)
    assert carry_via_scaled.basis_frac == pytest.approx(expected_basis, rel=1e-9)
    assert carry_via_mult.spot_unit_multiplier == pytest.approx(1000.0)
    assert carry_via_mult.basis_frac * 10_000.0 == pytest.approx(24.2718, abs=0.01)

    # 3. kPEPE also matches raw non-Unit PEPE/USDC spot with 1000x multiplier
    pepe_spot = match_spot_for_perp("kPEPE", spots)
    assert pepe_spot is not None
    assert pepe_spot.base_token == "PEPE"
    assert perp_to_spot_multiplier("kPEPE", pepe_spot) == pytest.approx(1000.0)
    assert spot_px_for_perp("kPEPE", pepe_spot) == pytest.approx(0.0105, rel=1e-9)

    # 4. KAVA stays 1.0x
    kava_spot = match_spot_for_perp("KAVA", spots)
    assert kava_spot is not None
    assert perp_to_spot_multiplier("KAVA", kava_spot) == pytest.approx(1.0)
    assert spot_px_for_perp("KAVA", kava_spot) == pytest.approx(0.45, rel=1e-9)


