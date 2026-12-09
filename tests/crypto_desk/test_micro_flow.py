"""Offline tests for intraday spot-vs-perp basis and funding-acceleration traps (`src/crypto_desk/micro_flow.py`)."""
from __future__ import annotations

import pandas as pd

from src.crypto_desk import micro_flow as mf
from src.crypto_desk.pricing import HOURS_PER_YEAR

HOUR_MS = 3_600_000
NOW_MS = 1_760_000_000_000


def test_long_funding_surge_venue_dislocation_basis_and_stalled_oi_trap() -> None:
    # Trailing 24h funding ~10% APR; current funding jumps to +55% APR
    f_df = pd.DataFrame([
        {"time_ms": NOW_MS - i * HOUR_MS, "funding_rate": 0.10 / HOURS_PER_YEAR} for i in range(1, 25)
    ])
    c_1h = pd.DataFrame([
        {"open_time_ms": NOW_MS - (15 - i) * HOUR_MS, "close": 100.0 + 0.02 * i} for i in range(15)
    ])
    oi_df = pd.DataFrame([
        {"ts_ms": NOW_MS - 12 * HOUR_MS, "oi_base": 10_000.0},
        {"ts_ms": NOW_MS - 600_000, "oi_base": 10_320.0},       # +3.2% OI while price moved +0.2%
    ])
    pred = {
        "HlPerp": {"apr_simple": 0.55},
        "BinPerp": {"apr_simple": 0.15},
        "BybitPerp": {"apr_simple": 0.17},
    }
    res = mf.analyze_micro_flow(
        "BTC", mark_px=100.20, oracle_px=100.00, funding_hourly=0.55 / HOURS_PER_YEAR, now_ms=NOW_MS,
        funding_df=f_df, predicted_fundings=pred, spot_px=100.00, candles_1h=c_1h, oi_df=oi_df,
    )
    codes = {f["code"] for f in res["flags"]}
    assert res["status"] == "warning"
    assert {"FUNDING_SURGE_LONG", "HL_VENUE_DISLOCATION", "BASIS_STRETCH", "CROWDED_LONG_TRAP"} <= codes


def test_short_crowding_into_structural_bid_shelf_and_calm_market() -> None:
    f_df = pd.DataFrame([
        {"time_ms": NOW_MS - i * HOUR_MS, "funding_rate": 0.05 / HOURS_PER_YEAR} for i in range(1, 20)
    ])
    c_1h = pd.DataFrame([
        {"open_time_ms": NOW_MS - (15 - i) * HOUR_MS, "close": 100.0} for i in range(15)
    ])
    walls = [{"px": 99.1, "side": "bid", "usd": 15_000_000.0, "classification": "structural_shelf"}]
    short_res = mf.analyze_micro_flow(
        "SOL", mark_px=100.0, oracle_px=100.02, funding_hourly=-0.35 / HOURS_PER_YEAR, now_ms=NOW_MS,
        funding_df=f_df, candles_1h=c_1h, walls=walls,
    )
    assert any(f["code"] == "SHORT_INTO_SHELF" for f in short_res["flags"])

    calm = mf.analyze_micro_flow(
        "ETH", mark_px=2_000.0, oracle_px=2_000.1, funding_hourly=0.08 / HOURS_PER_YEAR, now_ms=NOW_MS,
        funding_df=f_df, predicted_fundings={"HlPerp": {"apr_simple": 0.09}, "BinPerp": {"apr_simple": 0.10}},
    )
    assert calm["status"] == "calm" and calm["flags"] == [] and "calm" in calm["lines"][0].lower()
