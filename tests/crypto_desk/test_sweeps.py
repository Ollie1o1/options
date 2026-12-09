"""Offline tests for intraday 15m/1h Sweep & Reclaim detector (`src/crypto_desk/sweeps.py`)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import levels as lv
from src.crypto_desk import sweeps as sw

HOUR_MS = 3_600_000
BAR15_MS = 900_000
NOW_MS = 1_760_000_000_000 - (1_760_000_000_000 % HOUR_MS) + 20 * HOUR_MS


def _bars_df(rows: list[tuple[float, float, float, float, float]], *, interval: str = "1h",
             end_close_ms: int = NOW_MS) -> pd.DataFrame:
    bar_ms = sw.INTERVAL_MS[interval]
    n = len(rows)
    start_open = end_close_ms - n * bar_ms
    return pd.DataFrame([
        {"open_time_ms": start_open + i * bar_ms, "open": o, "high": h, "low": lo, "close": c, "volume": v}
        for i, (o, h, lo, c, v) in enumerate(rows)
    ])


def test_bullish_single_bar_sweep_and_reclaim_with_oi_flush_vol_spike_and_cluster() -> None:
    # 22 calm 1h bars hovering near 101..102, then bar 22 sweeps below 100.0 to 99.0 and closes back at 100.6
    rows = [(101.2, 101.8, 100.7, 101.3, 1_000.0) for _ in range(22)]
    rows.append((100.4, 100.9, 99.0, 100.6, 2_800.0))      # sweep + single-bar reclaim with 2.8x volume
    rows.append((100.6, 101.2, 100.3, 100.9, 1_100.0))     # holds above reclaimed level
    df = _bars_df(rows, interval="1h", end_close_ms=NOW_MS)
    sweep_open = int(df["open_time_ms"].iloc[-2])
    oi_df = pd.DataFrame([
        {"ts_ms": sweep_open - 1_800_000, "oi_base": 10_000.0},
        {"ts_ms": sweep_open + HOUR_MS, "oi_base": 9_750.0},       # -2.5% base contract flush
    ])
    refs = [
        sw.RefLevel(price=100.0, side="low", label="yesterday's low", kind="level", priority=25),
        sw.RefLevel(price=106.5, side="high", label="last week's high", kind="level", priority=30),
    ]
    clusters = [{"px": 99.2, "side": "long", "value_usd": 45_000_000.0}]
    walls = [{"px": 100.1, "side": "bid", "usd": 8_000_000.0, "classification": "structural_shelf"}]

    got = sw.detect_sweeps(
        "BTC", df, refs, interval="1h", price=100.9, now_ms=NOW_MS, daily_atr=4.0,
        clusters=clusters, oi_df=oi_df, walls=walls, lean_side="long",
        equity_usd=10_000.0, risk_pct=1.0, max_leverage=20, leverage_cap=10.0,
    )
    assert len(got) == 1
    s = got[0]
    assert s["side"] == "long" and s["tier"] == "UNTESTED" and s["risk_pct"] == pytest.approx(0.5)
    assert s["level_px"] == pytest.approx(100.0) and s["sweep_extreme"] == pytest.approx(99.0)
    assert s["stop"] < 99.0 and s["stop_frac"] < 0.03
    assert s["target"] == pytest.approx(106.5) and s["target_basis"] == "last week's high"
    assert s["r_multiple"] >= 2.0 and s["max_safe_leverage"] and s["max_safe_leverage"] >= 5.0
    assert s["vol_spike"] is True and s["oi_flushed"] is True and s["liq_cluster_hit"] is True
    assert s["wall_support"] is True and s["lean_rel"] == "with"
    assert not any("counter-trend" in c for c in s["cautions"])


def test_bearish_multi_bar_reclaim_against_long_lean_surfaces_cautions() -> None:
    rows = [(98.8, 99.4, 98.2, 98.9, 500.0) for _ in range(21)]
    rows.append((99.4, 101.0, 99.3, 100.4, 900.0))         # sweeps above 100.0 and closes above
    rows.append((100.4, 100.6, 99.1, 99.3, 1_000.0))       # next bar closes back below 100.0 (2-bar reclaim)
    df = _bars_df(rows, interval="15m", end_close_ms=NOW_MS)
    sweep_open = int(df["open_time_ms"].iloc[-2])
    oi_df = pd.DataFrame([
        {"ts_ms": sweep_open - 900_000, "oi_base": 5_000.0},
        {"ts_ms": sweep_open + 2 * BAR15_MS, "oi_base": 5_120.0},  # +2.4% OI build -> caution
    ])
    refs = [sw.RefLevel(price=100.0, side="high", label="equal highs", kind="level", priority=40)]
    got = sw.detect_sweeps(
        "ETH", df, refs, interval="15m", price=99.2, now_ms=NOW_MS, daily_atr=5.0,
        oi_df=oi_df, lean_side="long",
    )
    assert len(got) == 1
    s = got[0]
    assert s["side"] == "short" and s["bars_to_reclaim"] == 2 and s["oi_flushed"] is False
    assert s["target_basis"] == "2.5R default"
    assert any("counter-trend" in c for c in s["cautions"])
    assert any("OI rose" in c for c in s["cautions"])


def test_unclosed_forming_bar_is_ignored_no_lookahead() -> None:
    rows = [(101.2, 101.8, 100.7, 101.3, 1_000.0) for _ in range(22)]
    rows.append((100.4, 100.9, 99.0, 100.6, 2_500.0))      # forming bar: closes AFTER now_ms
    df = _bars_df(rows, interval="1h", end_close_ms=NOW_MS + 1_800_000)
    refs = [sw.RefLevel(price=100.0, side="low", label="yesterday's low", kind="level")]
    assert sw.detect_sweeps("BTC", df, refs, interval="1h", price=100.6, now_ms=NOW_MS, daily_atr=4.0) == []


def test_invalidated_reclaim_and_overly_wide_stop_are_filtered_out() -> None:
    # 1) Later bar closes below sweep_low -> invalidated
    rows = [(101.2, 101.8, 100.7, 101.3, 1_000.0) for _ in range(21)]
    rows.append((100.4, 100.9, 99.0, 100.6, 2_000.0))
    rows.append((100.5, 100.5, 98.4, 98.7, 2_000.0))       # closed below 99.0
    rows.append((98.8, 100.8, 98.8, 100.5, 1_200.0))
    df = _bars_df(rows, interval="1h", end_close_ms=NOW_MS)
    refs = [sw.RefLevel(price=100.0, side="low", label="pdl", kind="level")]
    assert sw.detect_sweeps("BTC", df, refs, interval="1h", price=100.5, now_ms=NOW_MS, daily_atr=4.0) == []

    # 2) Massive 12% wick exceeds MAX_STOP_FRAC (8%) -> excluded from tight-stop leveraged scanner
    wide_rows = [(101.2, 101.8, 100.7, 101.3, 1_000.0) for _ in range(22)]
    wide_rows.append((100.5, 101.0, 88.0, 100.8, 3_000.0))
    df_wide = _bars_df(wide_rows, interval="1h", end_close_ms=NOW_MS)
    assert sw.detect_sweeps("BTC", df_wide, refs, interval="1h", price=100.8, now_ms=NOW_MS, daily_atr=15.0) == []


def test_reference_levels_keep_unswept_entering_today_and_include_clusters() -> None:
    today = 20_500
    days = np.arange(today - 40, today, dtype=np.int64)
    c = np.full(40, 100.0)
    h = np.full(40, 102.0)
    lo = np.full(40, 98.0)
    h[-1], lo[-1] = 104.0, 97.0                            # yesterday's high/low
    bars = lv.Bars(days, c, h, lo, c)
    refs = sw.reference_levels(
        bars, asof_day=today, daily_atr=4.0,
        clusters=[{"px": 94.0, "side": "long", "value_usd": 20_000_000.0}],
    )
    prices = [r.price for r in refs]
    assert 104.0 in prices and 97.0 in prices and 94.0 in prices
    assert any(r.kind == "liq_cluster" and r.side == "low" for r in refs)
