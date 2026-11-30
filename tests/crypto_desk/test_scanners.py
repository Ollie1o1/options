"""Exhaustive offline unit tests for Phase 3 `src.crypto_desk.scanners` (all 4 Playbooks)."""
from __future__ import annotations

import datetime as dt
import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.db import init_db, record_validation_result
from src.crypto_desk.hyperliquid import (
    L2BookSnapshot,
    PerpAssetContext,
    PredictedFundingQuote,
    SpotAssetContext,
)
from src.crypto_desk.pred_bridge import MacroCatalystAssessment
from src.crypto_desk.pricing import FeeSchedule, HOURS_PER_YEAR, MarginTable
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import (
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    is_weekend_momentum_window,
    load_validation_tiers,
    run_all_playbooks,
    scan_funding_carry,
    scan_neg_funding_squeeze,
    scan_oi_washout,
    scan_xsect_momentum,
    select_scanner_universe,
)


# ── Synthetic Market Builders ─────────────────────────────────────────────

def _make_perp(
    coin: str,
    mark_px: float,
    *,
    day_ntl_vlm: float = 50_000_000.0,
    open_interest_usd: float = 20_000_000.0,
    funding_apr: float = 0.10,
    max_leverage: int = 20,
    is_delisted: bool = False,
    impact_spread_bps: Optional[float] = 10.0,
) -> PerpAssetContext:
    f_hr = funding_apr / HOURS_PER_YEAR
    imp_bid = mark_px * (1.0 - 0.5 * impact_spread_bps / 10_000.0) if impact_spread_bps is not None else None
    imp_ask = mark_px * (1.0 + 0.5 * impact_spread_bps / 10_000.0) if impact_spread_bps is not None else None
    return PerpAssetContext(
        coin=coin,
        sz_decimals=2,
        max_leverage=max_leverage,
        margin_table_id=0,
        margin_table=MarginTable.from_max_leverage(max_leverage),
        only_isolated=False,
        is_delisted=is_delisted,
        funding_hourly=f_hr,
        open_interest_base=open_interest_usd / mark_px if mark_px > 0 else 0.0,
        open_interest_usd=open_interest_usd,
        mark_px=mark_px,
        oracle_px=mark_px,
        mid_px=mark_px,
        prev_day_px=mark_px * 0.99,
        day_ntl_vlm=day_ntl_vlm,
        day_base_vlm=day_ntl_vlm / mark_px if mark_px > 0 else 0.0,
        premium=f_hr * 8.0,
        impact_bid_px=imp_bid,
        impact_ask_px=imp_ask,
    )


def _make_daily_candles(
    n_days: int,
    start_px: float,
    daily_drift: float,
    *,
    daily_vol: float = 0.015,
    daily_dollar_vlm: float = 40_000_000.0,
    end_ms: int = 1_760_000_000_000,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    day_ms = 86_400_000
    start_ms = end_ms - (n_days - 1) * day_ms
    rows: List[Dict[str, Any]] = []
    px = float(start_px)
    for i in range(n_days):
        o = px
        ret = daily_drift + float(rng.normal(0.0, daily_vol))
        c = max(1e-8, o * math.exp(ret))
        h = max(o, c) * (1.0 + abs(daily_vol) * 0.9 + 0.005)
        l = min(o, c) * max(0.5, 1.0 - abs(daily_vol) * 0.9 - 0.005)
        v_base = daily_dollar_vlm / c
        ts = start_ms + i * day_ms
        rows.append(
            {
                "open_time_ms": ts,
                "close_time_ms": ts + day_ms - 1,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v_base,
            }
        )
        px = c
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def _make_btc_bull_candles(end_ms: int = 1_760_000_000_000, seed: int = 1) -> pd.DataFrame:
    """220d BTC series with higher early vol and calm recent uptrend -> deterministic BULL regime."""
    rng = np.random.default_rng(seed)
    n_days = 220
    day_ms = 86_400_000
    start_ms = end_ms - (n_days - 1) * day_ms
    rows: List[Dict[str, Any]] = []
    px = 60_000.0
    for i in range(n_days):
        o = px
        if i < 160:
            # Oscillating higher-vol base around $60k-$75k
            vol = 0.028
            ret = 0.001 + 0.025 * math.sin(i * 0.6) + float(rng.normal(0.0, 0.010))
        else:
            # Calm steady bull breakout well above 200d MA with low realized vol
            vol = 0.006
            ret = 0.005 + float(rng.normal(0.0, 0.004))
        c = max(1.0, o * math.exp(ret))
        h = max(o, c) * (1.0 + vol)
        l = min(o, c) * (1.0 - vol)
        ts = start_ms + i * day_ms
        rows.append(
            {
                "open_time_ms": ts,
                "close_time_ms": ts + day_ms - 1,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": 500_000_000.0 / c,
            }
        )
        px = c
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def _make_deep_book(coin: str, mid_px: float, *, depth_per_level_usd: float = 50_000.0, spread_bps: float = 4.0) -> L2BookSnapshot:
    half = 0.5 * spread_bps / 10_000.0
    bids = tuple(
        (mid_px * (1.0 - half - i * 0.0002), depth_per_level_usd / (mid_px * (1.0 - half - i * 0.0002)))
        for i in range(10)
    )
    asks = tuple(
        (mid_px * (1.0 + half + i * 0.0002), depth_per_level_usd / (mid_px * (1.0 + half + i * 0.0002)))
        for i in range(10)
    )
    return L2BookSnapshot(coin=coin, time_ms=1_760_000_000_000, bids=bids, asks=asks)


def _make_thin_book(coin: str, mid_px: float) -> L2BookSnapshot:
    # Only $1,000 total visible depth + 120 bps spread -> MUST trigger ILLIQUID_BOOK!
    bids = ((mid_px * 0.994, 1_000.0 / (mid_px * 0.994)),)
    asks = ((mid_px * 1.006, 1_000.0 / (mid_px * 1.006)),)
    return L2BookSnapshot(coin=coin, time_ms=1_760_000_000_000, bids=bids, asks=asks)


def _make_macro(posture: str) -> MacroCatalystAssessment:
    mult = {"DEPLOY": 1.0, "HALF_SIZE": 0.50, "HEDGED_ONLY": 0.25}[posture]
    return MacroCatalystAssessment(
        asof_ms=1_760_000_000_000,
        posture=posture,
        binary_catalyst_risk=(posture != "DEPLOY"),
        leverage_multiplier=mult,
        valid_macro_contracts=5,
        skipped_wide_or_onesided=0,
        max_abs_shift_24h_pts=10.0 if posture != "DEPLOY" else 1.0,
        nearest_contested_hours=18.0 if posture == "HEDGED_ONLY" else 72.0,
        alerts=(),
        reasons=(f"Test posture {posture}",),
        data_status="LIVE",
    )


# ── 1. Universe Filter & Weekend Momentum Window Tests ────────────────────

def test_universe_filter_preserves_k_prefix_and_enforces_vlm_oi_floors() -> None:
    assets = {
        "BTC": _make_perp("BTC", 100_000.0, day_ntl_vlm=2_000_000_000.0, open_interest_usd=800_000_000.0),
        "kPEPE": _make_perp("kPEPE", 0.015, day_ntl_vlm=85_000_000.0, open_interest_usd=25_000_000.0),
        "kBONK": _make_perp("kBONK", 0.00206, day_ntl_vlm=30_000_000.0, open_interest_usd=10_000_000.0),
        "LOW_VLM": _make_perp("LOW_VLM", 2.0, day_ntl_vlm=8_000_000.0, open_interest_usd=20_000_000.0),
        "LOW_OI": _make_perp("LOW_OI", 5.0, day_ntl_vlm=25_000_000.0, open_interest_usd=3_000_000.0),
        "DEADCOIN": _make_perp("DEADCOIN", 1.0, day_ntl_vlm=50_000_000.0, open_interest_usd=15_000_000.0, is_delisted=True),
    }
    uni = select_scanner_universe(assets)
    names = [a.coin for a in uni]
    assert names == ["BTC", "kPEPE", "kBONK"]  # Exact case preserved, sorted by volume desc

    # Exclude works case-insensitively on k-prefix
    uni_ex = select_scanner_universe(assets, exclude_coins=("KPEPE",))
    assert [a.coin for a in uni_ex] == ["BTC", "kBONK"]


def test_weekend_momentum_window_exact_utc_boundaries() -> None:
    def _ms(y: int, m: int, d: int, hh: int, mm: int = 0) -> int:
        return int(dt.datetime(y, m, d, hh, mm, tzinfo=dt.timezone.utc).timestamp() * 1000)

    # 2026-06-05 is Friday, 2026-06-06 is Saturday, 2026-06-07 is Sunday
    assert is_weekend_momentum_window(_ms(2026, 6, 5, 20, 59)) is False
    assert is_weekend_momentum_window(_ms(2026, 6, 5, 21, 0)) is True
    assert is_weekend_momentum_window(_ms(2026, 6, 6, 12, 0)) is True
    assert is_weekend_momentum_window(_ms(2026, 6, 7, 20, 59)) is True
    assert is_weekend_momentum_window(_ms(2026, 6, 7, 21, 0)) is False
    assert is_weekend_momentum_window(_ms(2026, 6, 3, 15, 0)) is False


# ── 2. Playbook 1: Vol-Managed Cross-Sectional Momentum ───────────────────

def test_xsect_momentum_regime_gating_crowding_throttle_l2_and_guardrails() -> None:
    # Friday 22:00 UTC (inside weekend momentum window!)
    asof_ms = int(dt.datetime(2026, 6, 5, 22, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)

    # 220d steady bullish BTC (spot > 200d MA, low recent vol -> BULL regime via src/crypto/regime.py!)
    btc_bull = _make_btc_bull_candles(end_ms=asof_ms, seed=1)
    # 220d bearish BTC (spot < 200d MA -> BEAR regime)
    btc_bear = _make_daily_candles(220, 120_000.0, -0.0025, daily_vol=0.025, end_ms=asof_ms, seed=2)

    # 12-coin universe: 2 clear leaders (SOL crowded +120% APR, kPEPE calm +10% APR), 8 mid, 2 laggards
    specs = [
        ("SOL", 100.0, 0.015, 0.012, 1.20),      # Top leader, low vol, EXTREME +120% funding crowding!
        ("kPEPE", 0.01, 0.018, 0.030, 0.10),     # Top leader, higher vol, calm funding
        ("BTC", float(btc_bull["close"].iloc[-1]), 0.002, 0.010, 0.10),
        ("ETH", 3000.0, 0.003, 0.016, 0.10),
        ("AVAX", 35.0, 0.002, 0.020, 0.10),
        ("LINK", 18.0, 0.001, 0.018, 0.10),
        ("SUI", 3.5, 0.000, 0.022, 0.10),
        ("ARB", 1.2, -0.001, 0.020, 0.05),
        ("OP", 2.0, -0.002, 0.020, 0.05),
        ("APT", 9.0, -0.003, 0.020, 0.05),
        ("DOGE", 0.25, -0.014, 0.022, 0.05),     # Bottom laggard
        ("APE", 1.5, -0.018, 0.024, 0.05),       # Bottom laggard
    ]
    candles: Dict[str, pd.DataFrame] = {}
    assets: Dict[str, PerpAssetContext] = {}
    for idx, (coin, start_p, drift, vol, f_apr) in enumerate(specs):
        if coin == "BTC":
            df = btc_bull
        else:
            df = _make_daily_candles(60, start_p, drift, daily_vol=vol, end_ms=asof_ms, seed=10 + idx)
        candles[coin] = df
        assets[coin] = _make_perp(coin, float(df["close"].iloc[-1]), funding_apr=f_apr)

    books = {
        "SOL": _make_deep_book("SOL", assets["SOL"].mark_px),
        "kPEPE": _make_deep_book("kPEPE", assets["kPEPE"].mark_px),
        "APE": _make_thin_book("APE", assets["APE"].mark_px),
    }

    # A. BTC BULL regime -> Long-only top decile (2 coins on top_decile_frac=0.18), NO shorts!
    shouts_bull = scan_xsect_momentum(
        assets,
        candles,
        btc_candles=btc_bull,
        l2_books=books,
        asof_ms=asof_ms,
        top_decile_frac=0.18,
    )
    assert len(shouts_bull) == 2
    assert all(s.side == "long" for s in shouts_bull)
    assert all(s.btc_regime == "bull" for s in shouts_bull)
    assert all(s.weekend_momentum_window is True for s in shouts_bull)
    assert all("WEEKEND_MOMENTUM_WINDOW" in s.tags for s in shouts_bull)
    # Without scoreboard, MUST default honestly to SPECULATIVE (never inflated to VALIDATED!)
    assert all(s.validation_status == "SPECULATIVE" for s in shouts_bull)

    by_coin = {s.coin: s for s in shouts_bull}
    assert "SOL" in by_coin and "kPEPE" in by_coin
    s_sol = by_coin["SOL"]
    s_pepe = by_coin["kPEPE"]

    # Crowding overlay: SOL has +120% APR funding -> MUST remain LONG (not blindly shorted!),
    # throttled to 0.50x size AND tighter ATR stop than uncrowded kPEPE!
    assert s_sol.side == "long"
    assert s_sol.crowding_size_multiplier == pytest.approx(0.50)
    assert s_sol.atr_stop_mult < s_pepe.atr_stop_mult
    assert "EXTREME_CROWDING_THROTTLE" in s_sol.tags
    assert "CROWDING_TIGHT_ATR_STOP" in s_sol.tags
    assert s_pepe.crowding_size_multiplier == pytest.approx(1.0)

    # Inverse-vol weights sum to 1.0 and favor lower-vol SOL over higher-vol kPEPE
    assert s_sol.inverse_vol_weight is not None and s_pepe.inverse_vol_weight is not None
    assert s_sol.inverse_vol_weight + s_pepe.inverse_vol_weight == pytest.approx(1.0)
    assert s_sol.inverse_vol_weight > s_pepe.inverse_vol_weight

    # B. BTC BEAR regime -> Both longs (with BEAR_REGIME_LONG_THROTTLE) and shorts emitted;
    # APE has thin L2 book -> ILLIQUID_BOOK gate & actionable=False; DOGE has no L2 -> fallback estimate!
    shouts_bear = scan_xsect_momentum(
        assets,
        candles,
        btc_candles=btc_bear,
        l2_books=books,
        asof_ms=asof_ms,
        top_decile_frac=0.18,
    )
    sides = {s.side for s in shouts_bear}
    assert sides == {"long", "short"}
    bear_by_coin = {s.coin: s for s in shouts_bear}
    assert "BEAR_REGIME_LONG_THROTTLE" in bear_by_coin["kPEPE"].tags
    assert bear_by_coin["APE"].illiquid_book is True
    assert "ILLIQUID_BOOK" in bear_by_coin["APE"].gates
    assert bear_by_coin["APE"].actionable is False
    assert bear_by_coin["DOGE"].slippage_source == "conservative_fallback_estimate"
    assert bear_by_coin["DOGE"].entry_slippage_bps > 0.0
    assert "ESTIMATED_SLIPPAGE_NO_L2" in bear_by_coin["DOGE"].tags

    # C. Macro Catalyst Throttle (HEDGED_ONLY) & LIQ_TRAP & DEAD scoreboard gating
    shouts_hedged = scan_xsect_momentum(
        assets,
        candles,
        btc_candles=btc_bull,
        macro_assessment=_make_macro("HEDGED_ONLY"),
        l2_books=books,
        asof_ms=asof_ms,
        top_decile_frac=0.18,
    )
    assert all(s.macro_posture == "HEDGED_ONLY" for s in shouts_hedged)
    assert all("MACRO_HEDGED_ONLY" in s.gates and s.actionable is False for s in shouts_hedged)

    shouts_trap = scan_xsect_momentum(
        assets,
        candles,
        btc_candles=btc_bull,
        l2_books=books,
        requested_leverage=20.0,  # Way above 3x stop-to-liq safe leverage!
        asof_ms=asof_ms,
        top_decile_frac=0.18,
    )
    assert any(s.liq_trap and "LIQ_TRAP" in s.gates and not s.actionable for s in shouts_trap)

    shouts_dead = scan_xsect_momentum(
        assets,
        candles,
        btc_candles=btc_bull,
        l2_books=books,
        validation_tiers={PLAYBOOK_XSECT_MOMENTUM: {"status": "DEAD", "note": "0/6 OOS"}},
        asof_ms=asof_ms,
        top_decile_frac=0.18,
    )
    assert all(s.validation_status == "DEAD" and "STRATEGY_DEAD" in s.gates and not s.actionable for s in shouts_dead)


# ── 3. Playbook 2: Delta-Neutral Funding Carry & kBONK 1000x Scaling ──────

def test_funding_carry_kbonk_scaling_cross_venue_tagging_and_auto_exit() -> None:
    asof_ms = 1_760_000_000_000
    assets = {
        # 1. kBONK: HL_NATIVE_SPOT via UBONK/USDC (1000x unit scaling!), +65% APR sustained
        "kBONK": _make_perp("kBONK", 0.002065, day_ntl_vlm=40_000_000.0, open_interest_usd=15_000_000.0, funding_apr=0.65),
        # 2. ARB: No HL spot -> CROSS_VENUE_SPOT (SPLIT_MARGIN_LIQ_RISK), +80% APR
        "ARB": _make_perp("ARB", 1.25, day_ntl_vlm=35_000_000.0, open_interest_usd=18_000_000.0, funding_apr=0.80),
        # 3. FLIP: Current +55% APR, BUT predicted HL funding just flipped NEGATIVE (-12% APR) -> AUTO-EXIT!
        "FLIP": _make_perp("FLIP", 10.0, day_ntl_vlm=30_000_000.0, open_interest_usd=12_000_000.0, funding_apr=0.55),
        # 4. TBILL_FAIL: Current +30% APR, predicted dropped to +5% APR -> net cap-adj < 4.5% T-bill -> AUTO-EXIT!
        "TBILL_FAIL": _make_perp("TBILL_FAIL", 5.0, day_ntl_vlm=30_000_000.0, open_interest_usd=12_000_000.0, funding_apr=0.30),
        # 5. LOW: Below 25% APR hurdle -> excluded
        "LOW": _make_perp("LOW", 100.0, day_ntl_vlm=100_000_000.0, open_interest_usd=50_000_000.0, funding_apr=0.10),
    }

    spots = [
        SpotAssetContext(
            pair_name="@199",
            display_pair="UBONK/USDC",
            base_token="UBONK",
            canonical_coin="kBONK",
            quote_token="USDC",
            spot_index=199,
            asset_id=10199,
            sz_decimals=0,
            mark_px=0.00000206,   # 1 BONK = $0.00000206 -> 1000 BONK = $0.00206 (basis = +24.27 bps!)
            mid_px=0.00000206,
            prev_day_px=0.00000200,
            day_ntl_vlm=2_500_000.0,
            day_base_vlm=1e12,
            circulating_supply=1e13,
            is_canonical=True,
        ),
        SpotAssetContext(
            pair_name="@201",
            display_pair="TBILL_FAIL/USDC",
            base_token="TBILL_FAIL",
            canonical_coin="TBILL_FAIL",
            quote_token="USDC",
            spot_index=201,
            asset_id=10201,
            sz_decimals=2,
            mark_px=5.0,
            mid_px=5.0,
            prev_day_px=5.0,
            day_ntl_vlm=1_500_000.0,
            day_base_vlm=300_000.0,
            circulating_supply=1e8,
            is_canonical=True,
        ),
    ]

    def _pf(coin: str, venue: str, apr: float) -> PredictedFundingQuote:
        hr = apr / HOURS_PER_YEAR
        return PredictedFundingQuote(
            coin=coin,
            venue=venue,
            funding_rate_raw=hr,
            interval_hours=1.0,
            funding_rate_hourly=hr,
            funding_rate_8h=hr * 8.0,
            apr_simple=apr,
            apy_compounded=apr,
            next_funding_time_ms=asof_ms + 3_600_000,
        )

    predicted = {
        "kBONK": {
            "HlPerp": _pf("kBONK", "HlPerp", 0.60),
            "BinPerp": _pf("kBONK", "BinPerp", 0.30),
            "BybitPerp": _pf("kBONK", "BybitPerp", 0.25),
        },
        "ARB": {"HlPerp": _pf("ARB", "HlPerp", 0.78), "BinPerp": _pf("ARB", "BinPerp", 0.40)},
        "FLIP": {"HlPerp": _pf("FLIP", "HlPerp", -0.12)},
        "TBILL_FAIL": {"HlPerp": _pf("TBILL_FAIL", "HlPerp", 0.05)},
    }
    kraken = {"kBONK": {"funding_rate_hourly": 0.35 / HOURS_PER_YEAR}}

    # 7d steady positive funding history for kBONK (~62% APR)
    f_rows = [
        {"time_ms": asof_ms - h * 3_600_000, "funding_rate": 0.62 / HOURS_PER_YEAR, "interval_hours": 1.0}
        for h in range(168, 0, -1)
    ]
    funding_hist = {"kBONK": pd.DataFrame(f_rows)}

    opps = scan_funding_carry(
        assets,
        spots,
        predicted_fundings=predicted,
        funding_history_by_coin=funding_hist,
        kraken_tickers=kraken,
        asof_ms=asof_ms,
        perp_leverage=2.0,
    )
    by_coin = {o.coin: o for o in opps}
    assert "LOW" not in by_coin
    assert {"kBONK", "ARB", "FLIP", "TBILL_FAIL"} == set(by_coin.keys())

    # 1. kBONK exact 1000x unit scaling + HL_NATIVE_SPOT + CEX spread + 7d stability
    kb = by_coin["kBONK"]
    assert kb.spot_venue_tag == "HL_NATIVE_SPOT"
    assert kb.spot_pair == "UBONK/USDC"
    assert kb.spot_unit_multiplier == pytest.approx(1000.0)
    assert kb.spot_px_scaled == pytest.approx(0.00206, rel=1e-9)
    expected_basis_bps = ((0.002065 - 0.00206) / 0.00206) * 10_000.0
    assert kb.spot_perp_basis_bps == pytest.approx(expected_basis_bps, abs=0.2)
    assert kb.funding_24h_72h_sustained is True
    assert kb.funding_7d_positive_frac == pytest.approx(1.0)
    assert kb.funding_stability_score is not None and kb.funding_stability_score > 0.90
    # CEX avg = mean(0.30, 0.25, 0.35) = 0.30 -> HL (0.60) - CEX (0.30) = +0.30
    assert kb.hl_vs_cex_funding_spread_apr == pytest.approx(0.30, abs=1e-4)
    assert kb.auto_exit_triggered is False
    assert kb.actionable is True
    assert kb.capital_adjusted_apr > kb.tbill_hurdle_apr

    # 2. ARB cross-venue tagging + higher DEX round-trip cost
    arb = by_coin["ARB"]
    assert arb.spot_venue_tag == "CROSS_VENUE_SPOT (SPLIT_MARGIN_LIQ_RISK)"
    assert "SPLIT_MARGIN_LIQ_RISK" in arb.tags
    assert arb.total_round_trip_cost_bps > kb.total_round_trip_cost_bps

    # 3. FLIP negative predicted funding -> auto-exit triggered!
    fl = by_coin["FLIP"]
    assert fl.auto_exit_triggered is True
    assert fl.auto_exit_reason is not None and "non-positive" in fl.auto_exit_reason.lower()
    assert "AUTO_EXIT_TRIGGERED" in fl.gates
    assert fl.actionable is False

    # 4. TBILL_FAIL net yield below 4.5% hurdle -> auto-exit triggered!
    tb = by_coin["TBILL_FAIL"]
    assert tb.auto_exit_triggered is True
    assert tb.auto_exit_reason is not None and "t-bill" in tb.auto_exit_reason.lower()
    assert tb.actionable is False


# ── 4. Playbook 3: OI Washout & Cascade Reversal ──────────────────────────

def _make_washout_4h_candles(asof_ms: int, *, reclaim: bool = True) -> pd.DataFrame:
    bar_ms = 4 * 3_600_000
    n = 30
    start_ms = asof_ms - n * bar_ms  # the last bar closes exactly at asof
    rows: List[Dict[str, Any]] = []
    for i in range(n):
        ts = start_ms + i * bar_ms
        if i < n - 2:
            o, h, l, c, v = 100.0, 101.0, 99.0, 100.0, 10_000.0
        elif i == n - 2:
            # Flush bar: drops -10% to $90, huge 3.5x volume, strong 50% lower wick closing at $95
            o, h, l, c, v = 100.0, 100.0, 90.0, 95.0, 35_000.0
        else:
            if reclaim:
                # Reclaim bar: closes cleanly above reclaim level ($93.5) and above prev close ($95)
                o, h, l, c, v = 95.0, 98.0, 94.5, 97.5, 18_000.0
            else:
                # Falling knife: keeps dumping
                o, h, l, c, v = 95.0, 95.2, 88.0, 89.0, 25_000.0
        rows.append({"open_time_ms": ts, "close_time_ms": ts + bar_ms - 1, "open": o, "high": h, "low": l, "close": c, "volume": v})
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def test_oi_washout_real_deleveraging_vs_price_drop_illusion_and_reclaim() -> None:
    asof_ms = 1_760_000_000_000
    bar_ms = 4 * 3_600_000

    c_reclaim = _make_washout_4h_candles(asof_ms, reclaim=True)
    c_knife = _make_washout_4h_candles(asof_ms, reclaim=False)

    def _oi_df(oi_base_vals: List[float], oi_usd_vals: Optional[List[float]] = None) -> pd.DataFrame:
        n = len(oi_base_vals)
        start = asof_ms - (n - 1) * bar_ms
        ts = [start + i * bar_ms for i in range(n)]
        df = pd.DataFrame(
            {
                "ts_ms": ts,
                "oi_base": oi_base_vals,
                "oi_usd": oi_usd_vals if oi_usd_vals is not None else [v * 100.0 for v in oi_base_vals],
            }
        )
        df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
        return df.set_index("timestamp")

    assets = {
        # 1. Genuine washout: real -20% oi_base drop, funding <= 0, structure reclaimed
        "SOL": _make_perp("SOL", 97.5, funding_apr=-0.10),
        # 2. Price-drop illusion: oi_usd drops -15%, BUT oi_base is FLAT (zero contracts liquidated!) -> REJECT!
        "ILLUSION": _make_perp("ILLUSION", 97.5, funding_apr=-0.10),
        # 3. Positive funding (not reset) -> REJECT!
        "POS_FUND": _make_perp("POS_FUND", 97.5, funding_apr=0.25),
        # 4. Falling knife (no reclaim) -> REJECT!
        "KNIFE": _make_perp("KNIFE", 89.0, funding_apr=-0.15),
        # 5. Coinalyze USD-only OI dropping -28% on -2.5% close -> real contract washout!
        "CZ_ONLY": _make_perp("CZ_ONLY", 97.5, funding_apr=-0.05),
    }
    candles = {
        "SOL": c_reclaim,
        "ILLUSION": c_reclaim,
        "POS_FUND": c_reclaim,
        "KNIFE": c_knife,
        "CZ_ONLY": c_reclaim,
    }
    oi_map = {
        "SOL": {"source": "hyperliquid", "is_proxy": False, "df": _oi_df([1000.0, 1000.0, 990.0, 800.0, 790.0])},
        "ILLUSION": {
            "source": "hyperliquid",
            "is_proxy": False,
            "df": _oi_df([1000.0, 1000.0, 1000.0, 1000.0, 1000.0], [100_000.0, 100_000.0, 100_000.0, 85_000.0, 85_000.0]),
        },
        "POS_FUND": {"source": "hyperliquid", "is_proxy": False, "df": _oi_df([1000.0, 1000.0, 800.0, 780.0])},
        "KNIFE": {"source": "hyperliquid", "is_proxy": False, "df": _oi_df([1000.0, 1000.0, 800.0, 780.0])},
        "CZ_ONLY": {
            "source": "coinalyze",
            "is_proxy": True,
            "df": _oi_df([0.0, 0.0, 0.0, 0.0], [100_000.0, 100_000.0, 74_000.0, 72_000.0]),
        },
    }
    cz_liqs = {
        "CZ_ONLY": pd.DataFrame(
            {"long_liqs": [100_000.0, 120_000.0, 90_000.0, 110_000.0, 2_500_000.0, 200_000.0]}
        )
    }

    shouts = scan_oi_washout(
        assets,
        candles,
        oi_map,
        liquidations_by_coin=cz_liqs,
        l2_books={"SOL": _make_deep_book("SOL", 97.5), "CZ_ONLY": _make_deep_book("CZ_ONLY", 97.5)},
        asof_ms=asof_ms,
    )
    coins = {s.coin for s in shouts}
    assert coins == {"SOL", "CZ_ONLY"}
    by_coin = {s.coin: s for s in shouts}

    sol = by_coin["SOL"]
    assert sol.side == "long"
    assert sol.stop_px < 90.0  # Tight invalidation strictly below $90 liquidation wick!
    assert "LIQ_PROXY_VOLUME_WICK" in sol.tags
    assert sol.metrics["oi_drop_frac"] <= -0.10

    cz = by_coin["CZ_ONLY"]
    assert "COINALYZE_LIQ_CONFIRMED" in cz.tags
    assert "OI_CROSS_VENUE_PROXY" in cz.tags
    assert "OI_USD_PRICE_ADJUSTED" in cz.tags


# ── 5. Playbook 4: Negative-Funding Short Squeeze ("Paid-to-Be-Long") ─────

def test_neg_funding_squeeze_carry_tailwind_oi_confirmation_and_unconfirmed_proxy() -> None:
    asof_ms = 1_760_000_000_000
    day_ms = 86_400_000

    btc_flat = _make_daily_candles(70, 90_000.0, 0.0002, daily_vol=0.006, end_ms=asof_ms, seed=99)
    up_strong = _make_daily_candles(70, 50.0, 0.008, daily_vol=0.012, end_ms=asof_ms, seed=101)
    downtrend = _make_daily_candles(70, 100.0, -0.008, daily_vol=0.012, end_ms=asof_ms, seed=102)

    px_up = float(up_strong["close"].iloc[-1])
    px_dn = float(downtrend["close"].iloc[-1])

    assets = {
        "SQUEEZE_CONF": _make_perp("SQUEEZE_CONF", px_up, funding_apr=-0.50),   # Uptrend + RS>0 + -50% APR + rising OI
        "SQUEEZE_FALLING_OI": _make_perp("SQUEEZE_FALLING_OI", px_up, funding_apr=-0.50),  # Falling OI -> REJECT!
        "SQUEEZE_NO_OI": _make_perp("SQUEEZE_NO_OI", px_up, funding_apr=-0.45),  # No OI -> OI_UNCONFIRMED_PROXY!
        "DOWN_NEG_FUND": _make_perp("DOWN_NEG_FUND", px_dn, funding_apr=-0.60),  # Below EMA20/50 -> REJECT!
    }
    candles = {
        "BTC": btc_flat,
        "SQUEEZE_CONF": up_strong,
        "SQUEEZE_FALLING_OI": up_strong,
        "SQUEEZE_NO_OI": up_strong,
        "DOWN_NEG_FUND": downtrend,
    }

    def _mk_oi(vals: List[float]) -> Dict[str, Any]:
        ts = [asof_ms - (len(vals) - 1 - i) * day_ms for i in range(len(vals))]
        df = pd.DataFrame({"ts_ms": ts, "oi_base": vals, "oi_usd": [v * px_up for v in vals]})
        df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
        return {"source": "hyperliquid", "is_proxy": False, "df": df.set_index("timestamp")}

    oi_map = {
        "SQUEEZE_CONF": _mk_oi([1000.0, 1050.0, 1140.0]),        # +14% rising OI -> confirmed!
        "SQUEEZE_FALLING_OI": _mk_oi([1200.0, 1150.0, 1020.0]),  # -15% falling OI -> shorts covered!
    }

    # Even if scoreboard has LEAD, OI_UNCONFIRMED_PROXY must cap SQUEEZE_NO_OI at SPECULATIVE!
    tiers = {PLAYBOOK_NEG_FUNDING_SQUEEZE: {"status": "LEAD", "note": "4/6 OOS"}}
    shouts = scan_neg_funding_squeeze(
        assets,
        candles,
        oi_history_by_coin=oi_map,
        btc_candles=btc_flat,
        l2_books={
            "SQUEEZE_CONF": _make_deep_book("SQUEEZE_CONF", px_up),
            "SQUEEZE_NO_OI": _make_deep_book("SQUEEZE_NO_OI", px_up),
        },
        validation_tiers=tiers,
        asof_ms=asof_ms,
    )
    by_coin = {s.coin: s for s in shouts}
    assert set(by_coin.keys()) == {"SQUEEZE_CONF", "SQUEEZE_NO_OI"}

    conf = by_coin["SQUEEZE_CONF"]
    assert conf.side == "long"
    assert conf.net_ev.funding_cost_usd < 0.0  # PAID to be long -> negative funding cost boosts Net EV!
    assert "OI_RISING_CONFIRMED" in conf.tags
    assert "PAID_TO_BE_LONG" in conf.tags
    assert conf.validation_status == "LEAD"
    assert conf.actionable is True

    no_oi = by_coin["SQUEEZE_NO_OI"]
    assert "OI_UNCONFIRMED_PROXY" in no_oi.tags
    assert no_oi.crowding_size_multiplier == pytest.approx(0.75)
    assert no_oi.validation_status == "SPECULATIVE"  # Capped honestly because OI unconfirmed!


# ── 6. Full Orchestrator + SQLite Scoreboard Integration ──────────────────

def test_run_all_playbooks_reads_honest_tiers_from_sqlite_scoreboard() -> None:
    asof_ms = 1_760_000_000_000
    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "desk_test.db")
        init_db(db_file)
        record_validation_result(
            PLAYBOOK_XSECT_MOMENTUM,
            universe_size=80,
            horizon="1d",
            oos_windows=6,
            oos_passing=5,
            status="LEAD",
            net_sharpe=1.35,
            notes="SURVIVORSHIP_CAVEAT",
            db_path=db_file,
        )
        record_validation_result(
            PLAYBOOK_NEG_FUNDING_SQUEEZE,
            universe_size=60,
            horizon="1d",
            oos_windows=6,
            oos_passing=1,
            status="DEAD",
            net_sharpe=-0.40,
            notes="Negative net EV",
            db_path=db_file,
        )

        loaded = load_validation_tiers(db_path=db_file)
        assert loaded[PLAYBOOK_XSECT_MOMENTUM]["status"] == "LEAD"
        assert loaded[PLAYBOOK_NEG_FUNDING_SQUEEZE]["status"] == "DEAD"

        btc = _make_btc_bull_candles(end_ms=asof_ms, seed=5)
        sol = _make_daily_candles(70, 100.0, 0.012, daily_vol=0.012, end_ms=asof_ms, seed=6)
        eth = _make_daily_candles(70, 3000.0, 0.002, daily_vol=0.012, end_ms=asof_ms, seed=7)
        assets = {
            "BTC": _make_perp("BTC", float(btc["close"].iloc[-1]), funding_apr=0.10),
            "SOL": _make_perp("SOL", float(sol["close"].iloc[-1]), funding_apr=-0.40),
            "ETH": _make_perp("ETH", float(eth["close"].iloc[-1]), funding_apr=0.45),
        }
        bundle = run_all_playbooks(
            assets=assets,
            spot_contexts=[],
            candles_by_coin={"BTC": btc, "SOL": sol, "ETH": eth},
            btc_candles=btc,
            db_path=db_file,
            asof_ms=asof_ms,
        )
        assert bundle.universe_size == 3
        assert bundle.btc_regime == "bull"
        assert any(s.validation_status == "LEAD" for s in bundle.xsect_momentum)
        assert all(
            s.validation_status == "DEAD" and s.actionable is False
            for s in bundle.neg_funding_squeeze
        )
        # Funding carry had no scoreboard record -> honestly SPECULATIVE!
        assert all(o.validation_status == "SPECULATIVE" for o in bundle.funding_carry)


def test_scanner_edge_cases_empty_inputs_and_punishing_funding_negative_ev() -> None:
    # Empty universes degrade gracefully without crashing
    assert scan_xsect_momentum({}, {}) == []
    assert scan_funding_carry({}, []) == []
    assert scan_oi_washout({}, {}, {}) == []
    assert scan_neg_funding_squeeze({}, {}) == []

    # Punishing positive funding (+400% APR over 120h = -548 bps funding drag!) flips a momentum long
    # to NEGATIVE_NET_EV and actionable=False even on Maker ALO!
    asof_ms = 1_760_000_000_000
    sol_df = _make_daily_candles(40, 100.0, 0.010, daily_vol=0.012, end_ms=asof_ms, seed=77)
    px = float(sol_df["close"].iloc[-1])
    assets = {"SOL": _make_perp("SOL", px, funding_apr=4.00)}
    shouts = scan_xsect_momentum(
        assets,
        {"SOL": sol_df},
        l2_books={"SOL": _make_deep_book("SOL", px)},
        asof_ms=asof_ms,
        horizon_hours=120.0,
    )
    assert len(shouts) == 1
    assert shouts[0].net_ev.funding_cost_usd > 0.0
    assert shouts[0].net_ev.maker_net_ev_usd < 0.0
    assert "NEGATIVE_NET_EV" in shouts[0].gates
    assert shouts[0].actionable is False


def test_scanner_ev_oos_calibration_bounded_prior_and_asof_causality() -> None:
    asof_ms = 1_760_000_000_000
    day_ms = 86_400_000
    # High-vol uptrending coin with +120% APR funding (164 bps drag over 120h)
    sol_df = _make_daily_candles(60, 50.0, 0.012, daily_vol=0.030, end_ms=asof_ms, seed=33)
    px = float(sol_df["close"].iloc[-1])

    # 1. Without scoreboard: realistic bounded prior (<= 125 bps) -> +120% APR funding MUST trip NEGATIVE_NET_EV!
    assets_crowded = {"SOL": _make_perp("SOL", px, funding_apr=1.20)}
    sh_unval = scan_xsect_momentum(
        assets_crowded,
        {"SOL": sol_df},
        l2_books={"SOL": _make_deep_book("SOL", px)},
        asof_ms=asof_ms,
    )
    assert len(sh_unval) == 1
    assert sh_unval[0].expected_move_frac <= 0.0125 + 1e-12
    assert "UNVALIDATED_EV_PRIOR" in sh_unval[0].tags
    assert sh_unval[0].net_ev.maker_net_ev_usd < 0.0
    assert "NEGATIVE_NET_EV" in sh_unval[0].gates
    assert sh_unval[0].actionable is False

    # 2. With OOS scoreboard (avg_gross_price_bps = +80 bps, 40 trades) -> 0.75x shrinkage = +60 bps!
    assets_calm = {"SOL": _make_perp("SOL", px, funding_apr=0.10)}
    tiers_pos = {
        PLAYBOOK_XSECT_MOMENTUM: {
            "status": "LEAD",
            "note": "5/6 OOS",
            "record": {"details": {"total_trades": 40, "avg_gross_price_bps": 80.0}},
        }
    }
    sh_oos = scan_xsect_momentum(
        assets_calm,
        {"SOL": sol_df},
        l2_books={"SOL": _make_deep_book("SOL", px)},
        validation_tiers=tiers_pos,
        asof_ms=asof_ms,
    )
    assert sh_oos[0].expected_move_frac == pytest.approx(0.0060, rel=1e-9)
    assert "EV_CALIBRATED_FROM_OOS" in sh_oos[0].tags
    assert sh_oos[0].metrics["ev_calibration_source"] == "oos_scoreboard"
    assert sh_oos[0].actionable is True

    # 3. Negative OOS price edge NEVER gets softened into positive EV!
    tiers_neg = {
        PLAYBOOK_XSECT_MOMENTUM: {
            "status": "SPECULATIVE",
            "note": "weak price edge",
            "record": {"details": {"total_trades": 30, "avg_gross_price_bps": -20.0}},
        }
    }
    sh_neg = scan_xsect_momentum(
        assets_calm,
        {"SOL": sol_df},
        l2_books={"SOL": _make_deep_book("SOL", px)},
        validation_tiers=tiers_neg,
        asof_ms=asof_ms,
    )
    assert sh_neg[0].expected_move_frac == pytest.approx(-0.0020, rel=1e-9)
    assert "NEGATIVE_NET_EV" in sh_neg[0].gates
    assert sh_neg[0].actionable is False

    # 4. Future candles strictly after asof_ms MUST be ignored (zero lookahead!)
    future_rows = pd.DataFrame(
        [
            {
                "open_time_ms": asof_ms + (k + 1) * day_ms,
                "close_time_ms": asof_ms + (k + 2) * day_ms - 1,
                "open": 1.0,
                "high": 1.1,
                "low": 0.9,
                "close": 1.0,
                "volume": 1e9,
            }
            for k in range(5)
        ]
    )
    future_rows["timestamp"] = pd.to_datetime(future_rows["open_time_ms"], unit="ms", utc=True)
    df_with_future = pd.concat([sol_df, future_rows.set_index("timestamp")])
    sh_future = scan_xsect_momentum(
        assets_calm,
        {"SOL": df_with_future},
        l2_books={"SOL": _make_deep_book("SOL", px)},
        validation_tiers=tiers_pos,
        asof_ms=asof_ms,
    )
    assert sh_future[0].signal_score == pytest.approx(sh_oos[0].signal_score, rel=1e-12)


def test_carry_1h_spike_gated_and_oi_washout_stale_oi_live_reclaim_and_intraday_routing() -> None:
    asof_ms = 1_760_000_000_000
    hr_ms = 3_600_000
    bar_ms = 4 * hr_ms
    day_ms = 24 * hr_ms

    # 1. Playbook 2: 1-hour funding spike (+100% APR) on coin averaging 6% over 24h/72h -> gated!
    p_sol = _make_perp("SOL", 100.0, funding_apr=1.00)
    s_sol = SpotAssetContext(
        pair_name="@1",
        display_pair="USOL/USDC",
        base_token="USOL",
        canonical_coin="SOL",
        quote_token="USDC",
        spot_index=1,
        asset_id=10001,
        sz_decimals=2,
        mark_px=100.0,
        mid_px=100.0,
        prev_day_px=99.0,
        day_ntl_vlm=2_000_000.0,
        day_base_vlm=20_000.0,
        circulating_supply=1e8,
        is_canonical=True,
    )
    f_spike = pd.DataFrame(
        [
            {"time_ms": asof_ms - h * hr_ms, "funding_rate": (1.00 if h == 1 else 0.06) / HOURS_PER_YEAR, "interval_hours": 1.0}
            for h in range(168, 0, -1)
        ]
    )
    opps = scan_funding_carry({"SOL": p_sol}, [s_sol], funding_history_by_coin={"SOL": f_spike}, asof_ms=asof_ms)
    assert len(opps) == 1
    assert opps[0].funding_24h_72h_sustained is False
    assert "FUNDING_NOT_SUSTAINED_24H_72H" in opps[0].gates
    assert opps[0].actionable is False

    # 2. Playbook 3: 30-day stale OI drop MUST NOT fire a live washout today!
    c_4h = _make_washout_4h_candles(asof_ms, reclaim=True)
    stale_ts = [asof_ms - 30 * day_ms + i * bar_ms for i in range(6)]
    df_stale_oi = pd.DataFrame(
        {"ts_ms": stale_ts, "oi_base": [1000.0, 1000.0, 1000.0, 780.0, 770.0, 760.0], "oi_usd": [1e5] * 6}
    )
    df_stale_oi["timestamp"] = pd.to_datetime(df_stale_oi["ts_ms"], unit="ms", utc=True)
    df_stale_oi = df_stale_oi.set_index("timestamp")

    fresh_ts = [asof_ms - (5 - i) * bar_ms for i in range(6)]
    df_fresh_oi = pd.DataFrame(
        {"ts_ms": fresh_ts, "oi_base": [1000.0, 1000.0, 990.0, 800.0, 790.0, 785.0], "oi_usd": [1e5] * 6}
    )
    df_fresh_oi["timestamp"] = pd.to_datetime(df_fresh_oi["ts_ms"], unit="ms", utc=True)
    df_fresh_oi = df_fresh_oi.set_index("timestamp")

    # Also test failed live reclaim: candle reclaimed $97.5, but live mark_px dropped back to $91.0 (<= $93.5 reclaim)!
    assets_w = {
        "STALE_OI": _make_perp("STALE_OI", 97.5, funding_apr=-0.10),
        "FAILED_LIVE": _make_perp("FAILED_LIVE", 91.0, funding_apr=-0.10),
        "VALID_W": _make_perp("VALID_W", 97.5, funding_apr=-0.10),
    }
    sh_w = scan_oi_washout(
        assets_w,
        {"STALE_OI": c_4h, "FAILED_LIVE": c_4h, "VALID_W": c_4h},
        {
            "STALE_OI": {"source": "hyperliquid", "is_proxy": False, "df": df_stale_oi},
            "FAILED_LIVE": {"source": "hyperliquid", "is_proxy": False, "df": df_fresh_oi},
            "VALID_W": {"source": "hyperliquid", "is_proxy": False, "df": df_fresh_oi},
        },
        asof_ms=asof_ms,
    )
    assert [s.coin for s in sh_w] == ["VALID_W"]
    # Pre-flush volume baseline strictly excludes the flush bar -> exact 3.5x ratio (35k / 10k)!
    assert sh_w[0].metrics["vol_ratio"] == pytest.approx(3.5, rel=1e-6)

    # 3. run_all_playbooks routes intraday_candles_by_coin specifically to Playbook 3
    c_daily = _make_daily_candles(60, 90.0, 0.002, daily_vol=0.01, end_ms=asof_ms, seed=12)
    bundle = run_all_playbooks(
        assets={"VALID_W": assets_w["VALID_W"]},
        spot_contexts=[],
        candles_by_coin={"VALID_W": c_daily},
        intraday_candles_by_coin={"VALID_W": c_4h},
        oi_history_by_coin={"VALID_W": {"source": "hyperliquid", "is_proxy": False, "df": df_fresh_oi}},
        validation_tiers={},
        asof_ms=asof_ms,
    )
    assert [s.coin for s in bundle.oi_washout] == ["VALID_W"]
    assert "DAILY_BAR_RECLAIM_FALLBACK" not in bundle.oi_washout[0].tags


