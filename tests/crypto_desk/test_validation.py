"""Exhaustive offline tests for Phase 3 `src.crypto_desk.validation` (Walk-Forward OOS Backtester)."""
from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.pricing import HOURS_PER_YEAR
from src.crypto_desk.scanners import (
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    load_validation_tiers,
)
from src.crypto_desk.validation import (
    BacktestCostModel,
    _build_funding_index,
    accrue_funding_between,
    assign_validation_tier,
    backtest_all_playbooks,
    backtest_playbook,
    compute_causal_adv_14d,
    generate_walk_forward_windows,
    load_scoreboard_summary,
    persist_validation_report,
)


# ── Synthetic Panel Builders ──────────────────────────────────────────────

def _make_daily_series(
    n_days: int,
    start_ms: int,
    *,
    start_px: float,
    returns: np.ndarray,
    daily_dollar_vlm: np.ndarray,
    bar_spread: float = 0.008,
) -> pd.DataFrame:
    day_ms = 86_400_000
    rows = []
    px = float(start_px)
    for i in range(n_days):
        o = px
        c = max(1e-6, o * math.exp(float(returns[i])))
        h = max(o, c) * (1.0 + bar_spread)
        l = min(o, c) * max(0.5, 1.0 - bar_spread)
        v_base = float(daily_dollar_vlm[i]) / c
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


def _make_hourly_funding(
    n_days: int,
    start_ms: int,
    hourly_rate_fn: Any,
) -> pd.DataFrame:
    hr_ms = 3_600_000
    total_hours = (n_days + 2) * 24
    ts = [start_ms + h * hr_ms for h in range(total_hours)]
    rates = [float(hourly_rate_fn(h)) for h in range(total_hours)]
    df = pd.DataFrame({"time_ms": ts, "funding_rate": rates, "interval_hours": 1.0})
    df["timestamp"] = pd.to_datetime(df["time_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


# ── 1. Zero-Lookahead Verification (Point-in-Time ADV + Future Mutation) ──

def test_causal_adv_14d_and_zero_lookahead_under_future_mutation() -> None:
    start_ms = 1_750_000_000_000
    n_days = 160
    rng = np.random.default_rng(7)

    # 1a. Direct causal ADV test: mutating future volumes NEVER alters adv_14d[t]
    vlm_a = np.full(n_days, 5_000_000.0)
    vlm_a[40:] = 25_000_000.0  # Crosses $10M only after day 40
    df_a = _make_daily_series(
        n_days, start_ms, start_px=100.0, returns=np.zeros(n_days), daily_dollar_vlm=vlm_a
    )
    adv_a = compute_causal_adv_14d(df_a, bars_per_day=1.0)
    assert math.isnan(float(adv_a.iloc[12]))  # First 13 bars need full 14d window
    assert float(adv_a.iloc[30]) == pytest.approx(5_000_000.0, rel=1e-6)  # Below $10M before day 40!
    assert float(adv_a.iloc[55]) == pytest.approx(25_000_000.0, rel=1e-6)

    # Mutate everything strictly after index 30 -> adv_14d[:31] MUST remain bit-for-bit identical!
    df_b = df_a.copy()
    df_b.iloc[31:, df_b.columns.get_loc("volume")] = 9e9
    df_b.iloc[31:, df_b.columns.get_loc("close")] = 5000.0
    adv_b = compute_causal_adv_14d(df_b, bars_per_day=1.0)
    np.testing.assert_allclose(adv_a.iloc[13:31].to_numpy(), adv_b.iloc[13:31].to_numpy(), rtol=0.0, atol=0.0)

    # 1b. Full walk-forward backtest zero-lookahead test:
    # Build 6 coins over 160 days, run backtest, then wildly corrupt all candles & funding
    # strictly AFTER window 0 ends -> window 0 trades & metrics MUST be bit-for-bit identical!
    drifts = {"BTC": 0.001, "SOL": 0.009, "kPEPE": 0.011, "ETH": 0.002, "DOGE": -0.006, "APE": -0.008}
    candles_orig: Dict[str, pd.DataFrame] = {}
    funding_orig: Dict[str, pd.DataFrame] = {}
    for idx, (coin, d) in enumerate(drifts.items()):
        rets = d + rng.normal(0.0, 0.012, size=n_days)
        vlms = np.full(n_days, 40_000_000.0)
        candles_orig[coin] = _make_daily_series(n_days, start_ms, start_px=100.0 + idx * 10.0, returns=rets, daily_dollar_vlm=vlms)
        funding_orig[coin] = _make_hourly_funding(n_days, start_ms, lambda h, _idx=idx: (0.10 + 0.02 * _idx) / HOURS_PER_YEAR)

    rep_orig = backtest_playbook(
        PLAYBOOK_XSECT_MOMENTUM,
        candles_orig,
        funding_orig,
        train_days=35,
        test_days=25,
        embargo_days=3,
        min_daily_dollar_vlm=10_000_000.0,
    )
    assert rep_orig.oos_windows >= 3
    w0 = rep_orig.windows[0]
    w0_trades = [t for t in rep_orig.trades if t.window_idx == 0]
    assert len(w0_trades) > 0

    # Corrupt EVERYTHING strictly after window 0's final bar close (test_end_ms + 1 day)
    cutoff_ms = w0.test_end_ms + 86_400_000
    candles_corrupt: Dict[str, pd.DataFrame] = {}
    funding_corrupt: Dict[str, pd.DataFrame] = {}
    for coin, df in candles_orig.items():
        c2 = df.copy()
        mask = c2["open_time_ms"] > cutoff_ms
        c2.loc[mask, ["open", "high", "low", "close"]] = c2.loc[mask, ["open", "high", "low", "close"]] * 50.0
        c2.loc[mask, "volume"] = 1.0  # Collapse future volume to near-zero!
        candles_corrupt[coin] = c2

        f2 = funding_orig[coin].copy()
        f2.loc[f2["time_ms"] > cutoff_ms, "funding_rate"] = -0.005
        funding_corrupt[coin] = f2

    rep_corrupt = backtest_playbook(
        PLAYBOOK_XSECT_MOMENTUM,
        candles_corrupt,
        funding_corrupt,
        train_days=35,
        test_days=25,
        embargo_days=3,
        min_daily_dollar_vlm=10_000_000.0,
    )
    w0_corrupt = rep_corrupt.windows[0]
    w0_trades_corrupt = [t for t in rep_corrupt.trades if t.window_idx == 0]

    assert w0_corrupt == w0
    assert w0_trades_corrupt == w0_trades


def test_walk_forward_windows_enforce_embargo_and_non_overlap() -> None:
    wins = generate_walk_forward_windows(150, train_bars=40, test_bars=20, embargo_bars=5)
    assert len(wins) >= 4
    for prev, curr in zip(wins, wins[1:]):
        tr_s, tr_e, te_s, te_e = prev
        assert te_s - tr_e == 5           # Strict embargo gap
        assert te_e - te_s == 20
        assert curr[2] >= te_e            # Non-overlapping OOS test windows!


# ── 2. Exact Funding Accrual Sign & Boundary Conservation Tests ───────────

def test_exact_funding_accrual_sign_and_half_open_boundaries() -> None:
    start_ms = 1_750_000_000_000
    hr_ms = 3_600_000
    # 48 hourly prints of +0.0005 (+5 bps/hr -> +120 bps per 24h)
    f_pos = _build_funding_index(
        pd.DataFrame({"time_ms": [start_ms + h * hr_ms for h in range(49)], "funding_rate": [0.0005] * 49, "interval_hours": 1.0})
    )
    t0 = start_ms
    t1 = start_ms + 24 * hr_ms
    t2 = start_ms + 48 * hr_ms

    # Positive funding: LONG pays (-0.012), SHORT & CARRY earn (+0.012), exact 24 prints in (t0, t1]
    pnl_long, cnt_l = accrue_funding_between(f_pos, t0, t1, "long")
    pnl_short, cnt_s = accrue_funding_between(f_pos, t0, t1, "short")
    pnl_carry, cnt_c = accrue_funding_between(f_pos, t0, t1, "carry")
    assert cnt_l == 24 and cnt_s == 24 and cnt_c == 24
    assert pnl_long == pytest.approx(-0.012, rel=1e-12)
    assert pnl_short == pytest.approx(+0.012, rel=1e-12)
    assert pnl_carry == pytest.approx(+0.012, rel=1e-12)

    # Half-open conservation: (t0, t1] + (t1, t2] == (t0, t2] with zero double-counting of t1!
    p1, c1 = accrue_funding_between(f_pos, t0, t1, "short")
    p2, c2 = accrue_funding_between(f_pos, t1, t2, "short")
    p_all, c_all = accrue_funding_between(f_pos, t0, t2, "short")
    assert c1 + c2 == c_all == 48
    assert p1 + p2 == pytest.approx(p_all, rel=1e-12)

    # Negative funding: LONG earns (+0.012), SHORT pays (-0.012)
    f_neg = _build_funding_index(
        pd.DataFrame({"time_ms": [start_ms + h * hr_ms for h in range(25)], "funding_rate": [-0.0005] * 25, "interval_hours": 1.0})
    )
    assert accrue_funding_between(f_neg, t0, t1, "long")[0] == pytest.approx(+0.012, rel=1e-12)
    assert accrue_funding_between(f_neg, t0, t1, "short")[0] == pytest.approx(-0.012, rel=1e-12)


# ── 3. Maker vs Taker Drag, 2x Stress Test & Survivorship Cap at LEAD ─────

def test_funding_carry_walk_forward_maker_vs_taker_stress2x_and_survivorship_cap() -> None:
    start_ms = 1_750_000_000_000
    n_days = 160
    # 3 liquid coins with persistent +65% APR positive funding across all OOS windows
    candles = {
        coin: _make_daily_series(
            n_days, start_ms, start_px=100.0, returns=np.zeros(n_days), daily_dollar_vlm=np.full(n_days, 60_000_000.0)
        )
        for coin in ("BTC", "SOL", "kBONK")
    }
    funding = {
        coin: _make_hourly_funding(n_days, start_ms, lambda h: 0.65 / HOURS_PER_YEAR)
        for coin in ("BTC", "SOL", "kBONK")
    }

    rep = backtest_playbook(
        PLAYBOOK_FUNDING_CARRY,
        candles,
        funding,
        train_days=25,
        test_days=25,
        embargo_days=3,
        min_daily_dollar_vlm=10_000_000.0,
        survivorship_caveat=True,
        forward_paper_confirmed=False,
    )
    assert rep.oos_windows >= 4
    assert rep.oos_passing_maker == rep.oos_windows
    assert rep.total_trades >= 12
    assert rep.avg_funding_bps > 200.0
    # Strict cost ordering: Gross > Maker Net > Taker Net AND Maker Net > Maker 2x Stress!
    assert rep.avg_gross_bps > rep.avg_net_bps_maker > rep.avg_net_bps_taker
    assert rep.avg_net_bps_maker > rep.avg_stress2x_bps_maker > 0.0
    assert rep.net_sharpe_maker > 0.75
    assert rep.stress2x_sharpe_maker > 0.25

    # CRITICAL HONESTY CHECK: Even with 100% OOS pass rate & strong Sharpe,
    # backtest-only on surviving HL universe MUST be capped at LEAD (NEVER VALIDATED!)
    assert rep.status == "LEAD"
    assert rep.survivorship_caveat is True
    assert "SURVIVORSHIP_CAVEAT" in rep.caveats

    # Only when survivorship_caveat=False AND forward_paper_confirmed=True can VALIDATED be granted
    rep_val = backtest_playbook(
        PLAYBOOK_FUNDING_CARRY,
        candles,
        funding,
        train_days=25,
        test_days=25,
        embargo_days=3,
        min_daily_dollar_vlm=10_000_000.0,
        survivorship_caveat=False,
        forward_paper_confirmed=True,
    )
    assert rep_val.status == "VALIDATED"


# ── 4. Honest DEAD Classification on Negative-EV Strategy ─────────────────

def test_negative_ev_strategy_classified_honestly_as_dead() -> None:
    start_ms = 1_750_000_000_000
    n_days = 170

    # Construct a brutal whipsaw/mean-reverting market where momentum consistently buys local tops
    # and shorts local bottoms, PLUS longs pay punishing +180% APR funding!
    t = np.arange(n_days, dtype=float)
    # 10-day sharp triangle/sine reversals so 3d/7d momentum always enters right before reversal
    wave_a = 0.035 * np.sin(2.0 * math.pi * t / 10.0)
    wave_b = -0.035 * np.sin(2.0 * math.pi * t / 10.0)
    candles = {
        "BTC": _make_daily_series(n_days, start_ms, start_px=100_000.0, returns=np.zeros(n_days), daily_dollar_vlm=np.full(n_days, 200_000_000.0)),
        "W1": _make_daily_series(n_days, start_ms, start_px=50.0, returns=wave_a, daily_dollar_vlm=np.full(n_days, 20_000_000.0)),
        "W2": _make_daily_series(n_days, start_ms, start_px=50.0, returns=wave_b, daily_dollar_vlm=np.full(n_days, 20_000_000.0)),
        "W3": _make_daily_series(n_days, start_ms, start_px=50.0, returns=0.9 * wave_a, daily_dollar_vlm=np.full(n_days, 20_000_000.0)),
        "W4": _make_daily_series(n_days, start_ms, start_px=50.0, returns=0.9 * wave_b, daily_dollar_vlm=np.full(n_days, 20_000_000.0)),
    }
    # Longs pay +200% APR funding -> punishes every long whipsaw even harder
    funding = {
        coin: _make_hourly_funding(n_days, start_ms, lambda h: 2.00 / HOURS_PER_YEAR if coin in ("W1", "W3") else -2.00 / HOURS_PER_YEAR)
        for coin in candles
    }

    rep = backtest_playbook(
        PLAYBOOK_XSECT_MOMENTUM,
        candles,
        funding,
        train_days=35,
        test_days=25,
        embargo_days=3,
        min_daily_dollar_vlm=10_000_000.0,
        playbook_kwargs={"rebalance_days": 5.0},
    )
    assert rep.oos_windows >= 3
    assert rep.total_trades >= 10
    assert rep.avg_net_bps_maker <= 0.0
    assert rep.status == "DEAD"


# ── 5. Tier Assignment Edge Cases (Proxy-Only OI & 2x Stress Failure) ─────

def test_tier_assignment_caps_proxy_oi_and_2x_stress_failures_at_speculative() -> None:
    # Proxy-only OI playbook with great Sharpe -> MUST be capped at SPECULATIVE!
    st_oi, cav_oi, _ = assign_validation_tier(
        oos_windows=6,
        oos_passing_maker=6,
        net_sharpe_maker=2.0,
        avg_net_bps_maker=95.0,
        stress2x_sharpe_maker=1.5,
        avg_stress2x_bps_maker=70.0,
        max_drawdown_pct_maker=8.0,
        total_trades=40,
        survivorship_caveat=True,
        uses_proxy_only_oi=True,
    )
    assert st_oi == "SPECULATIVE"
    assert "PROXY_ONLY_OI_NO_REAL_HISTORY" in cav_oi

    # Positive 1x Maker EV, collapses at 2x cost stress -> SPECULATIVE (not LEAD!)
    st_2x, cav_2x, _ = assign_validation_tier(
        oos_windows=6,
        oos_passing_maker=5,
        net_sharpe_maker=1.1,
        avg_net_bps_maker=12.0,
        stress2x_sharpe_maker=-0.2,
        avg_stress2x_bps_maker=-4.0,
        max_drawdown_pct_maker=10.0,
        total_trades=50,
        survivorship_caveat=True,
        uses_proxy_only_oi=False,
    )
    assert st_2x == "SPECULATIVE"
    assert "FAILS_2X_COST_STRESS" in cav_2x

    # Negative Maker EV -> DEAD!
    st_dead, _, _ = assign_validation_tier(
        oos_windows=6,
        oos_passing_maker=2,
        net_sharpe_maker=-0.3,
        avg_net_bps_maker=-18.0,
        stress2x_sharpe_maker=-0.8,
        avg_stress2x_bps_maker=-30.0,
        max_drawdown_pct_maker=28.0,
        total_trades=60,
    )
    assert st_dead == "DEAD"

    # Negative-funding squeeze backtest WITHOUT oi_by_coin -> uses_proxy_only_oi=True & capped SPECULATIVE!
    start_ms = 1_750_000_000_000
    n_days = 160
    btc = _make_daily_series(n_days, start_ms, start_px=90_000.0, returns=np.full(n_days, 0.0005), daily_dollar_vlm=np.full(n_days, 200_000_000.0))
    sq = _make_daily_series(n_days, start_ms, start_px=50.0, returns=np.full(n_days, 0.008), daily_dollar_vlm=np.full(n_days, 50_000_000.0))
    f_sq = _make_hourly_funding(n_days, start_ms, lambda h: -0.45 / HOURS_PER_YEAR)
    rep_sq = backtest_playbook(
        PLAYBOOK_NEG_FUNDING_SQUEEZE,
        {"BTC": btc, "SQ": sq},
        {"BTC": _make_hourly_funding(n_days, start_ms, lambda h: 0.10 / HOURS_PER_YEAR), "SQ": f_sq},
        oi_by_coin=None,
        train_days=55,
        test_days=25,
        embargo_days=3,
    )
    assert rep_sq.uses_proxy_only_oi is True
    assert "PROXY_ONLY_OI_NO_REAL_HISTORY" in rep_sq.caveats
    assert rep_sq.status == "SPECULATIVE"
    # Verify longs actually EARNED negative funding in backtest!
    assert rep_sq.total_trades >= 4
    assert all(tr.funding_pnl_ret > 0.0 for tr in rep_sq.trades)


# ── 6. DB Persistence & Cost Model Verification ───────────────────────────

def test_backtest_all_playbooks_persists_to_sqlite_and_reads_back_cleanly() -> None:
    start_ms = 1_750_000_000_000
    n_days = 140
    candles = {
        "BTC": _make_daily_series(n_days, start_ms, start_px=90_000.0, returns=np.full(n_days, 0.001), daily_dollar_vlm=np.full(n_days, 300_000_000.0)),
        "SOL": _make_daily_series(n_days, start_ms, start_px=150.0, returns=np.full(n_days, 0.005), daily_dollar_vlm=np.full(n_days, 80_000_000.0)),
        "kPEPE": _make_daily_series(n_days, start_ms, start_px=0.015, returns=np.full(n_days, 0.007), daily_dollar_vlm=np.full(n_days, 40_000_000.0)),
    }
    funding = {
        "BTC": _make_hourly_funding(n_days, start_ms, lambda h: 0.10 / HOURS_PER_YEAR),
        "SOL": _make_hourly_funding(n_days, start_ms, lambda h: 0.50 / HOURS_PER_YEAR),
        "kPEPE": _make_hourly_funding(n_days, start_ms, lambda h: -0.35 / HOURS_PER_YEAR),
    }

    # Cost model unit check: stop-loss upgrades maker exit to taker fee + exit slippage
    cm = BacktestCostModel()
    m_norm, t_norm = cm.directional_costs(50_000_000.0, exited_via_stop=False)
    m_stop, t_stop = cm.directional_costs(50_000_000.0, exited_via_stop=True)
    assert m_norm == pytest.approx(0.0003)         # 3.0 bps Maker ALO RT
    assert m_stop > m_norm                         # Stop exit incurs taker fee + 12 bps slip
    assert t_norm == pytest.approx(t_stop)
    assert t_norm == pytest.approx(0.0009 + 0.0024)  # 9 bps Taker RT + 24 bps RT slip

    with tempfile.TemporaryDirectory() as td:
        db_file = str(Path(td) / "val_scoreboard.db")
        reports = backtest_all_playbooks(
            candles,
            funding,
            train_days=30,
            test_days=20,
            embargo_days=3,
            persist_db_path=db_file,
        )
        assert set(reports.keys()) == {
            PLAYBOOK_XSECT_MOMENTUM,
            PLAYBOOK_FUNDING_CARRY,
            PLAYBOOK_OI_WASHOUT,
            PLAYBOOK_NEG_FUNDING_SQUEEZE,
        }

        board = load_scoreboard_summary(db_path=db_file)
        assert len(board) == 4
        by_sid = {row["strategy_id"]: row for row in board}
        assert by_sid[PLAYBOOK_FUNDING_CARRY]["status"] == "LEAD"
        assert "SURVIVORSHIP_CAVEAT" in by_sid[PLAYBOOK_FUNDING_CARRY]["details"]["caveats"]
        assert by_sid[PLAYBOOK_OI_WASHOUT]["details"]["uses_proxy_only_oi"] is True

        # Cross-verify scanners.load_validation_tiers reads the exact persisted statuses!
        tiers = load_validation_tiers(db_path=db_file)
        for sid, rep in reports.items():
            assert tiers[sid]["status"] == rep.status


def test_oi_washout_backtest_with_real_oi_executes_and_respects_stop_precedence() -> None:
    # Build 4h candles over 60 days (360 bars) with repeated clean OI washout + reclaim events
    start_ms = 1_750_000_000_000
    bar_ms = 4 * 3_600_000
    n_bars = 360
    rows = []
    oi_rows = []
    px = 100.0
    oi_base = 1000.0
    # Inject washout events at bars 150, 210, 270, 315 (inside OOS test windows)
    flush_bars = {150, 210, 270, 315}
    for i in range(n_bars):
        ts = start_ms + i * bar_ms
        if i in flush_bars:
            # Flush bar: -9% drop with 3.5x volume, 50% lower wick, and -20% OI drop
            o, h, l, c, v = px, px, px * 0.91, px * 0.955, 450_000.0 / px
            oi_base = 800.0
        elif (i - 1) in flush_bars:
            # Reclaim bar: closes cleanly higher above reclaim level
            o, h, l, c, v = px, px * 1.035, px * 0.995, px * 1.03, 180_000.0 / px
            oi_base = 810.0
        elif (i - 2) in flush_bars:
            # Post-reclaim bounce so entry on bar i+1 sees positive drift
            o, h, l, c, v = px, px * 1.05, px * 0.995, px * 1.04, 150_000.0 / px
            oi_base = 850.0
        else:
            o, h, l, c, v = px, px * 1.006, px * 0.994, px * 1.001, 100_000.0 / px
            oi_base = min(1000.0, oi_base + 15.0)
        rows.append(
            {
                "open_time_ms": ts,
                "close_time_ms": ts + bar_ms - 1,
                "open": o,
                "high": h,
                "low": l,
                "close": c,
                "volume": v * 20.0,  # ~$2M per 4h bar = $12M/day > $10M ADV
            }
        )
        oi_rows.append({"ts_ms": ts, "oi_base": oi_base, "oi_usd": oi_base * c})
        px = c

    df_c = pd.DataFrame(rows)
    df_c["timestamp"] = pd.to_datetime(df_c["open_time_ms"], unit="ms", utc=True)
    df_c = df_c.set_index("timestamp")

    df_oi = pd.DataFrame(oi_rows)
    df_oi["timestamp"] = pd.to_datetime(df_oi["ts_ms"], unit="ms", utc=True)
    df_oi = df_oi.set_index("timestamp")

    f_neg = _make_hourly_funding(62, start_ms, lambda h: -0.05 / HOURS_PER_YEAR)
    rep = backtest_playbook(
        PLAYBOOK_OI_WASHOUT,
        {"SOL": df_c},
        {"SOL": f_neg},
        oi_by_coin={"SOL": {"source": "hyperliquid", "is_proxy": False, "df": df_oi}},
        train_days=16,
        test_days=12,
        embargo_days=1,
        min_daily_dollar_vlm=10_000_000.0,
    )
    assert rep.uses_proxy_only_oi is False
    assert rep.horizon == "4h"
    assert rep.oos_windows >= 3
    assert rep.total_trades >= 3
    assert all(tr.side == "long" for tr in rep.trades)
    assert all(tr.funding_pnl_ret > 0.0 for tr in rep.trades)


def test_validation_edge_cases_empty_data_missing_carry_funding_and_bad_playbook() -> None:
    with pytest.raises(ValueError):
        backtest_playbook("nonexistent_playbook", {})

    # Empty candles -> SPECULATIVE with INSUFFICIENT_OOS_SAMPLE (never crashes)
    rep_empty = backtest_playbook(PLAYBOOK_XSECT_MOMENTUM, {})
    assert rep_empty.status == "SPECULATIVE"
    assert rep_empty.oos_windows == 0
    assert "INSUFFICIENT_OOS_SAMPLE" in rep_empty.caveats

    # Funding carry without funding history -> 0 trades, never fabricates yield!
    start_ms = 1_750_000_000_000
    c_only = {
        "BTC": _make_daily_series(
            120, start_ms, start_px=100_000.0, returns=np.zeros(120), daily_dollar_vlm=np.full(120, 50_000_000.0)
        )
    }
    rep_no_fund = backtest_playbook(PLAYBOOK_FUNDING_CARRY, c_only, funding_by_coin=None)
    assert rep_no_fund.total_trades == 0
    assert rep_no_fund.status == "SPECULATIVE"


def test_mtm_daily_metrics_capture_intrahold_drawdown_and_prevent_sharpe_inflation() -> None:
    from src.crypto_desk.validation import (
        _build_aligned_panel,
        _calendar_portfolio_metrics,
        _simulate_held_trade,
    )

    day_ms = 86_400_000
    # Non-midnight start_ms (tests exact UTC boundary conservation too!)
    start_ms = 1_750_000_000_000
    # Trade drops -15% intrahold on days 1-3 then recovers to +1% on day 9
    closes = [100.0, 95.0, 88.0, 85.0, 90.0, 94.0, 97.0, 99.0, 100.0, 101.0]
    rows = []
    for i, c in enumerate(closes):
        o = 100.0 if i == 0 else closes[i - 1]
        rows.append(
            {
                "open_time_ms": start_ms + i * day_ms,
                "close_time_ms": start_ms + (i + 1) * day_ms - 1,
                "open": o,
                "high": max(o, c),
                "low": min(o, c),
                "close": c,
                "volume": 50_000_000.0 / c,
            }
        )
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    df = df.set_index("timestamp")

    master_ts, sp, panels, _ = _build_aligned_panel({"SOL": df})
    tr = _simulate_held_trade(
        playbook_id=PLAYBOOK_XSECT_MOMENTUM,
        window_idx=0,
        panel=panels["SOL"],
        master_ts=master_ts,
        bar_ms=day_ms,
        signal_idx=0,
        entry_idx=0,
        max_exit_idx=9,
        side="long",
        weight=1.0,
        stop_px=None,
        target_px=None,
        adv_14d_usd=50_000_000.0,
        cost_model=BacktestCostModel(),
    )
    assert tr is not None
    m = _calendar_portfolio_metrics(
        [tr], master_ts, sp, panels=panels, master_ts=master_ts, bar_ms=day_ms
    )
    # True bar-by-bar MTM MUST report real ~14-15% intrahold drawdown (NOT 0%!) and realistic Sharpe (NOT 80+!)
    assert m["maker_max_drawdown_pct"] > 12.0
    assert m["maker_net_sharpe"] < 2.0


def test_validation_hardening_concurrency_missing_funding_delist_gap_stop_and_carry_rebalance() -> None:
    from src.crypto_desk.validation import _build_aligned_panel, _simulate_held_trade

    day_ms = 86_400_000
    hr_ms = 3_600_000
    bar_4h = 4 * hr_ms
    start_ms = 1_750_000_000_000

    # 1. Strict cross-coin max_concurrent cap (10 simultaneous washouts with max_concurrent=4 -> <= 4 trades!)
    n_bars = 200
    def _mk_wash_4h(vol_mult: float) -> pd.DataFrame:
        rows = []
        px = 100.0
        for i in range(n_bars):
            t = start_ms + i * bar_4h
            if i == 140:
                o, h, l, c, v = px, px, px * 0.90, px * 0.955, (900_000.0 * vol_mult) / px
            elif i == 141:
                o, h, l, c, v = px, px * 1.04, px * 0.995, px * 1.03, 400_000.0 / px
            else:
                o, h, l, c, v = px, px * 1.005, px * 0.995, px * 1.0005, 250_000.0 / px
            rows.append({"open_time_ms": t, "close_time_ms": t + bar_4h - 1, "open": o, "high": h, "low": l, "close": c, "volume": v * 10.0})
            px = c
        df = pd.DataFrame(rows)
        df["timestamp"] = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
        return df.set_index("timestamp")

    candles_10 = {f"C{k}": _mk_wash_4h(1.0 + 0.05 * k) for k in range(10)}
    rep_conc = backtest_playbook(
        PLAYBOOK_OI_WASHOUT,
        candles_10,
        None,
        train_days=10,
        test_days=15,
        embargo_days=1,
        min_daily_dollar_vlm=1_000_000.0,
        playbook_kwargs={"max_concurrent": 4},
    )
    assert len(rep_conc.trades) > 0
    by_entry: Dict[int, List[Any]] = {}
    for tr in rep_conc.trades:
        by_entry.setdefault(tr.entry_ts_ms, []).append(tr)
    assert max(len(v) for v in by_entry.values()) <= 4
    assert max(sum(x.weight for x in v) for v in by_entry.values()) <= 1.0 + 1e-9

    # 2. Omitting funding history caps status at SPECULATIVE with MISSING_FUNDING_HISTORY (never LEAD!)
    n_d = 160
    c_trend = {
        "BTC": _make_daily_series(n_d, start_ms, start_px=100_000.0, returns=np.full(n_d, 0.001), daily_dollar_vlm=np.full(n_d, 2e8)),
        "SOL": _make_daily_series(n_d, start_ms, start_px=100.0, returns=np.full(n_d, 0.008), daily_dollar_vlm=np.full(n_d, 6e7)),
        "DOG": _make_daily_series(n_d, start_ms, start_px=100.0, returns=np.full(n_d, -0.006), daily_dollar_vlm=np.full(n_d, 6e7)),
    }
    rep_nofund = backtest_playbook(
        PLAYBOOK_XSECT_MOMENTUM,
        c_trend,
        funding_by_coin=None,
        train_days=30,
        test_days=25,
        embargo_days=3,
    )
    assert rep_nofund.funding_missing_frac == pytest.approx(1.0)
    assert "MISSING_FUNDING_HISTORY" in rep_nofund.caveats
    assert rep_nofund.status == "SPECULATIVE"

    # 3. Missing/delisted exit bar exits at last_valid_bar instead of silently dropping the trade!
    df_short = c_trend["SOL"].iloc[:10]
    mts_d, _, pan_d, _ = _build_aligned_panel({"BTC": c_trend["BTC"], "DEL": df_short})
    tr_del = _simulate_held_trade(
        playbook_id=PLAYBOOK_XSECT_MOMENTUM,
        window_idx=0,
        panel=pan_d["DEL"],
        master_ts=mts_d,
        bar_ms=day_ms,
        signal_idx=5,
        entry_idx=6,
        max_exit_idx=12,
        side="long",
        weight=0.5,
        stop_px=None,
        target_px=None,
        adv_14d_usd=50_000_000.0,
        cost_model=BacktestCostModel(),
    )
    assert tr_del is not None
    assert tr_del.exit_reason == "last_valid_bar"
    assert tr_del.exit_idx == 9

    # 4. Gap-open stop-loss charges funding strictly up to bar open (24h, NOT 48h!)
    gap_rows = [
        {
            "open_time_ms": start_ms + i * day_ms,
            "open": 100.0 if i < 2 else 85.0,
            "high": 101.0 if i < 2 else 86.0,
            "low": 99.0 if i < 2 else 84.0,
            "close": 100.0 if i < 2 else 85.0,
            "volume": 500_000.0,
        }
        for i in range(6)
    ]
    df_gap = pd.DataFrame(gap_rows)
    df_gap["timestamp"] = pd.to_datetime(df_gap["open_time_ms"], unit="ms", utc=True)
    df_gap = df_gap.set_index("timestamp")
    f_const = _make_hourly_funding(8, start_ms, lambda h: 0.0005)
    mts_g, _, pan_g, _ = _build_aligned_panel({"SOL": df_gap}, {"SOL": f_const})
    tr_gap = _simulate_held_trade(
        playbook_id=PLAYBOOK_XSECT_MOMENTUM,
        window_idx=0,
        panel=pan_g["SOL"],
        master_ts=mts_g,
        bar_ms=day_ms,
        signal_idx=0,
        entry_idx=1,
        max_exit_idx=4,
        side="long",
        weight=0.5,
        stop_px=95.0,
        target_px=None,
        adv_14d_usd=50_000_000.0,
        cost_model=BacktestCostModel(),
    )
    assert tr_gap is not None
    assert tr_gap.exit_reason == "stop_loss"
    assert tr_gap.exit_at_open is True
    assert tr_gap.exit_px == pytest.approx(85.0)
    assert tr_gap.funding_prints_used == 24  # Exact 24h (bar 1 open -> bar 2 open), zero phantom post-stop prints!

    # 5. Carry short-perp margin-rebalance unwind on a massive +60% rally
    pump_rets = np.zeros(100)
    pump_rets[45] = math.log(1.60)  # +60% single-day squeeze well past 2x short rebalance threshold!
    c_pump = {"PUMP": _make_daily_series(100, start_ms, start_px=10.0, returns=pump_rets, daily_dollar_vlm=np.full(100, 6e7))}
    f_pump = {"PUMP": _make_hourly_funding(100, start_ms, lambda h: 0.65 / HOURS_PER_YEAR)}
    rep_pump = backtest_playbook(
        PLAYBOOK_FUNDING_CARRY,
        c_pump,
        f_pump,
        train_days=25,
        test_days=30,
        embargo_days=3,
    )
    assert any(tr.exit_reason == "margin_rebalance_unwind" for tr in rep_pump.trades)

    # 6. Overlapping step_days < test_days rejected + 2x stress window pass rate enforced
    with pytest.raises(ValueError, match="step_days"):
        backtest_playbook(PLAYBOOK_XSECT_MOMENTUM, c_trend, test_days=20, step_days=10)

    st_stress_win, cav_sw, _ = assign_validation_tier(
        oos_windows=6,
        oos_passing_maker=5,
        oos_passing_stress2x_maker=2,  # Only 2/6 (< 50%) windows survive 2x stress!
        net_sharpe_maker=1.4,
        avg_net_bps_maker=45.0,
        stress2x_sharpe_maker=0.40,
        avg_stress2x_bps_maker=12.0,
        max_drawdown_pct_maker=10.0,
        total_trades=40,
    )
    assert st_stress_win == "SPECULATIVE"
    assert "FAILS_2X_COST_STRESS" in cav_sw



