"""Tests for the preregistered forward H2 long pullback study (`src/crypto_desk/pullback_forward.py`)."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import crowding_forward as cf
from src.crypto_desk import levels as lv
from src.crypto_desk import pullback_forward as pf
from src.odds.pop_forward import ReadLocked


def _make_daily_frame(
    end_day: int,
    *,
    n_days: int = 140,
    base_px: float = 100.0,
    daily_vlm_usd: float = 25_000_000.0,
    rally_end_offset: int = 3,
    rally_mult: float = 1.35,
    pullback_close_ratio: float = 0.72,
    uptrend: bool = True,
) -> pd.DataFrame:
    """Build synthetic daily OHLCV bars ending on `end_day` that form a clean >=3 ATR up-leg when `uptrend=True`."""
    days = np.arange(end_day - n_days + 1, end_day + 1, dtype=np.int64)
    idx = np.arange(n_days, dtype=float)
    if uptrend:
        close = base_px * (1.0 + 0.0012 * idx)
    else:
        close = base_px * (1.30 - 0.0025 * idx)
    open_ = close * 0.999
    high = close * 1.008
    low = close * 0.992

    if uptrend:
        ext_i = n_days - 1 - rally_end_offset
        origin_i = ext_i - 10
        leg_lo = float(close[origin_i]) * 0.98
        leg_hi = leg_lo * rally_mult
        for k in range(origin_i, ext_i + 1):
            frac = (k - origin_i) / max(1, ext_i - origin_i)
            c_k = leg_lo + (leg_hi - leg_lo) * frac
            open_[k] = c_k * 0.995
            close[k] = c_k
            high[k] = c_k * (1.005 if k < ext_i else 1.0)
            low[k] = leg_lo if k == origin_i else c_k * 0.992
        high[ext_i] = leg_hi
        # Retrace gently after extreme while keeping close > midpoint (leg_lo + 0.5*(leg_hi - leg_lo))
        for k in range(ext_i + 1, n_days):
            c_k = leg_lo + pullback_close_ratio * (leg_hi - leg_lo)
            open_[k] = c_k * 1.005
            close[k] = c_k
            high[k] = c_k * 1.01
            low[k] = c_k * 0.99

    vol = daily_vlm_usd / np.maximum(close, 1e-6)
    return pd.DataFrame({
        "open_time_ms": days * lv.DAY_MS,
        "open": open_,
        "high": high,
        "low": low,
        "close": close,
        "volume": vol,
    })


def test_evaluate_coin_signal_detects_valid_leg_and_filters_invalid() -> None:
    sig_day = pf._epoch_day(dt.date(2026, 12, 9))
    df = _make_daily_frame(sig_day, daily_vlm_usd=30_000_000.0)
    # Append a future bar that crashes price to prove strict point-in-time truncation
    future = pd.DataFrame([{
        "open_time_ms": (sig_day + 1) * lv.DAY_MS,
        "open": 10.0, "high": 10.0, "low": 5.0, "close": 5.0, "volume": 1e9,
    }])
    df_with_future = pd.concat([df, future], ignore_index=True)

    sig = pf.evaluate_coin_signal("BTC", df_with_future, signal_day=sig_day, day_ntl_vlm=40e6, btc_above_sma100=True)
    assert sig is not None
    assert sig["coin"] == "BTC" and sig["side"] == "long" and sig["is_major"] is True
    assert sig["signal_date"] == "2026-12-09"
    assert sig["close_t"] > sig["entry"] > sig["stop"] > 0.0
    assert sig["target"] == sig["extreme"] and sig["height_atr"] >= 3.0
    assert sig["btc_above_sma100"] is True

    # Excluded coins
    assert pf.evaluate_coin_signal("USDC", df, signal_day=sig_day) is None
    assert pf.evaluate_coin_signal("xyz:NVDA", df, signal_day=sig_day) is None

    # Low volume (< $5M)
    low_vol = _make_daily_frame(sig_day, daily_vlm_usd=2_000_000.0)
    assert pf.evaluate_coin_signal("SOL", low_vol, signal_day=sig_day) is None

    # Too few bars (< 120)
    short_df = _make_daily_frame(sig_day, n_days=105)
    assert pf.evaluate_coin_signal("SOL", short_df, signal_day=sig_day) is None

    # Downtrend (no long lean)
    down_df = _make_daily_frame(sig_day, uptrend=False)
    assert pf.evaluate_coin_signal("SOL", down_df, signal_day=sig_day) is None

    # Already below midpoint
    deep_pb = _make_daily_frame(sig_day, pullback_close_ratio=0.35)
    assert pf.evaluate_coin_signal("SOL", deep_pb, signal_day=sig_day) is None


def test_record_respects_first_date_dedups_by_leg_and_counts_hide_outcomes(tmp_path: Path) -> None:
    log = tmp_path / "pullbacks.jsonl"
    # Pre-registration date (today=2026-12-09 -> completed signal_day=2026-12-08 < FIRST_DATE)
    early = pf.record(
        today=dt.date(2026, 12, 9),
        log_path=str(log),
        universe_loader=lambda: [("BTC", 50e6)],
        bars_loader=lambda c: _make_daily_frame(pf._epoch_day(dt.date(2026, 12, 8))),
    )
    assert early["logged"] == 0 and early["total"] == 0 and not log.exists()

    # First valid UTC run (today=2026-12-10 -> completed signal_day=2026-12-09)
    sig_day_1 = pf._epoch_day(dt.date(2026, 12, 9))
    btc_df_1 = _make_daily_frame(sig_day_1, rally_end_offset=2)
    sol_df_1 = _make_daily_frame(sig_day_1, base_px=20.0, rally_end_offset=3)
    frames_1 = {"BTC": btc_df_1, "SOL": sol_df_1}

    res1 = pf.record(
        today=dt.date(2026, 12, 10),
        log_path=str(log),
        universe_loader=lambda: [("BTC", 80e6), ("SOL", 30e6), ("USDC", 100e6)],
        bars_loader=lambda c: frames_1[c],
    )
    assert res1["signal_date"] == "2026-12-09"
    assert res1["scanned"] == 2 and res1["logged"] == 2 and res1["total"] == 2
    assert set(res1["coins_with_signals"]) == {"BTC", "SOL"}

    # Re-running next day with the SAME leg extreme_day must NOT duplicate the signal
    sig_day_2 = sig_day_1 + 1
    next_btc = pd.concat([btc_df_1, pd.DataFrame([{
        "open_time_ms": sig_day_2 * lv.DAY_MS,
        "open": float(btc_df_1["close"].iloc[-1]),
        "high": float(btc_df_1["close"].iloc[-1]) * 1.005,
        "low": float(btc_df_1["close"].iloc[-1]) * 0.995,
        "close": float(btc_df_1["close"].iloc[-1]),
        "volume": 30_000_000.0 / float(btc_df_1["close"].iloc[-1]),
    }])], ignore_index=True)
    res2 = pf.record(
        today=dt.date(2026, 12, 11),
        log_path=str(log),
        universe_loader=lambda: [("BTC", 80e6)],
        bars_loader=lambda c: next_btc,
    )
    assert res2["logged"] == 0 and res2["total"] == 2

    cnt = pf.counts(str(log))
    assert cnt["signals"] == 2 and cnt["unique_coins"] == 2 and cnt["majors"] == 2
    assert cnt["first_signal"] == "2026-12-09" and cnt["last_signal"] == "2026-12-09"
    for forbidden in ("primary", "weekly_mean_r", "win_rate", "sum_r", "verdict"):
        assert forbidden not in cnt


def test_read_is_strictly_locked_until_read_date(tmp_path: Path) -> None:
    log = tmp_path / "pullbacks.jsonl"
    with pytest.raises(ReadLocked):
        pf.read(today=dt.date(2027, 5, 31), log_path=str(log))


def _write_synthetic_log(log: Path, entries: List[Dict[str, Any]]) -> None:
    log.write_text("\n".join(json.dumps(e) for e in entries) + "\n", encoding="utf-8")


def test_read_waiting_sample_and_full_replay_pass_and_closed(tmp_path: Path) -> None:
    # 1) Under minimum sample -> WAITING_SAMPLE with no PnL exposure
    small_log = tmp_path / "small.jsonl"
    d0 = pf._epoch_day(dt.date(2026, 12, 14))
    _write_synthetic_log(small_log, [{
        "coin": "BTC", "signal_day": d0, "signal_date": "2026-12-14", "side": "long",
        "origin_day": d0 - 10, "extreme_day": d0 - 2, "origin": 90.0, "extreme": 110.0,
        "entry": 100.0, "stop": 88.0, "target": 110.0, "atr": 4.0, "close_t": 105.0,
        "stop_frac": 0.12, "height_atr": 5.0, "adv30_usd": 120e6, "day_ntl_vlm": 120e6,
        "confluence": True, "is_major": True, "btc_above_sma100": True,
    }])
    bars_small = pd.DataFrame([
        {"open_time_ms": (d0 + k) * lv.DAY_MS, "open": 102.0, "high": 112.0 if k >= 2 else 104.0,
         "low": 99.0 if k == 1 else 101.0, "close": 106.0, "volume": 1e6}
        for k in range(0, 15)
    ])
    waiting = pf.read(
        today=dt.date(2027, 6, 1),
        log_path=str(small_log),
        bars_loader=lambda _: bars_small,
        funding_loader=lambda _c, _a, _b: 0.0,
    )
    assert waiting["verdict"] == "WAITING_SAMPLE" and waiting["filled_trades"] == 1
    assert "primary" not in waiting

    # 2) Full sample: 15 distinct weeks x 2 coins = 30 filled trades + 1 overlapping busy signal skipped
    pass_log = tmp_path / "pass.jsonl"
    entries: List[Dict[str, Any]] = []
    start_mon = pf._epoch_day(dt.date(2026, 12, 14))
    all_days = np.arange(start_mon, start_mon + 16 * 7 + 15, dtype=np.int64)
    bars_by_coin: Dict[str, Dict[int, Dict[str, float]]] = {"BTC": {}, "SOL": {}}
    for coin in ("BTC", "SOL"):
        for d in all_days:
            bars_by_coin[coin][int(d)] = {"open": 105.0, "high": 106.0, "low": 104.0, "close": 105.0}

    for w in range(15):
        s_day = start_mon + w * 7
        for coin in ("BTC", "SOL"):
            entries.append({
                "coin": coin, "signal_day": s_day, "signal_date": pf._day_date(s_day).isoformat(),
                "side": "long", "origin_day": s_day - 10, "extreme_day": s_day - 2,
                "origin": 90.0, "extreme": 112.0, "entry": 100.0, "stop": 90.0, "target": 112.0,
                "atr": 4.0, "close_t": 105.0, "stop_frac": 0.10, "height_atr": 5.5,
                "adv30_usd": 120e6, "day_ntl_vlm": 120e6, "confluence": (w % 2 == 0),
                "is_major": True, "btc_above_sma100": True,
            })
            # Day s_day + 1 fills at 100.0; Day s_day + 2 hits target 112.0 (+1.2R gross)
            bars_by_coin[coin][s_day + 1] = {"open": 101.0, "high": 103.0, "low": 99.0, "close": 102.0}
            # Mix in 2 stops so weekly sd > 0 and t is well-defined and high
            if w in (3, 9) and coin == "SOL":
                bars_by_coin[coin][s_day + 2] = {"open": 101.0, "high": 101.5, "low": 89.0, "close": 90.0}
            else:
                bars_by_coin[coin][s_day + 2] = {"open": 103.0, "high": 113.0, "low": 102.0, "close": 111.0}

    # Add an overlapping signal on BTC at s_day + 1 (while position is open) -> must be skipped_busy
    entries.append({
        "coin": "BTC", "signal_day": start_mon + 1, "signal_date": pf._day_date(start_mon + 1).isoformat(),
        "side": "long", "origin_day": start_mon - 8, "extreme_day": start_mon,
        "origin": 90.0, "extreme": 112.0, "entry": 100.0, "stop": 90.0, "target": 112.0,
        "atr": 4.0, "close_t": 105.0, "stop_frac": 0.10, "height_atr": 5.5,
        "adv30_usd": 120e6, "day_ntl_vlm": 120e6, "confluence": False,
        "is_major": True, "btc_above_sma100": True,
    })
    _write_synthetic_log(pass_log, entries)

    frames = {
        coin: pd.DataFrame([
            {"open_time_ms": d * lv.DAY_MS, "volume": 1e6, **vals}
            for d, vals in sorted(rows.items())
        ])
        for coin, rows in bars_by_coin.items()
    }

    res_pass = pf.read(
        today=dt.date(2027, 6, 1),
        log_path=str(pass_log),
        bars_loader=lambda c: frames[c],
        funding_loader=lambda _c, _a, _b: 0.0005,  # 5 bps paid by longs
    )
    assert res_pass["verdict"] == "PASS" and res_pass["passed"] is True
    assert res_pass["filled_trades"] == 30 and res_pass["skipped_busy"] == 1
    assert res_pass["fill_weeks_active"] == 15
    assert res_pass["primary"]["weekly_mean_r"] > 0.0
    assert res_pass["primary"]["weekly_mean_r_2x"] > 0.0
    assert res_pass["primary"]["t"] >= pf.T_BAR
    assert res_pass["diagnostics"]["majors"]["trades"] == 30

    # 3) Flip all exits to stops -> CLOSED
    for w in range(15):
        s_day = start_mon + w * 7
        for coin in ("BTC", "SOL"):
            bars_by_coin[coin][s_day + 2] = {"open": 100.0, "high": 101.0, "low": 88.0, "close": 89.0}
    frames_fail = {
        coin: pd.DataFrame([
            {"open_time_ms": d * lv.DAY_MS, "volume": 1e6, **vals}
            for d, vals in sorted(rows.items())
        ])
        for coin, rows in bars_by_coin.items()
    }
    res_fail = pf.read(
        today=dt.date(2027, 6, 1),
        log_path=str(pass_log),
        bars_loader=lambda c: frames_fail[c],
        funding_loader=lambda _c, _a, _b: 0.0,
    )
    assert res_fail["verdict"] == "CLOSED" and res_fail["passed"] is False
    assert res_fail["primary"]["weekly_mean_r"] < 0.0


def test_crowding_forward_record_wires_pullbacks_without_breaking_on_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(cf, "record", lambda: {"snap": {}, "logged": 0, "total": 0})
    monkeypatch.setattr(cf, "record_levels", lambda: {"map": "ready"})
    monkeypatch.setattr(pf, "record", lambda: {"signal_date": "2026-12-09", "logged": 1, "total": 1})
    assert cf.main(["record"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["pullbacks"]["logged"] == 1

    def boom() -> Dict[str, Any]:
        raise RuntimeError("hl down")

    monkeypatch.setattr(pf, "record", boom)
    assert cf.main(["record"]) == 0
    payload2 = json.loads(capsys.readouterr().out)
    assert "hl down" in payload2["pullbacks"]["error"]
