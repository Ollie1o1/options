"""Offline tests for short-horizon 4h-48h session-volatility Odds (`src/crypto_desk/intraday_odds.py`)."""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import intraday_odds as io


def _seasonal_hourly_df(n_hours: int = 720, *, end_dt: dt.datetime) -> pd.DataFrame:
    """Synthetic 1h series: 2.2x vol during US Open (13-16 UTC), 0.65x vol on weekends."""
    rng = np.random.default_rng(7)
    end_ms = int(end_dt.timestamp() * 1000)
    start_ms = end_ms - n_hours * io.HOUR_MS
    ts = [start_ms + i * io.HOUR_MS for i in range(n_hours)]
    closes = [100.0]
    for i in range(1, n_hours):
        d = dt.datetime.fromtimestamp(ts[i] / 1000.0, tz=dt.timezone.utc)
        mult = 2.2 if 13 <= d.hour <= 16 else 0.85
        if d.weekday() >= 5:
            mult *= 0.65
        closes.append(closes[-1] * float(np.exp(rng.normal(0.0, 0.004 * mult))))
    return pd.DataFrame({"open_time_ms": ts, "close": closes})


def test_session_seasonality_detects_us_open_and_quiet_weekends() -> None:
    # End at Wednesday 12:00 UTC (about to enter US Open 13-16 UTC)
    us_open_edge = dt.datetime(2026, 12, 9, 12, 0, tzinfo=dt.timezone.utc)
    asia_edge = dt.datetime(2026, 12, 9, 1, 0, tzinfo=dt.timezone.utc)
    df = _seasonal_hourly_df(900, end_dt=us_open_edge)

    o_us = io.build_intraday_odds("BTC", df, price=float(df["close"].iloc[-1]),
                                  now_ms=int(us_open_edge.timestamp() * 1000), n_paths=3000)
    o_asia = io.build_intraday_odds("BTC", df, price=float(df["close"].iloc[-1]),
                                    now_ms=int(asia_edge.timestamp() * 1000), n_paths=3000)
    assert o_us is not None and o_asia is not None
    assert o_us["evidence"]["label"] == "failed"          # docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md
    assert o_us["weekend_mult"] < 0.90
    assert o_us["next_4h_mult"] > o_asia["next_4h_mult"] * 1.25
    sess = {s["session"]: s["mult"] for s in o_us["sessions"]}
    assert sess["US Open (13–16 UTC)"] > sess["Asia (00–07 UTC)"]


def test_horizons_leverage_and_sweep_stop_odds_are_monotonic() -> None:
    end_dt = dt.datetime(2026, 12, 9, 14, 0, tzinfo=dt.timezone.utc)
    df = _seasonal_hourly_df(720, end_dt=end_dt)
    px = float(df["close"].iloc[-1])
    o = io.build_intraday_odds(
        "BTC", df, price=px, now_ms=int(end_dt.timestamp() * 1000),
        side="long", stop_px=px * 0.98, target_px=px * 1.04, n_paths=4000,
    )
    assert o is not None
    stops_dn = [h["stop_20pct_dn"] for h in o["horizons"]]
    assert stops_dn[0] < stops_dn[1] < stops_dn[2] < stops_dn[3]

    tc = o["trade_check"]
    ps = tc["p_stop"]
    assert 0.0 <= ps["4"] <= ps["12"] <= ps["24"] <= ps["48"] <= 1.0
    f24 = tc["first_24h"]
    assert f24["target"] + f24["stop"] + f24["neither"] == pytest.approx(1.0)

    lev = {r["leverage"]: r for r in o["leverage_table"]}
    assert lev[20]["long"]["p_48h"] >= lev[5]["long"]["p_48h"]

    sws = io.attach_sweep_stop_odds([{"stop": px * 0.985}], o["_paths"], px)
    assert 0.0 <= sws[0]["p_stop_4h"] <= sws[0]["p_stop_24h"] <= 1.0


def test_too_little_history_returns_none() -> None:
    end_dt = dt.datetime(2026, 12, 9, 14, 0, tzinfo=dt.timezone.utc)
    df = _seasonal_hourly_df(100, end_dt=end_dt)
    assert io.build_intraday_odds("BTC", df, price=100.0, now_ms=int(end_dt.timestamp() * 1000)) is None


def test_evidence_follows_the_session_odds_report_card() -> None:
    from src.crypto_desk import report_cards as rc

    end_dt = dt.datetime(2026, 12, 9, 14, 0, tzinfo=dt.timezone.utc)
    df = _seasonal_hourly_df(720, end_dt=end_dt)
    o = io.build_intraday_odds("BTC", df, price=float(df["close"].iloc[-1]), now_ms=int(end_dt.timestamp() * 1000),
                               n_paths=500)
    assert o is not None
    card = rc.lookup("session_odds")
    assert o["evidence"]["grade"] == card["grade"] == "FAILED"
    assert o["evidence"]["text"] == card["sentence"]
