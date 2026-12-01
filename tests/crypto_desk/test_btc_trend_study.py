"""Offline tests for the registered coin-call timing study (`src.crypto_desk.btc_trend_study`)."""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import btc_trend_study as st
from src.crypto_desk.coin_call import lean

DAY = 86_400_000


def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def _frame(closes: np.ndarray, start: str = "2013-08-01", wiggle: float = 0.01) -> pd.DataFrame:
    o = np.r_[closes[0], closes[:-1]]
    return pd.DataFrame({
        "open_time_ms": [_ms(start) + i * DAY for i in range(len(closes))], "open": o,
        "high": np.maximum(o, closes) * (1 + wiggle), "low": np.minimum(o, closes) * (1 - wiggle), "close": closes,
        "volume": 1.0,
    })


def _walk(seed: int, sigma: float = 0.03, n: int = 2400) -> pd.DataFrame:
    return _frame(100.0 * np.exp(np.cumsum(np.random.default_rng(seed).normal(0.0, sigma, n))))


# ── The lean ──────────────────────────────────────────────────────────────

def test_lean_needs_both_readings_to_agree() -> None:
    up, down = np.linspace(50, 150, 120), np.linspace(150, 50, 120)
    assert lean(up).side == "long" and lean(down).side == "short"
    mixed = np.r_[np.linspace(150, 50, 92), np.linspace(50, 80, 28)]     # rising month, below its 100-day average
    got = lean(mixed)
    assert got.ret28 is not None and got.vs_sma100 is not None
    assert got.ret28 > 0 > got.vs_sma100 and got.side is None


def test_lean_needs_one_hundred_closes_and_none_missing() -> None:
    assert lean(np.linspace(50, 150, 99)).side is None
    bad = np.linspace(50, 150, 120)
    bad[60] = np.nan
    assert lean(bad).side is None


def test_lean_uses_exactly_the_registered_windows() -> None:
    c = np.full(100, 100.0)
    c[-1] = 100.5
    c[-29], c[-30] = 99.0, 500.0
    got = lean(c)
    assert got.close_28 == 99.0 and got.ret28 == pytest.approx(100.5 / 99.0 - 1) and got.sma100 == pytest.approx(c.mean())


# ── Decisions ─────────────────────────────────────────────────────────────

def test_decisions_are_the_registered_sundays() -> None:
    days = st.decision_days()
    assert days[0] == _ms("2014-01-05") and days[-1] == _ms("2019-12-15")
    assert {dt.datetime.fromtimestamp(d / 1000, dt.timezone.utc).weekday() for d in days} == {6}
    assert len(days) == 311


def test_signals_use_nothing_after_sunday() -> None:
    df = _walk(1)
    day = st.decision_days()[100]
    sig, dist = st.signals(df)
    after = df.copy()
    after.loc[after["open_time_ms"] > day, ["open", "high", "low", "close"]] *= 7.0
    sig2, dist2 = st.signals(after)
    assert sig[:101] == sig2[:101] and dist[:101] == dist2[:101]
    assert dist[150] != dist2[150]


def test_a_missing_day_means_no_position_that_week() -> None:
    df = _walk(2)
    d = st.decision_days()[50]
    sig, dist = st.signals(df[df["open_time_ms"] != d - 3 * DAY].reset_index(drop=True))
    assert sig[50] == 0 and dist[50] is None


# ── One trade ─────────────────────────────────────────────────────────────

def _flat_week(**over: Any) -> List[Dict[str, float]]:
    bars = [dict(open=100.0, high=101.0, low=99.0, close=100.0) for _ in range(7)]
    for k, v in over.items():
        bars[int(k[1:])].update(v)
    return bars


def test_time_exit_costs_and_long_financing() -> None:
    r = st.trade(1, _flat_week(), next_open=102.0, stop_dist=10.0)
    w = 0.01 / 0.10
    assert r.gross == pytest.approx(w * 0.02) and r.reason == "time"
    assert r.cost == pytest.approx(w * (0.0010 + 0.0010 * 1.02))
    assert r.financing == pytest.approx(w * 0.11 * 7 / 365)
    assert st.trade(-1, _flat_week(), next_open=102.0, stop_dist=10.0).financing == 0.0


def test_stop_fills_at_its_level_or_worse_at_a_gap() -> None:
    hit = st.trade(1, _flat_week(d2={"low": 89.0}), next_open=120.0, stop_dist=10.0)
    assert hit.reason == "stop" and hit.gross == pytest.approx(-0.01)
    gap = st.trade(1, _flat_week(d2={"open": 80.0, "low": 79.0, "high": 81.0}), next_open=120.0, stop_dist=10.0)
    assert gap.gross == pytest.approx(0.1 * -0.20)
    short = st.trade(-1, _flat_week(d0={"high": 111.0}), next_open=90.0, stop_dist=10.0)
    assert short.reason == "stop" and short.gross == pytest.approx(-0.01)
    assert hit.cost == pytest.approx(0.1 * (0.0010 + 0.0020 * 0.9))


def test_weight_is_one_percent_at_the_stop_and_never_levered() -> None:
    assert st.weight(100.0, 2.0) == pytest.approx(0.5)
    assert st.weight(100.0, 0.1) == 1.0


# ── Verdict ───────────────────────────────────────────────────────────────

def test_random_walks_rarely_pass() -> None:
    assert sum(st.evaluate(_walk(s))["verdict"] == "PASS" for s in range(20)) <= 3


def test_strong_trends_pass_and_support_both_sides() -> None:
    rng = np.random.default_rng(5)
    regime = np.repeat(rng.choice([-1.0, 1.0], 40), 60)
    df = _frame(100.0 * np.exp(np.cumsum(0.012 * regime + rng.normal(0, 0.015, len(regime)))))
    out = st.evaluate(df)
    assert out["verdict"] == "PASS" and out["t"] > 1.645 and out["p_timing"] <= 0.05
    assert out["supported"] == {"long": True, "short": True}


def test_a_pure_bull_market_is_not_timing_skill() -> None:
    df = _frame(100.0 * np.exp(np.cumsum(np.random.default_rng(9).normal(0.006, 0.02, 2400))))
    out = st.evaluate(df)
    assert out["t"] > 1.645 and out["p_timing"] > 0.05 and out["verdict"] == "FAIL"
    assert out["supported"] == {"long": False, "short": False}


def test_rotation_p_value_counts_itself_and_uses_every_registered_offset() -> None:
    out = st.evaluate(_walk(3))
    assert out["weeks"] == 311 and out["rotations"] == 311 - 16 + 1
    assert 1 / (out["rotations"] + 1) <= out["p_timing"] <= 1.0


# ── Download ──────────────────────────────────────────────────────────────

def test_download_never_asks_for_or_keeps_anything_after_2019() -> None:
    seen: List[Dict[str, Any]] = []

    def get(url: str, params: Dict[str, Any]) -> Any:
        seen.append(params)
        start = int(params["start"])
        return {"data": {"ohlc": [
            {"timestamp": str(start + k * 86_400), "open": "1", "high": "2", "low": "0.5", "close": "1.5",
             "volume": "0" if k == 3 else "5"} for k in range(int(params["limit"]))
        ]}}

    df = st.download(get=get)
    assert df["open_time_ms"].max() == _ms("2019-12-31") and df["open_time_ms"].min() == _ms("2013-08-01")
    assert all(int(p["start"]) + (int(p["limit"]) - 1) * 86_400 <= _ms("2019-12-31") // 1000 for p in seen)
    assert (df["volume"] > 0).all() and df["open_time_ms"].is_unique


# ── The ETH sample ────────────────────────────────────────────────────────

def test_eth_uses_the_same_rule_from_its_own_first_sunday() -> None:
    days = st.decision_days(st.ETH_FIRST)
    assert days[0] == _ms("2016-06-19") and days[-1] == _ms("2019-12-15") and len(days) == 183
    df = _walk(5)
    assert st.signals(df, st.ETH_FIRST)[0] == st.signals(df)[0][-183:]
    out = st.evaluate(df, st.ETH_FIRST)
    assert out["weeks"] == 183 and list(out["by_year"]) == ["2016", "2017", "2018", "2019"]


def test_eth_download_reads_bitfinex_order_drops_empty_bars_and_stops_at_2019() -> None:
    late = _ms("2020-01-01")
    pages: List[Dict[str, Any]] = []

    def get(url: str, params: Dict[str, Any]) -> Any:
        pages.append(params)
        if len(pages) == 1:
            return [[_ms("2016-03-09"), 10, 11, 12, 9, 5], [_ms("2016-03-10"), 11, 11, 11, 11, 0]]
        return [[_ms("2019-12-31"), 1, 2, 3, 0.5, 7], [late, 1, 1, 1, 1, 1]]

    df = st.download_eth(get=get)
    assert list(df["open_time_ms"]) == [_ms("2016-03-09"), _ms("2019-12-31")]
    assert df.iloc[0][["open", "high", "low", "close"]].tolist() == [10.0, 12.0, 9.0, 11.0]
    assert pages[1]["start"] == _ms("2016-03-11") and all(p["end"] == st.END for p in pages) and len(pages) == 2
