"""Offline tests for `src.crypto_desk.sync` (incremental, resumable Hyperliquid history cache)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.db import init_db, load_funding_history, load_perp_candles
from src.crypto_desk.sync import (
    eligible_ranges,
    merge_ranges,
    missing_ranges,
    sync_candles,
    sync_funding,
)

DAY = 86_400_000
HOUR = 3_600_000


class FakeClient:
    """Serves one candle per bar and one funding print per hour; records what was requested."""

    def __init__(self, *, listed_ms: int = 0) -> None:
        self.calls: List[Tuple[str, str, int, int]] = []
        self.listed_ms = listed_ms

    def get_candle_snapshot(self, coin: str, interval: str, start_ms: int, end_ms: int) -> List[Dict[str, Any]]:
        self.calls.append(("candles", coin, start_ms, end_ms))
        bar = {"1d": DAY, "4h": 4 * HOUR}[interval]
        first = max(start_ms, self.listed_ms)
        first += (-first) % bar
        return [
            {"coin": coin, "interval": interval, "open_time_ms": t, "close_time_ms": t + bar - 1,
             "open": 1.0, "high": 2.0, "low": 0.5, "close": 1.5, "volume": float(t), "trades": 1}
            for t in range(first, end_ms + 1, bar)
        ]

    def get_funding_history(self, coin: str, start_ms: int, end_ms: int, *, max_pages: int = 20) -> List[Dict[str, Any]]:
        self.calls.append(("funding", coin, start_ms, end_ms))
        first = start_ms + (-start_ms) % HOUR
        return [
            {"coin": coin, "time_ms": t, "funding_rate": 1e-5, "premium": 1e-4, "interval_hours": 1.0}
            for t in range(first, end_ms + 1, HOUR)
        ]


@pytest.fixture()
def db(tmp_path: Path) -> str:
    path = str(tmp_path / "market.db")
    init_db(path)
    return path


def test_merge_and_missing_ranges() -> None:
    assert merge_ranges([(5, 9), (0, 5), (20, 30), (8, 12)]) == [(0, 12), (20, 30)]
    assert missing_ranges((0, 40), [(0, 12), (20, 30)]) == [(12, 20), (30, 40)]
    assert missing_ranges((2, 10), [(0, 12)]) == []
    assert missing_ranges((0, 10), []) == [(0, 10)]


def test_first_sync_fetches_full_lookback_then_only_from_the_last_cached_bar(db: str) -> None:
    c = FakeClient()
    now = 1000 * DAY + 5 * HOUR
    assert sync_candles(c, "BTC", "1d", lookback_days=30, now_ms=now, db_path=db) == 31
    assert c.calls[-1][2] == 1000 * DAY - 30 * DAY
    later = now + DAY
    sync_candles(c, "BTC", "1d", lookback_days=30, now_ms=later, db_path=db)
    # The last cached bar was still forming, so it is fetched again and overwritten
    assert c.calls[-1][2] == 1000 * DAY
    assert len(load_perp_candles("BTC", "1d", db_path=db)) == 32


def test_candles_inside_the_refresh_window_cost_no_request(db: str) -> None:
    c = FakeClient()
    now = 1000 * DAY + 5 * HOUR
    sync_candles(c, "BTC", "1d", lookback_days=30, now_ms=now, refresh_sec=3600, db_path=db)
    n = len(c.calls)
    assert sync_candles(c, "BTC", "1d", lookback_days=30, now_ms=now + 60_000, refresh_sec=3600, db_path=db) == 0
    assert len(c.calls) == n


def test_longer_lookback_backfills_once_even_when_the_coin_listed_recently(db: str) -> None:
    c = FakeClient(listed_ms=995 * DAY)
    now = 1000 * DAY
    sync_candles(c, "NEW", "1d", lookback_days=3, now_ms=now, db_path=db)
    sync_candles(c, "NEW", "1d", lookback_days=60, now_ms=now, db_path=db)
    assert len(load_perp_candles("NEW", "1d", db_path=db)) == 6
    assert c.calls[-1][2] == now - 60 * DAY
    n = len(c.calls)
    sync_candles(c, "NEW", "1d", lookback_days=60, now_ms=now + 1, refresh_sec=3600, db_path=db)
    assert len(c.calls) == n  # known to be listed later; not asked for again


def test_funding_sync_fetches_only_uncovered_spans_and_survives_restart(db: str) -> None:
    c = FakeClient()
    sync_funding(c, "SOL", 10 * DAY, 20 * DAY, db_path=db)
    sync_funding(c, "SOL", 15 * DAY, 25 * DAY, db_path=db)
    assert [(a, b) for k, _, a, b in c.calls] == [(10 * DAY, 20 * DAY), (20 * DAY, 25 * DAY)]
    c2 = FakeClient()
    sync_funding(c2, "SOL", 10 * DAY, 25 * DAY, db_path=db)
    assert c2.calls == []
    df = load_funding_history("SOL", db_path=db)
    assert len(df) == 15 * 24 + 1 and float(df["premium"].iloc[0]) == pytest.approx(1e-4)


def test_interrupted_funding_sync_records_only_completed_chunks(db: str) -> None:
    class Flaky(FakeClient):
        def get_funding_history(self, coin: str, start_ms: int, end_ms: int, *, max_pages: int = 20) -> List[Dict[str, Any]]:
            if start_ms >= 40 * DAY:
                raise RuntimeError("network")
            return super().get_funding_history(coin, start_ms, end_ms, max_pages=max_pages)

    with pytest.raises(RuntimeError):
        sync_funding(Flaky(), "ETH", 0, 60 * DAY, chunk_days=20, db_path=db)
    c = FakeClient()
    sync_funding(c, "ETH", 0, 60 * DAY, chunk_days=20, db_path=db)
    assert [(a, b) for _, _, a, b in c.calls] == [(40 * DAY, 60 * DAY)]


def test_eligible_ranges_pad_and_merge_the_days_a_coin_was_liquid_enough() -> None:
    idx = pd.date_range("2026-01-01", periods=60, freq="1D", tz="UTC")
    vol = np.full(60, 1_000_000.0)
    vol[20:30] = 80_000_000.0
    df = pd.DataFrame({"close": 1.0, "volume": vol, "open_time_ms": idx.astype("int64") // 1_000_000}, index=idx)
    rng = eligible_ranges(df, min_adv_usd=10_000_000.0, pad_days=3, start_ms=0)
    assert len(rng) == 1
    start = pd.Timestamp(rng[0][0], unit="ms", tz="UTC")
    end = pd.Timestamp(rng[0][1], unit="ms", tz="UTC")
    # 14d mean first exceeds $10M on 2026-01-22 (index 21), last on 2026-02-11 (index 41)
    assert start == pd.Timestamp("2026-01-19", tz="UTC")
    assert end == pd.Timestamp("2026-02-15", tz="UTC")
    assert eligible_ranges(df, min_adv_usd=1e12, pad_days=3, start_ms=0) == []
