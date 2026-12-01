"""Incremental, resumable Hyperliquid history cache (`data/crypto_market.db`).

Candles and funding are expensive under Hyperliquid's request budget, so each call fetches only what
the database does not already hold. Progress is committed chunk by chunk; an interrupted backfill
resumes where it stopped.
"""
from __future__ import annotations

import time
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    cache_get,
    cache_put,
    canonical_coin_key,
    latest_candle_ms,
    upsert_funding_history,
    upsert_perp_candles,
)
from src.crypto_desk.hyperliquid import VALID_CANDLE_INTERVALS, oldest_candle_ms

DAY_MS = 86_400_000
_FOREVER_SEC = 50 * 365 * 86_400
Range = Tuple[int, int]


class HistoryClient(Protocol):
    def get_candle_snapshot(
        self, coin: str, interval: str, start_ms: int, end_ms: int
    ) -> List[Dict[str, Any]]: ...

    def get_funding_history(
        self, coin: str, start_ms: int, end_ms: int, *, max_pages: int = 20
    ) -> List[Dict[str, Any]]: ...


def merge_ranges(ranges: Iterable[Sequence[int]]) -> List[Range]:
    """Union of `[start, end]` spans, sorted, with touching spans joined."""
    out: List[Range] = []
    for a, b in sorted((int(r[0]), int(r[1])) for r in ranges):
        if b < a:
            continue
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b))
        else:
            out.append((a, b))
    return out


def missing_ranges(wanted: Range, covered: Iterable[Sequence[int]]) -> List[Range]:
    """Parts of `wanted` not covered."""
    start, end = wanted
    gaps: List[Range] = []
    cur = start
    for a, b in merge_ranges(covered):
        if b <= cur:
            continue
        if a >= end:
            break
        if a > cur:
            gaps.append((cur, min(a, end)))
        cur = max(cur, b)
    if cur < end:
        gaps.append((cur, end))
    return gaps


def sync_candles(
    client: HistoryClient,
    coin: str,
    interval: str,
    *,
    lookback_days: float,
    now_ms: Optional[int] = None,
    refresh_sec: int = 0,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Bring cached candles up to date; returns rows written (0 when fresh enough).

    The newest cached bar is always re-fetched because it may still have been forming.
    """
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    c = canonical_coin_key(coin)
    bar = VALID_CANDLE_INTERVALS[interval]
    start = int(now - float(lookback_days) * DAY_MS)
    start = max(start - start % bar, oldest_candle_ms(interval, now))
    meta_key = f"{c}|{interval}"
    raw_meta = cache_get("candle_sync", meta_key, ttl_override=_FOREVER_SEC, now_ts=now // 1000, db_path=db_path)
    meta: Dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}
    floor_ms = meta.get("floor_ms")
    synced_ms = int(meta.get("synced_ms") or 0)

    written = 0
    needs_backfill = floor_ms is None or start < int(floor_ms)
    latest = latest_candle_ms(c, interval, db_path=db_path)
    if needs_backfill:
        end = now if (floor_ms is None or latest is None) else int(floor_ms)
        written += upsert_perp_candles(client.get_candle_snapshot(c, interval, start, end), db_path=db_path)
        floor_ms = start
        if end == now:
            synced_ms = now
            latest = None
    if synced_ms != now and (now - synced_ms) >= int(refresh_sec) * 1000:
        tail_start = latest if latest is not None else start
        written += upsert_perp_candles(client.get_candle_snapshot(c, interval, tail_start, now), db_path=db_path)
        synced_ms = now
    if written or needs_backfill or synced_ms == now:
        cache_put(
            "candle_sync", meta_key, {"floor_ms": floor_ms, "synced_ms": synced_ms},
            ttl_sec=_FOREVER_SEC, now_ts=now // 1000, db_path=db_path,
        )
    return written


def sync_funding(
    client: HistoryClient,
    coin: str,
    start_ms: int,
    end_ms: int,
    *,
    chunk_days: float = 20.0,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> int:
    """Fetch only the hourly funding spans not already covered; returns rows written."""
    c = canonical_coin_key(coin)
    raw = cache_get("funding_coverage", c, ttl_override=_FOREVER_SEC, now_ts=0, db_path=db_path)
    covered = merge_ranges(raw if isinstance(raw, list) else [])
    written = 0
    step = int(chunk_days * DAY_MS)
    for gap_start, gap_end in missing_ranges((int(start_ms), int(end_ms)), covered):
        cur = gap_start
        while cur < gap_end:
            stop = min(gap_end, cur + step)
            written += upsert_funding_history(client.get_funding_history(c, cur, stop), db_path=db_path)
            covered = merge_ranges([*covered, (cur, stop)])
            cache_put("funding_coverage", c, covered, ttl_sec=_FOREVER_SEC, now_ts=0, db_path=db_path)
            cur = stop
    return written


def eligible_ranges(
    daily: pd.DataFrame,
    *,
    min_adv_usd: float,
    pad_days: int,
    start_ms: int,
) -> List[Range]:
    """Spans in which a coin's trailing 14d average dollar volume cleared `min_adv_usd`, padded.

    Uses only candles, so it decides which funding to download without reading any outcome.
    """
    if daily.empty:
        return []
    adv = (daily["close"].astype(float) * daily["volume"].astype(float)).rolling(14, min_periods=14).mean()
    opens = pd.to_numeric(daily["open_time_ms"], errors="coerce").to_numpy(dtype=np.int64)
    ok = adv.to_numpy(dtype=float) >= float(min_adv_usd)
    pad = int(pad_days) * DAY_MS
    spans = [(int(t) - pad, int(t) + DAY_MS + pad) for t, good in zip(opens, ok) if good]
    return [(max(a, int(start_ms)), b) for a, b in merge_ranges(spans) if b > int(start_ms)]


__all__ = ["eligible_ranges", "merge_ranges", "missing_ranges", "sync_candles", "sync_funding"]
