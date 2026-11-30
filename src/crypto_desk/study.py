"""Registered walk-forward study of the four playbooks (`docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md`).

`backfill` downloads history without computing any return; `run_study` reads it once.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Set

import pandas as pd

from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    cache_get,
    cache_put,
    load_funding_history,
    load_oi_snapshots,
    load_perp_candles,
)
from src.crypto_desk.feeds import fetch_bybit_oi_history
from src.crypto_desk.hyperliquid import (
    HyperliquidClient,
    PerpAssetContext,
    SpotAssetContext,
    match_spot_for_perp,
)
from src.crypto_desk.scanners import (
    PLAYBOOK_FUNDING_CARRY,
    PLAYBOOK_NEG_FUNDING_SQUEEZE,
    PLAYBOOK_OI_WASHOUT,
    PLAYBOOK_XSECT_MOMENTUM,
    drop_incomplete_bars,
)
from src.crypto_desk.sync import DAY_MS, eligible_ranges, sync_candles, sync_funding
from src.crypto_desk.validation import (
    WalkForwardReport,
    backtest_playbook,
    persist_validation_report,
)

STUDY_START_MS: int = int(dt.datetime(2024, 6, 13, tzinfo=dt.timezone.utc).timestamp() * 1000)
STUDY_END_MS: int = int(dt.datetime(2026, 11, 30, tzinfo=dt.timezone.utc).timestamp() * 1000)
OOS_START_MS: int = STUDY_START_MS + 203 * DAY_MS
MIN_ADV_USD: float = 5_000_000.0
TRAIN_DAYS, EMBARGO_DAYS, TEST_DAYS = 200, 3, 20
_PAD_DAYS = 8          # 72h of funding before an entry plus the longest directional hold
_CARRY_TAIL_DAYS = 22  # carry may hold 21 days after a coin stops being eligible
Progress = Callable[[str], None]


def price_matched_spot_coins(
    assets: Mapping[str, PerpAssetContext], spots: Sequence[SpotAssetContext]
) -> Set[str]:
    """Perps with a genuine Hyperliquid spot pair (same-ticker imposters excluded by price)."""
    return {c for c, a in assets.items() if match_spot_for_perp(c, spots, perp_px=a.mark_px) is not None}


def _study_candles(coin: str, interval: str, db_path: str) -> pd.DataFrame:
    df = load_perp_candles(coin, interval, start_ms=STUDY_START_MS, end_ms=STUDY_END_MS - 1, db_path=db_path)
    return drop_incomplete_bars(df, STUDY_END_MS) if not df.empty else df


def study_coins(coins: Sequence[str], *, db_path: str = DEFAULT_MARKET_DB_PATH) -> Dict[str, List[Any]]:
    """Coins that were ever eligible in the test blocks -> spans whose funding is needed."""
    out: Dict[str, List[Any]] = {}
    for c in coins:
        spans = eligible_ranges(
            _study_candles(c, "1d", db_path), min_adv_usd=MIN_ADV_USD, pad_days=_PAD_DAYS, start_ms=OOS_START_MS - 4 * DAY_MS
        )
        if spans:
            tail = (_CARRY_TAIL_DAYS - _PAD_DAYS) * DAY_MS
            out[c] = [(a, min(b + tail, STUDY_END_MS)) for a, b in spans if a < STUDY_END_MS]
    return out


def backfill(
    client: HyperliquidClient,
    coins: Sequence[str],
    *,
    now_ms: int,
    progress: Progress = lambda msg: None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Dict[str, Any]:
    """Resumable download of every input the study needs. Computes no outcome."""
    lookback = (now_ms - STUDY_START_MS) / DAY_MS + 1
    for i, c in enumerate(sorted(coins)):
        sync_candles(client, c, "1d", lookback_days=lookback, now_ms=now_ms, refresh_sec=6 * 3600, db_path=db_path)
        if i % 50 == 0:
            progress(f"daily candles {i}/{len(coins)}")
    spans = study_coins(coins, db_path=db_path)
    progress(f"{len(spans)} coins were eligible at some point in the test blocks")
    for i, c in enumerate(sorted(spans)):
        sync_candles(client, c, "4h", lookback_days=min(lookback, 830), now_ms=now_ms, refresh_sec=6 * 3600, db_path=db_path)
        if not cache_get("study_oi", c, ttl_override=10**9, now_ts=now_ms // 1000, db_path=db_path):
            days = int((STUDY_END_MS - OOS_START_MS) / DAY_MS) + 5
            got = fetch_bybit_oi_history(c, interval="4h", days=days, end_ms=STUDY_END_MS, max_pages=40, strict=True, db_path=db_path)
            cache_put("study_oi", c, {"rows": len(got)}, ttl_sec=10**9, now_ts=now_ms // 1000, db_path=db_path)
        for a, b in spans[c]:
            sync_funding(client, c, a, b, db_path=db_path)
        if i % 10 == 0:
            progress(f"4h candles, OI and funding {i}/{len(spans)}")
    return {"coins": len(coins), "eligible_coins": len(spans)}


def run_study(
    coins: Sequence[str],
    *,
    hl_spot_coins: Set[str],
    delisted: Set[str],
    persist: bool = True,
    db_path: str = DEFAULT_MARKET_DB_PATH,
) -> Dict[str, WalkForwardReport]:
    """Run the registered estimator over the cached history and store the scoreboard."""
    eligible = sorted(study_coins(coins, db_path=db_path))
    daily = {c: _study_candles(c, "1d", db_path) for c in sorted({*eligible, "BTC"})}
    intraday = {c: _study_candles(c, "4h", db_path) for c in eligible}
    funding = {c: load_funding_history(c, end_ms=STUDY_END_MS, db_path=db_path) for c in daily}
    oi: Dict[str, Any] = {}
    for c in eligible:
        df = load_oi_snapshots(c, venue="bybit", end_ms=STUDY_END_MS, db_path=db_path)
        if not df.empty:
            oi[c] = {"source": "bybit_proxy", "is_proxy": True, "df": df}

    common: Dict[str, Any] = dict(
        train_days=TRAIN_DAYS, test_days=TEST_DAYS, embargo_days=EMBARGO_DAYS, min_daily_dollar_vlm=MIN_ADV_USD
    )
    reports: Dict[str, WalkForwardReport] = {}
    for pid in (PLAYBOOK_XSECT_MOMENTUM, PLAYBOOK_FUNDING_CARRY, PLAYBOOK_OI_WASHOUT, PLAYBOOK_NEG_FUNDING_SQUEEZE):
        candles = intraday if pid == PLAYBOOK_OI_WASHOUT else daily
        rep = backtest_playbook(
            pid,
            {c: df for c, df in candles.items() if not df.empty},
            funding,
            oi_by_coin=oi,
            playbook_kwargs={"hl_spot_coins": hl_spot_coins} if pid == PLAYBOOK_FUNDING_CARRY else None,
            # Delisted coins are in the sample, so survivorship no longer caps the tier; the missing
            # forward confirmation still does.
            survivorship_caveat=not bool(delisted & set(candles)),
            **common,
        )
        reports[pid] = rep
        if persist:
            persist_validation_report(rep, db_path=db_path)
    return reports


__all__ = [
    "MIN_ADV_USD", "OOS_START_MS", "STUDY_END_MS", "STUDY_START_MS", "backfill", "price_matched_spot_coins",
    "run_study", "study_coins",
]
