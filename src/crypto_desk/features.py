"""Microstructure features for one Hyperliquid perp, shared by the live scanners and the registered backtest.

Every function is pure and point-in-time: it reads nothing after `asof_ms`. A feature that cannot be computed is
None and named in `missing`; it is never filled, interpolated or carried forward. The two trigger rules at the end
live here so the rule that is scanned is, line for line, the rule that was tested.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.hyperliquid import L2BookSnapshot, PerpAssetContext, PredictedFundingQuote
from src.crypto_desk.pricing import FeeSchedule, HOURS_PER_YEAR, estimate_book_fill

HOUR_MS = 3_600_000
DAY_MS = 86_400_000

FUNDING_WINDOW_DAYS: int = 30
MIN_FUNDING_PRINTS: int = 480                # two thirds of 30 days of hourly prints
FUNDING_MAX_STALENESS_HOURS: float = 3.0     # a history that stops earlier than this says nothing about now
# Hyperliquid funding rests at one value for days, so a tiny change over a tiny deviation would read as extreme.
# 0.00025% an hour is about 2.2% a year: less than that is not crowding.
FUNDING_STD_FLOOR_HOURLY: float = 2.5e-6
NEUTRAL_FUNDING_HOURLY: float = 1.25e-5      # the interest-rate baseline longs pay when nobody is crowded
OI_WINDOW_HOURS: float = 24.0
OI_MAX_STALENESS_HOURS: float = 6.0
OI_MATCH_HOURS: float = 5.0
RANGE_BARS: int = 24
ATR_PERIOD: int = 14
BOOK_LEVELS: int = 5
CEX_VENUES: Tuple[str, ...] = ("BinPerp", "BybitPerp")

# Registered trigger thresholds (docs/PREREG_CRYPTO_MICROSTRUCTURE_SCANNER.md)
SQUEEZE_MIN_ABS_Z: float = 2.0
SQUEEZE_MIN_OI_CHANGE: float = 0.10
SQUEEZE_MAX_RANGE_ATR: float = 1.5
CARRY_MIN_STABILITY: float = 0.80            # predicted (or recent) funding over current funding
CARRY_MAX_BREAKEVEN_HOURS: float = 36.0
CARRY_HURDLE_APR: float = 0.045


# ── Funding ───────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class FundingStats:
    mean_hourly: float
    std_hourly: float
    z: float
    prints: int


def funding_prints(df: Optional[pd.DataFrame], *, start_ms: int, end_ms: int) -> Tuple[np.ndarray, np.ndarray]:
    """Hourly-normalized funding prints in `(start_ms, end_ms]` as `(hour_ms, rate)` arrays.

    Prints are stamped a few milliseconds after the hour, so times are rounded to the hour they settle.
    """
    none: Tuple[np.ndarray, np.ndarray] = (np.array([], dtype=np.int64), np.array([], dtype=float))
    if df is None or df.empty or "time_ms" not in df.columns or "funding_rate" not in df.columns:
        return none
    ts = (pd.to_numeric(df["time_ms"], errors="coerce") / HOUR_MS).round() * HOUR_MS
    rate = pd.to_numeric(df["funding_rate"], errors="coerce")
    if "interval_hours" in df.columns:
        rate = rate / pd.to_numeric(df["interval_hours"], errors="coerce")
    ok = ts.notna() & np.isfinite(rate.to_numpy(dtype=float)) & (ts > start_ms) & (ts <= end_ms)
    if not bool(ok.any()):
        return none
    s = pd.Series(rate[ok].to_numpy(dtype=float), index=ts[ok].astype("int64").to_numpy())
    s = s[~s.index.duplicated(keep="last")].sort_index()
    return s.index.to_numpy(dtype=np.int64), s.to_numpy(dtype=float)


def zscore(current_hourly: float, history_hourly: np.ndarray) -> Optional[FundingStats]:
    """Current hourly funding against its trailing mean and standard deviation, with the deviation floored."""
    if len(history_hourly) < MIN_FUNDING_PRINTS or not math.isfinite(current_hourly):
        return None
    mean, std = float(np.mean(history_hourly)), float(np.std(history_hourly, ddof=1))
    return FundingStats(
        mean_hourly=mean, std_hourly=std, prints=len(history_hourly),
        z=(float(current_hourly) - mean) / max(std, FUNDING_STD_FLOOR_HOURLY),
    )


def funding_stats(current_hourly: float, df: Optional[pd.DataFrame], *, asof_ms: int) -> Optional[FundingStats]:
    """30-day z-score of the current rate. Needs two thirds of the window, up to date; otherwise unavailable."""
    return zscore(current_hourly, recent_prints(df, asof_ms=asof_ms))


def recent_prints(df: Optional[pd.DataFrame], *, asof_ms: int) -> np.ndarray:
    """Hourly prints of the last 30 days, or none when the history stops more than three hours ago."""
    ts, rates = funding_prints(df, start_ms=asof_ms - FUNDING_WINDOW_DAYS * DAY_MS, end_ms=asof_ms)
    if len(ts) == 0 or asof_ms - int(ts[-1]) > FUNDING_MAX_STALENESS_HOURS * HOUR_MS:
        return np.array([], dtype=float)
    return rates


def recent_funding_ratio(rates: np.ndarray) -> Optional[float]:
    """Mean of the last 3 prints over the mean of the 24 before them: below 1 means funding is fading."""
    if len(rates) < 27:
        return None
    base = float(np.mean(rates[-27:-3]))
    return float(np.mean(rates[-3:])) / base if base > 0.0 else None


def cross_venue_spreads(
    quotes: Optional[Mapping[str, PredictedFundingQuote]]
) -> Tuple[Optional[float], Dict[str, float]]:
    """Predicted Hyperliquid APR minus each CEX, and minus their mean. Every rate is normalized by its own interval."""
    hl = (quotes or {}).get("HlPerp")
    if hl is None:
        return None, {}
    by_venue = {
        v: (hl.funding_rate_hourly - quotes[v].funding_rate_hourly) * HOURS_PER_YEAR
        for v in CEX_VENUES if quotes is not None and v in quotes
    }
    return (sum(by_venue.values()) / len(by_venue) if by_venue else None), by_venue


# ── Carry break-even ──────────────────────────────────────────────────────

def round_trip_cost_bps(fees: Optional[FeeSchedule] = None) -> Dict[str, float]:
    """Fee-only round trips. At Tier 0: 11 bps spot plus perp resting, 3 bps perp resting, 9 bps perp crossing."""
    f = fees if fees is not None else FeeSchedule()
    return {
        "spot_perp_maker": (f.perp_round_trip("maker_alo") + f.spot_round_trip("maker_alo")) * 10_000.0,
        "perp_maker": f.perp_round_trip("maker_alo") * 10_000.0,
        "perp_taker": f.perp_round_trip("taker") * 10_000.0,
    }


def breakeven_hours(hourly_rate: Optional[float], fees: Optional[FeeSchedule] = None) -> Dict[str, Optional[float]]:
    """Hours of funding at this rate that repay each round trip. A rate of zero or less never repays it."""
    out: Dict[str, Optional[float]] = {}
    for name, bps in round_trip_cost_bps(fees).items():
        ok = hourly_rate is not None and math.isfinite(hourly_rate) and hourly_rate > 0.0
        out[name] = bps / 10_000.0 / float(hourly_rate or 0.0) if ok else None
    return out


# ── Open interest and range ───────────────────────────────────────────────

def oi_change(series: Optional[pd.Series], *, asof_ms: int, hours: float = OI_WINDOW_HOURS) -> Optional[float]:
    """Fractional change in contracts open over `hours`, or None when either end is not a real observation."""
    if series is None or len(series) < 2:
        return None
    asof = pd.Timestamp(int(asof_ms), unit="ms", tz="UTC")
    past = series[series.index <= asof]
    if past.empty or asof - past.index[-1] > pd.Timedelta(hours=OI_MAX_STALENESS_HOURS):
        return None
    target = past.index[-1] - pd.Timedelta(hours=hours)
    before = past[past.index <= target]
    if before.empty or target - before.index[-1] > pd.Timedelta(hours=OI_MATCH_HOURS):
        return None
    then, now = float(before.iloc[-1]), float(past.iloc[-1])
    return now / then - 1.0 if then > 0.0 and now > 0.0 else None


@dataclass(frozen=True)
class RangeStats:
    high: float
    low: float
    range_frac: float        # 24h high minus low, over the price
    atr_frac: float          # 14-day average true range, over the price
    ratio: float             # range over ATR


def range_stats(
    hourly: Optional[pd.DataFrame], atr_daily: Optional[float], *, asof_ms: int, px: float
) -> Optional[RangeStats]:
    """High-low range of the last 24 completed hourly bars against the 14-day ATR. Every bar must be present."""
    if hourly is None or hourly.empty or atr_daily is None or not (atr_daily > 0.0 and px > 0.0):
        return None
    opens = pd.to_numeric(hourly["open_time_ms"], errors="coerce")
    last_open = (int(asof_ms) // HOUR_MS - 1) * HOUR_MS
    win = hourly[(opens > last_open - RANGE_BARS * HOUR_MS) & (opens <= last_open)]
    if len(win) < RANGE_BARS:
        return None
    high, low = max(float(win["high"].max()), px), min(float(win["low"].min()), px)
    return RangeStats(
        high=high, low=low, range_frac=(high - low) / px, atr_frac=atr_daily / px, ratio=(high - low) / atr_daily
    )


# ── Order book ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class BookFeatures:
    target_notional_usd: float
    mid_px: Optional[float]
    spread_bps: Optional[float]
    bid_depth_usd: float
    ask_depth_usd: float
    imbalance: Optional[float]               # (bid - ask) / (bid + ask) over the top five levels, -1 to +1
    buy_slippage_bps: Optional[float]        # None when the top five levels cannot fill the target
    sell_slippage_bps: Optional[float]

    def slippage_bps(self, side: str) -> Optional[float]:
        """Cost of crossing the book to open a long (buy) or a short or carry (sell)."""
        return self.buy_slippage_bps if side == "long" else self.sell_slippage_bps


def book_features(
    book: Optional[L2BookSnapshot], target_notional_usd: float, *, levels: int = BOOK_LEVELS
) -> Optional[BookFeatures]:
    """Depth, imbalance and slippage for a target size using only the top `levels` of each side."""
    if book is None or not book.bids or not book.asks:
        return None
    bids, asks = book.bids[:levels], book.asks[:levels]
    buy = estimate_book_fill(bids, asks, "buy", target_notional_usd)
    if buy.mid_px <= 0.0:                    # crossed book: no price in it can be trusted
        return None
    sell = estimate_book_fill(bids, asks, "sell", target_notional_usd)
    bid_usd, ask_usd = sum(p * q for p, q in bids), sum(p * q for p, q in asks)
    return BookFeatures(
        target_notional_usd=float(target_notional_usd), mid_px=buy.mid_px, spread_bps=buy.spread_bps,
        bid_depth_usd=bid_usd, ask_depth_usd=ask_usd,
        imbalance=(bid_usd - ask_usd) / (bid_usd + ask_usd) if bid_usd + ask_usd > 0.0 else None,
        buy_slippage_bps=buy.slippage_from_mid_bps if buy.fully_filled else None,
        sell_slippage_bps=sell.slippage_from_mid_bps if sell.fully_filled else None,
    )


# ── One coin ──────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class MicroFeatures:
    coin: str
    asof_ms: int
    funding_hourly: float
    funding: Optional[FundingStats]
    funding_ratio: Optional[float]           # last 3 prints over the 24 before them
    predicted_hourly: Optional[float]
    predicted_ratio: Optional[float]         # predicted over current funding
    cross_venue_spread_apr: Optional[float]
    spread_by_venue_apr: Dict[str, float]
    breakeven_hours: Dict[str, Optional[float]]
    oi_change_24h: Optional[float]
    oi_source: str
    oi_is_proxy: bool
    range_24h: Optional[RangeStats]
    compression: Optional[float]             # OI change per unit of range: leverage building without movement
    book: Optional[BookFeatures] = None
    missing: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def funding_z(self) -> Optional[float]:
        return self.funding.z if self.funding is not None else None


def build_features(
    asset: PerpAssetContext,
    *,
    asof_ms: int,
    funding_df: Optional[pd.DataFrame] = None,
    predicted: Optional[Mapping[str, PredictedFundingQuote]] = None,
    oi_series: Optional[pd.Series] = None,
    oi_source: str = "unavailable",
    oi_is_proxy: bool = False,
    hourly: Optional[pd.DataFrame] = None,
    atr_daily: Optional[float] = None,
    book: Optional[L2BookSnapshot] = None,
    target_notional_usd: float = 10_000.0,
    fees: Optional[FeeSchedule] = None,
) -> MicroFeatures:
    rates = recent_prints(funding_df, asof_ms=asof_ms)
    stats = zscore(asset.funding_hourly, rates)
    hl = (predicted or {}).get("HlPerp")
    pred = hl.funding_rate_hourly if hl is not None else None
    spread, by_venue = cross_venue_spreads(predicted)
    chg = oi_change(oi_series, asof_ms=asof_ms)
    rng = range_stats(hourly, atr_daily, asof_ms=asof_ms, px=asset.mark_px)
    top = book_features(book, target_notional_usd)
    gaps: List[str] = [name for name, value in (
        ("funding_history_30d", stats), ("predicted_funding", pred), ("cross_venue_funding", spread), ("oi_24h", chg),
        ("range_24h", rng), ("l2_book", top),
    ) if value is None]
    return MicroFeatures(
        coin=asset.coin, asof_ms=int(asof_ms), funding_hourly=asset.funding_hourly, funding=stats,
        funding_ratio=recent_funding_ratio(rates), predicted_hourly=pred,
        predicted_ratio=pred / asset.funding_hourly if pred is not None and asset.funding_hourly > 0.0 else None,
        cross_venue_spread_apr=spread, spread_by_venue_apr=by_venue,
        breakeven_hours=breakeven_hours(pred if pred is not None else asset.funding_hourly, fees),
        oi_change_24h=chg, oi_source=oi_source, oi_is_proxy=oi_is_proxy, range_24h=rng,
        compression=chg / max(rng.ratio, 0.1) if chg is not None and rng is not None else None,
        book=top, missing=tuple(gaps),
    )


def book_row(coin: str, ts_ms: int, b: BookFeatures) -> Dict[str, Any]:
    """Row for `book_snapshots`: the forward record that lets book skew be tested later."""
    return {
        "coin": coin, "ts_ms": int(ts_ms), "mid_px": b.mid_px, "spread_bps": b.spread_bps,
        "bid_depth_usd": b.bid_depth_usd, "ask_depth_usd": b.ask_depth_usd, "imbalance": b.imbalance,
        "target_notional_usd": b.target_notional_usd, "buy_slippage_bps": b.buy_slippage_bps,
        "sell_slippage_bps": b.sell_slippage_bps,
    }


# ── Registered triggers ───────────────────────────────────────────────────

def squeeze_side(
    *, z: Optional[float], funding_hourly: float, oi_change_24h: Optional[float], range_atr: Optional[float]
) -> Optional[str]:
    """Side that fades the crowd, or None.

    Longs are crowded when funding is at least two deviations above its 30-day mean and above the neutral rate;
    shorts when it is two below and negative. Open interest must be up 10% in 24h inside a range below 1.5 ATR.
    """
    if z is None or oi_change_24h is None or range_atr is None:
        return None
    if oi_change_24h < SQUEEZE_MIN_OI_CHANGE or range_atr >= SQUEEZE_MAX_RANGE_ATR:
        return None
    if z >= SQUEEZE_MIN_ABS_Z and funding_hourly > NEUTRAL_FUNDING_HOURLY:
        return "short"
    if z <= -SQUEEZE_MIN_ABS_Z and funding_hourly < 0.0:
        return "long"
    return None


def skew_confirms(side: str, imbalance: Optional[float]) -> Optional[bool]:
    """Does the book lean against the crowd? Offers outweigh bids against crowded longs, and the reverse."""
    if imbalance is None:
        return None
    return imbalance < 0.0 if side == "short" else imbalance > 0.0


def carry_is_persistent(ratio: Optional[float]) -> Optional[bool]:
    """Funding is stable or rising when it keeps at least 80% of its reference level."""
    return None if ratio is None else ratio >= CARRY_MIN_STABILITY


__all__ = [
    "BookFeatures", "CARRY_HURDLE_APR", "CARRY_MAX_BREAKEVEN_HOURS", "CARRY_MIN_STABILITY", "FundingStats",
    "MicroFeatures", "NEUTRAL_FUNDING_HOURLY", "RangeStats", "SQUEEZE_MAX_RANGE_ATR", "SQUEEZE_MIN_ABS_Z",
    "SQUEEZE_MIN_OI_CHANGE", "book_features", "book_row", "breakeven_hours", "build_features", "carry_is_persistent",
    "cross_venue_spreads", "funding_prints", "funding_stats", "oi_change", "range_stats", "recent_funding_ratio",
    "recent_prints", "round_trip_cost_bps", "skew_confirms", "squeeze_side", "zscore",
]
