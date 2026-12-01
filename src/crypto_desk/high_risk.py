"""High-risk paper bets: a fixed small stake on a volatile coin that can win several times itself or lose all of it.

No rule behind the directions has passed a test. They follow the last seven days and are labelled unproven, so without
an edge every bet is expected to lose its trading costs. The isolated margin plus the entry fee equals the stake, so
liquidation cannot take more than that.
"""
from __future__ import annotations

import math
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.hyperliquid import PerpAssetContext
from src.crypto_desk.pricing import FeeSchedule, isolated_liquidation_price, oracle_ratio, realized_vol_annualized
from src.crypto_desk.scanners import estimate_conservative_slippage_bps

STAKE_USD = 100.0
MAX_OPEN = 3
HOLD_HOURS = 72.0
HOLD_DAYS = 3
MAX_LEVERAGE = 10.0
MAX_P_LIQ = 0.40
TARGET_MULT = 3.0           # target distance as a multiple of the liquidation distance: rare, large wins
MIN_HISTORY_DAYS = 60
MIN_RV = 0.60               # annualized 20-day volatility; a calmer coin is not a high-risk bet
MAX_LISTED = 5
VOL_STRESS = 1.25           # fat tails: the model uses this multiple of measured volatility
LEVERAGE_STEPS: Tuple[float, ...] = (10.0, 8.0, 6.0, 5.0, 4.0, 3.0, 2.0)
NOTE = (
    "Unproven. The direction is the last seven days, which no test supports. Most bets end when the 72 hours run out, not at "
    "the target, and without an edge each one is expected to lose its costs. The most a bet can lose is its stake."
)


@dataclass(frozen=True)
class HighRiskBet:
    bet_id: str
    coin: str
    side: str
    created_ms: int
    entry_px: float
    leverage: float
    stake_usd: float
    margin_usd: float
    notional_usd: float
    entry_fee_usd: float
    liq_px: float
    liq_dist_frac: float
    target_px: float
    win_usd: float
    loss_usd: float
    cost_usd: float
    ev_no_edge_usd: float
    p_liq_72h: float
    p_target_72h: float
    rv20: float
    ret_7d: float
    funding_apr: float
    taker_fee: float
    slippage_bps: float
    evidence: str
    why: str


def _adverse_windows(daily: pd.DataFrame, side: str) -> np.ndarray:
    """Worst move against the position within three days of each historical close, as a fraction."""
    c = daily["close"].to_numpy(dtype=float)
    ext = daily["low" if side == "long" else "high"].to_numpy(dtype=float)
    if len(c) <= HOLD_DAYS:
        return np.empty(0)
    windows = np.lib.stride_tricks.sliding_window_view(ext[1:], HOLD_DAYS)
    worst = windows.min(axis=1) if side == "long" else windows.max(axis=1)
    base = c[:len(worst)]
    return (base - worst) / base if side == "long" else (worst - base) / base


def liquidation_chance(daily: pd.DataFrame, side: str, liq_dist: float) -> float:
    """Chance of touching a level `liq_dist` away within 72 hours: the worse of history and a stressed-vol model."""
    adverse = _adverse_windows(daily, side)
    history = float((adverse >= liq_dist).mean()) if len(adverse) else 1.0
    rv = realized_vol_annualized(daily["close"].astype(float).tolist(), window=20)
    if rv is None or not math.isfinite(rv) or rv <= 0.0:
        return 1.0
    sd = VOL_STRESS * rv * math.sqrt(HOLD_DAYS / 365.0)
    z = liq_dist / sd
    return min(1.0, max(history, math.erfc(z / math.sqrt(2.0))))


def _target_chance(daily: pd.DataFrame, side: str, liq_dist: float, target_dist: float) -> float:
    """Share of historical three-day windows that reached the target without first touching the liquidation level."""
    c = daily["close"].to_numpy(dtype=float)
    hi, lo = daily["high"].to_numpy(dtype=float), daily["low"].to_numpy(dtype=float)
    n = len(c) - HOLD_DAYS
    wins = 0
    for i in range(max(0, n)):
        for j in range(i + 1, i + 1 + HOLD_DAYS):
            up, down = hi[j] / c[i] - 1.0, 1.0 - lo[j] / c[i]
            good, bad = (up, down) if side == "long" else (down, up)
            if bad >= liq_dist:      # the same day counts against the bet
                break
            if good >= target_dist:
                wins += 1
                break
    return wins / n if n > 0 else 0.0


def build_bet(
    asset: PerpAssetContext,
    daily: pd.DataFrame,
    side: str,
    *,
    now_ms: int,
    entry_px: Optional[float] = None,
    fees: Optional[FeeSchedule] = None,
    max_leverage: float = MAX_LEVERAGE,
) -> Optional[HighRiskBet]:
    """The largest leverage whose 72-hour liquidation chance stays under the limit, or None when no leverage does."""
    df = daily.dropna(subset=["open", "high", "low", "close"])
    if len(df) < MIN_HISTORY_DAYS:
        return None
    closes = df["close"].astype(float)
    rv = realized_vol_annualized(closes.tolist(), window=20)
    if rv is None or not math.isfinite(rv) or rv <= 0.0:
        return None
    px = float(entry_px if entry_px is not None else asset.mark_px)
    fee = (fees if fees is not None else FeeSchedule()).effective_perp_taker
    long = side == "long"
    cap = min(MAX_LEVERAGE, float(max_leverage), float(asset.max_leverage))
    for lev in LEVERAGE_STEPS:
        if lev > cap:
            continue
        margin = STAKE_USD / (1.0 + lev * fee)
        notional = margin * lev
        liq = isolated_liquidation_price(
            px, side, lev, notional_usd=notional, margin_table=asset.margin_table, max_leverage=asset.max_leverage,
            taker_close_fee=fee,
        )
        dist = float(liq.liq_dist_frac)
        if dist <= 0.0 or (not long and dist >= 1.0):
            continue
        p_liq = liquidation_chance(df, side, dist)
        if p_liq > MAX_P_LIQ:
            continue
        target_dist = TARGET_MULT * dist
        if not long and target_dist >= 1.0:
            target_dist = 0.95
        target_px = px * (1.0 + target_dist) if long else px * (1.0 - target_dist)
        slip = max(float(x) for x in estimate_conservative_slippage_bps(asset, notional)[:2])
        hourly = float(asset.funding_hourly) * (1.0 if long else -1.0)
        funding = max(0.0, hourly) * HOLD_HOURS * notional * oracle_ratio(asset.oracle_px, px)
        entry_fee = notional * fee
        cost = entry_fee + notional * (1.0 + target_dist) * fee + notional * 2.0 * slip / 10_000.0 + funding
        ret7 = float(closes.iloc[-1] / closes.iloc[-8] - 1.0)
        return HighRiskBet(
            bet_id=f"H-{uuid.uuid4().hex[:10]}", coin=asset.coin, side=side, created_ms=int(now_ms), entry_px=px, leverage=lev,
            stake_usd=STAKE_USD, margin_usd=margin, notional_usd=notional, entry_fee_usd=entry_fee, liq_px=float(liq.liq_px),
            liq_dist_frac=dist, target_px=target_px, win_usd=notional * target_dist - entry_fee - notional * (target_px / px) * fee,
            loss_usd=STAKE_USD, cost_usd=cost, ev_no_edge_usd=-cost, p_liq_72h=p_liq,
            p_target_72h=_target_chance(df, side, dist, target_dist), rv20=float(rv), ret_7d=ret7,
            funding_apr=float(asset.funding_apr_simple), taker_fee=fee, slippage_bps=slip, evidence="unproven",
            why=f"{ret7 * 100:+.0f}% in seven days, {rv * 100:.0f}% yearly volatility",
        )
    return None


def find_bets(
    assets: Mapping[str, PerpAssetContext], daily: Mapping[str, pd.DataFrame], *, now_ms: int,
    fees: Optional[FeeSchedule] = None, max_leverage: float = MAX_LEVERAGE,
) -> Dict[str, List[HighRiskBet]]:
    """The wildest coins that have enough history, split by the sign of the last seven days."""
    ranked: List[Tuple[float, str, float]] = []
    for coin, df in daily.items():
        if coin not in assets or len(df) < MIN_HISTORY_DAYS:
            continue
        closes = df["close"].astype(float)
        rv = realized_vol_annualized(closes.tolist(), window=20)
        base = float(closes.iloc[-8])
        if rv is not None and math.isfinite(rv) and rv >= MIN_RV and base > 0.0:
            ranked.append((float(rv), coin, float(closes.iloc[-1]) / base - 1.0))
    out: Dict[str, List[HighRiskBet]] = {"longs": [], "shorts": []}
    for _, coin, ret7 in sorted(ranked, key=lambda x: (-x[0], x[1])):
        side = "long" if ret7 > 0.0 else "short" if ret7 < 0.0 else None
        if side is None or len(out[f"{side}s"]) >= MAX_LISTED:
            continue
        bet = build_bet(assets[coin], daily[coin], side, now_ms=now_ms, fees=fees, max_leverage=max_leverage)
        if bet is not None:
            out[f"{side}s"].append(bet)
    return out


def section(found: Mapping[str, List[HighRiskBet]], open_rows: Any, summary: Mapping[str, Any]) -> Dict[str, Any]:
    """JSON-ready view of the section, its limits and its own results."""
    import dataclasses

    return {
        "note": NOTE, "stake_usd": STAKE_USD, "max_open": MAX_OPEN, "hold_hours": HOLD_HOURS,
        "longs": [dataclasses.asdict(b) for b in found.get("longs", [])],
        "shorts": [dataclasses.asdict(b) for b in found.get("shorts", [])],
        "open": list(open_rows), "summary": dict(summary),
    }


__all__ = [
    "HOLD_HOURS", "HighRiskBet", "MAX_LEVERAGE", "MAX_LISTED", "MAX_OPEN", "MAX_P_LIQ", "NOTE", "STAKE_USD", "build_bet",
    "find_bets", "liquidation_chance", "section",
]
