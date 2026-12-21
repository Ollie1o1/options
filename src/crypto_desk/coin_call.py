"""Coin call: a plain lean for BTC, ETH or SOL with a size that follows its evidence.

The lean is the registered trend rule in `docs/PREREG_CRYPTO_BTC_TREND_20261130.md`. It is not a forecast, and the option
odds shown next to it are market prices (risk-neutral), not a forecast either. Missing data gives no lean or no odds.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

from src.crypto_desk import intermarket as im
from src.crypto_desk.hyperliquid import PerpAssetContext
from src.crypto_desk.pred_bridge import DeribitSurface, gbm_one_touch_lower, gbm_one_touch_upper
from src.crypto_desk.scanners import compute_atr

COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL")
RET_DAYS, SMA_DAYS = 28, 100
STOP_ATR, HOLD_DAYS = 2.0, 7
DAY_MS = 86_400_000
READ_DATE = "2027-06-01"      # was 2028-01-03; no read waits past 2027-06-01 (docs/AMENDMENT_SEQUENTIAL_READS_20261216.md)
# Sides whose registered history test supports the larger size. ETH short also met the letter of its rule, on an average
# of +0.03% a trade, and is kept at the smaller size (docs/RESULT_CRYPTO_ETH_TREND_20261130.md).
SUPPORTED = frozenset({("BTC", "long"), ("ETH", "long")})
RISK_SUPPORTED, RISK_WEAK = 1.0, 0.5         # percent of bankroll lost at the stop, fixed in the registration
_MONDAY_MS = 4 * DAY_MS                      # 1970-01-05 was a Monday


_EVIDENCE: Dict[Tuple[str, str], str] = {
    ("BTC", "long"): "Supported on Bitcoin 2014 to 2019 only. Whether it still works is not known.",
    ("BTC", "short"): "Weak: short calls did not pay in the 2014 to 2019 Bitcoin test.",
    ("ETH", "long"): "Supported on 2016 to 2019 data, when ETH moved with Bitcoin. Whether it still works is not known.",
    ("ETH", "short"): "Weak: short calls earned almost nothing in the 2016 to 2019 ETH test.",
}


@dataclass(frozen=True)
class Lean:
    side: Optional[str]
    ret28: Optional[float] = None
    vs_sma100: Optional[float] = None
    sma100: Optional[float] = None
    close_28: Optional[float] = None


@dataclass(frozen=True)
class Odds:
    p_below: float
    sd_frac: float
    p_touch_stop: Optional[float]


@dataclass(frozen=True)
class CoinCall:
    coin: str
    asof_ms: int
    price: float
    side: Optional[str]
    evidence: str                    # supported / weak / none
    evidence_text: str
    headline: str
    risk_pct: float
    risk_usd: float
    stop_px: Optional[float]
    stop_frac: Optional[float]
    hold_days: int
    flip_px: Optional[float]
    ret28: Optional[float]
    vs_sma100: Optional[float]
    funding_apr: float
    odds: Optional[Odds]
    halved_for: Optional[str]
    reasons_for: Tuple[str, ...]
    reasons_against: Tuple[str, ...]


def lean(closes: Union[Sequence[float], np.ndarray]) -> Lean:
    """Long when the 28-day return and the gap to the 100-day average are both positive, short when both are negative."""
    c = np.asarray(closes, dtype=float)
    if len(c) < SMA_DAYS or not np.isfinite(c[-SMA_DAYS:]).all() or (c[-SMA_DAYS:] <= 0.0).any():
        return Lean(None)
    base, sma, last = float(c[-1 - RET_DAYS]), float(c[-SMA_DAYS:].mean()), float(c[-1])
    r, d = last / base - 1.0, last / sma - 1.0
    side = "long" if r > 0.0 and d > 0.0 else "short" if r < 0.0 and d < 0.0 else None
    return Lean(side, r, d, sma, base)


def log_week(now_ms: int) -> Optional[int]:
    """Start of the UTC week when `now_ms` is inside its first 24 hours, else None."""
    since = (now_ms - _MONDAY_MS) % (7 * DAY_MS)
    return now_ms - since if since < DAY_MS else None


def _completed(daily: pd.DataFrame, now_ms: int) -> Optional[pd.DataFrame]:
    """The last 100 closed daily bars, or None when any is missing or the history is behind."""
    need = list(range(now_ms - now_ms % DAY_MS - SMA_DAYS * DAY_MS, now_ms - now_ms % DAY_MS, DAY_MS))
    if daily.empty:
        return None
    got = daily.drop_duplicates("open_time_ms", keep="last").set_index("open_time_ms").reindex(pd.Index(need, name="open_time_ms"))
    return None if bool(got[["open", "high", "low", "close"]].isna().to_numpy().any()) else got.reset_index()


def rule_lean(daily: pd.DataFrame, now_ms: int, price: float) -> Tuple[Lean, Optional[float]]:
    """The registered lean and its stop distance as a fraction of `price`, exactly as `build_call` derives them.

    Uses the last 100 completed daily bars (no lean when any is missing or the history is behind) and a stop
    STOP_ATR x ATR(14) away. Without an ATR or a usable price there is no lean, as in `build_call`; the 28-day and
    100-day readings are still returned whenever the 100 bars are complete, and the stop is then None.
    """
    bars = _completed(daily, now_ms)
    if bars is None:
        return Lean(None), None
    got = lean(bars["close"].to_numpy(dtype=float))
    atr = compute_atr(bars, 14)
    usable = (
        math.isfinite(price) and price > 0.0 and atr is not None and math.isfinite(atr) and atr > 0.0
        and (got.side != "long" or STOP_ATR * atr < price)
    )
    if got.side is None or not usable or atr is None:
        return replace(got, side=None), None
    return got, STOP_ATR * atr / price


def _flip_price(closes: np.ndarray, side: str) -> float:
    """The next daily close beyond which the lean goes away."""
    a, b = float(closes[-RET_DAYS]), float(closes[-(SMA_DAYS - 1):].mean())
    return max(a, b) if side == "long" else min(a, b)


_NAMES = {"BTC": "Bitcoin", "ETH": "ETH"}
_NO_SHORT = {"BTC": "Shorting is not the tested answer: short calls lost slightly in the 2014 to 2019 test.",
             "ETH": "Shorting is not the tested answer: short calls earned almost nothing in the 2016 to 2019 test."}


def trend_call(coin: str, daily: Optional[pd.DataFrame], *, now_ms: int, price: float) -> Dict[str, Any]:
    """The registered long-only answer for BTC or ETH in plain words: hold on paper or stay in cash, and what changes it.

    The same lean as `rule_lean` and the paper record. The rule decides on Sunday's completed daily bar (UTC), so a
    change during the week is only a preview.
    """
    name = _NAMES.get(coin, coin)
    base: Dict[str, Any] = {"coin": coin, "name": name, "price": price, "change_px": None, "ret28": None, "vs_sma100": None}
    bars = _completed(daily, now_ms) if daily is not None else None
    if bars is None:
        return {**base, "state": "UNAVAILABLE", "headline": f"{name}: no reading",
                "why": "A daily bar is missing or late, so the rule cannot be read.", "change": ""}
    got, _stop = rule_lean(bars, now_ms, price)
    r, v = float(got.ret28 or 0.0), float(got.vs_sma100 or 0.0)
    flip = _flip_price(bars["close"].to_numpy(dtype=float), "long")
    why = (f"{abs(r) * 100:.0f}% {'up' if r >= 0 else 'down'} over 28 days and {abs(v) * 100:.0f}% "
           f"{'above' if v >= 0 else 'below'} its 100-day average.")
    out = {**base, "change_px": flip, "ret28": got.ret28, "vs_sma100": got.vs_sma100}
    if got.side == "long":
        return {**out, "state": "LONG", "headline": f"{name}: trend is up, paper long",
                "why": f"{why} Both must be up for the tested rule to hold it.",
                "change": f"Back to cash if Sunday's close (UTC) is below about {flip:,.0f}."}
    if r > 0.0 and v > 0.0:
        return {**out, "state": "UNAVAILABLE", "headline": f"{name}: no reading", "change": "",
                "why": f"{why} Both are up, but the stop distance cannot be measured, so there is nothing to size."}
    gap = f", {flip / price - 1.0:+.0%} from here" if price > 0 else ""
    return {**out, "state": "CASH", "headline": f"{name}: stay in cash",
            "why": f"{why} The tested rule buys only when both are up."
                   + (f" {_NO_SHORT[coin]}" if (r < 0 and v < 0 and coin in _NO_SHORT) else ""),
            "change": f"Turns to a paper long if Sunday's close (UTC) is above about {flip:,.0f}{gap}. The level moves a little each day."}


def _odds(surface: Optional[DeribitSurface], price: float, stop_px: Optional[float]) -> Optional[Odds]:
    if surface is None:
        return None
    t = HOLD_DAYS / 365.0
    try:
        p_above, info = surface.prob_above_exact(t, price)
        # A 7-day figure is only read between listed expiries, never extended past them
        if info["interpolation_mode"] not in ("EXACT_EXPIRY", "INTERPOLATED") or float(info["iv"]) <= 0.0:
            return None
        iv = float(surface.interpolated_variance(t, float(info["forward_px"]))[4])
        touch: Optional[float] = None
        if stop_px is not None:
            stop_iv = float(surface.interpolated_variance(t, stop_px)[4])
            fn = gbm_one_touch_lower if stop_px < price else gbm_one_touch_upper
            touch = fn(price, stop_px, stop_iv, t)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    values = [p_above, iv] + ([touch] if touch is not None else [])
    return Odds(1.0 - p_above, iv * math.sqrt(t), touch) if all(math.isfinite(v) for v in values) else None


def _pct(x: float, d: int = 0) -> str:
    return f"{x * 100:+.{d}f}%"


def build_call(
    coin: str, daily: pd.DataFrame, asset: PerpAssetContext, *, now_ms: int, surface: Optional[DeribitSurface],
    held: Sequence[Tuple[str, str]], bankroll_usd: float,
    intermarket: Optional[Mapping[str, Any]] = None,
) -> CoinCall:
    price = float(asset.mark_px)
    bars = _completed(daily, now_ms)
    closes = bars["close"].to_numpy(dtype=float) if bars is not None else np.empty(0)
    got = lean(closes)
    atr = compute_atr(bars, 14) if bars is not None else None
    side = got.side if atr is not None else None
    stop = flip = None
    if side is not None and atr is not None:
        stop = price - STOP_ATR * atr if side == "long" else price + STOP_ATR * atr
        flip = _flip_price(closes, side)
        if stop <= 0.0:
            side = stop = flip = None
    apr = float(asset.funding_apr_simple)
    odds = _odds(surface, price, stop)

    pro: List[str] = []
    con: List[str] = []
    risk, evidence, halved = 0.0, "none", None
    if side is None:
        if bars is None:
            text = "A daily bar is missing or late, so there is no reading."
        elif got.side is not None:
            text = "The stop distance cannot be measured, so there is nothing to size."
        else:
            text = "The 28-day and 100-day readings disagree, so there is no lean."
        headline = f"{coin}: no lean"
    else:
        sign = 1.0 if side == "long" else -1.0
        supported = (coin, side) in SUPPORTED
        evidence, risk = ("supported", RISK_SUPPORTED) if supported else ("weak", RISK_WEAK)
        text = _EVIDENCE.get((coin, side), f"Weak: this rule was tested on Bitcoin and ETH, not on {coin}.")
        headline = f"{coin}: lean {side}, {'supported on old data' if supported else 'weak evidence'}"
        pro.append(f"28 days {_pct(got.ret28 or 0.0)} and {_pct(got.vs_sma100 or 0.0)} against the 100-day average")
        weekly = apr * HOLD_DAYS / 365.0
        (pro if sign * apr < 0.0 else con).append(
            f"funding {'pays' if sign * apr < 0.0 else 'costs'} about {abs(weekly) * 100:.2f}% a week at today's rate"
        )
        if sign * (got.ret28 or 0.0) >= 0.20:
            con.append(f"it has already moved {abs(got.ret28 or 0.0) * 100:.0f}% this way in 28 days")
        if odds is not None:
            win = odds.p_below if side == "short" else 1.0 - odds.p_below
            con.append(f"options price a {win * 100:.0f}% chance of finishing {'lower' if side == 'short' else 'higher'} in a week")
        if flip is not None and sign * (price - flip) <= 0.0:
            con.append("price is already past the level where the lean ends; wait for today's close")
        if intermarket is not None:
            eq_ctx = intermarket.get("equities") or {}
            eq_chk = im.check_equity_conflict(side, eq_ctx)
            if eq_chk is not None:
                (con if eq_chk["status"] == "conflict" else pro).append(eq_chk["text"])
            elif eq_ctx.get("available") and eq_ctx.get("stressed"):
                con.append(f"US equities stress flagged ({eq_ctx.get('summary', '')}) — spillover volatility elevated [CONTEXT].")
            flow_ctx = intermarket.get("spot_flow") or {}
            flow_chk = im.check_spot_flow_alignment(side, flow_ctx)
            if flow_chk is not None:
                (con if flow_chk["status"] == "conflict" else pro).append(flow_chk["text"])
            wick_warns = intermarket.get("wick_warnings") or []
            if wick_warns:
                tags = ", ".join(str(w.get("id", "")).replace("_", " ") for w in wick_warns if w.get("id"))
                con.append(f"elevated stop-wick risk in local archive ({tags}) [UNCHECKED].")
        con.append("no test shows the direction is right more often than not today")
        others = sorted({c for c, s in held if s == side and c != coin and c in COINS})
        if others:
            halved = " and ".join(others)
            risk *= 0.5
            con.append(f"you already hold a {side} in {halved}, which usually moves with it, so the size is halved")
    return CoinCall(
        coin=coin, asof_ms=int(now_ms), price=price, side=side, evidence=evidence, evidence_text=text, headline=headline,
        risk_pct=risk, risk_usd=bankroll_usd * risk / 100.0, stop_px=stop, stop_frac=abs(price - stop) / price if stop else None,
        hold_days=HOLD_DAYS, flip_px=flip if side is not None else None, ret28=got.ret28, vs_sma100=got.vs_sma100,
        funding_apr=apr, odds=odds, halved_for=halved, reasons_for=tuple(pro), reasons_against=tuple(con),
    )


__all__ = [
    "COINS", "CoinCall", "HOLD_DAYS", "Lean", "Odds", "READ_DATE", "STOP_ATR", "build_call", "lean", "log_week",
    "rule_lean", "trend_call",
]
