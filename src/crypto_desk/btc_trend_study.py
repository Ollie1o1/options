"""Registered estimator for the coin-call timing studies: BTC 2014-2019 and, with the same rule, ETH 2016-2019.

See `docs/PREREG_CRYPTO_BTC_TREND_20261130.md` and `docs/PREREG_CRYPTO_ETH_TREND_20261130.md`.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.coin_call import HOLD_DAYS, SMA_DAYS, STOP_ATR, lean
from src.crypto_desk.scanners import compute_atr

DAY_MS = 86_400_000
URL = "https://www.bitstamp.net/api/v2/ohlc/btcusd/"
RISK, SIDE_BPS, STOP_EXTRA_BPS, LONG_FINANCING = 0.01, 10.0, 10.0, 0.11
T_MIN, P_MAX, MIN_SIDE_TRADES, MIN_OFFSET = 1.645, 0.05, 30, 8
Get = Callable[[str, Dict[str, Any]], Any]


def _ms(y: int, m: int, d: int) -> int:
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


WARM_UP, FIRST, LAST, END = _ms(2013, 8, 1), _ms(2014, 1, 5), _ms(2019, 12, 15), _ms(2019, 12, 31)


def _http(url: str, params: Dict[str, Any]) -> Any:
    import requests

    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


def download(*, get: Get = _http) -> pd.DataFrame:
    """Bitstamp BTC/USD daily candles for the registered dates only. Bars without volume are dropped."""
    rows: Dict[int, Dict[str, float]] = {}
    start = WARM_UP
    while start <= END:
        n = int(min(1000, (END - start) // DAY_MS + 1))
        for r in get(URL, {"step": 86_400, "limit": n, "start": start // 1000})["data"]["ohlc"]:
            t = int(r["timestamp"]) * 1000
            if WARM_UP <= t <= END and float(r["volume"]) > 0.0:
                rows[t] = {k: float(r[k]) for k in ("open", "high", "low", "close", "volume")}
        start += n * DAY_MS
    return pd.DataFrame([{"open_time_ms": t, **rows[t]} for t in sorted(rows)])


ETH_URL = "https://api-pub.bitfinex.com/v2/candles/trade:1D:tETHUSD/hist"
ETH_START, ETH_FIRST = _ms(2016, 3, 9), _ms(2016, 6, 19)


def download_eth(*, get: Get = _http) -> pd.DataFrame:
    """Bitfinex ETH/USD daily candles for the registered dates only. Bars without volume are dropped."""
    rows: Dict[int, Dict[str, float]] = {}
    start = ETH_START
    while start <= END:
        got = get(ETH_URL, {"start": start, "end": END, "limit": 1000, "sort": 1})
        if not got:
            break
        for t, o, c, h, lo, v in got:                      # Bitfinex orders them open, close, high, low
            if ETH_START <= int(t) <= END and float(v) > 0.0:
                rows[int(t)] = {"open": float(o), "high": float(h), "low": float(lo), "close": float(c), "volume": float(v)}
        start = int(got[-1][0]) + DAY_MS
    return pd.DataFrame([{"open_time_ms": t, **rows[t]} for t in sorted(rows)])


def decision_days(first: int = FIRST) -> List[int]:
    return list(range(first, LAST + 1, 7 * DAY_MS))


@dataclass(frozen=True)
class Fill:
    gross: float
    cost: float
    financing: float
    reason: str

    def net(self, cost_mult: float = 1.0) -> float:
        return self.gross - cost_mult * self.cost - self.financing


def weight(entry: float, stop_dist: float) -> float:
    """Capital share that loses one percent at the stop, unlevered."""
    return min(1.0, RISK / (stop_dist / entry))


def trade(side: int, week: Sequence[Mapping[str, float]], *, next_open: float, stop_dist: float) -> Fill:
    """Enter at the first bar's open; leave at the stop or at the next Monday's open."""
    entry = float(week[0]["open"])
    w, stop = weight(entry, stop_dist), entry - side * stop_dist
    px, days, reason = float(next_open), float(HOLD_DAYS), "time"
    for i, bar in enumerate(week):
        if (bar["low"] <= stop) if side > 0 else (bar["high"] >= stop):
            o = float(bar["open"])
            px, days, reason = (min(stop, o) if side > 0 else max(stop, o)), float(i + 1), "stop"
            break
    cost = w * (SIDE_BPS + (SIDE_BPS + (STOP_EXTRA_BPS if reason == "stop" else 0.0)) * px / entry) / 1e4
    return Fill(w * side * (px / entry - 1.0), cost, w * LONG_FINANCING * days / 365.0 if side > 0 else 0.0, reason)


def signals(df: pd.DataFrame, first: int = FIRST) -> Tuple[List[int], List[Optional[float]]]:
    """Side and stop distance for every registered Sunday, from bars through that Sunday only."""
    by_day = df.set_index("open_time_ms")[["open", "high", "low", "close", "volume"]]
    sig: List[int] = []
    dist: List[Optional[float]] = []
    for d in decision_days(first):
        past = by_day.reindex(pd.Index(range(d - (SMA_DAYS - 1) * DAY_MS, d + 1, DAY_MS), name="open_time_ms"))
        atr = None if past["close"].isna().any() else compute_atr(past.reset_index(), 14)
        side = lean(past["close"].to_numpy(dtype=float)).side
        sig.append((1 if side == "long" else -1 if side == "short" else 0) if atr else 0)
        dist.append(STOP_ATR * atr if atr else None)
    return sig, dist


def _fills(df: pd.DataFrame, dist: Sequence[Optional[float]], first: int = FIRST) -> List[Dict[int, Optional[Fill]]]:
    """What a long and a short opened after each Sunday would have earned; None where a bar is missing."""
    by_day = df.set_index("open_time_ms")[["open", "high", "low", "close"]]
    out: List[Dict[int, Optional[Fill]]] = []
    for d, sd in zip(decision_days(first), dist):
        bars = by_day.reindex(range(d + DAY_MS, d + (HOLD_DAYS + 2) * DAY_MS, DAY_MS))
        if sd is None or bool(bars.isna().to_numpy().any()):
            out.append({1: None, -1: None})
            continue
        week = [{str(k): float(v) for k, v in r.items()} for r in bars.iloc[:HOLD_DAYS].to_dict("records")]
        nxt = float(bars["open"].iloc[HOLD_DAYS])
        out.append({s: trade(s, week, next_open=nxt, stop_dist=sd) for s in (1, -1)})
    return out


def evaluate(df: pd.DataFrame, first: int = FIRST) -> Dict[str, Any]:
    sig, dist = signals(df, first)
    fills = _fills(df, dist, first)
    days, n = decision_days(first), len(sig)

    def weekly(s: Sequence[int], mult: float = 1.0) -> np.ndarray:
        got = [fills[i][x] if x else None for i, x in enumerate(s)]
        return np.array([f.net(mult) if f is not None else 0.0 for f in got])

    w = weekly(sig)
    mean, sd = float(w.mean()), float(w.std(ddof=1))
    t = mean / (sd / math.sqrt(n)) if sd > 0.0 else 0.0
    rotated = [float(weekly([int(x) for x in np.roll(sig, k)]).mean()) for k in range(MIN_OFFSET, n - MIN_OFFSET + 1)]
    p = (1 + sum(x >= mean for x in rotated)) / (1 + len(rotated))
    mean_2x = float(weekly(sig, 2.0).mean())
    passed = t >= T_MIN and p <= P_MAX and mean > 0.0 and mean_2x > 0.0
    sides: Dict[str, Dict[str, Any]] = {}
    for name, s in (("long", 1), ("short", -1)):
        got = [f for f in (fills[i][s] for i, x in enumerate(sig) if x == s) if f is not None]
        sides[name] = {
            "trades": len(got), "mean_net": float(np.mean([f.net() for f in got])) if got else None,
            "stops": sum(f.reason == "stop" for f in got), "wins": sum(f.net() > 0.0 for f in got),
        }
    curve = np.r_[0.0, np.cumsum(w)]
    years = [dt.datetime.fromtimestamp(d / 1000, dt.timezone.utc).year for d in days]
    return {
        "verdict": "PASS" if passed else "FAIL", "weeks": n, "mean_weekly": mean, "t": t,
        "sharpe": mean / sd * math.sqrt(52.0) if sd > 0.0 else 0.0, "p_timing": p, "rotations": len(rotated),
        "rotation_mean": float(np.mean(rotated)), "mean_2x": mean_2x, "sides": sides,
        "supported": {k: bool(passed and v["trades"] >= MIN_SIDE_TRADES and (v["mean_net"] or 0.0) > 0.0)
                      for k, v in sides.items()},
        "drawdown": float(np.max(np.maximum.accumulate(curve) - curve)),
        "weeks_missing": sum(f[1] is None for f in fills), "weeks_no_lean": sum(x == 0 for x in sig),
        "by_year": {str(y): float(sum(v for v, yy in zip(w, years) if yy == y)) for y in range(years[0], 2020)},
    }


__all__ = ["ETH_FIRST", "decision_days", "download", "download_eth", "evaluate", "signals", "trade", "weight"]
