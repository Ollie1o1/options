"""Implied-vs-realized volatility (VRP) layer. Pairs ATM IV with trailing
realized vol (reusing vol_analytics.realized_vol over the cached daily closes)
and classifies RICH (sell-vol) / FAIR / CHEAP (buy-vol). Live VRP is a trailing
proxy; the forward VRP is the Track-4 backtest."""
from __future__ import annotations
from typing import Optional
import math
import numpy as np
import pandas as pd

from src.vol_analytics import realized_vol
from src.breakout.data import load_series

RICH_VP = 0.04
CHEAP_VP = -0.04


def classify(vrp: float, rich: float = RICH_VP, cheap: float = CHEAP_VP) -> str:
    if vrp >= rich:
        return "RICH"
    if vrp <= cheap:
        return "CHEAP"
    return "FAIR"


def vrp_row(symbol: str, atm_iv: float, rv: float) -> dict:
    v = atm_iv - rv
    return {"symbol": symbol, "iv": atm_iv, "rv": rv, "vrp": v, "label": classify(v)}


def realized_vol_for(symbol: str, ohlcv_db: str, window: int = 20) -> Optional[float]:
    s = load_series(ohlcv_db, symbol)
    if s is None or len(s.close) < window + 1:
        return None
    rv = realized_vol(pd.Series(s.close), window=window)
    return None if (rv is None or math.isnan(rv)) else float(rv)


def rv_percentile(symbol: str, ohlcv_db: str, window: int = 20,
                  lookback: int = 252) -> Optional[float]:
    s = load_series(ohlcv_db, symbol)
    if s is None or len(s.close) < window + 5:
        return None
    closes = pd.Series(s.close)
    # start at the index that leaves at most `lookback` trailing RV observations
    # in hist (full series when history is shorter than lookback). Do not "simplify"
    # the subtraction — vrp.py is reused by the Track-4 backtest on long series.
    start = max(window, len(closes) - lookback)
    hist = []
    # Same numbers as `realized_vol(closes.iloc[: t + 1], window)` for each t, without rebuilding the
    # return series every step: a return at position i depends only on closes i-1 and i, so the series for
    # a prefix is the full series cut at t. The same pandas std then runs on the same `window` values.
    # (Was 252 full rebuilds per symbol: about 13 s of the Options-hub intel load for 64 symbols.)
    # The spread of each window is taken with numpy (same divisor, n - 1): the answer is the same for all 819 stored
    # symbols, in about half the time.
    log_rets = np.log(closes / closes.shift(1)).dropna()
    positions, values = log_rets.index.to_numpy(), log_rets.to_numpy()
    for t in range(start, len(closes)):
        k = int(np.searchsorted(positions, t, side="right"))
        block = values[max(0, k - window): k]
        rv = float(block.std(ddof=1) * math.sqrt(252)) if len(block) > 1 else float("nan")
        if not math.isnan(rv):
            hist.append(rv)
    if len(hist) < 5:
        return None
    cur = hist[-1]
    return sum(1 for x in hist if x <= cur) / len(hist)
