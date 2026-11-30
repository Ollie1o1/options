"""Coin call: a plain lean for BTC, ETH or SOL with a size that follows its evidence.

The lean is the registered trend rule in `docs/PREREG_CRYPTO_BTC_TREND_20261130.md`. It is not a forecast, and the option
odds shown next to it are market prices (risk-neutral), not a forecast either.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

RET_DAYS, SMA_DAYS = 28, 100
STOP_ATR, HOLD_DAYS = 2.0, 7


@dataclass(frozen=True)
class Lean:
    side: Optional[str]
    ret28: Optional[float] = None
    vs_sma100: Optional[float] = None
    sma100: Optional[float] = None
    close_28: Optional[float] = None


def lean(closes: Sequence[float]) -> Lean:
    """Long when the 28-day return and the gap to the 100-day average are both positive, short when both are negative."""
    c = np.asarray(closes, dtype=float)
    if len(c) < SMA_DAYS or not np.isfinite(c[-SMA_DAYS:]).all() or (c[-SMA_DAYS:] <= 0.0).any():
        return Lean(None)
    base, sma, last = float(c[-1 - RET_DAYS]), float(c[-SMA_DAYS:].mean()), float(c[-1])
    r, d = last / base - 1.0, last / sma - 1.0
    side = "long" if r > 0.0 and d > 0.0 else "short" if r < 0.0 and d < 0.0 else None
    return Lean(side, r, d, sma, base)
