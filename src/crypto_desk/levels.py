"""Key highs and lows a trader reads off the daily chart, computed instead of eyeballed.

Fixed by docs/PREREG_CRYPTO_LEVELS_20261208.md. The Levels screen and its registered test both call this module, so the
live numbers come from the tested code:

- **ATR:** the mean true range of the last 14 completed days.
- **Swing high** at day i: its high is above the highs of the 2 days before and at least the highs of the 2 days after.
  Swing low mirrored. Only swings in the last 90 completed days count.
- **Period levels:** the previous UTC day's, week's (Monday to Sunday) and calendar month's high and low.
- **Unswept:** no later bar traded beyond it (strictly above a high, strictly below a low).
- **Equal highs (lows):** two or more unswept swing highs (lows) within 0.25 ATR of each other.
- **Zone:** unswept levels on one side of the price within 0.25 ATR of each other, at the member furthest from the price.
- **Draw:** a zone between 0.25 and 6 ATR from the price.
- **Leg:** the latest momentum leg (the 20-day extreme, set at most 9 days ago, and where it started), its midpoint
  entry, a stop 0.25 ATR beyond its start, and its extreme as the target.

Nothing here says which way a coin will go. Pure: no network, no disk.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

DAY_MS = 86_400_000
ATR_DAYS = 14
SWING_K = 2
SWING_LOOKBACK_DAYS = 90
TOL_ATR = 0.25
DRAW_MIN_ATR, DRAW_MAX_ATR = 0.25, 6.0
GRID_STEP_ATR = 0.5
LEG_WINDOW_DAYS = 20
LEG_MAX_AGE_DAYS = 9
LEG_BACK_DAYS = 20
LEG_MIN_ATR = 3.0
STOP_BUFFER_ATR = 0.25
ENTRY_FRACTION = 0.5

KIND_TEXT = {
    "swing_high": "swing high", "swing_low": "swing low", "pdh": "yesterday's high", "pdl": "yesterday's low",
    "pwh": "last week's high", "pwl": "last week's low", "pmh": "last month's high", "pml": "last month's low",
    "equal_highs": "equal highs", "equal_lows": "equal lows",
}


@dataclass(frozen=True)
class Bars:
    """Completed daily bars, oldest first; `day` counts UTC days since 1970-01-01."""
    day: np.ndarray
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray

    @classmethod
    def from_frame(cls, df: Any) -> "Bars":
        """From a frame with open_time_ms, open, high, low, close; rows with a missing or non-positive price dropped."""
        import pandas as pd

        d = df[["open_time_ms", "open", "high", "low", "close"]].apply(pd.to_numeric, errors="coerce")
        ok = np.isfinite(d.to_numpy(dtype=float)).all(axis=1) & (d["close"].to_numpy(dtype=float) > 0.0)
        d = d[ok].drop_duplicates("open_time_ms", keep="last").sort_values("open_time_ms")
        return cls(
            day=(d["open_time_ms"].to_numpy(dtype=np.int64) // DAY_MS).astype(np.int64),
            open=d["open"].to_numpy(dtype=float), high=d["high"].to_numpy(dtype=float),
            low=d["low"].to_numpy(dtype=float), close=d["close"].to_numpy(dtype=float),
        )

    def upto(self, day: int) -> "Bars":
        """Bars strictly before `day`."""
        n = int(np.searchsorted(self.day, day, side="left"))
        return Bars(self.day[:n], self.open[:n], self.high[:n], self.low[:n], self.close[:n])

    def __len__(self) -> int:
        return int(len(self.day))


@dataclass(frozen=True)
class Level:
    price: float
    kind: str       # swing_high, swing_low, pdh, pdl, pwh, pwl, pmh, pml
    side: str       # "high" or "low": which extreme it is
    day: int        # the day it was set
    swept: bool


@dataclass(frozen=True)
class Zone:
    price: float
    above: bool
    tags: Tuple[str, ...]
    members: int
    dist_atr: float
    dist_frac: float


@dataclass(frozen=True)
class Leg:
    side: str           # "long" for an up-leg (buy the pullback), "short" for a down-leg
    origin: float       # where the leg started (its low for an up-leg)
    origin_day: int
    extreme: float      # where it reached (its high for an up-leg): the target
    extreme_day: int
    entry: float        # the leg's midpoint
    stop: float
    height: float
    height_atr: float

    @property
    def target(self) -> float:
        return self.extreme


def weekday(day: int) -> int:
    """Monday = 0. 1970-01-01 was a Thursday."""
    return (int(day) + 3) % 7


def week_start(day: int) -> int:
    return int(day) - weekday(day)


def _month(day: int) -> np.datetime64:
    return np.datetime64(int(day), "D").astype("datetime64[M]")


def atr(bars: Bars, n: int = ATR_DAYS) -> Optional[float]:
    """Mean true range of the last `n` bars; None with fewer than n + 1 bars."""
    if len(bars) < n + 1:
        return None
    h, lo, c = bars.high[-n:], bars.low[-n:], bars.close[-n - 1:-1]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - c), np.abs(lo - c)))
    val = float(np.mean(tr))
    return val if np.isfinite(val) and val > 0.0 else None


def _swept_high(bars: Bars, after_pos: int, price: float, live_high: Optional[float]) -> bool:
    later = bars.high[after_pos + 1:]
    if len(later) and float(np.max(later)) > price:
        return True
    return live_high is not None and float(live_high) > price


def _swept_low(bars: Bars, after_pos: int, price: float, live_low: Optional[float]) -> bool:
    later = bars.low[after_pos + 1:]
    if len(later) and float(np.min(later)) < price:
        return True
    return live_low is not None and float(live_low) < price


def swing_levels(bars: Bars, *, asof_day: int, live_high: Optional[float] = None,
                 live_low: Optional[float] = None, lookback_days: int = SWING_LOOKBACK_DAYS,
                 k: int = SWING_K) -> List[Level]:
    """Swing highs and lows in the last `lookback_days` before `asof_day`, with whether each has been swept."""
    b = bars.upto(asof_day)
    n = len(b)
    out: List[Level] = []
    first_day = int(asof_day) - int(lookback_days)
    for i in range(k, n - k):
        if int(b.day[i]) < first_day:
            continue
        h, lo = float(b.high[i]), float(b.low[i])
        if h > float(np.max(b.high[i - k:i])) and h >= float(np.max(b.high[i + 1:i + k + 1])):
            out.append(Level(h, "swing_high", "high", int(b.day[i]), _swept_high(b, i, h, live_high)))
        if lo < float(np.min(b.low[i - k:i])) and lo <= float(np.min(b.low[i + 1:i + k + 1])):
            out.append(Level(lo, "swing_low", "low", int(b.day[i]), _swept_low(b, i, lo, live_low)))
    return out


def _period(b: Bars, mask: np.ndarray, kinds: Tuple[str, str], live_high: Optional[float],
            live_low: Optional[float]) -> List[Level]:
    idx = np.flatnonzero(mask)
    if not len(idx):
        return []
    last = int(idx[-1])
    hi_i = int(idx[int(np.argmax(b.high[idx]))])
    lo_i = int(idx[int(np.argmin(b.low[idx]))])
    hi, lo = float(b.high[hi_i]), float(b.low[lo_i])
    return [
        Level(hi, kinds[0], "high", int(b.day[hi_i]), _swept_high(b, last, hi, live_high)),
        Level(lo, kinds[1], "low", int(b.day[lo_i]), _swept_low(b, last, lo, live_low)),
    ]


def period_levels(bars: Bars, *, asof_day: int, live_high: Optional[float] = None,
                  live_low: Optional[float] = None) -> List[Level]:
    """Previous UTC day, week and calendar month highs and lows, as seen on `asof_day`."""
    b = bars.upto(asof_day)
    if not len(b):
        return []
    d = b.day
    ws = week_start(asof_day)
    this_month = _month(asof_day)
    months: np.ndarray = d.astype("datetime64[D]").astype("datetime64[M]")
    out: List[Level] = []
    out += _period(b, d == int(asof_day) - 1, ("pdh", "pdl"), live_high, live_low)
    out += _period(b, (d >= ws - 7) & (d < ws), ("pwh", "pwl"), live_high, live_low)
    out += _period(b, months == this_month - np.timedelta64(1, "M"), ("pmh", "pml"), live_high, live_low)
    return out


def find_levels(bars: Bars, *, asof_day: int, live_high: Optional[float] = None,
                live_low: Optional[float] = None) -> List[Level]:
    return (swing_levels(bars, asof_day=asof_day, live_high=live_high, live_low=live_low)
            + period_levels(bars, asof_day=asof_day, live_high=live_high, live_low=live_low))


def _groups(prices: Sequence[float], tol: float) -> List[List[int]]:
    """Single-linkage groups of sorted positions whose neighbours are within `tol`."""
    order = sorted(range(len(prices)), key=lambda i: prices[i])
    groups: List[List[int]] = []
    for i in order:
        if groups and prices[i] - prices[groups[-1][-1]] <= tol:
            groups[-1].append(i)
        else:
            groups.append([i])
    return groups


def zones(levels: Sequence[Level], *, price: float, atr: float, tol_atr: float = TOL_ATR) -> List[Zone]:
    """Unswept levels merged into zones on each side of `price`, nearest first on each side (above, then below)."""
    tol = float(tol_atr) * float(atr)
    out: List[Zone] = []
    for above in (True, False):
        side = [lv for lv in levels if not lv.swept and ((lv.price > price) if above else (lv.price < price))]
        if not side:
            continue
        swing_kind = "swing_high" if above else "swing_low"
        swings = [i for i, lv in enumerate(side) if lv.kind == swing_kind]
        equal: set[int] = set()
        for g in _groups([side[i].price for i in swings], tol):
            if len(g) >= 2:
                equal.update(swings[j] for j in g)
        built: List[Zone] = []
        for g in _groups([lv.price for lv in side], tol):
            members = [side[i] for i in g]
            px = max(m.price for m in members) if above else min(m.price for m in members)
            tags = sorted({m.kind for m in members})
            if any(i in equal for i in g):
                tags.append("equal_highs" if above else "equal_lows")
            dist = abs(px - price)
            built.append(Zone(px, above, tuple(tags), len(members), dist / atr, dist / price))
        built.sort(key=lambda z: z.dist_atr)
        out += built
    return out


def draws(zones_: Sequence[Zone], *, lo_atr: float = DRAW_MIN_ATR, hi_atr: float = DRAW_MAX_ATR) -> List[Zone]:
    return [z for z in zones_ if lo_atr <= z.dist_atr <= hi_atr]


def control_grid(*, price: float, atr: float, zones_: Sequence[Zone], step_atr: float = GRID_STEP_ATR,
                 max_atr: float = DRAW_MAX_ATR, skip_atr: float = TOL_ATR) -> List[float]:
    """Prices 0.5 to 6 ATR either side of `price`, skipping any within 0.25 ATR of a zone."""
    n = int(round(max_atr / step_atr))
    out: List[float] = []
    for sign in (1, -1):
        for k in range(1, n + 1):
            px = price + sign * k * step_atr * atr
            if px <= 0:
                continue
            if any(abs(px - z.price) <= skip_atr * atr + 1e-12 for z in zones_):
                continue
            out.append(px)
    return out


def find_leg(bars: Bars, side: str, *, atr_: float, asof_day: Optional[int] = None,
             window_days: int = LEG_WINDOW_DAYS, max_age_days: int = LEG_MAX_AGE_DAYS,
             back_days: int = LEG_BACK_DAYS, min_height_atr: float = LEG_MIN_ATR,
             stop_buffer_atr: float = STOP_BUFFER_ATR) -> Optional[Leg]:
    """The latest momentum leg in `side`'s direction, or None when it is stale or smaller than 3 ATR."""
    if not (atr_ and np.isfinite(atr_) and atr_ > 0):
        return None
    asof = int(bars.day[-1]) + 1 if asof_day is None and len(bars) else int(asof_day or 0)
    b = bars.upto(asof)
    if not len(b):
        return None
    w = np.flatnonzero(b.day >= asof - window_days)
    if not len(w):
        return None
    up = side == "long"
    vals = b.high[w] if up else b.low[w]
    best = float(np.max(vals)) if up else float(np.min(vals))
    ext_pos = int(w[np.flatnonzero(vals == best)[-1]])           # the most recent, if tied
    ext_day = int(b.day[ext_pos])
    if (asof - 1) - ext_day > max_age_days:
        return None
    back = np.flatnonzero((b.day >= ext_day - back_days) & (b.day <= ext_day))
    if up:
        o_pos = int(back[int(np.argmin(b.low[back]))])
        origin = float(b.low[o_pos])
        height = best - origin
    else:
        o_pos = int(back[int(np.argmax(b.high[back]))])
        origin = float(b.high[o_pos])
        height = origin - best
    if height < min_height_atr * atr_:
        return None
    entry = best - ENTRY_FRACTION * height if up else best + ENTRY_FRACTION * height
    stop = origin - stop_buffer_atr * atr_ if up else origin + stop_buffer_atr * atr_
    return Leg(side, origin, int(b.day[o_pos]), best, ext_day, entry, stop, height, height / atr_)


def pullback_state(leg: Leg, *, price: float) -> str:
    """extended (past the leg's extreme), waiting (between extreme and entry), in_zone (entry to stop), broken."""
    if leg.side == "long":
        if price > leg.extreme:
            return "extended"
        if price > leg.entry:
            return "waiting"
        return "in_zone" if price > leg.stop else "broken"
    if price < leg.extreme:
        return "extended"
    if price < leg.entry:
        return "waiting"
    return "in_zone" if price < leg.stop else "broken"


def retrace_fraction(leg: Leg, *, price: float) -> float:
    """How much of the leg has been given back: 0 at its extreme, 1 back at its start."""
    if leg.height <= 0:
        return 0.0
    return (leg.extreme - price) / leg.height if leg.side == "long" else (price - leg.extreme) / leg.height


def lean_side(closes: Sequence[float]) -> Optional[str]:
    """The coin call's lean (28-day return and gap to the 100-day average agree), or None."""
    from src.crypto_desk.coin_call import lean

    return lean(np.asarray(closes, dtype=float)).side


__all__ = [
    "ATR_DAYS", "Bars", "DRAW_MAX_ATR", "DRAW_MIN_ATR", "KIND_TEXT", "Leg", "Level", "TOL_ATR", "Zone", "atr",
    "control_grid", "draws", "find_leg", "find_levels", "lean_side", "period_levels", "pullback_state",
    "retrace_fraction", "swing_levels", "week_start", "weekday", "zones",
]
