"""Intraday lines, point in time, from 15-minute bars: what a trader could have drawn at `asof_ms`.

Kinds (each unswept, i.e. no completed bar after it traded beyond it):

- `day_hl`    previous UTC day's high and low (the day must be complete: 96 bars)
- `week_hl`   previous Monday-to-Sunday week's high and low (complete: 672 bars)
- `swing_1h`  1-hour swing highs/lows of the last 7 days: above the 2 hours before, at least the 2 after; known only
              once the second hour after has closed
- `equal_1h`  two or more unswept swing highs (lows) within 0.1 daily ATR, merged into one line at the extreme
- `round`     the nearest round number above and below the price (step `round_step`)
- `est_liq`   estimated liquidation clusters handed in from `est_liq.EstLiqBook.clusters`

Only bars with open_time + 15 min <= asof are used. Missing bars are never filled; an incomplete day or week gives no
line. Pure.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

BAR_MS = 900_000
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
WEEK_MS = 7 * DAY_MS
SWING_DAYS = 7
EQUAL_ATR = 0.1


@dataclass(frozen=True)
class Line:
    px: float
    side: str          # "above" or "below" the price at asof
    kind: str
    label: str
    formed_ms: int


def round_step(price: float) -> float:
    """One significant step below the price's magnitude: 97,000 -> 1,000; 3,500 -> 100; 0.6 -> 0.01."""
    return float(10.0 ** (math.floor(math.log10(price)) - 1))


def _week_start(ms: int) -> int:
    day = ms // DAY_MS
    return int((day - (day + 3) % 7) * DAY_MS)          # 1970-01-01 was a Thursday


def _period(t: np.ndarray, hi: np.ndarray, lo: np.ndarray, start: int, end: int, n_bars: int,
            after_hi: float, after_lo: float, kind: str, name: str, price: float) -> List[Line]:
    m = (t >= start) & (t < end)
    if int(m.sum()) != n_bars:
        return []
    out: List[Line] = []
    ph, pl = float(hi[m].max()), float(lo[m].min())
    if not after_hi > ph:
        out.append(Line(ph, "above" if ph > price else "below", kind, f"{name} high", end))
    if not after_lo < pl:
        out.append(Line(pl, "above" if pl > price else "below", kind, f"{name} low", end))
    return out


def _hourly(t: np.ndarray, hi: np.ndarray, lo: np.ndarray) -> pd.DataFrame:
    df = pd.DataFrame({"t": t, "hi": hi, "lo": lo})
    df["h"] = df["t"] // HOUR_MS * HOUR_MS
    g = df.groupby("h", sort=True)
    out = pd.DataFrame({"h": g.size().index.to_numpy(dtype=np.int64), "n": g.size().to_numpy(),
                        "hi": g["hi"].max().to_numpy(), "lo": g["lo"].min().to_numpy()})
    return out[out["n"] == 4].reset_index(drop=True)


def _swings(t: np.ndarray, hi: np.ndarray, lo: np.ndarray, asof_ms: int, price: float, daily_atr: float) -> List[Line]:
    h = _hourly(t, hi, lo)
    h = h[h["h"] >= asof_ms - SWING_DAYS * DAY_MS].reset_index(drop=True)
    if len(h) < 5:
        return []
    hh, hl, ht = h["hi"].to_numpy(), h["lo"].to_numpy(), h["h"].to_numpy(dtype=np.int64)
    highs: List[Line] = []
    lows: List[Line] = []
    for i in range(2, len(h) - 2):
        if ht[i + 2] - ht[i - 2] != 4 * HOUR_MS or ht[i + 2] + HOUR_MS > asof_ms:
            continue                                         # gap around it, or not confirmed yet
        after = t >= ht[i] + HOUR_MS
        if hh[i] > max(hh[i - 2], hh[i - 1]) and hh[i] >= max(hh[i + 1], hh[i + 2]):
            if not (after.any() and hi[after].max() > hh[i]):
                highs.append(Line(float(hh[i]), "above" if hh[i] > price else "below", "swing_1h", "1h swing high",
                                  int(ht[i + 2] + HOUR_MS)))
        if hl[i] < min(hl[i - 2], hl[i - 1]) and hl[i] <= min(hl[i + 1], hl[i + 2]):
            if not (after.any() and lo[after].min() < hl[i]):
                lows.append(Line(float(hl[i]), "above" if hl[i] > price else "below", "swing_1h", "1h swing low",
                                 int(ht[i + 2] + HOUR_MS)))
    tol = EQUAL_ATR * daily_atr
    return _merge_equal(highs, tol, high=True, price=price) + _merge_equal(lows, tol, high=False, price=price)


def _merge_equal(lines: List[Line], tol: float, *, high: bool, price: float) -> List[Line]:
    if not lines:
        return []
    ordered = sorted(lines, key=lambda x: x.px)
    groups: List[List[Line]] = [[ordered[0]]]
    for ln in ordered[1:]:
        if ln.px - groups[-1][-1].px <= tol:
            groups[-1].append(ln)
        else:
            groups.append([ln])
    out: List[Line] = []
    for g in groups:
        if len(g) == 1:
            out.append(g[0])
            continue
        top = max(g, key=lambda x: x.px) if high else min(g, key=lambda x: x.px)
        out.append(Line(top.px, "above" if top.px > price else "below", "equal_1h",
                        f"equal 1h {'highs' if high else 'lows'} ({len(g)})", max(x.formed_ms for x in g)))
    return out


def intraday_lines(
    k15: pd.DataFrame,
    *,
    asof_ms: int,
    daily_atr: float,
    est_clusters: Optional[Sequence[Mapping[str, Any]]] = None,
) -> List[Line]:
    """Every unswept line known at `asof_ms`, nearest first."""
    d = k15[k15["open_time_ms"] + BAR_MS <= asof_ms]
    if d.empty:
        return []
    d = d.sort_values("open_time_ms")
    t = d["open_time_ms"].to_numpy(dtype=np.int64)
    hi = d["high"].to_numpy(dtype=float)
    lo = d["low"].to_numpy(dtype=float)
    price = float(d["close"].iloc[-1])
    out: List[Line] = []

    day0 = asof_ms // DAY_MS * DAY_MS
    since = t >= day0
    out += _period(t, hi, lo, day0 - DAY_MS, day0, 96,
                   float(hi[since].max()) if since.any() else -math.inf,
                   float(lo[since].min()) if since.any() else math.inf, "day_hl", "previous day", price)
    wk0 = _week_start(asof_ms)
    since_w = t >= wk0
    out += _period(t, hi, lo, wk0 - WEEK_MS, wk0, 672,
                   float(hi[since_w].max()) if since_w.any() else -math.inf,
                   float(lo[since_w].min()) if since_w.any() else math.inf, "week_hl", "previous week", price)
    out += _swings(t, hi, lo, asof_ms, price, daily_atr)

    step = round_step(price)
    below = math.floor(price / step) * step
    if below >= price:
        below -= step
    above = below + step
    while above <= price:
        above += step
    out.append(Line(float(round(below, 10)), "below", "round", "round number", int(asof_ms)))
    out.append(Line(float(round(above, 10)), "above", "round", "round number", int(asof_ms)))

    for c in est_clusters or []:
        px = float(c["px"])
        out.append(Line(px, "above" if px > price else "below", "est_liq",
                        f"estimated {str(c.get('side', '')).replace('_', ' ')} ({float(c.get('share', 0)):.0%})",
                        int(asof_ms)))
    return sorted(out, key=lambda x: abs(x.px - price))
