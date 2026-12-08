"""Registered estimator for `docs/PREREG_CRYPTO_LEVELS_20261208.md` on the unread 2023-06..2024-04 Binance window.

H1 (draws touched more often than the Odds model says, against same-week controls), H1b (do touched levels turn price
back) and H2 (momentum pullback to the leg's midpoint, targeting its extreme, per side). One run.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import levels as lv
from src.crypto_desk import odds_model as om
from src.crypto_desk.coin_call import lean
from src.crypto_desk.idea_study import N_DAYS, ORIGIN_MS, Coin, cost_bps

DAY_MS = om.DAY_MS
ORIGIN_DAY = ORIGIN_MS // DAY_MS                       # 2020-01-01 as days since 1970-01-01


def _day(y: int, m: int, d: int) -> int:
    return int(np.datetime64(f"{y:04d}-{m:02d}-{d:02d}", "D").astype(np.int64))


FIRST_SIGNAL, LAST_SIGNAL = _day(2023, 6, 1), _day(2024, 4, 26)
LAST_BAR = _day(2024, 5, 31)
FIRST_ORIGIN, LAST_ORIGIN = _day(2023, 6, 5), _day(2024, 4, 22)
MIN_ADV, ADV_DAYS, MIN_BARS, LEAN_DAYS = 5_000_000.0, 30, 120, 100
HORIZON = 7
T_BAR = 2.24
H1_MIN_EFFECT, H1B_MIN_EFFECT = 0.03, 0.05
H2_MIN_TRADES = 30
ORDER_DAYS = 3
HOLD_DAYS = 7
STOP_EXTRA_BPS = 25.0
CONFLUENCE_ATR = 0.5


def _g(epoch_day: int) -> int:
    """Grid index of an epoch day."""
    return int(epoch_day) - int(ORIGIN_DAY)


def _ms(grid_i: int) -> int:
    return int(ORIGIN_MS + grid_i * DAY_MS)


# ── Point-in-time panel ─────────────────────────────────────────────────────


class Panel:
    """One coin's daily grid plus compact trading-day bars, so levels see only completed bars."""

    def __init__(self, symbol: str, c: Coin) -> None:
        self.symbol, self.c = symbol, c
        ok = np.isfinite(c.close) & np.isfinite(c.open_) & np.isfinite(c.high) & np.isfinite(c.low) & (c.close > 0)
        self.ok = ok
        idx = np.flatnonzero(ok)
        self.bars = lv.Bars(day=(idx + ORIGIN_DAY).astype(np.int64), open=c.open_[idx], high=c.high[idx],
                            low=c.low[idx], close=c.close[idx])
        self.count = np.cumsum(ok)
        qv = np.where(np.isfinite(c.qv), c.qv, np.nan)
        s = pd.Series(qv)
        self.adv30 = s.rolling(ADV_DAYS, min_periods=ADV_DAYS).mean().to_numpy()
        self._frame: Optional[pd.DataFrame] = None

    def eligible(self, t: int) -> bool:
        """Eligible at the close of grid day t."""
        if t < LEAN_DAYS or t >= N_DAYS:
            return False
        return bool(self.adv30[t] >= MIN_ADV and self.count[t] >= MIN_BARS and self.ok[t - LEAN_DAYS + 1:t + 1].all())

    def lean(self, t: int) -> Optional[str]:
        return lean(self.c.close[t - LEAN_DAYS + 1:t + 1]).side

    def frame(self) -> pd.DataFrame:
        """Closes for the Odds model (zero-volume days were dropped when loading)."""
        if self._frame is None:
            idx = np.flatnonzero(self.ok)
            self._frame = pd.DataFrame({"open_time_ms": [_ms(int(i)) for i in idx], "close": self.c.close[idx],
                                        "volume": np.where(np.isfinite(self.c.qv[idx]), self.c.qv[idx], 1.0)})
        return self._frame


# ── H1 / H1b ────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Inst:
    week: int                  # the origin Monday, days since 1970-01-01
    symbol: str
    is_level: bool
    above: bool
    p: float                   # the model's 7-day touch probability
    touched: int
    rejected: Optional[int]    # among touched: the first touching day closed back on the origin side
    tags: Tuple[str, ...]
    lean_rel: str              # with / against / none


def touch_outcome(high: np.ndarray, low: np.ndarray, close: np.ndarray, level: float, above: bool
                  ) -> Tuple[int, Optional[int]]:
    """Touched within the days given, and whether the first touching day closed back on the side it came from."""
    hit = high >= level if above else low <= level
    if not hit.any():
        return 0, None
    j = int(np.argmax(hit))
    back = close[j] < level if above else close[j] > level
    return 1, int(bool(back))


def _lean_rel(lean_side: Optional[str], above: bool) -> str:
    if lean_side is None:
        return "none"
    return "with" if (lean_side == "long") == above else "against"


def origin_instances(p: Panel, monday: int, *, n_paths: int = om.N_PATHS,
                     forecast: Optional[Callable[..., Any]] = None) -> List[Inst]:
    """Every draw and control for one coin at one Monday origin; empty when the coin is not usable that week."""
    t = _g(monday) - 1                                     # the Sunday
    if t + HORIZON >= N_DAYS or not p.eligible(t) or not p.ok[t + 1:t + 1 + HORIZON].all():
        return []
    origin_ms = int(monday) * DAY_MS
    fc = (forecast or om.forecast)(p.frame(), origin_ms, horizon_days=HORIZON,
                                   seed=om.seed_for(p.symbol, origin_ms), n_paths=n_paths)
    if fc is None:
        return []
    _, paths = fc
    bars = p.bars.upto(monday)
    a = lv.atr(bars)
    if a is None:
        return []
    price = float(p.c.close[t])
    zs = lv.zones(lv.find_levels(bars, asof_day=monday), price=price, atr=a)
    ds = lv.draws(zs)
    ctrl = lv.control_grid(price=price, atr=a, zones_=zs)
    hi, lo, cl = (p.c.high[t + 1:t + 1 + HORIZON], p.c.low[t + 1:t + 1 + HORIZON],
                  p.c.close[t + 1:t + 1 + HORIZON])
    side = p.lean(t)
    out: List[Inst] = []
    for px, tags, is_level in [(z.price, z.tags, True) for z in ds] + [(c, (), False) for c in ctrl]:
        above = px > price
        prob = om.prob_touch(paths, math.log(px / price), days=HORIZON)
        touched, rej = touch_outcome(hi, lo, cl, px, above)
        out.append(Inst(int(monday), p.symbol, is_level, above, prob, touched, rej, tuple(tags),
                        _lean_rel(side, above)))
    return out


def _bucket(prob: float) -> int:
    return min(int(prob * 10.0), 9)


def weekly_diff(insts: Iterable[Inst], *, measure: str = "excess",
                keep: Optional[Callable[[Inst], bool]] = None) -> Dict[int, float]:
    """Per week: the level-weighted mean over cells of [levels' mean minus controls' mean].

    `measure` is "excess" (touched minus model probability, H1) or "rejected" (touched instances only, H1b). `keep`
    restricts which levels count (controls are never filtered). Cells are (week, side, model probability tenth).
    """
    cells: Dict[Tuple[int, bool, int], Tuple[List[float], List[float]]] = {}
    for x in insts:
        if measure == "rejected":
            if x.rejected is None:
                continue
            v = float(x.rejected)
        else:
            v = x.touched - x.p
        if x.is_level and keep is not None and not keep(x):
            continue
        cell = cells.setdefault((x.week, x.above, _bucket(x.p)), ([], []))
        (cell[0] if x.is_level else cell[1]).append(v)
    num: Dict[int, float] = {}
    den: Dict[int, int] = {}
    for (week, _, _), (lev, ctl) in cells.items():
        if lev and ctl:
            num[week] = num.get(week, 0.0) + len(lev) * (float(np.mean(lev)) - float(np.mean(ctl)))
            den[week] = den.get(week, 0) + len(lev)
    return {w: num[w] / den[w] for w in sorted(num)}


def read_weekly(weekly: Mapping[int, float], *, effect: float, labels: Tuple[str, str, str]) -> Dict[str, Any]:
    """Mean, t and the registered reading: labels are (positive, negative, neither)."""
    v = np.array(list(weekly.values()), dtype=float)
    n = len(v)
    mean = float(v.mean()) if n else 0.0
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    t = mean / (sd / math.sqrt(n)) if sd > 0 else 0.0
    reading = labels[2]
    if mean >= effect and t >= T_BAR:
        reading = labels[0]
    elif mean <= -effect and t <= -T_BAR:
        reading = labels[1]
    return {"weeks": n, "mean": mean, "sd": sd, "t": t, "reading": reading}


H1_LABELS = ("DRAW", "REPEL", "NO DIFFERENCE")
H1B_LABELS = ("HOLDS", "BREAKS", "NO DIFFERENCE")
TAGS = ("swing_high", "swing_low", "equal_highs", "equal_lows", "pdh", "pdl", "pwh", "pwl", "pmh", "pml")


def _has_tag(tag: str) -> Callable[[Inst], bool]:
    return lambda x: tag in x.tags


def _lean_is(rel: str) -> Callable[[Inst], bool]:
    return lambda x: x.lean_rel == rel


def summarize_h1(insts: Sequence[Inst]) -> Dict[str, Any]:
    lev = [x for x in insts if x.is_level]
    ctl = [x for x in insts if not x.is_level]

    def block(keep: Optional[Callable[[Inst], bool]] = None) -> Dict[str, Any]:
        h1 = read_weekly(weekly_diff(insts, keep=keep), effect=H1_MIN_EFFECT, labels=H1_LABELS)
        h1b = read_weekly(weekly_diff(insts, measure="rejected", keep=keep), effect=H1B_MIN_EFFECT, labels=H1B_LABELS)
        chosen = [x for x in lev if keep is None or keep(x)]
        return {"h1": h1, "h1b": h1b, "levels": len(chosen),
                "touched": float(np.mean([x.touched for x in chosen])) if chosen else None,
                "model_p": float(np.mean([x.p for x in chosen])) if chosen else None}

    return {
        "levels": len(lev), "controls": len(ctl), "coin_weeks": len({(x.week, x.symbol) for x in insts}),
        "weeks_with_data": len({x.week for x in insts}),
        "controls_touched": float(np.mean([x.touched for x in ctl])) if ctl else None,
        "controls_model_p": float(np.mean([x.p for x in ctl])) if ctl else None,
        "all": block(),
        "by_tag": {tag: block(_has_tag(tag)) for tag in TAGS},
        "by_side": {"above": block(lambda x: x.above), "below": block(lambda x: not x.above)},
        "by_lean": {rel: block(_lean_is(rel)) for rel in ("with", "against", "none")},
    }


def mondays(first: int = FIRST_ORIGIN, last: int = LAST_ORIGIN) -> List[int]:
    return list(range(int(first), int(last) + 1, 7))


def run_h1(panels: Mapping[str, Panel], *, n_paths: int = om.N_PATHS,
           progress: Optional[Callable[[str], None]] = None) -> Tuple[List[Inst], Dict[str, Any]]:
    insts: List[Inst] = []
    weeks = mondays()
    for i, m in enumerate(weeks):
        for sym in sorted(panels):
            insts += origin_instances(panels[sym], m, n_paths=n_paths)
        if progress:
            progress(f"H1 week {i + 1}/{len(weeks)}: {len(insts)} instances")
    return insts, summarize_h1(insts)


# ── H2 ──────────────────────────────────────────────────────────────────────


@dataclass(frozen=True)
class Fill:
    fill_i: int
    fill_px: float
    exit_i: int
    exit_px: float
    reason: str                 # stop, target, time, missing
    exit_at: str                # open, intraday, close


def simulate_order(o: np.ndarray, h: np.ndarray, lo: np.ndarray, c: np.ndarray, t: int, side: str, *, entry: float,
                   stop: float, target: float, order_days: int = ORDER_DAYS, hold_days: int = HOLD_DAYS,
                   last_i: Optional[int] = None) -> Optional[Fill]:
    """The registered limit order and exits on daily bars. None when it never fills."""
    last_i = len(c) - 1 if last_i is None else int(last_i)
    up = side == "long"

    def live(i: int) -> bool:
        return 0 <= i <= last_i and bool(np.isfinite(o[i]) and np.isfinite(c[i]) and np.isfinite(h[i])
                                         and np.isfinite(lo[i]))

    for f in range(t + 1, t + 1 + order_days):
        if not live(f):
            continue
        if not ((lo[f] < entry) if up else (h[f] > entry)):
            continue
        px = min(entry, float(o[f])) if up else max(entry, float(o[f]))
        # On the fill day only the stop can trigger
        if (lo[f] <= stop) if up else (h[f] >= stop):
            out = min(stop, float(o[f])) if up else max(stop, float(o[f]))
            return Fill(f, px, f, out, "stop", "intraday")
        for d in range(f + 1, f + 1 + hold_days):
            if not live(d):
                return Fill(f, px, d - 1, float(c[d - 1]), "missing", "close")
            if up:
                if o[d] <= stop:
                    return Fill(f, px, d, float(o[d]), "stop", "open")
                if lo[d] <= stop:
                    return Fill(f, px, d, stop, "stop", "intraday")
                if o[d] >= target:
                    return Fill(f, px, d, float(o[d]), "target", "open")
                if h[d] >= target:
                    return Fill(f, px, d, target, "target", "intraday")
            else:
                if o[d] >= stop:
                    return Fill(f, px, d, float(o[d]), "stop", "open")
                if h[d] >= stop:
                    return Fill(f, px, d, stop, "stop", "intraday")
                if o[d] <= target:
                    return Fill(f, px, d, float(o[d]), "target", "open")
                if lo[d] <= target:
                    return Fill(f, px, d, target, "target", "intraday")
        d = f + hold_days
        return Fill(f, px, d, float(c[d]), "time", "close")
    return None


def funding_window(fill: Fill) -> Tuple[int, int]:
    """Funding prints in (fill day 00:00, exit] (pre-run note: open exits at 00:00, intraday at 12:00, close at 24:00)."""
    end = _ms(fill.exit_i)
    if fill.exit_at == "intraday":
        end += DAY_MS // 2
    elif fill.exit_at == "close":
        end += DAY_MS - 1
    return _ms(fill.fill_i), end


@dataclass(frozen=True)
class PTrade:
    symbol: str
    side: str
    signal_i: int
    fill_i: int
    exit_i: int
    reason: str
    fill_px: float
    stop: float
    target: float
    exit_px: float
    gross_bps: float
    cost_bps: float
    funding_bps: float
    stop_bps: float
    confluence: bool

    @property
    def r(self) -> float:
        return (self.gross_bps - self.cost_bps + self.funding_bps) / self.stop_bps

    @property
    def r_2x(self) -> float:
        return (self.gross_bps - 2.0 * self.cost_bps + self.funding_bps) / self.stop_bps


def trade_from_fill(p: Panel, fill: Fill, *, side: str, signal_i: int, stop: float, target: float,
                    confluence: bool) -> PTrade:
    sgn = 1 if side == "long" else -1
    gross = sgn * (fill.exit_px / fill.fill_px - 1.0) * 1e4
    per_side = cost_bps(float(p.adv30[signal_i]))
    cost = 2.0 * per_side + (STOP_EXTRA_BPS if fill.reason == "stop" else 0.0)
    a, b = funding_window(fill)
    rate, _ = p.c.funding_sum(a, b)
    funding = -sgn * rate * 1e4
    stop_bps = abs(fill.fill_px - stop) / fill.fill_px * 1e4
    return PTrade(p.symbol, side, signal_i, fill.fill_i, fill.exit_i, fill.reason, fill.fill_px, stop, target,
                  fill.exit_px, gross, cost, funding, stop_bps, confluence)


def _confluence(bars: lv.Bars, asof_day: int, leg: lv.Leg, a: float) -> bool:
    """The entry lies within 0.5 ATR of a swing or period level formed before the leg started (swept or not)."""
    for x in lv.find_levels(bars, asof_day=asof_day):
        if x.day < leg.origin_day and abs(x.price - leg.entry) <= CONFLUENCE_ATR * a:
            return True
    return False


def run_h2_coin(p: Panel, *, use_lean: bool = True, first: int = FIRST_SIGNAL, last: int = LAST_SIGNAL,
                last_bar: int = LAST_BAR) -> List[PTrade]:
    """Signals at the close of each grid day in the window; one live order or position per coin, one order per leg."""
    c = p.c
    trades: List[PTrade] = []
    used: set = set()
    busy_until = -1
    last_i = min(_g(last_bar), N_DAYS - 1)
    for t in range(_g(first), _g(last) + 1):
        if t <= busy_until or not p.eligible(t):
            continue
        asof = int(t + ORIGIN_DAY + 1)
        bars = p.bars.upto(asof)
        a = lv.atr(bars)
        if a is None:
            continue
        sides = [p.lean(t)] if use_lean else ["long", "short"]
        for side in sides:
            if side is None:
                continue
            leg = lv.find_leg(bars, side, atr_=a, asof_day=asof)
            if leg is None or (side, leg.extreme_day) in used:
                continue
            close_t = float(c.close[t])
            if not (close_t > leg.entry if side == "long" else close_t < leg.entry):
                continue
            used.add((side, leg.extreme_day))
            fill = simulate_order(c.open_, c.high, c.low, c.close, t, side, entry=leg.entry, stop=leg.stop,
                                  target=leg.target, last_i=last_i)
            if fill is None:
                busy_until = t + ORDER_DAYS
                break
            trades.append(trade_from_fill(p, fill, side=side, signal_i=t, stop=leg.stop, target=leg.target,
                                          confluence=_confluence(bars, asof, leg, a)))
            busy_until = fill.exit_i
            break
    return trades


def weekly_r(trades: Sequence[PTrade], *, two_x: bool = False, first: int = FIRST_SIGNAL,
             last: int = LAST_SIGNAL + ORDER_DAYS) -> np.ndarray:
    """Sum of R by fill week (Monday to Sunday), every week of the window, zeros included."""
    w0, w1 = lv.week_start(first), lv.week_start(last)
    n = (w1 - w0) // 7 + 1
    out = np.zeros(n)
    for x in trades:
        k = (lv.week_start(int(x.fill_i + ORIGIN_DAY)) - w0) // 7
        if 0 <= k < n:
            out[k] += x.r_2x if two_x else x.r
    return out


def _stats(v: np.ndarray) -> Dict[str, float]:
    n = len(v)
    mean = float(v.mean()) if n else 0.0
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    return {"weeks": n, "mean": mean, "t": mean / (sd / math.sqrt(n)) if sd > 0 else 0.0}


def h2_verdict(n_trades: int, mean: float, mean_2x: float, t: float) -> str:
    if n_trades < H2_MIN_TRADES:
        return "INSUFFICIENT"
    if mean > 0 and mean_2x > 0 and t >= T_BAR:
        return "LEAD"
    return "SPECULATIVE" if mean > 0 else "FAILED"


def summarize_side(trades: Sequence[PTrade]) -> Dict[str, Any]:
    s1, s2 = _stats(weekly_r(trades)), _stats(weekly_r(trades, two_x=True))
    rs = [x.r for x in trades]
    return {
        "trades": len(trades), **s1, "mean_2x": s2["mean"],
        "verdict": h2_verdict(len(trades), s1["mean"], s2["mean"], s1["t"]),
        "avg_r": float(np.mean(rs)) if rs else None,
        "win_rate": float(np.mean([r > 0 for r in rs])) if rs else None,
        "exits": {k: sum(x.reason == k for x in trades) for k in ("target", "stop", "time", "missing")},
        "avg_stop_bps": float(np.mean([x.stop_bps for x in trades])) if trades else None,
        "avg_cost_bps": float(np.mean([x.cost_bps for x in trades])) if trades else None,
        "avg_funding_bps": float(np.mean([x.funding_bps for x in trades])) if trades else None,
    }


def run_h2(panels: Mapping[str, Panel]) -> Dict[str, Any]:
    main = [x for s in sorted(panels) for x in run_h2_coin(panels[s])]
    free = [x for s in sorted(panels) for x in run_h2_coin(panels[s], use_lean=False)]
    out: Dict[str, Any] = {}
    for side in ("long", "short"):
        mine = [x for x in main if x.side == side]
        out[side] = {
            **summarize_side(mine),
            "confluence": summarize_side([x for x in mine if x.confluence]),
            "no_lean_filter": summarize_side([x for x in free if x.side == side]),
        }
    out["trades"] = [asdict(x) | {"r": x.r} for x in main]
    return out


def panels_from(coins: Mapping[str, Coin], excluded: Iterable[str] = ()) -> Dict[str, Panel]:
    skip = set(excluded)
    return {s: Panel(s, c) for s, c in coins.items() if s not in skip}


def coverage(panels: Mapping[str, Panel]) -> Dict[str, Any]:
    """Counts only (eligible coins per Monday and signal days): no price, level or outcome."""
    weeks = mondays()
    per_week = [sum(p.eligible(_g(m) - 1) for p in panels.values()) for m in weeks]
    days = sum(p.eligible(t) for p in panels.values() for t in range(_g(FIRST_SIGNAL), _g(LAST_SIGNAL) + 1))
    return {"symbols": len(panels), "mondays": len(weeks), "eligible_per_monday_min": min(per_week),
            "eligible_per_monday_max": max(per_week), "eligible_coin_days": int(days)}


def evaluate(panels: Mapping[str, Panel], *, n_paths: int = om.N_PATHS,
             progress: Optional[Callable[[str], None]] = None) -> Dict[str, Any]:
    _, h1 = run_h1(panels, n_paths=n_paths, progress=progress)
    h2 = run_h2(panels)
    return {"registration": "docs/PREREG_CRYPTO_LEVELS_20261208.md", "coverage": coverage(panels), "h1": h1, "h2": h2}


__all__ = [
    "FIRST_ORIGIN", "Fill", "Inst", "LAST_ORIGIN", "PTrade", "Panel", "coverage", "evaluate", "h2_verdict",
    "mondays", "origin_instances", "panels_from", "read_weekly", "run_h1", "run_h2", "run_h2_coin", "simulate_order",
    "summarize_h1", "summarize_side", "touch_outcome", "trade_from_fill", "weekly_diff", "weekly_r",
]
