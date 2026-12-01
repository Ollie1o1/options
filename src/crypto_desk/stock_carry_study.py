"""Registered estimator for `docs/PREREG_STOCK_PERP_CARRY_20261130.md`: long a stock, short its perp, against Treasury bills."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np

DAY_MS, HOUR_MS, BAR_MS = 86_400_000, 3_600_000, 14_400_000
OPEN_APR, KEEP_APR, MAX_OPEN, CAPITAL = 0.10, 0.06, 10, 1.5
MIN_PRINTS, MIN_VOLUME, VOLUME_DAYS, MAX_GAP = 160, 5e6, 20, 0.05
GROWTH_BPS, FULL_BPS, PERP_SLIP_BPS, STOCK_BPS = 0.9, 9.0, 5.0, 3.0
LIQUIDATION, MARGIN = 1.40, 0.5
T_MIN, NW_LAGS, MIN_POSITION_WEEKS, MIN_SYMBOLS, MIN_RECENT = 1.645, 4, 100, 5, 20


def _ms(y: int, m: int, d: int, h: int = 0) -> int:
    return int(dt.datetime(y, m, d, h, tzinfo=dt.timezone.utc).timestamp() * 1000)


HISTORY_START = _ms(2025, 12, 22)
FIRST_WEEK, LAST_WEEK, RECENT = _ms(2026, 1, 5), _ms(2026, 11, 16), _ms(2026, 8, 3)


@dataclass
class Market:
    """One perp and its stock. Bars are keyed by open time, funding by the hour it was paid, stock by the 16:00 UTC instant."""
    symbol: str
    growth: bool
    bars: Dict[int, Tuple[float, float, float]]          # open_ms -> (high, close, dollar volume)
    funding: Dict[int, float]
    stock: Dict[int, float]
    splits: Set[int] = field(default_factory=set)         # UTC midnight of each split date

    def perp(self, t: int) -> Optional[float]:
        bar = self.bars.get(t - BAR_MS)
        return bar[1] if bar is not None and bar[1] > 0.0 and bar[2] > 0.0 else None

    def pair(self, t: int) -> Optional[Tuple[float, float]]:
        p, s = self.perp(t), self.stock.get(t)
        return (p, s) if p is not None and s is not None and s > 0.0 and abs(p / s - 1.0) <= MAX_GAP else None


def decision_times(days: Sequence[int]) -> List[int]:
    """16:00 UTC on the first trading day of each ISO week, plus one closing date after the last week."""
    first: Dict[Tuple[int, int], int] = {}
    for d in sorted(days):
        iso = dt.datetime.fromtimestamp(d / 1000, dt.timezone.utc).isocalendar()
        first.setdefault((iso[0], iso[1]), d)
    out = [d + 16 * HOUR_MS for d in sorted(first.values()) if FIRST_WEEK <= d < LAST_WEEK + 14 * DAY_MS]
    cut = sum(t < LAST_WEEK + 7 * DAY_MS for t in out)
    return out[: cut + 1]


def trailing_apr(m: Market, t: int) -> Optional[float]:
    got = [m.funding[h] for h in range(t - 167 * HOUR_MS, t + HOUR_MS, HOUR_MS) if h in m.funding]
    return float(np.mean(got)) * 8760.0 if len(got) >= MIN_PRINTS else None


def eligible_apr(m: Market, t: int) -> Optional[float]:
    """Trailing funding when the market passes every registered screen at `t`, else None."""
    if m.pair(t) is None:
        return None
    day = t - t % DAY_MS
    vol: List[float] = []
    for d in range(day - VOLUME_DAYS * DAY_MS, day, DAY_MS):
        bars = [m.bars.get(d + i * BAR_MS) for i in range(6)]
        if any(b is None for b in bars):
            return None
        vol.append(sum(b[2] for b in bars if b is not None))
    return trailing_apr(m, t) if float(np.median(vol)) >= MIN_VOLUME else None


def has_split(m: Market, t0: int, t1: int) -> bool:
    return any(t0 < s + 16 * HOUR_MS <= t1 for s in m.splits)


def side_cost(m: Market) -> float:
    return ((GROWTH_BPS if m.growth else FULL_BPS) + PERP_SLIP_BPS + STOCK_BPS) / 1e4


@dataclass(frozen=True)
class Week:
    gross: float           # on the stock's starting value, before costs and financing
    days: float
    closed: bool           # the position could not be carried past this week
    reason: str
    funding: float


def hold(m: Market, t0: int, t1: int, trading: Sequence[int]) -> Optional[Week]:
    """One week long the stock and short the perp; None when the prices to measure it do not exist."""
    start = m.pair(t0)
    if start is None:
        return None
    p0, s0 = start
    end, closed, reason = t1, False, "carried"
    if m.perp(t1) is None or m.stock.get(t1) is None:
        earlier = [d + 16 * HOUR_MS for d in trading if t0 < d + 16 * HOUR_MS < t1]
        known = [t for t in earlier if m.perp(t) is not None and m.stock.get(t) is not None]
        if not known:
            return None
        end, closed, reason = known[-1], True, "missing"
    cut: Optional[int] = None
    for b in range(t0, end, BAR_MS):
        bar = m.bars.get(b)
        if bar is not None and bar[0] >= LIQUIDATION * p0:
            cut = b
            break
    fund = 0.0
    for h in range(t0 + HOUR_MS, (cut if cut is not None else end) + 1, HOUR_MS):
        rate = m.funding.get(h)
        if rate is None:
            continue
        b = h - 1 - (h - 1) % BAR_MS                       # the bar containing the moment before the print
        last = m.bars.get(b - BAR_MS) if b > t0 else None
        fund += rate * ((last[1] if last is not None else p0) / p0)
    perp = m.perp(end)
    if cut is not None:
        perp_ret, closed, reason = -MARGIN, True, "liquidated"
    else:
        assert perp is not None
        perp_ret = -(perp / p0 - 1.0)
    return Week(m.stock[end] / s0 - 1.0 + perp_ret + fund, (end - t0) / DAY_MS, closed, reason, fund)


def newey_west_t(x: np.ndarray, lags: int = NW_LAGS) -> float:
    n, e = len(x), x - x.mean()
    var = float(e @ e) / n
    for k in range(1, min(lags, n - 1) + 1):
        var += 2.0 * (1.0 - k / (lags + 1.0)) * float(e[k:] @ e[:-k]) / n
    return float(x.mean() / math.sqrt(var / n)) if var > 0.0 else 0.0


def _bill(bills: Mapping[int, float], t: int) -> float:
    """The last yield dated before the decision day."""
    known = [d for d in bills if d < t - t % DAY_MS]
    if not known:
        raise ValueError("No Treasury bill yield before the decision.")
    return bills[max(known)]


def simulate(markets: Mapping[str, Market], trading: Sequence[int], bills: Mapping[int, float]) -> Dict[str, Any]:
    """Position-weeks under the registered rule. Costs are kept apart so the stress can scale them."""
    times = decision_times(trading)
    rows: List[Dict[str, Any]] = []
    held: Dict[str, Dict[str, Any]] = {}
    dropped = eligible_weeks = 0
    for i, (t0, t1) in enumerate(zip(times, times[1:])):
        apr: Dict[str, float] = {}
        for name, m in markets.items():
            a = None if has_split(m, t0, t1) else eligible_apr(m, t0)
            if a is not None:
                apr[name] = a
        eligible_weeks += len(apr)
        keep = [s for s in held if s in apr and apr[s] >= KEEP_APR]
        for s in [x for x in held if x not in keep]:
            held.pop(s)["cost"] += side_cost(markets[s])
        fresh = sorted((s for s in apr if s not in held and apr[s] >= OPEN_APR), key=lambda s: (-apr[s], s))
        entering = fresh[: MAX_OPEN - len(held)]
        for s in [*keep, *entering]:
            got = hold(markets[s], t0, t1, trading)
            if got is None:
                dropped += 1
                prior = held.pop(s, None)
                if prior is not None:
                    prior["cost"] += side_cost(markets[s])
                continue
            row: Dict[str, Any] = {"week": i, "t0": t0, "symbol": s, "gross": got.gross, "funding": got.funding, "reason": got.reason,
                   "cost": side_cost(markets[s]) if s in entering else 0.0, "apr": apr[s],
                   "financing": _bill(bills, t0) * got.days / 365.0}
            rows.append(row)
            held[s] = row
            if got.closed:
                row["cost"] += side_cost(markets[s])
                del held[s]
    for s, row in held.items():
        row["cost"] += side_cost(markets[s])
    return {"times": times, "rows": rows, "dropped": dropped, "eligible": eligible_weeks}


def excess(row: Mapping[str, Any], cost_mult: float = 1.0) -> float:
    """One position-week's contribution to the whole book, in excess of the bill."""
    return float(((row["gross"] - cost_mult * row["cost"]) / CAPITAL - row["financing"]) / MAX_OPEN)


def _by_month(times: Sequence[int], w: np.ndarray) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for t, v in zip(times, w):
        k = dt.datetime.fromtimestamp(t / 1000, dt.timezone.utc).strftime("%Y-%m")
        out[k] = out.get(k, 0.0) + float(v)
    return out


def evaluate(markets: Mapping[str, Market], trading: Sequence[int], bills: Mapping[int, float]) -> Dict[str, Any]:
    sim = simulate(markets, trading, bills)
    rows, times = sim["rows"], sim["times"]
    n = len(times) - 1

    def weekly(mult: float = 1.0, skip: Optional[str] = None) -> np.ndarray:
        out = np.zeros(n)
        for r in rows:
            if r["symbol"] != skip:
                out[r["week"]] += excess(r, mult)
        return out

    w = weekly()
    by_symbol: Dict[str, float] = {}
    for r in rows:
        by_symbol[r["symbol"]] = by_symbol.get(r["symbol"], 0.0) + excess(r)
    best = max(by_symbol, key=lambda s: by_symbol[s]) if by_symbol else None
    recent = np.array([t >= RECENT for t in times[:-1]])
    recent_rows = sum(r["t0"] >= RECENT for r in rows)
    t_stat = newey_west_t(w)
    checks = {
        "t_and_mean": bool(t_stat >= T_MIN and w.mean() > 0.0),
        "mean_2x": bool(weekly(2.0).mean() > 0.0),
        "recent_mean": bool(w[recent].mean() > 0.0),
        "without_best": bool(weekly(1.0, best).mean() > 0.0),
    }
    enough = len(rows) >= MIN_POSITION_WEEKS and len(by_symbol) >= MIN_SYMBOLS
    others = checks["t_and_mean"] and checks["mean_2x"] and checks["without_best"]
    if not enough or (recent_rows < MIN_RECENT and others):
        verdict = "INCONCLUSIVE"
    else:
        verdict = "PASS" if all(checks.values()) and recent_rows >= MIN_RECENT else "FAIL"
    per_row = [excess(r) * MAX_OPEN for r in rows]
    return {
        "verdict": verdict, "checks": checks, "weeks": n, "position_weeks": len(rows), "symbols": len(by_symbol),
        "recent_position_weeks": recent_rows, "dropped": sim["dropped"], "eligible_market_weeks": sim["eligible"],
        "t": t_stat, "mean_weekly": float(w.mean()), "annual_on_book": float(w.mean() * 52.0),
        "annual_on_deployed": float(np.mean(per_row) * 52.0) if per_row else 0.0, "capital_used": len(rows) / (n * MAX_OPEN),
        "mean_2x": float(weekly(2.0).mean()), "recent_mean": float(w[recent].mean()),
        "without_best": float(weekly(1.0, best).mean()), "best": best,
        "mean_funding_bps": float(np.mean([r["funding"] for r in rows]) * 1e4) if rows else 0.0,
        "mean_gross_bps": float(np.mean([r["gross"] for r in rows]) * 1e4) if rows else 0.0,
        "mean_cost_bps": float(np.mean([r["cost"] for r in rows]) * 1e4) if rows else 0.0,
        "worst_position_week": min(per_row) if per_row else 0.0, "worst_book_week": float(w.min()),
        "reasons": {k: sum(r["reason"] == k for r in rows) for k in ("carried", "missing", "liquidated")},
        "by_symbol": dict(sorted(by_symbol.items(), key=lambda kv: -kv[1])), "by_month": _by_month(times, w),
    }


__all__ = ["Market", "decision_times", "eligible_apr", "evaluate", "excess", "hold", "newey_west_t", "simulate"]
