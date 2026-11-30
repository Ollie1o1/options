"""Registered estimator for `docs/PREREG_CRYPTO_IDEAS_20261130.md`: four simple rules on Binance perps 2020-01..2024-05.

Signals at the close of day t, entry at the open of t+1, fixed 10% weights, no leverage. Holdout outcomes are computed
only for rules that pass discovery.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, NamedTuple, Optional, Tuple

import numpy as np

from src.crypto_desk.archive import DAY_MS, DB_PATH, open_db

ORIGIN = np.datetime64("2020-01-01")
N_DAYS = 1700
ORIGIN_MS = int(ORIGIN.astype("datetime64[ms]").astype(np.int64))
WEIGHT, MAX_POSITIONS = 0.10, 10
MIN_ADV = 5_000_000.0
STOP_FRAC, STOP_EXTRA_BPS = 0.40, 25.0
DISCOVERY_T, HOLDOUT_T, MIN_TRADES, MAX_DRAWDOWN = 2.24, 1.645, 100, 0.35
LISTING_FROM = int((np.datetime64("2020-03-01") - ORIGIN).astype(int))


class Window(NamedTuple):
    name: str
    first: np.datetime64
    last: np.datetime64


DISCOVERY = Window("discovery", np.datetime64("2020-03-01"), np.datetime64("2023-04-26"))
HOLDOUT = Window("holdout", np.datetime64("2023-06-01"), np.datetime64("2024-04-26"))


@dataclass
class Coin:
    """Daily arrays on one grid from ORIGIN; NaN where the coin did not trade."""

    open_: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    qv: np.ndarray
    f_ts: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    f_rate: np.ndarray = field(default_factory=lambda: np.empty(0))

    @classmethod
    def empty(cls) -> "Coin":
        return cls(*(np.full(N_DAYS, np.nan) for _ in range(5)))

    def put(
        self, n0: int, *, open_: np.ndarray, high: np.ndarray, low: np.ndarray, close: np.ndarray, qv: np.ndarray
    ) -> None:
        n = min(len(close), N_DAYS - n0)
        for dst, src in ((self.open_, open_), (self.high, high), (self.low, low), (self.close, close), (self.qv, qv)):
            dst[n0:n0 + n] = src[:n]

    def set_funding(self, ts: np.ndarray, rates: np.ndarray) -> None:
        order = np.argsort(ts)
        self.f_ts, self.f_rate = ts[order], rates[order]

    def funding_sum(self, after_ms: int, through_ms: int) -> Tuple[float, int]:
        """Sum and count of prints in `(after_ms, through_ms]`."""
        a = int(np.searchsorted(self.f_ts, after_ms, side="right"))
        b = int(np.searchsorted(self.f_ts, through_ms, side="right"))
        return float(self.f_rate[a:b].sum()), b - a


@dataclass
class Trade:
    coin: str
    side: int
    signal_day: int
    entry_day: int
    exit_day: int
    exit_reason: str
    gross_bps: float
    funding_bps: float
    cost_bps: float
    funding_prints: int

    @property
    def net_bps(self) -> float:
        return self.gross_bps + self.funding_bps - self.cost_bps


@dataclass
class RuleResult:
    trades: List[Trade]
    weekly: np.ndarray
    weekly_2x: np.ndarray
    drawdown: float


def day_ms(day: int) -> int:
    return ORIGIN_MS + day * DAY_MS


def weekday(day: int) -> int:
    """Monday = 0. ORIGIN is a Wednesday."""
    return (day + 2) % 7


def cost_bps(adv_usd: float) -> float:
    return 6.0 if adv_usd >= 1e8 else 10.0 if adv_usd >= 2e7 else 20.0


def _rolling_mean(x: np.ndarray, n: int) -> np.ndarray:
    """Mean of the last n values ending at t, NaN unless all n are present."""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    bad = np.r_[0, np.cumsum(~ok)]
    cum = np.r_[0.0, np.cumsum(np.where(ok, x, 0.0))]
    full = (bad[n:] - bad[:-n]) == 0
    out[n - 1:] = np.where(full, (cum[n:] - cum[:-n]) / n, np.nan)
    return out


class _Panel:
    """Point-in-time statistics for one coin; index t uses only days <= t."""

    def __init__(self, c: Coin) -> None:
        self.c = c
        idx = np.flatnonzero(np.isfinite(c.close) & np.isfinite(c.qv))
        self.first = int(idx[0]) if len(idx) else -1
        self.adv30 = _rolling_mean(c.qv, 30)
        self.adv20_prev = np.r_[np.nan, _rolling_mean(c.qv, 20)[:-1]]
        self.ret1 = np.r_[np.nan, c.close[1:] / c.close[:-1] - 1.0]
        self.ret28 = np.r_[np.full(28, np.nan), c.close[28:] / c.close[:-28] - 1.0]


Panels = Mapping[str, _Panel]
Picks = List[Tuple[str, int, float]]  # coin, side, average daily volume, in registered order


def _trend(panels: Panels, t: int) -> Picks:
    if weekday(t) != 6:
        return []
    eligible = [(c, float(p.adv30[t])) for c, p in panels.items() if p.adv30[t] >= MIN_ADV]
    top = sorted(eligible, key=lambda x: (-x[1], x[0]))[:10]
    out: Picks = []
    for c, adv in top:
        r = panels[c].ret28[t]
        if np.isfinite(r) and r != 0.0:
            out.append((c, 1 if r > 0 else -1, adv))
    return out


def _fade_funding(panels: Panels, t: int) -> Picks:
    found: List[Tuple[float, str, int, float]] = []
    for c, p in panels.items():
        if not p.adv30[t] >= MIN_ADV:
            continue
        total, n = p.c.funding_sum(day_ms(t - 2), day_ms(t + 1))
        apr = total / 3.0 * 365.0
        if n >= 6 and abs(apr) >= 1.0:
            found.append((-abs(apr), c, -1 if apr > 0 else 1, float(p.adv30[t])))
    return [(c, s, adv) for _, c, s, adv in sorted(found)]


def _new_listing(panels: Panels, t: int) -> Picks:
    found: List[Tuple[float, str]] = []
    for c, p in panels.items():
        if p.first < LISTING_FROM or t != p.first + 6:
            continue
        seg = p.c.qv[p.first:t + 1]
        if np.isfinite(seg).all() and seg.mean() >= MIN_ADV:
            found.append((-float(seg.mean()), c))
    return [(c, -1, -neg) for neg, c in sorted(found)]


def _blowoff(panels: Panels, t: int) -> Picks:
    found: List[Tuple[float, str, float]] = []
    for c, p in panels.items():
        if p.adv30[t] >= MIN_ADV and p.ret1[t] >= 0.30 and p.c.qv[t] >= 3.0 * p.adv20_prev[t]:
            found.append((-float(p.ret1[t]), c, float(p.adv30[t])))
    return [(c, -1, adv) for _, c, adv in sorted(found)]


class _Rule(NamedTuple):
    signal: Callable[[Panels, int], Picks]
    hold: int
    stop: bool


RULES: Dict[str, _Rule] = {
    "trend_majors": _Rule(_trend, 7, False),
    "fade_funding": _Rule(_fade_funding, 5, False),
    "new_listing_short": _Rule(_new_listing, 30, True),
    "blowoff_short": _Rule(_blowoff, 5, True),
}


@dataclass
class _Pos:
    coin: str
    side: int
    signal_day: int
    entry_day: int
    exit_day: int
    entry_px: float
    mark: float
    bps: float
    gross: float = 0.0
    funding: float = 0.0
    prints: int = 0


class _Book:
    """Daily profit at 1x and 2x trading cost, plus the closed trades."""

    def __init__(self) -> None:
        self.pnl, self.pnl_2x = np.zeros(N_DAYS), np.zeros(N_DAYS)
        self.active: Dict[str, _Pos] = {}
        self.trades: List[Trade] = []

    def add(self, day: int, move: float, cost: float) -> None:
        self.pnl[day] += WEIGHT * (move - cost / 1e4)
        self.pnl_2x[day] += WEIGHT * (move - 2.0 * cost / 1e4)

    def open(self, p: _Pos) -> None:
        self.active[p.coin] = p
        self.add(p.entry_day, 0.0, p.bps)

    def close(self, p: _Pos, day: int, px: float, reason: str, extra_bps: float = 0.0) -> None:
        move = p.side * (px - p.mark) / p.entry_px
        exit_cost = p.bps + extra_bps
        self.add(day, move, exit_cost)
        self.trades.append(Trade(
            p.coin, p.side, p.signal_day, p.entry_day, day, reason, (p.gross + move) * 1e4, p.funding * 1e4,
            p.bps + exit_cost, p.prints,
        ))
        del self.active[p.coin]


def _trades_on(c: Coin, d: int) -> bool:
    return bool(np.isfinite(c.open_[d]) and np.isfinite(c.close[d]) and c.open_[d] > 0.0)


def run_rule(rule: str, coins: Mapping[str, Coin], window: Window) -> RuleResult:
    """Simulate one rule over one window. Entries only inside the window; positions then run to their exit."""
    spec = RULES[rule]
    panels = {c: _Panel(k) for c, k in coins.items()}
    first = int((window.first - ORIGIN).astype(int))
    last = int((window.last - ORIGIN).astype(int))
    book = _Book()
    for d in range(first, min(last + spec.hold + 2, N_DAYS - 1) + 1):
        for p in list(book.active.values()):
            c = panels[p.coin].c
            if not _trades_on(c, d):
                book.close(p, d - 1, p.mark, "delisted")
            elif d >= p.exit_day:
                book.close(p, d, float(c.open_[d]), "time")
        if d <= last:
            for coin, side, adv in spec.signal(panels, d - 1):
                if len(book.active) >= MAX_POSITIONS:
                    break
                c = panels[coin].c
                if coin in book.active or not _trades_on(c, d):
                    continue
                px = float(c.open_[d])
                book.open(_Pos(coin, side, d - 1, d, d + spec.hold, px, px, cost_bps(adv)))
        for p in list(book.active.values()):
            c = panels[p.coin].c
            level = p.entry_px * (1.0 + STOP_FRAC)
            if spec.stop and p.side < 0 and c.high[d] >= level:
                fill = level if d == p.entry_day else max(level, float(c.open_[d]))
                book.close(p, d, fill, "stop", STOP_EXTRA_BPS)
                continue
            rate, n = c.funding_sum(day_ms(d), day_ms(d + 1))
            move, carry = p.side * (float(c.close[d]) - p.mark) / p.entry_px, -p.side * rate
            p.gross, p.funding, p.prints, p.mark = p.gross + move, p.funding + carry, p.prints + n, float(c.close[d])
            book.add(d, move + carry, 0.0)

    last_day = max([t.exit_day for t in book.trades] + [last])
    start = first - weekday(first)
    n_weeks = (last_day - start) // 7 + 1

    def by_week(daily: np.ndarray) -> np.ndarray:
        return np.array([daily[max(0, start + 7 * i):start + 7 * i + 7].sum() for i in range(n_weeks)])

    curve = np.r_[0.0, np.cumsum(book.pnl[first:last_day + 1])]
    peak = np.maximum.accumulate(curve)
    book.trades.sort(key=lambda t: (t.entry_day, t.coin))
    return RuleResult(book.trades, by_week(book.pnl), by_week(book.pnl_2x), float(np.max((peak - curve) / (1.0 + peak))))


def weekly_stats(weekly: np.ndarray) -> Dict[str, Any]:
    n = len(weekly)
    mean = float(np.mean(weekly)) if n else 0.0
    sd = float(np.std(weekly, ddof=1)) if n > 1 else 0.0
    return {
        "weeks": n, "mean": mean, "t": mean / (sd / math.sqrt(n)) if sd > 0.0 else 0.0,
        "sharpe": mean / sd * math.sqrt(52.0) if sd > 0.0 else 0.0,
    }


def passes_discovery(*, t: float, mean: float, mean_2x: float, trades: int, drawdown: float) -> bool:
    return t >= DISCOVERY_T and mean > 0.0 and mean_2x > 0.0 and trades >= MIN_TRADES and drawdown < MAX_DRAWDOWN


def _avg(values: List[float]) -> Optional[float]:
    return float(np.mean(values)) if values else None


def summarize(r: RuleResult) -> Dict[str, Any]:
    ts = r.trades
    net = [t.net_bps for t in ts]
    return {
        **weekly_stats(r.weekly), "mean_2x": weekly_stats(r.weekly_2x)["mean"], "drawdown": r.drawdown, "trades": len(ts),
        "avg_net_bps": _avg(net), "avg_gross_bps": _avg([t.gross_bps for t in ts]),
        "avg_funding_bps": _avg([t.funding_bps for t in ts]), "avg_cost_bps": _avg([t.cost_bps for t in ts]),
        "win_rate": _avg([float(x > 0) for x in net]), "worst_bps": min(net) if net else None,
        "stops": sum(t.exit_reason == "stop" for t in ts), "delisted": sum(t.exit_reason == "delisted" for t in ts),
        "no_funding_frac": _avg([float(t.funding_prints == 0) for t in ts]),
        "by_side": {name: {"trades": sum(t.side == s for t in ts), "avg_net_bps": _avg([t.net_bps for t in ts if t.side == s])}
                    for name, s in (("long", 1), ("short", -1))},
    }


def run_all(coins: Mapping[str, Coin]) -> Dict[str, Dict[str, Any]]:
    """Discovery for every rule; the holdout only for those that pass."""
    out: Dict[str, Dict[str, Any]] = {}
    for rule in RULES:
        disc = summarize(run_rule(rule, coins, DISCOVERY))
        hold: Optional[Dict[str, Any]] = None
        verdict = "FAILED"
        if passes_discovery(**{k: disc[k] for k in ("t", "mean", "mean_2x", "trades", "drawdown")}):
            hold = summarize(run_rule(rule, coins, HOLDOUT))
            if hold["mean"] > 0.0:
                verdict = "LEAD" if hold["mean_2x"] > 0.0 and hold["t"] >= HOLDOUT_T else "SPECULATIVE"
        out[rule] = {"verdict": verdict, "discovery": disc, "holdout": hold}
    return out


def load_coins(*, db_path: str = DB_PATH) -> Dict[str, Coin]:
    out: Dict[str, Coin] = {}
    funding: Dict[str, List[Tuple[int, float]]] = {}
    with open_db(db_path) as conn:
        for sym, ms, o, h, lo, c, qv in conn.execute("SELECT symbol, day_ms, o, h, l, c, qv FROM klines"):
            i = int((ms - ORIGIN_MS) // DAY_MS)
            # A bar without volume is a placeholder around a listing or delisting, not trading
            if not 0 <= i < N_DAYS or c <= 0.0 or qv <= 0.0:
                continue
            coin = out.setdefault(sym, Coin.empty())
            coin.open_[i], coin.high[i], coin.low[i], coin.close[i], coin.qv[i] = o, h, lo, c, qv
        for sym, ts, rate in conn.execute("SELECT symbol, ts_ms, rate FROM funding"):
            funding.setdefault(sym, []).append((ts, rate))
    for sym, rows in funding.items():
        if sym in out:
            out[sym].set_funding(np.array([t for t, _ in rows], dtype=np.int64), np.array([r for _, r in rows], dtype=float))
    return out


__all__ = [
    "Coin", "DISCOVERY", "HOLDOUT", "ORIGIN", "RULES", "RuleResult", "Trade", "Window", "cost_bps", "load_coins",
    "passes_discovery", "run_all", "run_rule", "summarize", "weekly_stats",
]
