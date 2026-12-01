"""Registered estimator for `docs/PREREG_CRYPTO_MICROSTRUCTURE_SCANNER.md`: the OI-compression squeeze and persistent carry.

Daily decisions at 00:00 UTC on Hyperliquid 2023-08-01 to 2024-06-12. The trigger rules, stops and leverage are imported
from the code that scans live. `evaluate` is pure; `download` and `audit` compute no return.
"""
from __future__ import annotations

import datetime as dt
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.alloc.report import promotion_verdict
from src.alloc.validate import deflated_sharpe, effective_n
from src.crypto_desk import features as ft
from src.crypto_desk.pricing import FeeSchedule, HOURS_PER_YEAR, isolated_liquidation_price
from src.crypto_desk.scanners import (
    CARRY_LEVERAGE_STEPS,
    CARRY_MIN_LIQ_DIST,
    DEFAULT_CARRY_EXPECTED_HOLD_DAYS,
    PLAYBOOK_OI_COMPRESSION,
    PLAYBOOK_PERSISTENT_CARRY,
    BtcRegimeGate,
    assess_btc_gate,
    compute_atr,
    regime_action,
    squeeze_levels,
)
from src.crypto_desk.validation import BacktestCostModel
from src.paths import repo_path

HOUR_MS, DAY_MS = 3_600_000, 86_400_000


def _ms(y: int, m: int, d: int) -> int:
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


HISTORY_START, FIRST_DECISION = _ms(2023, 1, 1), _ms(2023, 8, 1)
END = _ms(2024, 6, 13)                   # nothing at or after this is read: later data is spent
MIN_ADV = 5_000_000.0
ADV_DAYS, ATR_DAYS = 14, 14
WEIGHT, MAX_POSITIONS = 0.10, 10
SQUEEZE_HOLD, CARRY_HOLD = 3, 21
REBALANCE_FRAC = 0.75
LIQ_NOTIONAL = 10_000.0
N_TRIALS = 13                            # every crypto rule this repo has tested, these two included
FOLDER = "data/micro_study"
COSTS = BacktestCostModel()
Say = Callable[[str], None]


@dataclass
class Coin:
    bars: pd.DataFrame                   # UTC daily index; open high low close volume
    funding: Dict[int, Tuple[float, float]] = field(default_factory=dict)     # hour -> (rate, premium)
    oi: Optional[pd.Series] = None
    max_leverage: int = 10

    def __post_init__(self) -> None:
        self.rows: Dict[int, Tuple[float, float, float, float]] = {
            int(t): (float(o), float(h), float(lo), float(c)) for t, o, h, lo, c in zip(
                self.bars["open_time_ms"], self.bars["open"], self.bars["high"], self.bars["low"], self.bars["close"])}
        self.value: Dict[int, float] = {
            int(t): float(c) * float(v) for t, c, v in zip(self.bars["open_time_ms"], self.bars["close"], self.bars["volume"])}

    def adv(self, day: int) -> Optional[float]:
        """Mean dollar volume of the 14 complete days before `day`. Every day must be there."""
        got = [self.value.get(day - i * DAY_MS) for i in range(1, ADV_DAYS + 1)]
        have = [x for x in got if x is not None]
        return sum(have) / ADV_DAYS if len(have) == ADV_DAYS else None

    def before(self, day: int) -> pd.DataFrame:
        return self.bars[self.bars["open_time_ms"] < day]

    def prints(self, after: int, through: int) -> List[Tuple[int, float, float]]:
        """Funding prints in `(after, through]`."""
        out = []
        for t in range((after // HOUR_MS + 1) * HOUR_MS, through + 1, HOUR_MS):
            got = self.funding.get(t)
            if got is not None:
                out.append((t, *got))
        return out


@dataclass
class Trade:
    coin: str
    side: str
    entry: int
    exit: int = 0
    reason: str = ""
    gross: float = 0.0                   # price or basis, before funding and costs
    funding: float = 0.0
    prints: int = 0
    cost_rest: float = 0.0
    cost_cross: float = 0.0
    hurdle: float = 0.0
    scale: float = 1.0                   # position notional over the capital it uses
    daily: Dict[int, float] = field(default_factory=dict)      # gross plus funding less hurdle, by day

    def net(self, path: str) -> float:
        """Return on the capital used: `rest`, `cross` or `rest2x`."""
        cost = {"rest": self.cost_rest, "cross": self.cost_cross, "rest2x": 2.0 * self.cost_rest}[path]
        return (self.gross + self.funding - cost) * self.scale - self.hurdle


# ── Signals ───────────────────────────────────────────────────────────────

def _rates(c: Coin, day: int) -> np.ndarray:
    ps = c.prints(day - ft.FUNDING_WINDOW_DAYS * DAY_MS, day)
    if not ps or day - ps[-1][0] > ft.FUNDING_MAX_STALENESS_HOURS * HOUR_MS:
        return np.array([], dtype=float)
    return np.array([p[1] for p in ps], dtype=float)


def squeeze_signal(c: Coin, day: int, gate: BtcRegimeGate) -> Optional[Tuple[str, float, float, float]]:
    """`(side, stop, target, abs z)` at 00:00 UTC of `day`, from data before it, or None."""
    if regime_action(gate, PLAYBOOK_OI_COMPRESSION) == "suppress" or day not in c.rows:
        return None
    rates, prev = _rates(c, day), c.rows.get(day - DAY_MS)
    if len(rates) == 0 or prev is None:
        return None
    stats, atr = ft.zscore(float(rates[-1]), rates), compute_atr(c.before(day), ATR_DAYS)
    if stats is None or atr is None or not atr > 0.0:
        return None
    _, high, low, close = prev
    rng = ft.RangeStats(high, low, (high - low) / close, atr / close, (high - low) / atr)
    side = ft.squeeze_side(
        z=stats.z, funding_hourly=float(rates[-1]), oi_change_24h=ft.oi_change(c.oi, asof_ms=day), range_atr=rng.ratio)
    if side is None:
        return None
    stop, target = squeeze_levels(side, c.rows[day][0], rng, atr)
    return (side, stop, target, abs(stats.z)) if stop > 0.0 and target > 0.0 else None


def carry_leverage(c: Coin, px: float) -> Tuple[float, float]:
    """`(leverage, liquidation distance)` by the live rule, with today's leverage limit for the coin."""
    for lev in CARRY_LEVERAGE_STEPS:
        if lev > c.max_leverage:
            continue
        liq = isolated_liquidation_price(
            px, "short", lev, notional_usd=LIQ_NOTIONAL, max_leverage=c.max_leverage,
            taker_close_fee=FeeSchedule().effective_perp_taker)
        if lev <= liq.tier_max_leverage and not liq.immediately_liquidatable and liq.liq_dist_frac >= CARRY_MIN_LIQ_DIST:
            return lev, liq.liq_dist_frac
    liq = isolated_liquidation_price(px, "short", 1.0, notional_usd=LIQ_NOTIONAL, max_leverage=c.max_leverage)
    return 1.0, liq.liq_dist_frac


def carry_signal(c: Coin, day: int) -> Optional[float]:
    """Current hourly rate when persistent carry triggers, else None. Predicted funding is not archived, so decay uses history."""
    rates = _rates(c, day)
    if len(rates) == 0 or day not in c.rows or day not in c.funding:
        return None
    rate = float(rates[-1])
    be = ft.breakeven_hours(rate)["spot_perp_maker"]
    if be is None or be > ft.CARRY_MAX_BREAKEVEN_HOURS or not ft.carry_is_persistent(ft.recent_funding_ratio(rates)):
        return None
    lev, _ = carry_leverage(c, c.rows[day][0])
    amortized = ft.round_trip_cost_bps()["spot_perp_maker"] / 1e4 * 365.0 / DEFAULT_CARRY_EXPECTED_HOLD_DAYS
    return rate if (rate * HOURS_PER_YEAR - amortized) / (1.0 + 1.0 / lev) > ft.CARRY_HURDLE_APR else None


# ── Trades ────────────────────────────────────────────────────────────────

def squeeze_trade(name: str, c: Coin, day: int, side: str, stop: float, target: float, adv: float) -> Trade:
    """Enter at the open of `day`. A stop beats a target inside one bar and a gap fills at the worse open."""
    sign = 1.0 if side == "long" else -1.0
    entry, mark = c.rows[day][0], c.rows[day][0]
    t = Trade(name, side, day)
    last_fill, stopped = day, False
    for i in range(SQUEEZE_HOLD):
        d = day + i * DAY_MS
        row = c.rows.get(d) if d < END else None
        if row is None:
            t.reason = "no_bar"
            break
        o, h, lo, close = row
        hit_stop = lo <= stop if side == "long" else h >= stop
        hit_target = h >= target if side == "long" else lo <= target
        px, last_fill = close, d + DAY_MS
        if hit_stop:
            px, t.reason, stopped = (min(o, stop) if side == "long" else max(o, stop)), "stop", True
        elif hit_target:
            px, t.reason = target, "target"
        move = sign * (px - mark) / entry
        # An intraday exit time is unknown, so the bar's funding is charged in full when it costs and half when it pays
        ps = c.prints(d, d + DAY_MS)
        fund = sum(-sign * r * (o / entry) for _, r, _p in ps)
        if t.reason in ("stop", "target") and fund > 0.0:
            fund *= 0.5
        t.gross, t.funding, t.prints, mark = t.gross + move, t.funding + fund, t.prints + len(ps), px
        t.daily[d] = move + fund
        if t.reason:
            break
    t.reason = t.reason or "time"
    t.exit = last_fill
    t.cost_rest, t.cost_cross = COSTS.directional_costs(adv, exited_via_stop=stopped)
    return t


def carry_trade(name: str, c: Coin, day: int, adv: float) -> Trade:
    """Long spot, short the perp. Price risk is the basis, plus losing the margin if a bar reaches liquidation."""
    entry = c.rows[day][0]
    lev, liq_dist = carry_leverage(c, entry)
    t = Trade(name, "carry", day, scale=1.0 / (1.0 + 1.0 / lev))
    premium, forced = c.funding[day][1], False
    for i in range(CARRY_HOLD):
        d = day + i * DAY_MS
        row = c.rows.get(d) if d < END else None
        if row is None:
            t.reason = "no_bar"
            break
        o, h, _, close = row
        ps = c.prints(d, d + DAY_MS)
        fund = sum(r * (o / entry) / (1.0 + p) for _, r, p in ps)
        after = c.funding.get(d + DAY_MS)
        new = after[1] if after is not None else premium
        move = premium - new
        if h >= entry * (1.0 + liq_dist):
            # The margin is gone and the spot leg is left unhedged. A recovery above that loss is not credited.
            move, fund, t.reason, forced = min(0.0, close / entry - 1.0 - 1.0 / lev) - t.gross, 0.0, "liquidation", True
        elif h >= entry * (1.0 + REBALANCE_FRAC * liq_dist):
            t.reason, forced = "price_rise", True
        else:
            mean24 = float(np.mean([r for _, r, _p in ps])) if ps else 0.0
            if mean24 * HOURS_PER_YEAR / (1.0 + 1.0 / lev) < ft.CARRY_HURDLE_APR:
                t.reason = "funding_faded"
        charge = ft.CARRY_HURDLE_APR / 365.0
        t.gross, t.funding, t.hurdle, t.prints = t.gross + move, t.funding + fund, t.hurdle + charge, t.prints + len(ps)
        t.daily[d], premium, t.exit = (move + fund) * t.scale - charge, new, d + DAY_MS
        if t.reason:
            break
    t.reason, t.exit = t.reason or "time", t.exit or day
    t.cost_rest, t.cost_cross = COSTS.carry_costs(adv, hl_native_spot=True)
    if forced:
        f = COSTS.fee_schedule
        t.cost_rest += f.effective_perp_taker - f.effective_perp_maker + COSTS.perp_one_way_slippage_bps(adv) / 1e4
    return t


def run_rule(rule: str, coins: Mapping[str, Coin], gates: Mapping[int, BtcRegimeGate]) -> List[Trade]:
    """One position per coin, at most ten, strongest first. An entry must be able to reach its time exit before END."""
    squeeze = rule == PLAYBOOK_OI_COMPRESSION
    hold = SQUEEZE_HOLD if squeeze else CARRY_HOLD
    trades: List[Trade] = []
    busy: Dict[str, int] = {}
    for day in range(FIRST_DECISION, END - hold * DAY_MS + 1, DAY_MS):
        busy = {c: e for c, e in busy.items() if e > day}
        found: List[Tuple[float, str, float, Any]] = []
        for name, c in coins.items():
            adv = c.adv(day)
            if name in busy or adv is None or adv < MIN_ADV:
                continue
            if squeeze:
                sig = squeeze_signal(c, day, gates[day])
                if sig is not None:
                    found.append((-sig[3], name, adv, sig))
            else:
                rate = carry_signal(c, day)
                if rate is not None:
                    found.append((-rate, name, adv, None))
        for _, name, adv, sig in sorted(found, key=lambda x: (x[0], x[1]))[:MAX_POSITIONS - len(busy)]:
            c = coins[name]
            t = squeeze_trade(name, c, day, sig[0], sig[1], sig[2], adv) if squeeze else carry_trade(name, c, day, adv)
            # Re-entry is possible at the next decision after the exit bar closes
            busy[name] = max(t.exit, day + DAY_MS)
            trades.append(t)
    return trades


def weekly(trades: Sequence[Trade], path: str) -> Tuple[np.ndarray, float]:
    """Weekly book returns (weeks without a position are zero) and the maximum drawdown of the daily curve."""
    daily: Dict[int, float] = {d: 0.0 for d in range(FIRST_DECISION, END, DAY_MS)}
    for t in trades:
        for d, r in t.daily.items():
            daily[d] += WEIGHT * r
        cost = {"rest": t.cost_rest, "cross": t.cost_cross, "rest2x": 2.0 * t.cost_rest}[path] * t.scale
        daily[t.entry] += -WEIGHT * cost / 2.0
        daily[max(t.daily, default=t.entry)] += -WEIGHT * cost / 2.0
    x = np.array([daily[d] for d in sorted(daily)], dtype=float)
    curve = np.r_[0.0, np.cumsum(x)]
    peak = np.maximum.accumulate(curve)
    n = len(x) // 7
    return x[:n * 7].reshape(n, 7).sum(axis=1), float(np.max((peak - curve) / (1.0 + peak)))


def _t(x: np.ndarray) -> Tuple[float, float]:
    sd = float(np.std(x, ddof=1)) if len(x) > 1 else 0.0
    if sd <= 0.0:
        return 0.0, 0.0
    ratio = float(np.mean(x)) / sd
    return ratio * math.sqrt(len(x)), ratio * math.sqrt(52.0)


def summarize(trades: Sequence[Trade]) -> Dict[str, Any]:
    out: Dict[str, Any] = {"trades": len(trades)}
    if len(trades) < 3:
        return {**out, "verdict": "INSUFFICIENT"}
    rest = np.array([t.net("rest") for t in trades], dtype=float)
    wk, dd = weekly(trades, "rest")
    tstat, sharpe = _t(wk)
    n_eff = effective_n([t.entry for t in trades], [t.exit for t in trades])
    means = {p: float(np.mean([t.net(p) for t in trades])) * 1e4 for p in ("rest", "cross", "rest2x")}
    gross = np.array([t.gross for t in trades], dtype=float)
    by_coin: Dict[str, float] = {}
    for t in trades:
        by_coin[t.coin] = by_coin.get(t.coin, 0.0) + t.net("rest")
    top = max(by_coin, key=lambda k: by_coin[k])
    out.update({
        "weeks": len(wk), "t_weekly": tstat, "sharpe": sharpe, "max_drawdown": dd, "win_rate": float(np.mean(rest > 0.0)),
        "n_eff": n_eff, "n_trials": N_TRIALS, "dsr": deflated_sharpe(rest, N_TRIALS, n_eff),
        "dsr_undeflated": deflated_sharpe(rest, 1, n_eff), "net_bps": means, "gross_bps": float(gross.mean()) * 1e4,
        "gross_se_bps": _entry_week_se(trades) * 1e4, "funding_bps": float(np.mean([t.funding for t in trades])) * 1e4,
        "cost_bps": {"rest": float(np.mean([t.cost_rest for t in trades])) * 1e4,
                     "cross": float(np.mean([t.cost_cross for t in trades])) * 1e4},
        "t_cross": _t(weekly(trades, "cross")[0])[0], "worst_bps": float(rest.min()) * 1e4,
        "weeks_positive": int((wk > 0).sum()), "weeks_traded": int((wk != 0).sum()),
        "reasons": {r: sum(t.reason == r for t in trades) for r in sorted({t.reason for t in trades})},
        "sides": {s: {"n": sum(t.side == s for t in trades), "net_bps": float(np.mean([t.net("rest") for t in trades if t.side == s])) * 1e4}
                  for s in sorted({t.side for t in trades})},
        "coins": len(by_coin), "top_coin": top,
        "net_bps_without_top_coin": float(np.mean([t.net("rest") for t in trades if t.coin != top])) * 1e4 if len(by_coin) > 1 else None,
        "no_funding_trades": sum(t.prints == 0 for t in trades),
    })
    out["promotion"] = promotion_verdict({
        "n": len(trades), "dsr": out["dsr"], "tstat_clustered": tstat, "by_stratum": {"broad": {"pnl": float(rest.sum())}},
    })
    out["verdict"] = classify(out)
    return out


def _entry_week_se(trades: Sequence[Trade]) -> float:
    """Standard error of the mean gross return, clustered by entry week."""
    g = np.array([t.gross for t in trades], dtype=float)
    dev = g - g.mean()
    weeks: Dict[int, float] = {}
    for t, x in zip(trades, dev):
        k = (t.entry - FIRST_DECISION) // (7 * DAY_MS)
        weeks[k] = weeks.get(k, 0.0) + float(x)
    n = len(weeks)
    return math.sqrt(sum(v * v for v in weeks.values()) * n / (n - 1)) / len(g) if n > 1 else 0.0


def classify(r: Mapping[str, Any]) -> str:
    """The registered reading. VALIDATED cannot be reached from history."""
    net = r["net_bps"]
    if r["trades"] < 20 or r["n_eff"] < 10:
        return "INSUFFICIENT"
    if net["rest"] <= 0.0:
        return "DEAD"
    robust = net["cross"] > 0.0 and net["rest2x"] > 0.0 and (r["net_bps_without_top_coin"] or 0.0) > 0.0
    return "LEAD" if r["promotion"] == "promote" and robust and r["max_drawdown"] < 0.35 else "SPECULATIVE"


def evaluate(coins: Mapping[str, Coin], btc: pd.DataFrame) -> Dict[str, Any]:
    gates = {d: assess_btc_gate(btc[btc["open_time_ms"] < d], asof_ms=d) for d in range(FIRST_DECISION, END, DAY_MS)}
    out: Dict[str, Any] = {"regime_days": {}}
    for g in gates.values():
        out["regime_days"][g.state] = out["regime_days"].get(g.state, 0) + 1
    for rule in (PLAYBOOK_OI_COMPRESSION, PLAYBOOK_PERSISTENT_CARRY):
        out[rule] = summarize(run_rule(rule, coins, gates))
    return out


# ── Data ──────────────────────────────────────────────────────────────────

def frame(raw: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Completed daily bars before END. Zero-volume bars are placeholders around listings, not trading."""
    rows = [{k: float(r[k]) for k in ("open", "high", "low", "close", "volume")} | {"open_time_ms": int(r["open_time_ms"])}
            for r in raw if int(r["open_time_ms"]) + DAY_MS <= END and float(r["volume"]) > 0.0]
    df = pd.DataFrame(rows, columns=["open_time_ms", "open", "high", "low", "close", "volume"]).sort_values("open_time_ms")
    df.index = pd.to_datetime(df["open_time_ms"], unit="ms", utc=True)
    return df


def parse_funding(raw: Sequence[Mapping[str, Any]]) -> Dict[int, Tuple[float, float]]:
    """Keyed by the hour each print settled: stamps land a few milliseconds after it."""
    out: Dict[int, Tuple[float, float]] = {}
    for r in raw:
        t = int(round(int(r["time_ms"]) / HOUR_MS)) * HOUR_MS
        if t <= END and r.get("premium") is not None:
            out[t] = (float(r["funding_rate"]), float(r["premium"]))
    return out


def _cached(name: str, make: Callable[[], Any]) -> Any:
    p = Path(repo_path(f"{FOLDER}/{name}.json"))
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    got = make()
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(got), encoding="utf-8")
    tmp.replace(p)
    return got


def eligible_days(c: Coin) -> List[int]:
    out: List[int] = []
    for d in range(FIRST_DECISION, END, DAY_MS):
        a = c.adv(d)
        if a is not None and a >= MIN_ADV:
            out.append(d)
    return out


def download(say: Say) -> None:
    """Resumable: a file is stored only when its whole request succeeded. Computes no outcome."""
    from src.crypto_desk.feeds import fetch_bybit_oi_history
    from src.crypto_desk.hyperliquid import HyperliquidClient

    client = HyperliquidClient(max_retries=6)

    def meta() -> Dict[str, Any]:
        assets, _ = client.get_meta_and_asset_ctxs(include_delisted=True)
        return {c: {"max_leverage": a.max_leverage, "delisted": a.is_delisted} for c, a in assets.items()}

    universe = _cached("universe", meta)
    for i, name in enumerate(sorted(universe)):
        raw = _cached(f"bars/{name}", lambda: client.get_candle_snapshot(name, "1d", HISTORY_START, END - 1))
        days = eligible_days(Coin(frame(raw))) if raw else []
        if i % 25 == 0:
            say(f"{i}/{len(universe)} coins")
        if not days:
            continue
        lo, hi = days[0] - 31 * DAY_MS, min(END, days[-1] + 23 * DAY_MS)
        _cached(f"funding/{name}", lambda: client.get_funding_history(name, lo, hi, max_pages=60))
        _cached(f"oi/{name}", lambda: _oi_rows(fetch_bybit_oi_history(
            name, interval="4h", days=int((END - FIRST_DECISION) / DAY_MS) + 5, end_ms=END, max_pages=40, db_path=None, strict=True)))


def _oi_rows(df: pd.DataFrame) -> List[List[float]]:
    return [[int(t), float(v)] for t, v in zip(df["ts_ms"], df["oi_base"])] if not df.empty else []


def load() -> Tuple[Dict[str, Coin], pd.DataFrame]:
    root = Path(repo_path(FOLDER))
    universe = json.loads((root / "universe.json").read_text(encoding="utf-8"))
    coins: Dict[str, Coin] = {}
    for p in sorted((root / "funding").glob("*.json")):
        name = p.stem
        oi = json.loads((root / f"oi/{name}.json").read_text(encoding="utf-8"))
        series = pd.Series([v for _, v in oi], index=pd.to_datetime([t for t, _ in oi], unit="ms", utc=True)) if oi else None
        if series is not None:
            series = series[series > 0.0].sort_index()
        coins[name] = Coin(
            frame(json.loads((root / f"bars/{name}.json").read_text(encoding="utf-8"))),
            parse_funding(json.loads(p.read_text(encoding="utf-8"))), series, int(universe[name]["max_leverage"]))
    return coins, frame(json.loads((root / "bars/BTC.json").read_text(encoding="utf-8")))


def audit(coins: Mapping[str, Coin], btc: pd.DataFrame) -> List[str]:
    """Coverage only: counts, dates and completeness. No funding level, price change or signal."""
    out = [f"{len(coins)} coins ever eligible, BTC has {len(btc)} daily bars from {btc.index[0]:%Y-%m-%d} to {btc.index[-1]:%Y-%m-%d}"]
    no_oi = [n for n, c in coins.items() if c.oi is None or c.oi.empty]
    out.append(f"no Bybit open interest ({len(no_oi)}): {', '.join(no_oi) or 'none'}")
    total = missing = 0
    thin: List[str] = []
    for n, c in coins.items():
        days = eligible_days(c)
        gap = sum(len(c.prints(d - DAY_MS, d)) < 24 for d in days)
        total, missing = total + len(days), missing + gap
        if gap:
            thin.append(f"{n} {gap}")
        holes = sum((b - a) != DAY_MS for a, b in zip(sorted(c.rows), sorted(c.rows)[1:]))
        if holes:
            out.append(f"{n}: {holes} holes in daily bars")
        bad = [t for t, (_, p) in c.funding.items() if not math.isfinite(p) or abs(p) > 0.2]
        if bad:
            out.append(f"{n}: {len(bad)} prints with a premium beyond 20% or not finite")
    out.append(f"{total} eligible coin-days, {missing} with fewer than 24 prints in the day before: {', '.join(thin) or 'none'}")
    return out


__all__ = [
    "Coin", "Trade", "audit", "carry_signal", "carry_trade", "classify", "download", "evaluate", "frame", "load",
    "parse_funding", "run_rule", "squeeze_signal", "squeeze_trade", "summarize", "weekly",
]
