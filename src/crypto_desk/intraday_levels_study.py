"""Registered estimator: intraday lines, sweeps and liquidation cascades at 15-minute resolution.

Pre-registration: docs/PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md. Discovery (2020-10..2022-06) decides which of the
fourteen candidates are carried; the holdout (2022-07..2023-05) is read once under the frozen rules. Each phase only
ever loads bars before its own end, so discovery cannot read the holdout.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import binance_intraday as bi
from src.crypto_desk import intraday_odds as io
from src.crypto_desk.est_liq import EstLiqBook, EstLiqParams
from src.crypto_desk.intraday_levels import Line, intraday_lines

BAR = 900_000
HOUR = 3_600_000
DAY = 86_400_000


def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


@dataclass(frozen=True)
class Phase:
    name: str
    start: int
    end: int
    load_from: int


PHASES: Dict[str, Phase] = {
    "discovery": Phase("discovery", _ms("2020-10-01"), _ms("2022-07-01"), _ms("2020-09-01")),
    "holdout": Phase("holdout", _ms("2022-07-01"), _ms("2023-06-01"), _ms("2022-05-01")),
}
KINDS: Tuple[str, ...] = ("day_hl", "week_hl", "swing_1h", "equal_1h", "round", "est_liq")
SWEEP_KINDS: Tuple[str, ...] = ("day_hl", "week_hl", "swing_1h", "equal_1h", "est_liq")
EST_PARAMS = EstLiqParams()
EST_MIN_SHARE = 0.04
PLACEBO_K: Tuple[float, ...] = tuple(0.25 * k for k in range(1, 13))
PLACEBO_SKIP_ATR = 0.1
ORIGIN_EVERY = 4 * HOUR
WINDOW_BARS = 96
N_PATHS = 4_000
P_MIN, P_MAX = 0.05, 0.95
LINE_LOOKBACK = 15 * DAY
# sweep (the core of sweeps.detect_sweeps)
MIN_PIERCE_IATR = 0.08
MAX_PIERCE_DATR = 2.0
MAX_RECLAIM = 3
STOP_BUF_IATR = 0.15
MIN_STOP, MAX_STOP = 0.0015, 0.08
MIN_R, MAX_R, DEFAULT_R = 2.0, 6.0, 2.5
MAX_HOLD_BARS = 192
STOP_SLIP_BPS = 5.0
IATR_BARS = 14
# cascades
OI_DROP = -0.015
SIGMA_MULT = 3.0
VOL_MULT = 3.0
CASCADE_LOOKBACK = 672
OUT_BARS = 16
# discovery → holdout
CARRY_T = 2.0
MAX_CARRIED = 8
MIN_TRADES = 30


# ── small pieces ─────────────────────────────────────────────────────────────


def week_of(ms: int) -> int:
    return int((ms // DAY + 3) // 7)


def align_oi(t_open: np.ndarray, metrics: pd.DataFrame) -> np.ndarray:
    """Open interest (coins) at each bar's close: the latest metrics row no older than 15 minutes, else NaN."""
    out = np.full(len(t_open), np.nan)
    if metrics is None or metrics.empty:
        return out
    m = metrics.sort_values("ts_ms")
    mt = m["ts_ms"].to_numpy(dtype=np.int64)
    mv = m["oi_base"].to_numpy(dtype=float)
    close: np.ndarray = np.asarray(t_open, dtype=np.int64) + BAR
    idx: np.ndarray = np.asarray(np.searchsorted(mt, close, side="right"), dtype=np.int64) - 1
    safe = np.clip(idx, 0, None)
    ok: np.ndarray = (idx >= 0) & ((close - mt[safe]) <= BAR)
    out[ok] = mv[safe[ok]]
    return out


def placebo_prices(price: float, atr: float, real: Iterable[float]) -> List[Tuple[float, str]]:
    reals = np.array(list(real), dtype=float)
    out: List[Tuple[float, str]] = []
    for k in PLACEBO_K:
        for sgn, side in ((1.0, "above"), (-1.0, "below")):
            px = price + sgn * k * atr
            if px <= 0:
                continue
            if len(reals) and np.min(np.abs(reals - px)) < PLACEBO_SKIP_ATR * atr:
                continue
            out.append((float(px), side))
    return out


def touch_index(hi: np.ndarray, lo: np.ndarray, start: int, n: int, px: float, above: bool) -> Optional[int]:
    seg = hi[start:start + n] >= px if above else lo[start:start + n] <= px
    return int(start + np.argmax(seg)) if seg.any() else None


def rejection(hi: np.ndarray, lo: np.ndarray, k: int, px: float, above: bool, u: float, last: int) -> Optional[float]:
    """1 back-the-way-it-came first, 0 through first (or the touching bar trading u through), 0.5 both, None neither."""
    through = px + u if above else px - u
    back = px - u if above else px + u
    if (hi[k] >= through) if above else (lo[k] <= through):
        return 0.0
    for j in range(k + 1, min(last, k + 1 + WINDOW_BARS)):
        b = (lo[j] <= back) if above else (hi[j] >= back)
        th = (hi[j] >= through) if above else (lo[j] <= through)
        if b and th:
            return 0.5
        if b:
            return 1.0
        if th:
            return 0.0
    return None


def weekly_t(values: Sequence[float]) -> Dict[str, float]:
    v = np.asarray(list(values), dtype=float)
    n = len(v)
    if n == 0:
        return {"mean": float("nan"), "sd": float("nan"), "weeks": 0, "t": float("nan")}
    mean = float(v.mean())
    sd = float(v.std(ddof=1)) if n > 1 else float("nan")
    t = mean / (sd / math.sqrt(n)) if n > 1 and sd > 0 else float("nan")
    return {"mean": mean, "sd": sd, "weeks": n, "t": t}


def cell_stat(rows: Sequence[Mapping[str, Any]], kind: str, key: str = "v") -> Dict[str, Any]:
    """Weekly mean over cells (side, model tenth) of [lines of `kind` - placebos], weighted by the lines."""
    by_week: Dict[int, Dict[Tuple[str, int], Dict[str, List[float]]]] = {}
    for r in rows:
        if r["kind"] not in (kind, "placebo") or r.get(key) is None:
            continue
        cell = by_week.setdefault(int(r["week"]), {}).setdefault((str(r["side"]), int(r["dec"])),
                                                                 {"line": [], "plac": []})
        cell["line" if r["kind"] == kind else "plac"].append(float(r[key]))
    weekly: List[float] = []
    n_lines = 0
    for cells in by_week.values():
        num = den = 0.0
        for c in cells.values():
            if c["line"] and c["plac"]:
                w = len(c["line"])
                num += w * (float(np.mean(c["line"])) - float(np.mean(c["plac"])))
                den += w
                n_lines += w
        if den > 0:
            weekly.append(num / den)
    out: Dict[str, Any] = dict(weekly_t(weekly))
    out["n"] = n_lines
    return out


def _contig_end(t: np.ndarray, k: int, max_n: int) -> int:
    """Exclusive index where bars stop being consecutive (or k + max_n)."""
    end = min(len(t), k + max_n)
    seg = t[k:end]
    if len(seg) < 2:
        return end
    bad = np.nonzero(np.diff(seg) != BAR)[0]
    return int(k + bad[0] + 1) if len(bad) else end


# ── sweeps ───────────────────────────────────────────────────────────────────


def sweep_signal(op: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, *, i: int, line: float, below: bool,
                 iatr: float, daily_atr: float) -> Optional[Dict[str, Any]]:
    if i < 1 or not (iatr > 0):
        return None
    pierce = (line - lo[i]) if below else (hi[i] - line)
    if pierce < MIN_PIERCE_IATR * iatr or pierce > MAX_PIERCE_DATR * daily_atr:
        return None
    if below and not (op[i] > line and cl[i - 1] > line):
        return None
    if (not below) and not (op[i] < line and cl[i - 1] < line):
        return None
    for j in range(i, min(len(cl), i + MAX_RECLAIM + 1)):
        if (cl[j] > line) if below else (cl[j] < line):
            extreme = float(np.min(lo[i:j + 1])) if below else float(np.max(hi[i:j + 1]))
            return {"j": j, "extreme": extreme}
    return None


def run_trade(op: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, *, j: int, side: int, stop: float,
              target: float, max_bars: int, last: int) -> Tuple[float, str, int]:
    end = min(last, j + 1 + max_bars)
    for b in range(j + 1, end):
        if side > 0:
            if op[b] <= stop:
                return float(op[b]), "stop", b
            if lo[b] <= stop:
                return float(stop), "stop", b
            if op[b] >= target:
                return float(op[b]), "target", b
            if hi[b] >= target:
                return float(target), "target", b
        else:
            if op[b] >= stop:
                return float(op[b]), "stop", b
            if hi[b] >= stop:
                return float(stop), "stop", b
            if op[b] <= target:
                return float(op[b]), "target", b
            if lo[b] <= target:
                return float(target), "target", b
    b = max(j, end - 1)
    return float(cl[b]), "time", b


def trade_r(side: int, entry: float, exit_px: float, *, stop_frac: float, cost_side_bps: float, stop_exit: bool,
            mult: float) -> float:
    cost = mult * (2.0 * cost_side_bps + (STOP_SLIP_BPS if stop_exit else 0.0)) / 10_000.0
    return (side * (exit_px - entry) / entry - cost) / stop_frac


def _cost_bps(mean_daily_quote: float) -> float:
    if mean_daily_quote >= 100e6:
        return 6.0
    if mean_daily_quote >= 20e6:
        return 10.0
    return 20.0


# ── cascades ─────────────────────────────────────────────────────────────────


def find_cascades(t: np.ndarray, op: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, vol: np.ndarray,
                  oi: np.ndarray, *, start: int, end: int) -> List[Dict[str, Any]]:
    n = len(cl)
    r = np.full(n, np.nan)
    r[1:] = np.log(cl[1:] / cl[:-1])
    out: List[Dict[str, Any]] = []
    i = CASCADE_LOOKBACK
    while i < n:
        if not (start <= t[i] < end) or not (np.isfinite(oi[i]) and np.isfinite(oi[i - 1]) and oi[i - 1] > 0):
            i += 1
            continue
        if oi[i] / oi[i - 1] - 1.0 > OI_DROP:
            i += 1
            continue
        prior = r[i - CASCADE_LOOKBACK + 1:i]
        prior = prior[np.isfinite(prior)]
        sigma = float(np.std(prior, ddof=1)) if len(prior) > 10 else float("nan")
        med_v = float(np.median(vol[i - CASCADE_LOOKBACK:i]))
        if not (sigma > 0 and abs(r[i]) >= SIGMA_MULT * sigma and vol[i] >= VOL_MULT * med_v):
            i += 1
            continue
        direction = 1 if r[i] > 0 else -1
        ev: Dict[str, Any] = {"i": i, "t": int(t[i]), "direction": direction, "sigma": sigma, "outcome": None}
        k = i + OUT_BARS
        if k < n and t[k] + BAR <= end and t[k] - t[i] == OUT_BARS * BAR:
            ev["outcome"] = float(direction * math.log(cl[k] / cl[i]) / (sigma * math.sqrt(OUT_BARS)))
        out.append(ev)
        i += OUT_BARS + 1
    return out


# ── carrying and reading ─────────────────────────────────────────────────────


def candidates() -> List[str]:
    return [f"h1:{k}" for k in KINDS] + [f"h2:{k}" for k in KINDS] + ["h3", "h4"]


def carry(stats: Mapping[str, Mapping[str, Any]]) -> List[str]:
    ok: List[Tuple[float, str]] = []
    for name, s in stats.items():
        t = s.get("t")
        if t is None or not math.isfinite(float(t)):
            continue
        if name == "h3":
            if float(t) >= CARRY_T and float(s.get("mean", 0.0)) > 0:
                ok.append((abs(float(t)), name))
        elif abs(float(t)) >= CARRY_T:
            ok.append((abs(float(t)), name))
    ok.sort(key=lambda x: -x[0])
    return [name for _, name in ok[:MAX_CARRIED]]


def threshold(m: int) -> float:
    return float(NormalDist().inv_cdf(1.0 - 0.05 / max(1, int(m))))


def read_candidate(name: str, s: Mapping[str, Any], *, thr: float) -> str:
    mean, t = float(s.get("mean", float("nan"))), float(s.get("t", float("nan")))
    if name == "h3":
        if int(s.get("n", 0)) < MIN_TRADES:
            return "INSUFFICIENT"
        ok = mean > 0 and float(s.get("mean_2x", float("nan"))) > 0 and t >= thr
        return "LEAD" if ok else "FAILED"
    bar, up, down = {"h1": (0.03, "DRAW", "REPEL"), "h2": (0.05, "HOLDS", "BREAKS"),
                     "h4": (0.10, "CONTINUATION", "REVERSAL")}[name.split(":")[0]]
    if not (math.isfinite(mean) and math.isfinite(t)):
        return "NO DIFFERENCE"
    if mean >= bar and t >= thr:
        return up
    if mean <= -bar and t <= -thr:
        return down
    return "NO DIFFERENCE"


# ── one coin ─────────────────────────────────────────────────────────────────


def _daily(t: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, qv: np.ndarray
           ) -> Tuple[Dict[int, float], Dict[int, float]]:
    """ATR and 30-day mean daily quote volume known at the start of each UTC day (complete days only)."""
    df = pd.DataFrame({"day": t // DAY * DAY, "hi": hi, "lo": lo, "cl": cl, "qv": qv})
    g = df.groupby("day", sort=True)
    d = pd.DataFrame({"n": g.size(), "hi": g["hi"].max(), "lo": g["lo"].min(), "cl": g["cl"].last(),
                      "qv": g["qv"].sum()})
    d = d[d["n"] == 96]
    days = d.index.to_numpy(dtype=np.int64)
    prev_ok = np.concatenate([[False], np.diff(days) == DAY])
    prev_cl = np.concatenate([[np.nan], d["cl"].to_numpy()[:-1]])
    tr = np.maximum(d["hi"].to_numpy(), prev_cl) - np.minimum(d["lo"].to_numpy(), prev_cl)
    tr = np.where(prev_ok, tr, np.nan)
    atr: Dict[int, float] = {}
    vol: Dict[int, float] = {}
    trs: List[float] = []
    qvs: List[float] = []
    for k, day in enumerate(days):
        if len(trs) >= 14:
            atr[int(day) + DAY] = float(np.mean(trs[-14:]))
        if qvs:
            vol[int(day) + DAY] = float(np.mean(qvs[-30:]))
        if np.isfinite(tr[k]):
            trs.append(float(tr[k]))
        qvs.append(float(d["qv"].iloc[k]))
    return atr, vol


def run_coin(coin: str, k15: pd.DataFrame, metrics: Optional[pd.DataFrame], phase: Phase, *, n_paths: int = N_PATHS,
             progress: Optional[Callable[[str], None]] = None) -> Dict[str, List[Dict[str, Any]]]:
    k = k15[(k15["open_time_ms"] >= phase.load_from) & (k15["open_time_ms"] + BAR <= phase.end)]
    k = k.sort_values("open_time_ms").drop_duplicates("open_time_ms").reset_index(drop=True)
    out: Dict[str, List[Dict[str, Any]]] = {"h1": [], "h3": [], "h3_placebo": [], "h4": []}
    if len(k) < 96 * 20:
        return out
    met = None if metrics is None else metrics[(metrics["ts_ms"] >= phase.load_from) & (metrics["ts_ms"] <= phase.end)]
    t = k["open_time_ms"].to_numpy(dtype=np.int64)
    op, hi, lo, cl = (k[c].to_numpy(dtype=float) for c in ("open", "high", "low", "close"))
    vol = k["volume"].to_numpy(dtype=float)
    qv = k["quote_volume"].to_numpy(dtype=float)
    tbq = k["taker_buy_quote"].to_numpy(dtype=float)
    oi = align_oi(t, met if met is not None else pd.DataFrame(columns=["ts_ms", "oi_base"]))
    atr_by_day, qvol_by_day = _daily(t, hi, lo, cl, qv)
    vwap = np.where(vol > 0, qv / np.where(vol > 0, vol, 1.0), cl)
    buy_share = np.where(qv > 0, tbq / np.where(qv > 0, qv, 1.0), 0.5)
    prev_c = np.concatenate([[cl[0]], cl[:-1]])
    tr = np.maximum(hi, prev_c) - np.minimum(lo, prev_c)
    iatr = pd.Series(tr).rolling(IATR_BARS).mean().shift(1).to_numpy()
    hourly = bi.to_hourly(k)

    # Estimated liquidation map and lines, hour by hour.
    book = EstLiqBook(EST_PARAMS)
    bi_ = 0
    lines_at: Dict[int, Tuple[float, float, List[Line], List[Tuple[float, str]]]] = {}
    first_hour = (phase.start + HOUR - 1) // HOUR * HOUR
    for h in range(first_hour, phase.end, HOUR):
        while bi_ < len(t) and t[bi_] + BAR <= h:
            d_oi = oi[bi_] - oi[bi_ - 1] if bi_ > 0 else np.nan
            book.step(int(t[bi_]), high=float(hi[bi_]), low=float(lo[bi_]), vwap=float(vwap[bi_]),
                      oi_delta_usd=float(d_oi * vwap[bi_]) if np.isfinite(d_oi) else float("nan"),
                      buy_share=float(buy_share[bi_]))
            bi_ += 1
        atr = atr_by_day.get(h // DAY * DAY)
        if atr is None or bi_ == 0 or t[bi_ - 1] + BAR != h:
            continue
        price = float(cl[bi_ - 1])
        clusters = book.clusters(price, atr, EST_MIN_SHARE)
        lo_i = int(np.searchsorted(t, h - LINE_LOOKBACK))
        lines = intraday_lines(k.iloc[lo_i:bi_], asof_ms=h, daily_atr=atr, est_clusters=clusters)
        lines_at[h] = (price, atr, lines, placebo_prices(price, atr, [x.px for x in lines]))
        if progress and h % (30 * DAY) == 0:
            progress(f"{coin} {phase.name}: lines to {dt.datetime.fromtimestamp(h / 1000, dt.timezone.utc):%Y-%m}")

    idx_of = {int(v): i for i, v in enumerate(t)}

    # H1 / H2 at 4-hourly origins.
    for h, (price, atr, lines, plac) in lines_at.items():
        if h % ORIGIN_EVERY:
            continue
        i0 = idx_of.get(h)
        if i0 is None or _contig_end(t, i0, WINDOW_BARS) - i0 < WINDOW_BARS:
            continue
        fit = io.fit_intraday(hourly[(hourly["open_time_ms"] >= h - 30 * DAY) & (hourly["open_time_ms"] < h)], h)
        if fit is None:
            continue
        paths = io.simulate(fit, now_ms=h - 1, horizon_hours=24, n_paths=n_paths, seed=io.seed_for(coin, h))
        mx = np.sort(paths.high.max(axis=1))
        mn = np.sort(paths.low.min(axis=1))
        insts = [(x.px, x.side, x.kind) for x in lines] + [(p, s, "placebo") for p, s in plac]
        for px, side, kind in insts:
            above = side == "above"
            x = math.log(px / price)
            p = (1.0 - np.searchsorted(mx, x, side="left") / len(mx)) if above else \
                (np.searchsorted(mn, x, side="right") / len(mn))
            if not (P_MIN <= p <= P_MAX):
                continue
            kt = touch_index(hi, lo, i0, WINDOW_BARS, px, above)
            rej = None
            if kt is not None:
                rej = rejection(hi, lo, kt, px, above, 0.25 * atr, _contig_end(t, kt, WINDOW_BARS + 1))
            out["h1"].append({"coin": coin, "origin": h, "week": week_of(h), "side": side, "kind": kind,
                              "dec": min(9, int(p * 10)), "p": float(p), "v": float(kt is not None) - float(p),
                              "rej": rej})

    # H3: sweep and reclaim, lines and placebos separately, one position at a time each.
    for book_name, use_placebo in (("h3", False), ("h3_placebo", True)):
        busy = -1
        swept: Dict[int, set] = {}
        for i in range(1, len(t)):
            if not (phase.start <= t[i] < phase.end):
                continue
            h = int(t[i] // HOUR * HOUR)
            entry_lines = lines_at.get(h)
            if entry_lines is None:
                continue
            price_h, atr, lines, plac = entry_lines
            cands: List[Tuple[float, str, str]] = (
                [(p, s, "placebo") for p, s in plac] if use_placebo
                else [(x.px, x.side, x.kind) for x in lines if x.kind in SWEEP_KINDS])
            gone = swept.setdefault(h, set())
            took = False
            for px, side, kind in sorted(cands, key=lambda c: abs(c[0] - price_h)):
                key = round(px, 10)
                if key in gone:
                    continue
                below = side == "below"
                crossed = (lo[i] < px) if below else (hi[i] > px)
                if i > busy and not took and np.isfinite(iatr[i]):
                    sig = sweep_signal(op, hi, lo, cl, i=i, line=px, below=below, iatr=float(iatr[i]), daily_atr=atr)
                    if sig is not None and _contig_end(t, i, sig["j"] - i + 1) - i == sig["j"] - i + 1:
                        trade = _sweep_trade(coin, t, op, hi, lo, cl, sig, px, below, kind, float(iatr[i]), atr,
                                             lines, qvol_by_day, phase)
                        if trade is not None:
                            out[book_name].append(trade)
                            busy = trade["exit_i"]
                            took = True
                if crossed:
                    gone.add(key)

    # H4: cascades.
    for ev in find_cascades(t, op, hi, lo, cl, vol, oi, start=phase.start, end=phase.end):
        if ev["outcome"] is not None:
            out["h4"].append({"coin": coin, "t": ev["t"], "week": week_of(ev["t"]), "direction": ev["direction"],
                              "outcome": ev["outcome"]})
    return out


def _sweep_trade(coin: str, t: np.ndarray, op: np.ndarray, hi: np.ndarray, lo: np.ndarray, cl: np.ndarray,
                 sig: Mapping[str, Any], line: float, below: bool, kind: str, iatr: float, atr: float,
                 lines: Sequence[Line], qvol_by_day: Mapping[int, float], phase: Phase) -> Optional[Dict[str, Any]]:
    j = int(sig["j"])
    side = 1 if below else -1
    entry = float(cl[j])
    stop = float(sig["extreme"]) - side * STOP_BUF_IATR * iatr
    stop_frac = abs(entry - stop) / entry
    if stop <= 0 or not (MIN_STOP <= stop_frac <= MAX_STOP) or (side > 0 and stop >= entry) or (side < 0 and stop <= entry):
        return None
    dist = abs(entry - stop)
    target = entry + side * DEFAULT_R * dist
    best = None
    for x in lines:
        if x.kind not in SWEEP_KINDS:
            continue
        r = side * (x.px - entry) / dist
        if MIN_R <= r <= MAX_R and (best is None or abs(x.px - entry) < abs(best - entry)):
            best = x.px
    if best is not None:
        target = float(best)
    last = _contig_end(t, j, MAX_HOLD_BARS + 1)
    exit_px, how, exit_i = run_trade(op, hi, lo, cl, j=j, side=side, stop=stop, target=target,
                                     max_bars=MAX_HOLD_BARS, last=last)
    cost = _cost_bps(qvol_by_day.get(int(t[j] // DAY * DAY), 0.0))
    est_between = any(
        x.kind == "est_liq" and ((sig["extreme"] - 0.25 * atr <= x.px <= line + 0.15 * atr) if below
                                 else (line - 0.15 * atr <= x.px <= sig["extreme"] + 0.25 * atr))
        for x in lines)
    return {
        "coin": coin, "entry_ms": int(t[j] + BAR), "exit_ms": int(t[exit_i] + BAR), "exit_i": int(exit_i),
        "week": week_of(int(t[j] + BAR)), "side": "long" if side > 0 else "short", "kind": kind, "how": how,
        "stop_frac": stop_frac, "reward_r": abs(target - entry) / dist, "cost_bps": cost, "est_between": est_between,
        "r1": trade_r(side, entry, exit_px, stop_frac=stop_frac, cost_side_bps=cost, stop_exit=how == "stop", mult=1.0),
        "r2": trade_r(side, entry, exit_px, stop_frac=stop_frac, cost_side_bps=cost, stop_exit=how == "stop", mult=2.0),
    }


# ── all coins ────────────────────────────────────────────────────────────────


def _weeks(phase: Phase) -> List[int]:
    return list(range(week_of(phase.start), week_of(phase.end - 1) + 1))


def _h3_stat(trades: Sequence[Mapping[str, Any]], phase: Phase) -> Dict[str, Any]:
    weeks = _weeks(phase)
    s1 = {w: 0.0 for w in weeks}
    s2 = {w: 0.0 for w in weeks}
    for tr in trades:
        if tr["week"] in s1:
            s1[tr["week"]] += tr["r1"]
            s2[tr["week"]] += tr["r2"]
    a = weekly_t(list(s1.values()))
    b = weekly_t(list(s2.values()))
    return {**a, "mean_2x": b["mean"], "t_2x": b["t"], "n": len(trades),
            "r_per_trade": float(np.mean([x["r1"] for x in trades])) if trades else float("nan"),
            "win_rate": float(np.mean([x["how"] == "target" for x in trades])) if trades else float("nan")}


def _h4_stat(events: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by: Dict[int, List[float]] = {}
    for e in events:
        by.setdefault(int(e["week"]), []).append(float(e["outcome"]))
    out: Dict[str, Any] = dict(weekly_t([float(np.mean(v)) for v in by.values()]))
    out["n"] = len(events)
    return out


def summarize(results: Mapping[str, Mapping[str, List[Dict[str, Any]]]], phase: Phase) -> Dict[str, Any]:
    h1 = [r for res in results.values() for r in res["h1"]]
    h2 = [dict(r, v=r["rej"]) for r in h1 if r["rej"] is not None]
    trades = [x for res in results.values() for x in res["h3"]]
    plac = [x for res in results.values() for x in res["h3_placebo"]]
    events = [x for res in results.values() for x in res["h4"]]
    stats: Dict[str, Any] = {}
    for kind in KINDS:
        stats[f"h1:{kind}"] = cell_stat(h1, kind)
        stats[f"h2:{kind}"] = cell_stat(h2, kind)
    stats["h3"] = _h3_stat(trades, phase)
    stats["h4"] = _h4_stat(events)
    reported: Dict[str, Any] = {
        "h3_placebo": _h3_stat(plac, phase),
        "h3_by_side": {s: _h3_stat([x for x in trades if x["side"] == s], phase) for s in ("long", "short")},
        "h3_by_kind": {k: _h3_stat([x for x in trades if x["kind"] == k], phase) for k in SWEEP_KINDS},
        "h3_est_between": {str(b): _h3_stat([x for x in trades if x["est_between"] == b], phase) for b in (True, False)},
        "h4_by_direction": {str(d): _h4_stat([e for e in events if e["direction"] == d]) for d in (1, -1)},
        "touch_rate_by_kind": {k: {"n": sum(1 for r in h1 if r["kind"] == k),
                                   "touched": float(np.mean([r["v"] + r["p"] for r in h1 if r["kind"] == k]))
                                   if any(r["kind"] == k for r in h1) else None,
                                   "model": float(np.mean([r["p"] for r in h1 if r["kind"] == k]))
                                   if any(r["kind"] == k for r in h1) else None}
                               for k in KINDS + ("placebo",)},
        "coins": {c: {"h1": len(r["h1"]), "h3": len(r["h3"]), "h4": len(r["h4"])} for c, r in results.items()},
    }
    return {"phase": phase.name, "stats": stats, "reported": reported,
            "trades": [{k: v for k, v in x.items() if k != "exit_i"} for x in trades]}


def evaluate(results: Mapping[str, Mapping[str, List[Dict[str, Any]]]], *, phase: Phase,
             carried: Optional[Mapping[str, int]] = None) -> Dict[str, Any]:
    """Discovery: stats and the carried list (with directions). Holdout: readings of the carried candidates only."""
    out = summarize(results, phase)
    stats = out["stats"]
    if phase.name == "discovery" or carried is None:
        names = carry(stats)
        out["carried"] = {n: (1 if float(stats[n]["mean"]) > 0 else -1) for n in names}
        out["discovery_readings"] = {n: read_candidate(n, s, thr=CARRY_T) for n, s in stats.items()}
        return out
    thr = threshold(len(carried))
    readings: Dict[str, str] = {}
    for name, sign in carried.items():
        r = read_candidate(name, stats[name], thr=thr)
        mean = float(stats[name].get("mean", float("nan")))
        if name != "h3" and r != "NO DIFFERENCE" and (mean > 0) != (sign > 0):
            r = "NO DIFFERENCE"                              # the holdout tests only the discovered direction
        readings[name] = r
    out["threshold"] = thr
    out["readings"] = readings
    return out
