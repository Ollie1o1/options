"""Calibration check of the stock and ETF Odds, per docs/PREREG_EQUITY_ODDS_CALIBRATION_20261204.md.

At each origin (a Friday close, or every fifth one for the 21-session horizon) the registered model is fitted on the
1,000 sessions up to the origin and asked for the range of the horizon's last close and the chance of touching six
levels. The stored sessions then say what happened. A universe passes a horizon when its ranges hold the share they
claim and its touch odds beat counting the same events in the same history; intervals resample whole dates.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.crypto_desk import odds_model as core
from src.odds import equity_model as em
from src.odds.earnings import reaction_indices

ETFS: Tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "DIA", "MDY", "XLB", "XLE", "XLF", "XLI", "XLK", "XLP", "XLU", "XLV", "XLY", "GLD", "SLV",
    "TLT", "IEF", "HYG", "LQD", "EFA", "EEM", "VNQ", "SMH", "XBI", "KRE", "XOP", "USO", "UNG",
)
HORIZONS: Tuple[int, ...] = (5, 21)
TOUCH: Dict[int, Tuple[float, ...]] = {5: (0.025, 0.05, 0.10), 21: (0.05, 0.10, 0.20)}
BANDS: Tuple[float, ...] = (0.5, 0.8, 0.95)
STARTS = {"A": "2016-01-01", "B": "2018-01-01"}
N_STOCKS = 60
N_PATHS = 10_000
N_BOOT, BOOT_SEED, TOL_Z = 10_000, 20261204, 2.5
EVERY_LONG = 5


def levels(h: int) -> List[Tuple[str, float]]:
    ks = TOUCH[h]
    return [(f"up{k * 100:g}", math.log(1 + k)) for k in ks] + [(f"down{k * 100:g}", math.log(1 - k)) for k in ks]


# ── Universe and origins ─────────────────────────────────────────────────

def select_universe_b(db_path: str, cik_for: Any, n: int = N_STOCKS) -> List[str]:
    """The registered rule: largest median 2015 dollar volume, history from 2012-01-03 or earlier, an SEC CIK, not A."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        old = {r[0] for r in con.execute("SELECT ticker FROM ohlcv GROUP BY ticker HAVING MIN(date) <= '2012-01-03'")}
        df = pd.read_sql_query("SELECT ticker, close, volume FROM ohlcv WHERE date >= '2015-01-01' AND date < '2016-01-01'",
                               con)
    finally:
        con.close()
    df = df[df["ticker"].isin(old - set(ETFS))]
    med = (df["close"] * df["volume"]).groupby(df["ticker"]).median().sort_values(ascending=False)
    out: List[str] = []
    for t in med.index:
        if cik_for(str(t)) is not None:
            out.append(str(t))
        if len(out) >= n:
            break
    return out


def origins(dates: Sequence[str], start: str, horizon: int) -> List[int]:
    """Indices of each week's last stored session from `start` (every fifth for the long horizon), with a full horizon."""
    weeks: Dict[Tuple[int, int], int] = {}
    for i, d in enumerate(dates):
        if d >= start:
            iso = dt.date.fromisoformat(d).isocalendar()
            weeks[(iso[0], iso[1])] = i
    idx = [weeks[k] for k in sorted(weeks)]
    if horizon != HORIZONS[0]:
        idx = idx[::EVERY_LONG]
    return [i for i in idx if i + horizon < len(dates)]


def complete(days: np.ndarray, i: int, h: int) -> bool:
    """No session missing between the origin and the horizon's end."""
    return bool(np.all(np.diff(days[i:i + h + 1]) <= em.MAX_GAP_DAYS))


# ── Forecasts for one origin ─────────────────────────────────────────────

def _bands_touch(end: np.ndarray, hi: np.ndarray, lo: np.ndarray, lv: Sequence[Tuple[str, float]]) -> Dict[str, Any]:
    return {
        "bands": {c: (float(np.quantile(end, (1 - c) / 2)), float(np.quantile(end, 1 - (1 - c) / 2))) for c in BANDS},
        "touch": {name: float(np.mean(hi >= l)) if l >= 0 else float(np.mean(lo <= l)) for name, l in lv},
    }


def history_count(close: np.ndarray, high: np.ndarray, low: np.ndarray, i: int, h: int,
                  lv: Sequence[Tuple[str, float]]) -> Optional[Dict[str, Any]]:
    lo_i = max(0, i - em.SESSIONS + 1)
    c, hh, ll = close[lo_i:i + 1], high[lo_i:i + 1], low[lo_i:i + 1]
    n = len(c) - h
    if n < 2:
        return None
    from numpy.lib.stride_tricks import sliding_window_view as sw

    p0 = c[:n]
    end = np.log(c[h:h + n] / p0)
    up = np.log(sw(hh[1:], h)[:n].max(axis=1) / p0)
    dn = np.log(sw(ll[1:], h)[:n].min(axis=1) / p0)
    return _bands_touch(end, up, dn, lv)


def constant_vol(close: np.ndarray, i: int, h: int, lv: Sequence[Tuple[str, float]],
                 sigma_d: Optional[float] = None) -> Optional[Dict[str, Any]]:
    """Driftless lognormal: 20-day realised volatility (21 returns, as the Decision Hub), or a given daily volatility."""
    if sigma_d is None:
        if i < 21:
            return None
        r = np.diff(np.log(close[i - 21:i + 1]))
        sigma_d = float(np.std(r, ddof=1))
    if not (sigma_d and sigma_d > 0):
        return None
    s = sigma_d * math.sqrt(h)
    return {
        "bands": {c: (-norm.ppf(0.5 + c / 2) * s, norm.ppf(0.5 + c / 2) * s) for c in BANDS},
        "touch": {name: float(min(1.0, 2 * norm.cdf(-abs(l) / s))) for name, l in lv},
        "sigma": s,
    }


def outcome(close: np.ndarray, high: np.ndarray, low: np.ndarray, i: int, h: int) -> Dict[str, float]:
    p0 = close[i]
    return {"end": math.log(close[i + h] / p0), "high": math.log(high[i + 1:i + h + 1].max() / p0),
            "low": math.log(low[i + 1:i + h + 1].min() / p0)}


def touched(o: Mapping[str, float], level: float) -> int:
    return int(o["high"] >= level) if level >= 0 else int(o["low"] <= level)


def symbol_rows(args: Tuple[str, str, pd.DataFrame, List[str], Optional[Dict[str, float]], int]) -> List[Dict[str, Any]]:
    """Every registered forecast for one symbol (a worker)."""
    ticker, universe, df, accepted, vix, n_paths = args
    dates = df["date"].tolist()
    days = np.array([dt.date.fromisoformat(d).toordinal() for d in dates], dtype=np.int64)
    close, high, low = (df[c].to_numpy(dtype=float) for c in ("close", "high", "low"))
    reacts = reaction_indices(dates, accepted) if universe == "B" else []
    react_set = set(reacts)
    rows: List[Dict[str, Any]] = []
    for h in HORIZONS:
        lv = levels(h)
        for i in origins(dates, STARTS[universe], h):
            base = {"ticker": ticker, "universe": universe, "h": h, "date": dates[i]}
            if not complete(days, i, h):
                rows.append({**base, "skip": "missing_session"})
                continue
            inside = [r for r in reacts if i < r <= i + h]
            fut = (inside[0] - i - 1) if inside else None
            fc = em.forecast(df, i, h, seed=em.seed_for(ticker, dates[i]) + h, n_paths=n_paths,
                             reaction_idx=[r for r in reacts if r <= i], future_reaction=fut)
            b0 = history_count(close, high, low, i, h, lv)
            if fc is None or b0 is None:
                rows.append({**base, "skip": "too_little_history"})
                continue
            end, hi, lo_ = fc.paths.close[:, -1], fc.paths.high.max(axis=1), fc.paths.low.min(axis=1)
            row = {**base, "out": outcome(close, high, low, i, h),
                   "model": {**_bands_touch(end, hi, lo_, lv), "fallback": fc.fit.fallback},
                   "b0": b0, "rv20": constant_vol(close, i, h, lv),
                   "earnings": bool(inside), "jump": fc.jump_day is not None, "jump_short": fc.jump_short,
                   "multi_reaction": len(inside) > 1}
            if vix is not None:
                v = _vix_on(vix, dates[i])
                row["vix"] = constant_vol(close, i, h, lv, sigma_d=v / 100 / math.sqrt(252)) if v else None
            if h == HORIZONS[0] and fc.jump_day is not None:
                pool = em.reaction_returns(df, i, [r for r in reacts if r <= i])
                actual = math.log(close[inside[0]] / close[inside[0] - 1])
                row["reaction"] = {
                    k: {"said": float(np.mean([0.5 * (math.exp(abs(p)) - 1 >= k) + 0.5 * (1 - math.exp(-abs(p)) >= k)
                                               for p in pool])),
                        "happened": int(abs(math.exp(actual) - 1) >= k)}
                    for k in (0.05, 0.10)
                }
            rows.append(row)
    return rows


def _vix_on(vix: Mapping[str, float], date: str) -> Optional[float]:
    d = dt.date.fromisoformat(date)
    for back in range(0, 6):
        v = vix.get((d - dt.timedelta(days=back)).isoformat())
        if v is not None and math.isfinite(v) and v > 0:
            return float(v)
    return None


# ── Scoring with whole dates resampled ───────────────────────────────────

def _brier(fc: Mapping[str, Any], o: Mapping[str, float], lv: Sequence[Tuple[str, float]]) -> float:
    return float(sum((fc["touch"][name] - touched(o, l)) ** 2 for name, l in lv))


def _boot(date_ids: np.ndarray, *cols: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> List[np.ndarray]:
    """Per-resample sums of each column, resampling whole dates."""
    d = int(date_ids.max()) + 1
    per = [np.bincount(date_ids, weights=c, minlength=d) for c in cols]
    idx = np.random.default_rng(seed).integers(0, d, size=(n_boot, d))
    return [p[idx].sum(axis=1) for p in per]


def score(rows: Sequence[Mapping[str, Any]], key: str, h: int, base_key: str = "b0") -> Dict[str, Any]:
    """Coverage of the three bands and Brier skill against history counting, intervals by date."""
    use = [r for r in rows if r.get(key) is not None and r.get(base_key) is not None]
    n = len(use)
    if n == 0:
        return {"n": 0}
    lv = levels(h)
    _, date_ids = np.unique([r["date"] for r in use], return_inverse=True)
    ones = np.ones(n)
    cov: Dict[str, Any] = {}
    for c in BANDS:
        inside = np.array([r[key]["bands"][c][0] <= r["out"]["end"] <= r[key]["bands"][c][1] for r in use], dtype=float)
        below = np.array([r["out"]["end"] < r[key]["bands"][c][0] for r in use], dtype=float)
        s_in, s_n = _boot(date_ids, inside, ones)
        point = float(inside.mean())
        se = float(np.std(s_in / s_n))
        cov[f"{int(c * 100)}"] = {"nominal": c, "coverage": point, "se": se, "tolerance": TOL_Z * se,
                                  "below": float(below.mean()), "ok": bool(abs(point - c) <= TOL_Z * se)}
    bs_m = np.array([_brier(r[key], r["out"], lv) for r in use])
    bs_b = np.array([_brier(r[base_key], r["out"], lv) for r in use])
    sm, sb = _boot(date_ids, bs_m, bs_b)
    boot = 1.0 - sm / sb
    return {
        "n": n, "dates": int(date_ids.max()) + 1, "coverage": cov,
        "skill_vs_history": {"skill": float(1 - bs_m.mean() / bs_b.mean()), "low": float(np.quantile(boot, 0.025)),
                             "high": float(np.quantile(boot, 0.975))},
        "brier": float(bs_m.mean()),
    }


def reliability(rows: Sequence[Mapping[str, Any]], h: int, key: str = "model") -> List[Dict[str, Any]]:
    lv = levels(h)
    p = np.array([r[key]["touch"][name] for r in rows for name, _ in lv])
    o = np.array([touched(r["out"], l) for r in rows for _, l in lv])
    out = []
    for lo in np.arange(0.0, 1.0, 0.1):
        m = (p >= lo) & ((p < lo + 0.1) if lo < 0.9 else (p <= 1.0))
        if m.any():
            out.append({"bucket": f"{int(round(lo * 100))}-{int(round(lo * 100)) + 10}%", "n": int(m.sum()),
                        "said": float(p[m].mean()), "happened": float(o[m].mean())})
    return out


# ── The whole basket's bad week (reported) ───────────────────────────────

def basket_bad_week(frames: Mapping[str, pd.DataFrame], *, n_paths: int = N_PATHS, q: float = 0.05) -> Dict[str, Any]:
    """Equal-weight basket of the A ETFs at each H5 origin: the joint simulation's 5th-percentile week, and the naive
    average of each member's own 5th percentile, against the basket's actual week."""
    spy = frames["SPY"]
    dates = spy["date"].tolist()
    wide = pd.DataFrame({t: f.set_index("date")["close"] for t, f in frames.items()}).reindex(dates)
    hits_joint, hits_naive, n = 0, 0, 0
    for i in origins(dates, STARTS["A"], HORIZONS[0]):
        lo = i - em.SESSIONS + 1
        if lo < 0:
            continue
        block = wide.iloc[lo:i + HORIZONS[0] + 1]
        members = [t for t in block.columns if block[t].notna().all()]
        if len(members) < 5:
            continue
        hist = np.log(block[members].to_numpy(dtype=float)[: em.SESSIONS])
        r = np.diff(hist, axis=0)
        fits = [core.fit_garch(r[:, j]) for j in range(len(members))]
        z = np.column_stack([f.residuals for f in fits])
        rng = np.random.default_rng(em.seed_for("BASKET", dates[i]))
        s2 = np.array([f.s2_next for f in fits])[None, :].repeat(n_paths, axis=0)
        w = np.array([f.w for f in fits]); a = np.array([f.a for f in fits]); b = np.array([f.b for f in fits])
        cum = np.zeros((n_paths, len(members)))
        for _ in range(HORIZONS[0]):
            pick = rng.integers(0, len(z), n_paths)
            step = np.sqrt(s2) * z[pick]
            cum += step
            s2 = w + a * step * step + b * s2
        basket = np.exp(cum).mean(axis=1) - 1.0
        joint_q = float(np.quantile(basket, q))
        naive_q = float(np.mean(np.quantile(np.exp(cum) - 1.0, q, axis=0)))
        end = block[members].to_numpy(dtype=float)
        actual = float(np.mean(end[-1] / end[em.SESSIONS - 1]) - 1.0)
        hits_joint += actual < joint_q
        hits_naive += actual < naive_q
        n += 1
    return {"weeks": n, "q": q, "joint_share_below": hits_joint / n if n else float("nan"),
            "naive_share_below": hits_naive / n if n else float("nan")}


# ── Everything ───────────────────────────────────────────────────────────

def evaluate(frames: Mapping[str, pd.DataFrame], universe_b: Sequence[str], accepted: Mapping[str, List[str]], *,
             vix: Optional[Dict[str, float]] = None, n_paths: int = N_PATHS, workers: int = 4,
             basket: bool = True) -> Dict[str, Any]:
    jobs: List[Tuple[str, str, pd.DataFrame, List[str], Optional[Dict[str, float]], int]] = [(t, "A", frames[t], [], vix if t == "SPY" else None, n_paths) for t in ETFS if t in frames]
    jobs += [(t, "B", frames[t], list(accepted.get(t, [])), None, n_paths) for t in universe_b if t in frames]
    rows: List[Dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for got in ex.map(symbol_rows, jobs):
                rows.extend(got)
    else:
        for j in jobs:
            rows.extend(symbol_rows(j))
    out: Dict[str, Any] = {"registration": "docs/PREREG_EQUITY_ODDS_CALIBRATION_20261204.md", "universes": {}}
    for u in ("A", "B"):
        res: Dict[str, Any] = {}
        for h in HORIZONS:
            sel = [r for r in rows if r["universe"] == u and r["h"] == h]
            good = [r for r in sel if "skip" not in r]
            m = score(good, "model", h)
            res[f"H{h}"] = {
                "model": m,
                "rv20": score([r for r in good if r.get("rv20")], "rv20", h),
                "history_count": {"coverage": score(good, "b0", h)["coverage"] if good else {}},
                "reliability": reliability(good, h) if good else [],
                "skipped": {k: sum(1 for r in sel if r.get("skip") == k) for k in ("missing_session", "too_little_history")},
                "fallback_fits": sum(1 for r in good if r["model"]["fallback"]),
                "pass": bool(m.get("n")) and all(v["ok"] for v in m["coverage"].values())
                        and m["skill_vs_history"]["low"] > 0,
            }
            if u == "B":
                res[f"H{h}"]["earnings_windows"] = score([r for r in good if r["earnings"]], "model", h)
                res[f"H{h}"]["other_windows"] = score([r for r in good if not r["earnings"]], "model", h)
                res[f"H{h}"]["jump_short"] = sum(1 for r in good if r["jump_short"])
                res[f"H{h}"]["multi_reaction"] = sum(1 for r in good if r["multi_reaction"])
            if u == "A":
                spy = [r for r in good if r["ticker"] == "SPY" and r.get("vix")]
                if spy:
                    res[f"H{h}"]["spy_vix"] = score(spy, "vix", h)
                    res[f"H{h}"]["spy_model_same_weeks"] = score(spy, "model", h)
                    res[f"H{h}"]["spy_vix_width_80_vs_model"] = float(np.median([
                        (r["vix"]["bands"][0.8][1] - r["vix"]["bands"][0.8][0])
                        / (r["model"]["bands"][0.8][1] - r["model"]["bands"][0.8][0]) for r in spy]))
        res["pass"] = all(res[f"H{h}"]["pass"] for h in HORIZONS)
        out["universes"][u] = res
    react = [r["reaction"] for r in rows if r.get("reaction")]
    out["earnings_reactions"] = {
        f"{int(k * 100)}%": {"n": len(react), "said": float(np.mean([x[k]["said"] for x in react])) if react else float("nan"),
                             "happened": float(np.mean([x[k]["happened"] for x in react])) if react else float("nan")}
        for k in (0.05, 0.10)
    }
    if basket:
        out["basket_bad_week"] = basket_bad_week({t: frames[t] for t in ETFS if t in frames}, n_paths=n_paths)
    out["verdict"] = {u: ("PASS" if out["universes"][u]["pass"] else "FAIL") for u in ("A", "B")}
    out["universe_b"] = list(universe_b)
    return out


__all__ = [
    "BANDS", "ETFS", "HORIZONS", "N_STOCKS", "STARTS", "TOUCH", "basket_bad_week", "complete", "constant_vol",
    "evaluate", "history_count", "levels", "origins", "outcome", "reliability", "score", "select_universe_b",
    "symbol_rows", "touched",
]
