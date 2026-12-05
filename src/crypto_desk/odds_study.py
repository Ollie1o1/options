"""Calibration check of the Odds model, per docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md.

Every Monday 00:00 UTC from 2020-01-06, the registered model (`odds_model`) is fitted on the 1,460 days before the
origin and asked for the 7-day range of the close and the chance of touching +-5, 10 and 20%. The week's Bitstamp bars
then say what happened. The model passes for a coin when its ranges cover what they claim and its touch odds beat
counting the same events in the same history (B0). B1 (the Trade Lab's 20-day volatility) and B2 (Deribit DVOL) are
reported alongside, outside the rule.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import norm

from src.crypto_desk import odds_model as om

DAY_MS = om.DAY_MS
WEEK_DAYS = 7
BANDS: Tuple[float, ...] = (0.5, 0.8, 0.95)
TOUCH_K: Tuple[float, ...] = (0.05, 0.10, 0.20)
TOL_Z = 2.5
N_BOOT, BOOT_SEED = 10_000, 20261204
PAIRS: Dict[str, str] = {"BTC": "btcusd", "ETH": "ethusd", "SOL": "solusd"}
PRIMARY: Tuple[str, ...] = ("BTC", "ETH")
Get = Callable[[str, Dict[str, Any]], Any]


def _ms(y: int, m: int, d: int) -> int:
    return int(dt.datetime(y, m, d, tzinfo=dt.timezone.utc).timestamp() * 1000)


FIRST_ORIGIN = _ms(2020, 1, 6)
DATA_START: Dict[str, int] = {"BTC": _ms(2014, 1, 1), "ETH": _ms(2017, 8, 16), "SOL": _ms(2020, 1, 1)}
HOLDOUT = (_ms(2023, 6, 1), _ms(2024, 4, 27))      # 2023-06-01..2024-04-26 inclusive, kept unread
DVOL_START = _ms(2021, 3, 24)
URL = "https://www.bitstamp.net/api/v2/ohlc/{pair}/"
DVOL_URL = "https://www.deribit.com/api/v2/public/get_volatility_index_data"


def _http(url: str, params: Dict[str, Any]) -> Any:
    import requests

    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    return resp.json()


# ── Data ─────────────────────────────────────────────────────────────────

def download_daily(pair: str, start_ms: int, end_ms: int, *, get: Get = _http) -> pd.DataFrame:
    """Bitstamp daily candles opening in [start_ms, end_ms) (UTC). Bars without volume are dropped."""
    rows: Dict[int, Dict[str, float]] = {}
    start = int(start_ms) // DAY_MS * DAY_MS
    while start < end_ms:
        n = int(min(1000, (end_ms - start + DAY_MS - 1) // DAY_MS))
        got = get(URL.format(pair=pair), {"step": 86_400, "limit": n, "start": start // 1000})["data"]["ohlc"]
        for r in got:
            t = int(r["timestamp"]) * 1000
            if start_ms <= t < end_ms and float(r["volume"]) > 0.0:
                rows[t] = {k: float(r[k]) for k in ("open", "high", "low", "close", "volume")}
        last = max((int(r["timestamp"]) * 1000 for r in got), default=start)
        start = max(start + n * DAY_MS, last + DAY_MS) if got else start + n * DAY_MS
    return pd.DataFrame([{"open_time_ms": t, **rows[t]} for t in sorted(rows)],
                        columns=["open_time_ms", "open", "high", "low", "close", "volume"])


def download_dvol(currency: str, start_ms: int, end_ms: int, *, get: Get = _http) -> pd.DataFrame:
    """Deribit DVOL daily candles (annualised implied volatility in percent) in [start_ms, end_ms)."""
    rows: Dict[int, float] = {}
    end = int(end_ms)
    while end > start_ms:
        res = get(DVOL_URL, {"currency": currency, "start_timestamp": int(start_ms), "end_timestamp": end,
                             "resolution": "1D"})["result"]
        data = res.get("data") or []
        for t, _o, _h, _l, c in data:
            if start_ms <= int(t) < end_ms:
                rows[int(t)] = float(c)
        cont = res.get("continuation")
        if not data or cont is None or int(cont) >= end:
            break
        end = int(cont)
    return pd.DataFrame({"open_time_ms": sorted(rows), "dvol": [rows[t] for t in sorted(rows)]})


def origins(df: pd.DataFrame, *, cutoff_ms: int, first_ms: int = FIRST_ORIGIN) -> Dict[str, List[int]]:
    """Monday origins whose seven days end by `cutoff_ms`: evaluated, held out, and skipped for a missing bar."""
    present = set((pd.to_numeric(df["open_time_ms"]) // DAY_MS).astype(np.int64).tolist())
    out: Dict[str, List[int]] = {"evaluated": [], "holdout": [], "missing_bar": []}
    t = int(first_ms)
    while t + WEEK_DAYS * DAY_MS <= cutoff_ms:
        if t < HOLDOUT[1] and t + WEEK_DAYS * DAY_MS > HOLDOUT[0]:
            out["holdout"].append(t)
        elif all((t // DAY_MS + i) in present for i in range(-1, WEEK_DAYS)):
            out["evaluated"].append(t)
        else:
            out["missing_bar"].append(t)
        t += WEEK_DAYS * DAY_MS
    return out


def outcome(df: pd.DataFrame, origin_ms: int) -> Optional[Dict[str, float]]:
    """Start price and the week's final close, highest high and lowest low, as log moves from the start."""
    d = df.set_index((pd.to_numeric(df["open_time_ms"]) // DAY_MS).astype(np.int64))
    day0 = int(origin_ms) // DAY_MS
    need = [day0 - 1] + [day0 + i for i in range(WEEK_DAYS)]
    if not all(k in d.index for k in need):
        return None
    p0 = float(d.loc[day0 - 1, "close"])
    week = d.loc[[day0 + i for i in range(WEEK_DAYS)]]
    return {
        "p0": p0,
        "end": math.log(float(week["close"].iloc[-1]) / p0),
        "high": math.log(float(week["high"].max()) / p0),
        "low": math.log(float(week["low"].min()) / p0),
    }


def _levels() -> List[Tuple[str, float]]:
    return [(f"up{int(k * 100)}", math.log(1 + k)) for k in TOUCH_K] + [(f"down{int(k * 100)}", math.log(1 - k))
                                                                      for k in TOUCH_K]


LEVELS = _levels()


def touched(o: Mapping[str, float], level: float) -> int:
    return int(o["high"] >= level) if level >= 0 else int(o["low"] <= level)


# ── Forecasts ────────────────────────────────────────────────────────────

def model_forecast(df: pd.DataFrame, coin: str, origin_ms: int, n_paths: int = om.N_PATHS) -> Optional[Dict[str, Any]]:
    got = om.forecast(df, origin_ms, horizon_days=WEEK_DAYS, seed=om.seed_for(coin, origin_ms), n_paths=n_paths)
    if got is None:
        return None
    fit, paths = got
    return {
        "bands": {c: om.band(paths, c) for c in BANDS},
        "touch": {name: om.prob_touch(paths, lvl) for name, lvl in LEVELS},
        "fallback": fit.fallback,
    }


def history_count(df: pd.DataFrame, origin_ms: int) -> Optional[Dict[str, Any]]:
    """B0: every complete 7-day window in the 1,460 days before the origin, counted."""
    d = df.copy()
    d["day"] = (pd.to_numeric(d["open_time_ms"]) // DAY_MS).astype(np.int64)
    lo_day, end_day = (int(origin_ms) - om.WINDOW_DAYS * DAY_MS) // DAY_MS, int(origin_ms) // DAY_MS
    d = d[(d["day"] >= lo_day) & (d["day"] < end_day)].set_index("day").sort_index()
    if d.empty:
        return None
    full = d.reindex(range(lo_day, end_day))
    close = full["close"].to_numpy(dtype=float)
    high = full["high"].to_numpy(dtype=float)
    low = full["low"].to_numpy(dtype=float)
    ends, his, los = [], [], []
    for s in range(1, len(full) - WEEK_DAYS + 1):          # start day s needs the close of day s-1
        p0 = close[s - 1]
        wk = slice(s, s + WEEK_DAYS)
        if not np.isfinite(p0) or not np.all(np.isfinite(close[wk])):
            continue
        ends.append(math.log(close[s + WEEK_DAYS - 1] / p0))
        his.append(math.log(np.max(high[wk]) / p0))
        los.append(math.log(np.min(low[wk]) / p0))
    if len(ends) < 2:
        return None
    e, h, lw = np.array(ends), np.array(his), np.array(los)
    return {
        "bands": {c: (float(np.quantile(e, (1 - c) / 2)), float(np.quantile(e, 1 - (1 - c) / 2))) for c in BANDS},
        "touch": {name: float(np.mean(h >= lvl)) if lvl >= 0 else float(np.mean(lw <= lvl)) for name, lvl in LEVELS},
        "windows": len(e),
    }


def trade_lab_forecast(df: pd.DataFrame, coin: str, origin_ms: int) -> Optional[Dict[str, Any]]:
    """B1: the Trade Lab's assumption: 20-day realised volatility held constant, Student-t steps, bridge extremes."""
    from src.crypto_desk.pricing import HOURS_PER_YEAR, realized_vol_annualized
    from src.crypto_desk.trade_lab import _build_mc_shocks, fit_student_t_df

    d = df[pd.to_numeric(df["open_time_ms"]) + DAY_MS <= int(origin_ms)].sort_values("open_time_ms")
    closes = d["close"].astype(float).tolist()[-260:]                 # the desk's 260-day daily lookback
    sigma = realized_vol_annualized(closes, window=20)
    if sigma is None or sigma <= 0 or len(closes) < 21:
        return None
    df_t = fit_student_t_df(np.diff(np.log(np.asarray(closes, dtype=float))))
    shocks = _build_mc_shocks(coin=coin, side="long", hold_hours=WEEK_DAYS * 24.0, df_t=df_t)
    dt_years = shocks.step_hours / HOURS_PER_YEAR
    sig_step = sigma * math.sqrt(dt_years)
    local_sig = sig_step * shocks.scale_mult
    local_var = local_sig * local_sig
    dx = np.clip(-0.5 * sigma * sigma * dt_years + local_sig * shocks.z, -0.85, 0.85)
    x_end = np.cumsum(dx, axis=1)
    x_start = np.hstack([np.zeros((shocks.n_paths, 1)), x_end[:, :-1]])
    span = (x_end - x_start) ** 2
    hi = (0.5 * (x_start + x_end + np.sqrt(span + local_var * shocks.neg_2ln_u_hi))).max(axis=1)
    lo = (0.5 * (x_start + x_end - np.sqrt(span + local_var * shocks.neg_2ln_u_lo))).min(axis=1)
    end = x_end[:, -1]
    return {
        "bands": {c: (float(np.quantile(end, (1 - c) / 2)), float(np.quantile(end, 1 - (1 - c) / 2))) for c in BANDS},
        "touch": {name: float(np.mean(hi >= lvl)) if lvl >= 0 else float(np.mean(lo <= lvl)) for name, lvl in LEVELS},
    }


def dvol_forecast(dvol: Optional[pd.DataFrame], origin_ms: int) -> Optional[Dict[str, Any]]:
    """B2: DVOL of the day before the origin as the 7-day volatility of a driftless lognormal."""
    if dvol is None or dvol.empty:
        return None
    row = dvol[pd.to_numeric(dvol["open_time_ms"]) // DAY_MS == int(origin_ms) // DAY_MS - 1]
    if row.empty or not np.isfinite(float(row["dvol"].iloc[-1])) or float(row["dvol"].iloc[-1]) <= 0:
        return None
    s7 = float(row["dvol"].iloc[-1]) / 100.0 * math.sqrt(WEEK_DAYS / 365.0)
    return {
        "bands": {c: (-norm.ppf(0.5 + c / 2) * s7, norm.ppf(0.5 + c / 2) * s7) for c in BANDS},
        "touch": {name: float(min(1.0, 2.0 * norm.cdf(-abs(lvl) / s7))) for name, lvl in LEVELS},
        "sigma7": s7,
    }


# ── Scoring ──────────────────────────────────────────────────────────────

def tolerance(nominal: float, n: int) -> float:
    return TOL_Z * math.sqrt(nominal * (1.0 - nominal) / max(1, n))


def brier_rows(fcs: Sequence[Mapping[str, Any]], outs: Sequence[Mapping[str, float]]) -> np.ndarray:
    """Per-origin Brier score summed over the six touch events."""
    return np.array([sum((f["touch"][name] - touched(o, lvl)) ** 2 for name, lvl in LEVELS) for f, o in zip(fcs, outs)])


def skill(bs_model: np.ndarray, bs_base: np.ndarray, *, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> Dict[str, float]:
    """Brier skill `1 - BS_model / BS_base` with a percentile bootstrap over whole weeks."""
    n = len(bs_model)
    if n == 0:
        return {"skill": float("nan"), "low": float("nan"), "high": float("nan")}
    point = 1.0 - float(bs_model.mean()) / float(bs_base.mean()) if bs_base.mean() > 0 else float("nan")
    if n < 2:
        return {"skill": point, "low": float("nan"), "high": float("nan")}
    idx = np.random.default_rng(seed).integers(0, n, size=(n_boot, n))
    boot = 1.0 - bs_model[idx].mean(axis=1) / bs_base[idx].mean(axis=1)
    return {"skill": point, "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975))}


def coverage(fcs: Sequence[Mapping[str, Any]], outs: Sequence[Mapping[str, float]]) -> Dict[str, Dict[str, float]]:
    n = len(outs)
    res: Dict[str, Dict[str, float]] = {}
    for c in BANDS:
        inside = [f["bands"][c][0] <= o["end"] <= f["bands"][c][1] for f, o in zip(fcs, outs)]
        below = [o["end"] < f["bands"][c][0] for f, o in zip(fcs, outs)]
        cov = float(np.mean(inside)) if n else float("nan")
        res[f"{int(c * 100)}"] = {
            "nominal": c, "coverage": cov, "tolerance": tolerance(c, n),
            "below": float(np.mean(below)) if n else float("nan"),
            "ok": bool(n and abs(cov - c) <= tolerance(c, n)),
        }
    return res


def reliability(fcs: Sequence[Mapping[str, Any]], outs: Sequence[Mapping[str, float]]) -> List[Dict[str, Any]]:
    """Touch odds in ten-point buckets against how often the touch happened."""
    p = np.array([f["touch"][name] for f in fcs for name, _ in LEVELS])
    o = np.array([touched(out, lvl) for out in outs for _, lvl in LEVELS])
    rows = []
    for lo in np.arange(0.0, 1.0, 0.1):
        m = (p >= lo) & ((p < lo + 0.1) if lo < 0.9 else (p <= 1.0))
        if m.any():
            rows.append({"bucket": f"{int(round(lo * 100))}-{int(round(lo * 100)) + 10}%", "n": int(m.sum()),
                         "said": float(p[m].mean()), "happened": float(o[m].mean())})
    return rows


def _method_block(fcs: List[Mapping[str, Any]], base: List[Mapping[str, Any]], outs: List[Mapping[str, float]]) -> Dict[str, Any]:
    return {
        "n": len(outs),
        "coverage": coverage(fcs, outs),
        "skill_vs_history": skill(brier_rows(fcs, outs), brier_rows(base, outs)),
        "brier": float(brier_rows(fcs, outs).mean()) if outs else float("nan"),
    }


def evaluate_coin(df: pd.DataFrame, coin: str, *, cutoff_ms: int, dvol: Optional[pd.DataFrame] = None,
                  n_paths: int = om.N_PATHS, first_ms: int = FIRST_ORIGIN) -> Dict[str, Any]:
    """The registered statistics for one coin."""
    o = origins(df, cutoff_ms=cutoff_ms, first_ms=first_ms)
    rows: List[Dict[str, Any]] = []
    no_history = 0
    for t in o["evaluated"]:
        out = outcome(df, t)
        mf = model_forecast(df, coin, t, n_paths=n_paths)
        b0 = history_count(df, t)
        if out is None or mf is None or b0 is None:
            no_history += 1
            continue
        rows.append({"t": t, "out": out, "model": mf, "b0": b0, "b1": trade_lab_forecast(df, coin, t),
                     "b2": dvol_forecast(dvol, t)})
    outs = [r["out"] for r in rows]
    model = _method_block([r["model"] for r in rows], [r["b0"] for r in rows], outs)
    model["fallback_fits"] = int(sum(r["model"]["fallback"] for r in rows))
    passed = bool(rows) and all(v["ok"] for v in model["coverage"].values()) and model["skill_vs_history"]["low"] > 0
    with_b1 = [r for r in rows if r["b1"] is not None]
    with_b2 = [r for r in rows if r["b2"] is not None]
    width = [((r["b2"]["bands"][0.8][1] - r["b2"]["bands"][0.8][0]) / (r["model"]["bands"][0.8][1] - r["model"]["bands"][0.8][0]))
             for r in with_b2]
    return {
        "coin": coin,
        "origins": {"evaluated": len(rows), "holdout": len(o["holdout"]), "missing_bar": len(o["missing_bar"]),
                    "too_little_history": no_history,
                    "first": _date(rows[0]["t"]) if rows else None, "last": _date(rows[-1]["t"]) if rows else None},
        "model": model,
        "history_count": {"coverage": coverage([r["b0"] for r in rows], outs),
                          "brier": float(brier_rows([r["b0"] for r in rows], outs).mean()) if rows else float("nan")},
        "trade_lab": _method_block([r["b1"] for r in with_b1], [r["b0"] for r in with_b1], [r["out"] for r in with_b1]),
        "options_market": {**_method_block([r["b2"] for r in with_b2], [r["b0"] for r in with_b2], [r["out"] for r in with_b2]),
                           "model_on_same_weeks": _method_block([r["model"] for r in with_b2], [r["b0"] for r in with_b2],
                                                                [r["out"] for r in with_b2]),
                           "width_80_vs_model": float(np.median(width)) if width else float("nan")},
        "reliability": reliability([r["model"] for r in rows], outs),
        "pass": passed,
        "_rows": rows,
    }


def _date(t: int) -> str:
    return dt.datetime.fromtimestamp(t / 1000, tz=dt.timezone.utc).strftime("%Y-%m-%d")


def evaluate(data: Mapping[str, pd.DataFrame], *, cutoff_ms: int, dvol: Optional[Mapping[str, pd.DataFrame]] = None,
             n_paths: int = om.N_PATHS) -> Dict[str, Any]:
    """All coins, the pooled reliability table and the verdict."""
    dvol = dvol or {}
    coins = {c: evaluate_coin(df, c, cutoff_ms=cutoff_ms, dvol=dvol.get(c), n_paths=n_paths) for c, df in data.items()}
    pooled = [r for c in PRIMARY if c in coins for r in coins[c]["_rows"]]
    for v in coins.values():
        v.pop("_rows")
    return {
        "registration": "docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md",
        "cutoff": _date(cutoff_ms),
        "coins": coins,
        "reliability_pooled": reliability([r["model"] for r in pooled], [r["out"] for r in pooled]),
        "verdict": {c: ("PASS" if coins[c]["pass"] else "FAIL") for c in PRIMARY if c in coins},
    }


__all__ = [
    "BANDS", "DATA_START", "FIRST_ORIGIN", "HOLDOUT", "LEVELS", "PAIRS", "PRIMARY", "TOUCH_K", "brier_rows", "coverage",
    "download_daily", "download_dvol", "dvol_forecast", "evaluate", "evaluate_coin", "history_count", "model_forecast",
    "origins", "outcome", "reliability", "skill", "tolerance", "touched", "trade_lab_forecast",
]
