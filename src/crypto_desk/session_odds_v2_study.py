"""Preregistered Session-Odds v2 Challenger & Unread Holdout Evaluator (`PREREG_CRYPTO_SESSION_ODDS_V2`).

Preregistration committed BEFORE reading unread `2022-07-01..2023-05-31` outcomes:
  `docs/PREREG_CRYPTO_SESSION_ODDS_V2_20261214.md`

Challenger model (pure, zero-I/O, strictly driftless):
  1. 90-day trailing UTC hour-of-day + weekend volatility seasonality (same shrinkage as v1).
  2. Variance-targeted asymmetric Student-t GJR-GARCH(1,1) fitted by exact Student-t MLE over
     `(a, g, b, nu)` with `nu in [3.2, 30.0]`.
  3. Unit-variance Student-t innovations coupled via quantile-matched copula to paired empirical
     intra-hour OHLC wick excesses `(z_up, z_dn)` (fixing Brownian-bridge wick understatement).

Honesty rule:
  - Move size and touch odds only; paths have strictly zero drift and NEVER forecast direction.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.signal import lfilter
from scipy.special import gammaln
from scipy.stats import t as student_t

from src.crypto_desk import binance_intraday as bi
from src.crypto_desk import intraday_odds as io
from src.crypto_desk import session_odds_study as sos

HOUR_MS = 3_600_000
DAY_MS = 86_400_000
MIN_RETURNS = 168
FIT_DAYS_V2 = 90
V1_FIT_DAYS = 30
HOUR_SHRINK_K = 10.0
WKND_SHRINK_K = 48.0
N_PATHS_STUDY = 8_000
BOOT_SEED_V2 = 20261214
N_BOOT = 10_000

PRIMARY_HORIZONS: Tuple[int, ...] = (4, 12, 24, 48)
REPORTED_HORIZONS: Tuple[int, ...] = (4, 12, 24, 48, 72, 168)
CRITICAL_TAIL_CHECKS: Tuple[Tuple[int, str], ...] = ((24, "0.8"), (24, "0.95"), (48, "0.8"), (48, "0.95"))
PRIMARY_COINS: Tuple[str, ...] = ("BTC", "ETH")

START_PARAMS = (0.05, 0.06, 0.86, 5.0)      # (a, g, b, nu)
FALLBACK_PARAMS = (0.05, 0.06, 0.86, 5.0)
MAX_PERSISTENCE = 0.992
NU_MIN = 3.2
NU_MAX = 30.0
VAR_FLOOR_MULT = 0.10
VAR_CEIL_MULT = 25.0

_CDF_GRID_X: np.ndarray = np.linspace(0.0, 14.0, 1024, dtype=float)


def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


# Unread window kept completely excluded by v1 (`crypto-session-odds-calibration`)
UNREAD_ORIGINS_LO_MS = _ms("2022-07-01")
UNREAD_ORIGINS_HI_MS = _ms("2023-05-24")   # last origin whose 168h outcome ends strictly before 2023-06-01
UNREAD_OUTCOME_END_MS = _ms("2023-06-01")


@dataclass(frozen=True)
class IntradayV2Fit:
    hour_mult: np.ndarray          # length 24, RMS-normalized around 1.0
    weekend_mult: float
    a: float
    g: float
    b: float
    w: float
    nu: float                      # Student-t degrees of freedom in [3.2, 30.0]
    p_neg: float
    var_mean: float                # 90d long-run deseasonalized hourly variance
    v_next: float                  # one-hour-ahead deseasonalized variance
    z_sorted_up: np.ndarray        # empirical z_up sorted ascending by |z_close|
    z_sorted_dn: np.ndarray        # empirical z_dn sorted ascending by |z_close|
    max_emp_abs_z: float
    fallback: bool
    n_returns: int

    @property
    def vol_regime_ratio(self) -> float:
        return math.sqrt(self.v_next / self.var_mean) if self.var_mean > 0 else 1.0


def _clean_hourly_ohlc(df: Optional[pd.DataFrame], now_ms: int) -> Optional[pd.DataFrame]:
    """Validate and sort completed hourly OHLC bars strictly before `now_ms`."""
    req = ("open_time_ms", "high", "low", "close")
    if df is None or df.empty or any(c not in df.columns for c in req):
        return None
    d = df[list(req)].apply(pd.to_numeric, errors="coerce")
    arr = d.to_numpy(dtype=float)
    ok = (
        np.isfinite(arr).all(axis=1)
        & (d["close"].to_numpy(dtype=float) > 0.0)
        & (d["high"].to_numpy(dtype=float) > 0.0)
        & (d["low"].to_numpy(dtype=float) > 0.0)
        & (d["open_time_ms"].to_numpy(dtype=np.int64) + HOUR_MS <= int(now_ms))
    )
    d = d[ok].drop_duplicates("open_time_ms", keep="last").sort_values("open_time_ms").reset_index(drop=True)
    return d if len(d) >= MIN_RETURNS + 1 else None


def _gjr_var_path(u: np.ndarray, a: float, g: float, b: float, var_mean: float, p_neg: float) -> np.ndarray:
    """Conditional variance path s2[0..n] using C-accelerated lfilter."""
    n = len(u)
    s2: np.ndarray = np.empty(n + 1, dtype=float)
    s2[0] = var_mean
    if n == 0:
        return s2
    w = max((1.0 - a - p_neg * g - b) * var_mean, 1e-12)
    u2 = u * u
    drive = w + (a + g * (u < 0.0)) * u2
    y, _ = lfilter([1.0], [1.0, -b], drive, zi=np.array([b * var_mean], dtype=float))
    s2[1:] = np.clip(y, VAR_FLOOR_MULT * var_mean, VAR_CEIL_MULT * var_mean)
    return s2


def fit_intraday_v2(df: Optional[pd.DataFrame], now_ms: int) -> Optional[IntradayV2Fit]:
    """Fit 90d UTC seasonality + Student-t GJR-GARCH(1,1) + magnitude-ordered OHLC wicks. Pure."""
    d = _clean_hourly_ohlc(df, now_ms)
    if d is None:
        return None
    ts = d["open_time_ms"].to_numpy(dtype=np.int64)
    cl = d["close"].to_numpy(dtype=float)
    hi = d["high"].to_numpy(dtype=float)
    lo = d["low"].to_numpy(dtype=float)

    keep = np.diff(ts) == HOUR_MS
    if int(np.sum(keep)) < MIN_RETURNS:
        return None

    c0 = cl[:-1][keep]
    c1 = cl[1:][keep]
    h1 = hi[1:][keep]
    l1 = lo[1:][keep]
    end_ts = ts[1:][keep]

    rets = np.log(c1 / c0)
    hi_ref = np.maximum(c0, c1)
    lo_ref = np.minimum(c0, c1)
    wick_up = np.maximum(0.0, np.log(np.maximum(h1, hi_ref) / hi_ref))
    wick_dn = np.maximum(0.0, np.log(lo_ref / np.minimum(l1, lo_ref)))

    r2 = rets * rets
    base_v = float(np.mean(r2))
    if not (math.isfinite(base_v) and base_v > 0.0):
        return None

    # 1. Empirical UTC hour-of-day + weekend seasonality (same shrinkage as v1)
    hours = ((end_ts // HOUR_MS) % 24).astype(np.int64)
    weekdays = (((end_ts // DAY_MS) + 3) % 7).astype(np.int64)
    is_wknd = weekdays >= 5

    wk_r2 = r2[~is_wknd]
    we_r2 = r2[is_wknd]
    wk_v = float(np.mean(wk_r2)) if len(wk_r2) else base_v
    if len(we_r2) and wk_v > 0.0:
        we_shrunk = (float(np.sum(we_r2)) + WKND_SHRINK_K * wk_v) / (len(we_r2) + WKND_SHRINK_K)
        weekend_mult = float(np.clip(math.sqrt(we_shrunk / wk_v), 0.55, 1.35))
    else:
        weekend_mult = 1.0

    wk_scale = np.where(is_wknd, weekend_mult, 1.0)
    r2_nowe = r2 / (wk_scale * wk_scale)
    base_nowe = float(np.mean(r2_nowe))
    h_mult: np.ndarray = np.ones(24, dtype=float)
    for h in range(24):
        m = hours == h
        cnt = int(np.sum(m))
        if cnt > 0 and base_nowe > 0.0:
            hv = (float(np.sum(r2_nowe[m])) + HOUR_SHRINK_K * base_nowe) / (cnt + HOUR_SHRINK_K)
            h_mult[h] = float(np.clip(math.sqrt(hv / base_nowe), 0.55, 1.85))
    rms_h = math.sqrt(float(np.mean(h_mult * h_mult)))
    if rms_h > 0:
        h_mult = h_mult / rms_h

    season = np.maximum(h_mult[hours] * wk_scale, 1e-6)
    u = rets / season
    w_up = wick_up / season
    w_dn = wick_dn / season

    var_mean = float(np.mean(u * u))
    if not (math.isfinite(var_mean) and var_mean > 0.0):
        return None
    p_neg = float(np.mean(u < 0.0))
    u2 = u * u
    n_obs = len(u)

    # 2. Student-t MLE for variance-targeted GJR-GARCH(1,1)
    def nll(params: np.ndarray) -> float:
        a_v, g_v, b_v, nu_v = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if (
            a_v < 0.005 or a_v > 0.35
            or g_v < 0.0 or g_v > 0.35
            or b_v < 0.50 or b_v > 0.985
            or nu_v < NU_MIN or nu_v > NU_MAX
            or (a_v + p_neg * g_v + b_v) >= MAX_PERSISTENCE
        ):
            return 1e12
        s2 = _gjr_var_path(u, a_v, g_v, b_v, var_mean, p_neg)[:-1]
        if np.any(s2 <= 1e-18) or not np.all(np.isfinite(s2)):
            return 1e12
        c_const = gammaln(0.5 * nu_v) - gammaln(0.5 * (nu_v + 1.0)) + 0.5 * math.log(math.pi * (nu_v - 2.0))
        ll = n_obs * c_const + 0.5 * float(np.sum(np.log(s2))) + 0.5 * (nu_v + 1.0) * float(
            np.sum(np.log1p(u2 / ((nu_v - 2.0) * s2)))
        )
        return ll if math.isfinite(ll) else 1e12

    res = minimize(
        nll,
        x0=np.array(START_PARAMS, dtype=float),
        method="Nelder-Mead",
        options={"maxiter": 300, "xatol": 1e-3, "fatol": 1e-2},
    )
    a, g, b, nu = FALLBACK_PARAMS
    fallback = True
    if res.success and math.isfinite(float(res.fun)):
        ca, cg, cb, cnu = (float(res.x[i]) for i in range(4))
        if (
            0.005 <= ca <= 0.35
            and 0.0 <= cg <= 0.35
            and 0.50 <= cb <= 0.985
            and NU_MIN <= cnu <= NU_MAX
            and (ca + p_neg * cg + cb) < MAX_PERSISTENCE
        ):
            a, g, b, nu = ca, cg, cb, cnu
            fallback = False

    s2_full = _gjr_var_path(u, a, g, b, var_mean, p_neg)
    sig = np.sqrt(np.maximum(s2_full[:-1], 1e-18))
    z = u / sig
    z = z - float(np.mean(z))
    z_sd = math.sqrt(float(np.mean(z * z)))
    if z_sd > 0:
        z = z / z_sd
    z_up = w_up / sig
    z_dn = w_dn / sig

    order = np.argsort(np.abs(z))
    max_abs_z = float(np.max(np.abs(z))) if len(z) else 4.0
    w = max((1.0 - a - p_neg * g - b) * var_mean, 1e-12)
    return IntradayV2Fit(
        hour_mult=h_mult,
        weekend_mult=weekend_mult,
        a=a,
        g=g,
        b=b,
        w=w,
        nu=nu,
        p_neg=p_neg,
        var_mean=var_mean,
        v_next=float(s2_full[-1]),
        z_sorted_up=z_up[order].astype(float),
        z_sorted_dn=z_dn[order].astype(float),
        max_emp_abs_z=max(max_abs_z, 1.0),
        fallback=fallback,
        n_returns=n_obs,
    )


def simulate_v2(
    fit: IntradayV2Fit,
    *,
    now_ms: int,
    horizon_hours: int = io.MAX_HORIZON,
    n_paths: int = io.N_PATHS,
    seed: int = 1,
) -> io.IntradayPaths:
    """Driftless Student-t GJR-GARCH(1,1) paths with quantile-matched empirical OHLC wicks."""
    h = max(1, int(horizon_hours))
    rng = np.random.default_rng(seed)
    close: np.ndarray = np.empty((n_paths, h), dtype=float)
    high: np.ndarray = np.empty((n_paths, h), dtype=float)
    low: np.ndarray = np.empty((n_paths, h), dtype=float)
    step_mult: np.ndarray = np.empty(h, dtype=float)

    v: np.ndarray = np.full(n_paths, fit.v_next, dtype=float)
    v_lo, v_hi = VAR_FLOOR_MULT * fit.var_mean, VAR_CEIL_MULT * fit.var_mean
    x0: np.ndarray = np.zeros(n_paths, dtype=float)
    base_hour_ms = (int(now_ms) // HOUR_MS) * HOUR_MS

    nu = fit.nu
    t_scale = math.sqrt((nu - 2.0) / nu)
    # Precompute 2 * F_{t_nu}(|z| / t_scale) - 1 on _CDF_GRID_X for fast vectorized quantile coupling
    cdf_q = np.clip(2.0 * student_t.cdf(_CDF_GRID_X / t_scale, df=nu) - 1.0, 0.0, 0.999999)
    n_emp = len(fit.z_sorted_up)
    jitter_span = max(1, int(round(0.02 * n_emp)))

    for step in range(h):
        fut_ms = base_hour_ms + (step + 1) * HOUR_MS
        utc_h = int((fut_ms // HOUR_MS) % 24)
        wkday = int(((fut_ms // DAY_MS) + 3) % 7)
        s_mult = float(fit.hour_mult[utc_h] * (fit.weekend_mult if wkday >= 5 else 1.0))
        step_mult[step] = s_mult

        z_sim = rng.standard_t(nu, size=n_paths) * t_scale
        sig_u = np.sqrt(np.maximum(v, 1e-18))
        u_sim = sig_u * z_sim
        r_sim = u_sim * s_mult
        x1 = x0 + r_sim

        abs_z = np.abs(z_sim)
        q = np.interp(abs_z, _CDF_GRID_X, cdf_q)
        base_idx = np.clip((q * (n_emp - 1)).astype(np.int64), 0, n_emp - 1)
        if jitter_span > 0 and n_emp > 4:
            jit = rng.integers(-jitter_span, jitter_span + 1, size=n_paths)
            idx = np.clip(base_idx + jit, 0, n_emp - 1)
        else:
            idx = base_idx

        tail_mult = np.where(
            abs_z > fit.max_emp_abs_z,
            np.minimum(2.0, abs_z / fit.max_emp_abs_z),
            1.0,
        )
        eff_sig = sig_u * s_mult * tail_mult
        high[:, step] = np.maximum(x0, x1) + eff_sig * fit.z_sorted_up[idx]
        low[:, step] = np.minimum(x0, x1) - eff_sig * fit.z_sorted_dn[idx]
        close[:, step] = x1

        coeff = fit.a + np.where(u_sim < 0.0, fit.g, 0.0)
        v = np.clip(fit.w + coeff * (u_sim * u_sim) + fit.b * v, v_lo, v_hi)
        x0 = x1

    return io.IntradayPaths(close, high, low, step_mult)


# ── Preregistered Unread Holdout Evaluator ─────────────────────────────────

def unread_origins() -> List[int]:
    """One daily origin at UTC hour `(5 * d) mod 24` strictly inside `2022-07-01..2023-05-24`."""
    out: List[int] = []
    day = UNREAD_ORIGINS_LO_MS
    while day <= UNREAD_ORIGINS_HI_MS:
        d = (day - sos.DAY0) // DAY_MS
        t = day + int((5 * d) % 24) * HOUR_MS
        if t + max(REPORTED_HORIZONS) * HOUR_MS <= UNREAD_OUTCOME_END_MS:
            out.append(t)
        day += DAY_MS
    return out


def _forecast_model(
    hourly: pd.DataFrame,
    origin_ms: int,
    coin: str,
    *,
    version: str,
    n_paths: int = N_PATHS_STUDY,
) -> Optional[Dict[str, Any]]:
    seed = io.seed_for(coin, origin_ms)
    if version == "v2":
        fit_df = sos._window(hourly, origin_ms - FIT_DAYS_V2 * DAY_MS, origin_ms)
        fit2 = fit_intraday_v2(fit_df, origin_ms)
        if fit2 is None:
            return None
        paths = simulate_v2(fit2, now_ms=origin_ms - 1, horizon_hours=max(REPORTED_HORIZONS), n_paths=n_paths, seed=seed)
        meta = {"a": fit2.a, "g": fit2.g, "b": fit2.b, "nu": fit2.nu, "fallback": fit2.fallback}
    else:
        fit_df = sos._window(hourly, origin_ms - V1_FIT_DAYS * DAY_MS, origin_ms)
        fit1 = io.fit_intraday(fit_df, origin_ms)
        if fit1 is None:
            return None
        paths = io.simulate(fit1, now_ms=origin_ms - 1, horizon_hours=max(REPORTED_HORIZONS), n_paths=n_paths, seed=seed)
        meta = {}

    cum_hi = np.maximum.accumulate(paths.high, axis=1)
    cum_lo = np.minimum.accumulate(paths.low, axis=1)
    bands: Dict[int, Dict[str, Tuple[float, float]]] = {}
    touch: Dict[sos.Event, float] = {}
    for h in REPORTED_HORIZONS:
        end = paths.close[:, h - 1]
        bands[h] = {name: (float(np.quantile(end, q_lo)), float(np.quantile(end, q_hi))) for name, q_lo, q_hi in sos.BANDS}
        for k in sos.TOUCH_K[h]:
            touch[(h, k, "up")] = float(np.mean(cum_hi[:, h - 1] >= math.log1p(k)))
            touch[(h, k, "down")] = float(np.mean(cum_lo[:, h - 1] <= math.log1p(-k)))
    return {"bands": bands, "touch": touch, "meta": meta}


def _bootstrap_skill(bs_cand: np.ndarray, bs_ref: np.ndarray, weeks: np.ndarray) -> Dict[str, Any]:
    if len(bs_cand) == 0 or float(bs_ref.sum()) <= 0.0:
        return {"skill": None, "low": None, "high": None, "n": int(len(bs_cand)), "weeks": 0}
    point = 1.0 - float(bs_cand.sum()) / float(bs_ref.sum())
    uw, inv = np.unique(weeks, return_inverse=True)
    sc = np.bincount(inv, weights=bs_cand)
    sr = np.bincount(inv, weights=bs_ref)
    idx = np.random.default_rng(BOOT_SEED_V2).integers(0, len(uw), size=(N_BOOT, len(uw)))
    boot = 1.0 - sc[idx].sum(axis=1) / np.maximum(sr[idx].sum(axis=1), 1e-18)
    return {
        "skill": round(point, 5),
        "low": round(float(np.quantile(boot, 0.025)), 5),
        "high": round(float(np.quantile(boot, 0.975)), 5),
        "n": int(len(bs_cand)),
        "weeks": int(len(uw)),
    }


def _rare_touch_0_10_stats(rows: Sequence[Mapping[str, Any]], key: str) -> Dict[str, Any]:
    """Calibration error in the 0–10% predicted touch bucket across primary horizons (4h–48h)."""
    evs = sos.events(PRIMARY_HORIZONS)
    preds: List[float] = []
    hits: List[float] = []
    for r in rows:
        tmap = r[key]["touch"]
        for e in evs:
            if r["o"].get(e[0]) is None:
                continue
            p = float(tmap[e])
            if 0.0 <= p < 0.10:
                preds.append(p)
                hits.append(sos._touched(r["o"][e[0]], e))
    if not preds:
        return {"n": 0, "mean_pred": None, "realized": None, "abs_err": None}
    mp = float(np.mean(preds))
    mr = float(np.mean(hits))
    return {"n": len(preds), "mean_pred": round(mp, 5), "realized": round(mr, 5), "abs_err": round(abs(mr - mp), 5)}


def _reliability_10pt(rows: Sequence[Mapping[str, Any]], key: str) -> List[Dict[str, Any]]:
    evs = sos.events(PRIMARY_HORIZONS)
    buckets: Dict[int, Tuple[List[float], List[float]]] = {b: ([], []) for b in range(10)}
    for r in rows:
        tmap = r[key]["touch"]
        for e in evs:
            if r["o"].get(e[0]) is None:
                continue
            p = float(tmap[e])
            b = min(9, max(0, int(p * 10.0)))
            buckets[b][0].append(p)
            buckets[b][1].append(sos._touched(r["o"][e[0]], e))
    out: List[Dict[str, Any]] = []
    for b in range(10):
        ps, hs = buckets[b]
        out.append({
            "bucket": f"{b * 10}-{(b + 1) * 10}%",
            "n": len(ps),
            "mean_pred": round(float(np.mean(ps)), 4) if ps else None,
            "realized": round(float(np.mean(hs)), 4) if hs else None,
        })
    return out


def evaluate_coin(
    hourly: pd.DataFrame,
    coin: str,
    origin_list: Sequence[int],
    *,
    n_paths: int = N_PATHS_STUDY,
    progress: Optional[Callable[[str], None]] = None,
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """Evaluate v2 vs v1 vs B0 on identical origins for one coin."""
    hourly = hourly.sort_values("open_time_ms").reset_index(drop=True)
    rows: List[Dict[str, Any]] = []
    skipped = {"no_fit": 0, "no_outcome": 0}
    nus: List[float] = []
    fallbacks = 0

    for i, origin in enumerate(origin_list):
        o = sos.outcome(hourly, origin)
        if all(v is None for v in o.values()):
            skipped["no_outcome"] += 1
            continue
        f2 = _forecast_model(hourly, origin, coin, version="v2", n_paths=n_paths)
        f1 = _forecast_model(hourly, origin, coin, version="v1", n_paths=n_paths)
        if f2 is None or f1 is None:
            skipped["no_fit"] += 1
            continue
        b0 = sos.baseline(hourly, origin)
        rows.append({"t": origin, "v2": f2, "v1": f1, "b0": b0, "o": o})
        if f2["meta"]:
            nus.append(float(f2["meta"]["nu"]))
            if f2["meta"].get("fallback"):
                fallbacks += 1
        if progress and (i + 1) % 80 == 0:
            progress(f"{coin}: {i + 1}/{len(origin_list)} origins")

    horizons_out: Dict[str, Any] = {}
    for h in REPORTED_HORIZONS:
        hr = [r for r in rows if r["o"][h] is not None]
        n = len(hr)
        cov_v2: Dict[str, Any] = {}
        cov_v1: Dict[str, Any] = {}
        for name, _, _ in sos.BANDS:
            nom = float(name)
            tol = sos.tolerance(nom, n, h)
            for tag, cov_d in (("v2", cov_v2), ("v1", cov_v1)):
                ins = [r[tag]["bands"][h][name][0] <= r["o"][h]["end"] <= r[tag]["bands"][h][name][1] for r in hr]
                c = float(np.mean(ins)) if n else float("nan")
                cov_d[name] = {
                    "nominal": nom,
                    "coverage": round(c, 4) if math.isfinite(c) else None,
                    "tolerance": round(tol, 4),
                    "ok": bool(n and math.isfinite(c) and abs(c - nom) <= tol),
                }
        ev = sos.events((h,))
        hb = [r for r in hr if all(e in r["b0"]["touch"] for e in ev)]
        bs_v2 = np.array([sum((r["v2"]["touch"][e] - sos._touched(r["o"][h], e)) ** 2 for e in ev) for r in hb], dtype=float)
        bs_v1 = np.array([sum((r["v1"]["touch"][e] - sos._touched(r["o"][h], e)) ** 2 for e in ev) for r in hb], dtype=float)
        bs_b0 = np.array([sum((r["b0"]["touch"][e] - sos._touched(r["o"][h], e)) ** 2 for e in ev) for r in hb], dtype=float)
        wks = np.array([sos._week(r["t"]) for r in hb], dtype=np.int64)
        horizons_out[str(h)] = {
            "n": n,
            "v2_coverage": cov_v2,
            "v1_coverage": cov_v1,
            "v2_vs_v1_skill": _bootstrap_skill(bs_v2, bs_v1, wks),
            "v2_vs_b0_skill": _bootstrap_skill(bs_v2, bs_b0, wks),
            "v1_vs_b0_skill": _bootstrap_skill(bs_v1, bs_b0, wks),
        }

    # Primary 4h–48h rule metrics
    prim_ev = sos.events(PRIMARY_HORIZONS)
    rr = [
        r for r in rows
        if all(r["o"][h] is not None for h in PRIMARY_HORIZONS)
        and all(e in r["b0"]["touch"] for e in prim_ev)
    ]
    bs2_p = np.array([sum((r["v2"]["touch"][e] - sos._touched(r["o"][e[0]], e)) ** 2 for e in prim_ev) for r in rr], dtype=float)
    bs1_p = np.array([sum((r["v1"]["touch"][e] - sos._touched(r["o"][e[0]], e)) ** 2 for e in prim_ev) for r in rr], dtype=float)
    bs0_p = np.array([sum((r["b0"]["touch"][e] - sos._touched(r["o"][e[0]], e)) ** 2 for e in prim_ev) for r in rr], dtype=float)
    wks_p = np.array([sos._week(r["t"]) for r in rr], dtype=np.int64)

    n_bands_ok_v2 = sum(
        1 for h in PRIMARY_HORIZONS for name, _, _ in sos.BANDS
        if horizons_out[str(h)]["v2_coverage"][name]["ok"]
    )
    n_bands_ok_v1 = sum(
        1 for h in PRIMARY_HORIZONS for name, _, _ in sos.BANDS
        if horizons_out[str(h)]["v1_coverage"][name]["ok"]
    )
    crit_ok_v2 = all(horizons_out[str(h)]["v2_coverage"][b]["ok"] for h, b in CRITICAL_TAIL_CHECKS)
    sk_v1 = _bootstrap_skill(bs2_p, bs1_p, wks_p)
    sk_b0 = _bootstrap_skill(bs2_p, bs0_p, wks_p)
    sk1_b0 = _bootstrap_skill(bs1_p, bs0_p, wks_p)

    cond1 = (n_bands_ok_v2 >= 10) and crit_ok_v2
    cond2 = (
        sk_v1["low"] is not None and sk_v1["low"] > 0.0
        and sk_b0["skill"] is not None and sk_b0["skill"] > 0.0
    )

    summary = {
        "coin": coin,
        "n_origins": len(rows),
        "skipped": skipped,
        "median_nu": round(float(np.median(nus)), 2) if nus else None,
        "fallbacks": fallbacks,
        "horizons": horizons_out,
        "primary_4h_48h": {
            "v2_bands_ok": n_bands_ok_v2,
            "v1_bands_ok": n_bands_ok_v1,
            "critical_tail_ok": crit_ok_v2,
            "cond1_bands_pass": cond1,
            "v2_vs_v1_skill": sk_v1,
            "v2_vs_b0_skill": sk_b0,
            "v1_vs_b0_skill": sk1_b0,
            "cond2_skill_pass": cond2,
            "rare_0_10_v2": _rare_touch_0_10_stats(rows, "v2"),
            "rare_0_10_v1": _rare_touch_0_10_stats(rows, "v1"),
        },
    }
    return summary, rows


def run_unread_study(
    *,
    coins: Sequence[str] = bi.COINS,
    data_dir: Optional[str] = None,
    n_paths: int = N_PATHS_STUDY,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run the single preregistered evaluation on the unread `2022-07-01..2023-05-31` window."""
    from pathlib import Path
    from src.paths import repo_path

    root = Path(data_dir) if data_dir else Path(repo_path("data/crypto_intraday"))
    origs = unread_origins()
    # Need 90d fit window before 2022-07-01 (i.e. from 2022-04-01) through 2023-05-31
    months_needed = [
        "2022-04", "2022-05", "2022-06", "2022-07", "2022-08", "2022-09", "2022-10",
        "2022-11", "2022-12", "2023-01", "2023-02", "2023-03", "2023-04", "2023-05",
    ]
    per_coin: Dict[str, Any] = {}
    primary_rows: List[Dict[str, Any]] = []

    for c in coins:
        c_up = c.upper()
        dfs: List[pd.DataFrame] = []
        for ym in months_needed:
            fp = root / c_up / f"klines_15m_{ym}.parquet"
            if fp.is_file():
                dfs.append(pd.read_parquet(fp))
        if not dfs:
            continue
        k15 = pd.concat(dfs, ignore_index=True).sort_values("open_time_ms").drop_duplicates("open_time_ms").reset_index(drop=True)
        hourly = bi.to_hourly(k15)
        res, rows = evaluate_coin(hourly, c_up, origs, n_paths=n_paths, progress=progress)
        per_coin[c_up] = res
        if c_up in PRIMARY_COINS:
            primary_rows.extend(rows)

    rare_v2 = _rare_touch_0_10_stats(primary_rows, "v2")
    rare_v1 = _rare_touch_0_10_stats(primary_rows, "v1")
    cond3 = (
        rare_v2["abs_err"] is not None
        and rare_v1["abs_err"] is not None
        and rare_v2["abs_err"] < rare_v1["abs_err"]
    )

    btc_ok = bool(per_coin.get("BTC", {}).get("primary_4h_48h", {}).get("cond1_bands_pass"))
    eth_ok = bool(per_coin.get("ETH", {}).get("primary_4h_48h", {}).get("cond1_bands_pass"))
    btc_sk = bool(per_coin.get("BTC", {}).get("primary_4h_48h", {}).get("cond2_skill_pass"))
    eth_sk = bool(per_coin.get("ETH", {}).get("primary_4h_48h", {}).get("cond2_skill_pass"))

    if btc_ok and eth_ok and btc_sk and eth_sk and cond3:
        verdict = "VALIDATED"
        promote = True
    elif (btc_sk and eth_sk and cond3) or ((btc_ok and btc_sk and cond3) or (eth_ok and eth_sk and cond3)):
        verdict = "LEAD"
        promote = False
    else:
        verdict = "CLOSED"
        promote = False

    return {
        "study_id": "crypto-session-odds-v2",
        "prereg": "docs/PREREG_CRYPTO_SESSION_ODDS_V2_20261214.md",
        "unread_window": "2022-07-01..2023-05-31",
        "n_origins_requested": len(origs),
        "n_paths": n_paths,
        "verdict": verdict,
        "promote_to_live": promote,
        "conditions": {
            "btc_cond1_bands": btc_ok,
            "eth_cond1_bands": eth_ok,
            "btc_cond2_skill": btc_sk,
            "eth_cond2_skill": eth_sk,
            "pooled_cond3_rare_0_10": cond3,
        },
        "pooled_primary_rare_0_10": {"v2": rare_v2, "v1": rare_v1},
        "pooled_primary_reliability_v2": _reliability_10pt(primary_rows, "v2"),
        "pooled_primary_reliability_v1": _reliability_10pt(primary_rows, "v1"),
        "coins": per_coin,
    }


__all__ = [
    "FIT_DAYS_V2",
    "IntradayV2Fit",
    "PRIMARY_HORIZONS",
    "REPORTED_HORIZONS",
    "evaluate_coin",
    "fit_intraday_v2",
    "run_unread_study",
    "simulate_v2",
    "unread_origins",
]
