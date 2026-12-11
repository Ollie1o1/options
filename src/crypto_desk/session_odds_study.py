"""Registered estimator: do the session odds (4 hours to 7 days) come true, and beat counting the last 30 days?

Pre-registration: docs/PREREG_CRYPTO_SESSION_ODDS_20261210.md. Move size and touches only; never direction.
Origins whose outcomes or fit windows touch the intraday levels study's sealed holdout (2022-07-01..2023-05-31) are
never evaluated, printed or fitted.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import intraday_odds as io

HOUR = 3_600_000
DAY = 86_400_000
HORIZONS: Tuple[int, ...] = (4, 12, 24, 48, 72, 168)
RULE_HORIZONS: Tuple[int, ...] = (24, 72)
TOUCH_K: Dict[int, Tuple[float, ...]] = {
    4: (0.005, 0.01, 0.02), 12: (0.01, 0.02, 0.03), 24: (0.01, 0.02, 0.04),
    48: (0.02, 0.04, 0.06), 72: (0.02, 0.04, 0.08), 168: (0.03, 0.06, 0.12),
}
BANDS: Tuple[Tuple[str, float, float], ...] = (("0.5", 0.25, 0.75), ("0.8", 0.10, 0.90), ("0.95", 0.025, 0.975))
FIRST_PASSAGE: Dict[int, Tuple[Tuple[float, float], ...]] = {   # (stop, target) as fractions of P0
    24: ((0.01, 0.03), (0.02, 0.02), (0.03, 0.01)),
    72: ((0.02, 0.06), (0.04, 0.04), (0.06, 0.02)),
}
FIT_DAYS = 30
N_PATHS = 8_000
TOL_Z = 2.5
N_BOOT = 10_000
BOOT_SEED = 20261210
PRIMARY: Tuple[str, ...] = ("BTC", "ETH")


def _ms(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


DAY0 = _ms("2020-11-01")
PERIODS: Tuple[Tuple[int, int], ...] = ((_ms("2020-11-01"), _ms("2022-06-23")), (_ms("2023-07-01"), _ms("2026-11-23")))
SEALED: Tuple[int, int] = (_ms("2022-07-01"), _ms("2023-06-01"))

Event = Tuple[int, float, str]                      # (horizon, k, "up"|"down")


def events(horizons: Sequence[int] = HORIZONS) -> List[Event]:
    return [(h, k, s) for h in horizons for k in TOUCH_K[h] for s in ("up", "down")]


def origins() -> List[int]:
    """One origin a day at UTC hour (5 d) mod 24, d counted from 2020-11-01, outside the sealed window."""
    out: List[int] = []
    for lo, hi in PERIODS:
        day = lo
        while day <= hi:
            d = (day - DAY0) // DAY
            t = day + int((5 * d) % 24) * HOUR
            if t + 168 * HOUR <= SEALED[0] or t - FIT_DAYS * DAY >= SEALED[1]:
                out.append(t)
            day += DAY
    return out


def _window(hourly: pd.DataFrame, lo: int, hi: int) -> pd.DataFrame:
    t = hourly["open_time_ms"]
    return hourly[(t >= lo) & (t < hi)].sort_values("open_time_ms").reset_index(drop=True)


def forecast(hourly: pd.DataFrame, origin_ms: int, coin: str, *, n_paths: int = N_PATHS) -> Optional[Dict[str, Any]]:
    """The model's bands, touch chances and target-first chances at the origin, fitted on the 30 days before it."""
    fit_df = _window(hourly, origin_ms - FIT_DAYS * DAY, origin_ms)
    fit = io.fit_intraday(fit_df, origin_ms)
    if fit is None:
        return None
    seed = io.seed_for(coin, origin_ms)
    # Paths start at the origin hour: simulating from 1 ms before it gives step 0 the origin hour's seasonality.
    paths = io.simulate(fit, now_ms=origin_ms - 1, horizon_hours=max(HORIZONS), n_paths=n_paths, seed=seed)
    cum_hi = np.maximum.accumulate(paths.high, axis=1)
    cum_lo = np.minimum.accumulate(paths.low, axis=1)
    bands: Dict[int, Dict[str, Tuple[float, float]]] = {}
    touch: Dict[Event, float] = {}
    for h in HORIZONS:
        end = paths.close[:, h - 1]
        bands[h] = {name: (float(np.quantile(end, q_lo)), float(np.quantile(end, q_hi))) for name, q_lo, q_hi in BANDS}
        for k in TOUCH_K[h]:
            touch[(h, k, "up")] = float(np.mean(cum_hi[:, h - 1] >= math.log1p(k)))
            touch[(h, k, "down")] = float(np.mean(cum_lo[:, h - 1] <= math.log1p(-k)))
    fp: Dict[Tuple[int, float, float, str], float] = {}
    for h, pairs in FIRST_PASSAGE.items():
        for stop, target in pairs:
            p_up, _, _ = io.first_touch(paths, math.log1p(target), math.log1p(-stop), hours=h, seed=seed)
            fp[(h, stop, target, "long")] = p_up
            _, p_dn, _ = io.first_touch(paths, math.log1p(stop), math.log1p(-target), hours=h, seed=seed)
            fp[(h, stop, target, "short")] = p_dn
    return {"bands": bands, "touch": touch, "fp": fp, "seed": seed}


def _first_passage(hi: np.ndarray, lo: np.ndarray, up: float, down: float) -> Optional[float]:
    """1 if up is reached first, 0 if down first, 0.5 if both in the same hour, None if neither."""
    hit_up = hi >= up
    hit_dn = lo <= down
    i_up = int(np.argmax(hit_up)) if hit_up.any() else None
    i_dn = int(np.argmax(hit_dn)) if hit_dn.any() else None
    if i_up is None and i_dn is None:
        return None
    if i_dn is None or (i_up is not None and i_up < i_dn):
        return 1.0
    if i_up is None or i_dn < i_up:
        return 0.0
    return 0.5


def outcome(hourly: pd.DataFrame, origin_ms: int) -> Dict[int, Optional[Dict[str, Any]]]:
    """What happened after the origin, per horizon; None when any hour of it (or P0's hour) is missing."""
    prev = hourly[hourly["open_time_ms"] == origin_ms - HOUR]
    out: Dict[int, Optional[Dict[str, Any]]] = {h: None for h in HORIZONS}
    if prev.empty:
        return out
    p0 = float(prev["close"].iloc[-1])
    after = _window(hourly, origin_ms, origin_ms + max(HORIZONS) * HOUR)
    t = after["open_time_ms"].to_numpy(dtype=np.int64)
    expected: np.ndarray = origin_ms + np.arange(len(t), dtype=np.int64) * HOUR
    n_ok = len(t) if np.array_equal(t, expected) else int(np.argmax(t != expected))
    hi = np.log(after["high"].to_numpy(dtype=float) / p0)
    lo = np.log(after["low"].to_numpy(dtype=float) / p0)
    cl = np.log(after["close"].to_numpy(dtype=float) / p0)
    for h in HORIZONS:
        if n_ok < h:
            continue
        rec: Dict[str, Any] = {"end": float(cl[h - 1]), "hi": float(hi[:h].max()), "lo": float(lo[:h].min())}
        if h in FIRST_PASSAGE:
            fp: Dict[Tuple[float, float, str], Optional[float]] = {}
            for stop, target in FIRST_PASSAGE[h]:
                fp[(stop, target, "long")] = _first_passage(hi[:h], lo[:h], math.log1p(target), math.log1p(-stop))
                r = _first_passage(hi[:h], lo[:h], math.log1p(stop), math.log1p(-target))
                fp[(stop, target, "short")] = None if r is None else 1.0 - r
            rec["fp"] = fp
        out[h] = rec
    return out


def baseline(hourly: pd.DataFrame, origin_ms: int) -> Dict[str, Any]:
    """B0: counted over every H-hour window of the 30 days before the origin (reference = the close before it)."""
    w = _window(hourly, origin_ms - FIT_DAYS * DAY, origin_ms)
    t = w["open_time_ms"].to_numpy(dtype=np.int64)
    hi = w["high"].to_numpy(dtype=float)
    lo = w["low"].to_numpy(dtype=float)
    cl = w["close"].to_numpy(dtype=float)
    touch: Dict[Event, float] = {}
    bands: Dict[int, Dict[str, Tuple[float, float]]] = {}
    for h in HORIZONS:
        if len(t) <= h:
            continue
        hmax = pd.Series(hi).rolling(h).max().to_numpy()
        lmin = pd.Series(lo).rolling(h).min().to_numpy()
        j = np.arange(h, len(t))                       # window = bars j-h+1..j, reference close at j-h
        ok = (t[j] - t[j - h]) == h * HOUR
        j = j[ok]
        if len(j) == 0:
            continue
        ref = cl[j - h]
        up = np.log(hmax[j] / ref)
        dn = np.log(lmin[j] / ref)
        ret = np.log(cl[j] / ref)
        for k in TOUCH_K[h]:
            touch[(h, k, "up")] = float(np.mean(up >= math.log1p(k)))
            touch[(h, k, "down")] = float(np.mean(dn <= math.log1p(-k)))
        bands[h] = {name: (float(np.quantile(ret, q_lo)), float(np.quantile(ret, q_hi))) for name, q_lo, q_hi in BANDS}
    return {"touch": touch, "bands": bands}


def tolerance(nominal: float, n: int, horizon: int) -> float:
    n_eff = max(1.0, n * min(1.0, 24.0 / horizon))
    return TOL_Z * math.sqrt(nominal * (1.0 - nominal) / n_eff)


def _week(t: int) -> int:
    return (t // DAY + 3) // 7                         # Monday-based UTC week number


def _skill(bs_m: np.ndarray, bs_b: np.ndarray, weeks: np.ndarray) -> Dict[str, float]:
    if len(bs_m) == 0 or bs_b.sum() <= 0:
        return {"skill": float("nan"), "low": float("nan"), "high": float("nan"), "n": int(len(bs_m))}
    point = 1.0 - float(bs_m.sum()) / float(bs_b.sum())
    uw, inv = np.unique(weeks, return_inverse=True)
    sm = np.bincount(inv, weights=bs_m)
    sb = np.bincount(inv, weights=bs_b)
    idx = np.random.default_rng(BOOT_SEED).integers(0, len(uw), size=(N_BOOT, len(uw)))
    boot = 1.0 - sm[idx].sum(axis=1) / sb[idx].sum(axis=1)
    return {"skill": point, "low": float(np.quantile(boot, 0.025)), "high": float(np.quantile(boot, 0.975)),
            "n": int(len(bs_m)), "weeks": int(len(uw))}


def reading(coin_res: Mapping[str, Any]) -> str:
    cov_ok = all(coin_res["horizons"][str(h)]["coverage"][b]["ok"] for h in RULE_HORIZONS for b in ("0.5", "0.8", "0.95"))
    low = coin_res["rule_skill"]["low"]
    return "PASS" if cov_ok and low is not None and math.isfinite(low) and low > 0 else "FAIL"


def _coin(hourly: pd.DataFrame, coin: str, origin_list: Sequence[int], n_paths: int,
          progress: Optional[Callable[[str], None]]) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    rows: List[Dict[str, Any]] = []
    skipped = {"no_fit": 0, "no_outcome": 0}
    hourly = hourly.sort_values("open_time_ms").reset_index(drop=True)
    for i, origin in enumerate(origin_list):
        f = forecast(hourly, origin, coin, n_paths=n_paths)
        if f is None:
            skipped["no_fit"] += 1
            continue
        o = outcome(hourly, origin)
        if all(v is None for v in o.values()):
            skipped["no_outcome"] += 1
            continue
        rows.append({"t": origin, "f": f, "b": baseline(hourly, origin), "o": o})
        if progress and (i + 1) % 250 == 0:
            progress(f"{coin}: {i + 1}/{len(origin_list)} origins")

    horizons: Dict[str, Any] = {}
    for h in HORIZONS:
        hr = [r for r in rows if r["o"][h] is not None]
        n = len(hr)
        cov: Dict[str, Any] = {}
        for name, _, _ in BANDS:
            nominal = float(name)
            inside = [r["f"]["bands"][h][name][0] <= r["o"][h]["end"] <= r["f"]["bands"][h][name][1] for r in hr]
            below = [r["o"][h]["end"] < r["f"]["bands"][h][name][0] for r in hr]
            c = float(np.mean(inside)) if n else float("nan")
            tol = tolerance(nominal, n, h)
            cov[name] = {"nominal": nominal, "coverage": c, "tolerance": tol,
                         "below": float(np.mean(below)) if n else float("nan"),
                         "ok": bool(n and abs(c - nominal) <= tol)}
        ev = events((h,))
        hb = [r for r in hr if all(e in r["b"]["touch"] for e in ev)]
        bs_m = np.array([sum((r["f"]["touch"][e] - _touched(r["o"][h], e)) ** 2 for e in ev) for r in hb])
        bs_b = np.array([sum((r["b"]["touch"][e] - _touched(r["o"][h], e)) ** 2 for e in ev) for r in hb])
        horizons[str(h)] = {"n": n, "coverage": cov,
                            "skill": _skill(bs_m, bs_b, np.array([_week(r["t"]) for r in hb], dtype=np.int64))}

    rule_ev = events(RULE_HORIZONS)
    rr = [r for r in rows if all(r["o"][h] is not None for h in RULE_HORIZONS) and all(e in r["b"]["touch"]
                                                                                       for e in rule_ev)]
    bs_m = np.array([sum((r["f"]["touch"][e] - _touched(r["o"][e[0]], e)) ** 2 for e in rule_ev) for r in rr])
    bs_b = np.array([sum((r["b"]["touch"][e] - _touched(r["o"][e[0]], e)) ** 2 for e in rule_ev) for r in rr])
    res: Dict[str, Any] = {
        "n_origins": len(rows),
        "skipped": skipped,
        "horizons": horizons,
        "rule_skill": _skill(bs_m, bs_b, np.array([_week(r["t"]) for r in rr], dtype=np.int64)),
        "first_passage": _fp_table(rows),
        "sessions_80_24h": _sessions(rows),
    }
    res["reading"] = reading(res)
    return res, rows


def _touched(o: Mapping[str, Any], e: Event) -> float:
    _, k, side = e
    return float(o["hi"] >= math.log1p(k)) if side == "up" else float(o["lo"] <= math.log1p(-k))


def _fp_table(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for h, pairs in FIRST_PASSAGE.items():
        for stop, target in pairs:
            for side in ("long", "short"):
                m, g, y = [], [], []
                for r in rows:
                    o = r["o"][h]
                    if o is None:
                        continue
                    res = o["fp"][(stop, target, side)]
                    if res is None:
                        continue
                    m.append(r["f"]["fp"][(h, stop, target, side)])
                    g.append(stop / (stop + target))
                    y.append(res)
                if not y:
                    continue
                ma, ga, ya = np.array(m), np.array(g), np.array(y)
                out.append({"hours": h, "stop": stop, "target": target, "side": side, "n_decided": len(y),
                            "happened": float(ya.mean()), "geometry": float(ga.mean()),
                            "model_p_target_first": float(ma.mean()),
                            "brier_model": float(np.mean((ma - ya) ** 2)), "brier_geometry": float(np.mean((ga - ya) ** 2))})
    return out


def _sessions(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for name, hours in io.SESSIONS:
        sel = [r for r in rows if r["o"][24] is not None and (r["t"] // HOUR) % 24 in hours]
        if not sel:
            continue
        inside = [r["f"]["bands"][24]["0.8"][0] <= r["o"][24]["end"] <= r["f"]["bands"][24]["0.8"][1] for r in sel]
        out.append({"session": name, "n": len(sel), "coverage_80_24h": float(np.mean(inside))})
    return out


def _reliability(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    p: List[float] = []
    y: List[float] = []
    for r in rows:
        for e in events():
            o = r["o"][e[0]]
            if o is None:
                continue
            p.append(r["f"]["touch"][e])
            y.append(_touched(o, e))
    pa, ya = np.array(p), np.array(y)
    out: List[Dict[str, Any]] = []
    for b in range(10):
        m = (pa >= b / 10) & ((pa < (b + 1) / 10) if b < 9 else (pa <= 1.0))
        if m.any():
            out.append({"bucket": f"{b * 10}-{(b + 1) * 10}%", "n": int(m.sum()), "model": float(pa[m].mean()),
                        "happened": float(ya[m].mean())})
    return out


def evaluate(
    hourly_by_coin: Mapping[str, pd.DataFrame],
    *,
    origin_list: Optional[Sequence[int]] = None,
    n_paths: int = N_PATHS,
    progress: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Run the registered check. Coins in PRIMARY decide the reading; the rest are reported."""
    olist = list(origin_list) if origin_list is not None else origins()
    coins: Dict[str, Any] = {}
    primary_rows: List[Dict[str, Any]] = []
    for coin, hourly in hourly_by_coin.items():
        res, rows = _coin(hourly, coin, olist, n_paths, progress)
        coins[coin] = res
        if coin in PRIMARY:
            primary_rows.extend(rows)
    primary = {c: coins[c]["reading"] for c in PRIMARY if c in coins}
    overall = "VALIDATED" if primary and len(primary) == len(PRIMARY) and all(v == "PASS" for v in primary.values()) \
        else "FAILED"
    return {"coins": coins, "primary": primary, "reading": overall, "reliability_primary": _reliability(primary_rows),
            "n_origins_registered": len(olist)}
