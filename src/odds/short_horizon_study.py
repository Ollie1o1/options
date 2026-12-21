"""Do the live ETF Odds hold at 1, 2 and 3 sessions? Registration: docs/PREREG_ODDS_SHORT_HORIZON_20261221.md.

Runs the live model unchanged on 16 ETFs whose sessions before 2016 were unread for move-size tests.

    python -m src.odds.short_horizon_study --run
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.odds import equity_model as em
from src.odds.equity_study import BANDS, complete, history_count, outcome, touched
from src.paths import repo_path

REGISTRATION = "docs/PREREG_ODDS_SHORT_HORIZON_20261221.md"
TICKERS: Tuple[str, ...] = (
    "DIA", "MDY", "XLB", "XLI", "XLP", "XLU", "XLY", "SLV", "IEF", "HYG", "LQD", "EFA", "KRE", "XOP", "USO", "UNG",
)
END_DATE = "2015-12-31"
HORIZONS: Tuple[int, ...] = (1, 2, 3)
TOUCH: Dict[int, Tuple[float, ...]] = {1: (0.01, 0.02, 0.04), 2: (0.015, 0.03, 0.06), 3: (0.02, 0.04, 0.08)}
MARGIN = {0.5: 0.03, 0.8: 0.03, 0.95: 0.02}
BUCKET_MARGIN, BUCKET_MIN = 0.05, 300
N_PATHS, N_BOOT, SEED, TOL_Z = 5_000, 10_000, 20261221, 2.5
Levels = List[Tuple[str, float]]


def levels(h: int) -> Levels:
    ks = TOUCH[h]
    return [(f"up{k * 100:g}", math.log(1 + k)) for k in ks] + [(f"down{k * 100:g}", math.log(1 - k)) for k in ks]


def origins(dates: Sequence[str], end_date: str = END_DATE) -> List[int]:
    """Each week's last session whose longest window still ends on or before `end_date`."""
    weeks: Dict[Tuple[int, int], int] = {}
    far = max(HORIZONS)
    for i, d in enumerate(dates):
        if i + far < len(dates) and dates[i + far] <= end_date:
            iso = dt.date.fromisoformat(d).isocalendar()
            weeks[(iso[0], iso[1])] = i
    return [weeks[k] for k in sorted(weeks)]


def ticker_rows(args: Tuple[str, str, str, int]) -> List[Dict[str, Any]]:
    """Every registered forecast and outcome for one ETF (a worker)."""
    ticker, db_path, end_date, n_paths = args
    df = em.load_history(ticker, db_path)
    df = df[df["date"] <= end_date].reset_index(drop=True)
    if df.empty:
        return []
    dates = df["date"].tolist()
    days = np.array([dt.date.fromisoformat(d).toordinal() for d in dates], dtype=np.int64)
    close, high, low = (df[c].to_numpy(dtype=float) for c in ("close", "high", "low"))
    far, rows = max(HORIZONS), []
    for i in origins(dates, end_date):
        if not complete(days, i, far):
            rows.append({"ticker": ticker, "date": dates[i], "skip": "missing_session"})
            continue
        fc = em.forecast(df, i, far, seed=em.seed_for(ticker, dates[i]) + far, n_paths=n_paths)
        if fc is None:
            rows.append({"ticker": ticker, "date": dates[i], "skip": "too_little_history"})
            continue
        row: Dict[str, Any] = {"ticker": ticker, "date": dates[i], "fallback": bool(fc.fit.fallback)}
        for h in HORIZONS:
            lv = levels(h)
            end = fc.paths.close[:, h - 1]
            hi, lo = fc.paths.high[:, :h].max(axis=1), fc.paths.low[:, :h].min(axis=1)
            row[str(h)] = {
                "bands": {c: (float(np.quantile(end, (1 - c) / 2)), float(np.quantile(end, 1 - (1 - c) / 2))) for c in BANDS},
                "touch": {n: float(np.mean(hi >= v)) if v >= 0 else float(np.mean(lo <= v)) for n, v in lv},
                "base": history_count(close, high, low, i, h, lv),
                "out": outcome(close, high, low, i, h),
            }
        rows.append(row)
    return rows


def _resample(date_ids: np.ndarray, cols: Sequence[np.ndarray], n_boot: int) -> List[np.ndarray]:
    """Sums of each column over whole dates drawn with replacement, in small batches to keep memory low."""
    d = int(date_ids.max()) + 1
    per = np.stack([np.bincount(date_ids, weights=c, minlength=d) for c in cols])
    rng = np.random.default_rng(SEED)
    parts = [per[:, rng.integers(0, d, size=(min(500, n_boot - s), d))].sum(axis=2) for s in range(0, n_boot, 500)]
    return list(np.concatenate(parts, axis=1))


def score(rows: Sequence[Mapping[str, Any]], h: int, *, n_boot: int = N_BOOT) -> Dict[str, Any]:
    use = [r for r in rows if "skip" not in r and r[str(h)]["base"] is not None]
    if not use:
        return {"n": 0, "pass": False}
    lv, cells = levels(h), [r[str(h)] for r in use]
    _, ids = np.unique([r["date"] for r in use], return_inverse=True)
    ones = np.ones(len(use))
    bands: Dict[str, Any] = {}
    for c in BANDS:
        inside = np.array([x["bands"][c][0] <= x["out"]["end"] <= x["bands"][c][1] for x in cells], dtype=float)
        s_in, s_n = _resample(ids, [inside, ones], n_boot)
        cov, se = float(inside.mean()), float(np.std(s_in / s_n))
        bands[f"{int(c * 100)}"] = {"held": cov, "se": se, "ok": abs(cov - c) <= MARGIN[c], "ok_2_5_se": abs(cov - c) <= TOL_Z * se}
    said = np.array([[x["touch"][n] for n, _ in lv] for x in cells])
    base = np.array([[x["base"]["touch"][n] for n, _ in lv] for x in cells])
    hit = np.array([[touched(x["out"], v) for _, v in lv] for x in cells], dtype=float)
    bs_m, bs_b = ((said - hit) ** 2).sum(axis=1), ((base - hit) ** 2).sum(axis=1)
    sm, sb = _resample(ids, [bs_m, bs_b], n_boot)
    lo, hi = (float(q) for q in np.quantile(1.0 - sm / sb, [0.025, 0.975]))
    buckets = []
    for k in range(10):
        m = (said >= k / 10) & ((said < (k + 1) / 10) if k < 9 else (said <= 1.0))
        if m.any():
            s, o, n = float(said[m].mean()), float(hit[m].mean()), int(m.sum())
            tested = 1 <= k <= 8 and n >= BUCKET_MIN
            buckets.append({"from": k * 10, "n": n, "said": s, "happened": o, "tested": tested,
                            "ok": (abs(s - o) <= BUCKET_MARGIN) if tested else None})
    checks = {"ranges": all(b["ok"] for b in bands.values()), "beats_counting": lo > 0.0,
              "touch_means_what_it_says": all(b["ok"] for b in buckets if b["tested"])}
    return {"n": len(use), "dates": int(ids.max()) + 1, "bands": bands,
            "touch_skill": {"skill": float(1 - bs_m.mean() / bs_b.mean()), "low": lo, "high": hi},
            "buckets": buckets, "checks": checks, "pass": all(checks.values())}


def run_study(*, tickers: Sequence[str] = TICKERS, db_path: Optional[str] = None, end_date: str = END_DATE,
              n_paths: int = N_PATHS, n_boot: int = N_BOOT, workers: int = 5) -> Dict[str, Any]:
    jobs = [(t, db_path or repo_path(em.DEFAULT_DB), end_date, n_paths) for t in tickers]
    rows: List[Dict[str, Any]] = []
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for got in ex.map(ticker_rows, jobs):
                rows.extend(got)
    else:
        for j in jobs:
            rows.extend(ticker_rows(j))
    out = {f"H{h}": score(rows, h, n_boot=n_boot) for h in HORIZONS}
    return {
        "registration": REGISTRATION, "tickers": sorted({r["ticker"] for r in rows}), "end_date": end_date,
        "first_origin": min((r["date"] for r in rows if "skip" not in r), default=None),
        "skipped": {k: sum(r.get("skip") == k for r in rows) for k in ("missing_session", "too_little_history")},
        "fallback_fits": sum(bool(r.get("fallback")) for r in rows), "horizons": out,
        "verdict": "PASS" if all(v["pass"] for v in out.values()) else "FAIL",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    if "--run" not in list(sys.argv[1:] if argv is None else argv):
        print(f"Pass --run to execute the registered study once ({REGISTRATION}).")
        return 0
    print(json.dumps(run_study(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
