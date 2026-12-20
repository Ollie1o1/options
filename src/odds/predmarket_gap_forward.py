"""Forward study: Prediction-Market vs Options-Implied Macro Volatility Gap.

Registration: docs/PREREG_PREDMARKET_OPTIONS_GAP_20261220.md.

Two strictly separated halves:
- `record`: daily weekday capture reading `data/predmarkets.db::pm_quotes` and
  `data/equity_ohlcv.db` (plus optional `data/chain_archive.db`) strictly up to `asof`,
  appending one observation per target ETF (`SPY`, `TLT`) to
  `data/predmarket_gap_forward.jsonl`. Never reads future prices.
- `counts`: counts-only progress summary (zero outcomes/returns).
- `read`: locked until `2027-05-15` unless `interim=True` (called only by
  `src/interim_reads.py` under `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`).
  Scores 5-session 80%-band breach rate difference `ΔBreach80 = P(breach | gap_flagged) -
  P(breach | unflagged)` with date-clustered bootstrap 95% CIs.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.capture_heartbeats import now_utc, write_heartbeat
from src.odds.pop_forward import ReadLocked, is_session
from src.paths import repo_path

STUDY_ID = "predmarket-options-gap-forward"
REGISTRATION = "docs/PREREG_PREDMARKET_OPTIONS_GAP_20261220.md"
READ_DATE = dt.date(2027, 5, 15)
FIRST_DATE = dt.date(2026, 12, 20)
PREDMARKETS_DB = "data/predmarkets.db"
OHLCV_DB = "data/equity_ohlcv.db"
CHAIN_DB = "data/chain_archive.db"
LOG = "data/predmarket_gap_forward.jsonl"

MACRO_SERIES: Tuple[str, ...] = (
    "KXFEDDECISION",
    "KXCPI",
    "KXECONSTATCPIYOY",
    "KXRECSSNBER",
)
TARGET_ETFS: Tuple[str, ...] = ("SPY", "TLT")
MIN_OPEN_INTEREST = 50.0
ENTROPY_THRESHOLD = 0.75
SHIFT_5D_THRESHOLD = 0.10
VRP_COMPLACENT_MAX = 1.10
HORIZON_SESSIONS = 5
MIN_WEEKS = 12
MIN_ARM_OBS = 15
PASS_EFFECT = 0.05
N_BOOT = 10_000
BOOT_SEED = 20261220


def binary_entropy(p: float) -> float:
    """Binary Shannon entropy in bits on [0, 1]."""
    if p <= 0.0 or p >= 1.0 or not math.isfinite(p):
        return 0.0
    return float(-(p * math.log2(p) + (1.0 - p) * math.log2(1.0 - p)))


def _pm_mid(yes_bid: Any, yes_ask: Any, last: Any) -> Optional[float]:
    vals: List[float] = []
    for raw in (yes_bid, yes_ask):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0.0:
            vals.append(v / 100.0 if v > 1.0 else v)
    if len(vals) == 2:
        p = 0.5 * (vals[0] + vals[1])
    elif len(vals) == 1:
        p = vals[0]
    else:
        try:
            v = float(last)
            p = (v / 100.0 if v > 1.0 else v) if math.isfinite(v) and v > 0.0 else -1.0
        except (TypeError, ValueError):
            return None
    return p if 0.02 <= p <= 0.98 else None


def compute_macro_pm_state(
    asof: dt.date,
    *,
    pm_db: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute prediction-market macro uncertainty and 5-day shift strictly up to `asof`."""
    path = Path(pm_db or repo_path(PREDMARKETS_DB))
    if not path.is_file():
        return {
            "available": False,
            "active_series": 0,
            "mean_entropy": None,
            "max_shift_5d": None,
            "pm_shock_flag": False,
        }
    asof_s = asof.isoformat()
    lookback_s = (asof - dt.timedelta(days=5)).isoformat()
    placeholders = ",".join("?" for _ in MACRO_SERIES)

    entropies: List[float] = []
    shifts: List[float] = []
    details: Dict[str, Dict[str, Any]] = {}

    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            latest_day_row = con.execute(
                f"SELECT MAX(substr(archived_at, 1, 10)) FROM pm_quotes "
                f"WHERE series IN ({placeholders}) AND substr(archived_at, 1, 10) <= ?",
                (*MACRO_SERIES, asof_s),
            ).fetchone()
            snap_day = str(latest_day_row[0]) if latest_day_row and latest_day_row[0] else None
            if not snap_day:
                return {
                    "available": False,
                    "active_series": 0,
                    "mean_entropy": None,
                    "max_shift_5d": None,
                    "pm_shock_flag": False,
                }
            # Prior snapshot >= 5 calendar days before snap_day
            prior_day_row = con.execute(
                f"SELECT MAX(substr(archived_at, 1, 10)) FROM pm_quotes "
                f"WHERE series IN ({placeholders}) AND substr(archived_at, 1, 10) <= ?",
                (*MACRO_SERIES, lookback_s),
            ).fetchone()
            prior_day = str(prior_day_row[0]) if prior_day_row and prior_day_row[0] else None

            for series in MACRO_SERIES:
                rows = con.execute(
                    "SELECT ticker, yes_bid, yes_ask, last, open_interest, close_time "
                    "FROM pm_quotes WHERE series = ? AND substr(archived_at, 1, 10) = ? "
                    "ORDER BY close_time ASC, open_interest DESC",
                    (series, snap_day),
                ).fetchall()
                chosen: Optional[Tuple[str, float, float]] = None
                for ticker, yb, ya, last, oi, close_time in rows:
                    if close_time and str(close_time)[:10] <= asof_s:
                        continue
                    oi_f = float(oi) if oi is not None else 0.0
                    if oi_f < MIN_OPEN_INTEREST:
                        continue
                    p = _pm_mid(yb, ya, last)
                    if p is not None:
                        chosen = (str(ticker), p, oi_f)
                        break
                if chosen is None:
                    continue
                ticker_s, p_now, oi_f = chosen
                ent = binary_entropy(p_now)
                entropies.append(ent)
                shift_5d: Optional[float] = None
                if prior_day:
                    prow = con.execute(
                        "SELECT yes_bid, yes_ask, last FROM pm_quotes "
                        "WHERE ticker = ? AND substr(archived_at, 1, 10) = ? LIMIT 1",
                        (ticker_s, prior_day),
                    ).fetchone()
                    if prow:
                        p_prev = _pm_mid(prow[0], prow[1], prow[2])
                        if p_prev is not None:
                            shift_5d = abs(p_now - p_prev)
                            shifts.append(shift_5d)
                details[series] = {
                    "ticker": ticker_s,
                    "prob": round(p_now, 4),
                    "entropy": round(ent, 4),
                    "shift_5d": round(shift_5d, 4) if shift_5d is not None else None,
                    "open_interest": oi_f,
                }
        except sqlite3.OperationalError:
            return {
                "available": False,
                "active_series": 0,
                "mean_entropy": None,
                "max_shift_5d": None,
                "pm_shock_flag": False,
            }

    mean_ent = float(np.mean(entropies)) if entropies else None
    max_shift = float(max(shifts)) if shifts else None
    shock = bool(
        (mean_ent is not None and mean_ent >= ENTROPY_THRESHOLD)
        or (max_shift is not None and max_shift >= SHIFT_5D_THRESHOLD)
    )
    return {
        "available": bool(entropies),
        "snap_day": snap_day,
        "prior_day": prior_day,
        "active_series": len(entropies),
        "mean_entropy": round(mean_ent, 4) if mean_ent is not None else None,
        "max_shift_5d": round(max_shift, 4) if max_shift is not None else None,
        "pm_shock_flag": shock,
        "series": details,
    }


def _load_close_series(
    ticker: str,
    *,
    ohlcv_db: Optional[str] = None,
    up_to: Optional[str] = None,
) -> Tuple[List[str], np.ndarray]:
    path = Path(ohlcv_db or repo_path(OHLCV_DB))
    if not path.is_file():
        return [], np.asarray([], dtype=float)
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            if up_to:
                rows = con.execute(
                    "SELECT date, close FROM ohlcv WHERE ticker = ? AND date <= ? ORDER BY date ASC",
                    (ticker.upper(), up_to),
                ).fetchall()
            else:
                rows = con.execute(
                    "SELECT date, close FROM ohlcv WHERE ticker = ? ORDER BY date ASC",
                    (ticker.upper(),),
                ).fetchall()
        except sqlite3.OperationalError:
            return [], np.asarray([], dtype=float)
    dates = [str(r[0]) for r in rows if r[1] is not None and float(r[1]) > 0]
    closes = np.asarray([float(r[1]) for r in rows if r[1] is not None and float(r[1]) > 0], dtype=float)
    return dates, closes


def _latest_atm_iv(ticker: str, asof: dt.date, *, chain_db: Optional[str] = None) -> Optional[float]:
    """Read latest front-month ATM IV strictly on or before `asof` from chain_archive.db if available."""
    path = Path(chain_db or repo_path(CHAIN_DB))
    if not path.is_file():
        return None
    asof_s = asof.isoformat()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            row = con.execute(
                "SELECT AVG(iv) FROM chain_snapshots "
                "WHERE upper(ticker) = ? AND substr(archived_at, 1, 10) = ("
                "  SELECT MAX(substr(archived_at, 1, 10)) FROM chain_snapshots "
                "  WHERE upper(ticker) = ? AND substr(archived_at, 1, 10) <= ?"
                ") AND iv > 0.02 AND iv < 3.0 AND ABS(ABS(delta) - 0.50) <= 0.12",
                (ticker.upper(), ticker.upper(), asof_s),
            ).fetchone()
            if row and row[0] is not None:
                return float(row[0])
        except sqlite3.OperationalError:
            return None
    return None


def compute_etf_complacency(
    ticker: str,
    asof: dt.date,
    *,
    ohlcv_db: Optional[str] = None,
    chain_db: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    """Compute baseline 5-session 80% move band and options complacency strictly up to `asof`."""
    dates, closes = _load_close_series(ticker, ohlcv_db=ohlcv_db, up_to=asof.isoformat())
    if len(closes) < 150:
        return None
    rets = np.diff(closes) / closes[:-1]
    rv20_series: List[float] = []
    for idx in range(20, len(rets) + 1):
        seg = rets[idx - 20 : idx]
        rv20_series.append(float(np.std(seg, ddof=1) * math.sqrt(252.0)))
    rv20 = rv20_series[-1]
    med_rv126 = float(np.median(rv20_series[-126:]))
    atm_iv = _latest_atm_iv(ticker, asof, chain_db=chain_db)
    vrp_ratio = (atm_iv / rv20) if (atm_iv is not None and rv20 > 1e-6) else None

    # 80% two-sided normal band over 5 trading sessions (z_90 = 1.28155)
    sigma_5d = rv20 * math.sqrt(HORIZON_SESSIONS / 252.0)
    band80_pct = 1.2815515655 * sigma_5d

    complacent = bool(
        (vrp_ratio is not None and vrp_ratio <= VRP_COMPLACENT_MAX)
        or (rv20 <= med_rv126)
    )
    return {
        "ticker": ticker.upper(),
        "price_date": dates[-1],
        "spot": round(float(closes[-1]), 4),
        "rv20": round(rv20, 4),
        "rv20_median_126": round(med_rv126, 4),
        "atm_iv": round(atm_iv, 4) if atm_iv is not None else None,
        "vrp_ratio": round(vrp_ratio, 4) if vrp_ratio is not None else None,
        "band80_pct": round(band80_pct, 5),
        "options_complacent_flag": complacent,
    }


def _load_log(path: Optional[str] = None) -> List[Dict[str, Any]]:
    p = Path(path or repo_path(LOG))
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            out.append(row)
    return out


def record(
    asof: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    pm_db: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    chain_db: Optional[str] = None,
    heartbeat: bool = True,
) -> Dict[str, Any]:
    """Append today's zero-lookahead macro prediction-market gap observations for SPY & TLT."""
    day = asof or dt.date.today()
    out_path = Path(log_path or repo_path(LOG))
    existing = _load_log(str(out_path))
    seen = {(str(r.get("date")), str(r.get("ticker"))) for r in existing}

    pm = compute_macro_pm_state(day, pm_db=pm_db)
    added = 0
    if is_session(day) and pm.get("available"):
        out_path.parent.mkdir(parents=True, exist_ok=True)
        stamp = now_utc()
        with out_path.open("a", encoding="utf-8") as fh:
            for tk in TARGET_ETFS:
                if (day.isoformat(), tk) in seen:
                    continue
                etf = compute_etf_complacency(tk, day, ohlcv_db=ohlcv_db, chain_db=chain_db)
                if etf is None:
                    continue
                row = {
                    "ts_utc": stamp,
                    "date": day.isoformat(),
                    "ticker": tk,
                    "price_date": etf["price_date"],
                    "spot": etf["spot"],
                    "rv20": etf["rv20"],
                    "rv20_median_126": etf["rv20_median_126"],
                    "atm_iv": etf["atm_iv"],
                    "vrp_ratio": etf["vrp_ratio"],
                    "band80_pct": etf["band80_pct"],
                    "pm_snap_day": pm.get("snap_day"),
                    "pm_active_series": pm.get("active_series"),
                    "pm_mean_entropy": pm.get("mean_entropy"),
                    "pm_max_shift_5d": pm.get("max_shift_5d"),
                    "pm_shock_flag": bool(pm.get("pm_shock_flag")),
                    "options_complacent_flag": bool(etf["options_complacent_flag"]),
                    "gap_flagged": bool(pm.get("pm_shock_flag") and etf["options_complacent_flag"]),
                }
                fh.write(json.dumps(row, sort_keys=True) + "\n")
                added += 1

    if heartbeat:
        write_heartbeat(
            STUDY_ID,
            {
                "last_run_utc": now_utc(),
                "signal_date": day.isoformat(),
                "scanned": len(TARGET_ETFS),
                "universe": len(TARGET_ETFS),
                "logged": added,
                "complete": bool(pm.get("available")),
                "source": "predmarket_gap_forward",
            },
        )
    return {"date": day.isoformat(), "added": added, "pm_available": bool(pm.get("available"))}


def counts(*, log_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts-only progress summary (strictly zero outcomes/returns)."""
    rows = _load_log(log_path)
    dates = sorted({str(r.get("date")) for r in rows if r.get("date")})
    weeks = sorted({dt.date.fromisoformat(d).isocalendar()[:2] for d in dates if len(d) == 10})
    flagged = sum(1 for r in rows if r.get("gap_flagged"))
    unflagged = len(rows) - flagged
    return {
        "study_id": STUDY_ID,
        "read_date": READ_DATE.isoformat(),
        "total_rows": len(rows),
        "distinct_dates": len(dates),
        "distinct_weeks": len(weeks),
        "weeks_needed": MIN_WEEKS,
        "flagged_rows": flagged,
        "unflagged_rows": unflagged,
        "latest_date": dates[-1] if dates else None,
    }


def _date_clustered_diff_ci(
    pairs: Sequence[Tuple[str, bool, float]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Tuple[float, Tuple[float, float]]:
    """Date-clustered bootstrap CI for P(breach | flagged) - P(breach | unflagged)."""
    by_date: Dict[str, List[Tuple[bool, float]]] = {}
    for d, flg, breach in pairs:
        by_date.setdefault(d, []).append((flg, breach))
    date_keys = sorted(by_date)
    f_all = [b for _, flg, b in pairs if flg]
    u_all = [b for _, flg, b in pairs if not flg]
    point = float(np.mean(f_all) - np.mean(u_all))

    rng = np.random.default_rng(seed)
    n_d = len(date_keys)
    # Pre-aggregate per-date (f_sum, f_cnt, u_sum, u_cnt)
    f_sum = np.array([sum(b for flg, b in by_date[d] if flg) for d in date_keys], dtype=float)
    f_cnt = np.array([sum(1 for flg, _ in by_date[d] if flg) for d in date_keys], dtype=float)
    u_sum = np.array([sum(b for flg, b in by_date[d] if not flg) for d in date_keys], dtype=float)
    u_cnt = np.array([sum(1 for flg, _ in by_date[d] if not flg) for d in date_keys], dtype=float)

    idx = rng.integers(0, n_d, size=(n_boot, n_d))
    fs = f_sum[idx].sum(axis=1)
    fc = f_cnt[idx].sum(axis=1)
    us = u_sum[idx].sum(axis=1)
    uc = u_cnt[idx].sum(axis=1)
    valid = (fc > 0) & (uc > 0)
    diffs = (fs[valid] / fc[valid]) - (us[valid] / uc[valid])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    return point, (float(lo), float(hi))


def read(
    today: Optional[dt.date] = None,
    *,
    log_path: Optional[str] = None,
    ohlcv_db: Optional[str] = None,
    interim: bool = False,
) -> Dict[str, Any]:
    """Registered estimator. Refuses before `READ_DATE` unless `interim=True`."""
    day = today or dt.date.today()
    if not interim and day < READ_DATE:
        raise ReadLocked(
            f"{STUDY_ID} is locked until {READ_DATE.isoformat()} (today={day.isoformat()}). "
            "Use `counts()` for counts-only progress."
        )
    rows = _load_log(log_path)
    price_maps: Dict[str, Tuple[List[str], np.ndarray, Dict[str, int]]] = {}
    for tk in TARGET_ETFS:
        ds, cs = _load_close_series(tk, ohlcv_db=ohlcv_db)
        price_maps[tk] = (ds, cs, {d: i for i, d in enumerate(ds)})

    resolved: List[Tuple[str, bool, float]] = []
    weeks_set: set[Tuple[int, int]] = set()
    for r in rows:
        d = str(r.get("date") or "")
        tk = str(r.get("ticker") or "").upper()
        band = r.get("band80_pct")
        if not d or tk not in price_maps or band is None:
            continue
        ds, cs, idx_map = price_maps[tk]
        pos = idx_map.get(str(r.get("price_date") or d))
        if pos is None or pos + HORIZON_SESSIONS >= len(cs):
            continue
        if ds[pos + HORIZON_SESSIONS] > day.isoformat():
            continue
        ret_5d = abs(float(cs[pos + HORIZON_SESSIONS] / cs[pos] - 1.0))
        breach = 1.0 if ret_5d > float(band) else 0.0
        resolved.append((d, bool(r.get("gap_flagged")), breach))
        weeks_set.add(dt.date.fromisoformat(d).isocalendar()[:2])

    n_flagged = sum(1 for _, flg, _ in resolved if flg)
    n_unflagged = len(resolved) - n_flagged
    n_weeks = len(weeks_set)
    cnts = {
        "resolved": len(resolved),
        "weeks": n_weeks,
        "weeks_needed": MIN_WEEKS,
        "flagged": n_flagged,
        "unflagged": n_unflagged,
        "arm_min": MIN_ARM_OBS,
    }
    if n_weeks < MIN_WEEKS or n_flagged < MIN_ARM_OBS or n_unflagged < MIN_ARM_OBS:
        return {"study_id": STUDY_ID, "verdict": "WAITING_SAMPLE", "counts": cnts}

    diff, (lo, hi) = _date_clustered_diff_ci(resolved)
    breach_flagged = float(np.mean([b for _, flg, b in resolved if flg]))
    breach_unflagged = float(np.mean([b for _, flg, b in resolved if not flg]))
    passed = bool(diff >= PASS_EFFECT and lo > 0.0)
    return {
        "study_id": STUDY_ID,
        "verdict": "PASS" if passed else "FAIL",
        "counts": cnts,
        "breach80_flagged": round(breach_flagged, 4),
        "breach80_unflagged": round(breach_unflagged, 4),
        "delta_breach80": round(diff, 4),
        "ci_95": [round(lo, 4), round(hi, 4)],
        "pass_effect_bar": PASS_EFFECT,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    cmd = args[0] if args else "status"
    if cmd == "record":
        out = record()
        print(json.dumps(out, indent=2))
        return 0
    if cmd in ("status", "counts", "--counts"):
        out = counts()
        print(json.dumps(out, indent=2))
        return 0
    if cmd in ("read", "--read"):
        out = read()
        print(json.dumps(out, indent=2))
        return 0
    print(f"Usage: python -m src.odds.predmarket_gap_forward [record|status|read]", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
