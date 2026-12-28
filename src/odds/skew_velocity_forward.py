"""Forward study: Option-Implied Short Borrow & Non-Earnings Skew/Term Velocity.

Registration: docs/PREREG_CHAIN_BORROW_AND_SKEW_VELOCITY_20261228.md.

Strictly separated halves:
- `record`: daily weekday capture reading `data/chain_archive.db` strictly up to `asof`,
  appending one observation per archived symbol to `data/skew_velocity_forward.jsonl`.
  Never reads future prices.
- `counts`: counts-only progress summary (zero outcomes/returns).
- `read`: locked until `2027-06-01` unless `interim=True` (sequential looks).
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.capture_heartbeats import now_utc, write_heartbeat
from src.odds.pop_forward import ReadLocked, is_session
from src.paths import repo_path

STUDY_ID = "chain-borrow-skew-velocity-forward"
REGISTRATION = "docs/PREREG_CHAIN_BORROW_AND_SKEW_VELOCITY_20261228.md"
READ_DATE = dt.date(2027, 6, 1)
FIRST_DATE = dt.date(2026, 12, 28)
CHAIN_DB = "data/chain_archive.db"
OHLCV_DB = "data/equity_ohlcv.db"
LOG = "data/skew_velocity_forward.jsonl"

HORIZON_SESSIONS = 5
MIN_WEEKS = 12
MIN_ARM_OBS = 25
N_BOOT = 10_000
BOOT_SEED = 20261228


def _load_log(log_path: str = LOG) -> List[Dict[str, Any]]:
    p = Path(repo_path(log_path))
    if not p.is_file():
        return []
    out: List[Dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            if isinstance(rec, dict):
                out.append(rec)
        except ValueError:
            continue
    return out


def record_session(
    asof: Optional[dt.date] = None,
    *,
    chain_db: str = CHAIN_DB,
    log_path: str = LOG,
) -> Dict[str, Any]:
    """Append one point-in-time record per archived symbol for `asof` (deduped by (asof, ticker))."""
    from src.alpha.options_for_shares import scan_option_signals_for_shares

    day = asof or dt.date.today()
    if not is_session(day):
        return {"asof": day.isoformat(), "appended": 0, "skipped": "not_a_trading_session"}
    day_iso = day.isoformat()

    existing = _load_log(log_path)
    seen_keys = {(str(r.get("asof") or ""), str(r.get("ticker") or "").upper()) for r in existing}
    sigs = scan_option_signals_for_shares(chain_db=chain_db)
    # Only record rows whose chain snapshot matches `asof` (or within 1 session)
    to_append: List[Dict[str, Any]] = []
    ts = now_utc()
    for s in sigs:
        if s.snap_date[:10] > day_iso:
            continue
        key = (day_iso, s.ticker.upper())
        if key in seen_keys:
            continue
        to_append.append({
            "study_id": STUDY_ID,
            "asof": day_iso,
            "snap_date": s.snap_date[:10],
            "ticker": s.ticker.upper(),
            "spot": s.spot,
            "implied_borrow_pct": s.implied_borrow_pct,
            "htb_flag": bool(s.htb_flag),
            "cw_iv_spread_vp": s.cw_iv_spread_vp,
            "put_smirk_vp": s.put_smirk_vp,
            "term_slope_vp": s.term_slope_vp,
            "skew_velocity_label": s.skew_velocity_label,
            "earnings_in_front_window": bool(s.earnings_in_front_window),
            "recorded_at": ts,
        })
        seen_keys.add(key)

    p = Path(repo_path(log_path))
    p.parent.mkdir(parents=True, exist_ok=True)
    if to_append:
        with p.open("a", encoding="utf-8") as fh:
            for rec in to_append:
                fh.write(json.dumps(rec, sort_keys=True) + "\n")

    write_heartbeat(
        STUDY_ID,
        {
            "last_run_utc": ts,
            "signal_date": day_iso,
            "scanned": len(sigs),
            "universe": 150,
            "logged": len(to_append),
            "complete": len(sigs) > 0,
            "source": "chain_archive.db",
        },
    )
    return {"asof": day_iso, "appended": len(to_append)}


def counts_summary(log_path: str = LOG) -> Dict[str, Any]:
    """Counts-only progress summary (never reads future prices or returns)."""
    rows = _load_log(log_path)
    weeks = {dt.date.fromisoformat(str(r["asof"])[:10]).isocalendar()[:2] for r in rows if r.get("asof")}
    htb_n = sum(1 for r in rows if r.get("htb_flag"))
    term_n = sum(1 for r in rows if r.get("skew_velocity_label") == "TERM_INVERT_NON_EARNINGS")
    call_n = sum(1 for r in rows if r.get("skew_velocity_label") == "CALL_SKEW_SURGE")
    put_n = sum(1 for r in rows if r.get("skew_velocity_label") == "PUT_SMIRK_SURGE")
    return {
        "study_id": STUDY_ID,
        "read_date": READ_DATE.isoformat(),
        "total_rows": len(rows),
        "distinct_weeks": len(weeks),
        "min_weeks": MIN_WEEKS,
        "flagged_htb": htb_n,
        "flagged_term_invert": term_n,
        "flagged_call_surge": call_n,
        "flagged_put_surge": put_n,
        "min_arm_obs": MIN_ARM_OBS,
    }


def _forward_ret(con: sqlite3.Connection, ticker: str, asof: str, horizon: int) -> Optional[float]:
    rows = con.execute(
        "SELECT date, close FROM ohlcv WHERE ticker = ? AND date >= ? ORDER BY date ASC LIMIT ?",
        (ticker.upper(), asof, horizon + 1),
    ).fetchall()
    if len(rows) <= horizon:
        return None
    p0, p1 = float(rows[0][1]), float(rows[horizon][1])
    if p0 <= 0 or p1 <= 0:
        return None
    return (p1 / p0) - 1.0


def _date_cluster_bootstrap_diff(
    flagged_by_date: Dict[str, List[float]],
    unflagged_by_date: Dict[str, List[float]],
    *,
    n_boot: int = N_BOOT,
    seed: int = BOOT_SEED,
) -> Tuple[float, float, float]:
    dates = sorted(set(flagged_by_date) | set(unflagged_by_date))
    rng = np.random.default_rng(seed)
    diffs: List[float] = []
    f_all = [v for d in dates for v in flagged_by_date.get(d, ())]
    u_all = [v for d in dates for v in unflagged_by_date.get(d, ())]
    obs = float(np.mean(f_all) - np.mean(u_all)) if f_all and u_all else 0.0
    if not dates or not f_all or not u_all:
        return obs, obs, obs
    for _ in range(n_boot):
        draw = rng.choice(dates, size=len(dates), replace=True)
        fs = [v for d in draw for v in flagged_by_date.get(str(d), ())]
        us = [v for d in draw for v in unflagged_by_date.get(str(d), ())]
        if fs and us:
            diffs.append(float(np.mean(fs) - np.mean(us)))
    if not diffs:
        return obs, obs, obs
    lo, hi = float(np.percentile(diffs, 1.25)), float(np.percentile(diffs, 98.75))
    return obs, lo, hi


def read_study(
    *,
    today: Optional[dt.date] = None,
    interim: bool = False,
    log_path: str = LOG,
    ohlcv_db: str = OHLCV_DB,
) -> Dict[str, Any]:
    """Evaluate registered H1/H2 outcomes. Refuses to run before `READ_DATE` unless `interim=True`."""
    ref = today or dt.date.today()
    if not interim and ref < READ_DATE:
        raise ReadLocked(f"{STUDY_ID} is locked until {READ_DATE.isoformat()} (today {ref.isoformat()})")

    rows = _load_log(log_path)
    summary = counts_summary(log_path)
    if summary["distinct_weeks"] < MIN_WEEKS:
        return {"status": "INSUFFICIENT", "reason": f"INSUFFICIENT: only {summary['distinct_weeks']} weeks (< {MIN_WEEKS})", **summary}

    full_db = repo_path(ohlcv_db)
    if not Path(full_db).is_file():
        return {"status": "INSUFFICIENT", "reason": "missing equity_ohlcv.db", **summary}

    h1_f: Dict[str, List[float]] = {}
    h1_u: Dict[str, List[float]] = {}
    h2_f: Dict[str, List[float]] = {}
    h2_u: Dict[str, List[float]] = {}

    with closing(sqlite3.connect(f"file:{full_db}?mode=ro", uri=True, timeout=5.0)) as con:
        for r in rows:
            tk = str(r.get("ticker") or "").upper()
            asof = str(r.get("asof") or "")[:10]
            ret = _forward_ret(con, tk, asof, HORIZON_SESSIONS)
            if ret is None:
                continue
            abs_r = abs(ret)
            is_h1 = bool(r.get("htb_flag")) or r.get("skew_velocity_label") == "TERM_INVERT_NON_EARNINGS"
            (h1_f if is_h1 else h1_u).setdefault(asof, []).append(abs_r)
            if r.get("skew_velocity_label") == "CALL_SKEW_SURGE":
                h2_f.setdefault(asof, []).append(ret - 0.0020)
            else:
                h2_u.setdefault(asof, []).append(ret - 0.0020)

    n_h1 = sum(len(v) for v in h1_f.values())
    n_h2 = sum(len(v) for v in h2_f.values())
    if n_h1 < MIN_ARM_OBS and n_h2 < MIN_ARM_OBS:
        return {"status": "INSUFFICIENT", "reason": f"INSUFFICIENT: only {n_h1} H1 / {n_h2} H2 flagged obs", **summary}

    h1_mean, h1_lo, h1_hi = _date_cluster_bootstrap_diff(h1_f, h1_u)
    h2_mean, h2_lo, h2_hi = _date_cluster_bootstrap_diff(h2_f, h2_u)
    return {
        "status": "READ",
        "as_of": ref.isoformat(),
        "h1_abs_move_diff": {"mean": round(h1_mean, 5), "ci975": [round(h1_lo, 5), round(h1_hi, 5)], "n_flagged": n_h1},
        "h2_call_surge_net_diff": {"mean": round(h2_mean, 5), "ci975": [round(h2_lo, 5), round(h2_hi, 5)], "n_flagged": n_h2},
        **summary,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    cmd = (list(argv)[0] if argv else (sys.argv[1] if len(sys.argv) > 1 else "counts")).lower()
    if cmd == "record":
        print(json.dumps(record_session(), indent=2))
        return 0
    if cmd == "counts":
        print(json.dumps(counts_summary(), indent=2))
        return 0
    if cmd == "read":
        print(json.dumps(read_study(), indent=2))
        return 0
    print(f"unknown command: {cmd!r} (choose record | counts | read)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
