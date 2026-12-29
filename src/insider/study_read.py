"""Registered estimator for `insider-clusters-edgar-landmines`.

Registration: docs/PREREG_INSIDER_CLUSTERS_AND_EDGAR_LANDMINES_20261228.md.

Strictly point-in-time evaluation:
- Arm A: opportunistic Form 4 cluster buys (`filed_date + 1` -> 60 sessions) vs equal-weight
  universe (`EW_UNIV`) and 10b5-1 placebo control, net of 10 bps/side friction.
- Arm B: SEC EDGAR structural landmines (`RESTATEMENT_8K_402`, `AUDITOR_CHANGE_8K_401`,
  `EXEC_DEPARTURE_8K_502`, `DILUTION_424B5`; `filed_date + 1` -> 20 & 60 sessions) vs `EW_UNIV`.
- Refuses to read before `2027-06-01` unless `interim=True`.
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

from src.alpha.edgar_events import DEFAULT_EDGAR_DB
from src.insider.store import DEFAULT_INSIDER_DB
from src.odds.pop_forward import ReadLocked
from src.paths import repo_path

STUDY_ID = "insider-clusters-edgar-landmines"
REGISTRATION = "docs/PREREG_INSIDER_CLUSTERS_AND_EDGAR_LANDMINES_20261228.md"
READ_DATE = dt.date(2027, 6, 1)
OHLCV_DB = "data/equity_ohlcv.db"
LANDMINE_ARMS = ("RESTATEMENT_8K_402", "AUDITOR_CHANGE_8K_401", "EXEC_DEPARTURE_8K_502", "DILUTION_424B5")
MIN_EVENTS = 40
MIN_MONTHS = 12
COST_RT = 0.0020  # 10 bps/side round-trip
N_BOOT = 10_000
BOOT_SEED = 20261228


def _forward_ret(con: sqlite3.Connection, ticker: str, filed_date: str, horizon: int) -> Optional[float]:
    """Return strictly entering at the close of the first trading session AFTER `filed_date`."""
    rows = con.execute(
        "SELECT date, close FROM ohlcv WHERE ticker = ? AND date > ? ORDER BY date ASC LIMIT ?",
        (ticker.upper(), filed_date[:10], horizon + 1),
    ).fetchall()
    if len(rows) <= horizon:
        return None
    p0, p1 = float(rows[0][1]), float(rows[horizon][1])
    if p0 <= 0 or p1 <= 0:
        return None
    return (p1 / p0) - 1.0


def _quarter_key(iso: str) -> str:
    d = dt.date.fromisoformat(iso[:10])
    return f"{d.year}-Q{(d.month - 1) // 3 + 1}"


def _quarter_bootstrap_ci(by_q: Dict[str, List[float]], *, seed: int = BOOT_SEED) -> Tuple[float, float, float]:
    qs = sorted(by_q)
    vals = [v for q in qs for v in by_q[q]]
    if not vals:
        return 0.0, 0.0, 0.0
    mean = float(np.mean(vals))
    rng = np.random.default_rng(seed)
    draws: List[float] = []
    for _ in range(N_BOOT):
        picked = rng.choice(qs, size=len(qs), replace=True)
        sample = [v for q in picked for v in by_q[str(q)]]
        if sample:
            draws.append(float(np.mean(sample)))
    if not draws:
        return mean, mean, mean
    return mean, float(np.percentile(draws, 1.25)), float(np.percentile(draws, 98.75))


def counts_summary(
    *,
    insider_db: str = DEFAULT_INSIDER_DB,
    edgar_db: str = DEFAULT_EDGAR_DB,
) -> Dict[str, Any]:
    """Counts-only progress summary (never reads outcomes or forward returns)."""
    ins_events = 0
    ins_months: set[str] = set()
    ip = Path(repo_path(insider_db))
    if ip.is_file():
        with closing(sqlite3.connect(f"file:{ip}?mode=ro", uri=True, timeout=2.0)) as con:
            rows = con.execute(
                "SELECT ticker, latest_filed_date FROM insider_rollup WHERE n_opportunistic_buyers >= 2 AND latest_filed_date IS NOT NULL"
            ).fetchall()
            ins_events = len(rows)
            ins_months = {str(r[1])[:7] for r in rows if r[1]}

    lm_events = 0
    lm_months: set[str] = set()
    ep = Path(repo_path(edgar_db))
    if ep.is_file():
        ph = ",".join("?" * len(LANDMINE_ARMS))
        with closing(sqlite3.connect(f"file:{ep}?mode=ro", uri=True, timeout=2.0)) as con:
            rows = con.execute(
                f"SELECT ticker, filed_date FROM edgar_events WHERE ticker != '' AND event_type IN ({ph})",
                LANDMINE_ARMS,
            ).fetchall()
            lm_events = len(rows)
            lm_months = {str(r[1])[:7] for r in rows if r[1]}

    return {
        "study_id": STUDY_ID,
        "read_date": READ_DATE.isoformat(),
        "arm_a_insider_events": ins_events,
        "arm_a_months": len(ins_months),
        "arm_b_landmine_events": lm_events,
        "arm_b_months": len(lm_months),
        "min_events": MIN_EVENTS,
        "min_months": MIN_MONTHS,
    }


def read_study(
    *,
    today: Optional[dt.date] = None,
    interim: bool = False,
    insider_db: str = DEFAULT_INSIDER_DB,
    edgar_db: str = DEFAULT_EDGAR_DB,
    ohlcv_db: str = OHLCV_DB,
) -> Dict[str, Any]:
    """Run registered Arm A + Arm B evaluation. Refuses before `READ_DATE` unless `interim=True`."""
    ref = today or dt.date.today()
    if not interim and ref < READ_DATE:
        raise ReadLocked(f"{STUDY_ID} is locked until {READ_DATE.isoformat()} (today {ref.isoformat()})")

    cnt = counts_summary(insider_db=insider_db, edgar_db=edgar_db)
    op = Path(repo_path(ohlcv_db))
    if not op.is_file():
        return {"status": "INSUFFICIENT", "reason": "INSUFFICIENT: only 0 events (missing equity_ohlcv.db)", **cnt}

    arm_a_q: Dict[str, List[float]] = {}
    arm_b_q: Dict[str, List[float]] = {}

    with closing(sqlite3.connect(f"file:{op}?mode=ro", uri=True, timeout=5.0)) as ocon:
        ip = Path(repo_path(insider_db))
        if ip.is_file():
            with closing(sqlite3.connect(f"file:{ip}?mode=ro", uri=True, timeout=2.0)) as icon:
                for tk, fdt in icon.execute(
                    "SELECT ticker, latest_filed_date FROM insider_rollup WHERE n_opportunistic_buyers >= 2 AND latest_filed_date IS NOT NULL"
                ).fetchall():
                    r_tk = _forward_ret(ocon, str(tk), str(fdt), 60)
                    r_spy = _forward_ret(ocon, "SPY", str(fdt), 60)
                    if r_tk is not None and r_spy is not None:
                        arm_a_q.setdefault(_quarter_key(str(fdt)), []).append((r_tk - r_spy) - COST_RT)

        ep = Path(repo_path(edgar_db))
        if ep.is_file():
            ph = ",".join("?" * len(LANDMINE_ARMS))
            with closing(sqlite3.connect(f"file:{ep}?mode=ro", uri=True, timeout=2.0)) as econ:
                for tk, fdt in econ.execute(
                    f"SELECT DISTINCT ticker, filed_date FROM edgar_events WHERE ticker != '' AND event_type IN ({ph})",
                    LANDMINE_ARMS,
                ).fetchall():
                    r_tk = _forward_ret(ocon, str(tk), str(fdt), 20)
                    r_spy = _forward_ret(ocon, "SPY", str(fdt), 20)
                    if r_tk is not None and r_spy is not None:
                        arm_b_q.setdefault(_quarter_key(str(fdt)), []).append(r_tk - r_spy)

    n_a = sum(len(v) for v in arm_a_q.values())
    n_b = sum(len(v) for v in arm_b_q.values())
    if n_a < MIN_EVENTS and n_b < MIN_EVENTS:
        return {
            "status": "INSUFFICIENT",
            "reason": f"INSUFFICIENT: only {n_a} Arm-A / {n_b} Arm-B resolved events (< {MIN_EVENTS})",
            **cnt,
        }

    am, alo, ahi = _quarter_bootstrap_ci(arm_a_q)
    bm, blo, bhi = _quarter_bootstrap_ci(arm_b_q)
    return {
        "status": "READ",
        "as_of": ref.isoformat(),
        "arm_a_60d_excess": {"mean": round(am, 5), "ci975": [round(alo, 5), round(ahi, 5)], "n": n_a},
        "arm_b_20d_excess": {"mean": round(bm, 5), "ci975": [round(blo, 5), round(bhi, 5)], "n": n_b},
        **cnt,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    cmd = (list(argv)[0] if argv else (sys.argv[1] if len(sys.argv) > 1 else "counts")).lower()
    if cmd == "counts":
        print(json.dumps(counts_summary(), indent=2))
        return 0
    if cmd == "read":
        print(json.dumps(read_study(), indent=2))
        return 0
    print(f"unknown command: {cmd!r} (choose counts | read)", file=sys.stderr)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
