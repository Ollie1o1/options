"""Estimator for the forward shadow sample of `docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md`.

Written 2026-12-18, before any shadow outcome was computed (the estimator note at the end of the registration lists the
choices it left open). Every signal of the four registered playbooks is logged in the `shadow` book of
`data/crypto_paper.db` by rule. A playbook is read only with at least 30 closed trades over at least 12 entry weeks:

- net return of a trade = realized net PnL (after fees, slippage and funding, as the book booked it) over its entry
  notional (filled quantity x entry price);
- the mean is over trades; its standard error is clustered by UTC entry week (CR1); t = mean / SE, one-sided.

As registered a playbook was confirmed at a positive mean with t >= 1.645. The 2026-12-16 amendment
(`docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`) reads each playbook every two weeks against the alpha-spending bar
instead (`src/interim_reads.py`, studies `crypto-playbooks-forward:<playbook>`); `read` reports the statistic and the
interim log holds the decision. Before 2027-06-01 only counts are shown.

    python -m src.crypto_desk.playbooks_forward counts
    python -m src.crypto_desk.playbooks_forward read     # refuses before 2027-06-01
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from contextlib import closing
from typing import Any, Dict, List, Optional, Sequence, Tuple

from src.paths import repo_path

REGISTRATION = "docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md"
READ_DATE = dt.date(2027, 6, 1)
PLAYBOOKS: Tuple[str, ...] = ("xsect_momentum", "funding_carry", "oi_washout_reversal", "neg_funding_squeeze")
MIN_TRADES = 30
MIN_WEEKS = 12
REGISTERED_T = 1.645
DEFAULT_DB = "data/crypto_paper.db"
DAY_MS = 86_400_000


class ReadLocked(RuntimeError):
    pass


def week_of(ts_ms: int) -> int:
    """The UTC entry week (Monday start) as days since 1970-01-01."""
    day = int(ts_ms) // DAY_MS
    return day - (day + 3) % 7


def _rows(db_path: Optional[str]) -> List[Dict[str, Any]]:
    path = repo_path(db_path or DEFAULT_DB)
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT playbook_id, status, opened_ms, qty, entry_px, realized_pnl_usd FROM positions "
                "WHERE book='shadow'").fetchall()
    except sqlite3.Error:
        return []
    return [dict(r) for r in rows if str(r["playbook_id"]) in PLAYBOOKS]


def _closed(rows: Sequence[Dict[str, Any]], playbook: str) -> List[Dict[str, Any]]:
    """Closed trades that filled: an entry time, a quantity and a price."""
    return [r for r in rows if r["playbook_id"] == playbook and r["status"] == "closed" and r["opened_ms"]
            and float(r["qty"] or 0) > 0 and float(r["entry_px"] or 0) > 0]


def counts(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only: closed trades and entry weeks per playbook, against the registered minimum."""
    rows = _rows(db_path)
    per = {}
    for pb in PLAYBOOKS:
        closed = _closed(rows, pb)
        per[pb] = {"closed": len(closed), "entry_weeks": len({week_of(int(r["opened_ms"])) for r in closed}),
                   "open": sum(r["playbook_id"] == pb and r["status"] in ("working", "open") for r in rows)}
    return {"by_playbook": per, "trades_needed": MIN_TRADES, "weeks_needed": MIN_WEEKS}


def clustered_mean(values: Sequence[float], clusters: Sequence[int]) -> Dict[str, Any]:
    """Mean over observations with a cluster-robust (CR1) standard error, and t = mean / SE."""
    n = len(values)
    if n == 0:
        return {"n": 0, "clusters": 0, "mean": None, "se": None, "t": None}
    mean = sum(values) / n
    sums: Dict[int, float] = {}
    for v, g in zip(values, clusters):
        sums[g] = sums.get(g, 0.0) + (v - mean)
    g_n = len(sums)
    if g_n < 2:
        return {"n": n, "clusters": g_n, "mean": mean, "se": None, "t": None}
    se = math.sqrt(g_n / (g_n - 1) * sum(s * s for s in sums.values())) / n
    return {"n": n, "clusters": g_n, "mean": mean, "se": se, "t": mean / se if se > 0 else None}


def read_playbook(playbook: str, *, db_path: Optional[str] = None) -> Dict[str, Any]:
    """One playbook's registered statistic, or WAITING_SAMPLE (computing nothing) below the minimum."""
    closed = _closed(_rows(db_path), playbook)
    weeks = [week_of(int(r["opened_ms"])) for r in closed]
    c = {"closed": len(closed), "entry_weeks": len(set(weeks))}
    if c["closed"] < MIN_TRADES or c["entry_weeks"] < MIN_WEEKS:
        return {"playbook": playbook, "counts": c, "verdict": "WAITING_SAMPLE"}
    net = [float(r["realized_pnl_usd"]) / (float(r["qty"]) * float(r["entry_px"])) for r in closed]
    stat = clustered_mean(net, weeks)
    mean, t = stat["mean"], stat["t"]
    confirmed = mean is not None and t is not None and mean > 0 and t >= REGISTERED_T
    return {"playbook": playbook, "counts": c, "verdict": "READ", **stat,
            "mean_net_bps": mean * 1e4 if mean is not None else None,
            "registered_reading": "CONFIRMED" if confirmed else "NOT CONFIRMED",
            "note": "Decision under the 2026-12-16 amendment: data/interim_looks.jsonl (alpha-spending bar)."}


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None) -> Dict[str, Any]:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE:
        raise ReadLocked(f"The playbooks shadow sample is locked until {READ_DATE.isoformat()} "
                         f"(today is {today.isoformat()}). Use counts() instead.")
    return {"registration": REGISTRATION, "read_on": today.isoformat(),
            "playbooks": {pb: read_playbook(pb, db_path=db_path) for pb in PLAYBOOKS}}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["read"]:
        try:
            print(json.dumps(read(), indent=1, default=str))
        except ReadLocked as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    print(json.dumps(counts(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
