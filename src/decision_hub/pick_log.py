"""Forward record of every Decision Hub pick, and the preregistered read of it.

Preregistration: docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md (frozen before the first row).

`record_picks` stores what the Opportunity Finder showed, one row per (ET date, tier, signal, asset class, symbol,
direction), INSERT OR IGNORE, with the reference price the pick was shown at. `forward_report` refuses to read a
single price before READ_NOT_BEFORE and MIN_WEEKS recorded weeks; until then it reports counts only. Signals that
overlap a study locked until later (the BTC/ETH trend picks are the coin-call log) stay out of the results until
that date, and their prices are never loaded before it.

Grading (frozen in the preregistration): one observation is a tier-week (or signal-week): the equal-weight mean of
the distinct picks first shown that ET ISO week. A pick's outcome is its direction-signed log return over its
horizon, from the close of the first session after the day it was recorded, minus the benchmark's log return over
the same window (SPY for shares, BTC for coins; none for the benchmark itself), minus a round-trip cost.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import sqlite3
from contextlib import closing
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

import numpy as np

DEFAULT_DB = os.path.join("data", "pick_log.db")
DB_PATH_ENV = "OPTIONS_PICK_LOG_DB"            # the test runners point this at a temp file
PREREG = "docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md"
READ_NOT_BEFORE = "2027-06-01"
# Amendment 2026-12-16: the BTC/ETH trend picks are read with the rest from READ_NOT_BEFORE instead of waiting to
# 2028-01-03 (docs/AMENDMENT_SEQUENTIAL_READS_20261216.md). Kept so a later exclusion has one place to go.
SIGNAL_READ_NOT_BEFORE: Dict[str, str] = {}
MIN_WEEKS = 26
COST: Dict[str, float] = {"equity": 0.001, "crypto": 0.002}      # round trip, subtracted once per pick
BENCH: Dict[str, str] = {"equity": "SPY", "crypto": "BTC"}
SESSIONS_PER_YEAR: Dict[str, float] = {"equity": 252.0, "crypto": 365.0}
SEED = 20261202
N_BOOT = 10_000
DECISION_LEVEL = 0.975                          # two tiers decided on: Bonferroni 1 - 0.05/2
TIERS: Tuple[Tuple[str, int], ...] = (("tier1_proven", 1), ("tier2_confluence", 2), ("tier3_on_deck", 3))
ET = ZoneInfo("America/New_York")

ClosesFn = Callable[[str, str], Dict[str, float]]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS picks (
    et_date TEXT NOT NULL, tier INTEGER NOT NULL, signal_id TEXT NOT NULL, asset_class TEXT NOT NULL,
    symbol TEXT NOT NULL, direction TEXT NOT NULL, badge TEXT, evidence_status TEXT,
    horizon_days REAL, stop_pct REAL, ref_px REAL, ref_asof TEXT, ref_source TEXT,
    recorded_ms INTEGER NOT NULL,
    scheduled INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (et_date, tier, signal_id, asset_class, symbol, direction)
);
"""
_KEY = "et_date=? AND tier=? AND signal_id=? AND asset_class=? AND symbol=? AND direction=?"


def _path(db_path: Optional[str]) -> str:
    """Resolve the DB: explicit path > $OPTIONS_PICK_LOG_DB > data/pick_log.db."""
    from src.paths import repo_path

    p = db_path or os.environ.get(DB_PATH_ENV) or DEFAULT_DB
    return p if os.path.isabs(p) else repo_path(p)


def ensure_db(db_path: Optional[str] = None) -> str:
    path = _path(db_path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with closing(sqlite3.connect(path)) as con:
        con.executescript(_SCHEMA)
        if "scheduled" not in {row[1] for row in con.execute("PRAGMA table_info(picks)")}:
            con.execute("ALTER TABLE picks ADD COLUMN scheduled INTEGER NOT NULL DEFAULT 0")
            con.commit()
    return path


def _et_date(ms: int) -> dt.date:
    return dt.datetime.fromtimestamp(ms / 1000.0, tz=ET).date()


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def record_picks(
    finder_out: Mapping[str, Any], *, now_ms: int, db_path: Optional[str] = None, scheduled: bool = False,
) -> Dict[str, int]:
    """Store every item the finder showed; a pick repeated on the same ET date is stored once.

    `scheduled` marks the evening research job's run, which records whether or not anyone opens the finder
    (amendment 2026-12-03). The first sighting keeps its row; a later scheduled sighting only sets the flag.
    """
    path = ensure_db(db_path)
    day = _et_date(int(now_ms)).isoformat()
    seen = new = 0
    with closing(sqlite3.connect(path)) as con:
        for key, tier in TIERS:
            for it in finder_out.get(key) or []:
                ep = it.get("evaluate_params") or {}
                ev = it.get("evidence") or {}
                seen += 1
                ident = (day, tier, str(it.get("signal_id") or "unknown"), str(it.get("asset_class") or ""),
                         str(it.get("symbol") or "").upper(), str(it.get("direction") or ""))
                cur = con.execute(
                    "INSERT OR IGNORE INTO picks VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (*ident, it.get("badge"),
                     ev.get("status"), _f(ep.get("horizon_days")), _f(ep.get("stop_pct")), _f(it.get("ref_px")),
                     it.get("ref_asof"), it.get("ref_source"), int(now_ms), int(scheduled)),
                )
                new += int(cur.rowcount or 0)
                if scheduled and not cur.rowcount:
                    con.execute(f"UPDATE picks SET scheduled=1 WHERE {_KEY}", ident)
        con.commit()
    return {"seen": seen, "new": new}


def record_scheduled(*, hub_factory: Optional[Callable[[], Any]] = None) -> Dict[str, int]:
    """Record tonight's stock picks from the evening research job, whether or not anyone opens the finder.

    Stocks only: the finder's crypto picks need a live desk refresh, which also grows the crypto desk's own forward
    logs, and those grow only when the desk is opened (owner's decision, 2026-11-30). Crypto picks are still
    recorded whenever the finder is opened.
    """
    if hub_factory is None:
        from src.decision_hub.engine import DecisionHub

        def hub_factory() -> Any:
            return DecisionHub(crypto_desk_loader=lambda: None)
    out = hub_factory().finder(asset_filter="equity", scheduled=True)
    logged = out.get("pick_log") or {}
    if "error" in logged:
        raise RuntimeError(f"pick record failed: {logged['error']}")
    return {"seen": int(logged.get("seen") or 0), "new": int(logged.get("new") or 0)}


def _rows(path: str) -> List[Dict[str, Any]]:
    if not os.path.exists(path):
        return []
    with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        try:
            return [dict(r) for r in con.execute("SELECT * FROM picks ORDER BY et_date, tier, signal_id, symbol")]
        except sqlite3.OperationalError:
            return []


def _week(day: str) -> str:
    y, w, _ = dt.date.fromisoformat(day).isocalendar()
    return f"{y}-W{w:02d}"


def _units(rows: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    """First appearance of each (tier, signal, asset, symbol, direction) in each ET ISO week."""
    first: Dict[Tuple[Any, ...], Dict[str, Any]] = {}
    for r in rows:
        key = (_week(str(r["et_date"])), r["tier"], r["signal_id"], r["asset_class"], r["symbol"], r["direction"])
        if key not in first or str(r["et_date"]) < str(first[key]["et_date"]):
            first[key] = {**r, "week": key[0]}
    return list(first.values())


def _counts(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    by_tier: Dict[str, int] = {}
    by_signal: Dict[str, int] = {}
    for r in rows:
        by_tier[str(r["tier"])] = by_tier.get(str(r["tier"]), 0) + 1
        by_signal[str(r["signal_id"])] = by_signal.get(str(r["signal_id"]), 0) + 1
    days = sorted({str(r["et_date"]) for r in rows})
    scheduled = [r for r in rows if r.get("scheduled")]
    return {
        "rows": len(rows),
        "units": len(_units(rows)),
        "weeks": len({_week(d) for d in days}),
        "first": days[0] if days else None,
        "last": days[-1] if days else None,
        "by_tier": by_tier,
        "by_signal": by_signal,
        "scheduled_rows": len(scheduled),
        "scheduled_days": len({str(r["et_date"]) for r in scheduled}),
    }


def _window(closes: Mapping[str, float], after: str, bars: int, today: str) -> Optional[Tuple[str, str]]:
    """(entry, exit) dates: entry is the first close strictly after `after`, exit `bars` closes later, both <= today."""
    days = sorted(d for d, v in closes.items() if d > after and d <= today and _f(v) is not None and float(v) > 0.0)
    return (days[0], days[bars]) if len(days) > bars else None


def pick_outcome(unit: Mapping[str, Any], closes_fn: ClosesFn, *, today: str) -> Optional[float]:
    """Direction-signed log excess return over the pick's horizon, net of cost; None when any price is missing."""
    ac = str(unit["asset_class"])
    if ac not in BENCH:
        return None
    bars = max(1, int(round(float(unit.get("horizon_days") or 7.0) * SESSIONS_PER_YEAR[ac] / 365.0)))
    after = str(unit["et_date"]) if ac == "equity" else dt.datetime.fromtimestamp(
        int(unit["recorded_ms"]) / 1000.0, tz=dt.timezone.utc).date().isoformat()
    sym = str(unit["symbol"])
    px = closes_fn(ac, sym)
    win = _window(px, after, bars, today)
    if win is None:
        return None
    r = math.log(float(px[win[1]]) / float(px[win[0]]))
    bench = BENCH[ac]
    if sym != bench:
        bpx = closes_fn(ac, bench)
        b0, b1 = _f(bpx.get(win[0])), _f(bpx.get(win[1]))
        if b0 is None or b1 is None or b0 <= 0.0 or b1 <= 0.0:
            return None
        r -= math.log(b1 / b0)
    sign = -1.0 if str(unit["direction"]) == "bear" else 1.0
    return sign * r - COST[ac]


def _block_ci(weekly: Sequence[float], *, block: int, level: float) -> Tuple[float, float]:
    """Moving-block bootstrap CI of the mean over weeks (seeded)."""
    x = np.asarray(weekly, dtype=float)
    n = len(x)
    rng = np.random.default_rng(SEED)
    b = max(1, min(block, n))
    starts_max = n - b + 1
    k = int(math.ceil(n / b))
    means = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = np.concatenate([np.arange(s, s + b) for s in rng.integers(0, starts_max, size=k)])[:n]
        means[i] = float(x[idx].mean())
    a = (1.0 - level) / 2.0
    return float(np.quantile(means, a)), float(np.quantile(means, 1.0 - a))


def _summarize(units: Sequence[Mapping[str, Any]], outcomes: Mapping[int, Optional[float]]) -> Dict[str, Any]:
    by_week: Dict[str, List[float]] = {}
    unresolved = 0
    horizons: List[float] = []
    for i, u in enumerate(units):
        o = outcomes.get(i)
        if o is None:
            unresolved += 1
            continue
        by_week.setdefault(str(u["week"]), []).append(o)
        horizons.append(float(u.get("horizon_days") or 7.0))
    weeks = sorted(by_week)
    weekly = [float(np.mean(by_week[w])) for w in weeks]
    out: Dict[str, Any] = {"n_weeks": len(weekly), "n_picks": sum(len(v) for v in by_week.values()),
                           "unresolved": unresolved}
    if not weekly:
        return {**out, "mean": None, "ci95": None, "ci_decision": None, "share_positive": None}
    block = int(math.ceil(float(np.median(horizons)) / 7.0)) + 1
    return {
        **out,
        "mean": float(np.mean(weekly)),
        "ci95": list(_block_ci(weekly, block=block, level=0.95)),
        "ci_decision": list(_block_ci(weekly, block=block, level=DECISION_LEVEL)),
        "share_positive": float(np.mean([w > 0.0 for w in weekly])),
        "block_weeks": block,
    }


def _default_closes(asset_class: str, symbol: str) -> Dict[str, float]:
    from src.paths import repo_path

    if asset_class == "equity":
        path = repo_path(os.path.join("data", "equity_ohlcv.db"))
        if not os.path.exists(path):
            return {}
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as con:
            rows = con.execute("SELECT date, close FROM ohlcv WHERE ticker = ? ORDER BY date", (symbol,)).fetchall()
        return {str(d)[:10]: float(c) for d, c in rows if _f(c) is not None}
    from src.crypto_desk.db import DEFAULT_MARKET_DB_PATH, canonical_coin_key

    cpath = repo_path(DEFAULT_MARKET_DB_PATH)
    if not os.path.exists(cpath):
        return {}
    with closing(sqlite3.connect(f"file:{cpath}?mode=ro", uri=True)) as con:
        rows = con.execute(
            "SELECT open_time_ms, close FROM perp_candles "
            "WHERE venue = 'hyperliquid' AND coin = ? AND interval = '1d' ORDER BY open_time_ms",
            (canonical_coin_key(symbol),),
        ).fetchall()
    return {
        dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).date().isoformat(): float(c)
        for t, c in rows if _f(c) is not None
    }


def forward_report(
    *,
    today: Optional[dt.date] = None,
    db_path: Optional[str] = None,
    closes_fn: Optional[ClosesFn] = None,
) -> Dict[str, Any]:
    """Counts always; graded results only from READ_NOT_BEFORE with MIN_WEEKS recorded weeks."""
    day = (today or dt.date.today()).isoformat()
    rows = _rows(_path(db_path))
    counts = _counts(rows)
    base: Dict[str, Any] = {"prereg": PREREG, "read_not_before": READ_NOT_BEFORE, "min_weeks": MIN_WEEKS,
                            "counts": counts}
    if day < READ_NOT_BEFORE or counts["weeks"] < MIN_WEEKS:
        reason = (f"Locked until {READ_NOT_BEFORE}" if day < READ_NOT_BEFORE
                  else f"{counts['weeks']} of {MIN_WEEKS} weeks recorded")
        return {**base, "locked": True, "reason": reason + ": counts only."}

    fn = closes_fn or _default_closes
    cache: Dict[Tuple[str, str], Dict[str, float]] = {}

    def cached(ac: str, sym: str) -> Dict[str, float]:
        if (ac, sym) not in cache:
            cache[(ac, sym)] = fn(ac, sym)
        return cache[(ac, sym)]

    excluded = {s: d for s, d in SIGNAL_READ_NOT_BEFORE.items() if day < d}
    units = [u for u in _units(rows) if u["signal_id"] not in excluded]
    outcomes = {i: pick_outcome(u, cached, today=day) for i, u in enumerate(units)}

    def group(pred: Callable[[Mapping[str, Any]], bool]) -> Dict[str, Any]:
        idx = [i for i, u in enumerate(units) if pred(u)]
        return _summarize([units[i] for i in idx], {j: outcomes[i] for j, i in enumerate(idx)})

    def in_signal(sig: str) -> Callable[[Mapping[str, Any]], bool]:
        return lambda u: u["signal_id"] == sig and int(u["tier"]) in (1, 2)

    # Amendment 2026-12-03: the same grading on the evening job's sightings alone, which do not depend on anyone
    # choosing to open the finder. Shown for context; it decides nothing.
    sched = [u for u in _units([r for r in rows if r.get("scheduled")]) if u["signal_id"] not in excluded]
    sched_out = [pick_outcome(u, cached, today=day) for u in sched]

    def sched_group(tier: int) -> Dict[str, Any]:
        idx = [i for i, u in enumerate(sched) if int(u["tier"]) == tier]
        return _summarize([sched[i] for i in idx], {j: sched_out[i] for j, i in enumerate(idx)})

    results: Dict[str, Any] = {
        "tier1": group(lambda u: int(u["tier"]) == 1),
        "tier2": group(lambda u: int(u["tier"]) == 2),
        "by_signal": {s: group(in_signal(s))
                      for s in sorted({str(u["signal_id"]) for u in units if int(u["tier"]) in (1, 2)})},
        "excluded_until": excluded,
        "schedule_only": {"tier1": sched_group(1), "tier2": sched_group(2),
                          "note": "Evening-job sightings only (stocks); context, decides nothing."},
    }
    return {**base, "locked": False, "results": results}


__all__ = [
    "BENCH", "COST", "DB_PATH_ENV", "DEFAULT_DB", "MIN_WEEKS", "PREREG", "READ_NOT_BEFORE", "SIGNAL_READ_NOT_BEFORE",
    "ensure_db", "forward_report", "pick_outcome", "record_picks", "record_scheduled",
]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Print the forward report as JSON: counts only before the read date."""
    p = argparse.ArgumentParser(description=main.__doc__)
    p.add_argument("--report", action="store_true", help="Print the forward report (default action).")
    p.parse_args(argv)
    print(json.dumps(forward_report(), indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
