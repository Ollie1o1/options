"""Prospective group forecast study, specified in docs/SECTOR_RELATIVE_FORWARD_STUDY.md."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from scripts.study_ema_breakouts import observation_frame
from src.data_quality import holiday_calendar_covers, is_trading_day
from src.paths import repo_path
from src.selector_study.readout import block_bootstrap_ci

PROTOCOL = "configs/sector_relative_forward.json"
DATABASE = "data/sector_relative_forward.db"
PRICES = "data/equity_ohlcv.db"
START = "2026-11-30"
READ_AFTER = "2027-06-01"
MIN_WEEKS = 26
MIN_PAIRS = 250
# Amendment 2026-12-03 (docs/SECTOR_RELATIVE_FORWARD_STUDY.md): a week whose first session was never captured is
# recorded by a later evening that week, from closes through that session only. Weeks from this date on.
CATCH_UP_FROM = "2026-12-07"
_SCHEMA = """
CREATE TABLE IF NOT EXISTS sector_weeks (day TEXT PRIMARY KEY, available INTEGER, planned INTEGER, recorded_on TEXT);
CREATE TABLE IF NOT EXISTS sector_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS sector_observations (
    day TEXT NOT NULL, symbol TEXT NOT NULL, level REAL NOT NULL, baseline REAL NOT NULL,
    challenger REAL NOT NULL, hit INTEGER, PRIMARY KEY (day, symbol)
);
"""


def _read_db(path: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(repo_path(path)).resolve().as_uri() + "?mode=ro", uri=True)


def _prices(conn: sqlite3.Connection, symbol: str, through: str) -> pd.Series:
    rows = conn.execute("SELECT date,close FROM ohlcv WHERE ticker=? AND date BETWEEN '2009-01-01' AND ? ORDER BY date",
                        (symbol, through))
    series = pd.Series(dict(rows), dtype=float)
    return series.where(np.isfinite(series) & (series > 0))


def _feature(stock: pd.Series, sector: pd.Series, anchor: np.ndarray) -> pd.DataFrame:
    frame = observation_frame(stock, anchor, 5, feature="range").drop(columns="compression")
    # Assigning a longer series to an empty frame makes pandas refill it with NaN rows, so a stock with no signal
    # would come back as thousands of missing observations. Align to the frame's own rows first.
    ahead = stock.pct_change(20, fill_method=None) > sector.pct_change(20, fill_method=None)
    frame["level"] = stock.shift().rolling(20).max().reindex(frame.index)
    frame["sector_ahead"] = ahead.reindex(frame.index)
    return frame.loc[sector.rolling(21).count().reindex(frame.index) == 21]


def build_protocol(prices_db: str = PRICES) -> dict[str, Any]:
    """Fit the fixed probabilities using history through 2022 only."""
    from src.radar.scanners import get_sector_map
    from src.selector_study.db import AGREED_SYMBOLS

    sectors = get_sector_map()
    with closing(_read_db(prices_db)) as conn:
        calendar = _prices(conn, "SPY", "2022-12-31").index
        anchors = np.arange(len(calendar)) % 5 == 0
        members: dict[str, str] = {}
        histories = []
        benchmarks: dict[str, pd.Series] = {}
        for symbol in AGREED_SYMBOLS:
            sector = sectors.get(symbol)
            if sector == "SMH":
                sector = "XLK"
            if not sector or sector == symbol or sector in {"SPY", "QQQ"}:
                continue
            if sector not in benchmarks:
                benchmarks[sector] = _prices(conn, sector, "2022-12-31").reindex(calendar)
            frame = _feature(_prices(conn, symbol, "2022-12-31").reindex(calendar), benchmarks[sector], anchors)
            frame = frame.loc[(frame.index >= "2010-01-01") & frame.observed]
            if not frame.empty:
                members[symbol] = sector
                histories.append(frame)
    data = pd.concat(histories)
    buckets = data.bucket.to_numpy()
    counts = np.bincount(buckets, minlength=9)
    hits = np.bincount(buckets, weights=data.hit.to_numpy(), minlength=9)
    base = np.where(counts > 0, (1 + hits) / (2 + counts), (1 + data.hit.sum()) / (2 + len(data)))
    groups = 2 * buckets + data.sector_ahead.to_numpy()
    size = np.bincount(groups, minlength=18)
    wins = np.bincount(groups, weights=data.hit.to_numpy(), minlength=18)
    challenge = np.where(size >= 100, (1 + wins) / (2 + size), np.repeat(base, 2))
    return {"version": 1, "train_through": "2022-12-31", "members": members, "training_observations": len(data),
            "baseline": base.tolist(), "sector_relative": challenge.tolist()}


def _trading(day: dt.date) -> bool:
    return holiday_calendar_covers(day.year) and is_trading_day(day)


def _weekly(day: str) -> bool:
    session = dt.date.fromisoformat(day)
    return day >= START and _trading(session) and not any(
        _trading(session - dt.timedelta(days=offset)) for offset in range(1, session.weekday() + 1)
    )


def _catch_up_session(day: str) -> str | None:
    """The week's first session when `day` is a later session of that week on or after CATCH_UP_FROM."""
    session = dt.date.fromisoformat(day)
    monday = session - dt.timedelta(days=session.weekday())
    first = next((d.isoformat() for d in (monday + dt.timedelta(days=i) for i in range(session.weekday() + 1))
                  if _trading(d)), None)
    return first if first is not None and CATCH_UP_FROM <= first < day else None


def _capture_week(conn: sqlite3.Connection, prices: sqlite3.Connection, snap: str, calendar: pd.Index,
                  protocol: dict[str, Any], recorded_on: str | None) -> int:
    """Freeze one week's observations from closes through `snap` only; returns how many were recorded."""
    members = protocol["members"]
    anchors = np.asarray(calendar == snap)
    benchmarks = {s: _prices(prices, s, snap).reindex(calendar) for s in set(members.values())}
    available = count = 0
    for symbol, sector in members.items():
        stock = _prices(prices, symbol, snap).reindex(calendar)
        benchmark = benchmarks[sector]
        if stock.tail(100).count() != 100 or benchmark.tail(21).count() != 21:
            continue
        available += 1
        current = _feature(stock, benchmark, anchors)
        if current.empty:
            continue
        row = current.iloc[0]
        bucket = int(row.bucket)
        conn.execute("INSERT OR IGNORE INTO sector_observations VALUES (?,?,?,?,?,NULL)", (
            snap, symbol, float(row.level), protocol["baseline"][bucket],
            protocol["sector_relative"][2 * bucket + int(row.sector_ahead)],
        ))
        count += 1
    conn.execute("INSERT OR IGNORE INTO sector_weeks (day, available, planned, recorded_on) VALUES (?,?,?,?)",
                 (snap, available, len(members), recorded_on))
    return count


def _following(day: str) -> list[str]:
    start = dt.date.fromisoformat(day)
    return [d.isoformat() for d in (start + dt.timedelta(days=i) for i in range(1, 15)) if _trading(d)][:5]


def record(day: str, protocol: dict[str, Any], *, prices_db: str = PRICES, db_path: str = DATABASE) -> dict[str, Any]:
    """Freeze weekly inputs once and settle only observations with five cached closes."""
    if day < START:
        return {"status": "waiting_for_start"}
    path = Path(repo_path(db_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(_read_db(prices_db)) as prices, closing(sqlite3.connect(path)) as conn, conn:
        calendar = _prices(prices, "SPY", day).index
        if calendar.empty or calendar[-1] != day:
            return {"status": "prices_unavailable"}
        conn.executescript(_SCHEMA)
        if "recorded_on" not in {row[1] for row in conn.execute("PRAGMA table_info(sector_weeks)")}:
            conn.execute("ALTER TABLE sector_weeks ADD COLUMN recorded_on TEXT")   # NULL = same-session snapshot
        fingerprint = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
        conn.execute("INSERT OR IGNORE INTO sector_meta VALUES ('protocol',?)", (fingerprint,))
        stored = conn.execute("SELECT value FROM sector_meta WHERE key='protocol'").fetchone()
        if stored[0] != fingerprint:
            raise ValueError("The frozen sector study configuration changed")
        count = 0
        caught_up = None
        snap = day if _weekly(day) else _catch_up_session(day)
        if snap and not conn.execute("SELECT 1 FROM sector_weeks WHERE day=?", (snap,)).fetchone():
            snap_calendar = calendar[calendar <= snap]
            if len(snap_calendar) and snap_calendar[-1] == snap:
                count = _capture_week(conn, prices, snap, snap_calendar, protocol,
                                      recorded_on=None if snap == day else day)
                caught_up = None if snap == day else snap
        settled = 0
        for observed, symbol, level in conn.execute("SELECT day,symbol,level FROM sector_observations WHERE hit IS NULL").fetchall():
            due = _following(observed)
            if len(due) != 5 or due[-1] > day:
                continue
            closes = dict(prices.execute("SELECT date,close FROM ohlcv WHERE ticker=? AND date BETWEEN ? AND ?",
                                         (symbol, due[0], due[-1])))
            values = [closes.get(d) for d in due]
            if all(value is not None and np.isfinite(value) and value > 0 for value in values):
                hit = any(value is not None and value >= level * 1.01 for value in values)
                conn.execute("UPDATE sector_observations SET hit=? WHERE day=? AND symbol=?", (int(hit), observed, symbol))
                settled += 1
        out: dict[str, Any] = {"status": "recorded", "new_observations": count, "settled": settled}
        if caught_up:
            out["caught_up"] = caught_up
        return out


def progress(*, db_path: str = DATABASE, today: str | None = None, interim: bool = False) -> dict[str, Any]:
    today = today or dt.date.today().isoformat()
    result: dict[str, Any] = {"weeks_recorded": 0, "weeks_resolved": 0, "resolved": 0, "missing_inputs": 0,
                              "unresolved": 0, "read_after": READ_AFTER, "ready": False}
    try:
        with closing(_read_db(db_path)) as conn:
            weeks, missing = conn.execute("SELECT COUNT(*), COALESCE(SUM(planned-available),0) FROM sector_weeks").fetchone()
            unresolved = conn.execute("SELECT COUNT(*) FROM sector_observations WHERE hit IS NULL").fetchone()[0]
            resolved_weeks, pairs = conn.execute("SELECT COUNT(DISTINCT day), COUNT(*) FROM sector_observations WHERE hit IS NOT NULL").fetchone()
            result.update(weeks_recorded=weeks, missing_inputs=missing, weeks_resolved=resolved_weeks,
                          resolved=pairs, unresolved=unresolved)
            # interim: a look under docs/AMENDMENT_SEQUENTIAL_READS_20261216.md (src/interim_reads.py)
            if (today >= READ_AFTER or interim) and resolved_weeks >= MIN_WEEKS and pairs >= MIN_PAIRS:
                rows = conn.execute(
                    "SELECT AVG((baseline-hit)*(baseline-hit)), AVG((challenger-hit)*(challenger-hit)) "
                    "FROM sector_observations WHERE hit IS NOT NULL GROUP BY day ORDER BY day"
                ).fetchall()
                gains = [base - challenger for base, challenger in rows]
                ci = block_bootstrap_ci(gains, draws=3000, block=4, seed=91129)
                baseline = float(np.mean([base for base, _ in rows]))
                skill = float(np.mean(gains) / baseline)
                interval = tuple(bound / baseline for bound in ci) if ci else None
                result.update(ready=True, skill=skill, interval=interval, follow_up=bool(ci and ci[0] > 0 and skill >= .01))
    except sqlite3.OperationalError:
        pass
    return result


def load_protocol() -> dict[str, Any]:
    return json.loads(Path(repo_path(PROTOCOL)).read_text(encoding="utf-8"))
