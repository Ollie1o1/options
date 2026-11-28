"""Read-only session coverage for the daily archive and its paper research jobs."""
from __future__ import annotations

import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

from src.breakout.refresh import completed_session
from src.chain_archive import DEFAULT_DB
from src.data_quality import holiday_calendar_covers, is_trading_day
from src.paths import repo_path


def _read(path: str, queries: dict[str, str], sessions: list[str]) -> tuple[dict, list[str]]:
    results: dict[str, dict] = {}
    missing = []
    uri = Path(repo_path(path)).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for table, query in queries.items():
                if table not in tables:
                    missing.append(table)
                    continue
                rows = conn.execute(query.format(keys=",".join("?" for _ in sessions)), sessions)
                results[table] = {day: values for day, *values in rows}
    except sqlite3.Error:
        return {}, list(queries)
    return results, missing


def capture_health(*, now: dt.datetime | None = None, days: int = 5, chain_db: str = DEFAULT_DB,
                   equity_db: str = "data/equity_ohlcv.db", study_db: str = "data/selector_study.db") -> dict[str, Any]:
    """Check scheduled runs and actual data against completed exchange sessions."""
    latest = completed_session(now)
    report: dict[str, Any] = {"latest_completed_session": latest, "sessions": [], "unavailable_tables": []}
    if not latest or days < 1:
        return report

    day = dt.date.fromisoformat(latest)
    sessions: list[str] = []
    while len(sessions) < days and holiday_calendar_covers(day.year):
        if is_trading_day(day):
            sessions.append(day.isoformat())
        day -= dt.timedelta(days=1)

    archive, absent_a = _read(chain_db, {
        "chain_snapshots": "SELECT snap_date, COUNT(DISTINCT symbol), COUNT(*) FROM chain_snapshots "
                           "WHERE snap_date IN ({keys}) GROUP BY snap_date",
        "archive_runs": "SELECT session, status, covered, requested FROM archive_runs "
                        "WHERE id IN (SELECT MAX(id) FROM archive_runs WHERE session IN ({keys}) GROUP BY session)",
        "research_runs": "SELECT session, status, price_failures, selector_state FROM research_runs "
                         "WHERE id IN (SELECT MAX(id) FROM research_runs WHERE session IN ({keys}) GROUP BY session)",
    }, sessions)
    equity, absent_e = _read(equity_db, {
        "ohlcv": "SELECT date, COUNT(DISTINCT ticker), MAX(ticker='SPY') FROM ohlcv "
                 "WHERE date IN ({keys}) GROUP BY date",
    }, sessions)
    study, absent_s = _read(study_db, {
        "marks": "SELECT mark_session, SUM(status='marked'), SUM(status!='marked' AND status!='settled') FROM marks "
                 "WHERE mark_session IN ({keys}) GROUP BY mark_session",
    }, sessions)
    report["unavailable_tables"] = absent_a + absent_e + absent_s
    for session in sessions:
        archive_run, covered, requested = archive.get("archive_runs", {}).get(session, (None, None, None))
        research_run, price_failures, selector = archive.get("research_runs", {}).get(session, (None, None, None))
        symbols, quotes = archive["chain_snapshots"].get(session, (0, 0)) if "chain_snapshots" in archive else (None, None)
        equity_symbols, spy_close = equity["ohlcv"].get(session, (0, 0)) if "ohlcv" in equity else (None, None)
        marks, gaps = study["marks"].get(session, (0, 0)) if "marks" in study else (None, None)
        report["sessions"].append({
            "session": session, "archive_run": archive_run, "chain_symbols": symbols, "chain_rows": quotes,
            "covered": covered, "requested": requested, "research_run": research_run,
            "equity_symbols": equity_symbols, "spy_session_present": None if spy_close is None else bool(spy_close),
            "price_failures": price_failures, "selector_state": selector,
            "selector_usable_marks": marks, "selector_gaps": gaps,
        })
    return report
