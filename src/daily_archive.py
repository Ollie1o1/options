"""Run only the configured option archive and record its outcome."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from src.chain_archive import DEFAULT_DB, ensure_db
from src.data_quality import holiday_calendar_covers, is_trading_day
from src.maintenance import _run_chain_archive
from src.paths import repo_path

ET = ZoneInfo("America/New_York")


def capture_session(now: dt.datetime) -> Optional[str]:
    eastern = now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)
    day = eastern.date()
    if holiday_calendar_covers(day.year) and is_trading_day(day) and 18 <= eastern.hour < 20:
        return day.isoformat()
    return None


def run(
    *, db_path: str = DEFAULT_DB, clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
    archive: Callable[..., Any] = _run_chain_archive, check: bool = False,
) -> dict[str, Any]:
    now = clock()
    session = capture_session(now)
    if check or session is None:
        return {"status": "check" if check else "outside_window", "session": session,
                "archive": repo_path(db_path), "as_of": now.isoformat()}

    db_path = repo_path(db_path)
    ensure_db(db_path)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        cursor = conn.execute(
            "INSERT INTO archive_runs (session,started_at,status) VALUES (?,?,?)",
            (session, now.isoformat(), "running"),
        )
        run_id = cursor.lastrowid
    result = {"status": "disabled_or_empty", "requested": 0, "covered": 0, "rows": 0, "detail": ""}
    try:
        stats = archive(today=session, db_path=db_path, can_continue=lambda: capture_session(clock()) == session)
        if isinstance(stats, dict):
            result.update(
                status="window_closed" if stats.get("window_closed") else "complete" if stats.get("complete") else "partial",
                requested=int(stats.get("symbols") or 0),
                covered=int(stats.get("already") or 0) + int(stats.get("archived") or 0),
                rows=int(stats.get("rows") or 0),
                detail=", ".join(stats.get("failed") or []),
            )
    except Exception as exc:
        result.update(status="failed", detail=type(exc).__name__)
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE archive_runs SET finished_at=?,status=?,requested=?,covered=?,rows_written=?,detail=? WHERE id=?",
            (clock().isoformat(), result["status"], result["requested"], result["covered"], result["rows"],
             result["detail"], run_id),
        )
    return {**result, "session": session}


def receipt(session: str, *, db_path: str = DEFAULT_DB) -> Optional[tuple[str, Optional[int], Optional[int], str]]:
    uri = Path(repo_path(db_path)).resolve().as_uri() + "?mode=ro"
    try:
        with closing(sqlite3.connect(uri, uri=True)) as conn:
            row = conn.execute(
                "SELECT status,covered,requested,COALESCE(finished_at,started_at) FROM archive_runs "
                "WHERE session=? ORDER BY id DESC LIMIT 1", (session,),
            ).fetchone()
    except sqlite3.OperationalError:
        return None
    return (row[0], row[1], row[2], row[3]) if row else None


def recent_receipts(session: str, *, db_path: str = DEFAULT_DB) -> list[tuple[str, str]]:
    day = dt.date.fromisoformat(session)
    days = [d for d in (day - dt.timedelta(days=i) for i in range(14))
            if holiday_calendar_covers(d.year) and is_trading_day(d)][:5]
    records = []
    for date in days:
        key = date.isoformat()
        saved = receipt(key, db_path=db_path)
        records.append((key, saved[0] if saved else "no receipt"))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the clock and archive location without fetching")
    result = run(check=parser.parse_args().check)
    print(json.dumps(result))
    return int(result["status"] in {"failed", "partial", "window_closed"})


if __name__ == "__main__":
    raise SystemExit(main())
