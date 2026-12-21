"""Always-on server, forward-clock & Jan-15 revisions readiness check (`opt lab server-check`).

Designed to work cleanly both BEFORE and AFTER the Linux server in `docs/SERVER.md` is rented:
  - Reports whether `logs/server/` is active or still pending deployment.
  - Checks forward paper study clocks (`o1_paper` starting 2026-12-21, `trend_paper` starting 2026-12-20)
    — COUNTS ONLY, never returns.
  - Verifies `data/estimates_archive.db` has >=4 snapshots spaced >=21 days apart for the 2027-01-15
    `pead-and-revisions` read (so the Mac/PC merge never comes up short).
  - Checks off-site backup (`server_backup`), cloud sync (`cloud_records`), crontab presence,
    and disk space, then emits concrete next actions.
"""
from __future__ import annotations

import datetime as dt
import os
import shutil
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.paths import repo_path


def _check_estimates_spacing(
    estimates_db: str = "data/estimates_archive.db",
    *,
    min_spacing_days: int = 21,
    min_snapshots: int = 4,
) -> Dict[str, Any]:
    """Count non-overlapping estimate snapshots spaced >=21d apart for the 2027-01-15 revisions read."""
    full = Path(repo_path(estimates_db))
    if not full.is_file():
        return {
            "exists": False,
            "total_dates": 0,
            "spaced_dates": [],
            "spaced_count": 0,
            "needed": min_snapshots,
            "ready_for_jan15": False,
        }
    dates: List[str] = []
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
        try:
            rows = con.execute(
                "SELECT snap_date, COUNT(DISTINCT symbol) FROM estimate_snapshots GROUP BY snap_date ORDER BY snap_date"
            ).fetchall()
            dates = [str(r[0])[:10] for r in rows if r and r[0] and int(r[1] or 0) >= 30]
        finally:
            con.close()
    except sqlite3.Error:
        dates = []

    spaced: List[str] = []
    last_d: Optional[dt.date] = None
    for ds in dates:
        try:
            cur = dt.date.fromisoformat(ds)
        except ValueError:
            continue
        if last_d is None or (cur - last_d).days >= min_spacing_days:
            spaced.append(ds)
            last_d = cur

    return {
        "exists": True,
        "total_dates": len(dates),
        "latest_date": dates[-1] if dates else None,
        "spaced_dates": spaced,
        "spaced_count": len(spaced),
        "needed": min_snapshots,
        "ready_for_jan15": len(spaced) >= min_snapshots,
    }


def _check_server_logs(log_dir: str = "logs/server") -> Dict[str, Any]:
    full = Path(repo_path(log_dir))
    if not full.is_dir():
        return {"deployed": False, "log_files": 0, "latest_mtime_utc": None}
    files = sorted(
        (p for p in full.glob("*.log") if p.is_file()),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not files:
        return {"deployed": False, "log_files": 0, "latest_mtime_utc": None}
    newest = dt.datetime.fromtimestamp(files[0].stat().st_mtime, tz=dt.timezone.utc)
    return {
        "deployed": True,
        "log_files": len(files),
        "latest_file": files[0].name,
        "latest_mtime_utc": newest.strftime("%Y-%m-%d %H:%M UTC"),
    }


def build_server_check(
    *,
    today: Optional[dt.date] = None,
    estimates_db: str = "data/estimates_archive.db",
    server_log_dir: str = "logs/server",
    o1_db: Optional[str] = None,
    trend_db: Optional[str] = None,
    fills_db: Optional[str] = None,
) -> Dict[str, Any]:
    """Build complete zero-leak readiness report for the server, paper clocks, and Jan 15 read."""
    cur_d = today or dt.date.today()
    now_utc = (dt.datetime.now(dt.timezone.utc) if today is None
               else dt.datetime.combine(today, dt.time(17, 0), tzinfo=dt.timezone.utc))
    try:
        from src.o1_paper import entry_window_text

        o1_next = entry_window_text(now_utc)
    except Exception:
        o1_next = "the 20 minutes before the week's last close"
    srv = _check_server_logs(server_log_dir)
    est = _check_estimates_spacing(estimates_db)
    crontab_exists = Path(repo_path("scripts/server/crontab.txt")).is_file()
    free_gb = round(shutil.disk_usage(repo_path(".")).free / (1024 ** 3), 2)

    o1_counts: Dict[str, Any] = {}
    try:
        from src.o1_paper import counts as o1_status

        o1_counts = o1_status(db_path=o1_db)
    except Exception:
        o1_counts = {"entered": 0, "closed": 0, "min_weeks": 8}

    trend_counts: Dict[str, Any] = {}
    try:
        from src.crypto_desk.trend_paper import counts as trend_status

        trend_counts = trend_status(db_path=trend_db)
    except Exception:
        trend_counts = {"weeks": 0, "long_weeks": 0, "min_weeks": 12}

    o1_fills: Dict[str, Any] = {}
    try:
        from src.fill_experiment import DEFAULT_FILLS_DB, o1_fill_verdict

        v = o1_fill_verdict(db_path=fills_db or DEFAULT_FILLS_DB)
        o1_fills = {"filled": int(v.get("filled") or 0), "needed": int(v.get("needed") or 20), "verdict": v.get("verdict")}
    except Exception:
        o1_fills = {"filled": 0, "needed": 20, "verdict": "COLLECTING"}

    cloud_ok = False
    try:
        from src import cloud_records

        cloud_ok = bool(cloud_records.store_status())
    except Exception:
        cloud_ok = False

    next_steps: List[str] = []
    if not srv["deployed"]:
        next_steps.append(
            "Always-on server not running on this host yet (docs/SERVER.md). Until it is, one computer has to run the paper studies. "
            f"O1: `python -m src.o1_paper record`, next window {o1_next}; a missed week is never back-filled. "
            "BTC/ETH trend: `python -m src.crypto_desk.trend_paper record` and `python -m src.crypto_desk.trend_etf_paper record`, "
            "any time after Sunday 19:00 ET; both catch up late weeks themselves."
        )
    if est["ready_for_jan15"]:
        next_steps.append(
            f"Estimates archive READY for 2027-01-15 revisions read ({est['spaced_count']}/{est['needed']} spaced snapshots: {', '.join(est['spaced_dates'])}). Preserve/merge `data/estimates_archive.db` when moving to the server."
        )
    else:
        next_steps.append(
            f"Estimates archive short for 2027-01-15 ({est['spaced_count']}/{est['needed']} snapshots >=21d apart) — merge Mac & Windows `estimates_archive.db` via `scripts/server/merge_estimates.py`."
        )
    if int(o1_fills.get("filled") or 0) < int(o1_fills.get("needed") or 20):
        next_steps.append(
            f"O1 real-fill unlock at {o1_fills['filled']}/{o1_fills['needed']} — run `opt notify --o1-window --dry-run` during 11:30–13:30 or 15:15–15:50 ET to log fills at k <= 0.35."
        )
    if not cloud_ok:
        next_steps.append(
            "Cloud recorder backup not synced locally — set up `opt lab cloud-sync --setup URL` (docs/CLOUD_RECORDING.md) for nightly redundancy."
        )

    days_to_jan15 = (dt.date(2027, 1, 15) - cur_d).days
    return {
        "as_of": cur_d.isoformat(),
        "server": srv,
        "crontab_ready": crontab_exists,
        "cloud_sync_configured": cloud_ok,
        "disk_free_gb": free_gb,
        "estimates_jan15": {**est, "days_until_read": days_to_jan15},
        "paper_clocks": {
            "o1_paper": {
                "start_date": "2026-12-21",
                "entered": int(o1_counts.get("entered") or 0),
                "closed": int(o1_counts.get("closed") or 0),
                "needed_closed": int(o1_counts.get("min_weeks") or 8),
            },
            "crypto_trend_paper": {
                "start_date": "2026-12-20",
                "weeks": int(trend_counts.get("weeks") or 0),
                "long_weeks": int(trend_counts.get("long_weeks") or 0),
                "needed_weeks": int(trend_counts.get("min_weeks") or 12),
            },
            "o1_real_fills": o1_fills,
        },
        "next_steps": next_steps,
    }
