"""Locked-Study Mission Control: 2027 Unlock Readiness, >24h Capture-Gap Alerts & Read-Script Dry-Run Verifier.

HARD GUARDRAIL (non-negotiable):
  - NEVER reads, computes, summarizes, or returns any locked forward-study returns, PnL, win rates,
    hit rates, or outcomes before each study's registered unlock date.
  - Inspects ONLY file existence, row/line counts, latest capture timestamps, >24h capture gaps,
    preregistration document presence, and dry-run Python import/signature verification of each
    study's read script.
  - Also reads counts-only recorder heartbeats (`src/capture_heartbeats.py`) and the cloud recorder's
    last-night part statuses (`src/cloud_records.py`), each through an allowlist of keys.

Health per study: `OK` (rows fresh), `OK_QUIET` (no fresh rows, but the recorder's heartbeat says it ran in
time, read its universe and fired no signal), `GAP_ALERT` / `MISSING` (neither fresh rows nor a heartbeat that
vouches for the night), `WAITING_DATA` (manual or event-driven study with no rows yet).
"""
from __future__ import annotations

import datetime as dt
import importlib
import inspect
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

from src.capture_heartbeats import heartbeat_path, load_heartbeats
from src.paths import repo_path

LEDGER_PATH = "configs/research_ledger.json"
GAP_THRESHOLD_HOURS: float = 24.0
DAY_ONLY_AT = dt.time(21, 0, tzinfo=dt.timezone.utc)     # the hour assumed for a record that holds only a day
WEEKEND_MARKET_GAP_HOURS: float = 80.0   # Fri 20:00 UTC -> Mon 21:00 UTC (~73h) without false weekend alarms


@dataclass(frozen=True)
class _StudySpec:
    study_id: str
    short_label: str
    archive_rel: str
    kind: str                  # "sqlite" | "jsonl"
    table: str = ""
    ts_col: str = ""
    where_sql: str = ""        # strictly structural filter (e.g., book='shadow'), NEVER outcome filter
    cadence: str = "daily_24_7"  # daily_24_7 | daily_market | weekly | event_driven | manual_fills
    read_module: str = ""
    read_entrypoint: str = ""
    read_command: str = ""
    target_note: str = ""


# Exact structural registry for every LOCKED study in configs/research_ledger.json (tests check they match).
# Strictly count/timestamp columns ONLY — zero return/PnL/outcome columns are ever queried.
LOCKED_STUDY_SPECS: Dict[str, _StudySpec] = {
    "pead-and-revisions": _StudySpec(
        study_id="pead-and-revisions",
        short_label="PEAD_AND_REVISIONS",
        archive_rel="data/estimates_archive.db",
        kind="sqlite",
        table="estimate_snapshots",
        ts_col="snap_date",
        cadence="daily_market",
        read_module="scripts.estimate_revisions_test",
        read_entrypoint="main",
        read_command="python -m scripts.estimate_revisions_test",
        target_note="Non-overlapping 30d estimate revision snapshots",
    ),
    "selector-liquidity-forward": _StudySpec(
        study_id="selector-liquidity-forward",
        short_label="SELECTOR_LIQUIDITY_BASELINE",
        archive_rel="data/selector_study.db",
        kind="sqlite",
        table="entries",
        ts_col="created_at",
        cadence="daily_market",
        read_module="src.selector_study.readout",
        read_entrypoint="build",
        read_command="opt lab selector-readout",
        target_note="Paired selector vs liquid baseline entries",
    ),
    "discover-lens-forward": _StudySpec(
        study_id="discover-lens-forward",
        short_label="DISCOVER_LENS_FORWARD",
        archive_rel="data/lens_forward.db",
        kind="sqlite",
        table="lens_rows",
        ts_col="record_date",
        cadence="daily_market",
        read_module="src.topdown.forward_log",
        read_entrypoint="forward_report",
        read_command="opt discover forward-report",
        target_note="Daily discovery lens picks across 11 lenses",
    ),
    "crypto-crowding-odds-forward": _StudySpec(
        study_id="crypto-crowding-odds-forward",
        short_label="CRYPTO_CROWDING_ODDS",
        archive_rel="data/crypto_crowding_archive.db",
        kind="sqlite",
        table="crypto_daily_snapshot",
        ts_col="snap_date",
        cadence="daily_24_7",
        read_module="src.crypto_desk.crowding_forward",
        read_entrypoint="read",
        read_command="python -m src.crypto_desk.crowding_forward --read",
        target_note="Nightly zero-key BTC/ETH/SOL crowding snapshots",
    ),
    "crypto-liq-map-forward": _StudySpec(
        study_id="crypto-liq-map-forward",
        short_label="CRYPTO_LIQ_MAP_FORWARD",
        archive_rel="data/crypto_market.db",
        kind="sqlite",
        table="liq_map_snapshots",
        ts_col="ts_ms",
        cadence="daily_24_7",
        read_module="src.crypto_desk.liq_map_forward",
        read_entrypoint="read",
        read_command="python -m src.crypto_desk.liq_map_forward read",
        target_note="First daily Levels liquidation map snapshots (>=12 weeks)",
    ),
    "crypto-playbooks-forward": _StudySpec(
        study_id="crypto-playbooks-forward",
        short_label="CRYPTO_PLAYBOOKS_SHADOW",
        archive_rel="data/crypto_paper.db",
        kind="sqlite",
        table="positions",
        ts_col="created_ms",
        where_sql="LOWER(book) = 'shadow'",
        cadence="daily_24_7",
        read_module="src.crypto_desk.playbooks_forward",
        read_entrypoint="read",
        read_command="python -m src.crypto_desk.playbooks_forward read",
        target_note="Shadow book signal rows (>=30 closed over 12 weeks/playbook)",
    ),
    "crypto-pullback-forward": _StudySpec(
        study_id="crypto-pullback-forward",
        short_label="CRYPTO_PULLBACK_FORWARD",
        archive_rel="data/crypto_pullback_forward_log.jsonl",
        kind="jsonl",
        cadence="daily_24_7",
        read_module="src.crypto_desk.pullback_forward",
        read_entrypoint="read",
        read_command="python -m src.crypto_desk.pullback_forward --read",
        target_note="Daily long momentum pullback H2 log (>=30 filled, 12 weeks)",
    ),
    "decision-hub-picks-forward": _StudySpec(
        study_id="decision-hub-picks-forward",
        short_label="DECISION_HUB_PICKS",
        archive_rel="data/pick_log.db",
        kind="sqlite",
        table="picks",
        ts_col="et_date",
        cadence="daily_market",
        read_module="src.decision_hub.pick_log",
        read_entrypoint="forward_report",
        read_command="python -m src.decision_hub.pick_log --report",
        target_note="Weekday Tier 1/2 pick log (>=26 recorded weeks)",
    ),
    "earnings-implied-move-forward": _StudySpec(
        study_id="earnings-implied-move-forward",
        short_label="EARNINGS_IMPLIED_MOVE",
        archive_rel="data/earnings_move_forward_log.jsonl",
        kind="jsonl",
        cadence="event_driven",
        read_module="src.odds.earnings_move_forward",
        read_entrypoint="read",
        read_command="python -m src.odds.earnings_move_forward --read",
        target_note="Pre-earnings straddle implied move observations",
    ),
    "news-volume-odds-forward": _StudySpec(
        study_id="news-volume-odds-forward",
        short_label="NEWS_VOLUME_ODDS",
        archive_rel="data/news_archive.db",
        kind="sqlite",
        table="news_archive",
        ts_col="archived_at",
        cadence="daily_market",
        read_module="src.odds.news_volume_forward",
        read_entrypoint="read",
        read_command="python -m src.odds.news_volume_forward --read",
        target_note="Nightly headline archive + 15-session baseline",
    ),
    "screener-pop-forward": _StudySpec(
        study_id="screener-pop-forward",
        short_label="SCREENER_POP_FORWARD",
        archive_rel="data/pop_forward_log.jsonl",
        kind="jsonl",
        cadence="weekly",
        read_module="src.odds.pop_forward",
        read_entrypoint="read_log",
        read_command="python -m src.odds.pop_forward --read",
        target_note="Weekly screener PoP calibration log from chain archive",
    ),
    "sector-relative-forward": _StudySpec(
        study_id="sector-relative-forward",
        short_label="SECTOR_RELATIVE_FORWARD",
        archive_rel="data/sector_relative_forward.db",
        kind="sqlite",
        table="sector_weeks",
        ts_col="recorded_on",
        cadence="weekly",
        read_module="src.breakout.sector_forward",
        read_entrypoint="progress",
        read_command="opt lab sector-forward",
        target_note="Weekly sector-relative prospective snapshots",
    ),
    "crypto-coin-call": _StudySpec(
        study_id="crypto-coin-call",
        short_label="CRYPTO_COIN_CALL",
        archive_rel="data/crypto_paper.db",
        kind="sqlite",
        table="coin_calls",
        ts_col="logged_ms",
        cadence="weekly",
        read_module="src.crypto_desk.coin_call_forward",
        read_entrypoint="read",
        read_command="python -m src.crypto_desk.coin_call_forward read",
        target_note="Weekly BTC/ETH/SOL trend calls (read 2027-06-01)",
    ),
    "o1-fill-k": _StudySpec(
        study_id="o1-fill-k",
        short_label="O1_FILL_K",
        archive_rel="data/fills.db",
        kind="sqlite",
        table="real_fills",
        ts_col="ts_utc",
        cadence="manual_fills",
        read_module="src.fill_experiment",
        read_entrypoint="o1_fill_verdict",
        read_command="opt lab o1-fills",
        target_note="Real IBKR/Wealthsimple O1 limit fill attempts (target: 20)",
    ),
    "o1-paper-forward": _StudySpec(
        study_id="o1-paper-forward",
        short_label="O1_PAPER_FORWARD",
        archive_rel="data/o1_paper.db",
        kind="sqlite",
        table="weeks",
        ts_col="recorded_utc",
        cadence="weekly",
        read_module="src.o1_paper",
        read_entrypoint="counts",
        read_command="python -m src.o1_paper status",
        target_note="Weekly SPY O1 paper entries (needs 8 closed weeks)",
    ),
    "crypto-trend-paper-forward": _StudySpec(
        study_id="crypto-trend-paper-forward",
        short_label="CRYPTO_TREND_PAPER",
        archive_rel="data/trend_paper.db",
        kind="sqlite",
        table="weeks",
        ts_col="recorded_utc",
        cadence="weekly",
        read_module="src.crypto_desk.trend_paper",
        read_entrypoint="counts",
        read_command="python -m src.crypto_desk.trend_paper status",
        target_note="Weekly long BTC/ETH trend paper weeks (needs 12, 8 with a long)",
    ),
    "crypto-trend-etf-paper-forward": _StudySpec(
        study_id="crypto-trend-etf-paper-forward",
        short_label="CRYPTO_TREND_ETF_PAPER",
        archive_rel="data/trend_etf_paper.db",
        kind="sqlite",
        table="weeks",
        ts_col="recorded_utc",
        cadence="weekly",
        read_module="src.crypto_desk.trend_etf_paper",
        read_entrypoint="counts",
        read_command="python -m src.crypto_desk.trend_etf_paper status",
        target_note="Weekly BTC/ETH trend through IBIT and ETHA, on paper (needs 12, 8 with a position)",
    ),
    "predmarket-options-gap-forward": _StudySpec(
        study_id="predmarket-options-gap-forward",
        short_label="PREDMARKET_OPTIONS_GAP",
        archive_rel="data/predmarket_gap_forward.jsonl",
        kind="jsonl",
        cadence="daily_market",
        read_module="src.odds.predmarket_gap_forward",
        read_entrypoint="read",
        read_command="python -m src.odds.predmarket_gap_forward status",
        target_note="Daily Kalshi macro entropy/shift vs SPY/TLT 5d band complacency (>=12 weeks)",
    ),
    "insider-clusters-edgar-landmines": _StudySpec(
        study_id="insider-clusters-edgar-landmines",
        short_label="INSIDER_EDGAR_LANDMINES",
        archive_rel="data/insider_store.db",
        kind="sqlite",
        table="insider_rollup",
        ts_col="as_of",
        cadence="weekly",
        read_module="src.insider.study_read",
        read_entrypoint="read_study",
        read_command="python -m src.insider.study_read counts",
        target_note="Point-in-time Form 4 insider clusters & EDGAR landmines (>=40 events, >=12 months)",
    ),
    "chain-borrow-skew-velocity-forward": _StudySpec(
        study_id="chain-borrow-skew-velocity-forward",
        short_label="CHAIN_BORROW_SKEW_VELOCITY",
        archive_rel="data/skew_velocity_forward.jsonl",
        kind="jsonl",
        cadence="daily_market",
        read_module="src.odds.skew_velocity_forward",
        read_entrypoint="read_study",
        read_command="python -m src.odds.skew_velocity_forward counts",
        target_note="Nightly option-implied borrow & non-earnings skew/term velocity (>=12 weeks, >=25 flagged/arm)",
    ),
}


def _resolve(rel_path: str, base_dir: Optional[str] = None) -> Path:
    p = Path(rel_path)
    if p.is_absolute():
        return p
    if base_dir:
        return Path(base_dir) / rel_path
    return Path(repo_path(rel_path))


def _parse_ts_utc(raw: Any) -> Optional[dt.datetime]:
    """Parse epoch ms/sec or ISO date/datetime into timezone-aware UTC datetime."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        f = float(raw)
        if f <= 0:
            return None
        sec = f / 1000.0 if f > 1e11 else f
        try:
            return dt.datetime.fromtimestamp(sec, tz=dt.timezone.utc)
        except (OSError, OverflowError, ValueError):
            return None
    s = str(raw).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            # Date-only snapshot (assume end of US market session 21:00 UTC)
            d = dt.date.fromisoformat(s)
            return dt.datetime.combine(d, DAY_ONLY_AT)
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00").replace(" ", "T"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def _inspect_archive_counts_only(spec: _StudySpec, *, base_dir: Optional[str] = None) -> Dict[str, Any]:
    """Strictly inspect file existence, row/line count, and latest capture timestamp ONLY."""
    fp = _resolve(spec.archive_rel, base_dir=base_dir)
    if not fp.is_file():
        return {"exists": False, "row_count": 0, "last_ts": None, "source_note": "Archive file not yet created"}

    if spec.kind == "jsonl":
        count = 0
        last_dt: Optional[dt.datetime] = None
        try:
            with fp.open("r", encoding="utf-8", errors="replace") as fh:
                last_line = ""
                for line in fh:
                    if line.strip():
                        count += 1
                        last_line = line
                if last_line:
                    # Strictly read ONLY timestamp/date keys — NEVER return/outcome keys!
                    try:
                        obj = json.loads(last_line)
                        if isinstance(obj, Mapping):
                            for k in ("ts_utc", "recorded_at", "asof_utc", "asof", "date", "snap_date", "logged_ms", "ts_ms"):
                                if obj.get(k) is not None:
                                    last_dt = _parse_ts_utc(obj.get(k))
                                    if last_dt is not None:
                                        break
                    except ValueError:
                        pass
            if last_dt is None and count > 0:
                last_dt = dt.datetime.fromtimestamp(fp.stat().st_mtime, tz=dt.timezone.utc)
        except OSError:
            return {"exists": True, "row_count": 0, "last_ts": None, "source_note": "Unreadable log file"}
        return {"exists": True, "row_count": count, "last_ts": last_dt, "source_note": f"{count} JSONL row(s)"}

    # SQLite strictly read-only (`?mode=ro`), selecting ONLY COUNT(*) and MAX(ts_col)
    try:
        con = sqlite3.connect(fp.resolve().as_uri() + "?mode=ro", uri=True)
    except sqlite3.Error:
        return {"exists": True, "row_count": 0, "last_ts": None, "source_note": "SQLite unreadable"}

    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if spec.table not in tables:
            return {"exists": True, "row_count": 0, "last_ts": None, "source_note": f"Table `{spec.table}` missing"}
        cols = {r[1] for r in con.execute(f"PRAGMA table_info({spec.table})")}
        where_clause = f" WHERE {spec.where_sql}" if spec.where_sql else ""
        cnt_row = con.execute(f"SELECT COUNT(*) FROM {spec.table}{where_clause}").fetchone()
        cnt = int(cnt_row[0] or 0) if cnt_row else 0
        last_dt = None
        if cnt > 0 and spec.ts_col and spec.ts_col in cols:
            mx_row = con.execute(f"SELECT MAX({spec.ts_col}) FROM {spec.table}{where_clause}").fetchone()
            if mx_row and mx_row[0] is not None:
                last_dt = _parse_ts_utc(mx_row[0])
        if last_dt is None and cnt > 0:
            last_dt = dt.datetime.fromtimestamp(fp.stat().st_mtime, tz=dt.timezone.utc)
        return {"exists": True, "row_count": cnt, "last_ts": last_dt, "source_note": f"{spec.table}: {cnt:,} row(s)"}
    except sqlite3.Error as exc:
        return {"exists": True, "row_count": 0, "last_ts": None, "source_note": f"SQLite error: {type(exc).__name__}"}
    finally:
        con.close()


def verify_read_script_dry_run(module_name: str, entrypoint: str) -> Dict[str, Any]:
    """Dry-run verify that a locked study's read module imports cleanly and exposes its callable entrypoint.

    NEVER executes the entrypoint or reads locked forward returns.
    """
    if not module_name or not entrypoint:
        return {"ok": False, "signature": "", "error": "No read script mapped"}
    try:
        mod = importlib.import_module(module_name)
    except Exception as exc:
        return {"ok": False, "signature": "", "error": f"Import failed: {type(exc).__name__}: {exc}"}
    fn = getattr(mod, entrypoint, None)
    if fn is None or not callable(fn):
        return {"ok": False, "signature": "", "error": f"Entrypoint `{entrypoint}` missing or not callable"}
    try:
        sig = f"{entrypoint}{inspect.signature(fn)}"
    except (TypeError, ValueError):
        sig = f"{entrypoint}(...)"
    return {"ok": True, "signature": sig, "error": None}


def _evaluate_gap_alert(
    spec: _StudySpec,
    *,
    exists: bool,
    row_count: int,
    age_hours: Optional[float],
    now_utc: dt.datetime,
) -> Tuple[bool, str, str]:
    """Return `(gap_alert, health, reason)` with >24h capture-gap alerting."""
    if not exists or row_count == 0:
        if spec.cadence in ("manual_fills", "event_driven"):
            return False, "WAITING_DATA", f"0 rows yet ({spec.cadence.replace('_', ' ')})"
        return True, "MISSING", ("No rows on this computer. The PC, the server or the cloud recorder may hold them; "
                                 "only the machine that runs the schedule can tell")

    if age_hours is None:
        return False, "OK", "Rows present (no timestamp column)"

    if spec.cadence == "manual_fills":
        return False, "OK", f"{row_count} manual attempt(s) logged"

    if spec.cadence == "event_driven":
        if age_hours > 14 * 24.0:
            return True, "GAP_ALERT", f"No event captured in {age_hours / 24.0:.1f}d"
        return False, "OK", f"Last event {age_hours:.0f}h ago"

    if spec.cadence == "weekly":
        if age_hours > 8.5 * 24.0:
            return True, "GAP_ALERT", f"Weekly capture overdue ({age_hours / 24.0:.1f}d since last)"
        return False, "OK", f"Weekly capture fresh ({age_hours / 24.0:.1f}d ago)"

    if spec.cadence == "daily_market":
        # Avoid false alarms over Sat/Sun/Mon morning, while strictly firing >24h on active market days
        is_wknd_bridge = now_utc.weekday() in (5, 6) or (now_utc.weekday() == 0 and now_utc.hour < 22)
        limit_h = WEEKEND_MARKET_GAP_HOURS if is_wknd_bridge else (GAP_THRESHOLD_HOURS + 6.0)
        if age_hours > limit_h:
            return True, "GAP_ALERT", f"Capture gap >24h ({age_hours:.0f}h / {age_hours / 24.0:.1f}d since last session)"
        return False, "OK", f"Fresh ({age_hours:.0f}h ago)"

    # daily_24_7 (crypto)
    if age_hours > GAP_THRESHOLD_HOURS + 2.0:
        return True, "GAP_ALERT", f"24/7 capture gap >24h ({age_hours:.0f}h since last snapshot)"
    return False, "OK", f"Fresh ({age_hours:.0f}h ago)"


def _capture_label(last: Optional[dt.datetime]) -> Optional[str]:
    """When a study last recorded. A record that holds only a day (read as its US close, 21:00 UTC) is shown as that day:
    with the assumed hour, a record made this morning claimed to come from tonight."""
    if last is None:
        return None
    return last.strftime("%Y-%m-%d" if last.timetz() == DAY_ONLY_AT else "%Y-%m-%d %H:%M UTC")


def _age_hours(then: Optional[dt.datetime], now: dt.datetime) -> Optional[float]:
    return round(max(0.0, (now - then).total_seconds() / 3600.0), 1) if then is not None else None


def _heartbeat_view(raw: Any, now: dt.datetime) -> Optional[Dict[str, Any]]:
    """A recorder heartbeat reduced to its allowlisted counts and timestamps."""
    if not isinstance(raw, Mapping):
        return None
    ran = _parse_ts_utc(raw.get("last_run_utc"))
    view: Dict[str, Any] = {
        "last_run_utc": ran.strftime("%Y-%m-%d %H:%M UTC") if ran else None,
        "age_hours": _age_hours(ran, now),
        "signal_date": str(raw["signal_date"])[:10] if isinstance(raw.get("signal_date"), str) else None,
        "source": str(raw["source"])[:12] if isinstance(raw.get("source"), str) else None,
        "complete": raw["complete"] if isinstance(raw.get("complete"), bool) else None,
    }
    for key in ("scanned", "universe", "logged"):
        value = raw.get(key)
        view[key] = int(value) if isinstance(value, int) and not isinstance(value, bool) else None
    return view


def _quiet_night(spec: _StudySpec, beat: Optional[Dict[str, Any]], now: dt.datetime) -> Optional[str]:
    """The reason a study without fresh rows is still healthy, or None when its heartbeat cannot vouch for it.

    It vouches only when it is fresh for the study's cadence, its scan read (nearly) its whole universe, and it fired
    no signal: a run that logged rows the archive no longer shows is a gap, not a quiet night.
    """
    if beat is None or beat["age_hours"] is None or beat["complete"] is not True or (beat["logged"] or 0) != 0:
        return None
    stale, _, _ = _evaluate_gap_alert(spec, exists=True, row_count=1, age_hours=beat["age_hours"], now_utc=now)
    if stale:
        return None
    read = (f"scanned {beat['scanned']}/{beat['universe']}" if beat["scanned"] is not None and beat["universe"]
            else "ran")
    where = f" ({beat['source']})" if beat["source"] else ""
    return f"Ran cleanly {beat['age_hours']:.0f}h ago{where}: {read}, 0 new signals (quiet night)"


_CLOUD_JOBS = (
    ("stocks", "Stocks + estimates", "session", ("chains", "followups", "estimates"),
     ("chain_symbols", "chain_requested", "estimate_symbols"), "daily_market"),
    ("crypto", "Crypto studies", "day", ("crowding", "maps", "pullbacks"), (), "daily_24_7"),
)


def cloud_recorder_health(store: Optional[str] = None, *, now_utc: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """What the `options-data` cloud jobs last reported, as of this PC's last sync. Part statuses and counts only."""
    from src import cloud_records

    now = now_utc or dt.datetime.now(dt.timezone.utc)
    folder = Path(store) if store else cloud_records.default_store()
    configured = (folder / ".git").exists()
    out: Dict[str, Any] = {"configured": configured, "repo": "options-data"}
    for key, label, night_key, parts, counts, cadence in _CLOUD_JOBS:
        job: Dict[str, Any] = {"label": label, "night": None, "parts": {}, "counts": {}, "recorded_at_utc": None,
                               "age_hours": None}
        status: Optional[Dict[str, Any]] = None
        if configured:
            status = cloud_records.store_status(folder) if key == "stocks" else cloud_records.crypto_status(folder)
        if not configured:
            job["health"] = "NOT_SET_UP"
        elif not status:
            job["health"] = "NO_STATUS"
        else:
            night = status.get(night_key)
            job["night"] = str(night)[:10] if isinstance(night, str) else None
            job["parts"] = {p: str(status[p])[:24] for p in parts if isinstance(status.get(p), str)}
            job["counts"] = {c: int(status[c]) for c in counts
                             if isinstance(status.get(c), int) and not isinstance(status.get(c), bool)}
            at = _parse_ts_utc(status.get("recorded_at"))
            job["recorded_at_utc"] = at.strftime("%Y-%m-%d %H:%M UTC") if at else None
            job["age_hours"] = _age_hours(at, now)
            spec = _StudySpec(study_id=f"cloud-{key}", short_label=label, archive_rel="", kind="sqlite", cadence=cadence)
            stale = job["age_hours"] is None or _evaluate_gap_alert(
                spec, exists=True, row_count=1, age_hours=job["age_hours"], now_utc=now)[0]
            if stale:
                job["health"] = "STALE"
            elif any(job["parts"].get(p) != "complete" for p in parts):
                job["health"] = "PARTIAL"
            else:
                job["health"] = "OK"
        out[key] = job
    return out


def build_mission_control(
    *,
    ledger_path: str = LEDGER_PATH,
    base_dir: Optional[str] = None,
    now_utc: Optional[dt.datetime] = None,
    verify_scripts: bool = True,
    heartbeats_path: Optional[str] = None,
    cloud_store: Optional[str] = None,
) -> Dict[str, Any]:
    """Build the Locked-Study Mission Control payload (counts, timestamps & dry-runs ONLY).

    With `base_dir`, heartbeats and the cloud store are read under it too (`data/capture_heartbeats.json`,
    `data/cloud_records`), unless given explicitly.
    """
    now = now_utc or dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    today = now.date()
    if base_dir:
        heartbeats_path = heartbeats_path or str(Path(base_dir) / "data" / "capture_heartbeats.json")
        cloud_store = cloud_store or str(Path(base_dir) / "data" / "cloud_records")
    heartbeats = load_heartbeats(str(heartbeat_path(heartbeats_path)))

    l_path = _resolve(ledger_path, base_dir=base_dir)
    if not l_path.is_file():
        l_path = Path(repo_path(ledger_path))
    ledger = json.loads(l_path.read_text(encoding="utf-8"))
    locked_raw = [s for s in ledger.get("studies", []) if str(s.get("status") or "").upper() == "LOCKED"]
    locked_raw.sort(key=lambda s: (str(s.get("read_date") or "9999-99-99"), str(s.get("id") or "")))

    studies_out: List[Dict[str, Any]] = []
    gap_alerts: List[Dict[str, Any]] = []
    healthy_n = 0
    quiet_n = 0
    missing_n = 0
    waiting_n = 0
    dry_run_ok_n = 0

    for entry in locked_raw:
        sid = str(entry.get("id") or "")
        rd_raw = entry.get("read_date")
        read_date = str(rd_raw)[:10] if rd_raw else None
        days_rem: Optional[int] = None
        if read_date:
            try:
                days_rem = (dt.date.fromisoformat(read_date) - today).days
            except ValueError:
                days_rem = None
        locked_now = (days_rem is None) or (days_rem > 0)
        countdown_lbl = (
            f"{days_rem}d" if (days_rem is not None and days_rem > 0)
            else ("READY TO READ" if (days_rem is not None and days_rem <= 0) else "Sample-gated (20 fills)")
        )

        prereg_name = str(entry.get("prereg") or "")
        prereg_exists = _resolve(f"docs/{prereg_name}", base_dir=base_dir).is_file() or Path(repo_path(f"docs/{prereg_name}")).is_file()

        spec = LOCKED_STUDY_SPECS.get(sid) or _StudySpec(
            study_id=sid,
            short_label=sid.upper().replace("-", "_"),
            archive_rel="",
            kind="sqlite",
            cadence="event_driven",
        )
        cap: Dict[str, Any] = (
            _inspect_archive_counts_only(spec, base_dir=base_dir)
            if spec.archive_rel
            else {"exists": False, "row_count": 0, "last_ts": None, "source_note": "Unmapped archive"}
        )
        last_ts: Optional[dt.datetime] = cap["last_ts"]
        age_hours = _age_hours(last_ts, now)
        gap_alert, health, gap_reason = _evaluate_gap_alert(
            spec,
            exists=bool(cap["exists"]),
            row_count=int(cap["row_count"]),
            age_hours=age_hours,
            now_utc=now,
        )
        beat = _heartbeat_view(heartbeats.get(sid), now)
        if health in ("GAP_ALERT", "MISSING"):
            quiet = _quiet_night(spec, beat, now)
            if quiet:
                gap_alert, health, gap_reason = False, "OK_QUIET", quiet
        if health in ("OK", "OK_QUIET"):
            healthy_n += 1
            quiet_n += health == "OK_QUIET"
        elif health == "MISSING":
            missing_n += 1
        elif health == "WAITING_DATA":
            waiting_n += 1

        if verify_scripts:
            dry = verify_read_script_dry_run(spec.read_module, spec.read_entrypoint)
        else:
            dry = {"ok": bool(spec.read_module and spec.read_entrypoint), "signature": spec.read_entrypoint, "error": None}
        if dry["ok"]:
            dry_run_ok_n += 1

        rec: Dict[str, Any] = {
            "id": sid,
            "label": spec.short_label,
            "question": str(entry.get("question") or ""),
            "prereg": prereg_name,
            "prereg_exists": prereg_exists,
            "read_date": read_date,
            "days_remaining": days_rem,
            "countdown_label": countdown_lbl,
            "locked": locked_now,
            "cadence": spec.cadence,
            "archive_path": spec.archive_rel,
            "archive_exists": bool(cap["exists"]),
            "row_count": int(cap["row_count"]),
            "source_note": str(cap["source_note"]),
            "last_capture_utc": _capture_label(last_ts),
            "age_hours": age_hours,
            "stale_over_24h": bool(age_hours is not None and age_hours > GAP_THRESHOLD_HOURS),
            "gap_alert": gap_alert,
            "health": health,
            "gap_reason": gap_reason,
            "heartbeat": beat,
            "target_note": spec.target_note,
            "read_script": {
                "module": spec.read_module,
                "entrypoint": spec.read_entrypoint,
                "command": spec.read_command,
                "dry_run_ok": bool(dry["ok"]),
                "signature": str(dry["signature"] or ""),
                "error": dry["error"],
            },
        }
        studies_out.append(rec)
        if gap_alert:
            gap_alerts.append({
                "id": sid,
                "label": spec.short_label,
                "read_date": read_date,
                "days_remaining": days_rem,
                "archive_path": spec.archive_rel,
                "age_hours": age_hours,
                "health": health,
                "reason": gap_reason,
            })

    dated = [s for s in studies_out if s["days_remaining"] is not None]
    next_unlock = dated[0] if dated else None

    return {
        "asof_utc": now.strftime("%Y-%m-%d %H:%M UTC"),
        "guardrail_notice": (
            "ZERO-LEAK MODE: Counts, last-capture timestamps, recorder heartbeats, >24h capture-gap alerts, and read-script "
            "dry-run import checks ONLY. No locked forward study returns are ever computed or displayed."
        ),
        "summary": {
            "total_locked": len(studies_out),
            "healthy_count": healthy_n,
            "quiet_count": quiet_n,
            "gap_alert_count": len(gap_alerts),
            "missing_count": missing_n,
            "waiting_count": waiting_n,
            "dry_run_verified_count": dry_run_ok_n,
            "next_unlock_id": next_unlock["id"] if next_unlock else None,
            "next_unlock_label": next_unlock["label"] if next_unlock else None,
            "next_unlock_date": next_unlock["read_date"] if next_unlock else None,
            "next_unlock_days": next_unlock["days_remaining"] if next_unlock else None,
        },
        "gap_alerts": gap_alerts,
        "studies": studies_out,
        "cloud_recorder": cloud_recorder_health(cloud_store, now_utc=now),
    }


__all__ = [
    "GAP_THRESHOLD_HOURS",
    "LOCKED_STUDY_SPECS",
    "build_mission_control",
    "cloud_recorder_health",
    "verify_read_script_dry_run",
]
