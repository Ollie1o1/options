"""Refresh the frozen study universe and advance the two local research records."""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import traceback
from contextlib import closing
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from src.breakout.refresh import completed_session, refresh_universe
from src.breakout import sector_forward
from src.chain_archive import DEFAULT_DB, ensure_db, reap_stale_runs
from src.daily_archive import check_database_path, receipt
from src.maintenance import _selector_study_enabled
from src.paths import repo_path

# How far back an archived session the selector study missed is still captured. The cloud recorder keeps archiving
# while the PC is off, so a session can arrive weeks later, and the study registered every archived session.
SELECTOR_LOOKBACK_DAYS = 60


def run(now: Optional[dt.datetime] = None, *, check: bool = False) -> dict[str, Any]:
    now = now or dt.datetime.now(dt.timezone.utc)
    eastern = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=eastern) if now.tzinfo is None else now.astimezone(eastern)
    day = local.date().isoformat()
    due = 20 <= local.hour < 23 and completed_session(local) == day
    if check:
        from src.selector_study.db import DEFAULT_DB as SELECTOR_DB

        for path in (DEFAULT_DB, sector_forward.PRICES, sector_forward.DATABASE, SELECTOR_DB):
            check_database_path(path)
        return {"status": "check", "session": day if due else None,
                "sector_symbols": len(sector_forward.load_protocol()["members"])}
    if not due:
        return {"status": "outside_window", "session": None}

    from src.selector_study.db import AGREED_SYMBOLS

    protocol = sector_forward.load_protocol()
    selector_enabled = _selector_study_enabled()
    symbols = sorted({"SPY", *protocol["members"], *protocol["members"].values(),
                      *(AGREED_SYMBOLS if selector_enabled else ())})
    price_path = Path(repo_path(sector_forward.PRICES))
    missing = symbols
    if price_path.is_file():
        try:
            with closing(sqlite3.connect(price_path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                missing = [symbol for symbol in symbols if not conn.execute(
                    "SELECT 1 FROM ohlcv WHERE ticker=? AND date=?", (symbol, day),
                ).fetchone()]
        except sqlite3.OperationalError:
            pass
    refresh = refresh_universe(str(price_path), missing, through=day) if missing else {"symbols": {}}
    failures = sum(row["status"] in {"failed", "stale"} for row in refresh.get("symbols", {}).values())
    # The studies are independent: one that breaks is reported as failed and must not cost the others their session.
    result: dict[str, Any] = {"status": "partial" if failures else "recorded", "session": day,
                              "price_failures": failures}
    try:
        result["sector"] = sector_forward.record(day, protocol)
    except Exception as exc:
        result.update(status="failed", sector={"status": "failed"}, detail=f"sector study: {describe(exc)}")
    result["price_cache"] = refresh_price_cache(now)
    # Pick-log amendment 2026-12-03: record tonight's stock picks on the refreshed prices, whether or not anyone
    # opens the finder. Like the studies, a failure is reported and never costs the other records.
    try:
        result["picks"] = record_tonight_picks()
    except Exception as exc:
        note = f"pick record: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), picks="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Screener PoP forward study (docs/PREREG_SCREENER_POP_FORWARD_20261204.md): log the stated odds of each week's
    # origin once its session is complete. Counts only; no outcome is read.
    try:
        result["pop_forward"] = record_pop_forward(local.date())
    except Exception as exc:
        note = f"pop forward: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), pop_forward="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Earnings implied vs. historical move forward study (locked until 2027-06-01).
    try:
        result["earnings_move_forward"] = record_earnings_move_forward(local.date())
    except Exception as exc:
        note = f"earnings move forward: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), earnings_move_forward="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Nightly headline archiver + news-volume forward study (locked until 2027-06-01).
    try:
        result["news_volume_forward"] = record_news_volume_forward(local.date())
    except Exception as exc:
        note = f"news volume forward: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), news_volume_forward="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Nightly equity vol-structure, credit-stress, Kalshi uncertainty & chain-structure archive.
    try:
        result["vol_context"] = record_vol_context(day)
    except Exception as exc:
        note = f"vol context: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), vol_context="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Unified nightly caches: macro_plumbing, macro_rates_cache, fred_cache, vix_latest, radar_cache.
    try:
        caches = refresh_nightly_caches(day)
        result["nightly_caches"] = caches
        failed_caches = [k for k, v in caches.items() if isinstance(v, str) and v.startswith("failed:")]
        if failed_caches:
            note = f"nightly caches failed: {', '.join(failed_caches)}"
            result.update(status=_worse(result["status"], "partial"),
                          detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    except Exception as exc:
        note = f"nightly caches: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), nightly_caches="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Discover lens forward record (docs/PREREG_DISCOVER_LENS_FORWARD_20261125.md), after the caches so the Radar
    # snapshot it reads is tonight's. It was only ever made when the app was opened after 18:00 ET.
    try:
        result["lens_forward"] = lens = record_lens_forward(day)
        if lens.get("status") == "incomplete":
            note = (f"lens forward incomplete ({lens.get('reason', 'unknown')}; "
                    f"{lens.get('lagging_count', 0)} lagging: {', '.join(lens.get('lagging') or ()) or 'none named'})")
            result.update(status=_worse(result["status"], "partial"),
                          detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    except Exception as exc:
        note = f"lens forward: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), lens_forward="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Analyst-estimate snapshot (revisions study, read 2027-01-15). The cloud records it each weekday evening and
    # `main` imported that night before this run; only a session the cloud missed is fetched here.
    try:
        result["estimates_archive"] = estimates = record_estimates_archive(day)
        if estimates.get("status") == "partial":
            note = f"estimates archive partial ({estimates.get('failed', 0)} symbols failed)"
            result.update(status=_worse(result["status"], "partial"),
                          detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    except Exception as exc:
        note = f"estimates archive: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), estimates_archive="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Nightly crypto crowding, L2 depth, Deribit surface & ETF flow forward logger (locked until 2027-06-01).
    try:
        result["crypto_crowding"] = crypto = record_crypto_crowding(now.astimezone(dt.timezone.utc).date())
        broken = [part for part in ("levels", "pullbacks")
                  if isinstance(crypto.get(part), dict) and crypto[part].get("error")]
        if broken:
            note = "; ".join(f"crypto {part}: {crypto[part]['error']}" for part in broken)
            result.update(status=_worse(result["status"], "partial"),
                          detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    except Exception as exc:
        note = f"crypto crowding: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), crypto_crowding="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    # Nightly Catalyst Thesis Engine forward log (point-in-time, counts-only; ring-fenced DB).
    try:
        result["catalyst_theses"] = record_catalyst_theses(local.date())
    except Exception as exc:
        note = f"catalyst theses: {describe(exc)}"
        result.update(status=_worse(result["status"], "partial"), catalyst_theses="failed",
                      detail=f"{result['detail']}; {note}" if result.get("detail") else note)
    if selector_enabled:
        result["selector"], finished = advance_selector(day)
        if not finished:
            result["status"] = _worse(result["status"], "partial")
    # Sequential reads (docs/AMENDMENT_SEQUENTIAL_READS_20261216.md): one look per forward study every two weeks,
    # after the selector capture so its look includes tonight. Decisions and counts only; a failed look is retried by
    # the next run and never marks the capture partial.
    try:
        result["interim_reads"] = record_interim_reads(local.date())
    except Exception as exc:
        result["interim_reads"] = f"failed: {describe(exc)}"
    return result


def advance_selector(day: str, *, db_path: Optional[str] = None) -> tuple[Any, bool]:
    """Capture and mark `day` for the selector study, and any recent archived session it missed.

    Returns the state for the receipt and whether everything due was captured. Each session is captured from its own
    archived quotes with the earnings dates observed that night, so a late capture sees nothing later
    (docs/PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md: the study captures every archived session).
    """
    from src.selector_study.workflow import run as selector_run

    finished = True
    for session in uncaptured_sessions(day, db_path=db_path):
        try:
            late = selector_run(sessions=[session], today=session, earnings=_archived_earnings(session))
            finished &= not _capture_partial(late)
        except Exception:      # an old session must not cost tonight's; it stays uncaptured and is tried again
            finished = False
    capture = receipt(day) if db_path is None else receipt(day, db_path=db_path)
    if not capture or capture[0] != "complete":
        return "waiting_for_archive", False
    study = selector_run(sessions=[day], today=day, earnings=_archived_earnings(day))
    if _capture_partial(study):
        return "capture_partial", False
    return study["readout"]["paired"]["cross"]["resolved_pairs"], finished


def _capture_partial(study: dict[str, Any]) -> bool:
    return any(capture["run_status"] == "partial" for capture in study.get("captures", ()))


def _archived_earnings(day: str) -> dict[str, int]:
    """Days to the next report for each agreed symbol, as the archive saw it on `day`."""
    from src.selector_study.db import AGREED_SYMBOLS
    from src.topdown.expiry_replay import load_archived_earnings

    earnings = {}
    for symbol in AGREED_SYMBOLS:
        event = load_archived_earnings(symbol, day)
        if event:
            earnings[symbol] = (dt.date.fromisoformat(event.day) - dt.date.fromisoformat(day)).days
    return earnings


def uncaptured_sessions(day: str, *, db_path: Optional[str] = None) -> list[str]:
    """Completely archived sessions inside the lookback, before `day` and after the study began, with no finished capture."""
    from src.selector_study.db import DEFAULT_DB as STUDY_DB

    start = (dt.date.fromisoformat(day) - dt.timedelta(days=SELECTOR_LOOKBACK_DAYS)).isoformat()
    try:
        with closing(_read_only(db_path or DEFAULT_DB)) as conn:
            archived = {s for s, in conn.execute(
                "SELECT DISTINCT session FROM archive_runs WHERE status='complete' AND session>=? AND session<?", (start, day))}
        with closing(_read_only(os.environ.get("OPTIONS_SELECTOR_STUDY_DB") or STUDY_DB)) as conn:
            began = conn.execute("SELECT MIN(session) FROM capture_runs").fetchone()[0]
            captured = {s for s, in conn.execute("SELECT DISTINCT session FROM capture_runs WHERE status='complete'")}
    except sqlite3.Error:
        return []
    return sorted(s for s in archived - captured if began is not None and s > began)


def _read_only(path: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(repo_path(path)).resolve().as_uri() + "?mode=ro", uri=True)


def _worse(current: str, other: str) -> str:
    """The more serious of two statuses, so a later partial result cannot hide an earlier failure."""
    order = ("recorded", "partial", "failed")
    return max(current, other, key=order.index)


def describe(exc: BaseException) -> str:
    """The error and the line it came from: the receipt is often all that is left of a scheduled run."""
    frames = traceback.extract_tb(exc.__traceback__)
    where = f" at {Path(frames[-1].filename).name}:{frames[-1].lineno}" if frames else ""
    return f"{type(exc).__name__}: {exc}{where}"


def record_tonight_picks() -> dict[str, int]:
    """The Decision Hub's stock picks for the session, into the pick log (docs/PREREG_DECISION_HUB_PICKS_FORWARD)."""
    from src.decision_hub.pick_log import record_scheduled

    return record_scheduled()


def record_pop_forward(today: dt.date) -> dict[str, int]:
    """The screener PoP forward study's nightly log (stated odds only)."""
    from src.odds.pop_forward import record

    return record(today)


def record_earnings_move_forward(today: dt.date) -> dict[str, int]:
    """Pre-earnings implied-vs-historical move forward log (locked until 2027-06-01)."""
    from src.odds.earnings_move_forward import record

    return record(today)


def record_news_volume_forward(today: dt.date) -> dict[str, int]:
    """Nightly headline archiver and news-volume Odds forward log (locked until 2027-06-01)."""
    from src.odds.news_volume_forward import record

    return record(today)


def record_vol_context(snap_date: str) -> dict[str, Any]:
    """Nightly CBOE VIX curve, FRED credit spreads, Kalshi uncertainty & chain-structure archive."""
    from src.odds.vol_context_archive import record

    return record(snap_date)


def refresh_nightly_caches(day: str, *, ohlcv_db: str = "data/equity_ohlcv.db") -> dict[str, str]:
    """Failure-isolated nightly refresh of macro, rates, VIX, FRED, and unified radar caches.

    Order matters: macro_plumbing + macro_rates + FRED run first so ``vix_latest.json`` and
    ``radar_cache.json`` immediately pick up the freshly updated curve, rates, and vol context.
    """
    from src.paths import load_project_env

    load_project_env()
    statuses: dict[str, str] = {}

    try:
        from src.alpha.macro_plumbing import refresh_macro_plumbing

        plumb = refresh_macro_plumbing()
        statuses["macro_plumbing"] = (
            f"partial:{len(plumb.errors)}_errors" if plumb.errors else "ok"
        )
    except Exception as exc:
        statuses["macro_plumbing"] = f"failed:{type(exc).__name__}"

    try:
        from src.macro_rates import refresh_rates_cache

        snap = refresh_rates_cache()
        has_any = any(
            v is not None
            for v in (snap.dgs10, snap.dgs2, snap.t10y2y, snap.dff, snap.vixcls, snap.dgs3mo)
        )
        statuses["macro_rates"] = f"ok:{snap.source}" if has_any else "empty"
    except Exception as exc:
        statuses["macro_rates"] = f"failed:{type(exc).__name__}"

    try:
        from src.topdown.macro import refresh_fred_cache

        fred_st = refresh_fred_cache()
        ok_n = sum(1 for v in fred_st.values() if v == "ok")
        statuses["fred_cache"] = f"ok:{ok_n}/{len(fred_st)}" if ok_n else "failed:empty"
    except Exception as exc:
        statuses["fred_cache"] = f"failed:{type(exc).__name__}"

    try:
        from src.odds.service import refresh_vix_cache

        vix_pt = refresh_vix_cache()
        statuses["vix_latest"] = f"ok:{vix_pt[1]:.2f}" if vix_pt else "unavailable"
    except Exception as exc:
        statuses["vix_latest"] = f"failed:{type(exc).__name__}"

    try:
        from src.radar.engine import run_radar

        rad = run_radar(ohlcv_db=ohlcv_db)
        statuses["radar_cache"] = f"ok:{len(rad.opportunities)}_opps:{day}"
    except Exception as exc:
        statuses["radar_cache"] = f"failed:{type(exc).__name__}"

    try:
        from src.alpha.policy_feed import refresh_policy_feed

        pf = refresh_policy_feed()
        statuses["policy_feed"] = f"ok:{len(pf.documents)}_docs" if not pf.errors else f"partial:{len(pf.documents)}_docs"
    except Exception as exc:
        statuses["policy_feed"] = f"failed:{type(exc).__name__}"

    return statuses


def record_crypto_crowding(today_utc: dt.date) -> dict[str, Any]:
    """Nightly crowding log, then the Levels liquidation map and the long-pullback scan.

    The same three records `python -m src.crypto_desk.crowding_forward record` and the cloud runner
    (`src/cloud_crypto.py`) make. The map and the scan are each failure-isolated: a broken one is reported in its own
    key and never costs the crowding log or the other.
    """
    from src.crypto_desk import crowding_forward, pullback_forward

    out: dict[str, Any] = dict(crowding_forward.record(today_utc) or {})
    try:
        out["levels"] = crowding_forward.record_levels()
    except Exception as exc:
        out["levels"] = {"error": describe(exc)}
    try:
        out["pullbacks"] = pullback_forward.record(today_utc)
    except Exception as exc:
        out["pullbacks"] = {"error": describe(exc)}
    return out


def record_estimates_archive(day: str, *, db_path: Optional[str] = None, archive: Optional[Any] = None,
                             symbols: Optional[Any] = None, state_path: Optional[str] = None) -> dict[str, Any]:
    """Snapshot analyst estimates for `day` unless the archive already holds that session.

    Runs after the cloud import, so a night recorded on GitHub is never fetched twice. The symbols are the cloud
    job's own (`src/cloud_recorder.estimate_symbols`). Stamped for app startup only when the feed did not die.
    """
    from src import estimates_archive, maintenance

    db = db_path or estimates_archive.DEFAULT_DB
    if Path(db).is_file():
        try:
            with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
                held = conn.execute("SELECT 1 FROM estimate_snapshots WHERE snap_date=? LIMIT 1", (day,)).fetchone()
        except sqlite3.Error:
            held = None
        if held:
            return {"status": "already_recorded"}
    if symbols is None:
        from src.cloud_recorder import estimate_symbols

        symbols = estimate_symbols
    counts = (archive or estimates_archive.archive_symbols)(symbols(), db_path=db, today=day) or {}
    complete = bool(counts.get("complete"))
    if complete:
        path = state_path or maintenance.DEFAULT_STATE_PATH
        state = maintenance.load_state(path)
        state["last_estimates_archive"] = day
        maintenance.save_state(path, state)
    return {"status": "recorded" if complete else "partial", "symbols": int(counts.get("symbols") or 0),
            "with_estimates": int(counts.get("with_estimates") or 0), "failed": int(counts.get("failed") or 0)}


def record_lens_forward(day: str, *, snapshot: Optional[Any] = None, state_path: Optional[str] = None) -> dict[str, Any]:
    """Record the Discover lens lists for the session (docs/PREREG_DISCOVER_LENS_FORWARD_20261125.md).

    Same call and stamp as app startup (`src/maintenance.py`, step 4a-iv); a session already recorded is skipped.
    An archive that has not settled records nothing and names the tickers it is waiting for.
    """
    from src import maintenance

    path = state_path or maintenance.DEFAULT_STATE_PATH
    if maintenance.load_state(path).get("last_lens_snapshot") == day:
        return {"status": "already_recorded"}
    if snapshot is None:
        from src.topdown.forward_log import run_snapshot

        snapshot = run_snapshot
    counts = snapshot(record_date=day, expected_session=day) or {}
    if not counts.get("complete", True):
        return {"status": "incomplete", "reason": str(counts.get("reason") or "unknown"),
                "lagging_count": int(counts.get("lagging_count") or 0), "lagging": list(counts.get("lagging") or [])}
    state = maintenance.load_state(path)
    state["last_lens_snapshot"] = day
    maintenance.save_state(path, state)
    return {"status": "recorded", "lenses": int(counts.get("lenses") or 0),
            "rows_seen": int(counts.get("rows_seen") or 0), "rows_new": int(counts.get("rows_new") or 0)}


def record_interim_reads(today: dt.date) -> dict[str, str]:
    """The looks due tonight under docs/AMENDMENT_SEQUENTIAL_READS_20261216.md, as study -> decision."""
    from src import interim_reads

    return {entry["study"]: entry["decision"] for entry in interim_reads.look(today)}


def record_catalyst_theses(today: dt.date) -> dict[str, Any]:
    """Archive nightly Catalyst Thesis Engine & Cross-Asset Regime snapshots to thesis_forward_log.db."""
    from src.decision_hub.thesis_engine import build_catalyst_theses

    res = build_catalyst_theses(today=today, use_ai=False, log_forward=True)
    fl = res.get("forward_log") or {}
    return {
        "posture": (res.get("regime") or {}).get("posture"),
        "theses_generated": len(res.get("theses") or []),
        "logged_new": int(fl.get("logged_this_call") or 0),
        "total_logged": int(fl.get("total_logged") or 0),
    }


def refresh_price_cache(now: dt.datetime, *, collect: Optional[Any] = None, state_path: Optional[str] = None) -> str:
    """Bring the whole daily price cache up to the completed session, as app startup does.

    Without this the cache only advanced when the app was opened. It shares the startup step's throttle, so
    opening the app later the same evening does not fetch again. A failure never blocks the study records.
    """
    from src import maintenance
    from src.discovery_research import collection

    path = state_path or maintenance.DEFAULT_STATE_PATH
    if not collection.due(maintenance.load_state(path), now):
        return "already_current"
    try:
        counts = (collect or collection.collect)() or {}
    except Exception as exc:  # network, provider or disk; the next run or app startup retries
        return f"failed:{type(exc).__name__}"
    if not counts.get("complete"):
        return "incomplete"
    eastern = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=eastern) if now.tzinfo is None else now.astimezone(eastern)
    state = maintenance.load_state(path)
    state["last_discovery_prices"] = local.date().isoformat()
    maintenance.save_state(path, state)
    return "complete"


def missed_session(local: dt.datetime, db_path: str) -> Optional[str]:
    """The newest completed session whose evening window has closed without a finished research receipt.

    None when there is nothing to finish, a run is still going, or no scheduled job has ever written a receipt here.
    """
    session = completed_session(local)
    if session is None or (session == local.date().isoformat() and local.hour < 23):
        return None
    try:
        with closing(_read_only(db_path)) as conn:
            if not conn.execute("SELECT 1 FROM archive_runs UNION ALL SELECT 1 FROM research_runs LIMIT 1").fetchone():
                return None
            last = conn.execute("SELECT status FROM research_runs WHERE session=? ORDER BY id DESC LIMIT 1", (session,)).fetchone()
    except sqlite3.Error:
        return None
    return None if last and last[0] in ("recorded", "caught_up", "running") else session


def catch_up(session: str, *, db_path: Optional[str] = None) -> dict[str, Any]:
    """Finish what can still be had honestly after a missed evening: the day's prices and the selector capture.

    Both come from dated sources (provider history and the chains saved that evening). Records that only mean
    something when made on the night (picks, theses, news volume, volatility context) stay missing for the session.
    The sector study and the other forward logs catch up in the next evening run by their own rules.
    """
    from src.discovery_research import collection

    notes = ["evening missed; prices and the study capture were recovered later, "
             "same-night records (picks, theses, news volume) were not back-filled"]
    failures: Optional[int] = None
    status = "caught_up"
    try:
        collected = collection.collect() or {}
        rows = ((collected.get("collection") or {}).get("symbols") or {}).values()
        failures = sum(row["status"] in {"failed", "stale"} for row in rows)
        if failures:
            status = "partial"
    except Exception as exc:  # no network yet after a start, provider or disk
        status = "partial"
        notes.append(f"prices: {describe(exc)}")
    result: dict[str, Any] = {"session": session, "price_failures": failures}
    if _selector_study_enabled():
        try:
            result["selector"], finished = advance_selector(session, db_path=db_path)
            if not finished and result["selector"] != "waiting_for_archive":   # chains never saved cannot come back
                status = "partial"
        except Exception as exc:
            status = "partial"
            notes.append(f"selector study: {describe(exc)}")
    return {**result, "status": status, "detail": "; ".join(notes)}


def run_scheduled(now: dt.datetime, *, db_path: str = DEFAULT_DB) -> dict[str, Any]:
    """Keep a receipt even when an evening attempt stops before the study can advance.

    Windows starts a missed run when the computer is next on. Outside the evening window that start finishes the
    missed session instead (`catch_up`).
    """
    eastern = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=eastern) if now.tzinfo is None else now.astimezone(eastern)
    session = local.date().isoformat()
    db_path = repo_path(db_path)
    late = not 20 <= local.hour < 23 or completed_session(local) != session
    if late:
        if not Path(db_path).is_file():
            return {"status": "outside_window", "session": None}
        reap_stale_runs(db_path, now=now, tables=("research_runs",))   # a run cut off by a shutdown is not still going
        missed = missed_session(local, db_path)
        if missed is None:
            return {"status": "outside_window", "session": None}
        session = missed
    ensure_db(db_path)
    reap_stale_runs(db_path, now=now, tables=("research_runs",))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        run_id = conn.execute(
            "INSERT INTO research_runs (session,started_at,status) VALUES (?,?,?)",
            (session, now.isoformat(), "running"),
        ).lastrowid
    try:
        result = catch_up(session, db_path=db_path) if late else run(now)
    except Exception as exc:
        result = {"status": "failed", "session": session, "detail": describe(exc)}
    selector = result.get("selector")
    selector_state = f"{selector} resolved pairs" if isinstance(selector, int) else selector
    with closing(sqlite3.connect(db_path)) as conn, conn:
        conn.execute(
            "UPDATE research_runs SET finished_at=?,status=?,price_failures=?,selector_state=?,detail=? WHERE id=?",
            (dt.datetime.now(dt.timezone.utc).isoformat(), result["status"], result.get("price_failures"),
             selector_state, result.get("detail"), run_id),
        )
    return result


def import_cloud_records() -> None:
    """Bring in the nights recorded on GitHub first, so the studies see every session. Never blocks the job."""
    from src import cloud_records

    try:
        note: Any = cloud_records.sync_and_import()
    except Exception as exc:
        note = f"failed: {describe(exc)}"
    print(json.dumps({"cloud_records": note}))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    try:
        if not check:
            import_cloud_records()
        result = run(check=True) if check else run_scheduled(dt.datetime.now(dt.timezone.utc))
    except (OSError, ValueError, sqlite3.Error) as exc:
        result = {"status": "failed", "session": None, "detail": str(exc)}
    print(json.dumps(result))
    return int(result["status"] in {"partial", "failed"})


if __name__ == "__main__":
    raise SystemExit(main())
