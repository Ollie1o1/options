"""Refresh the frozen study universe and advance the two local research records."""
from __future__ import annotations

import argparse
import datetime as dt
import json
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
    from src.selector_study.workflow import run as selector_run
    from src.topdown.expiry_replay import load_archived_earnings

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
    # Nightly crypto crowding, L2 depth, Deribit surface & ETF flow forward logger (locked until 2027-06-01).
    try:
        result["crypto_crowding"] = record_crypto_crowding(now.astimezone(dt.timezone.utc).date())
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
        capture = receipt(day)
        if not capture or capture[0] != "complete":
            result.update(status=_worse(result["status"], "partial"), selector="waiting_for_archive")
            return result
        earnings = {}
        for symbol in AGREED_SYMBOLS:
            event = load_archived_earnings(symbol, day)
            if event:
                earnings[symbol] = (dt.date.fromisoformat(event.day) - local.date()).days
        study = selector_run(sessions=[day], today=day, earnings=earnings)
        if any(capture["run_status"] == "partial" for capture in study.get("captures", ())):
            result.update(status=_worse(result["status"], "partial"), selector="capture_partial")
        else:
            result["selector"] = study["readout"]["paired"]["cross"]["resolved_pairs"]
    return result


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
    """Nightly BTC/ETH/SOL crowding, L2 depth, Deribit surface & ETF flow forward log."""
    from src.crypto_desk.crowding_forward import record

    return record(today_utc)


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


def run_scheduled(now: dt.datetime, *, db_path: str = DEFAULT_DB) -> dict[str, Any]:
    """Keep a receipt even when an evening attempt stops before the study can advance."""
    eastern = ZoneInfo("America/New_York")
    local = now.replace(tzinfo=eastern) if now.tzinfo is None else now.astimezone(eastern)
    session = local.date().isoformat()
    if not 20 <= local.hour < 23 or completed_session(local) != session:
        return {"status": "outside_window", "session": None}
    db_path = repo_path(db_path)
    ensure_db(db_path)
    reap_stale_runs(db_path, now=now, tables=("research_runs",))
    with closing(sqlite3.connect(db_path)) as conn, conn:
        run_id = conn.execute(
            "INSERT INTO research_runs (session,started_at,status) VALUES (?,?,?)",
            (session, now.isoformat(), "running"),
        ).lastrowid
    try:
        result = run(now)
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    check = parser.parse_args().check
    try:
        result = run(check=True) if check else run_scheduled(dt.datetime.now(dt.timezone.utc))
    except (OSError, ValueError, sqlite3.Error) as exc:
        result = {"status": "failed", "session": None, "detail": str(exc)}
    print(json.dumps(result))
    return int(result["status"] in {"partial", "failed"})


if __name__ == "__main__":
    raise SystemExit(main())
