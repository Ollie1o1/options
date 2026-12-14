"""Record tonight's option chains and analyst estimates from a GitHub runner, into a checkout of `options-data`.

Usage: `python -m src.cloud_recorder --store <checkout>`; the workflow in that private repository commits what changed.
It prints counts only. Guide: docs/CLOUD_RECORDING.md.

The result must be what the PC's own evening job would have stored, because the selector and PoP studies choose from
`chain_snapshots`. So the job runs the same code (`src/daily_archive.py`) with the same settings, window and source, and
keeps the expirations the selector study holds (`state/held.json`), which it works out from each night's own quotes.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import tempfile
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Optional

from src import chain_archive, cloud_records as cr, daily_archive, estimates_archive, maintenance
from src.data_quality import holiday_calendar_covers, is_trading_day

HELD = "state/held.json"
EXTRA_SYMBOLS = "state/extra_symbols.json"
FIRST_HOUR = 18     # Eastern; the same start as the PC's evening archive


def _read(store: Path, name: str, default: Any) -> Any:
    try:
        return json.loads((store / name).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _write(store: Path, name: str, value: Any) -> None:
    path = store / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")


def estimate_symbols() -> list[str]:
    """The watchlists plus every archived stock, so a snapshot can clear the revisions study's floor of 40 symbols."""
    return sorted({*estimates_archive.universe(), *maintenance.chain_archive_symbols(ledger=None)})


def study_holdings(chain_db: str, session: str) -> dict[str, list[str]]:
    """Expirations the selector study enters on `session`, from its own capture code. Nothing else is kept."""
    from src.selector_study.capture import capture_session
    from src.selector_study.db import connect

    held: dict[str, list[str]] = {}
    with tempfile.TemporaryDirectory() as folder, closing(connect(os.path.join(folder, "study.db"))) as conn:
        capture_session(conn, session, chain_db=chain_db)
        for symbol, expiration in conn.execute("SELECT DISTINCT symbol, expiration FROM entries ORDER BY symbol, expiration"):
            held.setdefault(str(symbol), []).append(str(expiration))
    return held


def _fetch_earnings(symbols: list[str], db_path: str) -> Any:
    from src.dolt_earnings import refresh_upcoming_earnings_yf

    return refresh_upcoming_earnings_yf(symbols, db_path=db_path)


def _record_chains(store: Path, work: Path, session: str, clock: Callable[[], dt.datetime], fetch_chain: Callable[..., Any],
                   fetch_expiration: Callable[..., Any], fetch_earnings: Callable[..., Any]) -> dict[str, Any]:
    db, earnings_db = str(work / "chains.db"), str(work / "earnings.db")
    chain_archive.ensure_db(db)
    since = (dt.date.fromisoformat(session) - dt.timedelta(days=chain_archive.FOLLOW_DAYS)).isoformat()
    for day, path in cr.night_files(store, cr.CHAINS):
        if since <= day <= session:
            with cr.merging(db, path) as conn:
                cr.merge_chain_day(conn, day)
    held = {symbol: [e for e in expirations if e > session] for symbol, expirations in _read(store, HELD, {}).items()}

    def archive(**window: Any) -> Any:
        cfg = maintenance._chain_archive_settings()
        limits = {"max_dte": int(cfg.get("max_dte", 120)), "moneyness_band": float(cfg.get("moneyness_band", 0.15))}

        def fetch(symbol: str) -> Any:
            return fetch_chain(symbol, keep_expirations=held.get(symbol.upper(), ()), **limits)

        symbols = maintenance.chain_archive_symbols(ledger=None, extra=_read(store, EXTRA_SYMBOLS, []))
        try:
            fetch_earnings(symbols, earnings_db)
        except Exception as exc:      # an unknown date stays unknown; it must not cost the night's quotes
            print(json.dumps({"earnings": type(exc).__name__}))
        return maintenance._run_chain_archive(symbols=symbols, fetcher=fetch, earnings_db=earnings_db,
                                              earnings_source="Yahoo Calendar", **window)

    def follow(day: str, **options: Any) -> Any:
        return chain_archive.archive_followups(day, fetcher=fetch_expiration, **options)

    result = daily_archive.run(db_path=db, clock=clock, archive=archive, followups=follow)
    if maintenance._selector_study_enabled():
        for symbol, expirations in study_holdings(db, session).items():
            held[symbol] = sorted({*held.get(symbol, ()), *expirations})
    _write(store, HELD, {symbol: expirations for symbol, expirations in held.items() if expirations})
    cr.save_chain_day(db, session, store)
    later = result.get("followups") or {}
    unfinished = not later or later.get("stopped") or later.get("failed")
    return {"chains": result["status"], "chain_symbols": result["covered"], "chain_requested": result["requested"],
            "chain_rows": result["rows"], "followups": "partial" if unfinished else "complete",
            "followup_quotes": int(later.get("saved") or 0)}


def _record_estimates(store: Path, work: Path, session: str, now: dt.datetime, fetch: Optional[Callable[..., Any]],
                      pause: float) -> dict[str, Any]:
    db = str(work / "estimates.db")
    cr.estimates_schema(db)
    known = store / cr.KNOWN_ACTIONS
    earlier = [("", known)] if known.exists() else []
    for day, path in [*earlier, *cr.night_files(store, cr.ESTIMATES)]:
        with cr.merging(db, path) as conn:
            cr.merge_estimates(conn, snapshots=day == session)
    counts = estimates_archive.archive_symbols(estimate_symbols(), db_path=db, today=session, fetch=fetch, now=now, pause=pause)
    cr.save_estimates_day(db, session, store)
    return {"estimates": "complete" if counts["complete"] and counts["with_estimates"] else "partial",
            "estimate_symbols": counts["with_estimates"], "estimate_failures": counts["failed"],
            "new_actions": counts["new_actions"]}


def record(store: cr.PathLike, *, clock: Callable[[], dt.datetime] = lambda: dt.datetime.now(dt.timezone.utc),
           fetch_chain: Callable[..., Any] = chain_archive.fetch_yfinance_chain,
           fetch_expiration: Callable[..., Any] = chain_archive.fetch_yfinance_expiration,
           fetch_estimates: Optional[Callable[..., Any]] = None, fetch_earnings: Callable[..., Any] = _fetch_earnings,
           pause: float = 0.5) -> dict[str, Any]:
    """Record whatever tonight still lacks. Safe to run again: a finished part is never fetched twice."""
    folder = Path(store)
    local = clock().astimezone(daily_archive.ET)
    day = local.date()
    if not (holiday_calendar_covers(day.year) and is_trading_day(day) and local.hour >= FIRST_HOUR):
        return {"status": "outside_window", "session": None}
    session = day.isoformat()
    saved = _read(folder, cr.STATUS_FILE, {})
    night = saved if saved.get("session") == session else {"session": session}
    if all(night.get(part) == "complete" for part in ("chains", "followups", "estimates")):
        return {**night, "status": "already_recorded"}
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        if daily_archive.capture_session(clock()) == session and {night.get("chains"), night.get("followups")} != {"complete"}:
            night.update(_record_chains(folder, work, session, clock, fetch_chain, fetch_expiration, fetch_earnings))
        elif night.get("chains") is None:
            night["chains"] = "window_closed"
        if night.get("estimates") != "complete":
            night.update(_record_estimates(folder, work, session, clock(), fetch_estimates, pause))
    night["recorded_at"] = clock().astimezone(dt.timezone.utc).isoformat(timespec="seconds")
    _write(folder, cr.STATUS_FILE, night)
    return {**night, "status": "recorded"}


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--store", required=True, help="Checkout of the private options-data repository")
    result = record(parser.parse_args(argv).store)
    print(json.dumps(result))
    unfinished = result["status"] == "recorded" and not (result.get("chains") == result.get("estimates") == "complete")
    return int(unfinished)      # GitHub emails the owner about a failed run


if __name__ == "__main__":
    raise SystemExit(main())
