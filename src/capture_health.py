"""Read-only session coverage for the daily archive and its paper research jobs.

Each completed exchange session is classified separately for four failure kinds, so a quiet
scheduler is never mistaken for a provider outage and a provider outage is never mistaken for an
unusable exit quote:

- ``skipped_job``: the chain or research job left no receipt after its evening window closed.
- ``provider_failure``: a job or a symbol attempt recorded an error, an empty response or a feed outage.
- ``missing_stock_prices``: the daily price cache lacks the session (or symbols), or archived option rows lack
  the stock price recorded with the quote.
- ``unusable_exit_quote``: a contract that was usable on the previous archived session and is still open was not
  re-captured, or was captured without a two-sided quote, so a paper exit on this session cannot be marked.
"""
from __future__ import annotations

import copy
import datetime as dt
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional
from zoneinfo import ZoneInfo

from src.breakout.refresh import completed_session
from src.chain_archive import DEFAULT_DB, quote_tables
from src.data_quality import holiday_calendar_covers, is_trading_day
from src.equity_playbooks.backtest import OHLCV_TICKERS_CTE
from src.paths import repo_path
from src.stamped_cache import StampedCache

ET = ZoneInfo("America/New_York")
# Last hour (Eastern) at which each scheduled job may still write its receipt for the session.
JOB_WINDOW_CLOSES = {"chain": 20, "research": 23}
ISSUES = ("skipped_job", "provider_failure", "missing_stock_prices", "unusable_exit_quote")
ISSUE_LABELS = {
    "skipped_job": "Skipped job", "provider_failure": "Provider failure",
    "missing_stock_prices": "Missing stock prices", "unusable_exit_quote": "Unusable exit quote",
}
_PROVIDER_ATTEMPTS = ("error", "feed_down", "no_rows")
_TWO_SIDED = "{t}.bid > 0 AND {t}.ask >= {t}.bid AND {t}.ask < 1e308"


def _connect(path: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(repo_path(path)).resolve().as_uri() + "?mode=ro", uri=True)


def _read(path: str, queries: dict[str, str], sessions: list[str]) -> tuple[dict, list[str]]:
    results: dict[str, dict] = {}
    missing = []
    try:
        with closing(_connect(path)) as conn:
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


_EXIT_CACHE = StampedCache(max_age_s=3600.0)
# The archive is indexed by (symbol, snap_date), not by date alone: stepping through the symbols turns each
# "all contracts of one day" question into index seeks instead of a read of the whole file.
_SYMBOLS = ("WITH RECURSIVE s(symbol) AS (SELECT MIN(symbol) FROM {t} UNION ALL "
            "SELECT (SELECT MIN(symbol) FROM {t} WHERE symbol > s.symbol) FROM s WHERE s.symbol IS NOT NULL) ")


def _exit_quotes(chain_db: str, sessions: list[str]) -> dict[str, dict[str, Any]]:
    """For each captured session, re-check contracts that were usable on the previous archived session.

    A pure function of the archive file, so it is reused until the file changes (one self-join per session;
    the desk asks for it on every page load).
    """
    return copy.deepcopy(_EXIT_CACHE.get(("exit", chain_db, tuple(sessions)), (chain_db,),
                                         lambda: _exit_quotes_uncached(chain_db, sessions)))


def _exit_quotes_uncached(chain_db: str, sessions: list[str]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    try:
        with closing(_connect(chain_db)) as conn:
            if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='chain_snapshots'").fetchone():
                return out
            later = {f"later{i}": table for i, table in enumerate(quote_tables(conn))}
            for session in sessions:
                archived, previous = conn.execute(
                    _SYMBOLS.format(t="chain_snapshots")
                    + "SELECT MAX(EXISTS (SELECT 1 FROM chain_snapshots c WHERE c.symbol=s.symbol AND c.snap_date=:session)), "
                      "MAX((SELECT MAX(snap_date) FROM chain_snapshots c WHERE c.symbol=s.symbol AND c.snap_date<:session)) FROM s",
                    {"session": session}).fetchone()
                if not archived:
                    continue
                if previous is None:
                    out[session] = {"previous": None, "checked": 0, "not_recaptured": 0, "one_sided": 0}
                    continue
                # A later quote counts whether the nightly selection kept the contract or a follow-up re-quoted it.
                joins = " ".join(f"LEFT JOIN {table} {alias} ON {alias}.contract=entry.contract AND {alias}.snap_date=:session"
                                 for alias, table in later.items())
                found = " OR ".join(f"{alias}.contract IS NOT NULL" for alias in later)
                usable = " OR ".join(f"COALESCE({_TWO_SIDED.format(t=alias)}, 0)" for alias in later)
                checked = missing = one_sided = 0
                for table in later.values():
                    n, lost, weak = conn.execute(
                        f"{_SYMBOLS.format(t=table)}SELECT COUNT(*), COALESCE(SUM(NOT ({found})), 0), COALESCE(SUM(({found}) AND NOT ({usable})), 0) "
                        f"FROM s CROSS JOIN {table} entry ON entry.symbol=s.symbol AND entry.snap_date=:previous {joins} "
                        f"WHERE entry.expiration>:session "
                        f"AND {_TWO_SIDED.format(t='entry')}", {"session": session, "previous": previous},
                    ).fetchone()
                    checked, missing, one_sided = checked + n, missing + lost, one_sided + weak
                out[session] = {"previous": previous, "checked": checked, "not_recaptured": missing, "one_sided": one_sided}
    except sqlite3.Error:
        return {}
    return out


def _window_closed(session: str, job: str, now: dt.datetime) -> bool:
    local = now.replace(tzinfo=ET) if now.tzinfo is None else now.astimezone(ET)
    closes = dt.datetime.combine(dt.date.fromisoformat(session), dt.time(JOB_WINDOW_CLOSES[job]), ET)
    return local >= closes


def _parse_started(ts: Optional[str]) -> Optional[dt.datetime]:
    if not ts:
        return None
    try:
        parsed = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=ET).astimezone(dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _job_state(
    status: Optional[str],
    *,
    table_present: bool,
    closed: bool,
    started_at: Optional[str] = None,
    now: Optional[dt.datetime] = None,
    stale_minutes: int = 60,
) -> str:
    if status == "running":
        if closed:
            return "stale_running"
        st_utc = _parse_started(started_at)
        if st_utc is not None and now is not None:
            now_utc = now.replace(tzinfo=ET).astimezone(dt.timezone.utc) if now.tzinfo is None else now.astimezone(dt.timezone.utc)
            if (now_utc - st_utc).total_seconds() >= stale_minutes * 60:
                return "stale_running"
        return "running"
    if status is not None:
        return status
    if not closed:
        return "pending"
    return "no_receipt" if table_present else "never_scheduled"


def classify(row: dict[str, Any], *, expected_equity: Optional[int]) -> dict[str, list[str]]:
    """Return ``{issue: [plain reasons]}`` for one session row."""
    issues: dict[str, list[str]] = {}

    def add(kind: str, reason: str) -> None:
        issues.setdefault(kind, []).append(reason)

    for job, label in (("chain_job", "Chain job"), ("research_job", "Research job")):
        if row[job] in ("no_receipt", "never_scheduled"):
            note = " (no receipt has ever been written)" if row[job] == "never_scheduled" else ""
            if job == "chain_job" and row.get("chain_symbols"):
                note += f"; {row['chain_symbols']} symbols were saved by an unscheduled run"
            add("skipped_job", f"{label} left no receipt{note}")
    if row["chain_job"] == "failed":
        add("provider_failure", "Chain job failed" + (f": {row['chain_detail']}" if row.get("chain_detail") else ""))
    elif row["chain_job"] in ("stale_running", "interrupted"):
        detail = f": {row['chain_detail']}" if row.get("chain_detail") else " (never finished)"
        add("provider_failure", f"Chain job {row['chain_job']}{detail}")
    elif row["chain_job"] in ("partial", "window_closed") and row.get("chain_detail"):
        add("provider_failure", f"Chain symbols not saved: {row['chain_detail']}")
    if row["research_job"] == "caught_up":
        add("skipped_job", "Research job missed its evening" + (f": {row['research_detail']}" if row.get("research_detail") else ""))
    if row["research_job"] == "failed":
        add("provider_failure", "Research job failed" + (f": {row['research_detail']}" if row.get("research_detail") else ""))
    elif row["research_job"] in ("stale_running", "interrupted"):
        detail = f": {row['research_detail']}" if row.get("research_detail") else " (never finished)"
        add("provider_failure", f"Research job {row['research_job']}{detail}")
    failed_attempts = {status: n for status, n in (row.get("attempts") or {}).items() if status in _PROVIDER_ATTEMPTS and n}
    if failed_attempts:
        add("provider_failure", "Symbol attempts · " + ", ".join(f"{n} {status}" for status, n in sorted(failed_attempts.items())))

    if row["equity_symbols"] is not None:
        if not row["spy_session_present"]:
            add("missing_stock_prices", "SPY daily bar missing")
        if expected_equity and row["equity_symbols"] < expected_equity:
            add("missing_stock_prices", f"{expected_equity - row['equity_symbols']} of {expected_equity} daily bars missing")
    if row.get("price_failures"):
        add("missing_stock_prices", f"Research refresh reported {row['price_failures']} price failures")
    if row.get("chain_rows_without_spot"):
        add("missing_stock_prices", f"{row['chain_rows_without_spot']} option rows saved without a stock price")

    exits = row.get("exit_quotes") or {}
    if exits.get("not_recaptured") or exits.get("one_sided"):
        add("unusable_exit_quote", f"{exits['not_recaptured']} not re-captured, {exits['one_sided']} without a two-sided "
                                   f"quote, of {exits['checked']} open contracts from {exits['previous']}")
    if row.get("selector_gaps"):
        add("unusable_exit_quote", f"{row['selector_gaps']} selector-study marks unpriceable or missing")
    return issues


def capture_health(*, now: dt.datetime | None = None, days: int = 5, chain_db: str = DEFAULT_DB,
                   equity_db: str = "data/equity_ohlcv.db", study_db: str = "data/selector_study.db") -> dict[str, Any]:
    """Check scheduled runs and actual data against completed exchange sessions."""
    from src.equity_playbooks.universe import DELISTED_OR_ACQUIRED

    now = now or dt.datetime.now(dt.timezone.utc)
    latest = completed_session(now)
    report: dict[str, Any] = {"latest_completed_session": latest, "sessions": [], "unavailable_tables": [],
                              "coverage": {}, "verified_sessions": [], "first_receipt": None}
    if not latest or days < 1:
        return report

    day = dt.date.fromisoformat(latest)
    sessions: list[str] = []
    while len(sessions) < days and holiday_calendar_covers(day.year):
        if is_trading_day(day):
            sessions.append(day.isoformat())
        day -= dt.timedelta(days=1)
    if not sessions:
        return report

    archive, absent_a = _read(chain_db, {
        "chain_snapshots": "SELECT snap_date, COUNT(DISTINCT symbol), COUNT(*), "
                           "SUM(spot IS NULL OR spot <= 0) FROM chain_snapshots "
                           "WHERE snap_date IN ({keys}) GROUP BY snap_date",
        "archive_runs": "SELECT session, status, covered, requested, detail, started_at FROM archive_runs "
                        "WHERE id IN (SELECT MAX(id) FROM archive_runs WHERE session IN ({keys}) GROUP BY session)",
        "research_runs": "SELECT session, status, price_failures, selector_state, detail, started_at FROM research_runs "
                         "WHERE id IN (SELECT MAX(id) FROM research_runs WHERE session IN ({keys}) GROUP BY session)",
        "archive_attempts": "SELECT snap_date, GROUP_CONCAT(status || ':' || n) FROM ("
                            "SELECT snap_date, status, COUNT(*) AS n FROM archive_attempts "
                            "WHERE snap_date IN ({keys}) GROUP BY snap_date, status) GROUP BY snap_date",
    }, sessions)
    delisted_sql = ",".join(f"'{s}'" for s in sorted(DELISTED_OR_ACQUIRED))
    delisted_clause = f"AND UPPER(o.ticker) NOT IN ({delisted_sql})" if delisted_sql else ""
    # Keyed lookups per ticker (OHLCV_TICKERS_CTE) give the same counts as filtering `ohlcv` by date, which
    # has no index and scanned every bar: about 1 s per call on the 6M-bar archive, now about 15 ms.
    equity, absent_e = _read(equity_db, {
        "ohlcv": OHLCV_TICKERS_CTE + "SELECT o.date, COUNT(DISTINCT o.ticker), MAX(o.ticker='SPY') "
                 "FROM t CROSS JOIN ohlcv o ON o.ticker = t.tk AND o.date IN ({keys}) "
                 f"WHERE 1 {delisted_clause} GROUP BY o.date",
    }, sessions)
    study, absent_s = _read(study_db, {
        "marks": "SELECT mark_session, SUM(status='marked'), SUM(status!='marked' AND status!='settled') FROM marks "
                 "WHERE mark_session IN ({keys}) GROUP BY mark_session",
    }, sessions)
    report["unavailable_tables"] = absent_a + absent_e + absent_s
    exits = _exit_quotes(chain_db, sessions)
    try:
        with closing(_connect(chain_db)) as conn:
            firsts = [conn.execute(f"SELECT MIN(session) FROM {table}").fetchone()[0]
                      for table in ("archive_runs", "research_runs") if table not in absent_a]
        report["first_receipt"] = min((day for day in firsts if day), default=None)
    except sqlite3.Error:
        pass

    expected_equity = None
    if "ohlcv" in equity:
        try:
            with closing(_connect(equity_db)) as conn:
                start = (dt.date.fromisoformat(sessions[-1]) - dt.timedelta(days=30)).isoformat()
                expected_equity = conn.execute(
                    OHLCV_TICKERS_CTE + "SELECT MAX(n) FROM (SELECT COUNT(DISTINCT o.ticker) AS n "
                    "FROM t CROSS JOIN ohlcv o ON o.ticker = t.tk AND o.date BETWEEN ? AND ? "
                    f"WHERE 1 {delisted_clause} GROUP BY o.date)",
                    (start, latest),
                ).fetchone()[0]
        except sqlite3.Error:
            pass

    coverage: dict[str, dict[str, Any]] = {kind: {"sessions": 0, "dates": []} for kind in ISSUES}
    for session in sessions:
        archive_run, covered, requested, chain_detail, chain_started = archive.get("archive_runs", {}).get(session, (None,) * 5)
        research_run, price_failures, selector, research_detail, research_started = archive.get("research_runs", {}).get(session, (None,) * 5)
        symbols, quotes, no_spot = archive["chain_snapshots"].get(session, (0, 0, 0)) if "chain_snapshots" in archive else (None, None, None)
        equity_symbols, spy_close = equity["ohlcv"].get(session, (0, 0)) if "ohlcv" in equity else (None, None)
        marks, gaps = study["marks"].get(session, (0, 0)) if "marks" in study else (None, None)
        attempts = {}
        for part in (archive.get("archive_attempts", {}).get(session, ("",))[0] or "").split(","):
            if ":" in part:
                status, n = part.rsplit(":", 1)
                attempts[status] = int(n)
        row = {
            "session": session, "archive_run": archive_run, "chain_symbols": symbols, "chain_rows": quotes,
            "covered": covered, "requested": requested, "research_run": research_run,
            "equity_symbols": equity_symbols, "spy_session_present": None if spy_close is None else bool(spy_close),
            "price_failures": price_failures, "selector_state": selector,
            "selector_usable_marks": marks, "selector_gaps": gaps,
            "chain_job": _job_state(archive_run, table_present="archive_runs" not in absent_a,
                                    closed=_window_closed(session, "chain", now),
                                    started_at=chain_started, now=now),
            "research_job": _job_state(research_run, table_present="research_runs" not in absent_a,
                                       closed=_window_closed(session, "research", now),
                                       started_at=research_started, now=now),
            "chain_detail": chain_detail or None, "research_detail": research_detail or None,
            "attempts": attempts, "chain_rows_without_spot": int(no_spot or 0),
            "exit_quotes": exits.get(session),
        }
        row["issues"] = classify(row, expected_equity=expected_equity)
        pending = any(st in ("pending", "running") for st in (row["chain_job"], row["research_job"]))
        row["state"] = "issues" if row["issues"] else "pending" if pending else "verified"
        if row["state"] == "verified":
            report["verified_sessions"].append(session)
        for kind in row["issues"]:
            coverage[kind]["sessions"] += 1
            coverage[kind]["dates"].append(session)
        report["sessions"].append(row)
    coverage["unusable_exit_quote"]["contracts"] = sum(
        (row["exit_quotes"] or {}).get("not_recaptured", 0) + (row["exit_quotes"] or {}).get("one_sided", 0)
        for row in report["sessions"])
    coverage["unusable_exit_quote"]["checked"] = sum((row["exit_quotes"] or {}).get("checked", 0) for row in report["sessions"])
    report["coverage"] = coverage
    report["expected_equity_symbols"] = expected_equity
    return report


def pipe_status(report: dict[str, Any]) -> dict[str, Any]:
    """Summarize a capture-health report as a pipeline light.

    Sessions before the scheduler's first receipt are ignored, so installing the scheduler does not raise an
    alert for days it never covered. One session with issues is WARN; two or more is STALE, which the morning
    dispatch reports as a pipeline that needs attention.
    """
    first = report.get("first_receipt")
    as_of = report.get("latest_completed_session") or ""
    if first is None:
        return {"status": "WARN", "detail": "scheduler has not written a receipt yet", "as_of": as_of}
    rows = [row for row in report.get("sessions", []) if row["session"] >= first]
    flagged = [row for row in rows if row["state"] == "issues"]
    if not flagged:
        verified = sum(row["state"] == "verified" for row in rows)
        return {"status": "OK", "detail": f"{verified} of {len(rows)} sessions verified", "as_of": as_of}
    kinds = sorted({ISSUE_LABELS[kind].lower() for row in flagged for kind in row["issues"]})
    dates = ", ".join(sorted(row["session"][5:] for row in flagged))
    return {"status": "STALE" if len(flagged) >= 2 else "WARN",
            "detail": f"{'; '.join(kinds)} ({dates}) · opt lab capture-health", "as_of": as_of}
