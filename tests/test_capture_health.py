"""Fixture week for capture-health: each failure kind is reported on its own date."""
import datetime as dt
import sqlite3
from contextlib import closing

from click.testing import CliRunner

from src.capture_health import capture_health
from src.chain_archive import ensure_db

# Week of 2026-11-30 (Mon) .. 2026-12-04 (Fri); report is read on Friday at 21:00 ET.
NOW = dt.datetime(2026, 12, 4, 21, 0)
MON, TUE, WED, THU, FRI = "2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"


def _row(contract, day, bid, ask, spot=100.0, expiration="2027-01-15"):
    return ("ABC", day, contract, "call", 100.0, expiration, bid, ask, spot, "fixture")


def _fixture(tmp_path):
    chain = str(tmp_path / "chain.db")
    equity = str(tmp_path / "equity.db")
    ensure_db(chain)
    a, b, c = "ABC270115C00100000", "ABC270115C00105000", "ABC270115C00110000"
    rows = [
        # Monday: clean capture, three usable contracts.
        _row(a, MON, 1, 1.1), _row(b, MON, 1, 1.1), _row(c, MON, 1, 1.1),
        # Tuesday: all three re-captured with two-sided quotes (verified day).
        _row(a, TUE, 1, 1.1), _row(b, TUE, 1, 1.1), _row(c, TUE, 1, 1.1),
        # Wednesday: provider failed for one symbol, but ABC was saved fine.
        _row(a, WED, 1, 1.1), _row(b, WED, 1, 1.1), _row(c, WED, 1, 1.1),
        # Thursday: one contract missing, one one-sided, and a stock price missing on the saved row.
        _row(a, THU, 1, 1.1, spot=None), _row(b, THU, 0, 1.1),
        # Friday: research job still inside its window; chain job complete.
        _row(a, FRI, 1, 1.1), _row(b, FRI, 1, 1.1), _row(c, FRI, 1, 1.1),
    ]
    with closing(sqlite3.connect(chain)) as conn, conn:
        conn.executemany(
            "INSERT INTO chain_snapshots (symbol,snap_date,contract,type,strike,expiration,bid,ask,spot,source) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)", rows)
        for day, status, detail in ((MON, "complete", ""), (TUE, "complete", ""), (WED, "partial", "XYZ"),
                                    (THU, "complete", ""), (FRI, "complete", "")):
            conn.execute("INSERT INTO archive_runs (session,started_at,status,requested,covered,detail) "
                         "VALUES (?,?,?,2,?,?)", (day, f"{day}T23:15:00Z", status, 1 if detail else 2, detail))
        conn.execute("INSERT INTO archive_attempts VALUES (?,?,?,?,1,?)", (WED, "XYZ", "feed_down", "timeout", WED))
        for day in (MON, TUE, WED):  # Thursday's research job never ran; Friday's is pending.
            conn.execute("INSERT INTO research_runs (session,started_at,status,price_failures) VALUES (?,?,?,?)",
                         (day, f"{day}T01:15:00Z", "recorded", 0))
    with closing(sqlite3.connect(equity)) as conn, conn:
        conn.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, volume REAL)")
        bars = [(t, d, 1.0, 1.0) for d in (MON, TUE, WED, FRI) for t in ("SPY", "ABC")] + [("ABC", THU, 1.0, 1.0)]
        conn.executemany("INSERT INTO ohlcv VALUES (?,?,?,?)", bars)
    return chain, equity


def test_each_failure_kind_is_separated_by_date(tmp_path):
    chain, equity = _fixture(tmp_path)
    report = capture_health(now=NOW, days=5, chain_db=chain, equity_db=equity, study_db=str(tmp_path / "none.db"))
    by_day = {row["session"]: row for row in report["sessions"]}
    assert list(by_day) == [FRI, THU, WED, TUE, MON]
    assert report["verified_sessions"] == [TUE, MON]
    assert by_day[FRI]["state"] == "pending" and by_day[FRI]["research_job"] == "pending"
    assert set(by_day[WED]["issues"]) == {"provider_failure"}
    assert any("1 feed_down" in reason for reason in by_day[WED]["issues"]["provider_failure"])
    assert set(by_day[THU]["issues"]) == {"skipped_job", "missing_stock_prices", "unusable_exit_quote"}
    assert by_day[THU]["exit_quotes"] == {"previous": WED, "checked": 3, "not_recaptured": 1, "one_sided": 1}
    assert "SPY daily bar missing" in by_day[THU]["issues"]["missing_stock_prices"]
    assert any("without a stock price" in r for r in by_day[THU]["issues"]["missing_stock_prices"])
    cover = report["coverage"]
    assert cover["skipped_job"] == {"sessions": 1, "dates": [THU]}
    assert cover["provider_failure"]["dates"] == [WED]
    assert cover["missing_stock_prices"]["dates"] == [THU]
    assert cover["unusable_exit_quote"]["dates"] == [THU]
    assert (cover["unusable_exit_quote"]["contracts"], cover["unusable_exit_quote"]["checked"]) == (2, 10)
    assert report["first_receipt"] == MON


def test_never_scheduled_archive_reports_skips_not_provider_failures(tmp_path):
    chain = str(tmp_path / "legacy.db")
    with closing(sqlite3.connect(chain)) as conn, conn:
        conn.execute("CREATE TABLE chain_snapshots (symbol,snap_date,contract,type,strike,expiration,bid,ask,spot)")
        conn.execute("INSERT INTO chain_snapshots VALUES ('ABC',?,'ABC270115C00100000','call',100,'2027-01-15',1,2,100)",
                     (WED,))
    report = capture_health(now=NOW, days=3, chain_db=chain, equity_db=str(tmp_path / "x.db"),
                            study_db=str(tmp_path / "y.db"))
    assert report["first_receipt"] is None and not report["verified_sessions"]
    wed = next(row for row in report["sessions"] if row["session"] == WED)
    assert wed["chain_job"] == "never_scheduled"
    assert any("saved by an unscheduled run" in r for r in wed["issues"]["skipped_job"])
    assert report["coverage"]["provider_failure"]["sessions"] == 0


def test_cli_lists_affected_dates(tmp_path, monkeypatch):
    from src import capture_health as module
    from src.cli.lab import lab_group

    chain, equity = _fixture(tmp_path)
    original = module.capture_health
    monkeypatch.setattr(module, "capture_health", lambda days: original(
        now=NOW, days=days, chain_db=chain, equity_db=equity, study_db=str(tmp_path / "none.db")))
    result = CliRunner().invoke(lab_group, ["capture-health"], obj={"no_color": True})
    assert result.exit_code == 0, result.output
    assert f"Verified sessions · 2 of 5 ({TUE}, {MON})" in result.output
    assert f"  {WED} · Symbol attempts · 1 feed_down" in result.output
    assert "Unusable exit quote · 1 session(s) · 2 of 10 open contracts unusable" in result.output


def test_pipe_status_ignores_sessions_before_the_first_receipt(tmp_path):
    from src.capture_health import pipe_status

    chain, equity = _fixture(tmp_path)
    report = capture_health(now=NOW, days=5, chain_db=chain, equity_db=equity, study_db=str(tmp_path / "none.db"))
    light = pipe_status(report)
    assert light["status"] == "STALE"  # Wednesday and Thursday both have issues.
    assert "provider failure" in light["detail"] and "(12-02, 12-03)" in light["detail"]
    assert pipe_status({**report, "sessions": [r for r in report["sessions"] if r["state"] != "issues"]})["status"] == "OK"
    never = pipe_status({**report, "first_receipt": None})
    assert never == {"status": "WARN", "detail": "scheduler has not written a receipt yet", "as_of": report["latest_completed_session"]}
    later = pipe_status({**report, "first_receipt": FRI})
    assert later["status"] == "OK" and later["detail"] == "0 of 1 sessions verified"


def test_capture_pipe_raises_the_existing_pipeline_alert():
    from src.notifications import detect_action_events
    from src.radar.schema import RadarSnapshot

    snap = RadarSnapshot("", "NEUTRAL", None, None, "UNKNOWN", None, None, None, "none")
    health = {"pipes": {"capture": {"status": "STALE", "detail": "skipped job (12-02, 12-03)"}}}
    events = detect_action_events(snap, {}, health, cloud_mode=False)
    assert any(e.category == "PIPE_RED" and "CAPTURE: skipped job (12-02, 12-03)" in e.body for e in events)
    assert not any(e.category == "PIPE_RED" for e in detect_action_events(snap, {}, health, cloud_mode=True))
