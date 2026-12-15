"""A research evening the computer was off for is recovered as far as the records honestly allow.

On Friday 2026-12-11 the computer was shut down at 20:10, five minutes before the research job. The option archive had
been saved at 18:18, but the job's late start on Saturday only said "outside_window", so prices and the selector
study's capture stayed missing.
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from contextlib import closing

import pytest

from src import research_capture
from src.capture_health import capture_health
from src.chain_archive import ensure_db
from src.discovery_research import collection
from src.selector_study import workflow
from src.topdown import expiry_replay

FRI, SAT_MORNING = "2026-12-11", dt.datetime(2026, 12, 12, 11, 22)


@pytest.fixture
def desk(tmp_path, monkeypatch):
    """A saved Friday archive, no research receipt, and every evening-only record made to fail if touched."""
    db = str(tmp_path / "chain.db")
    ensure_db(db)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO archive_runs (session,started_at,finished_at,status,requested,covered) "
                    "VALUES (?,?,?,?,64,64)", (FRI, f"{FRI}T23:15:05", f"{FRI}T23:18:57", "complete"))
    calls = {"selector": [], "collect": 0}
    for name in ("record_tonight_picks", "record_pop_forward", "record_earnings_move_forward",
                 "record_news_volume_forward", "record_vol_context", "refresh_nightly_caches",
                 "record_crypto_crowding", "record_catalyst_theses", "record_estimates_archive",
                 "record_lens_forward"):
        def refuse(*a, _name=name, **k):
            raise AssertionError(f"{_name} must not be back-filled")
        monkeypatch.setattr(research_capture, name, refuse)

    def collect():
        calls["collect"] += 1
        return {"complete": True, "collection": {"symbols": {"SPY": {"status": "updated"}}}}

    def selector(**kw):
        calls["selector"].append(kw)
        return {"captures": [{"run_status": "complete"}], "readout": {"paired": {"cross": {"resolved_pairs": 7}}}}
    monkeypatch.setattr(collection, "collect", collect)
    monkeypatch.setattr(workflow, "run", selector)
    monkeypatch.setattr(expiry_replay, "load_archived_earnings", lambda *a, **k: None)
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: True)
    monkeypatch.setenv("OPTIONS_SELECTOR_STUDY_DB", str(tmp_path / "selector.db"))
    return db, calls


def receipts(db):
    with closing(sqlite3.connect(db)) as con:
        return con.execute("SELECT session,status,price_failures,selector_state,detail FROM research_runs ORDER BY id").fetchall()


def test_a_late_start_recovers_prices_and_the_study_capture_only(desk):
    db, calls = desk
    out = research_capture.run_scheduled(SAT_MORNING, db_path=db)
    assert out["status"] == "caught_up" and out["session"] == FRI
    assert calls["collect"] == 1
    assert calls["selector"] == [{"sessions": [FRI], "today": FRI, "earnings": {}}]
    (session, status, failures, selector, detail), = receipts(db)
    assert (session, status, failures, selector) == (FRI, "caught_up", 0, "7 resolved pairs")
    assert "not back-filled" in detail


def test_it_runs_once(desk):
    db, calls = desk
    research_capture.run_scheduled(SAT_MORNING, db_path=db)
    again = research_capture.run_scheduled(SAT_MORNING + dt.timedelta(hours=3), db_path=db)
    assert again == {"status": "outside_window", "session": None} and calls["collect"] == 1


def test_a_recorded_evening_is_left_alone(desk):
    db, calls = desk
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO research_runs (session,started_at,status) VALUES (?,?,?)", (FRI, "x", "recorded"))
    assert research_capture.run_scheduled(SAT_MORNING, db_path=db)["status"] == "outside_window"
    assert calls["collect"] == 0


def test_an_evening_cut_off_before_the_prices_came_out_is_finished_later(desk):
    # On at 20:15 (prices not out yet, so partial), off before the 22:30 run.
    db, calls = desk
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO research_runs (session,started_at,status,price_failures) VALUES (?,?,?,40)",
                    (FRI, "x", "partial"))
    assert research_capture.run_scheduled(SAT_MORNING, db_path=db)["status"] == "caught_up"


def test_tonight_is_never_caught_up_before_its_own_window_has_closed(desk):
    db, calls = desk
    for hour in (18, 19):                                      # the session is complete, the job is still to come
        assert research_capture.run_scheduled(dt.datetime(2026, 12, 11, hour, 30), db_path=db)["status"] == "outside_window"
    assert calls["collect"] == 0 and receipts(db) == []
    assert research_capture.run_scheduled(dt.datetime(2026, 12, 11, 23, 30), db_path=db)["status"] == "caught_up"


def test_prices_that_fail_leave_the_session_open_for_another_try(desk, monkeypatch):
    db, calls = desk
    monkeypatch.setattr(collection, "collect", lambda: {"complete": False, "collection": {
        "symbols": {"SPY": {"status": "failed"}, "QQQ": {"status": "updated"}}}})
    assert research_capture.run_scheduled(SAT_MORNING, db_path=db)["status"] == "partial"
    assert receipts(db)[-1][:3] == (FRI, "partial", 1)

    def offline():
        raise ConnectionError("no network yet")
    monkeypatch.setattr(collection, "collect", offline)
    out = research_capture.run_scheduled(SAT_MORNING, db_path=db)
    assert out["status"] == "partial" and "no network yet" in out["detail"]


def test_no_saved_chains_means_no_study_capture(desk):
    db, calls = desk
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("DELETE FROM archive_runs")
        con.execute("INSERT INTO research_runs (session,started_at,status) VALUES ('2026-12-10','x','recorded')")
    out = research_capture.run_scheduled(SAT_MORNING, db_path=db)
    assert calls["selector"] == [] and out["selector"] == "waiting_for_archive" and out["status"] == "caught_up"


def test_a_desk_that_never_ran_the_job_has_nothing_to_catch_up(tmp_path):
    missing = tmp_path / "none.db"
    assert research_capture.run_scheduled(SAT_MORNING, db_path=str(missing))["status"] == "outside_window"
    assert not missing.exists()


def test_the_next_evening_also_captures_an_archived_session_the_study_missed(desk):
    db, calls = desk
    monday = "2026-12-14"
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO archive_runs (session,started_at,status) VALUES (?,?,?)", (monday, "x", "complete"))
        con.execute("INSERT INTO archive_runs (session,started_at,status) VALUES ('2026-12-10','x','complete')")
    with closing(sqlite3.connect(os.environ["OPTIONS_SELECTOR_STUDY_DB"])) as con, con:
        con.execute("CREATE TABLE capture_runs (session TEXT, status TEXT)")
        con.execute("INSERT INTO capture_runs VALUES ('2026-12-10','complete')")
    state, ok = research_capture.advance_selector(monday, db_path=db)
    assert [c["sessions"] for c in calls["selector"]] == [[FRI], [monday]]
    # Each session is captured as of its own night: nothing learned later is passed in.
    assert [c["today"] for c in calls["selector"]] == [FRI, monday]
    assert (state, ok) == (7, True)


def test_health_says_the_evening_was_missed_and_what_was_recovered(desk, tmp_path):
    db, _ = desk
    research_capture.run_scheduled(SAT_MORNING, db_path=db)
    report = capture_health(now=SAT_MORNING, days=1, chain_db=db, equity_db=str(tmp_path / "no.db"),
                            study_db=str(tmp_path / "no2.db"))
    row, = report["sessions"]
    assert row["research_job"] == "caught_up"
    assert any("missed its evening" in reason for reason in row["issues"]["skipped_job"])


def test_a_run_cut_off_by_a_shutdown_is_finished_and_a_live_one_is_left_alone(desk):
    db, calls = desk
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO research_runs (session,started_at,status) VALUES (?,?,'running')",
                    (FRI, "2026-12-12T03:55:00+00:00"))                         # 22:55 ET on Friday
    late_friday = dt.datetime(2026, 12, 11, 23, 5)
    assert research_capture.run_scheduled(late_friday, db_path=db)["status"] == "outside_window"
    assert calls["collect"] == 0
    assert research_capture.run_scheduled(SAT_MORNING, db_path=db)["status"] == "caught_up"


def test_an_old_session_that_fails_does_not_cost_tonight(desk, monkeypatch):
    monday = "2026-12-14"
    db, calls = desk
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO archive_runs (session,started_at,status) VALUES (?,?,?)", (monday, "x", "complete"))
    monkeypatch.setattr(research_capture, "uncaptured_sessions", lambda day, **k: [FRI])
    good = workflow.run

    def selector(**kw):
        if kw["sessions"] == [FRI]:
            raise ValueError("bad old row")
        return good(**kw)
    monkeypatch.setattr(workflow, "run", selector)
    assert research_capture.advance_selector(monday, db_path=db) == (7, False)
    assert [c["sessions"] for c in calls["selector"]] == [[monday]]
