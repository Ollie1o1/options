import datetime as dt

import pytest

from src.chain_archive import archive_symbols
from src.capture_health import capture_health
from src.daily_archive import capture_session, receipt, recent_receipts, run
from src.research_capture import run as run_research
from src import research_capture
from src.selector_study import workflow
from src.topdown import expiry_replay


@pytest.fixture(autouse=True)
def _no_real_pick_record(monkeypatch):
    """The evening job records tonight's picks; these tests must never build the real finder."""
    monkeypatch.setattr(research_capture, "record_tonight_picks", lambda: {"seen": 0, "new": 0})
    monkeypatch.setattr(research_capture, "record_pop_forward", lambda today: {"logged": 0})
    monkeypatch.setattr(research_capture, "record_earnings_move_forward", lambda today: {"logged": 0})
    monkeypatch.setattr(research_capture, "record_news_volume_forward", lambda today: {"logged": 0})
    monkeypatch.setattr(research_capture, "record_vol_context", lambda snap_date: {"symbols_archived": 0})
    monkeypatch.setattr(research_capture, "refresh_nightly_caches", lambda day: {"macro_plumbing": "ok"})
    monkeypatch.setattr(research_capture, "record_crypto_crowding", lambda today: {"logged": 0})
    monkeypatch.setattr(research_capture, "record_estimates_archive", lambda day: {"status": "already_recorded"})
    monkeypatch.setattr(research_capture, "record_lens_forward", lambda day: {"status": "already_recorded"})
    monkeypatch.setattr(research_capture, "uncaptured_sessions", lambda day, **kw: [])


def test_scheduler_skips_closed_market_and_outside_capture_window(tmp_path):
    db = tmp_path / "new.db"
    assert capture_session(dt.datetime(2026, 11, 26, 18, 15)) is None  # Thanksgiving.
    assert capture_session(dt.datetime(2026, 11, 27, 20, 0)) is None
    assert run(db_path=str(db), clock=lambda: dt.datetime(2026, 11, 28, 18, 15))["status"] == "outside_window"
    assert run_research(dt.datetime(2026, 11, 28, 20, 15))["status"] == "outside_window"
    assert not db.exists()


def test_scheduled_run_receipt_and_idempotent_capture(tmp_path):
    db = str(tmp_path / "chain.db")
    fetched = []

    def fetch(symbol):
        fetched.append(symbol)
        return [{"contract": "ABC270115C00100000", "strike": 100, "type": "call", "expiration": "2027-01-15",
                 "spot": 100, "bid": 1, "ask": 2, "open_interest": 10}]

    def archive(*, today, db_path, can_continue):
        stats = {}
        stats["rows"] = archive_symbols(["ABC"], db_path=db_path, today=today, fetcher=fetch,
                                       stats=stats, can_continue=can_continue)
        stats["complete"] = True
        return stats

    assert run(db_path=db, clock=lambda: dt.datetime(2026, 11, 30, 18, 15), archive=archive)["rows"] == 1
    assert run(db_path=db, clock=lambda: dt.datetime(2026, 11, 30, 18, 45), archive=archive)["rows"] == 0
    assert fetched == ["ABC"]
    assert receipt("2026-11-30", db_path=db)[:3] == ("complete", 1, 1)
    assert recent_receipts("2026-11-30", db_path=db)[:3] == [
        ("2026-11-30", "complete"), ("2026-11-27", "no receipt"), ("2026-11-25", "no receipt"),
    ]


def test_late_provider_response_cannot_be_saved_after_cutoff(tmp_path):
    db = str(tmp_path / "chain.db")
    moments = iter([dt.datetime(2026, 11, 30, 19, 59)] * 2 + [dt.datetime(2026, 11, 30, 20)] * 2)

    def archive(*, today, db_path, can_continue):
        stats = {}
        stats["rows"] = archive_symbols(["ABC"], db_path=db_path, today=today, fetcher=lambda _: [], stats=stats,
                                       can_continue=can_continue)
        return stats

    assert run(db_path=db, clock=lambda: next(moments), archive=archive)["status"] == "window_closed"


def test_research_job_waits_for_archive_then_advances_both_studies(monkeypatch, tmp_path):
    monkeypatch.setattr(research_capture.sector_forward, "PRICES", str(tmp_path / "ohlcv.db"))
    monkeypatch.setattr(research_capture.sector_forward, "load_protocol", lambda: {"members": {"ABC": "XLK"}})
    monkeypatch.setattr(research_capture, "refresh_universe", lambda *a, **kw: {"symbols": {}})
    monkeypatch.setattr(research_capture, "refresh_price_cache", lambda now: "complete")
    monkeypatch.setattr(research_capture.sector_forward, "record", lambda day, protocol: {"status": "recorded"})
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: True)
    selector_calls = []

    def run_selector(**kwargs):
        selector_calls.append(kwargs)
        return {"readout": {"paired": {"cross": {"resolved_pairs": 0}}}}

    monkeypatch.setattr(workflow, "run", run_selector)
    monkeypatch.setattr(expiry_replay, "load_archived_earnings", lambda *args: None)
    monday = dt.datetime(2026, 11, 30, 20, 15)
    monkeypatch.setattr(research_capture, "receipt", lambda _: None)
    assert run_research(monday)["selector"] == "waiting_for_archive"
    assert selector_calls == []
    monkeypatch.setattr(research_capture, "receipt", lambda _: ("complete", 40, 40, "18:30"))
    assert run_research(monday)["sector"]["status"] == "recorded"
    assert selector_calls == [{"sessions": ["2026-11-30"], "today": "2026-11-30", "earnings": {}}]


def test_evening_job_refreshes_the_full_price_cache_once(tmp_path):
    from src import maintenance

    state = str(tmp_path / "state.json")
    calls = []

    def collect():
        calls.append(1)
        return {"complete": True}

    monday = dt.datetime(2026, 11, 30, 20, 15)
    assert research_capture.refresh_price_cache(monday, collect=collect, state_path=state) == "complete"
    assert maintenance.load_state(state)["last_discovery_prices"] == "2026-11-30"
    assert research_capture.refresh_price_cache(monday, collect=collect, state_path=state) == "already_current"
    assert len(calls) == 1
    other = str(tmp_path / "other.json")
    assert research_capture.refresh_price_cache(monday, collect=lambda: {"complete": False}, state_path=other) == "incomplete"
    assert "last_discovery_prices" not in maintenance.load_state(other)

    def broken():
        raise ConnectionError("offline")

    assert research_capture.refresh_price_cache(monday, collect=broken, state_path=other) == "failed:ConnectionError"


def test_preflight_refuses_invalid_archive_without_fetching(tmp_path):
    path = tmp_path / "bad.db"
    path.write_text("not a database", encoding="utf-8")
    result = run(db_path=str(path), check=True)
    assert result["status"] == "failed"
    assert path.read_text(encoding="utf-8") == "not a database"


def test_capture_health_distinguishes_receipts_no_data_and_unavailable_db(monkeypatch, tmp_path):
    db = str(tmp_path / "chain.db")
    missing = str(tmp_path / "missing.db")
    now = dt.datetime(2026, 11, 30, 20, 15)
    monkeypatch.setattr(research_capture, "run", lambda _: {
        "session": "2026-11-30", "status": "partial", "price_failures": 1, "selector": "waiting_for_archive",
    })
    assert research_capture.run_scheduled(now, db_path=db)["status"] == "partial"
    report = capture_health(now=now, days=3, chain_db=db, equity_db=missing, study_db=missing)
    assert [row["session"] for row in report["sessions"]] == ["2026-11-30", "2026-11-27", "2026-11-25"]
    row = report["sessions"][0]
    assert row["archive_run"] is None and row["chain_symbols"] == 0
    assert row["research_run"] == "partial" and row["selector_state"] == "waiting_for_archive"
    assert row["spy_session_present"] is None and row["selector_usable_marks"] is None


def _broken_sector_study(monkeypatch, tmp_path):
    def broken(day, protocol):
        raise ValueError("cannot convert float NaN to integer")

    ran = []
    monkeypatch.setattr(research_capture.sector_forward, "PRICES", str(tmp_path / "ohlcv.db"))
    monkeypatch.setattr(research_capture.sector_forward, "load_protocol", lambda: {"members": {"ABC": "XLK"}})
    monkeypatch.setattr(research_capture.sector_forward, "record", broken)
    monkeypatch.setattr(research_capture, "refresh_universe", lambda *a, **kw: {"symbols": {}})
    monkeypatch.setattr(research_capture, "refresh_price_cache", lambda now: ran.append("prices") or "complete")
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: True)
    monkeypatch.setattr(expiry_replay, "load_archived_earnings", lambda *a: None)
    monkeypatch.setattr(workflow, "run", lambda **kw: ran.append("selector") or {
        "captures": [{"run_status": "partial"}], "readout": {"paired": {"cross": {"resolved_pairs": 0}}}})
    return ran


def test_one_failing_study_does_not_stop_the_other_records(monkeypatch, tmp_path):
    ran = _broken_sector_study(monkeypatch, tmp_path)
    monkeypatch.setattr(research_capture, "receipt", lambda _: ("complete", 40, 40, "18:30"))
    result = run_research(dt.datetime(2026, 11, 30, 20, 15))
    assert ran == ["prices", "selector"]
    assert result["status"] == "failed"                      # reported, and never softened to partial
    assert "sector study" in result["detail"] and "NaN" in result["detail"]
    assert "test_daily_archive.py:" in result["detail"]      # where it broke, so the receipt is enough to debug


def test_a_failed_study_stays_failed_while_the_archive_is_pending(monkeypatch, tmp_path):
    _broken_sector_study(monkeypatch, tmp_path)
    monkeypatch.setattr(research_capture, "receipt", lambda _: None)
    result = run_research(dt.datetime(2026, 11, 30, 20, 15))
    assert result["status"] == "failed" and result["selector"] == "waiting_for_archive"


def _quiet_evening(monkeypatch, tmp_path):
    monkeypatch.setattr(research_capture.sector_forward, "PRICES", str(tmp_path / "ohlcv.db"))
    monkeypatch.setattr(research_capture.sector_forward, "load_protocol", lambda: {"members": {"ABC": "XLK"}})
    monkeypatch.setattr(research_capture, "refresh_universe", lambda *a, **kw: {"symbols": {}})
    monkeypatch.setattr(research_capture, "refresh_price_cache", lambda now: "complete")
    monkeypatch.setattr(research_capture.sector_forward, "record", lambda day, protocol: {"status": "recorded"})
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: False)


def test_evening_job_records_tonights_stock_picks(monkeypatch, tmp_path):
    _quiet_evening(monkeypatch, tmp_path)
    order = []
    monkeypatch.setattr(research_capture, "refresh_price_cache", lambda now: order.append("prices") or "complete")
    monkeypatch.setattr(research_capture, "record_tonight_picks",
                        lambda: order.append("picks") or {"seen": 3, "new": 3})
    result = run_research(dt.datetime(2026, 11, 30, 20, 15))
    assert order == ["prices", "picks"]                      # picks are built on the refreshed prices
    assert result["picks"] == {"seen": 3, "new": 3} and result["status"] == "recorded"


def test_a_failed_pick_record_is_reported_without_costing_the_studies(monkeypatch, tmp_path):
    _quiet_evening(monkeypatch, tmp_path)

    def broken():
        raise RuntimeError("hub unavailable")

    monkeypatch.setattr(research_capture, "record_tonight_picks", broken)
    result = run_research(dt.datetime(2026, 11, 30, 20, 15))
    assert result["status"] == "partial" and result["sector"]["status"] == "recorded"
    assert result["picks"] == "failed" and "pick record" in result["detail"] and "hub unavailable" in result["detail"]


def test_evening_job_logs_pop_forward_odds_and_survives_its_failure(monkeypatch, tmp_path):
    _quiet_evening(monkeypatch, tmp_path)
    seen = []
    monkeypatch.setattr(research_capture, "record_pop_forward", lambda today: seen.append(today) or {"logged": 2})
    result = run_research(dt.datetime(2026, 12, 8, 20, 15))
    assert seen == [dt.date(2026, 12, 8)] and result["pop_forward"] == {"logged": 2}

    def broken(today):
        raise RuntimeError("archive locked")

    monkeypatch.setattr(research_capture, "record_pop_forward", broken)
    result = run_research(dt.datetime(2026, 12, 8, 20, 15))
    assert result["status"] == "partial" and result["sector"]["status"] == "recorded"
    assert result["pop_forward"] == "failed" and "archive locked" in result["detail"]
