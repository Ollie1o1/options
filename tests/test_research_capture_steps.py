"""The evening research job's recorders for the capture gaps Mission Control found (roadmap 2026-12-14, Phase 1).

- Analyst estimates: the cloud records them; the evening job records the session only when no night arrived.
- Discover lens forward record: it was only ever made by app startup maintenance.
- Crypto: the evening job ran the crowding log but not the Levels map or the pullback scan.
Each is failure-isolated: one that breaks never costs the others their session.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest

from src import estimates_archive, maintenance, research_capture
from src.selector_study import workflow
from src.topdown import expiry_replay

MONDAY_EVENING = dt.datetime(2026, 11, 30, 22, 30)
SESSION = "2026-11-30"


def _estimates_db(path: Path, *days: str) -> str:
    with closing(estimates_archive.connect(str(path))) as conn, conn:
        for day in days:
            conn.execute("INSERT INTO estimate_snapshots VALUES (?,?,?,?,?,?,?)",
                         (day, "AAPL", "eps_trend", "0q", "current", 1.0, f"{day}T23:00:00+00:00"))
    return str(path)


# ---- analyst estimates ----------------------------------------------------------------------------------------

def test_estimates_the_cloud_already_brought_are_not_fetched_again(tmp_path: Path) -> None:
    db = _estimates_db(tmp_path / "est.db", SESSION)

    def archive(*a: Any, **k: Any) -> dict:
        raise AssertionError("fetched a session the archive already holds")

    got = research_capture.record_estimates_archive(SESSION, db_path=db, archive=archive, symbols=lambda: ["AAPL"],
                                                   state_path=str(tmp_path / "state.json"))
    assert got == {"status": "already_recorded"}


def test_a_session_without_estimates_is_recorded_on_the_pc(tmp_path: Path) -> None:
    db = _estimates_db(tmp_path / "est.db", "2026-11-27")
    calls: list = []

    def archive(symbols, *, db_path, today):
        calls.append((list(symbols), db_path, today))
        return {"symbols": 2, "with_estimates": 2, "failed": 0, "rows": 9, "new_actions": 1, "aborted": False,
                "complete": True}

    state = str(tmp_path / "state.json")
    got = research_capture.record_estimates_archive(SESSION, db_path=db, archive=archive,
                                                   symbols=lambda: ["AAPL", "MSFT"], state_path=state)
    assert calls == [(["AAPL", "MSFT"], db, SESSION)]
    assert got == {"status": "recorded", "symbols": 2, "with_estimates": 2, "failed": 0}
    assert maintenance.load_state(state)["last_estimates_archive"] == SESSION   # app startup does not fetch it again


def test_a_dead_estimates_feed_leaves_the_session_open(tmp_path: Path) -> None:
    state = str(tmp_path / "state.json")
    got = research_capture.record_estimates_archive(
        SESSION, db_path=str(tmp_path / "est.db"), symbols=lambda: ["AAPL"], state_path=state,
        archive=lambda symbols, **k: {"symbols": 10, "with_estimates": 0, "failed": 10, "aborted": True,
                                      "complete": False})
    assert got["status"] == "partial"
    assert "last_estimates_archive" not in maintenance.load_state(state)


# ---- Discover lens forward record -----------------------------------------------------------------------------

def test_the_lens_record_is_made_for_the_session_and_stamped(tmp_path: Path) -> None:
    calls: list = []

    def snapshot(**kw):
        calls.append(kw)
        return {"lenses": 6, "rows_seen": 40, "rows_new": 12, "complete": True}

    state = str(tmp_path / "state.json")
    got = research_capture.record_lens_forward(SESSION, snapshot=snapshot, state_path=state)
    assert calls == [{"record_date": SESSION, "expected_session": SESSION}]
    assert got == {"status": "recorded", "lenses": 6, "rows_seen": 40, "rows_new": 12}
    assert maintenance.load_state(state)["last_lens_snapshot"] == SESSION


def test_a_lens_record_already_made_today_is_not_repeated(tmp_path: Path) -> None:
    state = str(tmp_path / "state.json")
    maintenance.save_state(state, {"last_lens_snapshot": SESSION})

    def snapshot(**kw):
        raise AssertionError("recorded twice")

    assert research_capture.record_lens_forward(SESSION, snapshot=snapshot, state_path=state) == {
        "status": "already_recorded"}


def test_an_unsettled_archive_is_reported_with_the_lagging_tickers(tmp_path: Path) -> None:
    state = str(tmp_path / "state.json")
    got = research_capture.record_lens_forward(SESSION, state_path=state, snapshot=lambda **kw: {
        "complete": False, "reason": "equity archive has not settled for the expected session",
        "lagging_count": 2, "lagging": ["NVDA", "XLK"]})
    assert got == {"status": "incomplete", "reason": "equity archive has not settled for the expected session",
                   "lagging_count": 2, "lagging": ["NVDA", "XLK"]}
    assert "last_lens_snapshot" not in maintenance.load_state(state)


# ---- crypto ---------------------------------------------------------------------------------------------------

def test_the_crypto_step_also_records_levels_and_pullbacks(monkeypatch) -> None:
    from src.crypto_desk import crowding_forward as cf, pullback_forward as pf

    order: list = []
    today = dt.date(2026, 12, 1)
    monkeypatch.setattr(cf, "record", lambda day: order.append(("crowding", day)) or {"logged": 3})
    monkeypatch.setattr(cf, "record_levels", lambda: order.append("levels") or {"map": "ok"})
    monkeypatch.setattr(pf, "record", lambda day: order.append(("pullbacks", day)) or {"logged": 0, "scanned": 100})
    got = research_capture.record_crypto_crowding(today)
    assert order == [("crowding", today), "levels", ("pullbacks", today)]
    assert got == {"logged": 3, "levels": {"map": "ok"}, "pullbacks": {"logged": 0, "scanned": 100}}


def test_a_broken_levels_map_never_costs_the_pullback_scan(monkeypatch) -> None:
    from src.crypto_desk import crowding_forward as cf, pullback_forward as pf

    def broken() -> dict:
        raise ConnectionError("hyperliquid down")

    monkeypatch.setattr(cf, "record", lambda day: {"logged": 3})
    monkeypatch.setattr(cf, "record_levels", broken)
    monkeypatch.setattr(pf, "record", lambda day: {"logged": 1})
    got = research_capture.record_crypto_crowding(dt.date(2026, 12, 1))
    assert got["pullbacks"] == {"logged": 1}
    assert got["levels"]["error"].startswith("ConnectionError: hyperliquid down")


# ---- the evening run ------------------------------------------------------------------------------------------

@pytest.fixture
def evening(monkeypatch, tmp_path):
    """Every recorder of the evening run stubbed, in the order it is called."""
    order: list = []
    monkeypatch.setattr(research_capture.sector_forward, "PRICES", str(tmp_path / "ohlcv.db"))
    monkeypatch.setattr(research_capture.sector_forward, "load_protocol", lambda: {"members": {"ABC": "XLK"}})
    monkeypatch.setattr(research_capture.sector_forward, "record", lambda day, protocol: {"status": "recorded"})
    monkeypatch.setattr(research_capture, "refresh_universe", lambda *a, **kw: {"symbols": {}})
    monkeypatch.setattr(research_capture, "refresh_price_cache", lambda now: "complete")
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: False)
    for name, value in (("record_tonight_picks", {"new": 0}), ("record_pop_forward", {"logged": 0}),
                        ("record_earnings_move_forward", {"logged": 0}), ("record_news_volume_forward", {"logged": 0}),
                        ("record_vol_context", {"symbols_archived": 0}), ("refresh_nightly_caches", {"radar_cache": "ok"}),
                        ("record_lens_forward", {"status": "recorded"}), ("record_estimates_archive", {"status": "recorded"}),
                        ("record_crypto_crowding", {"logged": 0}), ("record_catalyst_theses", {"logged_new": 0})):
        monkeypatch.setattr(research_capture, name,
                            lambda *a, _n=name, _v=value, **k: order.append(_n) or dict(_v))
    monkeypatch.setattr(workflow, "run", lambda **kw: {})
    monkeypatch.setattr(expiry_replay, "load_archived_earnings", lambda *a: None)
    return order, monkeypatch


def test_the_evening_run_records_estimates_and_lenses_after_the_caches(evening) -> None:
    order, _ = evening
    got = research_capture.run(MONDAY_EVENING)
    assert got["status"] == "recorded"
    assert got["estimates_archive"] == {"status": "recorded"} and got["lens_forward"] == {"status": "recorded"}
    assert order.index("refresh_nightly_caches") < order.index("record_lens_forward")
    assert "record_estimates_archive" in order


@pytest.mark.parametrize("name, key", [("record_estimates_archive", "estimates_archive"),
                                       ("record_lens_forward", "lens_forward")])
def test_a_failing_new_recorder_never_costs_the_others(evening, name, key) -> None:
    order, monkeypatch = evening

    def broken(*a: Any, **k: Any) -> dict:
        raise RuntimeError("boom")

    monkeypatch.setattr(research_capture, name, broken)
    got = research_capture.run(MONDAY_EVENING)
    assert got["status"] == "partial" and got[key] == "failed"
    assert "boom" in got["detail"]
    assert {"record_crypto_crowding", "record_catalyst_theses"} <= set(order)


def test_an_incomplete_lens_record_marks_the_evening_partial(evening) -> None:
    _, monkeypatch = evening
    monkeypatch.setattr(research_capture, "record_lens_forward",
                        lambda day: {"status": "incomplete", "lagging_count": 1, "lagging": ["NVDA"]})
    got = research_capture.run(MONDAY_EVENING)
    assert got["status"] == "partial" and "lens forward incomplete" in got["detail"]


def test_a_failed_crypto_part_marks_the_evening_partial(evening) -> None:
    _, monkeypatch = evening
    monkeypatch.setattr(research_capture, "record_crypto_crowding",
                        lambda today: {"logged": 3, "levels": {"error": "ConnectionError: down"}, "pullbacks": {"logged": 0}})
    got = research_capture.run(MONDAY_EVENING)
    assert got["status"] == "partial" and "crypto levels" in got["detail"]


def test_a_missed_evening_never_back_fills_estimates_or_lenses(monkeypatch, tmp_path) -> None:
    """Estimates are today's consensus and the lens lists today's board: neither can be had for an earlier night."""
    from src.chain_archive import ensure_db
    from src.discovery_research import collection

    db = str(tmp_path / "chain.db")
    ensure_db(db)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("INSERT INTO archive_runs (session,started_at,finished_at,status,requested,covered) "
                    "VALUES ('2026-12-11','2026-12-11T23:15:05','2026-12-11T23:18:57','complete',64,64)")
    for name in ("record_estimates_archive", "record_lens_forward"):
        monkeypatch.setattr(research_capture, name,
                            lambda *a, _n=name, **k: (_ for _ in ()).throw(AssertionError(f"{_n} back-filled")))
    monkeypatch.setattr(collection, "collect", lambda: {"complete": True, "collection": {"symbols": {}}})
    monkeypatch.setattr(research_capture, "_selector_study_enabled", lambda: False)
    assert research_capture.run_scheduled(dt.datetime(2026, 12, 12, 11, 22), db_path=db)["status"] == "caught_up"


def test_the_job_imports_cloud_nights_before_any_recorder(monkeypatch, capsys) -> None:
    from src import cloud_records

    order: list = []
    monkeypatch.setattr(cloud_records, "sync_and_import", lambda: order.append("cloud") or {"sync": "ok"})
    monkeypatch.setattr(research_capture, "run_scheduled",
                        lambda now: order.append("run") or {"status": "recorded", "session": SESSION})
    monkeypatch.setattr("sys.argv", ["research_capture"])
    assert research_capture.main() == 0
    assert order == ["cloud", "run"]
    printed = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert printed[0] == {"cloud_records": {"sync": "ok"}}
