"""Nights recorded on GitHub reach the PC's files whole, once, and never over what the PC saved itself."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from src import chain_archive, cloud_recorder, cloud_records as cr, estimates_archive, research_capture

ET = ZoneInfo("America/New_York")
MON, TUE = "2026-12-14", "2026-12-15"
NEAR, FAR = "2027-01-15", "2027-02-19"


def quote(sym, exp, strike, *, stamp, bid=1.0, spot=100.0):
    return {"symbol": sym, "contract": f"{sym}{exp.replace('-', '')[2:]}P{int(strike * 1000):08d}", "type": "put",
            "strike": strike, "expiration": exp, "bid": bid, "ask": bid + 0.1, "iv": 0.2, "delta": -0.3,
            "open_interest": 10.0, "volume": 1.0, "spot": spot, "snapshot_ts": stamp, "source": "yfinance"}


def archive(path, day, symbols, *, stamp, status="complete", bid=1.0):
    """One recorded evening, through the real archiver, with the receipt the scheduled job would leave."""
    chain_archive.archive_symbols(list(symbols), db_path=path, today=day, max_dte=240, moneyness_band=0.25,
                                  fetcher=lambda s: [quote(s, NEAR, k, stamp=stamp, bid=bid) for k in (90.0, 100.0)])
    with closing(sqlite3.connect(path)) as con, con:
        con.execute("INSERT INTO archive_runs (session,started_at,finished_at,status,requested,covered,rows_written,detail) "
                    "VALUES (?,?,?,?,?,?,?,'')", (day, stamp, stamp, status, len(symbols), len(symbols), 2 * len(symbols)))


def rows(path, sql, *args):
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql, args).fetchall()


@pytest.fixture
def cloud(tmp_path):
    """A store holding Monday for AAA and BBB, with one follow-up quote."""
    work, store = str(tmp_path / "cloud.db"), tmp_path / "store"
    archive(work, MON, ["AAA", "BBB"], stamp=f"{MON}T23:20:00Z")
    with closing(sqlite3.connect(work)) as con, con:
        con.execute("INSERT INTO chain_followups (symbol,snap_date,contract,expiration,bid,ask) VALUES ('AAA',?,'AAA-OLD',?,1,2)",
                    (MON, FAR))
        con.execute("INSERT INTO archive_earnings VALUES ('AAA',?,'2027-01-28',?,'Yahoo Calendar')", (MON, f"{MON}T23:19:00Z"))
    cr.save_chain_day(work, MON, store)
    return store


# ---- chains -----------------------------------------------------------------------------------------------------

def test_a_night_the_pc_missed_arrives_with_every_record_the_nightly_job_keeps(cloud, tmp_path):
    pc = str(tmp_path / "pc.db")
    got = cr.import_chains(cloud, pc)
    assert got["symbols"] == 2 and got["rows"] == 4 and got["followups"] == 1
    assert rows(pc, "SELECT DISTINCT symbol, snap_date, snapshot_ts FROM chain_snapshots ORDER BY 1") == [
        ("AAA", MON, f"{MON}T23:20:00Z"), ("BBB", MON, f"{MON}T23:20:00Z")]
    assert rows(pc, "SELECT contract FROM chain_followups") == [("AAA-OLD",)]
    assert rows(pc, "SELECT event_date, source FROM archive_earnings") == [("2027-01-28", "Yahoo Calendar")]
    assert rows(pc, "SELECT COUNT(*) FROM archive_quote_times") == [(4,)]
    assert rows(pc, "SELECT status FROM archive_attempts") == [("archived",), ("archived",)]
    assert rows(pc, "SELECT session, status, requested, detail FROM archive_runs") == [(MON, "complete", 2, "recorded in the cloud")]


def test_a_second_import_changes_nothing(cloud, tmp_path):
    pc = str(tmp_path / "pc.db")
    cr.import_chains(cloud, pc)
    assert cr.import_chains(cloud, pc) == {"files": 0, "symbols": 0, "rows": 0, "followups": 0}
    assert rows(pc, "SELECT COUNT(*) FROM archive_runs") == [(1,)]


def test_symbols_the_pc_saved_itself_keep_their_own_quotes_and_follow_ups(cloud, tmp_path):
    pc = str(tmp_path / "pc.db")
    archive(pc, MON, ["AAA"], stamp=f"{MON}T23:15:00Z", status="partial", bid=3.0)
    assert cr.import_chains(cloud, pc)["symbols"] == 1
    assert rows(pc, "SELECT DISTINCT symbol, snapshot_ts, bid FROM chain_snapshots ORDER BY 1") == [
        ("AAA", f"{MON}T23:15:00Z", 3.0), ("BBB", f"{MON}T23:20:00Z", 1.0)]
    assert rows(pc, "SELECT COUNT(*) FROM chain_followups") == [(0,)]      # the cloud's AAA follow-up belongs to its own snapshot
    assert rows(pc, "SELECT status FROM archive_runs ORDER BY id DESC LIMIT 1") == [("complete",)]


def test_a_complete_pc_receipt_is_never_replaced_by_a_partial_cloud_one(tmp_path):
    work, store, pc = str(tmp_path / "w.db"), tmp_path / "store", str(tmp_path / "pc.db")
    archive(work, MON, ["AAA", "EXTRA"], stamp=f"{MON}T23:20:00Z", status="partial")
    cr.save_chain_day(work, MON, store)
    archive(pc, MON, ["AAA"], stamp=f"{MON}T23:15:00Z")
    assert cr.import_chains(store, pc)["symbols"] == 1
    assert rows(pc, "SELECT status FROM archive_runs") == [("complete",)]


def test_a_night_finished_by_a_later_cloud_run_is_topped_up(cloud, tmp_path):
    pc, work = str(tmp_path / "pc.db"), str(tmp_path / "cloud.db")
    cr.import_chains(cloud, pc)
    archive(work, MON, ["CCC"], stamp=f"{MON}T23:50:00Z")
    with closing(sqlite3.connect(work)) as con, con:
        con.execute("INSERT INTO chain_followups (symbol,snap_date,contract,expiration,bid,ask) VALUES ('BBB',?,'BBB-OLD',?,1,2)",
                    (MON, FAR))
    cr.save_chain_day(work, MON, cloud)
    assert cr.import_chains(cloud, pc) == {"files": 1, "symbols": 1, "rows": 2, "followups": 1}


def test_an_unreadable_file_does_not_cost_the_other_nights(cloud, tmp_path):
    (cloud / "chains" / "2026-12-11.db.xz").write_bytes(b"not an xz file")
    got = cr.import_chains(cloud, str(tmp_path / "pc.db"))
    assert got["symbols"] == 2 and got["failed"] == ["2026-12-11"]


# ---- estimates --------------------------------------------------------------------------------------------------

def estimates(symbol):
    frame = pd.DataFrame({"upLast30days": [3.0], "downLast30days": [1.0]}, index=pd.Index(["0q"], name="period"))
    acts = pd.DataFrame({"Firm": ["Old & Co"], "Action": ["up"], "ToGrade": ["Buy"], "FromGrade": ["Hold"]},
                        index=pd.Index(["2026-01-05 10:00:00"], name="GradeDate"))
    return {"eps_revisions": frame, "upgrades_downgrades": acts}


def test_estimates_arrive_and_an_action_keeps_the_earliest_time_it_was_seen(tmp_path):
    work, store, pc = str(tmp_path / "w.db"), tmp_path / "store", str(tmp_path / "pc.db")
    early, late = (dt.datetime(2026, 11, 25, 21, tzinfo=dt.timezone.utc), dt.datetime(2026, 12, 14, 23, 30, tzinfo=dt.timezone.utc))
    estimates_archive.archive_symbols(["AAA"], db_path=pc, today="2026-11-25", fetch=estimates, now=early, pause=0)
    estimates_archive.archive_symbols(["AAA", "BBB"], db_path=work, today=MON, fetch=estimates, now=late, pause=0)
    cr.save_estimates_day(work, MON, store)
    assert cr.import_estimates(store, pc)["symbols"] == 2
    assert rows(pc, "SELECT snap_date, symbol FROM estimate_snapshots GROUP BY 1, 2") == [("2026-11-25", "AAA"), (MON, "AAA"), (MON, "BBB")]
    assert rows(pc, "SELECT symbol, first_seen FROM analyst_actions ORDER BY 1") == [("AAA", early.isoformat()), ("BBB", late.isoformat())]
    assert cr.import_estimates(store, pc) == {"files": 0, "symbols": 0, "rows": 0, "actions": 0}


def test_estimates_the_pc_already_has_for_the_day_are_left_alone(tmp_path):
    work, store, pc = str(tmp_path / "w.db"), tmp_path / "store", str(tmp_path / "pc.db")
    for path, hour in ((pc, 21), (work, 23)):
        estimates_archive.archive_symbols(["AAA"], db_path=path, today=MON, fetch=estimates, pause=0,
                                          now=dt.datetime(2026, 12, 14, hour, tzinfo=dt.timezone.utc))
    cr.save_estimates_day(work, MON, store)
    assert cr.import_estimates(store, pc)["symbols"] == 0
    assert rows(pc, "SELECT DISTINCT archived_at FROM estimate_snapshots") == [("2026-12-14T21:00:00+00:00",)]


# ---- the night job ----------------------------------------------------------------------------------------------

class Feed:
    """Stands in for Yahoo: one expiration near 35 days plus whatever expirations the job asks to keep."""

    def __init__(self, missing=()):
        self.missing, self.kept, self.followed, self.estimated, self.chains = set(missing), {}, [], [], []

    def chain(self, sym, *, keep_expirations=(), **_):
        self.chains.append(sym)
        self.kept[sym] = list(keep_expirations)
        if sym in self.missing:
            return []
        return [quote(sym, e, k, stamp="2026-12-14T23:20:00Z") for e in (NEAR, *keep_expirations) for k in (90.0, 100.0)]

    def expiration(self, sym, exp, spot):
        self.followed.append((sym, exp))
        return [quote(sym, exp, k, stamp="2026-12-14T23:30:00Z") for k in (90.0, 100.0)]

    def estimates(self, sym):
        self.estimated.append(sym)
        return estimates(sym)

    def run(self, store, when):
        return cloud_recorder.record(store, clock=lambda: when, fetch_chain=self.chain, fetch_expiration=self.expiration,
                                     fetch_estimates=self.estimates, fetch_earnings=lambda symbols, db: None, pause=0)


@pytest.fixture
def small(monkeypatch):
    """Two archive symbols and two estimate symbols, so the job's own logic runs on a small list."""
    monkeypatch.setattr("src.maintenance._chain_archive_settings",
                        lambda: {"enabled": True, "symbols": ["SPY", "AAPL"], "max_dte": 240, "moneyness_band": 0.25})
    monkeypatch.setattr("src.maintenance._selector_study_enabled", lambda *a: False)
    monkeypatch.setattr(cloud_recorder, "estimate_symbols", lambda: ["AAPL", "MSFT"])


EVENING = dt.datetime(2026, 12, 14, 18, 20, tzinfo=ET)


def test_the_night_job_saves_chains_and_estimates_for_the_pc(small, tmp_path):
    store, feed = tmp_path / "store", Feed()
    got = feed.run(store, EVENING)
    assert (got["session"], got["chains"], got["estimates"]) == (MON, "complete", "complete")
    pc, est = str(tmp_path / "pc.db"), str(tmp_path / "est.db")
    assert cr.import_chains(store, pc)["symbols"] == 2
    assert cr.import_estimates(store, est)["symbols"] == 2


def test_a_finished_night_is_not_fetched_again(small, tmp_path):
    store, feed = tmp_path / "store", Feed()
    feed.run(store, EVENING)
    feed.chains.clear()
    feed.estimated.clear()
    assert feed.run(store, EVENING + dt.timedelta(minutes=30))["status"] == "already_recorded"
    assert feed.chains == [] and feed.estimated == []


def test_a_retry_asks_only_for_what_is_missing(small, tmp_path):
    store, feed = tmp_path / "store", Feed(missing={"AAPL", "WFC"})
    (store / "state").mkdir(parents=True)
    (store / "state" / "extra_symbols.json").write_text('["WFC"]', encoding="utf-8")
    assert feed.run(store, EVENING)["chains"] == "partial"
    feed.missing, feed.chains, feed.estimated = set(), [], []
    assert feed.run(store, EVENING + dt.timedelta(minutes=30))["chains"] == "complete"
    assert feed.chains == ["AAPL", "WFC"] and feed.estimated == []


@pytest.mark.parametrize("when", [dt.datetime(2026, 12, 14, 11, 0, tzinfo=ET), dt.datetime(2026, 12, 13, 18, 30, tzinfo=ET),
                                  dt.datetime(2026, 12, 25, 18, 30, tzinfo=ET)])
def test_nothing_is_recorded_in_the_morning_or_on_a_day_without_a_session(small, tmp_path, when):
    feed = Feed()
    assert feed.run(tmp_path / "store", when)["status"] == "outside_window"
    assert feed.chains == [] and not (tmp_path / "store" / "chains").exists()


def test_a_start_delayed_past_the_chain_window_still_saves_estimates(small, tmp_path):
    feed = Feed()
    got = feed.run(tmp_path / "store", dt.datetime(2026, 12, 14, 21, 5, tzinfo=ET))
    assert got["estimates"] == "complete" and got["chains"] == "window_closed" and feed.chains == []


def test_contracts_from_earlier_nights_are_followed(small, tmp_path):
    store, feed = tmp_path / "store", Feed()
    prior = str(tmp_path / "prior.db")
    chain_archive.archive_symbols(["SPY"], db_path=prior, today="2026-12-11", max_dte=240, moneyness_band=0.25,
                                  fetcher=lambda s: [quote(s, FAR, 90.0, stamp="2026-12-11T23:20:00Z")])
    cr.save_chain_day(prior, "2026-12-11", store)
    feed.run(store, EVENING)
    assert feed.followed == [("SPY", FAR)]
    pc = str(tmp_path / "pc.db")
    cr.import_chains(store, pc)
    assert rows(pc, "SELECT snap_date, expiration FROM chain_followups") == [(MON, FAR)]


def test_only_actions_not_seen_before_are_stamped_tonight(small, tmp_path):
    store, feed = tmp_path / "store", Feed()
    pc = str(tmp_path / "pc_est.db")
    estimates_archive.archive_symbols(["AAPL"], db_path=pc, today="2026-11-25", fetch=estimates, pause=0,
                                      now=dt.datetime(2026, 11, 25, 21, tzinfo=dt.timezone.utc))
    cr.save_known_actions(pc, store)
    feed.run(store, EVENING)
    with cr.opened(store / "estimates" / f"{MON}.db.xz") as con:
        assert con.execute("SELECT symbol FROM analyst_actions").fetchall() == [("MSFT",)]


def test_the_cloud_keeps_exactly_the_expirations_the_selector_study_holds(tmp_path, monkeypatch):
    from src.selector_study import synthetic, workflow
    from src.selector_study.db import connect

    data = synthetic.build(str(tmp_path / "syn"), sessions=22, symbols=("SPY", "QQQ", "IWM", "AAPL", "MSFT", "NVDA"))
    session = data["sessions"][-1]
    study = str(tmp_path / "study.db")
    workflow.run(study_db=study, chain_db=data["chain_db"], ohlcv_db=data["ohlcv_db"], sessions=[session], today=session)
    with closing(connect(study)) as con:
        want: dict[str, list[str]] = {}
        for sym, exp in con.execute("SELECT DISTINCT symbol, expiration FROM entries ORDER BY 1, 2"):
            want.setdefault(sym, []).append(exp)
    assert want and cloud_recorder.study_holdings(data["chain_db"], session) == want


def test_held_expirations_are_asked_for_until_they_expire(small, tmp_path, monkeypatch):
    store, feed = tmp_path / "store", Feed()
    (store / "state").mkdir(parents=True)
    (store / "state" / "held.json").write_text(json.dumps({"SPY": [MON, FAR]}), encoding="utf-8")
    monkeypatch.setattr("src.maintenance._selector_study_enabled", lambda *a: True)
    monkeypatch.setattr(cloud_recorder, "study_holdings", lambda db, session: {"AAPL": [NEAR]})
    feed.run(store, EVENING)
    assert feed.kept["SPY"] == [FAR] and feed.kept["AAPL"] == []
    assert json.loads((store / "state" / "held.json").read_text(encoding="utf-8")) == {"AAPL": [NEAR], "SPY": [FAR]}


def test_extra_symbols_listed_in_the_private_store_are_archived(small, tmp_path):
    store, feed = tmp_path / "store", Feed()
    (store / "state").mkdir(parents=True)
    (store / "state" / "extra_symbols.json").write_text('["WFC"]', encoding="utf-8")
    feed.run(store, EVENING)
    assert feed.chains == ["SPY", "AAPL", "WFC"]


# ---- on the PC --------------------------------------------------------------------------------------------------

def test_a_pc_without_a_store_does_nothing(tmp_path):
    assert cr.sync_and_import(tmp_path / "none", chain_db=str(tmp_path / "c.db"), estimates_db=str(tmp_path / "e.db")) == {
        "sync": "not_set_up"}
    assert not (tmp_path / "c.db").exists()


def test_files_already_downloaded_are_imported_when_the_network_is_down(cloud, tmp_path, monkeypatch):
    (cloud / ".git").mkdir()
    monkeypatch.setattr(cr, "_git", lambda *a, **k: (1, "could not resolve host"))
    got = cr.sync_and_import(cloud, chain_db=str(tmp_path / "c.db"), estimates_db=str(tmp_path / "e.db"))
    assert got["sync"] == "failed: could not resolve host" and got["chains"]["symbols"] == 2


def test_jobs_that_start_together_take_turns(cloud, tmp_path, monkeypatch):
    # 2026-12-15 21:02: three jobs started in the same second and two pulled at once; one failed with
    # "cannot lock ref 'refs/remotes/origin/main'".
    (cloud / ".git").mkdir()
    pulls = []
    monkeypatch.setattr(cr, "_git", lambda *a, **k: pulls.append(a) or (0, ""))
    dbs = {"chain_db": str(tmp_path / "c.db"), "estimates_db": str(tmp_path / "e.db")}
    with cr._one_at_a_time(cloud) as mine:
        assert mine
        busy = cr.sync_and_import(cloud, wait=0.2, **dbs)
    assert busy == {"sync": "skipped: another job was still importing"} and pulls == []
    done = cr.sync_and_import(cloud, wait=0.2, **dbs)
    assert done["sync"] == "ok" and done["chains"]["symbols"] == 2 and len(pulls) == 1


def test_the_research_job_imports_before_it_looks_for_missed_sessions(monkeypatch, capsys):
    order = []
    monkeypatch.setattr(cr, "sync_and_import", lambda: order.append("import") or {"sync": "ok"})
    monkeypatch.setattr(research_capture, "run_scheduled", lambda now: order.append("study") or {"status": "outside_window"})
    monkeypatch.setattr("sys.argv", ["research_capture"])
    assert research_capture.main() == 0
    assert order == ["import", "study"]


def test_a_failed_import_never_stops_the_research_job(monkeypatch, capsys):
    def broken():
        raise OSError("disk")
    monkeypatch.setattr(cr, "sync_and_import", broken)
    monkeypatch.setattr(research_capture, "run_scheduled", lambda now: {"status": "recorded"})
    monkeypatch.setattr("sys.argv", ["research_capture"])
    assert research_capture.main() == 0


def test_the_store_status_says_which_night_was_recorded_last(small, tmp_path):
    store = tmp_path / "store"
    assert cr.store_status(store) is None
    Feed().run(store, EVENING)
    got = cr.store_status(store)
    assert got is not None and (got["session"], got["chains"], got["estimates"]) == (MON, "complete", "complete")


def test_opening_the_app_imports_in_the_background_and_survives_a_failure(tmp_path, monkeypatch):
    queued, calls = [], []

    def broken():
        calls.append(1)
        raise OSError("disk")
    monkeypatch.setattr(cr, "sync_and_import", broken)
    monkeypatch.setenv("OPTIONS_CLOUD_RECORDS", str(tmp_path))
    assert cr.sync_in_background(queued.append) is False and not queued
    (tmp_path / ".git").mkdir()
    assert cr.sync_in_background(queued.append) is True and not calls
    queued[0]()
    assert calls == [1]


def test_the_command_reports_what_arrived(monkeypatch):
    from click.testing import CliRunner
    from src.cli.lab import lab_group

    monkeypatch.setattr(cr, "sync_and_import", lambda: {
        "sync": "ok", "chains": {"files": 2, "symbols": 128, "rows": 46000, "followups": 5}, "estimates": {
            "files": 2, "symbols": 90, "rows": 9000, "actions": 12, "failed": ["2026-12-11"]}})
    got = CliRunner().invoke(lab_group, ["cloud-sync"], obj={})
    assert got.exit_code == 1      # an unreadable night must not look like success
    assert "Chains · 2 new night(s), 128 symbol records, 5 follow-up quotes" in got.output
    assert "Estimates · 2 new night(s), 90 symbol records, 12 analyst actions" in got.output
    assert "Could not read · 2026-12-11" in got.output


def test_the_command_says_how_to_set_up_when_there_is_no_store():
    from click.testing import CliRunner
    from src.cli.lab import lab_group

    got = CliRunner().invoke(lab_group, ["cloud-sync"], obj={})
    assert got.exit_code == 1 and "opt lab cloud-sync --setup" in got.output


@pytest.mark.parametrize("latest, said", [(MON, "last night 2026-12-14 · chains complete · estimates complete"),
                                          (TUE, "nothing recorded for 2026-12-15")])
def test_capture_health_shows_whether_the_cloud_recorded_the_last_session(monkeypatch, latest, said):
    from click.testing import CliRunner
    from src.cli import lab

    monkeypatch.setattr("src.capture_health.capture_health", lambda days: {
        "latest_completed_session": latest, "sessions": [], "unavailable_tables": [], "coverage": {}, "verified_sessions": []})
    monkeypatch.setattr("src.install_check.live_task_problems", lambda: {})
    monkeypatch.setattr(cr, "store_status", lambda: {"session": MON, "chains": "complete", "estimates": "complete"})
    got = CliRunner().invoke(lab.lab_group, ["capture-health"], obj={"no_color": True})
    assert said in got.output
