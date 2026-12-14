"""Crypto nights recorded on GitHub reach the PC's studies once, whole, and never over what the PC recorded itself."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing

import pytest

from src import cloud_crypto as cc, cloud_records as cr
from src.crypto_desk import crowding_archive as ca, crowding_forward as cf, pullback_forward as pf
from src.crypto_desk.db import connect as market

DAY, NEXT = "2026-12-15", "2026-12-16"
COINS = ("BTC", "ETH", "SOL")
MIDNIGHT = dt.datetime(2026, 12, 15, 0, 12, tzinfo=dt.timezone.utc)


def epoch(day):
    return (dt.date.fromisoformat(day) - dt.date(1970, 1, 1)).days


def lines(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return [json.loads(line) for line in fh if line.strip()]
    except FileNotFoundError:
        return []


def rows(path, sql, *args):
    with closing(sqlite3.connect(path)) as con:
        return con.execute(sql, args).fetchall()


class Night:
    """Writes what the real recorders write, where they are told to, without a network."""

    def __init__(self, tag, *, coins=COINS, maps=COINS, scanned=20, leg_day=10, broken=()):
        self.tag, self.coins, self.maps, self.scanned, self.leg_day = tag, coins, maps, scanned, leg_day
        self.broken, self.calls, self.seen_history = set(broken), [], None

    def crowd(self, today, *, archive_db, log_path):
        self.calls.append("crowding")
        if "crowding" in self.broken:
            raise ConnectionError("down")
        day = today.isoformat()
        self.seen_history = len(ca.load_coin_history("BTC", db_path=archive_db))
        ca.ensure_db(archive_db)
        with closing(sqlite3.connect(archive_db)) as con, con:
            for coin in self.coins:
                con.execute("INSERT OR REPLACE INTO crypto_daily_snapshot (snap_date,coin,raw_json,fetched_at) VALUES (?,?,?,?)",
                            (day, coin, self.tag, f"{day}T00:12:00+00:00"))
            con.execute("INSERT OR REPLACE INTO etf_daily_flow VALUES (?,?,?,?)", ("2026-12-11", "BTC", 5.0, f"{day}T00:12:00+00:00"))
            con.execute("INSERT OR REPLACE INTO equity_macro_daily VALUES (?,?,?,?)", ("2026-12-11", "SPY", 600.0, f"{day}T00:12:00+00:00"))
        have = {(r["coin"], r["origin"]) for r in lines(log_path)}
        with open(log_path, "a", encoding="utf-8") as fh:
            for coin in self.coins:
                if (coin, day) not in have:
                    fh.write(json.dumps({"coin": coin, "origin": day, "tag": self.tag}) + "\n")

    def levels(self, *, market_db, at=MIDNIGHT):
        self.calls.append("maps")
        if "maps" in self.broken:
            raise ConnectionError("down")
        ts = int(at.timestamp() * 1000)
        with market(market_db) as con:
            for coin in self.maps:
                con.execute("INSERT OR IGNORE INTO liq_map_snapshots VALUES (?,?,?,?)",
                            (coin, ts // 86_400_000, ts, json.dumps({"tag": self.tag})))

    def pullbacks(self, today, *, log_path):
        self.calls.append("pullbacks")
        if "pullbacks" in self.broken:
            raise ConnectionError("down")
        signal = today - dt.timedelta(days=1)
        have = {(r["coin"], r["side"], r["extreme_day"]) for r in lines(log_path)}
        if ("DOGE", "long", self.leg_day) not in have:
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"coin": "DOGE", "side": "long", "extreme_day": self.leg_day, "signal_day": epoch(signal.isoformat()),
                                     "signal_date": signal.isoformat(), "tag": self.tag}) + "\n")
        return {"scanned": self.scanned, "universe": 20}

    def run(self, store, when=MIDNIGHT):
        return cc.record(store, clock=lambda: when, crowd=self.crowd, levels=self.levels, pullbacks=self.pullbacks)


@pytest.fixture
def pc(tmp_path):
    return cc.CryptoFiles.inside(tmp_path / "pc")


# ---- the night job ----------------------------------------------------------------------------------------------

def test_a_night_reaches_every_record_on_the_pc(tmp_path, pc):
    got = Night("cloud").run(tmp_path / "store")
    assert (got["day"], got["crowding"], got["maps"], got["pullbacks"]) == (DAY, "complete", "complete", "complete")
    assert cc.import_crypto(tmp_path / "store", pc) == {"files": 1, "snapshots": 3, "maps": 3, "log_rows": 4}
    assert rows(pc.crowding_db, "SELECT coin, raw_json FROM crypto_daily_snapshot ORDER BY 1") == [(c, "cloud") for c in COINS]
    assert rows(pc.crowding_db, "SELECT COUNT(*) FROM etf_daily_flow") == [(1,)]
    assert rows(pc.crowding_db, "SELECT COUNT(*) FROM equity_macro_daily") == [(1,)]
    assert rows(pc.market_db, "SELECT coin, day FROM liq_map_snapshots ORDER BY 1") == [(c, epoch(DAY)) for c in COINS]
    assert [(r["coin"], r["origin"]) for r in lines(pc.crowding_log)] == [(c, DAY) for c in COINS]
    assert [r["coin"] for r in lines(pc.pullback_log)] == ["DOGE"]


def test_a_second_import_changes_nothing(tmp_path, pc):
    Night("cloud").run(tmp_path / "store")
    cc.import_crypto(tmp_path / "store", pc)
    assert cc.import_crypto(tmp_path / "store", pc) == {"files": 0, "snapshots": 0, "maps": 0, "log_rows": 0}
    assert len(lines(pc.crowding_log)) == 3


def test_a_finished_night_is_not_recorded_again(tmp_path):
    Night("cloud").run(tmp_path / "store")
    later = Night("again")
    assert later.run(tmp_path / "store", MIDNIGHT + dt.timedelta(minutes=30))["status"] == "already_recorded"
    assert later.calls == []


def test_a_retry_runs_only_the_part_that_failed(tmp_path, pc):
    store = tmp_path / "store"
    assert Night("cloud", broken={"maps"}).run(store)["maps"] == "partial"
    retry = Night("retry")
    got = retry.run(store, MIDNIGHT + dt.timedelta(minutes=30))
    assert retry.calls == ["maps"] and got["maps"] == "complete"
    cc.import_crypto(store, pc)
    assert {r[0] for r in rows(pc.crowding_db, "SELECT raw_json FROM crypto_daily_snapshot")} == {"cloud"}


def test_a_scan_that_lost_many_coins_is_not_called_complete(tmp_path):
    assert Night("cloud", scanned=12).run(tmp_path / "store")["pullbacks"] == "partial"


@pytest.mark.parametrize("hour", [4, 13, 23])
def test_a_late_start_records_nothing(tmp_path, hour):
    """A day's origin is 00:00 UTC. A start hours later would measure crowding the origin did not have."""
    night = Night("late")
    assert night.run(tmp_path / "store", MIDNIGHT.replace(hour=hour))["status"] == "outside_window"
    assert night.calls == []


def test_the_next_night_sees_the_earlier_ones(tmp_path):
    store = tmp_path / "store"
    Night("one").run(store)
    second = Night("two")
    second.run(store, MIDNIGHT + dt.timedelta(days=1))
    assert second.seen_history == 1
    with cr.opened(cr.night_file(store, cc.CRYPTO, NEXT)) as con:      # and the same leg is not logged twice
        assert con.execute("SELECT log, COUNT(*) FROM forward_lines GROUP BY 1").fetchall() == [("crowding", 3)]
        assert con.execute("SELECT DISTINCT snap_date FROM crypto_daily_snapshot").fetchall() == [(NEXT,)]


# ---- import rules -----------------------------------------------------------------------------------------------

def test_coin_days_the_pc_recorded_itself_are_left_alone(tmp_path, pc):
    Night("cloud").run(tmp_path / "store")
    own = Night("pc", coins=("BTC",))
    own.crowd(dt.date.fromisoformat(DAY), archive_db=pc.crowding_db, log_path=pc.crowding_log)
    got = cc.import_crypto(tmp_path / "store", pc)
    assert got["snapshots"] == 2
    assert dict(rows(pc.crowding_db, "SELECT coin, raw_json FROM crypto_daily_snapshot")) == {"BTC": "pc", "ETH": "cloud", "SOL": "cloud"}
    assert {r["coin"]: r["tag"] for r in lines(pc.crowding_log)} == {"BTC": "pc", "ETH": "cloud", "SOL": "cloud"}


@pytest.mark.parametrize("pc_hour, kept", [(0, "pc"), (20, "cloud")])
def test_the_first_map_of_the_day_is_the_one_kept(tmp_path, pc, pc_hour, kept):
    """The registration stores the first map per coin per UTC day, whichever machine made it."""
    Night("cloud").run(tmp_path / "store")
    Night("pc").levels(market_db=pc.market_db, at=MIDNIGHT.replace(hour=pc_hour, minute=10))
    cc.import_crypto(tmp_path / "store", pc)
    assert {json.loads(r[0])["tag"] for r in rows(pc.market_db, "SELECT payload_json FROM liq_map_snapshots")} == {kept}


@pytest.mark.parametrize("pc_day, kept", [("2026-12-14", "pc"), ("2026-12-18", "cloud")])
def test_a_pullback_leg_keeps_its_earliest_signal(tmp_path, pc, pc_day, kept):
    Night("cloud").run(tmp_path / "store")
    with open(pc.pullback_log, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"coin": "SOL", "side": "long", "extreme_day": 1, "signal_day": 5, "tag": "other"}) + "\n")
    Night("pc").pullbacks(dt.date.fromisoformat(pc_day), log_path=pc.pullback_log)
    cc.import_crypto(tmp_path / "store", pc)
    assert [(r["coin"], r["tag"]) for r in lines(pc.pullback_log)] == [("SOL", "other"), ("DOGE", kept)]


def test_syncing_brings_crypto_in_with_the_rest(tmp_path, pc, monkeypatch):
    store = tmp_path / "store"
    Night("cloud").run(store)
    (store / ".git").mkdir()
    monkeypatch.setattr(cr, "_git", lambda *a, **k: (0, ""))
    got = cr.sync_and_import(store, chain_db=str(tmp_path / "c.db"), estimates_db=str(tmp_path / "e.db"), crypto_files=pc)
    assert got["crypto"] == {"files": 1, "snapshots": 3, "maps": 3, "log_rows": 4}


# ---- the recorders themselves -----------------------------------------------------------------------------------

def test_a_second_run_on_the_same_day_keeps_the_first_snapshot(tmp_path, monkeypatch):
    log = tmp_path / "log.jsonl"
    log.write_text("".join(json.dumps({"coin": c, "origin": DAY}) + "\n" for c in ("BTC", "ETH")), encoding="utf-8")
    asked = []
    monkeypatch.setattr(ca, "record", lambda **kw: asked.append(kw["coins"]) or {"snap_date": DAY, "coins_written": len(kw["coins"])})
    today = dt.date.fromisoformat(DAY)
    cf.record(today, archive_db=str(tmp_path / "a.db"), log_path=str(log), bars_loader=lambda c: None)
    with log.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({"coin": "SOL", "origin": DAY}) + "\n")
    cf.record(today, archive_db=str(tmp_path / "a.db"), log_path=str(log), bars_loader=lambda c: None)
    assert asked == [["SOL"]]


@pytest.mark.parametrize("bybit_up, filled", [(True, True), (False, False)])
def test_the_funding_gap_is_blank_unless_every_exchange_answered(tmp_path, bybit_up, filled):
    def post(url, payload):
        if payload.get("type") == "metaAndAssetCtxs":
            return [{"universe": [{"name": "BTC"}]}, [{"markPx": "50000", "oraclePx": "50000", "funding": "0.00001", "openInterest": "10"}]]
        return {}

    def get(url):
        if "kraken" in url:
            return {"tickers": [{"symbol": "PF_XBTUSD", "fundingRate": 0.00002}]}
        if "bybit" in url:
            if not bybit_up:
                raise ConnectionError("403")
            return {"result": {"list": [{"symbol": "BTCUSDT", "fundingRate": "0.0001"}]}}
        return {}
    db = str(tmp_path / "a.db")
    ca.record(DAY, db_path=db, coins=("BTC",), get_json=get, post_json=post, get_text=lambda url: "")
    assert (rows(db, "SELECT cross_venue_funding_spread_ann FROM crypto_daily_snapshot")[0][0] is not None) is filled


def test_the_pullback_scan_says_how_many_coins_it_should_have_read(tmp_path):
    def bars(coin):
        if coin == "ETH":
            raise ConnectionError("429")
        import pandas as pd
        return pd.DataFrame()
    got = pf.record(dt.date.fromisoformat(DAY), log_path=str(tmp_path / "p.jsonl"), bars_loader=bars,
                    universe_loader=lambda: [("BTC", 1e9), ("ETH", 1e9), ("USDC", 1e9)])
    assert (got["scanned"], got["universe"]) == (1, 2)


def test_the_pc_job_imports_before_it_records(monkeypatch, capsys):
    order = []
    monkeypatch.setattr(cr, "sync_and_import", lambda: order.append("import") or {"sync": "ok"})
    monkeypatch.setattr(cf, "record", lambda: order.append("record") or {})
    monkeypatch.setattr(cf, "record_levels", lambda: {})
    monkeypatch.setattr(pf, "record", lambda: {})
    assert cf.main(["record"]) == 0
    assert order == ["import", "record"] and json.loads(capsys.readouterr().out)["cloud"] == {"sync": "ok"}


def test_capture_health_shows_the_last_crypto_night(monkeypatch):
    from click.testing import CliRunner
    from src.cli import lab

    monkeypatch.setattr("src.capture_health.capture_health", lambda days: {
        "latest_completed_session": None, "sessions": [], "unavailable_tables": [], "coverage": {}, "verified_sessions": []})
    monkeypatch.setattr("src.install_check.live_task_problems", lambda: {})
    monkeypatch.setattr(cr, "crypto_status", lambda: {"day": DAY, "crowding": "complete", "maps": "partial", "pullbacks": "complete"})
    got = CliRunner().invoke(lab.lab_group, ["capture-health"], obj={"no_color": True})
    assert "Cloud crypto · last day 2026-12-15 (UTC) · crowding complete · maps partial · pullbacks complete" in got.output
