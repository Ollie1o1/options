"""Counts-only heartbeat receipts for sparse forward logs (roadmap 2026-12-14, Phase 1).

A sparse log such as the crypto pullback study can go days without a new row while its recorder runs every night.
The heartbeat says the recorder ran, so Mission Control can tell a quiet night from a stalled job.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from src import capture_heartbeats as hb
from src import cloud_crypto as cc, cloud_records as cr
from src.crypto_desk import pullback_forward as pf


def test_a_heartbeat_keeps_only_counts_and_timestamps(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    hb.write_heartbeat("crypto-pullback-forward", {
        "last_run_utc": "2026-12-15T03:31:00+00:00", "signal_date": "2026-12-14", "scanned": 120, "universe": 124,
        "logged": 0, "complete": True, "source": "pc", "r_multiple": 9.99, "coins_with_signals": ["DOGE"],
    }, path=str(path))
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["crypto-pullback-forward"] == {
        "last_run_utc": "2026-12-15T03:31:00+00:00", "signal_date": "2026-12-14", "scanned": 120, "universe": 124,
        "logged": 0, "complete": True, "source": "pc"}
    assert hb.load_heartbeats(str(path)) == saved


def test_heartbeats_for_other_studies_are_kept(tmp_path: Path) -> None:
    path = str(tmp_path / "hb.json")
    hb.write_heartbeat("a", {"last_run_utc": "2026-12-14T03:00:00+00:00", "logged": 1}, path=path)
    hb.write_heartbeat("b", {"last_run_utc": "2026-12-15T03:00:00+00:00", "logged": 0}, path=path)
    assert set(hb.load_heartbeats(path)) == {"a", "b"}


def test_an_older_heartbeat_never_replaces_a_newer_one_when_asked(tmp_path: Path) -> None:
    path = str(tmp_path / "hb.json")
    hb.write_heartbeat("s", {"last_run_utc": "2026-12-15T03:30:00+00:00", "source": "pc"}, path=path)
    hb.write_heartbeat("s", {"last_run_utc": "2026-12-15T00:20:00+00:00", "source": "cloud"}, path=path, only_if_newer=True)
    assert hb.load_heartbeats(path)["s"]["source"] == "pc"
    hb.write_heartbeat("s", {"last_run_utc": "2026-12-16T00:20:00+00:00", "source": "cloud"}, path=path, only_if_newer=True)
    assert hb.load_heartbeats(path)["s"]["source"] == "cloud"


def test_an_unreadable_heartbeat_file_reads_as_empty(tmp_path: Path) -> None:
    path = tmp_path / "hb.json"
    path.write_text("{not json", encoding="utf-8")
    assert hb.load_heartbeats(str(path)) == {}
    assert hb.load_heartbeats(str(tmp_path / "missing.json")) == {}


def test_the_default_path_follows_the_test_environment(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv(hb.PATH_ENV, str(tmp_path / "env.json"))
    assert hb.heartbeat_path() == tmp_path / "env.json"


# ---- the pullback recorder ------------------------------------------------------------------------------------

def test_a_night_without_signals_still_leaves_a_heartbeat(tmp_path: Path) -> None:
    log, beat = tmp_path / "pullbacks.jsonl", tmp_path / "hb.json"
    import pandas as pd

    got = pf.record(dt.date(2026, 12, 15), log_path=str(log), heartbeat=str(beat),
                    universe_loader=lambda: [("BTC", 1e9), ("ETH", 1e9), ("USDC", 1e9)],
                    bars_loader=lambda coin: pd.DataFrame())
    assert got["logged"] == 0 and not log.exists()
    saved = hb.load_heartbeats(str(beat))[pf.STUDY_ID]
    assert (saved["signal_date"], saved["scanned"], saved["universe"], saved["logged"], saved["complete"], saved["source"]) == (
        "2026-12-14", 2, 2, 0, True, "pc")
    assert dt.datetime.fromisoformat(saved["last_run_utc"]).tzinfo is not None


def test_a_scan_that_lost_most_coins_is_not_a_complete_heartbeat(tmp_path: Path) -> None:
    beat = tmp_path / "hb.json"

    def bars(coin: str):
        raise ConnectionError("429")

    pf.record(dt.date(2026, 12, 15), log_path=str(tmp_path / "p.jsonl"), heartbeat=str(beat),
              universe_loader=lambda: [("BTC", 1e9), ("ETH", 1e9)], bars_loader=bars)
    assert hb.load_heartbeats(str(beat))[pf.STUDY_ID]["complete"] is False


def test_a_recorder_told_where_to_log_leaves_no_heartbeat_unless_asked(tmp_path: Path, monkeypatch) -> None:
    """The cloud runner records into a temporary folder: its heartbeat comes through the night's status instead."""
    import pandas as pd

    monkeypatch.setenv(hb.PATH_ENV, str(tmp_path / "default.json"))
    pf.record(dt.date(2026, 12, 15), log_path=str(tmp_path / "p.jsonl"),
              universe_loader=lambda: [("BTC", 1e9)], bars_loader=lambda coin: pd.DataFrame())
    assert not (tmp_path / "default.json").exists()


# ---- the cloud night ------------------------------------------------------------------------------------------

def _quiet_pullbacks(today, *, log_path):
    return {"signal_date": (today - dt.timedelta(days=1)).isoformat(), "scanned": 118, "universe": 120, "logged": 0,
            "total": 0, "coins_with_signals": ["SECRET"]}


def _night(store: Path) -> dict:
    when = dt.datetime(2026, 12, 15, 0, 20, tzinfo=dt.timezone.utc)
    return cc.record(store, clock=lambda: when, crowd=lambda *a, **k: None, levels=lambda **k: None,
                     pullbacks=_quiet_pullbacks)


def test_the_cloud_night_says_how_many_coins_the_pullback_scan_read(tmp_path: Path) -> None:
    _night(tmp_path / "store")
    status = cr.crypto_status(tmp_path / "store")
    assert status["pullbacks"] == "complete"
    assert status["pullback_scan"] == {"scanned": 118, "universe": 120, "logged": 0}


def test_importing_a_cloud_night_carries_its_pullback_heartbeat(tmp_path: Path) -> None:
    store, beat = tmp_path / "store", tmp_path / "hb.json"
    _night(store)
    cc.import_crypto(store, cc.CryptoFiles.inside(tmp_path / "pc"), heartbeats=str(beat))
    saved = hb.load_heartbeats(str(beat))[pf.STUDY_ID]
    assert saved == {"last_run_utc": cr.crypto_status(store)["recorded_at"], "signal_date": "2026-12-14", "scanned": 118,
                     "universe": 120, "logged": 0, "complete": True, "source": "cloud"}


def test_a_cloud_heartbeat_never_hides_a_later_pc_run(tmp_path: Path) -> None:
    store, beat = tmp_path / "store", tmp_path / "hb.json"
    _night(store)
    hb.write_heartbeat(pf.STUDY_ID, {"last_run_utc": "2026-12-15T03:31:00+00:00", "source": "pc"}, path=str(beat))
    cc.import_crypto(store, cc.CryptoFiles.inside(tmp_path / "pc"), heartbeats=str(beat))
    assert hb.load_heartbeats(str(beat))[pf.STUDY_ID]["source"] == "pc"


def test_an_import_into_other_files_leaves_the_default_heartbeat_alone(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv(hb.PATH_ENV, str(tmp_path / "default.json"))
    _night(tmp_path / "store")
    cc.import_crypto(tmp_path / "store", cc.CryptoFiles.inside(tmp_path / "pc"))
    assert not (tmp_path / "default.json").exists()
