"""Unit, zero-leak guardrail, >24h capture-gap, dry-run, and Node.js UI tests for Mission Control (Phase 6)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from src.mission_control import (
    LOCKED_STUDY_SPECS,
    build_mission_control,
    verify_read_script_dry_run,
)
from src.web_terminal import TERMINAL_HTML


def _ledger_locked_ids() -> set:
    ledger = json.loads((Path(__file__).resolve().parents[1] / "configs" / "research_ledger.json").read_text("utf-8"))
    return {s["id"] for s in ledger["studies"] if s.get("status") == "LOCKED"}


def test_all_locked_studies_tracked_ordered_and_dry_run_verified() -> None:
    # Every LOCKED study in the ledger has a spec, so a new registration cannot go untracked; the count follows.
    assert set(LOCKED_STUDY_SPECS) == _ledger_locked_ids()
    n = len(LOCKED_STUDY_SPECS)
    mc = build_mission_control(
        now_utc=dt.datetime(2026, 12, 14, 18, 0, tzinfo=dt.timezone.utc),
        verify_scripts=True,
    )
    sm = mc["summary"]
    assert sm["total_locked"] == n
    assert sm["dry_run_verified_count"] == n, [
        (s["id"], s["read_script"]["error"])
        for s in mc["studies"]
        if not s["read_script"]["dry_run_ok"]
    ]
    # First two unlock milestones must be 2027-01-15 PEAD_AND_REVISIONS and 2027-03-01 SELECTOR_LIQUIDITY_BASELINE
    assert mc["studies"][0]["id"] == "pead-and-revisions"
    assert mc["studies"][0]["read_date"] == "2027-01-15"
    assert mc["studies"][0]["days_remaining"] == 32
    assert mc["studies"][1]["id"] == "selector-liquidity-forward"
    assert mc["studies"][1]["read_date"] == "2027-03-01"
    assert mc["studies"][1]["days_remaining"] == 77
    assert sm["next_unlock_id"] == "pead-and-revisions"

    # Every study in the live ledger has a spec + existing preregistration doc
    for s in mc["studies"]:
        assert s["id"] in LOCKED_STUDY_SPECS
        assert s["prereg_exists"] is True, f"Missing prereg doc for {s['id']}: {s['prereg']}"
        assert s["read_script"]["dry_run_ok"] is True


def test_zero_leak_invariant_and_24h_capture_gap_alerts(tmp_path: Path) -> None:
    """Locked forward study returns/PnLs must NEVER appear in Mission Control output; >24h gaps must alert."""
    data_dir = tmp_path / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    now = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)  # Wednesday

    # 1. Stale (>24h) estimates_archive.db with canary return column that MUST NEVER be read/leaked
    con = sqlite3.connect(str(data_dir / "estimates_archive.db"))
    con.execute("CREATE TABLE estimate_snapshots (snap_date TEXT, forward_return_pct REAL, secret_note TEXT)")
    con.execute("INSERT INTO estimate_snapshots VALUES ('2026-12-10', 888.77, 'CANARY_LOCKED_RETURN_PEAD')")
    con.commit()
    con.close()

    # 2. Fresh (<24h) selector_study.db with canary outcome column
    con = sqlite3.connect(str(data_dir / "selector_study.db"))
    con.execute("CREATE TABLE entries (created_at TEXT, realized_pnl_usd REAL)")
    con.execute("INSERT INTO entries VALUES ('2026-12-16T15:00:00Z', 777666.55)")
    con.commit()
    con.close()

    # 3. Fresh crypto_paper.db with shadow positions + coin_calls carrying canary PnL
    con = sqlite3.connect(str(data_dir / "crypto_paper.db"))
    con.execute("CREATE TABLE positions (book TEXT, created_ms INTEGER, realized_pnl_usd REAL)")
    con.execute("INSERT INTO positions VALUES ('shadow', ?, 555444.33)", (int((now - dt.timedelta(hours=3)).timestamp() * 1000),))
    con.execute("INSERT INTO positions VALUES ('desk', ?, -111222.0)", (int((now - dt.timedelta(hours=1)).timestamp() * 1000),))
    con.execute("CREATE TABLE coin_calls (logged_ms INTEGER, forward_return REAL)")
    con.execute("INSERT INTO coin_calls VALUES (?, 444333.22)", (int((now - dt.timedelta(days=2)).timestamp() * 1000),))
    con.commit()
    con.close()

    # 4. Stale (>24h) 24/7 JSONL forward log with canary return field
    (data_dir / "crypto_pullback_forward_log.jsonl").write_text(
        json.dumps({"ts_utc": "2026-12-14T10:00:00Z", "r_multiple": 99.99, "canary": "CANARY_PULLBACK_ALPHA"}) + "\n",
        encoding="utf-8",
    )

    mc = build_mission_control(
        base_dir=str(tmp_path),
        now_utc=now,
        verify_scripts=False,
    )
    serialized = json.dumps(mc)

    # STRICT ZERO-LEAK ASSERTION: none of the canary outcomes/returns may ever leak!
    for forbidden in (
        "CANARY_LOCKED_RETURN_PEAD",
        "CANARY_PULLBACK_ALPHA",
        "888.77",
        "777666",
        "555444",
        "444333",
        "99.99",
    ):
        assert forbidden not in serialized, f"LOCKED RETURN LEAKED: {forbidden}"

    by_id = {s["id"]: s for s in mc["studies"]}
    # Stale estimates_archive (6 days old on Wednesday) -> GAP_ALERT (>24h)
    assert by_id["pead-and-revisions"]["row_count"] == 1
    assert by_id["pead-and-revisions"]["gap_alert"] is True
    assert by_id["pead-and-revisions"]["health"] == "GAP_ALERT"
    assert by_id["pead-and-revisions"]["stale_over_24h"] is True

    # Fresh selector_study (3h old) -> OK
    assert by_id["selector-liquidity-forward"]["row_count"] == 1
    assert by_id["selector-liquidity-forward"]["gap_alert"] is False
    assert by_id["selector-liquidity-forward"]["health"] == "OK"

    # Shadow count strictly counts ONLY book='shadow' (1 row, ignoring desk row!)
    assert by_id["crypto-playbooks-forward"]["row_count"] == 1
    assert by_id["crypto-playbooks-forward"]["health"] == "OK"

    # Stale 24/7 crypto pullback JSONL (56h old) -> GAP_ALERT
    assert by_id["crypto-pullback-forward"]["row_count"] == 1
    assert by_id["crypto-pullback-forward"]["gap_alert"] is True
    assert by_id["crypto-pullback-forward"]["health"] == "GAP_ALERT"

    # Missing daily archive -> MISSING + gap_alert
    assert by_id["discover-lens-forward"]["health"] == "MISSING"
    assert by_id["discover-lens-forward"]["gap_alert"] is True

    # Manual fills -> WAITING_DATA (not a broken cron gap alert!)
    assert by_id["o1-fill-k"]["health"] == "WAITING_DATA"
    assert by_id["o1-fill-k"]["gap_alert"] is False

    # Gap alerts sorted by nearest unlock date first -> pead-and-revisions at index 0
    assert mc["gap_alerts"][0]["id"] == "pead-and-revisions"


def test_dry_run_verifier_error_handling() -> None:
    bad_mod = verify_read_script_dry_run("src.does_not_exist_xyz", "main")
    assert bad_mod["ok"] is False and "Import failed" in str(bad_mod["error"])
    bad_fn = verify_read_script_dry_run("src.mission_control", "nonexistent_fn_xyz")
    assert bad_fn["ok"] is False and "missing" in str(bad_fn["error"])


def test_mission_control_node_ui_render(tmp_path: Path) -> None:
    assert 'id="l-mission-control"' in TERMINAL_HTML
    assert "/desk/api/mission-control" in TERMINAL_HTML
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    mc = build_mission_control(
        now_utc=dt.datetime(2026, 12, 14, 18, 0, tzinfo=dt.timezone.utc),
        verify_scripts=True,
    )
    pfile = tmp_path / "mc.json"
    pfile.write_text(json.dumps(mc), encoding="utf-8")
    js = tmp_path / "desk.js"
    js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")

    runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const mc = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', title: '', style: {},
  dataset: {}, classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => fakeEl(), querySelectorAll: () => [], scrollIntoView: noop,
  focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  setInterval: () => 0, clearInterval: noop, requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop }, location: { hash: '', search: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, getElementById: id => (byId[id] || (byId[id] = fakeEl())),
    createElement: () => fakeEl(), querySelector: () => fakeEl(), querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
ctx.renderMissionControl(mc);
const html = byId['l-mission-control'].innerHTML;
for (const tok of ['LOCKED-STUDY GUARDRAIL', 'ZERO-LEAK MODE', '2027-01-15', 'PEAD_AND_REVISIONS', '2027-03-01', 'SELECTOR_LIQUIDITY_BASELINE', 'DRY-RUN OK', '__N__ / __N__']) {
  if (!html.includes(tok)) throw new Error('Mission Control UI missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in Mission Control UI');
console.log('mc_ui_ok');
"""
    rf = tmp_path / "run_mc.js"
    rf.write_text(runner.replace("__N__", str(len(LOCKED_STUDY_SPECS))), encoding="utf-8")
    res = subprocess.run([node, str(rf), str(js), str(pfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "mc_ui_ok" in res.stdout


# ---- Phase 1 hardening (roadmap 2026-12-14): heartbeats and the cloud recorder strip ------------------------------

WED = dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)


def _beat(base: Path, study: str, **record: object) -> None:
    path = base / "data" / "capture_heartbeats.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    saved[study] = record
    path.write_text(json.dumps(saved), encoding="utf-8")


def _cloud(base: Path, *, stocks: object = None, crypto: object = None) -> None:
    store = base / "data" / "cloud_records"
    (store / ".git").mkdir(parents=True, exist_ok=True)
    (store / "state").mkdir(parents=True, exist_ok=True)
    if stocks is not None:
        (store / "state" / "last_night.json").write_text(json.dumps(stocks), encoding="utf-8")
    if crypto is not None:
        (store / "state" / "last_crypto_night.json").write_text(json.dumps(crypto), encoding="utf-8")


def _study(mc: dict, sid: str) -> dict:
    return {s["id"]: s for s in mc["studies"]}[sid]


def test_a_quiet_night_with_a_fresh_heartbeat_is_ok_quiet_not_a_gap(tmp_path: Path) -> None:
    _beat(tmp_path, "crypto-pullback-forward", last_run_utc="2026-12-16T03:31:00+00:00", signal_date="2026-12-15",
          scanned=118, universe=120, logged=0, complete=True, source="pc")
    mc = build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False)
    pull = _study(mc, "crypto-pullback-forward")
    assert (pull["health"], pull["gap_alert"]) == ("OK_QUIET", False)
    assert "118/120" in pull["gap_reason"] and "0 new" in pull["gap_reason"]
    assert pull["heartbeat"]["source"] == "pc" and pull["heartbeat"]["age_hours"] == 14.5
    assert "crypto-pullback-forward" not in {a["id"] for a in mc["gap_alerts"]}
    assert mc["summary"]["quiet_count"] == 1


@pytest.mark.parametrize("record", [
    {"last_run_utc": "2026-12-15T01:00:00+00:00", "logged": 0, "complete": True},       # 41h old: the job stalled
    {"last_run_utc": "2026-12-16T03:31:00+00:00", "logged": 0, "complete": False},      # most coins unread
    {"last_run_utc": "2026-12-16T03:31:00+00:00", "logged": 0},                         # complete not confirmed
    {"last_run_utc": "2026-12-16T03:31:00+00:00", "logged": 2, "complete": True},       # signals logged, rows gone
])
def test_a_heartbeat_that_does_not_vouch_for_the_night_keeps_the_alert(tmp_path: Path, record: dict) -> None:
    _beat(tmp_path, "crypto-pullback-forward", **record)
    pull = _study(build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False),
                  "crypto-pullback-forward")
    assert pull["health"] == "MISSING" and pull["gap_alert"] is True


def test_stale_rows_with_a_fresh_quiet_heartbeat_are_ok_quiet(tmp_path: Path) -> None:
    data = tmp_path / "data"
    data.mkdir(parents=True)
    (data / "crypto_pullback_forward_log.jsonl").write_text(
        json.dumps({"ts_utc": "2026-12-12T03:00:00Z", "coin": "DOGE"}) + "\n", encoding="utf-8")
    _beat(tmp_path, "crypto-pullback-forward", last_run_utc="2026-12-16T03:31:00+00:00", logged=0, complete=True,
          scanned=118, universe=120)
    pull = _study(build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False),
                  "crypto-pullback-forward")
    assert (pull["health"], pull["row_count"]) == ("OK_QUIET", 1)


def test_the_cloud_recorder_strip_reports_both_jobs(tmp_path: Path) -> None:
    _cloud(tmp_path, stocks={"session": "2026-12-15", "chains": "complete", "followups": "complete",
                             "estimates": "complete", "chain_symbols": 64, "chain_requested": 64,
                             "estimate_symbols": 301, "recorded_at": "2026-12-15T23:40:00+00:00"},
           crypto={"day": "2026-12-16", "crowding": "complete", "maps": "partial", "pullbacks": "complete",
                   "recorded_at": "2026-12-16T00:25:00+00:00"})
    cloud = build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False)["cloud_recorder"]
    assert cloud["configured"] is True
    stocks, crypto = cloud["stocks"], cloud["crypto"]
    assert (stocks["health"], stocks["night"], stocks["parts"]) == (
        "OK", "2026-12-15", {"chains": "complete", "followups": "complete", "estimates": "complete"})
    assert stocks["counts"] == {"chain_symbols": 64, "chain_requested": 64, "estimate_symbols": 301}
    assert stocks["age_hours"] == 18.3
    assert (crypto["health"], crypto["night"], crypto["parts"]["maps"]) == ("PARTIAL", "2026-12-16", "partial")


def test_an_old_cloud_night_is_stale_and_a_missing_store_is_not_set_up(tmp_path: Path) -> None:
    _cloud(tmp_path, stocks={"session": "2026-12-11", "chains": "complete", "followups": "complete",
                             "estimates": "complete", "recorded_at": "2026-12-11T23:40:00+00:00"})
    cloud = build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False)["cloud_recorder"]
    assert cloud["stocks"]["health"] == "STALE" and cloud["crypto"]["health"] == "NO_STATUS"
    bare = build_mission_control(base_dir=str(tmp_path / "elsewhere"), now_utc=WED, verify_scripts=False)
    assert bare["cloud_recorder"]["configured"] is False
    assert bare["cloud_recorder"]["stocks"]["health"] == "NOT_SET_UP"


def test_heartbeats_and_cloud_status_never_leak_anything_but_counts(tmp_path: Path) -> None:
    _beat(tmp_path, "crypto-pullback-forward", last_run_utc="2026-12-16T03:31:00+00:00", logged=0, complete=True,
          r_multiple=31.4159, note="CANARY_HEARTBEAT_RETURN")
    _cloud(tmp_path, stocks={"session": "2026-12-15", "chains": "complete", "recorded_at": "2026-12-15T23:40:00+00:00",
                             "pnl_usd": 27182.8, "secret": "CANARY_CLOUD_PNL"},
           crypto={"day": "2026-12-16", "pullbacks": "complete", "recorded_at": "2026-12-16T00:25:00+00:00",
                   "win_rate": 0.8675309})
    serialized = json.dumps(build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False))
    for forbidden in ("CANARY_HEARTBEAT_RETURN", "31.4159", "CANARY_CLOUD_PNL", "27182", "8675309", "r_multiple",
                      "pnl_usd", "win_rate"):
        assert forbidden not in serialized, forbidden


def test_mission_control_node_ui_shows_quiet_nights_and_the_cloud_strip(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    _beat(tmp_path, "crypto-pullback-forward", last_run_utc="2026-12-16T03:31:00+00:00", signal_date="2026-12-15",
          scanned=118, universe=120, logged=0, complete=True, source="cloud")
    _cloud(tmp_path, stocks={"session": "2026-12-15", "chains": "complete", "followups": "complete",
                             "estimates": "partial", "chain_symbols": 64, "chain_requested": 64, "estimate_symbols": 12,
                             "recorded_at": "2026-12-15T23:40:00+00:00"},
           crypto={"day": "2026-12-16", "crowding": "complete", "maps": "complete", "pullbacks": "complete",
                   "recorded_at": "2026-12-16T00:25:00+00:00"})
    mc = build_mission_control(base_dir=str(tmp_path), now_utc=WED, verify_scripts=False)
    pfile = tmp_path / "mc.json"
    pfile.write_text(json.dumps(mc), encoding="utf-8")
    js = tmp_path / "desk.js"
    js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const mc = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', title: '', style: {},
  dataset: {}, classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => fakeEl(), querySelectorAll: () => [], scrollIntoView: noop,
  focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  setInterval: () => 0, clearInterval: noop, requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop }, location: { hash: '', search: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, getElementById: id => (byId[id] || (byId[id] = fakeEl())),
    createElement: () => fakeEl(), querySelector: () => fakeEl(), querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
ctx.renderMissionControl(mc);
const html = byId['l-mission-control'].innerHTML;
for (const tok of ['Cloud Recorder Health', 'options-data', 'Stocks + estimates', 'Crypto studies', '2026-12-15',
                   'estimates partial', 'PARTIAL', 'OK_QUIET', '118/120', '1 quiet']) {
  if (!html.includes(tok)) throw new Error('Mission Control UI missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in Mission Control UI');
ctx.renderMissionControl(Object.assign({}, mc, { cloud_recorder: { configured: false, stocks: { health: 'NOT_SET_UP' }, crypto: { health: 'NOT_SET_UP' } } }));
const bare = byId['l-mission-control'].innerHTML;
if (!bare.includes('opt lab cloud-sync')) throw new Error('not-set-up strip lacks the set-up hint');
if (/NaN|undefined/.test(bare)) throw new Error('NaN/undefined in bare strip');
console.log('mc_cloud_ui_ok');
"""
    rf = tmp_path / "run_mc_cloud.js"
    rf.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(rf), str(js), str(pfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "mc_cloud_ui_ok" in res.stdout
