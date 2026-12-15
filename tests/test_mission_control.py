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


def test_all_14_locked_studies_tracked_ordered_and_dry_run_verified() -> None:
    mc = build_mission_control(
        now_utc=dt.datetime(2026, 12, 14, 18, 0, tzinfo=dt.timezone.utc),
        verify_scripts=True,
    )
    sm = mc["summary"]
    assert sm["total_locked"] == 14
    assert sm["dry_run_verified_count"] == 14, [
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
for (const tok of ['LOCKED-STUDY GUARDRAIL', 'ZERO-LEAK MODE', '2027-01-15', 'PEAD_AND_REVISIONS', '2027-03-01', 'SELECTOR_LIQUIDITY_BASELINE', 'DRY-RUN OK', '14 / 14']) {
  if (!html.includes(tok)) throw new Error('Mission Control UI missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in Mission Control UI');
console.log('mc_ui_ok');
"""
    rf = tmp_path / "run_mc.js"
    rf.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(rf), str(js), str(pfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "mc_ui_ok" in res.stdout
