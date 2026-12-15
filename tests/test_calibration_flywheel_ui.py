"""Phase 2 (roadmap 2026-12-14) screens and commands: the O1 sprint bar and markout modal, the Core holdings editor,
the Mastery Flywheel strip on /decide, `opt review --weekly` and `opt desk log-fill`."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner

from src import fill_experiment as fx

NODE_PRELUDE = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const data = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', outerHTML: '', textContent: '', value: '', className: '', title: '', style: {},
  dataset: {}, classList: { toggle: noop, add: noop, remove: noop, contains: () => false }, setAttribute: noop,
  getAttribute: () => null, addEventListener: noop, querySelector: () => null, querySelectorAll: () => [],
  scrollIntoView: noop, focus: noop, blur: noop, showModal: noop, close: noop, open: false, appendChild: noop });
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
"""


def _node(tmp_path: Path, page_html: str, data: Any, body: str, name: str) -> str:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js = tmp_path / f"{name}.page.js"
    js.write_text(page_html.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    dfile = tmp_path / f"{name}.json"
    dfile.write_text(json.dumps(data), encoding="utf-8")
    runner = tmp_path / f"{name}.run.js"
    runner.write_text(NODE_PRELUDE + body, encoding="utf-8")
    res = subprocess.run([node, str(runner), str(js), str(dfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    return res.stdout


SPRINT = {"target": 20, "filled": 3, "attempts": 5, "remaining": 17, "pct": 15.0, "pending_markouts": 2,
          "min_age_minutes": 15, "counts_only": True,
          "pending": [{"fill_id": 7, "ts_utc": "2026-12-15T15:20:00Z", "ticker": "SPY", "structure": "O1 Bull Put 550/520",
                       "side": "SELL", "age_minutes": 40.0, "has_legs": True},
                      {"fill_id": 9, "ts_utc": "2026-12-15T15:40:00Z", "ticker": "QQQ", "structure": "O1 Bull Put",
                       "side": "SELL", "age_minutes": 20.0, "has_legs": False}],
          "note": "Counts only until 20 filled O1 orders"}


def test_desk_sprint_bar_and_markout_modal_render_counts_only(tmp_path: Path) -> None:
    from src.web_terminal import TERMINAL_HTML

    assert 'id="b-o1-sprint"' in TERMINAL_HTML and 'id="tm-o1-sprint"' in TERMINAL_HTML
    assert 'id="markout-modal"' in TERMINAL_HTML
    for route in ("/desk/api/pending-markouts", "/desk/api/fill-markout", "/desk/api/core-holdings"):
        assert route in TERMINAL_HTML
    out = _node(tmp_path, TERMINAL_HTML, SPRINT, r"""
vm.runInContext(src, ctx);
const bar = ctx.o1SprintBarHtml(data);
for (const tok of ['O1 20-Fill Sprint', '3 / 20 fills', '17 to go', '2 pending markouts', 'Quick-Log Fill']) {
  if (!bar.includes(tok)) throw new Error('sprint bar missing ' + tok);
}
ctx.renderMarkoutList(data);
const modal = byId['markout-list'].innerHTML;
for (const tok of ['#7', 'SPY', 'O1 Bull Put 550/520', '40m', 'Fetch live mid', 'Save markout', '#9', 'no legs']) {
  if (!modal.includes(tok)) throw new Error('markout modal missing ' + tok);
}
const empty = ctx.o1SprintBarHtml(Object.assign({}, data, { pending_markouts: 0, pending: [] }));
if (!empty.includes('0 pending markouts')) throw new Error('empty sprint wrong');
for (const html of [bar, modal, empty]) {
  if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in sprint UI');
  if (/ k =|median k|mean k/i.test(html)) throw new Error('sprint shows a k value before 20 fills');
}
console.log('sprint_ui_ok');
""", "sprint")
    assert "sprint_ui_ok" in out


def test_desk_core_holdings_editor_renders_rows_and_an_add_line(tmp_path: Path) -> None:
    from src.web_terminal import TERMINAL_HTML

    assert 'id="b-core-holdings"' in TERMINAL_HTML
    out = _node(tmp_path, TERMINAL_HTML, {"VTI": 12.5, "VXUS": 4}, r"""
vm.runInContext(src, ctx);
const html = ctx.coreHoldingsEditorHtml(data);
for (const tok of ['Core Holdings', 'VTI', '12.5', 'VXUS', 'Add row', 'Save Core Holdings', 'SPY-beta']) {
  if (!html.includes(tok)) throw new Error('core holdings editor missing ' + tok);
}
const none = ctx.coreHoldingsEditorHtml({});
if (!none.includes('No Core holdings saved')) throw new Error('empty editor wrong');
if (/NaN|undefined/.test(html + none)) throw new Error('NaN/undefined in core holdings editor');
console.log('core_ui_ok');
""", "core")
    assert "core_ui_ok" in out


def test_decide_weekly_review_shows_the_mastery_flywheel(tmp_path: Path) -> None:
    from src.decision_hub.web_page import DECIDE_HTML

    review = {"window_days": 7, "window_label": "Last 7d", "total_closed": 0, "total_pnl_usd": 0.0, "by_desk": {},
              "matrix_2x2": {}, "post_loss_tilt": {}, "chart_read_adherence": {}, "breaks_stop_traps": {},
              "broke_rules": {}, "tilt_guard": {}, "takeaways": [],
              "mastery_flywheel": {"window_days": 7,
                                   "o1_fills": {"week": 2, "total": 3, "target": 20, "pct": 15.0},
                                   "replay_reps": {"week": 3, "total": 5, "target": 50, "pct": 10.0,
                                                   "crypto_total": 3, "options_total": 2},
                                   "thesis_tags": {"week_tagged": 2, "week_total": 3, "week_pct": 66.7, "tagged": 3,
                                                   "total": 5, "pct": 60.0}}}
    out = _node(tmp_path, DECIDE_HTML, review, r"""
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
ctx.__S.weeklyReview = data;
const html = ctx.weeklyReviewCardHtml();
for (const tok of ['Mastery Flywheel', 'O1 real fills', '3 / 20', '+2 this week', 'Blind replay reps', '5 / 50',
                   '+3 this week', '3 crypto', '2 options', 'Thesis-tagged plans', '60%', '67% this week']) {
  if (!html.includes(tok)) throw new Error('flywheel missing ' + tok);
}
data.mastery_flywheel.window_days = 30;
const thirty = ctx.weeklyReviewCardHtml();
if (!thirty.includes('+2 in 30d') || !thirty.includes('+3 in 30d')) throw new Error('30d flywheel mislabelled');
data.mastery_flywheel.thesis_tags = { week_tagged: 0, week_total: 0, week_pct: null, tagged: 0, total: 0, pct: null };
const empty = ctx.weeklyReviewCardHtml();
if (/NaN|undefined/.test(html + thirty + empty)) throw new Error('NaN/undefined in flywheel');
console.log('flywheel_ui_ok');
""", "flywheel")
    assert "flywheel_ui_ok" in out


# ---- opt review --weekly ----------------------------------------------------------------------------------------

REVIEW = {"window_label": "Last 7d", "total_closed": 4, "total_pnl_usd": -120.0,
          "matrix_2x2": {"deserved_win": {"count": 1}, "disciplined_loss": {"count": 1}, "lucky_win": {"count": 1},
                         "self_inflicted_loss": {"count": 1}, "good_process_rate": 50.0},
          "post_loss_tilt": {"tilt_entries": {"count": 1, "total_pnl_usd": -80.0}},
          "chart_read_adherence": {"adhered": {"count": 2, "total_pnl_usd": 40.0},
                                   "overridden": {"count": 1, "total_pnl_usd": -60.0}, "untagged_count": 1},
          "broke_rules": {"count": 1, "dollar_cost_usd": 90.0},
          "tilt_guard": {"triggered": True, "severity": "soft_cooldown"},
          "breaks_stop_traps": {"total_violations": 0},
          "mastery_flywheel": {"o1_fills": {"week": 1, "total": 3, "target": 20},
                               "replay_reps": {"week": 4, "total": 9, "target": 50},
                               "thesis_tags": {"pct": 60.0, "week_pct": 50.0}},
          "takeaways": ["Rule breaks cost $90 across 1 trade(s)."]}


@pytest.fixture
def locked_canaries(tmp_path: Path, monkeypatch) -> Path:
    """Locked study archives seeded with canary returns that no digest may ever print."""
    data = tmp_path / "data"
    data.mkdir()
    with closing(sqlite3.connect(data / "estimates_archive.db")) as con, con:
        con.execute("CREATE TABLE estimate_snapshots (snap_date TEXT, forward_return REAL, note TEXT)")
        con.execute("INSERT INTO estimate_snapshots VALUES ('2026-12-01', 818.1818, 'CANARY_REVISIONS_RETURN')")
    (data / "crypto_pullback_forward_log.jsonl").write_text(
        json.dumps({"ts_utc": "2026-12-14T03:00:00Z", "r_multiple": 7.777, "canary": "CANARY_PULLBACK_R"}) + "\n",
        encoding="utf-8")
    from src import mission_control, trader_review

    real = mission_control.build_mission_control
    monkeypatch.setattr(mission_control, "build_mission_control",
                        lambda **kw: real(**{**kw, "base_dir": str(tmp_path),
                                             "now_utc": dt.datetime(2026, 12, 16, 18, 0, tzinfo=dt.timezone.utc)}))
    monkeypatch.setattr(trader_review, "build_weekly_review", lambda **kw: REVIEW)
    return tmp_path


def test_the_weekly_digest_combines_review_and_mission_control_without_locked_returns(locked_canaries: Path) -> None:
    from src.cli.main import cli

    got = CliRunner().invoke(cli, ["review", "--weekly"], obj={})
    assert got.exit_code == 0, got.output
    out = got.output
    for tok in ("Sunday Quant Digest", "Process x Outcome", "deserved 1", "self-inflicted 1", "good process 50%",
                "Tilt guard: ACTIVE (soft cooldown)", "1 post-loss entry", "Rule-break cost: $90",
                "Chart Read: adhered 2", "overrode 1", "Capture gaps:", "PEAD_AND_REVISIONS",
                "Next unlock: PEAD_AND_REVISIONS 2027-01-15 (30d)", "O1 fills 3/20", "replay reps 9/50"):
        assert tok in out, tok
    for forbidden in ("CANARY", "818.18", "7.777", "r_multiple", "forward_return"):
        assert forbidden not in out, forbidden


def test_the_weekly_digest_can_post_to_discord(locked_canaries: Path, monkeypatch) -> None:
    from src import notifications
    from src.cli.main import cli

    sent: list = []
    monkeypatch.setattr(notifications, "send_discord_embed", lambda embed, **kw: sent.append(embed) or True)
    got = CliRunner().invoke(cli, ["review", "--weekly", "--discord"], obj={})
    assert got.exit_code == 0, got.output
    assert len(sent) == 1 and "Sunday Quant Digest" in sent[0]["title"]
    blob = json.dumps(sent[0])
    assert "Capture gaps" in blob and "CANARY" not in blob and "818.18" not in blob
    assert "Posted to Discord" in got.output


def test_the_weekly_digest_says_when_discord_is_not_set_up(locked_canaries: Path, monkeypatch) -> None:
    from src import notifications
    from src.cli.main import cli

    monkeypatch.setattr(notifications, "send_discord_embed", lambda embed, **kw: False)
    got = CliRunner().invoke(cli, ["review", "--weekly", "--discord"], obj={})
    assert got.exit_code == 1 and "DISCORD_WEBHOOK_URL" in got.output


def test_review_without_weekly_explains_itself() -> None:
    from src.cli.main import cli

    got = CliRunner().invoke(cli, ["review"], obj={})
    assert got.exit_code == 2 and "--weekly" in got.output


# ---- opt desk log-fill -----------------------------------------------------------------------------------------

def test_log_fill_attaches_the_timing_bucket_and_chart_read(tmp_path: Path, monkeypatch) -> None:
    from src import execution_coach
    from src.cli.main import cli

    db = tmp_path / "fills.db"
    monkeypatch.setattr(execution_coach, "auto_chart_read_stance", lambda ticker: ("UPTREND PULLBACK", "3M"))
    got = CliRunner().invoke(cli, ["desk", "log-fill", "--ticker", "spy", "--structure", "O1 Bull Put 550/520",
                                   "--side", "SELL", "--bid", "1.00", "--ask", "1.20", "--limit", "1.10",
                                   "--ts", "2026-12-15T17:05:00Z", "--legs", "SPY261218P00550000:1,SPY261218P00520000:-1",
                                   "--db", str(db)], obj={})
    assert got.exit_code == 0, got.output
    row = fx.list_real_fills(str(db))[0]
    assert (row["ticker"], row["filled"], row["fill_price"]) == ("SPY", 1, 1.10)
    assert row["timing_bucket"] == "11:30-13:30 ET (12:00 Optimal)"
    assert (row["chart_read_stance"], row["chart_read_interval"]) == ("UPTREND PULLBACK", "3M")
    assert json.loads(row["legs_json"]) == [{"contract": "SPY261218P00550000", "ratio": 1},
                                            {"contract": "SPY261218P00520000", "ratio": -1}]
    assert "O1 sprint 1/20 filled" in got.output and "k =" not in got.output


def test_log_fill_records_an_abort_and_keeps_a_given_stance(tmp_path: Path, monkeypatch) -> None:
    from src import execution_coach
    from src.cli.main import cli

    db = tmp_path / "fills.db"
    monkeypatch.setattr(execution_coach, "auto_chart_read_stance",
                        lambda ticker: (_ for _ in ()).throw(AssertionError("looked up a stance it was given")))
    got = CliRunner().invoke(cli, ["desk", "log-fill", "--ticker", "QQQ", "--structure", "O1 Bull Put", "--side", "SELL",
                                   "--bid", "2", "--ask", "2.3", "--limit", "2.2", "--aborted", "--stance", "CHOP",
                                   "--db", str(db)], obj={})
    assert got.exit_code == 0, got.output
    row = fx.list_real_fills(str(db))[0]
    assert (row["filled"], row["fill_price"], row["chart_read_stance"]) == (0, None, "CHOP")
    assert row["timing_bucket"]


@pytest.mark.parametrize("legs", ["SPY261218P00550000", "SPY261218P00550000:x", "bad contract:1"])
def test_log_fill_refuses_malformed_legs(tmp_path: Path, legs: str) -> None:
    from src.cli.main import cli

    got = CliRunner().invoke(cli, ["desk", "log-fill", "--ticker", "SPY", "--structure", "O1", "--side", "SELL",
                                   "--bid", "1", "--ask", "1.2", "--limit", "1.1", "--legs", legs,
                                   "--db", str(tmp_path / "f.db")], obj={})
    assert got.exit_code != 0 and not (tmp_path / "f.db").exists()


def test_desk_without_a_subcommand_still_opens_the_terminal(monkeypatch) -> None:
    from src.cli.main import cli
    import src.tui.app as app

    opened: list = []
    monkeypatch.setattr(app, "run_desk", lambda **kw: opened.append(kw))
    got = CliRunner().invoke(cli, ["desk", "--tab", "book", "--offline"], obj={})
    assert got.exit_code == 0, got.output
    assert opened == [{"initial_tab": "book", "offline": True}]


def test_quick_log_never_carries_the_last_staged_tickets_stance(tmp_path: Path) -> None:
    """A quick-logged fill is a different order: the last staged ticket's Chart Read and thesis must not ride along."""
    from src.web_terminal import TERMINAL_HTML

    out = _node(tmp_path, TERMINAL_HTML, {}, r"""
vm.runInContext(src, ctx);
const thesis = ctx.document.getElementById('tm-thesis'); thesis.value = 'old ticket thesis';
const setup = ctx.document.getElementById('tm-setup'); setup.value = 'BREAKOUT';
const crBadge = ctx.document.getElementById('tm-cr-badge'); crBadge.innerHTML = '<span>3M · UPTREND PULLBACK</span>';
const paperBtn = ctx.document.getElementById('tm-log-paper-btn'); paperBtn.style.display = '';
const filledCb = ctx.document.getElementById('lf-filled'); filledCb.checked = false;
const kBadge = ctx.document.getElementById('lf-k-badge'); kBadge.textContent = 'k = 0.20 (PASS <=0.35)';
vm.runInContext("LAST_STAGED_OBJ = { ticket: { thesis_lock: { chart_read_stance: 'UPTREND PULLBACK', chart_read_interval: '3M' } } };", ctx);
const before = JSON.parse(vm.runInContext('JSON.stringify(currentStagedThesisMeta())', ctx));
if (before.chart_read_stance !== 'UPTREND PULLBACK') throw new Error('fixture did not stage a stance');
ctx.openQuickFillLog();
const after = JSON.parse(vm.runInContext('JSON.stringify(currentStagedThesisMeta())', ctx));
if (after.chart_read_stance || after.chart_read_interval || after.thesis_note || after.setup_tag) {
  throw new Error('quick-log kept the staged ticket meta: ' + JSON.stringify(after));
}
if (crBadge.innerHTML.includes('UPTREND PULLBACK')) throw new Error('quick-log kept old Chart Read badge');
if (paperBtn.style.display !== 'none') throw new Error('quick-log left paper log button visible');
if (filledCb.checked !== true) throw new Error('quick-log did not reset filled checkbox');
if (kBadge.textContent !== 'k = —') throw new Error('quick-log kept old k badge: ' + kBadge.textContent);
console.log('quick_log_clean_ok');
""", "quicklog")
    assert "quick_log_clean_ok" in out
