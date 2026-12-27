"""Unit, guardrail, HTTP route, and Node.js UI tests for Weekly Review & Behavioral Tilt Guard (Phase 5)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.trader_review import (
    build_weekly_review,
    classify_chart_read_adherence,
    compute_tilt_cooldown,
)
from src.web_terminal import TERMINAL_HTML


def _build_review_fixtures(tmp_path: Path) -> Dict[str, Any]:
    now_dt = dt.datetime(2026, 12, 14, 18, 0, tzinfo=dt.timezone.utc)
    now_ms = int(now_dt.timestamp() * 1000)
    h_ms = 3_600_000

    # 1. own_picks.db: 1 deserved win (adhered) + 1 BROKE_RULES loss (overrode CHOP)
    picks_db = str(tmp_path / "own_picks.db")
    con = sqlite3.connect(picks_db)
    con.execute(
        """
        CREATE TABLE picks (
            pick_id INTEGER PRIMARY KEY, date TEXT, exit_date TEXT, ticker TEXT, side TEXT,
            entry_price REAL, exit_price REAL, shares REAL, stop_price REAL, status TEXT,
            close_tag TEXT, chart_read_stance TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO picks VALUES (1,'2026-12-10','2026-12-12','NVDA','LONG',100.0,115.0,10.0,95.0,'CLOSED','PLAN_WORKED','BULLISH PULLBACK')"
    )
    con.execute(
        "INSERT INTO picks VALUES (2,'2026-12-11','2026-12-13','AMD','LONG',100.0,90.0,20.0,95.0,'CLOSED','BROKE_RULES','CHOP / STAND ASIDE')"
    )
    con.commit()
    con.close()

    # 2. paper_trades.db: 1 disciplined loss (adhered)
    opts_db = str(tmp_path / "paper_trades.db")
    con = sqlite3.connect(opts_db)
    con.execute(
        """
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY, date TEXT, exit_date TEXT, ticker TEXT, strategy_name TEXT,
            opt_type TEXT, pnl_usd REAL, max_loss_usd REAL, status TEXT, close_tag TEXT, chart_read_stance TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO trades VALUES (1,'2026-12-10','2026-12-13','SPY','Bull Put Spread','put',-150.0,500.0,'CLOSED','THESIS_WRONG','LONG PULLBACK')"
    )
    con.commit()
    con.close()

    # 3. crypto_paper.db:
    #   - desk loss #1 closed 3h ago (-$250)
    #   - desk loss #2 opened 45m after loss #1 (TILT < 4h!) & closed 1h ago (-$300, BROKE_RULES via oversized) -> 2 consec losses!
    #   - desk lucky win closed 2 days ago (+$120, late_entry -> Bad Process x Win)
    #   - shadow loss (MUST BE IGNORED!)
    #   - plan_journal with BREAKS stop-trap violation
    cr_db = str(tmp_path / "crypto_paper.db")
    con = sqlite3.connect(cr_db)
    con.executescript(
        """
        CREATE TABLE positions (
            id INTEGER PRIMARY KEY, book TEXT, coin TEXT, side TEXT, status TEXT,
            created_ms INTEGER, opened_ms INTEGER, closed_ms INTEGER,
            realized_pnl_usd REAL, r_multiple REAL, close_tag TEXT, override_reason TEXT
        );
        CREATE TABLE plan_journal (
            id INTEGER PRIMARY KEY, logged_ms INTEGER, fill_ms INTEGER, resolved_ms INTEGER,
            coin TEXT, side TEXT, status TEXT, risk_usd REAL, r_multiple REAL,
            measured_key TEXT, card_json TEXT, chart_read_stance TEXT
        );
        """
    )
    # Lucky win 48h ago
    con.execute(
        "INSERT INTO positions VALUES (1,'desk','BTC','long','closed',?,?,?,120.0,0.8,'late_entry','')",
        (now_ms - 52 * h_ms, now_ms - 52 * h_ms, now_ms - 48 * h_ms),
    )
    # Loss #1 closed 3h ago (today)
    loss1_close = now_ms - 3 * h_ms
    con.execute(
        "INSERT INTO positions VALUES (2,'desk','ETH','long','closed',?,?,?,-250.0,-1.0,'thesis_wrong','')",
        (now_ms - 10 * h_ms, now_ms - 10 * h_ms, loss1_close),
    )
    # Loss #2 opened 45m after Loss #1 (post-loss tilt!) & closed 1h ago (today)
    tilt_open = loss1_close + 45 * 60_000
    con.execute(
        "INSERT INTO positions VALUES (3,'desk','SOL','long','closed',?,?,?,-300.0,-1.5,'oversized','')",
        (tilt_open, tilt_open, now_ms - 1 * h_ms),
    )
    # Shadow book massive loss MUST be strictly ignored!
    con.execute(
        "INSERT INTO positions VALUES (99,'shadow','BTC','short','closed',?,?,?,-99999.0,-50.0,'BROKE_RULES','')",
        (now_ms - 2 * h_ms, now_ms - 2 * h_ms, now_ms - 1 * h_ms),
    )
    # Plan journal BREAKS stop-trap violation
    card_breaks = json.dumps({"measured": {"finding": "BREAKS", "key": "line:pdl"}})
    con.execute(
        "INSERT INTO plan_journal VALUES (1,?,?,?,'BTC','long','stop',100.0,-1.0,'line:pdl',?,'BULLISH BREAKOUT')",
        (now_ms - 30 * h_ms, now_ms - 30 * h_ms, now_ms - 24 * h_ms, card_breaks),
    )
    con.commit()
    con.close()

    # 4. crypto_replay.db with 2 BREAKS stop-trap violations
    rep_db = str(tmp_path / "crypto_replay.db")
    con = sqlite3.connect(rep_db)
    con.execute("CREATE TABLE crypto_replay_reps (id INTEGER PRIMARY KEY, created_ms INTEGER, breaks_stop_trap INTEGER)")
    con.execute("INSERT INTO crypto_replay_reps VALUES (1,?,1)", (now_ms - 12 * h_ms,))
    con.execute("INSERT INTO crypto_replay_reps VALUES (2,?,1)", (now_ms - 6 * h_ms,))
    con.execute("INSERT INTO crypto_replay_reps VALUES (3,?,0)", (now_ms - 4 * h_ms,))
    con.commit()
    con.close()

    # 5. Profiles with tight daily loss cap so >50% daily loss utilization triggers too
    tfsa_prof = tmp_path / "tfsa_profile.json"
    tfsa_prof.write_text(json.dumps({"tfsa_usd": 5000.0, "risk_budget_usd": 200.0}), encoding="utf-8")
    cr_prof = tmp_path / "crypto_profile.json"
    cr_prof.write_text(json.dumps({"bankroll_usd": 10000.0, "daily_loss_limit_pct": 5.0}), encoding="utf-8")

    return {
        "now_ms": now_ms,
        "picks_db": picks_db,
        "opts_db": opts_db,
        "cr_db": cr_db,
        "rep_db": rep_db,
        "journal_db": str(tmp_path / "empty_journal.db"),
        "tfsa_prof": str(tfsa_prof),
        "cr_prof": str(cr_prof),
    }


def test_chart_read_adherence_classifier() -> None:
    assert classify_chart_read_adherence("LONG", "BULLISH PULLBACK · CLEAN DRAW") == "adhered"
    assert classify_chart_read_adherence("SHORT", "BEARISH BREAKDOWN") == "adhered"
    assert classify_chart_read_adherence("LONG", "CHOP / STAND ASIDE") == "overridden"
    assert classify_chart_read_adherence("LONG", "BEARISH DISTRIBUTION") == "overridden"
    assert classify_chart_read_adherence("SHORT", "BULLISH UPTREND") == "overridden"
    assert classify_chart_read_adherence("LONG", "") == "untagged"


def test_weekly_review_matrix_tilt_breaks_broke_rules_and_cooldown(tmp_path: Path) -> None:
    fx = _build_review_fixtures(tmp_path)
    rev = build_weekly_review(
        days=7,
        own_picks_db=fx["picks_db"],
        paper_trades_db=fx["opts_db"],
        crypto_paper_db=fx["cr_db"],
        crypto_replay_db=fx["rep_db"],
        decision_journal_db=fx["journal_db"],
        profile_path=fx["tfsa_prof"],
        crypto_profile_path=fx["cr_prof"],
        now_ms=fx["now_ms"],
    )

    # Shadow book row (-$99,999) MUST be strictly excluded -> 7 closed items total (2 picks + 1 opt + 3 crypto + 1 plan)
    assert rev["total_closed"] == 7
    assert abs(rev["total_pnl_usd"]) < 2000.0

    # 1. Process vs Outcome 2x2 matrix
    m = rev["matrix_2x2"]
    assert m["deserved_win"]["count"] == 1          # NVDA PLAN_WORKED (+$150)
    assert m["disciplined_loss"]["count"] == 2      # SPY THESIS_WRONG (-$150) + ETH thesis_wrong (-$250)
    assert m["lucky_win"]["count"] == 1             # BTC late_entry (+$120)
    assert m["self_inflicted_loss"]["count"] == 3   # AMD BROKE_RULES (-$200) + SOL oversized (-$300) + BTC plan BREAKS (-$100)
    assert rev["total_closed"] == 7
    assert (
        m["deserved_win"]["count"]
        + m["disciplined_loss"]["count"]
        + m["lucky_win"]["count"]
        + m["self_inflicted_loss"]["count"]
        == rev["total_closed"]
    )

    # 2. Post-loss tilt detector (<4h after prior loss)
    plt = rev["post_loss_tilt"]
    assert plt["tilt_entries"]["count"] == 1
    assert plt["tilt_entries"]["total_pnl_usd"] == pytest.approx(-300.0)
    assert plt["examples"][0]["symbol"] == "SOL"
    assert plt["examples"][0]["gap_min"] == pytest.approx(45.0)

    # 3. Chart Read adherence vs override P&L
    cr = rev["chart_read_adherence"]
    assert cr["adhered"]["count"] == 3      # NVDA (+150), SPY (-150), BTC plan (-100)
    assert cr["overridden"]["count"] == 1   # AMD (-200 on CHOP / STAND ASIDE)
    assert cr["overridden"]["total_pnl_usd"] == pytest.approx(-200.0)

    # 4. BREAKS stop-trap violations (1 plan + 2 replay reps = 3)
    assert rev["breaks_stop_traps"]["plan_violations"] == 1
    assert rev["breaks_stop_traps"]["replay_violations"] == 2
    assert rev["breaks_stop_traps"]["total_violations"] == 3

    # 5. BROKE_RULES dollar cost (AMD -$200 + SOL oversized -$300 + plan BREAKS -$100 + BTC late_entry +$120 = -$480 net -> $480 cost)
    assert rev["broke_rules"]["count"] == 4
    assert rev["broke_rules"]["dollar_cost_usd"] == pytest.approx(480.0)

    # 6. Live Behavioral Tilt Cooldown Guard: 4 consec losses (AMD, SPY, ETH, SOL) AND $550 / $900 = 61.1% > 50% daily loss cap!
    tg = rev["tilt_guard"]
    assert tg["triggered"] is True
    assert tg["consecutive_losses"] == 4
    assert tg["daily_loss_usd"] == pytest.approx(550.0)
    assert tg["daily_loss_util_pct"] > 50.0
    assert len(tg["reasons"]) == 2

    # Verify clean state produces triggered=False
    clean_tg = compute_tilt_cooldown(
        own_picks_db=str(tmp_path / "none1.db"),
        paper_trades_db=str(tmp_path / "none2.db"),
        crypto_paper_db=str(tmp_path / "none3.db"),
        decision_journal_db=str(tmp_path / "none4.db"),
        profile_path=fx["tfsa_prof"],
        crypto_profile_path=fx["cr_prof"],
        now_ms=fx["now_ms"],
    )
    assert clean_tg["triggered"] is False
    assert clean_tg["severity"] == "none"


def test_weekly_review_http_route_and_node_ui_across_all_desks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fx = _build_review_fixtures(tmp_path)
    sample = build_weekly_review(
        days=7,
        own_picks_db=fx["picks_db"],
        paper_trades_db=fx["opts_db"],
        crypto_paper_db=fx["cr_db"],
        crypto_replay_db=fx["rep_db"],
        decision_journal_db=fx["journal_db"],
        profile_path=fx["tfsa_prof"],
        crypto_profile_path=fx["cr_prof"],
        now_ms=fx["now_ms"],
    )

    from src.decision_hub.web import DecisionWebApp
    import src.trader_review as tr_mod

    monkeypatch.setattr(tr_mod, "build_weekly_review", lambda **kwargs: sample)
    app = DecisionWebApp()
    rep = app.handle("GET", "/decide/api/weekly-review?days=7", headers={"Host": "127.0.0.1:8000"})
    assert rep is not None and rep.status == 200
    data = json.loads(rep.body.decode("utf-8"))
    assert data["total_closed"] == 7
    assert data["tilt_guard"]["triggered"] is True

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    sfile = tmp_path / "review.json"
    sfile.write_text(json.dumps(sample), encoding="utf-8")

    # 1. /decide Tab 4 Weekly Review panel
    d_js = tmp_path / "decide.js"
    d_js.write_text(DECIDE_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    d_run = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const wr = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', outerHTML: '', textContent: '', value: '', className: '', title: '', style: {},
  dataset: {}, classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [], scrollIntoView: noop,
  focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop }, location: { hash: '', search: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, getElementById: id => (byId[id] || (byId[id] = fakeEl())),
    createElement: () => fakeEl(), querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
ctx.__S.weeklyReview = wr;
const html = ctx.weeklyReviewCardHtml();
for (const tok of ['Your week, and habits to watch', 'Deserved Win', 'Disciplined Loss', 'Lucky Win', 'Self-Inflicted Loss', 'New trades within 4 hours of a loss', 'Followed the chart read, or not', 'BREAKS Stop Traps', 'BROKE_RULES Cost', 'BEHAVIORAL TILT GUARD ACTIVE']) {
  if (!html.includes(tok)) throw new Error('/decide weekly review missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in /decide weekly review');
console.log('decide_wr_ok');
"""
    dr = tmp_path / "run_d.js"
    dr.write_text(d_run, encoding="utf-8")
    p1 = subprocess.run([node, str(dr), str(d_js), str(sfile)], capture_output=True, text=True)
    assert p1.returncode == 0, p1.stderr[-2000:]
    assert "decide_wr_ok" in p1.stdout

    # 2. /desk & /crypto staging modal soft cooldown banners
    dk_js = tmp_path / "desk.js"
    dk_js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    dk_run = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const wr = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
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
ctx.renderTicketCooldownBanner({ tilt_guard: wr.tilt_guard });
const h = byId['tm-cooldown-banner'].innerHTML;
if (!h.includes('SOFT COOLDOWN GUARD') || !h.includes('tm-tilt-ack')) throw new Error('/desk cooldown banner missing tokens');
console.log('desk_cd_ok');
"""
    dkr = tmp_path / "run_dk.js"
    dkr.write_text(dk_run, encoding="utf-8")
    p2 = subprocess.run([node, str(dkr), str(dk_js), str(sfile)], capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr[-2000:]
    assert "desk_cd_ok" in p2.stdout

    cr_js = tmp_path / "crypto.js"
    cr_js.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    cr_run = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const wr = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', title: '', style: {},
  dataset: {}, classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [],
  focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop }, location: { hash: '', search: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, head: { appendChild: noop },
    body: { appendChild: noop }, activeElement: { tagName: 'BODY', blur: noop }, hidden: false,
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
const h = ctx.ticketCooldownBanner({ tilt_guard: wr.tilt_guard });
if (!h.includes('SOFT COOLDOWN GUARD') || !h.includes('tk-tilt-ack')) throw new Error('/crypto cooldown banner missing tokens');
console.log('crypto_cd_ok');
"""
    crr = tmp_path / "run_cr.js"
    crr.write_text(cr_run, encoding="utf-8")
    p3 = subprocess.run([node, str(crr), str(cr_js), str(sfile)], capture_output=True, text=True)
    assert p3.returncode == 0, p3.stderr[-2000:]
    assert "crypto_cd_ok" in p3.stdout
