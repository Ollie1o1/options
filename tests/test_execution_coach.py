"""Unit, HTTP route, and Node.js UI tests for Execution Edge Coach (Phase 4)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict
from zoneinfo import ZoneInfo

import pytest

from src.crypto_desk.web_page import CRYPTO_HTML
from src.execution_coach import (
    O1_HURDLE_K,
    build_crypto_maker_audit,
    build_execution_coach,
    build_h4_option_timing_banner,
    build_options_k_audit,
)
from src.fill_experiment import log_real_fill
from src.structure.staging import build_trade_staging_ticket
from src.web_terminal import TERMINAL_HTML
from tests.crypto_desk.test_live import env  # noqa: F401

_ET = ZoneInfo("America/New_York")
HOST = {"Host": "127.0.0.1:8765"}


def test_h4_option_timing_banner_windows() -> None:
    # 09:45 ET weekday -> DANGER open-spread warning
    b_open = build_h4_option_timing_banner(dt.datetime(2026, 12, 14, 9, 45, tzinfo=_ET))
    assert b_open["severity"] == "danger"
    assert b_open["should_warn"] is True
    assert "09:30–10:15 ET" in b_open["headline"]

    # 12:00 ET weekday -> OPTIMAL midday window
    b_mid = build_h4_option_timing_banner(dt.datetime(2026, 12, 14, 12, 0, tzinfo=_ET))
    assert b_mid["severity"] == "optimal"
    assert b_mid["should_warn"] is False
    assert "12:00 ET" in b_mid["headline"]

    # 15:45 ET weekday -> OPTIMAL close window
    b_cls = build_h4_option_timing_banner(dt.datetime(2026, 12, 14, 15, 45, tzinfo=_ET))
    assert b_cls["severity"] == "optimal"
    assert b_cls["should_warn"] is False
    assert "15:45 ET" in b_cls["headline"]

    # 14:05 ET weekday -> FOMC warning
    b_fed = build_h4_option_timing_banner(dt.datetime(2026, 12, 14, 14, 5, tzinfo=_ET))
    assert b_fed["severity"] == "warn"
    assert b_fed["should_warn"] is True

    # Saturday -> After-Hours
    b_wknd = build_h4_option_timing_banner(dt.datetime(2026, 12, 12, 12, 0, tzinfo=_ET))
    assert b_wknd["window"] == "AFTER_HOURS"
    assert b_wknd["severity"] == "info"


def test_options_realized_k_audit_vs_o1_hurdle(tmp_path: Path) -> None:
    fdb = str(tmp_path / "fills.db")
    # Log 6 attempts: 5 filled with tight k <= 0.30, 1 aborted
    # SELL: bid=1.80, ask=2.20 -> mid=2.00, half=0.20; fill=1.96 => k = (2.00 - 1.96)/0.20 = 0.20
    for i, (filled, fpx, ts) in enumerate([
        (True, 1.96, "2026-12-14T17:00:00Z"),   # 12:00 ET (k=0.20)
        (True, 1.98, "2026-12-14T17:10:00Z"),   # 12:10 ET (k=0.10)
        (True, 1.94, "2026-12-14T20:45:00Z"),   # 15:45 ET (k=0.30)
        (True, 1.95, "2026-12-14T20:48:00Z"),   # 15:48 ET (k=0.25)
        (True, 1.90, "2026-12-14T14:40:00Z"),   # 09:40 ET (k=0.50 -> wide open!)
        (False, None, "2026-12-14T17:15:00Z"),  # aborted
    ]):
        log_real_fill(
            broker="ibkr",
            ticker="SPY",
            structure=f"O1 Bull Put #{i}",
            side="SELL",
            bid=1.80,
            ask=2.20,
            limit_posted=1.96,
            filled=filled,
            fill_price=fpx,
            mark_after_mid=1.92 if filled else None,
            mark_after_minutes=15.0 if filled else None,
            ts_utc=ts,
            db_path=fdb,
        )

    audit = build_options_k_audit(fills_db=fdb)
    assert audit["available"] is True
    assert audit["hurdle_k"] == O1_HURDLE_K
    assert audit["n_attempts"] == 6
    assert audit["n_filled"] == 5
    assert audit["fill_rate"] == pytest.approx(5 / 6, abs=1e-3)
    assert audit["median_realized_k"] == pytest.approx(0.25, abs=1e-3)
    assert audit["pct_within_hurdle"] == pytest.approx(0.80, abs=1e-3)
    assert audit["status"] == "BEAT_HURDLE"
    assert len(audit["by_window_et"]) >= 3
    # Verify 09:30-10:15 ET bucket captured the 0.50 concession separately from 12:00 optimal
    by_w = {w["window"]: w for w in audit["by_window_et"]}
    assert by_w["09:30-10:15 ET (Wide Open)"]["median_k"] == pytest.approx(0.50, abs=1e-3)
    assert by_w["11:30-13:30 ET (12:00 Optimal)"]["median_k"] == pytest.approx(0.15, abs=1e-3)


def test_crypto_maker_audit_ignores_shadow_and_computes_miss_rate(tmp_path: Path) -> None:
    pdb = str(tmp_path / "crypto_paper.db")
    con = sqlite3.connect(pdb)
    con.executescript(
        """
        CREATE TABLE positions (
            id INTEGER PRIMARY KEY, book TEXT, order_mode TEXT, status TEXT,
            qty REAL, entry_px REAL, maker_fee REAL, taker_fee REAL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY, position_id INTEGER, status TEXT
        );
        CREATE TABLE plan_journal (
            id INTEGER PRIMARY KEY, status TEXT, time_to_fill_min REAL
        );
        """
    )
    # 3 desk maker positions (1 filled, 2 expired/missed) + 1 desk taker + 10 shadow rows that MUST be ignored!
    con.execute("INSERT INTO positions VALUES (1,'desk','maker_alo','closed',0.1,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO positions VALUES (2,'desk','maker_alo','cancelled',0.0,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO positions VALUES (3,'desk','maker_alo','cancelled',0.0,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO positions VALUES (4,'desk','maker_alo','cancelled',0.0,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO positions VALUES (5,'desk','taker','closed',0.1,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO positions VALUES (99,'shadow','maker_alo','closed',5.0,80000.0,0.00015,0.00045)")
    con.execute("INSERT INTO orders VALUES (1,1,'filled')")
    con.execute("INSERT INTO orders VALUES (2,2,'expired')")
    con.execute("INSERT INTO orders VALUES (3,3,'expired')")
    con.execute("INSERT INTO orders VALUES (4,4,'cancelled')")
    con.execute("INSERT INTO orders VALUES (99,99,'filled')")  # shadow -> MUST be ignored!
    con.execute("INSERT INTO plan_journal VALUES (1,'target',15.0)")
    con.execute("INSERT INTO plan_journal VALUES (2,'stop',45.0)")
    con.execute("INSERT INTO plan_journal VALUES (3,'unfilled',NULL)")
    con.commit()
    con.close()

    cm = build_crypto_maker_audit(crypto_paper_db=pdb)
    assert cm["available"] is True
    assert cm["maker_orders_filled"] == 1
    assert cm["maker_orders_missed"] == 3
    assert cm["maker_fill_rate"] == pytest.approx(0.25)
    assert cm["desk_positions_maker"] == 4
    assert cm["desk_positions_taker"] == 1
    assert cm["status"] == "HIGH_MISS_RATE"
    assert cm["estimated_fee_saved_usd"] == pytest.approx(2.40, abs=0.02)  # (4.5-1.5)bps * $8000
    assert cm["plan_total_resolved"] == 3
    assert cm["plan_unfilled_count"] == 1
    assert cm["plan_median_ttf_min"] == pytest.approx(30.0)


def test_staging_ticket_attaches_h4_and_ui_renders_both_desks(tmp_path: Path, env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    # 1. Option staging ticket embeds execution_coach with H4 timing + realized k
    fdb = str(tmp_path / "fills.db")
    tk = build_trade_staging_ticket(
        {
            "asset_type": "option",
            "ticker": "SPY",
            "strategy": "O1 Bull Put",
            "spot": 550.0,
            "is_credit": True,
            "mid_price": 2.00,
            "bid": 1.85,
            "ask": 2.15,
            "max_risk_usd": 800.0,
            "expiration": "2027-02-19",
            "strike": 520.0,
            "long_strike": 510.0,
        },
        fills_db=fdb,
    )
    assert "execution_coach" in tk
    assert "h4_timing" in tk["execution_coach"]
    assert "options_k" in tk["execution_coach"]
    assert tk["execution_coach"]["options_k"]["hurdle_k"] == O1_HURDLE_K

    # 2. Crypto HTTP route GET /crypto/api/execution-coach
    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    rep = app.handle("GET", "/crypto/api/execution-coach", headers=HOST)
    assert rep is not None and rep.status == 200
    c_ec = json.loads(rep.body.decode("utf-8"))
    assert "maker_fill_rate" in c_ec and "coaching_note" in c_ec

    # 3. Node.js UI tests on /desk (H4 modal banner + Tab 4 coach) & /crypto (Tab 5 maker audit)
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    ec_sample = build_execution_coach(
        fills_db=fdb,
        crypto_paper_db=str(tmp_path / "none.db"),
        now_et=dt.datetime(2026, 12, 14, 9, 45, tzinfo=_ET),
    )
    tk["execution_coach"]["h4_timing"] = ec_sample["h4_timing"]
    f_tk = tmp_path / "tk.json"
    f_tk.write_text(json.dumps(tk), encoding="utf-8")
    f_ec = tmp_path / "ec.json"
    f_ec.write_text(json.dumps(ec_sample), encoding="utf-8")

    desk_js = tmp_path / "desk.js"
    desk_js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    desk_run = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const tk = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const ec = JSON.parse(fs.readFileSync(process.argv[4], 'utf8'));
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
ctx.renderTicketH4Banner(tk);
const bHtml = byId['tm-h4-banner'].innerHTML;
if (!bHtml.includes('H4 OPEN-SPREAD WARNING') || !bHtml.includes('09:30–10:15 ET') || !bHtml.includes('0.35')) {
  throw new Error('Ticket H4 banner missing key warning tokens: ' + bHtml);
}
if (/NaN|undefined/.test(bHtml)) throw new Error('NaN/undefined in H4 modal banner');
ctx.renderDeskExecutionCoach(ec);
const cHtml = byId['b-exec-coach'].innerHTML;
if (!cHtml.includes('Price given up, typical fill') || !cHtml.includes('Aim for 0.35 or less') || !cHtml.includes('Resting crypto orders filled')) {
  throw new Error('Desk Execution Coach missing tokens');
}
if (/NaN|undefined/.test(cHtml)) throw new Error('NaN/undefined in Desk Execution Coach');
console.log('desk_ec_ok');
"""
    r_dk = tmp_path / "run_desk_ec.js"
    r_dk.write_text(desk_run, encoding="utf-8")
    p1 = subprocess.run([node, str(r_dk), str(desk_js), str(f_tk), str(f_ec)], capture_output=True, text=True)
    assert p1.returncode == 0, p1.stderr[-2000:]
    assert "desk_ec_ok" in p1.stdout

    # Crypto Book Tab Execution Coach
    cr_js = tmp_path / "crypto.js"
    cr_js.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    cr_run = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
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
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
ctx.__S.execCoach.data = {
  available: true, maker_orders_total: 10, maker_orders_filled: 7, maker_orders_missed: 3, maker_orders_resting: 0,
  maker_fill_rate: 0.70, desk_positions_maker: 8, desk_positions_taker: 2, maker_share: 0.80,
  estimated_fee_saved_usd: 14.50, plan_total_resolved: 5, plan_unfilled_count: 1, plan_fill_rate: 0.80,
  plan_median_ttf_min: 22.0, status: 'HEALTHY', coaching_note: 'Maker ALO fill rate 70% (7/10)'
};
const html = ctx.cryptoExecCoachSection();
for (const tok of ['How well your orders fill', '70%', '80%', '$14.50', '22 min']) {
  if (!html.includes(tok)) throw new Error('Crypto exec coach missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in Crypto exec coach');
console.log('crypto_ec_ok');
"""
    r_cr = tmp_path / "run_crypto_ec.js"
    r_cr.write_text(cr_run, encoding="utf-8")
    p2 = subprocess.run([node, str(r_cr), str(cr_js)], capture_output=True, text=True)
    assert p2.returncode == 0, p2.stderr[-2000:]
    assert "crypto_ec_ok" in p2.stdout
