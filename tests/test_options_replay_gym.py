"""Unit, archive-integration, and Node.js UI tests for Options Chain Replay Gym (Phase 2)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src import options_replay_gym as org
from src.chain_archive import ensure_db
from src.utils import bs_delta, bs_gamma, bs_price, bs_theta, bs_vega
from src.web_terminal import (
    TERMINAL_HTML,
    build_desk_options_replay_stats,
    run_desk_options_replay_new,
    run_desk_options_replay_resolve,
)


def _seed_replay_chain_db(db_path: Path) -> None:
    ensure_db(str(db_path))
    con = sqlite3.connect(str(db_path))
    exp1 = "2027-01-15"
    exp2 = "2027-02-19"
    strikes = [540.0, 550.0, 560.0, 570.0, 580.0, 590.0, 600.0, 610.0]
    snaps = [
        ("2026-11-25", 580.0, 0.23, "chain_snapshots"),
        ("2026-12-03", 592.0, 0.19, "chain_snapshots"),
    ]
    for snap_d, spot, base_iv, tbl in snaps:
        d0 = dt.date.fromisoformat(snap_d)
        for exp_s in (exp1, exp2):
            dte = max(1, (dt.date.fromisoformat(exp_s) - d0).days)
            t_yr = dte / 365.0
            for k in strikes:
                for ot in ("call", "put"):
                    iv = base_iv + (0.04 if (ot == "put" and k < spot) else 0.0)
                    px = max(0.15, float(bs_price(ot, spot, k, t_yr, 0.045, iv)))
                    bid = round(max(0.05, px - 0.05), 3)
                    ask = round(bid + 0.10, 3)
                    dl = float(bs_delta(ot, spot, k, t_yr, 0.045, iv))
                    gm = float(bs_gamma(spot, k, t_yr, 0.045, iv))
                    th = float(bs_theta(ot, spot, k, t_yr, 0.045, iv))
                    vg = float(bs_vega(spot, k, t_yr, 0.045, iv))
                    oi = 1500.0 if abs(k - spot) <= 20 else 500.0
                    con.execute(
                        f"INSERT OR REPLACE INTO {tbl} "
                        "(symbol, snap_date, contract, type, strike, expiration, bid, ask, iv, delta, gamma, theta, vega, open_interest, spot) "
                        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        ("SPY", snap_d, f"SPY_{exp_s}_{ot[0].upper()}_{int(k)}", ot, k, exp_s, bid, ask, iv, dl, gm, th, vg, oi, spot),
                    )
    con.commit()
    con.close()


def test_options_replay_gym_masks_samples_and_resolves_against_followup(tmp_path: Path) -> None:
    chain_db = tmp_path / "chain.db"
    replay_db = str(tmp_path / "opt_replay.db")
    prof_path = str(tmp_path / "profile.json")
    _seed_replay_chain_db(chain_db)

    gym = org.OptionsReplayGym(
        db_path=replay_db,
        chain_db=str(chain_db),
        ohlcv_db=str(tmp_path / "no_ohlcv.db"),
        profile_path=prof_path,
    )
    init = run_desk_options_replay_new({"seed": 42}, gym=gym)
    assert init["ok"] is True
    sess = init["session"]

    # Identity must be masked before resolution
    blob = json.dumps(sess)
    assert "SPY" not in blob
    assert "2026-11-25" not in blob
    assert "2026-12-03" not in blob
    assert sess["surface"]["spot"] == 580.0
    assert sess["surface"]["atm_iv_pct"] is not None
    assert len(sess["surface"]["gex_by_strike"]) > 0
    assert len(sess["surface"]["smile_points"]) > 0
    assert len(sess["surface"]["term_points"]) >= 2
    assert sess["chart_read"]["headline"]

    veh_by_key = {v["key"]: v for v in sess["vehicles"]}
    assert set(veh_by_key.keys()) == {"pass", "shares", "debit_vertical", "covered_call", "bull_put"}
    assert veh_by_key["bull_put"]["available"] is True
    assert veh_by_key["debit_vertical"]["available"] is True
    assert veh_by_key["covered_call"]["available"] is True

    # Resolve choosing Bull Put at k = 0.25 (within O1 0.35 hurdle)
    res = run_desk_options_replay_resolve(
        {"session_id": sess["session_id"], "vehicle": "bull_put", "limit_k": 0.25},
        gym=gym,
    )
    assert res["ok"] is True
    assert res["within_o1_k"] is True
    assert res["reveal"]["ticker"] == "SPY"
    assert res["reveal"]["entry_date"] == "2026-11-25"
    assert res["reveal"]["followup_date"] == "2026-12-03"
    assert res["reveal"]["spot_ret_pct"] > 0.0
    # Spot rallied from 580 -> 592 and IV fell 23% -> 19%: Bull Put must profit!
    assert res["chosen"]["pnl_usd"] > 0.0
    assert res["chosen"]["pnl_usd"] > res["chosen"]["pnl_cross_usd"]  # limit k=0.25 beats crossed k=1.0!
    assert len(res["comparison"]) == 5

    # Stats persisted in SQLite
    st = build_desk_options_replay_stats(gym=gym)
    assert st["total_reps"] == 1
    assert st["trade_reps"] == 1
    assert st["win_rate"] == pytest.approx(1.0)
    assert st["o1_k_pass_rate"] == pytest.approx(1.0)
    assert st["rolling_20"]["n"] == 1 and st["rolling_20"]["ready"] is False


def test_options_replay_subtab_renders_in_node(tmp_path: Path) -> None:
    for tok in ("oh-btn-replay", "oh-pane-replay", "/desk/api/options/replay/new", "/desk/api/options/replay/resolve", "/desk/api/options/replay/stats"):
        assert tok in TERMINAL_HTML, f"Missing {tok} in TERMINAL_HTML"

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    chain_db = tmp_path / "chain.db"
    replay_db = str(tmp_path / "opt_replay.db")
    _seed_replay_chain_db(chain_db)
    gym = org.OptionsReplayGym(db_path=replay_db, chain_db=str(chain_db), ohlcv_db=str(tmp_path / "no.db"), profile_path=str(tmp_path / "p.json"))
    sess = gym.new_session(seed=5)
    resolved = gym.resolve(sess["session_id"], vehicle="bull_put", limit_k=0.30)

    runner = r"""
const fs = require('fs'); const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');
const { sess, resolved } = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '0.25', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [],
  focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  setInterval: () => 0, clearInterval: noop, requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop }, location: { hash: '', href: '' }, URLSearchParams,
  document: { readyState: 'complete', documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, getElementById: id => (byId[id] || (byId[id] = fakeEl())),
    createElement: () => fakeEl(), querySelector: () => fakeEl(), querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(script, ctx);

const preHtml = ctx.renderOptionsReplayHtml(sess, 'bull_put', null);
for (const tok of ['Choose Vehicle', 'Bull Put', 'Covered Call', 'Debit Vertical', 'Shares', 'Pass', 'As-Of Chain Surface Read', '<svg']) {
  if (!preHtml.includes(tok)) throw new Error('Pre-resolve options replay missing ' + tok);
}
if (preHtml.includes('SPY')) throw new Error('Pre-resolve HTML leaked real ticker SPY!');
if (/NaN|undefined/.test(preHtml)) throw new Error('NaN/undefined in pre-resolve options replay');

const postHtml = ctx.renderOptionsReplayHtml(sess, 'bull_put', resolved);
for (const tok of ['Revealed', 'SPY', '2026-11-25', '2026-12-03', 'YOUR PICK', 'O1 pass']) {
  if (!postHtml.includes(tok)) throw new Error('Post-resolve options replay missing ' + tok);
}
if (/NaN|undefined/.test(postHtml)) throw new Error('NaN/undefined in post-resolve options replay');

const stHtml = ctx.renderOptionsReplayStatsHtml(resolved.stats);
if (!stHtml.includes('Options Replay Gym History') || /NaN|undefined/.test(stHtml)) throw new Error('Stats HTML invalid');
console.log('ok');
"""
    js = tmp_path / "desk_replay.js"
    js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    pfile = tmp_path / "data.json"
    pfile.write_text(json.dumps({"sess": sess, "resolved": resolved}), encoding="utf-8")
    rfile = tmp_path / "run.js"
    rfile.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(rfile), str(js), str(pfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
