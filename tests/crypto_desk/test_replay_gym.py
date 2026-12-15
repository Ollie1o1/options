"""Unit, zero-lookahead, HTTP route, and Node.js UI tests for Crypto Blind Replay Gym (Phase 2)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import replay_gym as rg
from src.crypto_desk.web_page import CRYPTO_HTML
from tests.crypto_desk.test_live import env  # noqa: F401

HOST = {"Host": "127.0.0.1:8765"}
WRITE = {"Host": "127.0.0.1:8765", "X-Crypto-Desk": "1", "Content-Type": "application/json"}

BAR_MS = 900_000
DAY_MS = 86_400_000


def _make_15m_history(
    *,
    n_past_days: int = 12,
    n_future_days: int = 4,
    future_drift: float = 0.001,
    seed: int = 7,
) -> tuple[pd.DataFrame, int]:
    """Build synthetic 15m bars aligned to UTC day boundaries with `asof_ms` cleanly splitting past & future."""
    rng = np.random.default_rng(seed)
    start_ms = int(dt.datetime(2024, 3, 1, 0, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    n_past = n_past_days * 96
    n_fut = n_future_days * 96
    asof_ms = start_ms + n_past * BAR_MS

    past_rets = rng.normal(0.0, 0.003, size=n_past)
    past_close = 50_000.0 * np.exp(np.cumsum(past_rets))
    fut_rets = np.full(n_fut, future_drift) + rng.normal(0.0, 0.0015, size=n_fut)
    fut_close = past_close[-1] * np.exp(np.cumsum(fut_rets))

    cl = np.concatenate([past_close, fut_close])
    op = np.r_[50_000.0, cl[:-1]]
    hi = np.maximum(op, cl) * 1.0025
    lo = np.minimum(op, cl) * 0.9975
    ts = start_ms + np.arange(len(cl), dtype=np.int64) * BAR_MS
    df = pd.DataFrame({
        "open_time_ms": ts, "open": op, "high": hi, "low": lo, "close": cl,
        "volume": np.full(len(cl), 100.0), "quote_volume": cl * 100.0, "taker_buy_quote": cl * 50.0,
    })
    return df, asof_ms


def test_non_locked_windows_exclude_holdout_and_forward_studies() -> None:
    for lo, hi in rg.NON_LOCKED_WINDOWS:
        assert hi < "2026-11-25", f"Window {lo}..{hi} approaches locked forward study start"
        # Must not overlap 2022-07-01..2023-05-31 unread Session-Odds v2 holdout
        assert hi < "2022-07-01" or lo > "2023-05-31", f"Window {lo}..{hi} overlaps unread holdout"


def test_zero_lookahead_masking_invariant() -> None:
    df_up, asof_ms = _make_15m_history(future_drift=+0.006, seed=11)
    df_dn, _ = _make_15m_history(future_drift=-0.006, seed=11)

    s1 = rg.build_replay_session_from_bars("BTC", "1h", df_up, asof_ms, session_id="s1", alias="BLIND-1")
    s2 = rg.build_replay_session_from_bars("BTC", "1h", df_dn, asof_ms, session_id="s2", alias="BLIND-1")
    p1 = s1.public_init_payload()
    p2 = s2.public_init_payload()

    assert p1["visible_bars"] == p2["visible_bars"]
    assert p1["levels"] == p2["levels"]
    assert p1["price"] == p2["price"]
    assert p1["atr"] == p2["atr"]
    assert p1["chart_read"]["stance"] == p2["chart_read"]["stance"]
    assert p1["chart_read"]["headline"] == p2["chart_read"]["headline"]
    # Real coin identity must never leak in the pre-reveal payload
    blob = json.dumps(p1)
    assert "BTC" not in blob
    assert "2024-" not in blob


def test_step_by_step_grading_breaks_trap_pass_and_rolling_stats(tmp_path: Path) -> None:
    db_file = str(tmp_path / "replay.db")
    gym = rg.CryptoReplayGym(db_path=db_file)

    # 1. Winning long trade stepping bar-by-bar + BREAKS stop-trap check
    df_win, asof_ms = _make_15m_history(future_drift=+0.005, seed=21)
    sess = rg.build_replay_session_from_bars("ETH", "1h", df_win, asof_ms, session_id="rep1", alias="BLIND-101")
    gym.register_session(sess)
    entry = sess.price
    # Deliberately place stop near a BREAKS level (previous day low) if one is below entry
    breaks_below = [lv for lv in sess.levels if lv["finding"] == "BREAKS" and lv["price"] < entry]
    stop = breaks_below[0]["price"] if breaks_below else entry * 0.985
    target = entry + 2.0 * abs(entry - stop)

    c_res = gym.commit("rep1", action="long", entry=entry, stop=stop, target=target, hold_bars=48, order_mode="maker_alo")
    assert c_res["ok"] is True
    assert c_res["fee_drag_r"] > 0.0
    assert c_res["zero_edge_expected_r"] is not None
    if breaks_below:
        assert c_res["breaks_stop_trap"] is True

    # Step 1 bar first, then resolve remaining
    st1 = gym.step("rep1", steps=1)
    assert len(st1["new_bars"]) == 1
    st_all = gym.step("rep1", steps=0)
    assert st_all["resolved"] is True
    g = st_all["grading"]
    assert g["status"] in ("target", "time", "stop")
    assert g["realized_r"] == pytest.approx(g["gross_r"] - g["fee_drag_r"], abs=1e-3)
    assert g["skill_alpha_r"] == pytest.approx(g["realized_r"] - g["zero_edge_expected_r"], abs=1e-3)
    assert g["mae_r"] <= 0.0 and g["mfe_r"] >= 0.0
    assert st_all["reveal"]["coin"] == "ETH"
    assert "2024-" in st_all["reveal"]["asof_utc"]

    # 2. Pass decision resolves cleanly without distorting trade Skill Alpha
    sess_p = rg.build_replay_session_from_bars("SOL", "15m", df_win, asof_ms, session_id="rep2", alias="BLIND-102")
    gym.register_session(sess_p)
    gym.commit("rep2", action="pass", hold_bars=20)
    stp = gym.step("rep2", steps=0)
    assert stp["resolved"] is True
    assert stp["grading"]["status"] == "pass"
    assert stp["grading"]["realized_r"] is None
    assert stp["grading"]["pass_max_up_atr"] >= 0.0

    # 3. Verify SQLite stats & rolling windows
    stats = gym.stats()
    assert stats["total_reps"] == 2
    assert stats["trade_reps"] == 1
    assert stats["pass_reps"] == 1
    assert stats["rolling_20"]["n"] == 1 and stats["rolling_20"]["ready"] is False
    assert stats["rolling_50"]["n"] == 1 and stats["rolling_50"]["ready"] is False


def test_crypto_replay_http_routes(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    # CSRF protection on POST
    unauth = app.handle("POST", "/crypto/api/replay/commit", headers=HOST, body=b"{}")
    assert unauth is not None and unauth.status == 403

    # Register synthetic blind session on the desk's replay gym & step through over HTTP
    df, asof_ms = _make_15m_history(future_drift=+0.004, seed=31)
    sess = rg.build_replay_session_from_bars("BTC", "1h", df, asof_ms, session_id="http1", alias="BLIND-888")
    env["desk"]._get_replay_gym().register_session(sess)

    c_body = json.dumps({
        "session_id": "http1",
        "action": "long",
        "entry": sess.price,
        "stop": sess.price * 0.99,
        "target": sess.price * 1.02,
        "hold_bars": 24,
        "order_mode": "maker_alo",
    }).encode()
    rc = app.handle("POST", "/crypto/api/replay/commit", headers=WRITE, body=c_body)
    assert rc is not None and rc.status == 200, rc.body if rc else None
    assert json.loads(rc.body.decode())["ok"] is True

    rs = app.handle("POST", "/crypto/api/replay/step", headers=WRITE, body=json.dumps({"session_id": "http1", "steps": 0}).encode())
    assert rs is not None and rs.status == 200, rs.body if rs else None
    st_data = json.loads(rs.body.decode())
    assert st_data["resolved"] is True
    assert st_data["reveal"]["coin"] == "BTC"

    rg_stats = app.handle("GET", "/crypto/api/replay/stats", headers=HOST)
    assert rg_stats is not None and rg_stats.status == 200
    stats_data = json.loads(rg_stats.body.decode())
    assert stats_data["total_reps"] == 1
    assert stats_data["trade_reps"] == 1


def test_crypto_replay_node_ui(tmp_path: Path) -> None:
    # Verify HTML & Node.js UI rendering for Tab 9 Replay
    for tok in ('data-tab="replay"', 'id="tab-replay"', "'replay/new'", "'replay/commit'", "'replay/step'", "'replay/stats'"):
        assert tok in CRYPTO_HTML, f"Missing {tok} in CRYPTO_HTML"

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    df, asof_ms = _make_15m_history(future_drift=+0.004, seed=9)
    sess = rg.build_replay_session_from_bars("BTC", "1h", df, asof_ms, session_id="ui1", alias="BLIND-777")
    init_payload = sess.public_init_payload()

    runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const initPayload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [], contains: () => false,
  closest: () => null, focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900, localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, head: { appendChild: noop }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, hidden: false,
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
const S = ctx.__S;
S.tab = 'replay';
S.replay.session = initPayload;
S.replay.bars = initPayload.visible_bars;
S.replay.stats = {
  total_reps: 22, trade_reps: 20, pass_reps: 2, win_rate: 0.55, mean_realized_r: 0.48, mean_skill_alpha_r: 0.54,
  breaks_trap_rate: 0.10, median_mae_r: -0.45, median_mfe_r: 1.85, median_edge_efficiency: 0.72,
  rolling_20: { window: 20, n: 20, ready: true, mean_realized_r: 0.48, mean_zero_edge_r: -0.06, mean_skill_alpha_r: 0.54, win_rate: 0.55 },
  rolling_50: { window: 50, n: 20, ready: false, mean_realized_r: 0.48, mean_zero_edge_r: -0.06, mean_skill_alpha_r: 0.54, win_rate: 0.55 },
  alpha_curve: [0.2, 0.5, 0.1, 0.9, 1.4],
  recent_reps: [{ id: 1, coin: 'BTC', interval: '1h', action: 'long', status: 'target', realized_r: 1.92, zero_edge_expected_r: -0.08, skill_alpha_r: 2.0, mae_r: -0.3, mfe_r: 2.0, fee_drag_r: 0.08, breaks_stop_trap: 0 }],
};
ctx.renderReplay();
const html1 = byId['tab-replay'].innerHTML;
for (const tok of ['Blind Historical Bar-Replay Gym', 'BLIND-777', 'As-Of Chart Read', 'Rolling 20 Reps', 'Rolling 50 Reps', 'BREAKS Stop Traps']) {
  if (!html1.includes(tok)) throw new Error('Pre-commit replay UI missing ' + tok);
}
if (/NaN|undefined/.test(html1)) throw new Error('NaN/undefined in pre-commit replay UI');

// Graded + Revealed state
S.replay.committed = { action: 'long', entry: initPayload.price, stop: initPayload.price * 0.99, target: initPayload.price * 1.02, hold_bars: 48, reward_r: 2.0, fee_drag_r: 0.06, zero_edge_expected_r: -0.06, breaks_stop_trap: true, breaks_trap_note: 'Stop sat on previous day low' };
S.replay.resolved = true;
S.replay.reveal = { coin: 'BTC', asof_utc: '2024-03-13 00:00 UTC', interval: '1h' };
S.replay.grading = { status: 'target', gross_r: 2.0, fee_drag_r: 0.06, realized_r: 1.94, zero_edge_expected_r: -0.06, skill_alpha_r: 2.0, mae_r: -0.3, mfe_r: 2.0, edge_efficiency: 1.0, bars_held: 12, breaks_stop_trap: true, breaks_trap_note: 'Stop sat on previous day low' };
ctx.renderReplay();
const html2 = byId['tab-replay'].innerHTML;
for (const tok of ['Rep Graded', 'Skill Alpha', 'BREAKS Stop-Trap', 'BTC', '2024-03-13 00:00 UTC']) {
  if (!html2.includes(tok)) throw new Error('Graded replay UI missing ' + tok);
}
if (/NaN|undefined/.test(html2)) throw new Error('NaN/undefined in graded replay UI');
console.log('ok');
"""
    js = tmp_path / "crypto_replay.js"
    js.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    pfile = tmp_path / "payload.json"
    pfile.write_text(json.dumps(init_payload), encoding="utf-8")
    rfile = tmp_path / "run.js"
    rfile.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(rfile), str(js), str(pfile)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
