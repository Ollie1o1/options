"""Unit tests for the static interactive web demo exporter and client-side Black-Scholes engine."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.export_web_demo import (
    ENGINE_SRC,
    _build_demo_crypto_plans,
    _build_demo_execution_coach,
    _build_demo_mission_control,
    _build_demo_options_forensics,
    _build_demo_unified_portfolio,
    _build_demo_weekly_review,
    _clean_obj,
    _sanitize_desk_overview,
    rewrite_demo_html,
)
from src.mission_control import LOCKED_STUDY_SPECS
from src.web_vendor import LWC_URL
from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.guide_page import GUIDE_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.now_desk.ui import NOW_HTML
from src.web_terminal import TERMINAL_HTML


def test_rewrite_demo_html_rewrites_all_pages_cleanly() -> None:
    for name, raw in (
        ("now", NOW_HTML),
        ("decide", DECIDE_HTML),
        ("desk", TERMINAL_HTML),
        ("crypto", CRYPTO_HTML),
        ("guide", GUIDE_HTML),
    ):
        out = rewrite_demo_html(raw, page_name=name, snapshot_date="2026-12-04")
        assert 'src="./demo-engine.js"' in out
        assert "INTERACTIVE DEMO" in out
        assert "2026-12-04" in out
        assert 'href="/decide"' not in out
        assert 'href="/desk"' not in out
        assert 'href="/crypto"' not in out
        assert 'href="/guide' not in out
        assert not re.findall(r"""["'`]/(?:now|decide|desk|crypto|guide)[#?"'`]""", out), f"Link to the live app in {name}"
        assert './desk.html#tab=costs' in out and './crypto.html#tab=coin' in out
        assert "location.href = '/decide'" not in out
        assert "location.href = '/desk'" not in out
        assert "location.href = '/crypto'" not in out
        assert LWC_URL not in out
        assert not re.findall(r"""(?:src|href)=["']https?://""", out), f"External asset URL in {name}"
    crypto_out = rewrite_demo_html(CRYPTO_HTML, page_name="crypto", snapshot_date="2026-12-14")
    assert "./vendor/" + Path(LWC_URL).name in crypto_out


def test_clean_obj_scrubs_local_paths_and_nonfinite_floats() -> None:
    dirty = {
        "path": r"C:\Users\Alice\desktop\secret.db failed",
        "unix": "/Users/alice/private/key.pem",
        "bad_nan": float("nan"),
        "bad_inf": float("inf"),
        "good": 42.123456789,
    }
    cleaned = _clean_obj(dirty)
    assert "Alice" not in cleaned["path"]
    assert "alice" not in cleaned["unix"]
    assert "<local>" in cleaned["path"]
    assert cleaned["bad_nan"] is None
    assert cleaned["bad_inf"] is None
    assert abs(cleaned["good"] - 42.123457) < 1e-6


def test_sanitize_desk_overview_removes_personal_holdings() -> None:
    raw = {
        "profile": {"tfsa_usd": 999999.0, "core_holdings": {"SPY": 500}},
        "book": {"equity_picks": [{"pick_id": 1, "ticker": "NVDA"}]},
        "portfolio_heat": {"open_options": [{"entry_id": 1, "ticker": "SPY"}], "total_heat_usd": 1200.0},
        "attribution": {"strategy_edge": {"pnl_usd": 4500.0, "trades": 12}},
        "tfsa_safety": {"trades_ytd": 42},
    }
    san = _sanitize_desk_overview(raw)
    assert san["profile"]["tfsa_usd"] == 15000.0
    assert san["profile"]["core_holdings"] == {}
    assert san["book"]["equity_picks"] == []
    assert san["portfolio_heat"]["open_options"] == []
    assert san["portfolio_heat"]["total_heat_usd"] == 0.0
    assert san["tfsa_safety"]["trades_ytd"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_demo_engine_js_syntax_and_black_scholes_parity(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    check = subprocess.run([node, "--check", str(ENGINE_SRC)], capture_output=True, text=True)
    assert check.returncode == 0, f"demo engine JS syntax error:\n{check.stderr}"

    # Verify put-call parity and reference Black-Scholes pricing inside Node
    harness = f"""
const window = {{ addEventListener() {{}}, __DEMO_META: {{ page: 'desk', snapshotDate: '2026-12-04' }} }};
const location = {{ search: '', href: 'https://example.com/options-desk/desk.html' }};
const document = {{ addEventListener() {{}} }};
const sessionStorage = {{ getItem: () => null, setItem() {{}} }};
const localStorage = {{ getItem: () => null, setItem() {{}} }};
const fs = require('fs');
const code = fs.readFileSync({json.dumps(str(ENGINE_SRC))}, 'utf8');
new Function('window', 'location', 'document', 'sessionStorage', 'localStorage', code)(window, location, document, sessionStorage, localStorage);
const {{ normCdf, bsPrice, bsGreeks }} = window.__DEMO_BS;
const S = 100, K = 105, T = 0.5, r = 0.043, sig = 0.25;
const c = bsPrice('call', S, K, T, r, sig);
const p = bsPrice('put', S, K, T, r, sig);
const g = bsGreeks('call', S, K, T, r, sig);
console.log(JSON.stringify({{ c, p, rhs: S - K * Math.exp(-r * T), cdf0: normCdf(0), delta: g.delta, vega: g.vega1pct }}));
"""
    js_file = tmp_path / "bs_check.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    assert abs(out["cdf0"] - 0.5) < 1e-6
    assert abs((out["c"] - out["p"]) - out["rhs"]) < 1e-4
    assert 0.35 < out["delta"] < 0.55
    assert out["vega"] > 0.20
    assert math.isfinite(out["c"]) and out["c"] > 5.0


def test_demo_mastery_builders_sanitized_and_zero_locked_leaks() -> None:
    spots = {"SPY": 600.0, "QQQ": 520.0, "XLV": 145.0, "XLP": 80.0, "BTC": 94000.0, "ETH": 3400.0, "SOL": 190.0}
    up = _build_demo_unified_portfolio(spots, "2026-12-14")
    assert up["total_positions"] == 4
    assert len(up["scenarios"]) == 4
    assert "X-HEAT" in up["heat"]["badge_text"]

    ec = _build_demo_execution_coach()
    assert ec["h4_timing"]["window"] in (
        "OPEN_WIDE",
        "OPTIMAL_OPRA_WINDOW",
        "FED_1400_WINDOW",
        "NORMAL_RTH",
        "AFTER_HOURS",
    )
    assert ec["options_k"]["hurdle_k"] == 0.35

    of = _build_demo_options_forensics(spots, "2026-12-14")
    assert of["total_closed"] >= 4
    assert of["summary"]["greeks_count"] >= 4

    wr = _build_demo_weekly_review("2026-12-14")
    assert wr["matrix_2x2"]["good_process_rate"] == 80.0
    assert wr["tilt_guard"]["triggered"] is False

    cp = _build_demo_crypto_plans(spots, 1_797_000_000_000)
    assert len(cp["plans"]) >= 5
    assert "forensics" in cp and "calibration" in cp

    mc = _build_demo_mission_control()
    assert mc["summary"]["total_locked"] == len(LOCKED_STUDY_SPECS)
    dumped = json.dumps(mc).lower()
    for forbidden in ("forward_return", "excess_return", "sharpe", "win_rate", "c:\\users\\"):
        assert forbidden not in dumped


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_demo_engine_mastery_and_replay_routes_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    harness = f"""
const fs = require('fs');
const store = {{}};
const sessionStorage = {{
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => {{ store[k] = String(v); }},
}};
const localStorage = {{ getItem: () => null, setItem() {{}} }};
const mockChunks = {{
  core: {{
    snapshot_date: '2026-12-14',
    unified_portfolio: {{ total_positions: 4, heat: {{ badge_text: 'X-HEAT 1.5%/10% · COOL' }}, scenarios: [] }},
    mission_control: {{ summary: {{ total_locked: 14 }}, studies: [] }},
    execution_coach: {{ crypto_maker: {{ status: 'HEALTHY', maker_fill_rate: 0.82 }} }},
    weekly_review: {{ window_days: 30, window_label: 'Demo 30d', total_closed: 10 }},
  }},
  options: {{
    forensics: {{ available: true, total_closed: 4, trades: [] }},
    replay_pool: [{{
      session: {{ session_id: 'seed-1', alias: 'ASSET-A', dte_entry: 42, hold_days: 7, surface: {{ spot: 600 }}, vehicles: [] }},
      comparison_k0: [
        {{ key: 'pass', label: 'Pass', pnl_usd: 0, pnl_cross_usd: 0, ror_pct: 0 }},
        {{ key: 'bull_put', label: 'Bull Put', pnl_usd: 120, pnl_cross_usd: 80, ror_pct: 12.0 }},
      ],
      reveal: {{ ticker: 'SPY', entry_date: '2026-12-01', exit_date: '2026-12-08' }},
    }}],
  }},
  crypto: {{
    plans: {{ plans: [{{ id: 501, coin: 'BTC', status: 'target' }}], forensics: {{ total: 1, open: 0 }}, calibration: {{}} }},
    levels: {{ BTC: {{ coin: 'BTC', price: 94000, levels: [] }} }},
    candles: {{ BTC: {{ '1d': {{ coin: 'BTC', interval: '1d', bars: [] }} }} }},
    replay_pool: [{{
      session: {{
        session_id: 'cr-1', alias: 'PAIR-1', interval: '1h', bar_sec: 3600, price: 100, atr: 2, atr_frac: 0.02,
        default_hold_bars: 5, fee_maker_bps: 1.5, fee_taker_bps: 4.5,
        visible_bars: [{{ t: 1000, o: 99, h: 101, l: 98, c: 100 }}],
        levels: [{{ price: 96.2, label: 'PDL', finding: 'BREAKS', grade: 'LEAD' }}],
      }},
      future_bars: [
        {{ t: 4600, o: 100, h: 103, l: 99.5, c: 102 }},
        {{ t: 8200, o: 102, h: 109, l: 101, c: 108 }},
      ],
      reveal: {{ coin: 'BTC', asof_utc: '2022-03-22 05:00 UTC', interval: '1h' }},
    }}],
  }},
}};
const window = {{
  addEventListener() {{}},
  __DEMO_META: {{ page: 'desk', snapshotDate: '2026-12-14' }},
  fetch: async (url) => {{
    const m = String(url).match(/\\.\\/data\\/([a-z]+)\\.json/);
    const data = m ? mockChunks[m[1]] : {{}};
    return {{ ok: true, status: 200, json: async () => data }};
  }},
}};
const location = {{ search: '', href: 'https://example.com/options-desk/desk.html' }};
const document = {{ addEventListener() {{}} }};
const code = fs.readFileSync({json.dumps(str(ENGINE_SRC))}, 'utf8');
new Function('window', 'location', 'document', 'sessionStorage', 'localStorage', code)(window, location, document, sessionStorage, localStorage);

(async () => {{
  const get = async (p) => (await window.fetch(p)).json();
  const post = async (p, b) => (await window.fetch(p, {{ method: 'POST', body: JSON.stringify(b) }})).json();
  const up = await get('/decide/api/unified-portfolio');
  const wr = await get('/decide/api/weekly-review?days=7');
  const mc = await get('/desk/api/mission-control');
  const ec = await get('/desk/api/execution-coach');
  const of = await get('/desk/api/options/forensics');
  const os = await post('/desk/api/options/replay/new', {{}});
  const orRes = await post('/desk/api/options/replay/resolve', {{ session_id: os.session_id, vehicle: 'bull_put', limit_k: 0.25 }});
  const cp = await get('/crypto/api/plans');
  const cl = await get('/crypto/api/levels/BTC');
  const cs = await post('/crypto/api/replay/new', {{ interval: '1h' }});
  const cc = await post('/crypto/api/replay/commit', {{ session_id: cs.session_id, action: 'long', entry: 100, stop: 96, target: 108, hold_bars: 2 }});
  const cst = await post('/crypto/api/replay/step', {{ session_id: cs.session_id, steps: 0 }});
  console.log(JSON.stringify({{
    upPos: up.total_positions, wrDays: wr.window_days, mcLocked: mc.summary.total_locked,
    ecH4: ec.h4_timing.window, ofClosed: of.total_closed,
    orPnl: orRes.chosen.pnl_usd, orTicker: orRes.reveal.ticker,
    cpLen: cp.plans.length, clCoin: cl.coin,
    ccTrap: cc.breaks_stop_trap, cstStatus: cst.grading.status, cstCoin: cst.reveal.coin,
  }}));
}})().catch(e => {{ console.error(e); process.exit(1); }});
"""
    js_file = tmp_path / "routes_check.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    assert out["upPos"] == 4
    assert out["wrDays"] == 7
    assert out["mcLocked"] == 14
    assert out["ecH4"] in ("OPEN_WIDE", "OPTIMAL", "STANDARD", "AFTER_HOURS")
    assert out["ofClosed"] == 4
    assert out["orPnl"] == 110.0  # 120 + 0.25 * (80 - 120)
    assert out["orTicker"] == "SPY"
    assert out["cpLen"] == 1
    assert out["clCoin"] == "BTC"
    assert out["ccTrap"] is True  # stop 96 within 0.35*2 of PDL 96.2
    assert out["cstStatus"] == "target"
    assert out["cstCoin"] == "BTC"
