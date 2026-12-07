"""Regression tests for cross-desk cache sync, options math, rebalance accounting, UI charts, and demo engine."""
from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path

import pytest

from scripts.export_web_demo import ENGINE_SRC, _sanitize_desk_overview
from src.equity_playbooks.rebalance import compute_tfsa_rebalance
from src.radar.engine import load_cached_radar, save_radar_cache
from src.radar.schema import RadarSnapshot
from src.tui.options_engine import OptionLeg, analyze_custom_legs
from src.ui_fan_chart import FAN_JS
from src.web_terminal import build_reports_index_html


def test_load_cached_radar_invalidates_when_ohlcv_db_is_newer(tmp_path: Path) -> None:
    db = tmp_path / "eq.db"
    con = sqlite3.connect(str(db))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    con.execute("INSERT INTO ohlcv VALUES ('SPY', '2026-12-04', 728.08, 735.0, 725.0, 1000000)")
    con.commit()
    con.close()

    cache = tmp_path / "radar.json"
    stale_snap = RadarSnapshot(
        generated_at="2026-12-04T20:00:00Z",
        regime_posture="RISK_OFF",
        vix=26.8,
        vix_3m=None,
        vix_term="FRED",
        spy_last=738.86,
        spy_chg_1d_pct=-0.03,
        qqq_chg_1d_pct=-0.56,
        next_macro_event="FOMC",
        core_allocation=[],
        opportunities=[],
        ohlcv_as_of="2026-12-02",
    )
    save_radar_cache(stale_snap, str(cache))
    # Without ohlcv_db (legacy callers), returns cached snapshot as before.
    assert load_cached_radar(str(cache)) is not None
    # With ohlcv_db having a newer session, auto-invalidates.
    assert load_cached_radar(str(cache), ohlcv_db=str(db)) is None

    fresh_snap = RadarSnapshot(
        generated_at="2026-12-04T23:00:00Z",
        regime_posture="RISK_OFF",
        vix=18.46,
        vix_3m=None,
        vix_term="FRED",
        spy_last=728.08,
        spy_chg_1d_pct=-1.50,
        qqq_chg_1d_pct=-2.64,
        next_macro_event="FOMC",
        core_allocation=[],
        opportunities=[],
        ohlcv_as_of="2026-12-04",
    )
    save_radar_cache(fresh_snap, str(cache))
    loaded = load_cached_radar(str(cache), ohlcv_db=str(db))
    assert loaded is not None
    assert loaded.spy_last == 728.08


def test_analyze_custom_legs_exact_breakeven_and_zero_center_pnl() -> None:
    legs = [
        OptionLeg(opt_type="put", side="SELL", strike=690.0, expiration="2027-01-15", dte=45, bid=6.0, ask=6.2, mid=6.1, iv=0.24, qty=1),
        OptionLeg(opt_type="put", side="BUY", strike=680.0, expiration="2027-01-15", dte=45, bid=4.0, ask=4.2, mid=4.1, iv=0.25, qty=1),
    ]
    an = analyze_custom_legs("SPY", 728.08, legs, days_elapsed=0, iv_shock_pct=0.0)
    assert an.max_risk_usd == 800.0
    assert an.breakevens == [688.0]
    # Center of 5x9 Price x IV grid (iv_shock=0 row index 2, price_shock=0 col index 4) must be $0 at T+0.
    assert an.grid_pnl[2][4] == 0.0
    assert 0.65 < an.pop_mkt < 0.85


def test_rebalance_cash_target_usd_matches_residual_and_sums_to_account() -> None:
    core = [
        {"ticker": "XLE", "rank": 1, "target_weight": 0.2811, "vol_scale": 0.843, "spot": 63.64},
        {"ticker": "XLV", "rank": 2, "target_weight": 0.2811, "vol_scale": 0.843, "spot": 183.84},
        {"ticker": "XLP", "rank": 3, "target_weight": 0.2811, "vol_scale": 0.843, "spot": 91.67},
        {"ticker": "CASH", "rank": 0, "target_weight": 0.1568, "vol_scale": 0.843, "spot": 1.0},
    ]
    plan = compute_tfsa_rebalance(core, account_usd=15000.0, current_shares={}, fractional=True)
    cash_ord = next(o for o in plan.orders if o.ticker == "CASH/SGOV")
    assert cash_ord.target_usd == plan.estimated_cash_after_usd
    assert cash_ord.target_shares == plan.estimated_cash_after_usd
    assert abs(sum(o.target_usd for o in plan.orders) - 15000.0) < 0.05


def test_ui_fan_chart_uses_unique_gradient_ids_and_reports_html_renders() -> None:
    assert "let fanGradSeq = 0;" in FAN_JS
    assert "const gid = 'fhg' + (++fanGradSeq);" in FAN_JS
    html = build_reports_index_html()
    assert "<!doctype html>" in html.lower()


def test_sanitize_desk_overview_scrubs_nan_capture_errors() -> None:
    raw = {
        "health": {
            "pipes": {"capture": {"status": "STALE", "detail": "Research job failed: cannot convert float NaN to integer"}},
        },
        "capture_health": {
            "sessions": [{
                "session": "2026-11-30",
                "research_detail": "cannot convert float NaN to integer",
                "issues": {"provider_failure": ["Research job failed: cannot convert float NaN to integer"]},
            }],
        },
    }
    san = _sanitize_desk_overview(raw)
    assert "NaN" not in json.dumps(san)


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_demo_engine_math_and_evaluate_schema_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    harness = r"""
const fs = require('fs');
const store = {};
const window = { addEventListener() {}, __DEMO_META: { page: 'decide', snapshotDate: '2026-12-04' } };
const location = { search: '', href: 'https://example.com/decide.html' };
const document = { addEventListener() {} };
const sessionStorage = { getItem: k => store[k] || null, setItem: (k, v) => { store[k] = String(v); } };
const localStorage = { getItem: () => null, setItem() {} };

const mockChunks = {
  'data/core.json': { snapshot_date: '2026-12-04', desk_overview: { snapshot: {}, profile: {}, book: {}, portfolio_heat: { open_options: [] } } },
  'data/eval.json': {
    evaluations: {}, cards: {}, express: {}, spots: { TSLA: 350.0, SPY: 728.08 },
    dated_closes: {
      SPY: { d: Array.from({length: 60}, (_, i) => `2026-09-${String((i%28)+1).padStart(2,'0')}-${i}`), c: Array.from({length: 60}, (_, i) => 700 + Math.sin(i)*10) },
      BTC: { d: Array.from({length: 60}, (_, i) => `2026-09-${String((i%28)+1).padStart(2,'0')}-${i}`), c: Array.from({length: 60}, (_, i) => 45000 + Math.cos(i)*1500) },
    },
    returns_260d: {},
  },
  'data/options.json': { discover: { screener_rows: [{ ticker: 'TSLA', spot: 350.0, rv20_pct: 55.0, sector_etf: 'XLY', sector_posture: 'NEUTRAL' }] }, scan: { rows: [] }, chains: {} },
  'data/crypto.json': {
    coins: { BTC: { mark_px: 46621, rv20: 0.55 } },
    odds: { BTC: { '7': { coin: 'BTC', price: 46621, horizon_days: 7, regime: { vol_daily: 0.03 } } } },
  },
};
window.fetch = async (url) => {
  const rel = String(url).replace(/^\.\//, '');
  const obj = mockChunks[rel] || {};
  return { ok: true, status: 200, json: async () => obj, text: async () => JSON.stringify(obj) };
};
const code = fs.readFileSync(process.argv[2], 'utf8');
new Function('window', 'location', 'document', 'sessionStorage', 'localStorage', code)(window, location, document, sessionStorage, localStorage);

(async () => {
  // 1. twoBarrierProbs sanity
  const tb = window.__DEMO_BS.twoBarrierProbs(0.50, 0.01, 0.08);
  // 2. Analyze exact breakeven + $0 center P&L
  const an = await (await window.fetch('/desk/api/options/analyze', {
    method: 'POST', body: JSON.stringify({
      spot: 728.08, days_elapsed: 0, iv_shock_pct: 0,
      legs: [
        { opt_type: 'put', side: 'SELL', strike: 690, dte: 45, iv: 0.24, qty: 1, bid: 6.0, ask: 6.2, mid: 6.1 },
        { opt_type: 'put', side: 'BUY', strike: 680, dte: 45, iv: 0.25, qty: 1, bid: 4.0, ask: 4.2, mid: 4.1 },
      ]
    })
  })).json();
  // 3. Evaluate non-flagship ticker (TSLA bear) -> must match DECIDE_HTML schema!
  const ev = await (await window.fetch('/decide/api/evaluate', {
    method: 'POST', body: JSON.stringify({ symbol: 'TSLA', direction: 'bear', horizon_days: 21, risk_usd: 200, stop_pct: 0.06, account_type: 'tfsa' })
  })).json();
  // 4. Crypto odds wide stop / tight target
  const co = await (await window.fetch('/crypto/api/odds', {
    method: 'POST', body: JSON.stringify({ coin: 'BTC', days: 7, side: 'long', leverage: 2, stop_px: 23310, target_px: 47087 })
  })).json();
  // 5. Book risk date alignment
  const br = await (await window.fetch('/decide/api/book-risk', {
    method: 'POST', body: JSON.stringify({ holdings: { SPY: 5000, BTC: 2000 } })
  })).json();
  console.log(JSON.stringify({ tb, an: an.analysis, ev, co: co.trade, br }));
})().catch(e => { console.error(e); process.exit(1); });
"""
    js_file = tmp_path / "demo_checks.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file), str(ENGINE_SRC)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)

    # 1. Exact barrier math
    assert out["tb"]["pWin"] > 0.85
    assert abs((out["tb"]["pWin"] + out["tb"]["pLoss"] + out["tb"]["pStay"]) - 1.0) < 1e-6

    # 2. Exact Bull Put breakeven & zero center P&L
    assert out["an"]["breakevens"] == [688.0]
    assert out["an"]["max_risk_usd"] == 800
    assert out["an"]["grid_pnl"][2][3] == 0

    # 3. Non-flagship Decide Evaluate schema matches DECIDE_HTML exactly
    ev = out["ev"]
    assert all("label" in c and c["label"] for c in ev["gate"]["checks"])
    assert len(ev["scenarios"]["columns"]) == 5
    assert len(ev["scenarios"]["checkpoints"]) == 3
    v0 = ev["scenarios"]["vehicles"][0]
    assert len(v0["grid"]) == 3 and len(v0["grid"][0]) == 5
    assert ev["gate"]["order_ticket"]["plain_text"]
    assert ev["gate"]["walk_away_plan"]["rule"]

    # 4. Crypto odds wide-stop + 1%-target has high p_win_first (not 25%!)
    assert out["co"]["p_win_first"] > 0.85
    assert abs((out["co"]["p_win_first"] + out["co"]["p_loss_first"] + out["co"]["p_neither"]) - 1.0) < 1e-6

    # 5. Date-aligned cross-asset book risk
    assert out["br"]["available"] is True
    assert out["br"]["common_sessions"] == 59
