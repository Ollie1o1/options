"""Tests for the Options & TFSA Desk personalized Chart & Surface Reads (`src/options_chart_read.py`) and UI wiring."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest

from src import options_chart_read as ocr
from src.profile import UserProfile
from src.web_terminal import TERMINAL_HTML


def _sample_price_history(n: int = 300, *, trend: float = 0.0008) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    rets = rng.normal(trend, 0.011, size=n)
    closes = [round(float(x), 2) for x in 100.0 * np.exp(np.cumsum(rets))]
    dates = [f"2025-{(i // 28) % 12 + 1:02d}-{(i % 28) + 1:02d}" for i in range(n)]
    sma50: List[Any] = [None if i < 49 else round(float(np.mean(closes[i - 49 : i + 1])), 2) for i in range(n)]
    sma200: List[Any] = [None if i < 199 else round(float(np.mean(closes[i - 199 : i + 1])), 2) for i in range(n)]
    return {"dates": dates, "close": closes, "sma50": sma50, "sma200": sma200, "adjusted": True}


def test_equity_timeframe_reads_cover_all_windows_and_personalize_tfsa() -> None:
    ph = _sample_price_history(320, trend=0.001)
    dossier = {
        "spot": ph["close"][-1],
        "atm_iv": 36.0,
        "rv_20_ann": 24.0,
        "iv_vs_rv_ratio": 1.50,
        "skew_25d_vp": 6.2,
        "rsi_2": 12.0,
        "mom_12_1_pct": 24.5,
        "days_to_earnings": 45,
        "sector_etf": "XLK",
        "sector_posture": "FAVOR",
        "risk_flags": [],
    }
    prof = UserProfile(account_type="tfsa", tfsa_usd=15_000.0, risk_budget_usd=300.0, core_holdings={"NVDA": 10.0})
    reads, strip = ocr.build_equity_timeframe_reads("NVDA", ph, dossier, profile=prof)

    assert set(reads.keys()) == {"1M", "3M", "6M", "1Y", "MAX"}
    assert [s["iv"] for s in strip] == ["1M", "3M", "6M", "1Y", "MAX"]
    r1y = reads["1Y"]
    r1m = reads["1M"]
    assert r1y["interval_label"] == "1Y"
    assert r1m["interval_label"] == "1M"
    assert r1y["headline"] != r1m["headline"]
    assert any("already holds 10 shares" in s for s in r1y["what_you_see"])
    assert "TFSA" in r1y["course_of_action"]["primary"]
    assert "never compare them raw against option strikes" in r1y["disclaimer"]
    # Earnings warning triggers when earnings <= 14d
    dossier_earn = {**dossier, "days_to_earnings": 5}
    r_earn = ocr.build_equity_chart_read("NVDA", ph, dossier_earn, window_key="3M", window_days=63, profile=prof)
    assert "EARNINGS IN 5D" in r_earn["stance"]


def test_chain_surface_read_diagnoses_gex_vrp_skew_term_and_account() -> None:
    chain = {
        "ticker": "SPY",
        "spot": 580.0,
        "expiration": "2027-01-15",
        "dte": 35,
        "atm_iv_pct": 21.5,
        "rv20_pct": 14.0,
        "iv_vs_rv": 1.54,
        "skew_25d_vp": 7.4,
        "expected_move_pct": 6.6,
        "expected_move_usd": 38.28,
        "median_spread_pct": 0.03,
        "net_gex_m": 42.5,
        "gex_regime": "PINNING",
        "gamma_flip": 565.0,
        "call_wall": 600.0,
        "put_wall": 555.0,
        "term_points": [(14, 19.0), (35, 21.5), (65, 23.0)],
        "earnings_days": None,
    }
    tfsa_read = ocr.build_chain_surface_read(chain, profile=UserProfile(account_type="tfsa", risk_budget_usd=300.0))
    assert "RICH VOL + PINNING GEX" in tfsa_read["stance"]
    assert "TAXABLE-only" in tfsa_read["course_of_action"]["primary"]
    assert "$555" in tfsa_read["course_of_action"]["target_focus"] and "$600" in tfsa_read["course_of_action"]["target_focus"]

    tax_read = ocr.build_chain_surface_read(chain, profile=UserProfile(account_type="taxable", risk_budget_usd=500.0))
    assert "Bull Put" in tax_read["course_of_action"]["primary"]

    # Inverted term structure + earnings straddle
    chain_earn = {**chain, "earnings_days": 10, "term_points": [(14, 34.0), (35, 26.0), (65, 22.0)]}
    earn_read = ocr.build_chain_surface_read(chain_earn, profile=UserProfile(account_type="taxable"))
    assert "EARNINGS EXPIRATION" in earn_read["stance"]
    assert any("Backwardation" in f["metric"] for f in earn_read["factors"])


def test_position_heatmap_read_detects_greek_driver_worst_cell_and_tfsa_gate() -> None:
    analysis = {
        "ticker": "SPY",
        "spot": 580.0,
        "structure_name": "Bull Put Spread",
        "is_credit": True,
        "tfsa_legal": False,
        "friction_pct": 0.16,
        "max_risk_usd": 450.0,
        "max_profit_usd": 150.0,
        "delta_dollars": 180.0,
        "theta_per_day_usd": 3.5,
        "vega_per_1pct_usd": -18.0,
        "pop_mkt": 0.72,
        "breakevens": [563.5],
        "ladder": {"step1_label": "Step 1: Limit $1.50", "abort_label": "Abort below $1.35"},
        "grid_price_shocks": [-10.0, 0.0, 10.0],
        "grid_iv_shocks": [20.0, 0.0, -20.0],
        "grid_pnl": [[-410.0, -90.0, 80.0], [-360.0, 0.0, 120.0], [-290.0, 65.0, 145.0]],
    }
    r_tfsa = ocr.build_position_heatmap_read(analysis, profile=UserProfile(account_type="tfsa", risk_budget_usd=300.0))
    assert "BLOCKED IN TFSA" in r_tfsa["stance"]
    assert any("Vega-dominant" in f["metric"] for f in r_tfsa["factors"])
    assert any("-$410" in f["metric"] for f in r_tfsa["factors"])

    r_tax = ocr.build_position_heatmap_read(analysis, profile=UserProfile(account_type="taxable", risk_budget_usd=300.0))
    assert "HIGH FRICTION + OVER BUDGET" in r_tax["stance"]


def test_sandbox_rrg_and_ghost_race_reads() -> None:
    express = {
        "ticker": "AAPL",
        "spot": 200.0,
        "iv_pct": 24.0,
        "rnd_source": "svi",
        "view": {"direction": "BULLISH", "target_move_pct": 0.14, "horizon_days": 30, "risk_budget_usd": 300.0, "account_type": "tfsa"},
        "vehicles": [
            {"vehicle": "Shares", "recommended": True, "tfsa_legal": True, "capital_at_risk_usd": 300.0,
             "friction_pct_of_reward": 0.5, "ev_view_net_usd": 38.0, "pop_view": 0.62, "theta_per_day_usd": 0.0, "delta_dollars": 300.0},
            {"vehicle": "Bull Put Credit Spread", "recommended": False, "tfsa_legal": False, "capital_at_risk_usd": 300.0,
             "friction_pct_of_reward": 14.0, "ev_view_net_usd": -12.0, "pop_view": 0.68, "theta_per_day_usd": 2.1, "delta_dollars": 120.0},
        ],
        "curve": {
            "prices": [180.0, 190.0, 200.0, 210.0, 228.0],
            "pdf_norm": [0.2, 0.7, 1.0, 0.7, 0.2],
            "share_pnl": [-30.0, -15.0, 0.0, 15.0, 42.0],
            "vehicle_payoffs": [[-30.0, -15.0, 0.0, 15.0, 42.0], [-200.0, 60.0, 60.0, 60.0, 60.0]],
            "target_price": 228.0,
        },
    }
    sb_reads = ocr.build_sandbox_reads(express, profile=UserProfile(account_type="tfsa", risk_budget_usd=300.0))
    assert len(sb_reads) == 2
    assert "TOP VEHICLE" in sb_reads[0]["stance"]
    assert "NOT TFSA-LEGAL" in sb_reads[1]["stance"]

    rrg = ocr.build_rrg_read([
        {"etf": "XLK", "name": "Tech", "rs_63d_pct": 8.0, "rs_21d_pct": 5.0, "weight": 0.33, "posture": "FAVOR"},
        {"etf": "XLI", "name": "Ind", "rs_63d_pct": 5.0, "rs_21d_pct": 3.0, "weight": 0.33, "posture": "FAVOR"},
        {"etf": "XLF", "name": "Fin", "rs_63d_pct": -3.0, "rs_21d_pct": 2.0, "weight": 0.0, "posture": "NEUTRAL"},
        {"etf": "XLE", "name": "Energy", "rs_63d_pct": -9.0, "rs_21d_pct": -6.0, "weight": 0.0, "posture": "AVOID"},
    ])
    assert "2 sectors Lead" in rrg["headline"]
    assert "XLK" in rrg["headline"]

    ghost = ocr.build_ghost_race_read(
        {"vm_ret_pct": 14.2, "spy_ret_pct": 9.8, "real_ret_pct": 11.1, "vm_cash_only_boost_pct": 1.4},
        heat={"total_heat_usd": 1350.0, "heat_cap_usd": 1500.0, "remaining_heat_usd": 150.0},
        sleeve_guard={"state": "NORMAL"},
        profile=UserProfile(risk_budget_usd=300.0),
    )
    assert "NEAR HEAT CAP" in ghost["stance"]
    assert "+4.4%" in ghost["headline"]


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_options_terminal_chart_reads_render_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    ph = _sample_price_history(260)
    dos = {"spot": ph["close"][-1], "atm_iv": 28.0, "rv_20_ann": 20.0, "iv_vs_rv_ratio": 1.4, "sector_posture": "FAVOR"}
    reads, strip = ocr.build_equity_timeframe_reads("SPY", ph, dos, profile=UserProfile())
    chain = {
        "ticker": "SPY", "spot": 580.0, "expiration": "2027-01-15", "dte": 35,
        "atm_iv_pct": 20.0, "rv20_pct": 15.0, "iv_vs_rv": 1.33, "gamma_flip": 565.0,
        "call_wall": 600.0, "put_wall": 555.0, "net_gex_m": 25.0, "gex_regime": "PINNING",
        "gex_by_strike": [{"strike": 580, "gex_m": 12.0}],
        "rows": [{"strike": 570, "call": {"iv": 0.21}, "put": {"iv": 0.22}},
                 {"strike": 580, "call": {"iv": 0.20}, "put": {"iv": 0.20}},
                 {"strike": 590, "call": {"iv": 0.19}, "put": {"iv": 0.21}}],
        "term_points": [[14, 18.5], [35, 20.0], [65, 21.2]],
    }
    chain_read = ocr.build_chain_surface_read(chain, profile=UserProfile())

    js_file = tmp_path / "desk.js"
    js_file.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    data_file = tmp_path / "payload.json"
    data_file.write_text(
        json.dumps({"card": {"ticker": "SPY", "price_history": ph, "chart_reads": reads, "timeframe_strip": strip},
                    "chain": chain, "chain_read": chain_read}, allow_nan=False),
        encoding="utf-8",
    )

    runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const payload = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [], contains: () => false,
  closest: () => null, focus: noop, blur: noop });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900, localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: { readyState: 'complete', documentElement: { setAttribute: noop, getAttribute: () => 'dark' },
    body: { appendChild: noop }, head: { appendChild: noop }, activeElement: { tagName: 'BODY', blur: noop },
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelector: () => fakeEl(), querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src + '\n;globalThis.__set = (c, ch, chr) => { _CARD_DATA = c; OH_CHAIN = ch; OH_CHAIN_READ = chr; };', ctx);
ctx.__set(payload.card, payload.chain, payload.chain_read);

// 1. Evidence card timeframe switching renders personalized read for 3M
ctx.setCardTimeframe('3M');
const cardHtml = byId['c-chart-read'].innerHTML;
for (const tok of ['Personalized Chart Read', '3M', 'What You\'re Seeing', 'Best Course of Action', 'Open in Sandbox', 'Inspect Option Chain']) {
  if (!cardHtml.includes(tok)) throw new Error('Evidence card read missing: ' + tok);
}
if (/NaN|undefined/.test(cardHtml)) throw new Error('NaN/undefined in card chart read');

// 2. Chain Matrix default inspector renders Chain Surface Read
ctx.renderWebChainDefaultInspector();
const chainHtml = byId['oh-ch-insp'].innerHTML;
for (const tok of ['Chain Surface Read', 'RICH VOL + PINNING GEX', 'Dealer GEX Profile', 'IV Term Structure']) {
  if (!chainHtml.includes(tok)) throw new Error('Chain inspector missing: ' + tok);
}
if (/NaN|undefined/.test(chainHtml)) throw new Error('NaN/undefined in chain read');
console.log('ok');
"""
    run_file = tmp_path / "run.js"
    run_file.write_text(runner, encoding="utf-8")
    res = subprocess.run([node, str(run_file), str(js_file), str(data_file)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
