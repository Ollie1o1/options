"""Tests for Cross-Asset Regime Router, Catalyst Thesis Engine, Policy Shocks & Two-Layer Grading."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from click.testing import CliRunner

from src.alpha.macro_plumbing import classify_policy_theme, parse_polymarket_macro
from src.decision_hub import journal as jmod
from src.decision_hub.engine import DecisionHub
from src.decision_hub.thesis_engine import (
    build_catalyst_theses,
    plan_custom_thesis,
    record_thesis_forward,
    thesis_forward_log_stats,
)
from src.decision_hub.web import DecisionWebApp
from src.decision_hub.web_page import DECIDE_HTML
from src.odds.labels import label as odds_label
from src.regime_router import build_cross_asset_regime, classify_regime_posture, scan_post_catalyst_drift


def _make_synth_ohlcv_db(path: Path, tickers: Dict[str, List[float]], *, start_date: dt.date = dt.date(2025, 10, 1)) -> str:
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    for tk, closes in tickers.items():
        d = start_date
        for c in closes:
            while d.weekday() >= 5:
                d += dt.timedelta(days=1)
            con.execute(
                "INSERT INTO ohlcv VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tk, d.isoformat(), c * 0.998, c * 1.012, c * 0.988, c, 25_000_000.0),
            )
            d += dt.timedelta(days=1)
    con.commit()
    con.close()
    return str(path)


def _make_vol_db(path: Path, rows: List[Tuple[str, str, float, float, float, float]]) -> str:
    from src.odds.vol_context_archive import ensure_db

    ensure_db(str(path))
    con = sqlite3.connect(str(path))
    for snap_date, sym, spot, front_iv, back_iv, ratio in rows:
        con.execute(
            "INSERT OR REPLACE INTO symbol_chain_structure "
            "(snap_date, symbol, spot, front_iv, back_iv, iv_term_ratio, implied_borrow_ann, net_gex_usd, gex_flip_price, put_25d_skew, wings_bf) "
            "VALUES (?, ?, ?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL)",
            (snap_date, sym, spot, front_iv, back_iv, ratio),
        )
    con.commit()
    con.close()
    return str(path)


# ── 1. Policy Prediction-Market Parsing & Spread Guard ──────────────────────


def test_parse_polymarket_policy_markets_enforces_spread_guard_and_24h_shifts() -> None:
    raw = [
        # Liquid tariff shock (+12pt 24h) -> must be kept and sorted first
        {
            "question": "Will the US impose new tariffs on China semiconductors by Q2?",
            "bestBid": 0.60, "bestAsk": 0.64, "volume24hr": 150000, "oneDayPriceChange": 0.12,
            "endDate": "2027-06-30T00:00:00Z",
        },
        # Wide spread (0.10 > 0.05) -> MUST be rejected
        {
            "question": "Will the Fed cut interest rates in March?",
            "bestBid": 0.40, "bestAsk": 0.50, "volume24hr": 900000, "oneDayPriceChange": 0.20,
        },
        # Zero bid (one-sided book) -> MUST be rejected
        {
            "question": "Will SEC approve a new crypto ETF this month?",
            "bestBid": 0.00, "bestAsk": 0.04, "volume24hr": 500000,
        },
        # Clean crypto policy market using prior snapshot delta fallback
        {
            "question": "Will Congress pass a federal stablecoin bill in 2027?",
            "bestBid": 0.54, "bestAsk": 0.56, "volume24hr": 80000,
        },
    ]
    prior = [{"question": "Will Congress pass a federal stablecoin bill in 2027?", "prob_pct": 44.0}]
    parsed = parse_polymarket_macro(raw, max_spread=0.05, prior_markets=prior)

    assert len(parsed) == 2
    assert parsed[0]["theme"] == "trade_tariffs"
    assert parsed[0]["prob_pct"] == 62.0
    assert parsed[0]["shift_24h_pts"] == 12.0
    assert parsed[0]["end_date"] == "2027-06-30"
    assert parsed[1]["theme"] == "crypto_policy"
    assert parsed[1]["prob_pct"] == 55.0
    assert parsed[1]["shift_24h_pts"] == 11.0
    assert classify_policy_theme("Will OPEC cut crude oil output?") == "energy"


# ── 2. Cross-Asset Regime Router & Post-Catalyst Drift ──────────────────────


def test_regime_router_classifies_all_postures_and_crypto_guardrails() -> None:
    # Backwardation shock
    shock = classify_regime_posture(
        {"vix": 29.5, "vix_term_ratio": 1.09, "vix_term_label": "BACKWARDATION", "hy_oas": 4.9},
        {"spy_above_200": True, "spy_above_50": False, "spy_ret_20d": -0.04},
        {"btc_lean": "no_lean", "crowding_state": "NEUTRAL"},
        [],
    )
    assert shock["posture"] == "EVENT_SHOCK_BACKWARDATION"
    assert shock["options_playbook"]["size_multiplier"] <= 0.5
    assert any("naked" in x.lower() for x in shock["options_playbook"]["avoid"])
    assert any("leveraged perps" in x.lower() for x in shock["crypto_playbook"]["do"])

    # Macro headwind (broken SPY 200d)
    head = classify_regime_posture(
        {"vix": 21.0, "vix_term_ratio": 0.92, "vix_term_label": "CONTANGO", "hy_oas": 4.2},
        {"spy_above_200": False, "spy_above_50": False, "spy_ret_20d": -0.05},
        {"btc_lean": "short", "crowding_state": "NEUTRAL"},
        [],
    )
    assert head["posture"] == "MACRO_HEADWIND_DEFENSIVE"
    assert head["crypto_playbook"]["size_multiplier"] == 0.0  # never force crypto shorts

    # Quiet risk-on
    quiet = classify_regime_posture(
        {"vix": 14.5, "vix_term_ratio": 0.86, "vix_term_label": "CONTANGO", "hy_oas": 3.1, "fed_liq_chg_4w_b": 85.0},
        {"spy_above_200": True, "spy_above_50": True, "spy_ret_20d": 0.03},
        {"btc_lean": "long", "crowding_state": "FLUSHED_ENTRY_WINDOW"},
        [],
    )
    assert quiet["posture"] == "RISK_ON_QUIET"
    assert quiet["options_playbook"]["size_multiplier"] == 1.0
    assert quiet["crypto_playbook"]["size_multiplier"] == 1.0

    # Uptrend + >=10pt policy shock
    elev = classify_regime_posture(
        {"vix": 17.0, "vix_term_ratio": 0.91, "vix_term_label": "CONTANGO", "hy_oas": 3.3},
        {"spy_above_200": True, "spy_above_50": True, "spy_ret_20d": 0.02},
        {"btc_lean": "long", "crowding_state": "NEUTRAL"},
        [{"question": "Tariffs", "shift_24h_pts": 12.5}],
    )
    assert elev["posture"] == "TREND_ELEVATED_VOL"


def test_post_catalyst_drift_detects_cooled_earnings_drift_and_skips_inverted_iv(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base_spy = 500.0 * np.exp(np.cumsum(rng.normal(0.0004, 0.006, 220)))
    # NVDA: steady uptrend + strong +7% post-earnings follow-through over last 5 days
    nvda = 120.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.010, 215)))
    nvda = np.concatenate([nvda, nvda[-1] * np.array([1.015, 1.03, 1.045, 1.06, 1.075])])
    # AMD: similar drift, but IV term structure is still inverted (1.25x) -> MUST be skipped
    amd = 140.0 * np.exp(np.cumsum(rng.normal(0.0008, 0.010, 215)))
    amd = np.concatenate([amd, amd[-1] * np.array([1.015, 1.03, 1.045, 1.06, 1.075])])

    ohlcv_db = _make_synth_ohlcv_db(tmp_path / "eq.db", {"SPY": base_spy.tolist(), "NVDA": nvda.tolist(), "AMD": amd.tolist()})
    # Find last date written
    con = sqlite3.connect(ohlcv_db)
    last_d = dt.date.fromisoformat(con.execute("SELECT MAX(date) FROM ohlcv").fetchone()[0])
    con.close()

    edgar_file = tmp_path / "edgar.json"
    earn_d = (last_d - dt.timedelta(days=4)).isoformat()
    edgar_file.write_text(json.dumps({"NVDA": [earn_d], "AMD": [earn_d]}), encoding="utf-8")

    vol_db = _make_vol_db(
        tmp_path / "vol.db",
        [
            (last_d.isoformat(), "NVDA", float(nvda[-1]), 0.34, 0.36, 0.94),
            (last_d.isoformat(), "AMD", float(amd[-1]), 0.65, 0.52, 1.25),
        ],
    )

    drift = scan_post_catalyst_drift(
        ohlcv_db=ohlcv_db, vol_db=vol_db, news_db=str(tmp_path / "none.db"),
        edgar_cache=str(edgar_file), today=last_d,
    )
    syms = [d["symbol"] for d in drift]
    assert "NVDA" in syms
    assert "AMD" not in syms
    nvda_row = next(d for d in drift if d["symbol"] == "NVDA")
    assert nvda_row["catalyst_kind"] == "POST_EARNINGS_DRIFT"
    assert nvda_row["direction"] == "bull"


# ── 3. Catalyst Thesis Engine & Point-in-Time Forward Log ───────────────────


def test_catalyst_thesis_engine_triggers_custom_planner_and_idempotent_log(tmp_path: Path) -> None:
    rng = np.random.default_rng(42)
    spy = (520.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.007, 230)))).tolist()
    smh = (240.0 * np.exp(np.cumsum(rng.normal(0.0006, 0.011, 230)))).tolist()
    tlt = (92.0 * np.exp(np.cumsum(rng.normal(0.0001, 0.007, 230)))).tolist()
    ohlcv_db = _make_synth_ohlcv_db(tmp_path / "eq.db", {"SPY": spy, "SMH": smh, "TLT": tlt})
    vol_db = _make_vol_db(
        tmp_path / "vol.db",
        [
            ("2026-12-06", "SPY", spy[-1], 0.28, 0.21, 1.33),  # panic vol >= 1.35x rv20 (~0.11)
            ("2026-12-06", "TLT", tlt[-1], 0.08, 0.11, 0.73),  # cheap convexity <= 0.95x
        ],
    )
    plumbing_file = tmp_path / "macro_plumbing.json"
    plumbing_file.write_text(
        json.dumps({
            "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),  # an old "24h" move is not news
            "vix_curve": {"vix9d": 15.0, "vix": 16.5, "vix3m": 19.0, "vix6m": 20.5},
            "vix_term_label": "CONTANGO",
            "fed_net_liquidity_b": 6100.0,
            "fed_liq_chg_4w_b": 40.0,
            "polymarket_macro": [
                {
                    "question": "Will US raise tariffs on China semiconductors in Q1?",
                    "prob_pct": 66.0, "spread_pts": 2.0, "volume_24h": 220000.0,
                    "shift_24h_pts": 14.0, "theme": "trade_tariffs", "source": "Polymarket",
                }
            ],
        }),
        encoding="utf-8",
    )
    log_db = str(tmp_path / "thesis_log.db")

    bundle = build_catalyst_theses(
        ohlcv_db=ohlcv_db,
        crypto_market_db=str(tmp_path / "no_crypto.db"),
        plumbing_path=str(plumbing_file),
        vol_db=vol_db,
        rates_path=str(tmp_path / "no_rates.json"),
        fred_path=str(tmp_path / "no_fred.json"),
        news_db=str(tmp_path / "no_news.db"),
        edgar_cache=str(tmp_path / "no_edgar.json"),
        thesis_log_db=log_db,
        pred_bridge_divergences=[{"coin": "BTC", "question": "BTC > $110k", "divergence_pts": 8.5}],
        use_ai=False,
        log_forward=True,
    )
    trigs = {c["trigger_type"] for c in bundle["theses"]}
    assert "POLICY_ODDS_SHOCK" in trigs
    assert "VOL_DISLOCATION" in trigs
    assert "PREDMARKET_RND_GAP" in trigs
    for c in bundle["theses"]:
        # PICK_TRUST C1/C2 invariant: never claims proven, always PAPER ONLY, never injects a tested signal_id
        assert c["evidence_badge"] == "UNTESTED · PAPER ONLY"
        assert c["evaluate_params"]["source"] == "my_idea"
        assert c["evaluate_params"]["signal_id"] is None
        assert c["course_of_action"]["suggested_stop_pct"] >= c["priced_in_check"]["noise_stop_pct"]

    # Idempotency check: second call on same UTC day must insert 0 duplicate rows
    first_count = bundle["forward_log"]["total_logged"]
    assert first_count == len(bundle["theses"])
    n_dup = record_thesis_forward(bundle["theses"], regime_posture="TREND_ELEVATED_VOL", db_path=log_db)
    assert n_dup == 0
    assert thesis_forward_log_stats(log_db)["total_logged"] == first_count

    # Custom user prompt planning
    custom = plan_custom_thesis(
        "US imposes new tariffs on China semiconductors",
        ohlcv_db=ohlcv_db,
        crypto_market_db=str(tmp_path / "no_crypto.db"),
        plumbing_path=str(plumbing_file),
        vol_db=vol_db,
        rates_path=str(tmp_path / "no_rates.json"),
        fred_path=str(tmp_path / "no_fred.json"),
        thesis_log_db=log_db,
        use_ai=False,
    )
    card = custom["card"]
    assert card["trigger_type"] == "CUSTOM_THESIS"
    assert card["theme"] == "trade_tariffs"
    assert card["primary_symbol"] in ("FXI", "SMH")
    assert card["direction"] == "bear"
    assert "TFSA" in card["course_of_action"]["tfsa_action"]
    assert "cannot" in card["course_of_action"]["tfsa_action"].lower() or "blocks" in card["course_of_action"]["tfsa_action"].lower()

    # Crypto custom prompt
    cr_custom = plan_custom_thesis(
        "SEC approves spot Solana ETF",
        ohlcv_db=ohlcv_db,
        crypto_market_db=str(tmp_path / "no_crypto.db"),
        plumbing_path=str(plumbing_file),
        vol_db=vol_db,
        rates_path=str(tmp_path / "no_rates.json"),
        fred_path=str(tmp_path / "no_fred.json"),
        thesis_log_db=log_db,
    )
    assert cr_custom["card"]["primary_symbol"] == "SOL"
    assert cr_custom["card"]["asset_class"] == "crypto"
    assert cr_custom["card"]["direction"] == "bull"


# ── 4. Two-Layer Journal Grading (Thesis Accuracy vs Vehicle Execution) ─────


def test_two_layer_journal_grading_separates_direction_from_vehicle_leaks(tmp_path: Path) -> None:
    db = str(tmp_path / "journal.db")
    # Trade 1: Bullish long option on NVDA — underlying rallied +6% ($100 -> $106), yet option lost -$120 (IV crush!)
    t1 = jmod.log_decision(
        asset_class="equity", symbol="NVDA", direction="bull", vehicle="long_option_90d",
        source="my_idea", thesis_tag="policy_macro", thesis_type="policy_macro",
        conviction=2, thesis="Tariff exemption sparks NVDA rally", entry_px=100.0,
        stop_px=93.0, target_px=115.0, max_risk_usd=150.0,
        invalidation_note="Close < $93", counter_thesis="IV already elevated",
        regime_at_entry="TREND_ELEVATED_VOL", catalyst_trigger="POLICY_ODDS_SHOCK",
        db_path=db,
    )
    assert t1["thesis_type"] == "policy_macro"
    assert t1["invalidation_note"] == "Close < $93"
    c1 = jmod.close_decision(t1["id"], pnl_usd=-120.0, exit_px=1.80, underlying_exit_px=106.0, db_path=db)
    assert c1["thesis_right"] == 1
    assert c1["vehicle_grade"] == "VEHICLE_LEAK"

    # Trade 2: Bullish debit vertical on SPY — underlying rallied +4% ($500 -> $520), made +$180 -> CAPTURED_EDGE
    t2 = jmod.log_decision(
        asset_class="equity", symbol="SPY", direction="bull", vehicle="debit_vertical",
        source="my_idea", thesis_tag="post_catalyst_drift", thesis_type="post_catalyst_drift",
        conviction=2, thesis="Post-FOMC drift continuation", entry_px=500.0,
        stop_px=480.0, max_risk_usd=150.0, db_path=db,
    )
    c2 = jmod.close_decision(t2["id"], pnl_usd=180.0, underlying_exit_px=520.0, db_path=db)
    assert c2["thesis_right"] == 1
    assert c2["vehicle_grade"] == "CAPTURED_EDGE"

    # Trade 3: Wrong direction, respected stop (-0.9R) -> PROTECTED_DOWNSIDE
    t3 = jmod.log_decision(
        asset_class="crypto", symbol="BTC", direction="bull", vehicle="spot_1x",
        source="my_idea", thesis_tag="carry", thesis_type="crypto_crowding",
        conviction=2, thesis="Flushed funding bounce", entry_px=90000.0,
        stop_px=84000.0, max_risk_usd=100.0, db_path=db,
    )
    # For spot_1x, exit_px automatically populates underlying_exit_px
    c3 = jmod.close_decision(t3["id"], pnl_usd=-90.0, exit_px=84600.0, db_path=db)
    assert c3["thesis_right"] == 0
    assert c3["vehicle_grade"] == "PROTECTED_DOWNSIDE"

    # Trade 4: Option close with ONLY contract price $1.20 on $500 stock -> must NOT misgrade as underlying crash
    t4 = jmod.log_decision(
        asset_class="equity", symbol="SPY", direction="bull", vehicle="long_option_90d",
        source="my_idea", thesis_tag="trend", conviction=1, thesis="SPY trend",
        entry_px=500.0, max_risk_usd=100.0, db_path=db,
    )
    c4 = jmod.close_decision(t4["id"], pnl_usd=-50.0, exit_px=1.20, db_path=db)
    assert c4["underlying_exit_px"] is None
    assert c4["vehicle_grade"] == "UNGRADED"

    sc = jmod.compute_scorecard(db_path=db)
    tv = sc["thesis_vs_vehicle"]
    assert tv["n_graded"] == 3
    assert tv["n_directional"] == 3
    assert tv["n_right"] == 2
    assert tv["thesis_hit_rate"] == pytest.approx(2.0 / 3.0)
    assert tv["capture_rate_when_right"] == pytest.approx(0.5)
    assert tv["vehicle_leak_count"] == 1
    assert tv["vehicle_leak_usd"] == pytest.approx(-120.0)
    assert "leaked" in tv["diagnostic"].lower()
    assert len(tv["by_thesis_type"]) == 4  # policy_macro, post_catalyst_drift, crypto_crowding, trend_pullback


# ── 5. HTTP API, Probability Labels, CLI & Web Demo JS Parity ───────────────


def test_decide_web_thesis_endpoints_and_probability_labels_and_cli(tmp_path: Path) -> None:
    hub = DecisionHub(
        equity_hub_loader=lambda: None,
        crypto_desk_loader=lambda: None,
        journal_db=str(tmp_path / "j.db"),
        ohlcv_db=str(tmp_path / "no_eq.db"),
    )
    app = DecisionWebApp(hub=hub)
    hdrs = {"Host": "127.0.0.1:8000"}

    # GET /decide/api/theses
    r_get = app.handle("GET", "/decide/api/theses?refresh=1", headers=hdrs)
    assert r_get is not None and r_get.status == 200
    data = json.loads(r_get.body.decode("utf-8"))
    assert "regime" in data and "theses" in data and "post_catalyst_drift" in data

    # POST /decide/api/thesis/plan requires write header
    r_forbid = app.handle("POST", "/decide/api/thesis/plan", headers=hdrs, body=b'{"prompt":"Fed delays cuts"}')
    assert r_forbid is not None and r_forbid.status == 403

    r_post = app.handle(
        "POST",
        "/decide/api/thesis/plan",
        headers={**hdrs, "X-Decision-Hub": "1"},
        body=json.dumps({"prompt": "Fed delays rate cuts after hot CPI"}).encode("utf-8"),
    )
    assert r_post is not None and r_post.status == 200
    planned = json.loads(r_post.body.decode("utf-8"))
    assert planned["card"]["theme"] in ("fed_rates", "inflation")
    assert planned["card"]["evidence_badge"] == "UNTESTED · PAPER ONLY"

    # Probability labels contract
    lbl_r = odds_label("cross_asset_regime_router")
    lbl_t = odds_label("catalyst_thesis_engine")
    assert lbl_r["status"] == "descriptive"
    assert lbl_t["status"] == "unchecked"

    # HTML hook sanity (dedicated Catalyst & Thesis tab + Scorecard two-layer grading)
    assert 'id="tab-thesis"' in DECIDE_HTML
    assert 'data-tab="thesis"' in DECIDE_HTML
    assert 'id="f-thesis-plan"' in DECIDE_HTML
    assert "Was the idea right, and was the trade right?" in DECIDE_HTML
    assert "underlying_exit_px" in DECIDE_HTML

    # CLI `opt thesis`
    from src.cli.main import cli

    runner = CliRunner()
    res = runner.invoke(cli, ["thesis", "--json", "US tariffs on China chips"])
    assert res.exit_code == 0, res.output
    cli_out = json.loads(res.output)
    assert cli_out["card"]["theme"] == "trade_tariffs"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_web_demo_engine_supports_thesis_planner_and_two_layer_grading(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    engine_path = Path(__file__).resolve().parents[1] / "scripts" / "web_demo_engine.js"
    chk = subprocess.run([node, "--check", str(engine_path)], capture_output=True, text=True)
    assert chk.returncode == 0, chk.stderr

    # Run a live Node smoke harness against the intercepted /decide/api/thesis/plan + journal close
    harness = f"""
const fs = require('fs');
const store = {{}};
global.location = {{ href: 'http://demo.local/decide.html', search: '', pathname: '/decide.html', origin: 'http://demo.local' }};
global.sessionStorage = {{ getItem: k => store[k] || null, setItem: (k, v) => {{ store[k] = String(v); }} }};
global.localStorage = {{ getItem: () => null, setItem: () => {{}} }};
global.document = {{ addEventListener: () => {{}} }};
const coreStub = {{
  snapshot_date: '2026-12-06',
  decide_theses: {{ regime: {{ posture: 'RISK_ON_QUIET', headline: 'Quiet' }}, theses: [] }},
  decide_journal: {{ open: [], closed: [], action_alerts: [], scorecard: {{}} }},
}};
const evalStub = {{ spots: {{ SMH: 250, BTC: 95000 }} }};
global.window = {{
  __DEMO_META: {{ page: 'decide' }},
  addEventListener: () => {{}},
  fetch: async (url) => {{
    if (String(url).includes('core.json')) return {{ ok: true, json: async () => coreStub }};
    if (String(url).includes('eval.json')) return {{ ok: true, json: async () => evalStub }};
    return {{ ok: true, json: async () => ({{}}) }};
  }},
}};
global.fetch = global.window.fetch;
eval(fs.readFileSync({json.dumps(str(engine_path))}, 'utf8'));
(async () => {{
  const r1 = await window.fetch('/decide/api/thesis/plan', {{ method: 'POST', body: JSON.stringify({{ prompt: 'US tariffs on China semiconductors' }}) }});
  const d1 = await r1.json();
  const rLog = await window.fetch('/decide/api/journal/log', {{ method: 'POST', body: JSON.stringify({{ symbol: 'NVDA', asset_class: 'equity', direction: 'bull', vehicle: 'long_option_90d', source: 'my_idea', thesis_tag: 'policy_macro', thesis_type: 'policy_macro', conviction: 2, thesis: 'Test', entry_px: 100, max_risk_usd: 150 }}) }});
  const logged = await rLog.json();
  await window.fetch('/decide/api/journal/close', {{ method: 'POST', body: JSON.stringify({{ id: logged.id, pnl_usd: -90, underlying_exit_px: 105, used_limit: true, honored_stop: true, honored_time: true }}) }});
  const rJ = await window.fetch('/decide/api/journal');
  const dj = await rJ.json();
  console.log(JSON.stringify({{ sym: d1.card.primary_symbol, dir: d1.card.direction, badge: d1.card.evidence_badge, tv: dj.scorecard.thesis_vs_vehicle }}));
}})();
"""
    js_file = tmp_path / "demo_thesis_check.js"
    js_file.write_text(harness, encoding="utf-8")
    out = subprocess.run([node, str(js_file)], capture_output=True, text=True, encoding="utf-8", check=True)
    res = json.loads(out.stdout)
    assert res["sym"] == "SMH"
    assert res["dir"] == "bear"
    assert res["badge"] == "UNTESTED · PAPER ONLY"
    assert res["tv"]["vehicle_leak_count"] == 1
    assert res["tv"]["thesis_hit_rate"] == 1.0


# ── 6. Phase 2: Ripple Graph, Federal Register Policy, Forced Flows, Unlocks, If-Then, Health Alerts & Auditor ──


def test_second_order_ripple_graph_ranks_cheap_unpriced_expression_first(tmp_path: Path) -> None:
    from src.decision_hub.ripple_graph import rank_unpriced_ripples

    rng = np.random.default_rng(99)
    # GLD: calm +1% 5d, low IV/RV (0.85x) -> CHEAP VOL / UNPRICED
    gld = (240.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.008, 60)))).tolist()
    # XLP: extended +11% 5d, rich IV/RV (1.60x) + inverted slope -> expensive/chased
    xlp_base = (80.0 * np.exp(np.cumsum(rng.normal(0.0003, 0.007, 55)))).tolist()
    xlp = xlp_base + [xlp_base[-1] * (1.022 ** i) for i in range(1, 6)]
    ohlcv_db = _make_synth_ohlcv_db(tmp_path / "eq.db", {"GLD": gld, "XLP": xlp})
    vol_db = _make_vol_db(
        tmp_path / "vol.db",
        [
            ("2026-12-06", "GLD", gld[-1], 0.10, 0.11, 0.91),
            ("2026-12-06", "XLP", xlp[-1], 0.32, 0.25, 1.28),
        ],
    )
    rips = rank_unpriced_ripples(
        theme="trade_tariffs",
        primary_symbol="FXI",
        primary_direction="bear",
        ohlcv_db=ohlcv_db,
        vol_db=vol_db,
        crypto_market_db=str(tmp_path / "none.db"),
    )
    assert len(rips) >= 2
    assert rips[0]["symbol"] == "GLD"
    assert rips[0]["direction"] == "bull"
    assert rips[0]["unpriced_label"] == "CHEAP VOL / UNPRICED"
    assert rips[0]["score"] > rips[1]["score"]


def test_federal_register_policy_feed_parses_deadlines_and_spans_horizon(tmp_path: Path) -> None:
    from src.alpha.policy_feed import parse_federal_register_documents, refresh_policy_feed

    raw_payload = {
        "results": [
            {
                "document_number": "2026-28901",
                "title": "Export Control Updates for Advanced Semiconductors and AI Compute to China",
                "type": "Rule",
                "abstract": "Commerce BIS revises semiconductor tariff and export licensing requirements.",
                "publication_date": "2026-12-05",
                "effective_on": "2027-01-12",
                "comments_close_on": None,
                "html_url": "https://www.federalregister.gov/d/2026-28901",
                "agencies": [{"name": "Bureau of Industry and Security"}],
            },
            {
                "document_number": "2026-28902",
                "title": "Routine Migratory Bird Permit Renewal",
                "type": "Notice",
                "abstract": "Standard wildlife administrative notice.",
                "publication_date": "2026-12-05",
                "agencies": [{"name": "Fish and Wildlife Service"}],
            },
        ]
    }
    docs = parse_federal_register_documents(raw_payload, today=dt.date(2026, 12, 7))
    assert len(docs) == 1
    assert docs[0].document_number == "2026-28901"
    assert docs[0].theme == "trade_tariffs"
    assert docs[0].days_to_milestone == 36
    assert "Effective 2027-01-12" in docs[0].milestone_label

    cache_p = tmp_path / "policy_feed.json"
    snap = refresh_policy_feed(
        cache_path=str(cache_p),
        fetcher=lambda _url: json.dumps(raw_payload),
        today=dt.date(2026, 12, 7),
    )
    assert len(snap.documents) == 1

    # Verify build_catalyst_theses picks it up and spans horizon past the 36d effective date (>= 50d)
    bundle = build_catalyst_theses(
        ohlcv_db=str(tmp_path / "no_eq.db"),
        crypto_market_db=str(tmp_path / "no_cr.db"),
        plumbing_path=str(tmp_path / "no_plumb.json"),
        vol_db=str(tmp_path / "no_vol.db"),
        rates_path=str(tmp_path / "no_r.json"),
        fred_path=str(tmp_path / "no_f.json"),
        news_db=str(tmp_path / "no_n.db"),
        edgar_cache=str(tmp_path / "no_ed.json"),
        edgar_db=str(tmp_path / "no_ed.db"),
        finra_db=str(tmp_path / "no_fin.db"),
        occ_db=str(tmp_path / "no_occ.db"),
        unlock_dir=str(tmp_path / "no_ul"),
        policy_cache=str(cache_p),
        thesis_log_db=str(tmp_path / "tl.db"),
        today=dt.date(2026, 12, 7),
    )
    fed_card = next((c for c in bundle["theses"] if c["trigger_type"] == "FEDERAL_REGISTER_POLICY"), None)
    assert fed_card is not None
    assert fed_card["horizon_days"] >= 50
    assert fed_card["if_then_playbook"] is not None
    assert len(fed_card["if_then_playbook"]["branches"]) == 3


def test_forced_flow_convergence_and_crypto_cliff_unlocks(tmp_path: Path) -> None:
    import zipfile
    from src.decision_hub.forced_flows import scan_crypto_unlock_catalysts, scan_equity_forced_flows

    # Build tiny EDGAR + OCC + FINRA DBs with multi-source convergence on NVDA
    ed_db = tmp_path / "edgar.db"
    con = sqlite3.connect(str(ed_db))
    con.execute("CREATE TABLE edgar_events (event_id TEXT, event_type TEXT, ticker TEXT, entity_name TEXT, filed_date TEXT, summary TEXT, metric_value REAL, source TEXT, fetched_at TEXT)")
    con.execute("INSERT INTO edgar_events VALUES ('e1','ACTIVIST_13D','NVDA','Fund X','2026-12-03','13D Activist Stake 6.2%',6.2,'EDGAR','2026-12-06')")
    con.commit()
    con.close()

    from src.occ_archive import ensure_occ_db
    occ_db = tmp_path / "occ.db"
    ensure_occ_db(str(occ_db))
    con = sqlite3.connect(str(occ_db))
    con.execute("INSERT INTO occ_daily_oi VALUES ('2026-12-05','NVDA',40000,10000,50000,20000,50000,70000,'occ','2026-12-05')")
    con.execute("INSERT INTO occ_daily_oi VALUES ('2026-12-06','NVDA',95000,15000,110000,22000,110000,132000,'occ','2026-12-06')")
    con.commit()
    con.close()

    flows = scan_equity_forced_flows(
        edgar_db=str(ed_db),
        finra_db=str(tmp_path / "no_fin.db"),
        occ_db=str(occ_db),
        ohlcv_db=str(tmp_path / "no_eq.db"),
        vol_db=str(tmp_path / "no_vol.db"),
        today=dt.date(2026, 12, 7),
    )
    assert flows and flows[0]["symbol"] == "NVDA"
    assert flows[0]["convergence_count"] == 2
    assert flows[0]["direction"] == "bull"

    # Build tiny DefiLlama unlock zip with 1 upcoming overhang (APT +4d) and 1 post-unlock relief (SUI -2d)
    u_dir = tmp_path / "unlocks"
    u_dir.mkdir()
    zpath = u_dir / "defillama_20261207.zip"
    ts_future = int(dt.datetime(2026, 12, 11, tzinfo=dt.timezone.utc).timestamp())
    ts_past = int(dt.datetime(2026, 12, 5, tzinfo=dt.timezone.utc).timestamp())
    with zipfile.ZipFile(zpath, "w") as zf:
        zf.writestr("aptos.json", json.dumps({"metadata": {"events": [{"unlockType": "cliff", "timestamp": ts_future, "noOfTokens": [4_500_000], "category": "foundation"}]}}))
        zf.writestr("sui-foundation.json", json.dumps({"metadata": {"events": [{"unlockType": "cliff", "timestamp": ts_past, "noOfTokens": [12_000_000], "category": "investors"}]}}))

    unlocks = scan_crypto_unlock_catalysts(
        unlock_dir=str(u_dir),
        crypto_market_db=str(tmp_path / "no_cr.db"),
        today=dt.date(2026, 12, 7),
    )
    by_c = {u["coin"]: u for u in unlocks}
    assert by_c["APT"]["phase"] == "PRE_UNLOCK_OVERHANG"
    assert by_c["APT"]["days_away"] == 4
    assert by_c["SUI"]["phase"] == "POST_UNLOCK_RELIEF"
    assert by_c["SUI"]["days_away"] == -2


def test_thesis_health_invalidation_alerts_and_notification_routing() -> None:
    from types import SimpleNamespace
    from src.notifications import detect_action_events

    open_rows = [
        {
            "id": 10, "asset_class": "equity", "symbol": "SMH", "direction": "bull",
            "vehicle": "long_option_90d", "entry_px": 250.0, "stop_px": 230.0, "target_px": 290.0,
            "max_risk_usd": 150.0, "exit_date": "2026-12-10",
            "regime_at_entry": "RISK_ON_QUIET", "thesis_type": "policy_macro",
            "catalyst_trigger": "POLICY_ODDS_SHOCK: tariff pause", "thesis": "Tariff easing helps SMH",
            "odds_market_vs_model": 1.50,
        },
        {
            "id": 11, "asset_class": "crypto", "symbol": "BTC", "direction": "bull",
            "vehicle": "spot_1x", "entry_px": 90000.0, "stop_px": 85000.0, "target_px": 105000.0,
            "max_risk_usd": 100.0, "exit_date": "2026-12-25",
            "regime_at_entry": "RISK_ON_QUIET", "thesis_type": "crypto_crowding",
            "catalyst_trigger": "", "thesis": "BTC trend long",
        },
    ]
    _, alerts = jmod.mark_open_decisions(
        open_rows,
        equity_marks={"SMH": (252.0, "2026-12-07")},
        crypto_marks={"BTC": (98000.0, "2026-12-07", "crypto_live")},
        current_regime_posture="EVENT_SHOCK_BACKWARDATION",
        policy_markets=[{"question": "Will US impose China chip tariffs?", "theme": "trade_tariffs", "shift_24h_pts": 15.0}],
        crypto_funding_by_coin={"BTC": 45.0},
        symbol_iv_ratio_by_ticker={"SMH": 0.95},
        today=dt.date(2026, 12, 7),
    )
    codes = {a["code"] for a in alerts}
    assert "REGIME_FLIP" in codes
    assert "CATALYST_ODDS_REVERSED" in codes
    assert "OPTION_21DTE_ROLL" in codes
    assert "VOL_CRUSH_CHECK" in codes
    assert "CROWDING_TAKE_PROFIT" in codes

    # Verify notifications.py automatically surfaces these CRITICAL/WARN Thesis Health alerts
    stub_snap = SimpleNamespace(opportunities=[], regime="NEUTRAL", macro_event="", macro_risk_active=False, vix_level=18.0)
    evts = detect_action_events(stub_snap, {}, {}, journal_alerts=alerts, cloud_mode=False)  # type: ignore[arg-type]
    evt_keys = " ".join(e.key for e in evts)
    assert "REGIME_FLIP" in evt_keys
    assert "CROWDING_TAKE_PROFIT" in evt_keys


def test_self_grading_thesis_forward_log_auditor(tmp_path: Path) -> None:
    from src.decision_hub.thesis_engine import grade_thesis_forward_log

    # Build OHLCV where SPY rose from 500 -> 525 between 2026-11-02 and 2026-11-23
    closes = [500.0 + i * 1.25 for i in range(30)]
    ohlcv_db = _make_synth_ohlcv_db(tmp_path / "eq.db", {"SPY": closes}, start_date=dt.date(2026, 11, 2))
    log_db = str(tmp_path / "thesis_log.db")

    # 1 matured winning bull thesis (logged 2026-11-02, 14d horizon -> matures 2026-11-16)
    record_thesis_forward(
        [{
            "thesis_id": "t_win", "trigger_type": "POLICY_ODDS_SHOCK", "thesis_type": "policy_macro",
            "asset_class": "equity", "primary_symbol": "SPY", "direction": "bull",
            "ref_px": 500.0, "horizon_days": 14, "title": "Dovish cut",
            "priced_in_check": {"market_vs_model": 1.0, "vol_stance": "FAIR_PRICED"},
            "course_of_action": {"suggested_stop_pct": 0.05},
        }],
        regime_posture="RISK_ON_QUIET",
        db_path=log_db,
        now_utc=dt.datetime(2026, 11, 2, 15, 0, tzinfo=dt.timezone.utc),
    )
    # 1 pending unmatured thesis (logged 2026-12-06, 21d horizon -> matures 2026-12-27)
    record_thesis_forward(
        [{
            "thesis_id": "t_pend", "trigger_type": "POST_CATALYST_DRIFT", "thesis_type": "post_catalyst_drift",
            "asset_class": "equity", "primary_symbol": "SPY", "direction": "bull",
            "ref_px": 530.0, "horizon_days": 21, "title": "Pending drift",
            "priced_in_check": {"market_vs_model": 1.0, "vol_stance": "FAIR_PRICED"},
            "course_of_action": {"suggested_stop_pct": 0.05},
        }],
        regime_posture="RISK_ON_QUIET",
        db_path=log_db,
        now_utc=dt.datetime(2026, 12, 6, 15, 0, tzinfo=dt.timezone.utc),
    )

    aud = grade_thesis_forward_log(db_path=log_db, ohlcv_db=ohlcv_db, today=dt.date(2026, 12, 7))
    assert aud["total_logged"] == 2
    assert aud["matured_count"] == 1
    assert aud["graded_count"] == 1
    assert aud["pending_count"] == 1
    assert aud["earliest_maturity_date"] == "2026-12-27"
    assert aud["overall_hit_rate"] == 1.0
    assert aud["overall_avg_ret_pct"] > 0.0
    assert aud["by_trigger"][0]["key"] == "POLICY_ODDS_SHOCK"

