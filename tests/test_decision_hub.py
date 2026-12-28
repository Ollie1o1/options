"""Comprehensive invariant, journal, finder, and API security tests for `src.decision_hub`."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pytest

from src.crypto_desk.live import CryptoDesk
from src.crypto_desk.payload import clean
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.trade_lab import simulate_trade_lab
from src.decision_hub import journal as jmod
from src.decision_hub.analogues import find_historical_analogues
from src.decision_hub.engine import DecisionHub
from src.decision_hub.finder import build_opportunity_finder
from src.decision_hub.gate import evaluate_prebuy_gate
from src.decision_hub.scenarios import build_crypto_scenario_matrix, build_equity_scenario_matrix
from src.decision_hub.web import DecisionWebApp, is_decide_path
from src.profile import UserProfile
from src.topdown.best_action import ActionCard, BestActionBundle
from src.topdown.hub import DiscoveryHub
from src.topdown.lenses import Lens, LensContext, LensResult, LensRow
from src.topdown.macro import MacroSnapshot
from src.topdown.sectors import SectorBoard
from tests.crypto_desk.test_live import NOW_MS, TODAY, env  # noqa: F401
from tests.crypto_desk.test_scanners import _make_btc_bull_candles, _make_daily_candles, _make_deep_book, _make_perp

HOST = {"Host": "127.0.0.1:8000"}
WRITE = {**HOST, "X-Decision-Hub": "1"}


def _synth_equity_series(n: int = 240, start: float = 100.0, seed: int = 7) -> Tuple[List[str], np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0005, 0.012, size=n - 1)
    closes = np.empty(n, dtype=float)
    closes[0] = start
    for i, r in enumerate(rets, start=1):
        closes[i] = closes[i - 1] * math.exp(float(r))
    d0 = dt.date(2025, 1, 2)
    dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
    vols = np.full(n, 1_000_000.0)
    return dates, closes, vols


# ── 1. Historical Analogues ───────────────────────────────────────────────


def test_analogues_non_overlapping_and_conservative_stop() -> None:
    dates, closes, _ = _synth_equity_series(260, seed=13)
    res = find_historical_analogues(
        closes, dates=dates, horizon_bars=10, direction="bull",
        stop_dist_frac=0.04, target_dist_frac=0.08, n_analogues=8, ann_days=252.0,
    )
    assert res["available"] is True and res["n_found"] == 8
    date_to_idx = {d: i for i, d in enumerate(dates)}
    idxs = sorted(date_to_idx[a["date"]] for a in res["analogues"])
    # Strictly non-overlapping spacing >= max(horizon_bars=10, 7) and never inside incomplete tail
    assert all(b - a >= 10 for a, b in zip(idxs, idxs[1:]))
    assert idxs[-1] <= len(closes) - 1 - 10
    assert 0.0 <= res["summary"]["favorable_hit_rate"] <= 1.0

    # Same-bar conservative stop-beats-target check with explicit intraday highs/lows
    n = 100
    d0 = dt.date(2025, 1, 1)
    ds = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
    c_flat = np.full(n, 100.0)
    c_flat[::3] = 100.5
    hi = c_flat * 1.12
    lo = c_flat * 0.90
    res_hl = find_historical_analogues(
        c_flat, dates=ds, highs=hi, lows=lo, horizon_bars=5, direction="bull",
        stop_dist_frac=0.05, target_dist_frac=0.08, n_analogues=5,
    )
    assert res_hl["available"] is True and res_hl["intraday_extremes_used"] is True
    assert res_hl["summary"]["stop_wick_rate"] == pytest.approx(1.0)
    assert res_hl["summary"]["target_first_rate"] == pytest.approx(0.0)

    # Short history cleanly returns unavailable
    assert find_historical_analogues([100.0] * 10, dates=ds[:10], horizon_bars=5)["available"] is False


# ── 2. 5x3 Scenario Matrix (Equities + Crypto) ────────────────────────────


def test_equity_scenario_matrix_tfsa_fencing_and_bs_monotonicity() -> None:
    mat_tfsa = build_equity_scenario_matrix(
        symbol="SPY", direction="bull", spot_px=550.0, sigma_annual=0.20,
        horizon_days=21.0, risk_budget_usd=300.0, max_capital_usd=6_000.0,
        stop_dist_frac=0.05, account_type="tfsa",
    )
    by_id = {v["id"]: v for v in mat_tfsa["vehicles"]}
    assert by_id["debit_vertical"]["tfsa_blocked"] is True
    assert by_id["shares"]["tfsa_blocked"] is False
    assert by_id["long_option_90d"]["tfsa_blocked"] is False

    # Bullish option PnL strictly increases across -2σ -> +2σ at exit, and chop bleeds across time
    opt_grid = by_id["long_option_90d"]["grid"]
    assert opt_grid[-1][0] < opt_grid[-1][1] < opt_grid[-1][2] < opt_grid[-1][3] < opt_grid[-1][4]
    assert opt_grid[0][2] > opt_grid[1][2] > opt_grid[2][2]  # theta bleed in flat chop
    # Shares have zero theta bleed in chop
    sh_grid = by_id["shares"]["grid"]
    assert sh_grid[0][2] == pytest.approx(sh_grid[2][2])

    # Bearish TFSA blocks shorting shares and debit vertical spreads, leaving long put
    bear_tfsa = build_equity_scenario_matrix(
        symbol="SPY", direction="bear", spot_px=550.0, sigma_annual=0.20, account_type="tfsa",
    )
    bear_by = {v["id"]: v for v in bear_tfsa["vehicles"]}
    assert bear_by["shares"]["tfsa_blocked"] is True
    assert bear_by["debit_vertical"]["tfsa_blocked"] is True
    assert bear_by["long_option_90d"]["available"] is True

    # Taxable unlocks spreads
    tax = build_equity_scenario_matrix(
        symbol="SPY", direction="bull", spot_px=550.0, sigma_annual=0.20, account_type="taxable",
    )
    assert next(v for v in tax["vehicles"] if v["id"] == "debit_vertical")["available"] is True


def test_crypto_scenario_matrix_funding_accrual_and_isolated_floor() -> None:
    eth_df = _make_daily_candles(100, 3_000.0, 0.001, end_ms=TODAY, seed=5)
    btc_df = _make_btc_bull_candles(end_ms=TODAY)
    mark = float(eth_df["close"].iloc[-1])
    # High positive funding (+40% APR): longs pay over time, shorts earn over time
    asset = dataclasses.replace(_make_perp("ETH", mark, max_leverage=25), funding_hourly=0.40 / 8760.0)
    prof = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    book = _make_deep_book("ETH", mark)

    sim_l = simulate_trade_lab(
        asset=asset, profile=prof, side="long", compare_both=False,
        stop_pct=0.05, target_r=2.0, hold_hours=120.0, daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS, book=book,
    )
    mat_l = build_crypto_scenario_matrix(sim_result=sim_l)
    perp_l = next(v for v in mat_l["vehicles"] if v["id"] == "hl_perp")
    assert perp_l["grid"][0][2] > perp_l["grid"][2][2]  # long bleeds funding in chop
    assert perp_l["grid"][-1][0] >= -(sim_l["primary"]["plan"]["margin_usd"] + 50.0)

    sim_s = simulate_trade_lab(
        asset=asset, profile=prof, side="short", compare_both=False,
        stop_pct=0.05, target_r=2.0, hold_hours=120.0, daily=eth_df, btc_daily=btc_df, asof_ms=NOW_MS, book=book,
    )
    mat_s = build_crypto_scenario_matrix(sim_result=sim_s)
    perp_s = next(v for v in mat_s["vehicles"] if v["id"] == "hl_perp")
    assert perp_s["grid"][2][2] > perp_s["grid"][0][2]  # short earns funding in chop!


# ── 3. Pre-Buy Survival Gate ──────────────────────────────────────────────


def test_prebuy_gate_verdicts_and_vehicle_switch() -> None:
    v_clean = {"id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False,
               "cost_drag_pct": 4.0, "cost_usd": 5.0, "right_1sd_usd": 200.0, "max_loss_usd": 100.0}
    v_tfsa = {"id": "debit_vertical", "name": "Spread", "available": False, "tfsa_blocked": True,
              "tfsa_note": "TFSA blocked", "cost_drag_pct": 10.0, "cost_usd": 20.0, "right_1sd_usd": 200.0, "max_loss_usd": 100.0}

    from src.decision_hub.evidence import check_idea

    tested = check_idea("core_sleeve", asset_class="equity", symbol="SPY", direction="bull", vehicle_id="shares")
    ok_g = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=550.0, stop_px=522.5, target_px=605.0,
        horizon_days=21.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_clean, all_vehicles=[v_clean],
        spread_or_slip_bps=5.0, execution_window_note="Optimal", asof_date=dt.date(2026, 12, 1), evidence=tested,
    )
    assert ok_g["verdict"] == "PROCEED" and ok_g["pass_count"] == 4
    assert ok_g["walk_away_plan"]["exit_date"] == "2026-12-22"

    wait_g = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=550.0, stop_px=522.5, target_px=605.0,
        horizon_days=21.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_clean, all_vehicles=[v_clean],
        spread_or_slip_bps=5.0, execution_window_note="09:45 wide", execution_window_bad=True, evidence=tested,
    )
    assert wait_g["verdict"] == "WAIT"

    sw_g = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=550.0, stop_px=522.5, target_px=605.0,
        horizon_days=21.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_tfsa, all_vehicles=[v_clean, v_tfsa],
        spread_or_slip_bps=5.0, execution_window_note="Optimal",
    )
    assert sw_g["verdict"] == "RESIZE_OR_SWITCH" and sw_g["suggested_vehicle_id"] == "shares"


# ── 4. 3-Tier Opportunity Finder ──────────────────────────────────────────


def test_opportunity_finder_tiers_and_avoid_disqualification() -> None:
    l1 = Lens("pullback", "Pullbacks", "?", "PROMISING", "ev", "doc", "sort")
    l2 = Lens("skew", "Opt Skew", "?", "WATCHLIST", "ev", "doc", "sort")
    l_avoid = Lens("earnings_avoid", "Earnings", "?", "AVOID", "ev", "doc", "sort")
    hub = DiscoveryHub(
        built_at="2026-12-01T15:00Z",
        macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of="2026-12-01", rows=[]),
        lenses=[
            LensResult(l1, [LensRow("AAPL", "XLK", "pullback"), LensRow("NVDA", "XLK", "pullback")]),
            LensResult(l2, [LensRow("AAPL", "XLK", "skew"), LensRow("NVDA", "XLK", "skew")]),
            LensResult(l_avoid, [LensRow("NVDA", "XLK", "Earnings in 2 days")]),
        ],
        ctx=LensContext(ohlcv={}, board=SectorBoard(as_of="2026-12-01", rows=[]), snapshot=None),
        ohlcv={},
    )
    best = BestActionBundle(
        as_of="2026-12-01",
        execution_window="OPEN_WIDE",
        execution_note="09:45 ET wide spreads",
        actions=[
            ActionCard("TFSA_CORE", "TFSA", "PROVEN", "Hold XLK/XLI/XLV", "100%", "Validated rotation", tickers=("XLK",)),
            ActionCard("TAXABLE_OPTIONS", "TAXABLE_ONLY", "PROMISING", "SPY 90d bull put", "O1", "Limit k<=0.35", tickers=("SPY",)),
        ],
    )
    out = build_opportunity_finder(equity_hub=hub, equity_best=best, asset_filter="equity")
    # PROVEN core stays in Tier 1; SPY O1 moves to Tier 3 because execution window is OPEN_WIDE
    assert any(r["symbol"] == "XLK" for r in out["tier1_proven"])
    assert any(r["symbol"] == "SPY" and r["badge"] == "WAIT FOR WINDOW" for r in out["tier3_on_deck"])
    # AAPL has 2 positive lenses and 0 AVOID -> Tier 2; NVDA has AVOID -> Tier 3 EVENT HOLD (NOT Tier 2!)
    assert any(r["symbol"] == "AAPL" for r in out["tier2_confluence"])
    assert not any(r["symbol"] == "NVDA" for r in out["tier2_confluence"])
    assert any(r["symbol"] == "NVDA" and r["badge"] == "EVENT HOLD" for r in out["tier3_on_deck"])


# ── 5. Decision & Process Calibration Journal ─────────────────────────────


def test_journal_process_score_brier_calibration_and_breakdowns(tmp_path: Path) -> None:
    db = str(tmp_path / "journal.db")
    jmod.init_journal(db)

    # Disciplined losing trade: 4/4 gate + limit + honored stop & time -> 100% Process Score!
    e1 = jmod.log_decision(
        asset_class="equity", symbol="AAPL", direction="bull", vehicle="shares", source="tier2_confluence",
        thesis_tag="pullback", conviction=3, thesis="Uptrend pullback to 20d EMA.",
        entry_px=200.0, stop_px=190.0, max_risk_usd=100.0, gate_verdict="PROCEED", gate_pass_count=4,
        user_win_prob=0.60, market_win_prob=0.50, db_path=db,
    )
    c1 = jmod.close_decision(
        e1["id"], pnl_usd=-100.0, exit_px=190.0, used_limit=True, honored_stop=True, honored_time=True,
        chased_fomo=False, lesson="Stop worked as planned.", db_path=db,
    )
    assert c1["process_score_pct"] == pytest.approx(100.0)
    assert c1["r_multiple"] == pytest.approx(-1.0)

    # Undisciplined FOMO winner: 1/4 gate + chased + no limit -> low Process Score despite profit!
    e2 = jmod.log_decision(
        asset_class="crypto", symbol="BTC", direction="bull", vehicle="hl_perp", source="my_idea",
        thesis_tag="trend", conviction=1, thesis="Chased breakout candle.",
        entry_px=60_000.0, max_risk_usd=100.0, gate_verdict="WAIT", gate_pass_count=1,
        user_win_prob=0.70, market_win_prob=0.50, db_path=db,
    )
    c2 = jmod.close_decision(
        e2["id"], pnl_usd=180.0, exit_px=63_000.0, used_limit=False, honored_stop=True, honored_time=True,
        chased_fomo=True, db_path=db,
    )
    assert c2["process_score_pct"] < 50.0

    # Add 13 more calibrated trades to cross CALIBRATION_MIN_N = 15
    for i in range(13):
        win = i % 3 != 0
        e = jmod.log_decision(
            asset_class="equity", symbol="SPY", direction="bull", vehicle="shares", source="tier1_proven",
            thesis_tag="trend", conviction=3 if win else 1, thesis=f"Test trade {i}",
            entry_px=500.0, max_risk_usd=100.0, gate_pass_count=4,
            user_win_prob=0.80 if win else 0.25, market_win_prob=0.50, db_path=db,
        )
        jmod.close_decision(e["id"], pnl_usd=150.0 if win else -90.0, db_path=db)

    sc = jmod.compute_scorecard(db)
    assert sc["closed_count"] == 15 and sc["open_count"] == 0
    assert sc["process"]["disciplined_losses"] >= 1
    assert sc["calibration"]["ready"] is True
    assert sc["calibration"]["user_brier"] < sc["calibration"]["market_brier"]
    assert len(sc["by_source"]) == 3 and len(sc["by_conviction"]) >= 2


# ── 6. Unified Web API & Security Boundary ────────────────────────────────


def test_decision_web_app_security_and_cross_asset_roundtrip(env: Dict[str, Any], tmp_path: Path) -> None:  # noqa: F811
    dates, closes, vols = _synth_equity_series(220, start=500.0, seed=21)
    eq_hub = DiscoveryHub(
        built_at="2026-12-01T15:00Z",
        macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of="2026-12-01", rows=[]),
        lenses=[],
        ctx=LensContext(ohlcv={"SPY": (dates, closes, vols)}, board=SectorBoard(as_of="2026-12-01", rows=[]), snapshot=None),
        ohlcv={"SPY": (dates, closes, vols)},
    )
    desk: CryptoDesk = env["desk"]
    desk.refresh(force=True)
    shadow_before = desk.last.shadow["total"] if desk.last else 0

    dh = DecisionHub(
        equity_hub_loader=lambda: eq_hub,
        equity_best_loader=lambda _h: BestActionBundle(as_of="2026-12-01", execution_window="OPTIMAL_OPRA_WINDOW", execution_note="Tight spreads"),
        crypto_desk_loader=lambda: desk,
        profile_loader=lambda: UserProfile(account_type="tfsa", tfsa_usd=10_000.0),
        exec_window_fn=lambda: {"window": "OPTIMAL_OPRA_WINDOW", "flag": None, "note": "Tight spreads"},
        journal_db=str(tmp_path / "dec.db"),
        clock=lambda: NOW_MS / 1000.0,
    )
    app = DecisionWebApp(dh)

    # Path & security boundary
    assert is_decide_path("/decide") and is_decide_path("/decide/api/finder?asset=all") and not is_decide_path("/desk")
    assert app.handle("GET", "/desk", headers=HOST) is None
    assert app.handle("GET", "/decide/api/finder", headers={"Host": "evil.example"}).status == 403  # type: ignore[union-attr]
    assert app.handle("POST", "/decide/api/evaluate", headers=HOST, body=b"{}").status == 403  # type: ignore[union-attr]
    assert app.handle("PUT", "/decide/api/evaluate", headers=WRITE, body=b"{}").status == 405  # type: ignore[union-attr]
    assert app.handle("POST", "/decide/api/evaluate", headers=WRITE, body=b"x" * 70_000).status == 413  # type: ignore[union-attr]

    page = app.handle("GET", "/decide", headers=HOST)
    assert page is not None and page.status == 200
    assert "default-src 'none'" in page.headers["Content-Security-Policy"]

    # Finder
    f_res = app.handle("GET", "/decide/api/finder?asset=all", headers=HOST)
    assert f_res is not None and f_res.status == 200
    f_data = json.loads(f_res.body.decode())
    assert f_data["sources"]["equity_available"] is True and f_data["sources"]["crypto_available"] is True

    # Evaluate Equity (SPY)
    r_eq = app.handle("POST", "/decide/api/evaluate", headers=WRITE, body=json.dumps({
        "symbol": "SPY", "asset_class": "equity", "direction": "bull", "horizon_days": 21, "risk_usd": 150,
    }).encode())
    assert r_eq is not None and r_eq.status == 200
    d_eq = json.loads(r_eq.body.decode())
    assert d_eq["asset_class"] == "equity" and d_eq["gate"]["verdict"] in ("PROCEED", "WAIT", "RESIZE_OR_SWITCH", "PASS", "PAPER_ONLY")
    assert len(d_eq["scenarios"]["vehicles"]) == 3 and d_eq["analogues"]["available"] is True

    # Evaluate Crypto (ETH)
    r_cr = app.handle("POST", "/decide/api/evaluate", headers=WRITE, body=json.dumps({
        "symbol": "ETH", "asset_class": "crypto", "direction": "bull", "horizon_days": 5, "risk_usd": 100,
    }).encode())
    assert r_cr is not None and r_cr.status == 200
    d_cr = json.loads(r_cr.body.decode())
    assert d_cr["asset_class"] == "crypto" and d_cr["crypto_summary"]["mc_zero_drift"]["available"] is True
    assert "NaN" not in json.dumps(d_cr) and "Infinity" not in json.dumps(d_cr)

    # Journal log -> close roundtrip
    r_log = app.handle("POST", "/decide/api/journal/log", headers=WRITE, body=json.dumps({
        "asset_class": "equity", "symbol": "SPY", "direction": "bull", "vehicle": "shares",
        "source": "my_idea", "thesis_tag": "trend", "conviction": 2, "thesis": "Clean sector trend.",
        "entry_px": d_eq["spot_px"], "max_risk_usd": 150.0, "gate_verdict": d_eq["gate"]["verdict"],
        "gate_pass_count": d_eq["gate"]["pass_count"], "user_win_prob": 0.55,
    }).encode())
    assert r_log is not None and r_log.status == 200
    jid = json.loads(r_log.body.decode())["id"]

    r_cl = app.handle("POST", "/decide/api/journal/close", headers=WRITE, body=json.dumps({
        "id": jid, "pnl_usd": 120.0, "used_limit": True, "honored_stop": True, "honored_time": True,
    }).encode())
    assert r_cl is not None and r_cl.status == 200
    j_out = json.loads(r_cl.body.decode())
    assert j_out["scorecard"]["closed_count"] == 1 and j_out["row"]["process_score_pct"] >= 60.0

    # Strictly ring-fenced: crypto forward shadow book completely untouched!
    assert (desk.last.shadow["total"] if desk.last else 0) == shadow_before


def test_decide_page_is_self_contained_xss_safe_valid_js_and_linked_from_desks(tmp_path: Path) -> None:
    import re
    import shutil
    import subprocess

    from src.crypto_desk.web_page import CRYPTO_HTML
    from src.decision_hub.web_page import DECIDE_HTML
    from src.web_terminal import TERMINAL_HTML

    assert not re.findall(r"""(?:src|href)=["']https?://""", DECIDE_HTML)
    for tab in ("finder", "evaluate", "scorecard"):
        assert f'id="tab-{tab}"' in DECIDE_HTML
    assert 'href="/desk#tab=' in DECIDE_HTML and 'href="/crypto#tab=' in DECIDE_HTML
    assert 'href="/decide#tab=' in TERMINAL_HTML and 'href="/decide#tab=' in CRYPTO_HTML

    script = DECIDE_HTML.split("<script>", 1)[1].split("</script>", 1)[0]
    raw = re.findall(r"\$\{(?:it|d|r|c|f|v|x|g|a|h)\.(?:headline|why|thesis|lesson|detail|text|symbol|note|summary)\}", script)
    assert raw == []

    node = shutil.which("node")
    if node is not None:
        js = tmp_path / "decide.js"
        js.write_text(script, encoding="utf-8")
        res = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
        assert res.returncode == 0, res.stderr


# ── 7. Real Option Chains, Broker Fees, Intraday OHLC & Walk-Away Ladder ──


def _create_chain_archive(path: Path, *, snap_date: str = "2026-12-01", spot: float = 550.0) -> str:
    import sqlite3

    from src.chain_archive import ensure_db

    db = str(path)
    ensure_db(db)
    con = sqlite3.connect(db)
    try:
        rows = [
            # ~90 DTE listed calls around 550 spot
            ("SPY", snap_date, "SPY270305C00550000", "call", 550.0, "2027-03-05", 22.80, 23.20, 50, 50, 0.19, 0.54, 0.01, -0.11, 0.90, 0.40, 4200, 600, "2026-12-01", spot, f"{snap_date}T19:00:00Z", "cboe"),
            ("SPY", snap_date, "SPY270305C00595000", "call", 595.0, "2027-03-05", 5.80, 6.00, 40, 40, 0.17, 0.22, 0.01, -0.07, 0.60, 0.20, 2100, 300, "2026-12-01", spot, f"{snap_date}T19:00:00Z", "cboe"),
            # ~45 DTE listed calls for debit vertical
            ("SPY", snap_date, "SPY270115C00550000", "call", 550.0, "2027-01-15", 14.90, 15.10, 60, 60, 0.18, 0.53, 0.02, -0.14, 0.65, 0.25, 5100, 900, "2026-12-01", spot, f"{snap_date}T19:00:00Z", "cboe"),
            ("SPY", snap_date, "SPY270115C00585000", "call", 585.0, "2027-01-15", 2.90, 3.10, 45, 45, 0.16, 0.18, 0.01, -0.08, 0.40, 0.10, 3200, 400, "2026-12-01", spot, f"{snap_date}T19:00:00Z", "cboe"),
        ]
        con.executemany(
            """INSERT INTO chain_snapshots (
                symbol, snap_date, contract, type, strike, expiration, bid, ask, bid_size, ask_size,
                iv, delta, gamma, theta, vega, rho, open_interest, volume, last_trade_time, spot, snapshot_ts, source
            ) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            rows,
        )
        con.commit()
    finally:
        con.close()
    return db


def test_real_option_chains_broker_profile_and_walk_away_ladder(tmp_path: Path) -> None:
    from src.decision_hub.chain_loader import load_equity_option_quotes, option_commission_per_contract

    chain_db = _create_chain_archive(tmp_path / "chain.db", snap_date="2026-12-01", spot=550.0)
    today = dt.date(2026, 12, 1)

    assert option_commission_per_contract("wealthsimple_usd", "SPY") == 0.0
    assert option_commission_per_contract("wealthsimple_usd", "SPX") == 1.0
    assert option_commission_per_contract("ibkr_canada", "SPY") == 0.65

    q = load_equity_option_quotes(
        "SPY", direction="bull", horizon_days=21.0, target_dist_frac=0.06,
        fallback_spot=550.0, chain_db=chain_db, today=today,
    )
    assert q["available"] is True and q["quote_source"] == "archived_chain"
    assert q["long_option"]["contract"] == "SPY270305C00550000"
    assert q["long_option"]["bid"] == pytest.approx(22.80) and q["long_option"]["ask"] == pytest.approx(23.20)
    assert q["debit_vertical"]["long_strike"] == 550.0 and q["debit_vertical"]["short_strike"] == 585.0

    # Wealthsimple ($0 commission) vs IBKR ($0.65/contract) using real quotes + Walk-Away Ladder
    mat_ws = build_equity_scenario_matrix(
        symbol="SPY", direction="bull", spot_px=550.0, sigma_annual=0.19, horizon_days=21.0,
        risk_budget_usd=300.0, max_capital_usd=10_000.0, account_type="taxable",
        broker="wealthsimple_usd", option_quote_long=q["long_option"], option_quote_spread=q["debit_vertical"],
        limit_k=0.35,
    )
    mat_ib = build_equity_scenario_matrix(
        symbol="SPY", direction="bull", spot_px=550.0, sigma_annual=0.19, horizon_days=21.0,
        risk_budget_usd=300.0, max_capital_usd=10_000.0, account_type="taxable",
        broker="ibkr_canada", option_quote_long=q["long_option"], option_quote_spread=q["debit_vertical"],
        limit_k=0.35,
    )
    v_ws = next(v for v in mat_ws["vehicles"] if v["id"] == "long_option_90d")
    v_ib = next(v for v in mat_ib["vehicles"] if v["id"] == "long_option_90d")
    assert v_ws["quote_source"] == "archived_chain" and v_ws["is_real_quote"] is True
    assert v_ws["spread_bps"] == pytest.approx((0.40 / 23.0) * 10_000.0, rel=1e-3)
    assert v_ws["walk_away_ladder"]["p_mid"] == pytest.approx(23.00)
    assert v_ws["walk_away_ladder"]["p_walk"] == pytest.approx(23.07)  # 23.0 + 0.35 * 0.20
    assert v_ib["cost_usd"] == pytest.approx(v_ws["cost_usd"] + 2.0 * 0.65 * v_ws["contracts"])

    # Opt-in live CBOE refresh overrides archive and labels live_cboe
    live_rows = [{
        "contract": "SPY270319C00555000", "type": "call", "strike": 555.0, "expiration": "2027-03-19",
        "bid": 21.0, "ask": 21.20, "iv": 0.18, "delta": 0.51, "theta": -0.10, "open_interest": 8000,
        "spot": 555.0, "snapshot_ts": "2026-12-01T20:15:00Z", "source": "cboe",
    }]
    q_live = load_equity_option_quotes(
        "SPY", direction="bull", horizon_days=21.0, chain_db=chain_db,
        refresh_live=True, cboe_fetcher=lambda _s: live_rows, today=today,
    )
    assert q_live["quote_source"] == "live_cboe" and q_live["long_option"]["strike"] == 555.0

    # Split-mismatched stale archive (>35% spot divergence) refuses to mismatch strikes -> theoretical fallback
    q_split = load_equity_option_quotes(
        "SPY", direction="bull", horizon_days=21.0, fallback_spot=150.0, chain_db=chain_db, today=today,
    )
    assert q_split["available"] is False and q_split["quote_source"] == "theoretical_bs"


def test_equity_intraday_ohlc_stop_wick_and_profile_risk_budget(tmp_path: Path) -> None:
    import sqlite3

    # Build temp equity_ohlcv.db where closes are nearly flat (~200) but daily lows wick -7% below close!
    n = 140
    d0 = dt.date(2026, 7, 1)
    dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
    closes = np.array([200.0 + (i % 4) * 0.4 for i in range(n)], dtype=float)
    vols = np.full(n, 2_000_000.0)
    ohlcv_db = str(tmp_path / "eq_ohlcv.db")
    con = sqlite3.connect(ohlcv_db)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    for d, c in zip(dates, closes):
        con.execute("INSERT INTO ohlcv VALUES (?,?,?,?,?,?)", ("AAA", d, float(c), float(c * 1.03), float(c * 0.93), 2_000_000.0))
    con.commit()
    con.close()

    chain_db = _create_chain_archive(tmp_path / "chain.db", snap_date=dates[-1], spot=float(closes[-1]))
    eq_hub = DiscoveryHub(
        built_at=f"{dates[-1]}T16:00Z", macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of=dates[-1], rows=[]), lenses=[],
        ctx=LensContext(ohlcv={"AAA": (dates, closes, vols)}, board=SectorBoard(as_of=dates[-1], rows=[]), snapshot=None),
        ohlcv={"AAA": (dates, closes, vols)},
    )
    asof_ts = dt.datetime.fromisoformat(dates[-1] + "T16:00:00+00:00").timestamp()
    dh = DecisionHub(
        equity_hub_loader=lambda: eq_hub,
        equity_best_loader=lambda _h: None,
        crypto_desk_loader=lambda: None,
        profile_loader=lambda: UserProfile(broker="wealthsimple_usd", account_type="tfsa", tfsa_usd=15_000.0, risk_budget_usd=375.0),
        exec_window_fn=lambda: {"window": "OPTIMAL_OPRA_WINDOW", "note": "Tight spreads"},
        ohlcv_db=ohlcv_db,
        chain_db=chain_db,
        journal_db=str(tmp_path / "j.db"),
        clock=lambda: asof_ts,
    )
    res = dh.evaluate_idea(symbol="AAA", asset_class="equity", direction="bull", horizon_days=7, stop_pct=0.05)
    # Must read profile.risk_budget_usd ($375), NOT hardcoded 2% of $15,000 ($300)!
    assert res["risk_usd"] == pytest.approx(375.0)
    assert res["commission_per_contract"] == 0.0
    # Intraday OHLC stop-wick rate must detect the -7% intraday lows against the 5% stop!
    assert res["analogues"]["intraday_extremes_used"] is True
    assert res["analogues"]["summary"]["stop_wick_rate"] == pytest.approx(1.0)
    # Broker Order Ticket & 3-step Walk-Away Ladder present in Gate
    assert res["gate"]["walk_away_ladder"]["available"] is True
    assert "Wealthsimple USD" in res["gate"]["order_ticket"]["plain_text"]


def test_spy_beta_stress_portfolio_heat_and_tilt_circuit_breaker(tmp_path: Path) -> None:
    from src.decision_hub.gate import compute_equity_spy_stress
    from src.topdown.portfolio_fit import Holding

    rng = np.random.default_rng(99)
    n = 150
    d0 = dt.date(2026, 6, 1)
    dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
    spy_r = rng.normal(0.0005, 0.01, size=n - 1)
    nvda_r = 1.8 * spy_r + rng.normal(0.0, 0.004, size=n - 1)
    spy_c = 500.0 * np.exp(np.concatenate([[0.0], np.cumsum(spy_r)]))
    nvda_c = 120.0 * np.exp(np.concatenate([[0.0], np.cumsum(nvda_r)]))
    ohlcv = {"SPY": (dates, spy_c, np.ones(n)), "NVDA": (dates, nvda_c, np.ones(n))}

    stress = compute_equity_spy_stress(
        candidate_symbol="NVDA", candidate_direction="bull",
        candidate_notional_usd=4_000.0, candidate_max_loss_usd=250.0, candidate_vehicle_id="shares",
        ohlcv=ohlcv,
        holdings=[Holding("SPY", "own picks", shares=10.0)],
        open_journal_equity=[{"asset_class": "equity", "symbol": "NVDA", "direction": "bull", "entry_px": float(nvda_c[-1]), "stop_px": float(nvda_c[-1] * 0.95), "max_risk_usd": 400.0}],
        equity_usd=10_000.0,
    )
    assert stress["candidate_spy_beta"] is not None and 1.4 <= stress["candidate_spy_beta"] <= 2.2
    assert stress["open_journal_heat_usd"] == pytest.approx(400.0)
    assert stress["shock_m10_equity_pct"] is not None and stress["shock_m10_equity_pct"] < -0.05

    # Heat breach turns Check 4 RED
    v_ok = {"id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False,
            "cost_drag_pct": 4.0, "cost_usd": 5.0, "right_1sd_usd": 200.0, "max_loss_usd": 200.0}
    g_heat = evaluate_prebuy_gate(
        asset_class="equity", symbol="NVDA", direction="bull", spot_px=120.0, stop_px=114.0, target_px=132.0,
        horizon_days=14.0, risk_usd=200.0, equity_usd=10_000.0, selected_vehicle=v_ok, all_vehicles=[v_ok],
        spread_or_slip_bps=6.0, execution_window_note="OK",
        open_heat_usd=900.0, max_portfolio_heat_pct=10.0,
    )
    chk4 = next(c for c in g_heat["checks"] if c["id"] == "risk_budget")
    assert chk4["status"] == "red" and "11.0% of your stock account" in chk4["headline"]

    # Tilt / Cooldown Circuit Breaker: 2 poor-process trades (<60%) + -3.5R 7d drawdown
    db = str(tmp_path / "tilt.db")
    base_ms = 1_796_000_000_000
    for k in range(2):
        e = jmod.log_decision(
            asset_class="equity", symbol="NVDA", direction="bull", vehicle="shares", source="my_idea",
            thesis_tag="trend", conviction=1, thesis="Chased.", entry_px=120.0, max_risk_usd=100.0,
            gate_pass_count=1, now_ms=base_ms + k * 60_000, db_path=db,
        )
        jmod.close_decision(
            e["id"], pnl_usd=-175.0, used_limit=False, honored_stop=False, honored_time=True,
            chased_fomo=True, now_ms=base_ms + k * 60_000 + 10_000, db_path=db,
        )
    tilt = jmod.compute_tilt_status(now_ms=base_ms + 300_000, db_path=db)
    assert tilt["triggered"] is True and tilt["trigger_count"] == 2 and tilt["severity"] == "cooldown"

    g_tilt = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=550.0, stop_px=522.5, target_px=605.0,
        horizon_days=14.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_ok, all_vehicles=[v_ok],
        spread_or_slip_bps=5.0, execution_window_note="OK", tilt_status=tilt,
    )
    chk4_t = next(c for c in g_tilt["checks"] if c["id"] == "risk_budget")
    assert chk4_t["status"] == "red" and "TILT BREAKER" in chk4_t["detail"]


def test_live_marked_open_positions_action_alerts_and_opt_in_webhook(tmp_path: Path) -> None:
    from src.decision_hub.alerts import send_open_position_alerts

    today = dt.date(2026, 12, 1)
    open_rows = [
        # 1. STOP HIT + EARNINGS < 5D
        {"id": 1, "asset_class": "equity", "symbol": "AAPL", "direction": "bull", "vehicle": "shares",
         "entry_px": 200.0, "stop_px": 190.0, "target_px": 220.0, "exit_date": "2026-12-10", "max_risk_usd": 100.0},
        # 2. NEAR STOP (<= 1.5%) + TIME EXIT DUE
        {"id": 2, "asset_class": "equity", "symbol": "MSFT", "direction": "bull", "vehicle": "shares",
         "entry_px": 400.0, "stop_px": 380.0, "target_px": 440.0, "exit_date": "2026-12-01", "max_risk_usd": 200.0},
        # 3. TARGET HIT (+2R TRAIL CHECK) + MACRO FLIPPED HEDGED_ONLY
        {"id": 3, "asset_class": "crypto", "symbol": "ETH", "direction": "bull", "vehicle": "hl_perp",
         "entry_px": 3000.0, "stop_px": 2850.0, "target_px": 3300.0, "exit_date": "2026-12-15", "max_risk_usd": 150.0},
    ]
    marked, alerts = jmod.mark_open_decisions(
        open_rows,
        equity_marks={"AAPL": (188.0, "2026-12-01"), "MSFT": (384.0, "2026-12-01")},  # MSFT is 1.04% above 380 stop!
        crypto_marks={"ETH": (3350.0, "2026-12-01T19:00Z", "crypto_live")},
        earnings_days_by_symbol={"AAPL": 3, "MSFT": 20},
        crypto_macro_posture="HEDGED_ONLY",
        today=today,
    )
    codes = {a["code"] for a in alerts}
    assert codes == {"STOP_HIT", "EARNINGS_SOON", "NEAR_STOP", "TIME_EXIT_DUE", "TARGET_HIT", "MACRO_HEDGED_ONLY"}
    eth_m = next(r for r in marked if r["symbol"] == "ETH")
    assert eth_m["live_r"] == pytest.approx(350.0 / 150.0)
    assert eth_m["unrealized_usd"] == pytest.approx(350.0)
    assert eth_m["days_to_exit"] == 14

    # Opt-in webhook sender: dry_run sends nothing; explicit invoke sends to channel
    dry = send_open_position_alerts(alerts, dry_run=True)
    assert dry["sent"] is False and dry["alert_count"] == len(alerts) and "STOP HIT" in dry["message"]

    from src import trade_alerts as ta

    sent_msgs: List[str] = []
    ta.SENDERS["fake_dec"] = lambda _cfg, txt: sent_msgs.append(txt)
    try:
        res = send_open_position_alerts(alerts, dry_run=False, chans={"fake_dec": {}})
        assert res["sent"] is True and res["channels_sent"] == ["fake_dec"] and len(sent_msgs) == 1
    finally:
        ta.SENDERS.pop("fake_dec", None)


def test_proof_sprint_freshness_and_crypto_staging_ringfence(env: Dict[str, Any], tmp_path: Path) -> None:  # noqa: F811
    # 1. Proof Sprint: reaches READY_TO_SCALE at 30 disciplined positive-R trades
    db = str(tmp_path / "sprint.db")
    for i in range(30):
        e = jmod.log_decision(
            asset_class="equity", symbol="SPY", direction="bull", vehicle="shares", source="tier1_proven",
            thesis_tag="trend", conviction=2, thesis=f"Sprint trade {i}",
            entry_px=500.0, max_risk_usd=100.0, gate_pass_count=4, mode="paper", db_path=db,
        )
        jmod.close_decision(e["id"], pnl_usd=140.0 if i % 2 == 0 else -80.0, used_limit=True, honored_stop=True, honored_time=True, db_path=db)
    sc = jmod.compute_scorecard(db)
    sp = sc["proof_sprint"]
    assert sp["closed_trades"] == 30 and sp["progress_pct"] == pytest.approx(100.0)
    assert sp["process_ready"] is True and sp["positive_r_ready"] is True and sp["ready_to_scale"] is True
    assert sp["best_source"]["key"] == "tier1_proven" and sp["best_vehicle"]["key"] == "shares"

    # 2. Freshness, Refresh, and 1-Click Crypto Paper Staging APIs strictly ring-fenced from shadow book
    desk: CryptoDesk = env["desk"]
    desk.refresh(force=True)
    shadow_before = desk.last.shadow["total"] if desk.last else 0

    dh = DecisionHub(
        equity_hub_loader=lambda: None,
        equity_best_loader=lambda _h: None,
        crypto_desk_loader=lambda: desk,
        ohlcv_db=str(tmp_path / "no_prices.db"),          # never the real price file
        chain_db=None,
        journal_db=str(tmp_path / "dec2.db"),
        clock=lambda: NOW_MS / 1000.0,
    )
    app = DecisionWebApp(dh)

    fr = app.handle("GET", "/decide/api/freshness", headers=HOST)
    assert fr is not None and fr.status == 200
    fr_d = json.loads(fr.body.decode())
    assert fr_d["crypto_snapshot"]["status"] in ("ok", "stale")

    rf = app.handle("POST", "/decide/api/refresh", headers=WRITE, body=json.dumps({"target": "crypto"}).encode())
    assert rf is not None and rf.status == 200 and json.loads(rf.body.decode())["crypto_refresh_started"] is True

    # Stage & open a manual ETH long on Crypto Paper Book via /decide API
    eth_px = env["client"].assets["ETH"].mark_px
    st_r = app.handle("POST", "/decide/api/stage-crypto", headers=WRITE, body=json.dumps({
        "coin": "ETH", "direction": "bull", "stop_px": eth_px * 0.95, "target_px": eth_px * 1.10, "horizon_days": 3,
    }).encode())
    assert st_r is not None and st_r.status == 200
    st_d = json.loads(st_r.body.decode())
    assert st_d["staged"] is True and st_d["ticket"]["ticket_id"]

    op_r = app.handle("POST", "/decide/api/stage-crypto/open", headers=WRITE, body=json.dumps({
        "ticket_id": st_d["ticket"]["ticket_id"], "reason": "Decision Hub paper proof sprint",
    }).encode())
    assert op_r is not None and op_r.status == 200 and json.loads(op_r.body.decode())["position_id"] > 0

    # Dry-run notify endpoint works cleanly
    nt_r = app.handle("POST", "/decide/api/journal/notify", headers=WRITE, body=json.dumps({"dry_run": True}).encode())
    assert nt_r is not None and nt_r.status == 200 and json.loads(nt_r.body.decode())["sent"] is False

    # Shadow book count strictly untouched!
    assert (desk.last.shadow["total"] if desk.last else 0) == shadow_before


def test_guide_page_and_switcher_links(tmp_path: Path) -> None:
    from src.crypto_desk.web_page import CRYPTO_HTML
    from src.decision_hub.guide_page import GUIDE_HTML
    from src.decision_hub.web_page import DECIDE_HTML
    from src.web_terminal import TERMINAL_HTML

    assert is_decide_path("/guide")
    assert is_decide_path("/guide/")

    hub = DecisionHub(journal_db=str(tmp_path / "j.db"))
    app = DecisionWebApp(hub=hub)
    r = app.handle("GET", "/guide", headers={"Host": "127.0.0.1:8080"})
    assert r is not None and r.status == 200
    assert "default-src 'none'" in r.headers["Content-Security-Policy"]
    html = r.body.decode("utf-8")
    assert html == GUIDE_HTML
    assert "http://" not in html and "https://" not in html
    assert 'data-tab="decide"' in html
    assert 'data-tab="stocks"' in html
    assert 'data-tab="crypto"' in html
    assert 'href="/decide"' in html and 'href="/desk"' in html and 'href="/crypto"' in html

    # All 3 desks link to /guide in their top switcher bar
    assert 'href="/guide#decide"' in DECIDE_HTML
    assert 'href="/guide#stocks"' in TERMINAL_HTML
    assert 'href="/guide#crypto"' in CRYPTO_HTML





# ── 11. Trustworthy picks: ledger tiers, tested crypto rule, freshness, reference prices ──

from types import SimpleNamespace  # noqa: E402

import pandas as pd  # noqa: E402

from src.crypto_desk.coin_call import STOP_ATR  # noqa: E402
from src.crypto_desk.scanners import compute_atr  # noqa: E402
from src.decision_hub import evidence as ev_mod  # noqa: E402

_DAY = 86_400_000
_NOW = 1_764_633_600_000 + 6 * 3_600_000          # 2025-12-02 06:00 UTC; bars close on UTC midnights


def _aligned_daily(n: int, *, drift: float = 0.004, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    first = _NOW - _NOW % _DAY - n * _DAY
    rows, px = [], 100.0
    for i in range(n):
        o = px
        c = o * math.exp(drift + float(rng.normal(0.0, 0.01)))
        rows.append({"open_time_ms": first + i * _DAY, "open": o, "high": max(o, c) * 1.01,
                     "low": min(o, c) * 0.99, "close": c, "volume": 1.0})
        px = c
    return pd.DataFrame(rows)


def _fake_snap(daily: Dict[str, pd.DataFrame], *, carry: Optional[List[Any]] = None) -> Any:
    assets = {
        c: SimpleNamespace(funding_apr_simple=0.05, day_ntl_vlm=1e9, mark_px=float(df["close"].iloc[-1]))
        for c, df in daily.items()
    }
    return SimpleNamespace(
        high_risk_daily=daily, assets=assets, asof_ms=_NOW, universe=[], divergence=None,
        bundle=SimpleNamespace(btc_gate=None, funding_carry=list(carry or []), features={}),
        macro=SimpleNamespace(posture="DEPLOY", reasons=[]),
    )


def _core_best() -> BestActionBundle:
    return BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[ActionCard("TFSA_CORE", "TFSA", "PROVEN", "Hold XLK", "p", "Validated rotation", tickers=("XLK",))],
    )


def _ledger_with(study_id: str, status: str) -> Dict[str, Any]:
    import copy

    led = copy.deepcopy(ev_mod.load_ledger())
    for s in led["studies"]:
        if s["id"] == study_id:
            s["status"] = status
    return led


def test_finder_never_puts_closed_carry_in_tier1() -> None:
    opp = SimpleNamespace(auto_exit_triggered=False, capital_adjusted_apr=0.15, spot_venue_tag="HL_NATIVE_SPOT",
                          coin="HYPE", spot_pair="HYPE/USDC", breakeven_hours=40.0)
    out = build_opportunity_finder(crypto_snap=_fake_snap({}, carry=[opp]), asset_filter="crypto")
    assert not any(r["symbol"] == "HYPE" for r in out["tier1_proven"])
    carry = [r for r in out["tier2_confluence"] if r["symbol"] == "HYPE"]
    assert carry and "CLOSED" in carry[0]["badge"]
    assert carry[0]["signal_id"] == "crypto_funding_carry" and carry[0]["evidence"]["proven"] is False


def test_finder_crypto_lean_uses_the_tested_rule() -> None:
    daily = _aligned_daily(130)
    out = build_opportunity_finder(crypto_snap=_fake_snap({"BTC": daily}), asset_filter="crypto")
    btc = [r for r in out["tier1_proven"] if r["symbol"] == "BTC"]
    assert len(btc) == 1 and btc[0]["signal_id"] == "btc_trend_long"
    mark = float(daily["close"].iloc[-1])
    atr = compute_atr(daily.tail(100).reset_index(drop=True), 14)
    assert atr is not None
    assert btc[0]["evaluate_params"]["stop_pct"] == pytest.approx(STOP_ATR * atr / mark)
    assert btc[0]["evaluate_params"]["horizon_days"] == 7.0

    gapped = daily.drop(index=len(daily) - 10).reset_index(drop=True)
    out_gap = build_opportunity_finder(crypto_snap=_fake_snap({"BTC": gapped}), asset_filter="crypto")
    assert not any(r["symbol"] == "BTC" for r in out_gap["tier1_proven"])

    behind = daily.iloc[:-1].reset_index(drop=True)          # yesterday's bar missing: the history is behind
    out_behind = build_opportunity_finder(crypto_snap=_fake_snap({"BTC": behind}), asset_filter="crypto")
    assert not any(r["symbol"] == "BTC" for r in out_behind["tier1_proven"])


def test_finder_tier1_requires_a_proven_ledger_entry() -> None:
    out = build_opportunity_finder(equity_best=_core_best(), asset_filter="equity",
                                   ledger=_ledger_with("vol-managed-outlook", "CLOSED"))
    assert not any(r["symbol"] == "XLK" for r in out["tier1_proven"])
    demoted = [r for r in out["tier2_confluence"] if r["symbol"] == "XLK"]
    assert demoted and demoted[0]["evidence"]["status"] == "CLOSED" and "CLOSED" in demoted[0]["badge"]

    fine = build_opportunity_finder(equity_best=_core_best(), asset_filter="equity")
    xlk = [r for r in fine["tier1_proven"] if r["symbol"] == "XLK"]
    assert xlk and xlk[0]["signal_id"] == "core_sleeve" and xlk[0]["evidence"]["label"] == "PROVEN"
    assert xlk[0]["evaluate_params"]["signal_id"] == "core_sleeve"


def test_finder_stale_data_cannot_make_tier1() -> None:
    stale = {"equity_ohlcv": {"status": "stale"}, "crypto_snapshot": {"status": "ok"}}
    out = build_opportunity_finder(equity_best=_core_best(), asset_filter="equity", freshness=stale)
    assert not out["tier1_proven"]
    assert any(r["symbol"] == "XLK" and r["badge"] == "REFRESH DATA" for r in out["tier3_on_deck"])

    crypto_stale = {"equity_ohlcv": {"status": "ok"}, "crypto_snapshot": {"status": "stale"}}
    out_c = build_opportunity_finder(crypto_snap=_fake_snap({"BTC": _aligned_daily(130)}), asset_filter="crypto",
                                     freshness=crypto_stale)
    assert not out_c["tier1_proven"]
    assert any(r["symbol"] == "BTC" and r["badge"] == "REFRESH DATA" for r in out_c["tier3_on_deck"])


def _xlk_hub(dates: List[str], closes: np.ndarray, vols: np.ndarray) -> DiscoveryHub:
    board = SectorBoard(as_of=dates[-1], rows=[])
    return DiscoveryHub(
        built_at="2026-12-01T15:00Z", macro=MacroSnapshot(vol={}, spy={}), board=board, lenses=[],
        ctx=LensContext(ohlcv={}, board=board, snapshot=None), ohlcv={"XLK": (dates, closes, vols)},
    )


def test_finder_tier1_needs_the_picks_own_close_to_be_current() -> None:
    # 2026-12-03: SPY had its 12-02 close but XLE stopped at 11-30, and the core pick still showed as Tier 1.
    dates, closes, vols = _synth_equity_series(60)
    fresh = {"equity_ohlcv": {"status": "ok", "last_date": dates[-1]}, "crypto_snapshot": {"status": "ok"}}
    behind = _xlk_hub(dates[:-2], closes[:-2], vols[:-2])
    out = build_opportunity_finder(equity_hub=behind, equity_best=_core_best(), asset_filter="equity",
                                   freshness=fresh)
    assert not out["tier1_proven"]
    row = next(r for r in out["tier3_on_deck"] if r["symbol"] == "XLK")
    assert row["badge"] == "REFRESH DATA"
    assert dates[-3] in row["trigger_note"] and dates[-1] in row["trigger_note"]

    current = build_opportunity_finder(equity_hub=_xlk_hub(dates, closes, vols), equity_best=_core_best(),
                                       asset_filter="equity", freshness=fresh)
    assert [r["symbol"] for r in current["tier1_proven"]] == ["XLK"]


def test_finder_items_carry_reference_prices() -> None:
    dates, closes, vols = _synth_equity_series(60)
    hub = DiscoveryHub(
        built_at="2026-12-01T15:00Z", macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of="2026-12-01", rows=[]), lenses=[],
        ctx=LensContext(ohlcv={}, board=SectorBoard(as_of="2026-12-01", rows=[]), snapshot=None),
        ohlcv={"XLK": (dates, closes, vols)},
    )
    best = BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[ActionCard("TFSA_CORE", "TFSA", "PROVEN", "Hold XLK/XLV", "p", "w", tickers=("XLK",)),
                 ActionCard("TFSA_STOCK", "TFSA", "PROMISING", "Pullback ZZZ", "p", "w", tickers=("ZZZ",))],
    )
    out = build_opportunity_finder(equity_hub=hub, equity_best=best, asset_filter="equity")
    by_sym = {r["symbol"]: r for r in out["tier1_proven"]}
    assert by_sym["XLK"]["ref_px"] == pytest.approx(float(closes[-1]))
    assert by_sym["XLK"]["ref_asof"] == dates[-1] and by_sym["XLK"]["ref_source"] == "equity_ohlcv"
    assert by_sym["ZZZ"]["ref_px"] is None and by_sym["ZZZ"]["signal_id"] == "equity_pullback"

    daily = _aligned_daily(130)
    out_c = build_opportunity_finder(crypto_snap=_fake_snap({"BTC": daily}), asset_filter="crypto")
    btc = next(r for r in out_c["tier1_proven"] if r["symbol"] == "BTC")
    assert btc["ref_px"] == pytest.approx(float(daily["close"].iloc[-1])) and btc["ref_source"] == "hyperliquid_mark"


# ── 12. The Pre-Buy Gate requires a tested edge before PROCEED ──────────────

_V_SHARES = {"id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False,
             "cost_drag_pct": 4.0, "cost_usd": 5.0, "right_1sd_usd": 200.0, "max_loss_usd": 100.0}


def _gate_args(vehicle: Dict[str, Any], **over: Any) -> Dict[str, Any]:
    base: Dict[str, Any] = dict(
        asset_class="equity", symbol="XLK", direction="bull", spot_px=200.0, stop_px=190.0, target_px=220.0,
        horizon_days=21.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=vehicle, all_vehicles=[vehicle],
        spread_or_slip_bps=5.0, execution_window_note="Optimal", asof_date=dt.date(2026, 12, 1),
    )
    base.update(over)
    return base


def _check(gate: Dict[str, Any], cid: str) -> Dict[str, Any]:
    return next(c for c in gate["checks"] if c["id"] == cid)


def test_gate_proceeds_only_with_a_tested_real_money_edge() -> None:
    ok_ev = ev_mod.check_idea("core_sleeve", asset_class="equity", symbol="XLK", direction="bull", vehicle_id="shares")
    g = evaluate_prebuy_gate(**_gate_args(_V_SHARES), evidence=ok_ev)
    assert g["verdict"] == "PROCEED" and g["pass_count"] == 4 and g["total_checks"] == 4
    assert _check(g, "evidence")["status"] == "green" and g["order_ticket"]["mode"] == "REAL"

    untested = evaluate_prebuy_gate(**_gate_args(_V_SHARES))
    assert untested["verdict"] == "PAPER_ONLY" and untested["pass_count"] == 4
    assert _check(untested, "evidence")["status"] == "red"
    assert untested["order_ticket"]["mode"] == "PAPER" and "PAPER" in untested["order_ticket"]["plain_text"].splitlines()[0]

    paper_desk = {**ok_ev, "ok_for_real_money": False, "real_money": False, "reason": "Paper-only desk."}
    g_paper = evaluate_prebuy_gate(**_gate_args(_V_SHARES), evidence=paper_desk)
    assert g_paper["verdict"] == "PAPER_ONLY" and _check(g_paper, "evidence")["status"] == "amber"

    # Evidence outranks timing: an untested idea in a bad window is still paper only, not "wait"
    g_wait = evaluate_prebuy_gate(**_gate_args(_V_SHARES, execution_window_bad=True))
    assert g_wait["verdict"] == "PAPER_ONLY"
    assert evaluate_prebuy_gate(**_gate_args(_V_SHARES, execution_window_bad=True), evidence=ok_ev)["verdict"] == "WAIT"

    # A cost-wall failure is still a PASS first
    costly = {**_V_SHARES, "cost_drag_pct": 40.0}
    assert evaluate_prebuy_gate(**_gate_args(costly))["verdict"] == "PASS"


def _equity_dh(tmp_path: Path, sym: str) -> DecisionHub:
    n = 140
    d0 = dt.date(2026, 7, 1)
    dates = [(d0 + dt.timedelta(days=i)).isoformat() for i in range(n)]
    closes = np.array([200.0 + (i % 4) * 0.4 for i in range(n)], dtype=float)
    vols = np.full(n, 2_000_000.0)
    eq_hub = DiscoveryHub(
        built_at=f"{dates[-1]}T16:00Z", macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of=dates[-1], rows=[]), lenses=[],
        ctx=LensContext(ohlcv={sym: (dates, closes, vols)}, board=SectorBoard(as_of=dates[-1], rows=[]), snapshot=None),
        ohlcv={sym: (dates, closes, vols)},
    )
    asof_ts = dt.datetime.fromisoformat(dates[-1] + "T16:00:00+00:00").timestamp()
    return DecisionHub(
        equity_hub_loader=lambda: eq_hub,
        equity_best_loader=lambda _h: _core_best(),       # the core sleeve currently shows XLK
        crypto_desk_loader=lambda: None,
        profile_loader=lambda: UserProfile(broker="wealthsimple_usd", account_type="tfsa", tfsa_usd=15_000.0, risk_budget_usd=150.0),
        exec_window_fn=lambda: {"window": "OPTIMAL_OPRA_WINDOW", "note": "Tight spreads"},
        ohlcv_db=str(tmp_path / "none_ohlcv.db"),
        chain_db=str(tmp_path / "none_chain.db"),
        dolt_db=str(tmp_path / "none_dolt.db"),
        journal_db=str(tmp_path / "j.db"),
        clock=lambda: asof_ts,
    )


def test_evaluate_idea_reports_evidence_for_the_exact_idea(tmp_path: Path) -> None:
    dh = _equity_dh(tmp_path, "XLK")
    core = dh.evaluate_idea(symbol="XLK", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                            vehicle_id="shares", signal_id="core_sleeve")
    assert core["evidence"]["signal_id"] == "core_sleeve" and core["evidence"]["ok_for_real_money"] is True
    assert core["gate"]["verdict"] != "PAPER_ONLY"

    mine = dh.evaluate_idea(symbol="XLK", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                            vehicle_id="shares")
    assert mine["evidence"]["signal_id"] == "my_idea" and mine["gate"]["verdict"] != "PROCEED"

    spy = _equity_dh(tmp_path, "SPY").evaluate_idea(symbol="SPY", asset_class="equity", direction="bull", horizon_days=21,
                                                   stop_pct=0.05, vehicle_id="shares", signal_id="spy_o1_bull_put")
    assert spy["evidence"]["matches"] is False and spy["gate"]["verdict"] != "PROCEED"


def test_decide_page_carries_signal_and_paper_only_verdict(tmp_path: Path) -> None:
    from src.decision_hub.web_page import DECIDE_HTML

    assert "PAPER_ONLY" in DECIDE_HTML and "signal_id" in DECIDE_HTML
    assert "sec('Tested'" in DECIDE_HTML and "sec('Unproven'" in DECIDE_HTML
    assert "changedIdea" in DECIDE_HTML


def test_share_spread_is_never_invented(tmp_path: Path) -> None:
    res = _equity_dh(tmp_path, "XLK").evaluate_idea(symbol="XLK", asset_class="equity", direction="bull",
                                                   horizon_days=21, stop_pct=0.05, vehicle_id="shares")
    liq = _check(res["gate"], "execution_liquidity")
    assert liq["status"] == "amber" and "unavailable" in liq["headline"].lower()
    assert "uncalibrated" in res["market_win_prob_note"].lower()


def test_guide_explains_paper_only_and_where_trust_is_documented() -> None:
    from src.decision_hub.guide_page import GUIDE_HTML

    assert "PAPER ONLY" in GUIDE_HTML and "Tested Edge" in GUIDE_HTML
    assert "PICK_TRUST.md" in GUIDE_HTML and "PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md" in GUIDE_HTML
    assert "REFRESH DATA" in GUIDE_HTML and "Ontario" in GUIDE_HTML
    assert "4-Check Pre-Buy Gate" not in GUIDE_HTML


def test_a_tier1_signal_only_backs_the_symbol_it_was_shown_for(tmp_path: Path) -> None:
    base = _equity_dh(tmp_path, "XLK")
    hub = base._equity_hub_loader()  # type: ignore[misc]
    assert hub is not None
    hub.ohlcv["NVDA"] = hub.ohlcv["XLK"]
    best = _core_best()                                   # the sleeve currently shows XLK only
    dh = DecisionHub(equity_hub_loader=lambda: hub, equity_best_loader=lambda _h: best, crypto_desk_loader=lambda: None,
                     profile_loader=base._profile_loader, exec_window_fn=base._exec_window_fn,
                     ohlcv_db=base.ohlcv_db, chain_db=base.chain_db, dolt_db=base.dolt_db,
                     journal_db=base.journal_db, clock=base.clock)
    swapped = dh.evaluate_idea(symbol="NVDA", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                               vehicle_id="shares", signal_id="core_sleeve")
    assert swapped["evidence"]["matches"] is False and swapped["gate"]["verdict"] != "PROCEED"
    shown = dh.evaluate_idea(symbol="XLK", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                             vehicle_id="shares", signal_id="core_sleeve")
    assert shown["evidence"]["ok_for_real_money"] is True


def test_finder_skips_empty_tickers_and_uses_pullback_horizon() -> None:
    best = BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[
            ActionCard("TFSA_CORE", "TFSA", "PROVEN", "100% cash", "p", "w", tickers=()),
            ActionCard("TAXABLE_OPTIONS", "TAXABLE_ONLY", "PROMISING", "No matching quote example", "p", "w", tickers=()),
            ActionCard("TFSA_STOCK", "TFSA", "PROMISING", "Pullback AAPL", "p", "w", tickers=("AAPL",)),
        ],
    )
    out = build_opportunity_finder(equity_best=best, asset_filter="equity")
    assert [r["symbol"] for r in out["tier1_proven"]] == ["AAPL"]
    pb = out["tier1_proven"][0]
    assert pb["evaluate_params"]["horizon_days"] == 14.0 and pb["evaluate_params"]["stop_pct"] == 0.07


def test_finder_confluence_requires_distinct_lenses_and_blocks_avoid_flags() -> None:
    from src.topdown.lenses import Lens, LensResult, LensRow

    edgar = Lens("edgar_events", "SEC EDGAR events", "WATCHLIST", "events", "t", "s", "order")
    spreads = Lens("etf_spreads", "ETF spreads", "PROMISING", "spreads", "t", "s", "order")
    skew = Lens("opt_skew", "Options skew", "WATCHLIST", "skew", "t", "s", "order")
    leaders = Lens("leaders", "Leaders", "WATCHLIST", "leaders", "t", "s", "order")
    revs = Lens("revisions", "Revisions", "TESTING", "revs", "t", "s", "order")

    hub = DiscoveryHub(
        built_at="2026-12-01T15:00Z", macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of="2026-12-01", rows=[]),
        lenses=[
            LensResult(edgar, [LensRow("GDRX", None, why="8-K"), LensRow("GDRX", None, why="10-K/A"), LensRow("GDRX", None, why="raise")]),
            LensResult(spreads, [LensRow("IWM", None, why="bull put")]),
            LensResult(skew, [LensRow("IWM", None, why="CRASH_SMIRK_AVOID", flags=("CRASH_SMIRK_AVOID",))]),
            LensResult(leaders, [LensRow("CVX", "XLE", why="leader")]),
            LensResult(revs, [LensRow("CVX", "XLE", why="revisions")]),
        ],
        ctx=LensContext(ohlcv={}, board=SectorBoard(as_of="2026-12-01", rows=[]), snapshot=None),
        ohlcv={},
    )
    out = build_opportunity_finder(equity_hub=hub, asset_filter="equity")
    t2_syms = {r["symbol"] for r in out["tier2_confluence"]}
    assert "GDRX" not in t2_syms and "IWM" not in t2_syms and "CVX" in t2_syms


def test_stale_chain_demotes_o1_and_stale_ohlcv_cannot_proceed(tmp_path: Path) -> None:
    best = BestActionBundle(
        as_of="2026-12-01", execution_window="MIDDAY", execution_note="",
        actions=[ActionCard("TAXABLE_OPTIONS", "TAXABLE_ONLY", "PROMISING", "SPY 90d bull put", "O1", "w", tickers=("SPY",))],
    )
    stale_ch = {"equity_ohlcv": {"status": "ok"}, "chain_archive": {"status": "stale"}}
    out = build_opportunity_finder(equity_best=best, asset_filter="equity", freshness=stale_ch)
    assert not out["tier1_proven"]
    t3 = [r for r in out["tier3_on_deck"] if r["symbol"] == "SPY" and r["badge"] == "REFRESH DATA"]
    assert t3 and t3[0]["evaluate_params"]["signal_id"] is None

    base = _equity_dh(tmp_path, "XLK")
    stale_clock = lambda: base.clock() + 10 * 86_400.0
    dh_stale = DecisionHub(
        equity_hub_loader=base._equity_hub_loader, equity_best_loader=base._equity_best_loader,
        crypto_desk_loader=lambda: None, profile_loader=base._profile_loader, exec_window_fn=base._exec_window_fn,
        ohlcv_db=base.ohlcv_db, chain_db=base.chain_db, dolt_db=base.dolt_db,
        journal_db=base.journal_db, clock=stale_clock,
    )
    res = dh_stale.evaluate_idea(symbol="XLK", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                                 vehicle_id="shares", signal_id="core_sleeve")
    assert res["evidence"]["matches"] is False and res["gate"]["verdict"] != "PROCEED"


def test_paper_desk_ticket_banner_says_paper_only_desk() -> None:
    btc_ev = ev_mod.check_idea("btc_trend_long", asset_class="crypto", symbol="BTC", direction="bull", vehicle_id="hl_perp")
    g = evaluate_prebuy_gate(**_gate_args(_V_SHARES), evidence=btc_ev)
    assert g["verdict"] == "PAPER_ONLY"
    first_line = g["order_ticket"]["plain_text"].splitlines()[0]
    assert "paper-only desk" in first_line and "no tested edge" not in first_line


def test_o1_bull_put_spread_vehicle_evaluates_end_to_end(tmp_path: Path) -> None:
    import sqlite3

    from src.chain_archive import ensure_db

    base = _equity_dh(tmp_path, "SPY")
    hub = base._equity_hub_loader()  # type: ignore[misc]
    assert hub is not None
    dates, _closes, vols = hub.ohlcv["SPY"]
    closes = np.full(len(dates), 600.0, dtype=float)
    hub.ohlcv["SPY"] = (dates, closes, vols)
    hub.ohlcv["QQQ"] = (dates, closes, vols)
    snap_d = dates[-1]
    exp_d = (dt.date.fromisoformat(snap_d) + dt.timedelta(days=90)).isoformat()

    ch_db = str(tmp_path / "o1_chain.db")
    ensure_db(ch_db)
    rows = []
    for sym in ("SPY", "QQQ"):
        rows.extend([
            (sym, snap_d, f"{sym}C600", "call", 600.0, exp_d, 18.0, 18.4, 50, 50, 0.20, 0.52,
             0.01, -0.1, 0.5, 0.1, 2000, 300, snap_d, 600.0, f"{snap_d}T19:00:00Z", "cboe"),
            (sym, snap_d, f"{sym}C640", "call", 640.0, exp_d, 5.0, 5.3, 50, 50, 0.19, 0.22,
             0.01, -0.05, 0.3, 0.05, 1500, 200, snap_d, 600.0, f"{snap_d}T19:00:00Z", "cboe"),
            (sym, snap_d, f"{sym}P570", "put", 570.0, exp_d, 8.0, 8.2, 50, 50, 0.21, -0.26,
             0.01, -0.08, 0.4, -0.1, 2500, 400, snap_d, 600.0, f"{snap_d}T19:00:00Z", "cboe"),
            (sym, snap_d, f"{sym}P540", "put", 540.0, exp_d, 3.8, 4.0, 50, 50, 0.23, -0.14,
             0.01, -0.04, 0.2, -0.05, 1800, 250, snap_d, 600.0, f"{snap_d}T19:00:00Z", "cboe"),
        ])
    with sqlite3.connect(ch_db) as con:
        con.executemany(
            "INSERT INTO chain_snapshots (symbol, snap_date, contract, type, strike, expiration, bid, ask, bid_size, "
            "ask_size, iv, delta, gamma, theta, vega, rho, open_interest, volume, last_trade_time, spot, snapshot_ts, "
            "source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        con.commit()

    o1_best = BestActionBundle(
        as_of=snap_d, execution_window="MIDDAY", execution_note="Liquid midday",
        actions=[ActionCard("TAXABLE_OPTIONS", "TAXABLE_ONLY", "PROMISING", "SPY 570/540P", "O1", "w", tickers=("SPY",))],
    )
    dh = DecisionHub(
        equity_hub_loader=lambda: hub,
        equity_best_loader=lambda _h: o1_best,
        crypto_desk_loader=lambda: None,
        profile_loader=lambda: UserProfile(broker="ibkr_canada", account_type="taxable", tfsa_usd=15_000.0, taxable_usd=100_000.0, risk_budget_usd=3_000.0),
        exec_window_fn=base._exec_window_fn,
        ohlcv_db=base.ohlcv_db, chain_db=ch_db, dolt_db=base.dolt_db,
        journal_db=base.journal_db, clock=base.clock,
    )

    # Finder attaches taxable + bull_put_spread evaluate_params for TAXABLE_OPTIONS
    f_out = dh.finder(asset_filter="equity")
    spy_card = next(r for r in f_out["tier1_proven"] if r["signal_id"] == "spy_o1_bull_put")
    assert spy_card["evaluate_params"]["account_type"] == "taxable"
    assert spy_card["evaluate_params"]["vehicle_id"] == "bull_put_spread"

    # Evaluate SPY O1 in taxable mode -> auto-selects bull_put_spread and reaches PROCEED
    res = dh.evaluate_idea(symbol="SPY", asset_class="equity", direction="bull", horizon_days=60, stop_pct=0.05,
                           account_type="taxable", signal_id="spy_o1_bull_put")
    assert res["selected_vehicle_id"] == "bull_put_spread"
    assert res["evidence"]["ok_for_real_money"] is True
    assert res["gate"]["verdict"] == "PROCEED"
    tkt = res["gate"]["order_ticket"]["plain_text"]
    assert "BULL PUT CREDIT [TAXABLE_ONLY]" in tkt and "opt lab log-fill" in tkt

    # In TFSA, bull_put_spread is CRA-blocked and can never PROCEED
    res_tfsa = dh.evaluate_idea(symbol="SPY", asset_class="equity", direction="bull", horizon_days=60, stop_pct=0.05,
                                account_type="tfsa", vehicle_id="bull_put_spread", signal_id="spy_o1_bull_put")
    assert res_tfsa["gate"]["verdict"] != "PROCEED"

    # Any other stock (QQQ) still surfaces its cleanest 60-120D bull put spread, honestly marked PAPER_ONLY
    res_qqq = dh.evaluate_idea(symbol="QQQ", asset_class="equity", direction="bull", horizon_days=60, stop_pct=0.05,
                               account_type="taxable", vehicle_id="bull_put_spread")
    assert res_qqq["selected_vehicle_id"] == "bull_put_spread"
    assert res_qqq["gate"]["verdict"] == "PAPER_ONLY"
