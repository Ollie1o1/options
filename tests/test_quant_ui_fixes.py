"""Regression tests for chart/UI anti-shake, unified portfolio risk math, options reads, copy, offline crypto, and macro filtering."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from src.alpha.macro_plumbing import parse_polymarket_macro, usable_policy_markets
from src.crypto_desk.live import DeskError
from src.crypto_desk.web import CryptoWebApp
from src.options_chart_read import build_position_heatmap_read
from src.portfolio_unified import build_unified_portfolio
from src.price_chart_ui import PRICE_CHART_CSS, PRICE_CHART_JS
from src.profile import UserProfile, save_profile
from src.structure.express import compare_vehicles
from src.structure.staging import compute_portfolio_heat
from src.structure.types import DetailedView
from src.ui_fan_chart import FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS
from src.web_feel import FEEL_CSS
from src.web_nav import NAV_JS
from src.web_words import WORDS_JS


def test_chart_and_button_anti_shake_invariants() -> None:
    assert "flex: 0 0 44px" in PRICE_CHART_CSS
    assert "height: 44px" in PRICE_CHART_CSS
    assert "white-space: nowrap" in PRICE_CHART_CSS
    assert "fontFamily: t.font" in PRICE_CHART_JS
    assert "Math.abs(pw - (e.plotW || 0)) >= 2" in PRICE_CHART_JS
    assert "scrollbar-gutter: stable" in SHARED_CSS
    # Hovering .btn.good-btn must never switch font-weight to 700 (widens buttons and shifts layouts)
    good_hover_idx = SHARED_CSS.index(".btn.good-btn:hover:not(:disabled)")
    good_hover_block = SHARED_CSS[good_hover_idx : SHARED_CSS.index("}", good_hover_idx)]
    assert "font-weight: 700" not in good_hover_block
    assert "font-weight: 500" in FEEL_CSS
    # Data-status chip mounts before .right so scroll toggling never shifts top-bar buttons
    assert "bar.insertBefore(chip, right)" in NAV_JS


def test_unified_portfolio_does_not_dilute_equity_risk_with_unconfigured_crypto(tmp_path: Path) -> None:
    jdb = tmp_path / "journal.db"
    con = sqlite3.connect(jdb)
    con.execute(
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY, mode TEXT, asset_class TEXT, symbol TEXT, status TEXT, "
        "direction TEXT, vehicle TEXT, max_risk_usd REAL, entry_px REAL, stop_px REAL)"
    )
    con.execute(
        "INSERT INTO decisions (mode, asset_class, symbol, status, direction, vehicle, max_risk_usd, entry_px, stop_px) "
        "VALUES ('paper', 'equity', 'SPY', 'open', 'bull', 'Shares', 3000.0, 500.0, 470.0)"
    )
    con.commit()
    con.close()

    prof_path = str(tmp_path / "profile.json")
    save_profile(UserProfile(account_type="tfsa", tfsa_usd=15_000.0, risk_budget_usd=300.0, core_holdings={}), prof_path)

    res = build_unified_portfolio(
        profile_path=prof_path,
        crypto_profile_path=str(tmp_path / "missing_crypto_profile.json"),
        own_picks_db=str(tmp_path / "missing_picks.db"),
        paper_trades_db=str(tmp_path / "missing_paper.db"),
        journal_db=str(jdb),
        crypto_paper_db=str(tmp_path / "missing_crypto.db"),
        ohlcv_db=str(tmp_path / "missing_ohlcv.db"),
        chain_archive_db=str(tmp_path / "missing_chain.db"),
        include_cached_wallet=False,
    )
    cap = res["capital"]
    assert cap["crypto_desk_usd"] == 0.0
    assert cap["total_capital_usd"] == 15_000.0
    assert res["heat"]["combined_risk_usd"] == 3000.0
    assert res["heat"]["combined_heat_pct"] == 20.0


def test_compute_portfolio_heat_counts_open_equity_journal_rows(tmp_path: Path) -> None:
    jdb = tmp_path / "journal.db"
    con = sqlite3.connect(jdb)
    con.execute(
        "CREATE TABLE decisions (id INTEGER PRIMARY KEY, asset_class TEXT, symbol TEXT, status TEXT, "
        "max_risk_usd REAL, stop_px REAL)"
    )
    con.executemany(
        "INSERT INTO decisions (asset_class, symbol, status, max_risk_usd, stop_px) VALUES (?,?,?,?,?)",
        [
            ("equity", "NVDA", "open", 600.0, 120.0),
            ("equity", "SPY", "closed", 500.0, 500.0),
            ("crypto", "BTC", "open", 400.0, 90000.0),
        ],
    )
    con.commit()
    con.close()

    prof_path = str(tmp_path / "profile.json")
    save_profile(UserProfile(account_type="tfsa", tfsa_usd=15_000.0, risk_budget_usd=300.0), prof_path)

    with_journal = compute_portfolio_heat(
        profile_path=prof_path,
        own_picks_db=str(tmp_path / "no_picks.db"),
        paper_db=str(tmp_path / "no_paper.db"),
        ohlcv_db=str(tmp_path / "no_ohlcv.db"),
        journal_db=str(jdb),
    )
    assert with_journal["journal_risk_usd"] == 600.0
    assert with_journal["total_heat_usd"] == 600.0
    assert with_journal["heat_pct"] == 4.0
    assert with_journal["open_journal_count"] == 1

    without_journal = compute_portfolio_heat(
        profile_path=prof_path,
        own_picks_db=str(tmp_path / "no_picks.db"),
        paper_db=str(tmp_path / "no_paper.db"),
        ohlcv_db=str(tmp_path / "no_ohlcv.db"),
        journal_db="",
    )
    assert without_journal["total_heat_usd"] == 0.0


def test_position_heatmap_read_formats_decimal_shocks_and_single_leg_guidance() -> None:
    analysis: Dict[str, Any] = {
        "ticker": "SPY",
        "structure_name": "Long Call",
        "spot": 600.0,
        "tfsa_legal": True,
        "legs": [{"option_type": "call", "strike": 620.0, "qty": 1}],
        "max_risk_usd": 950.0,
        "max_profit_usd": 1e9,
        "breakevens": [629.5],
        "delta_dollars": 16800.0,
        "theta_per_day_usd": -4.2,
        "vega_per_1pct_usd": 18.0,
        "grid_price_shocks": [-0.15, 0.0, 0.15],
        "grid_iv_shocks": [-0.30, 0.0, 0.30],
        "grid_pnl": [
            [-950.0, -300.0, 1200.0],
            [-900.0, 0.0, 1500.0],
            [-800.0, 400.0, 1900.0],
        ],
    }
    read = build_position_heatmap_read(analysis, profile=UserProfile(risk_budget_usd=300.0))
    assert "NARROW WIDTH" not in read["stance"]
    assert "LOWER COST STRIKE" in read["stance"]
    assert "wing width" not in read["course_of_action"]["primary"].lower()
    joined = " ".join(
        read["what_you_see"]
        + [f"{f.get('reading', '')} {f.get('detail', '')}" for f in read["factors"]]
    )
    assert "-15% spot" in joined and "-30% IV" in joined
    assert "+0% spot" not in joined
    assert "+-$" not in joined


def test_compare_vehicles_populates_pop_mkt_alongside_pop_view() -> None:
    view = DetailedView(
        symbol="SPY",
        direction="BULLISH",
        target_move_pct=0.08,
        horizon_days=30,
        vol_mult=1.0,
        risk_budget_usd=300.0,
        account_type="taxable",
    )
    rows = compare_vehicles(view, spot=600.0, iv=0.18, r=0.04)
    assert rows
    for row in rows:
        assert row.pop_mkt is not None
        assert 0.0 <= row.pop_mkt <= 1.0
    single_opt = next(r for r in rows if r.vehicle == "Single Option")
    assert single_opt.pop_mkt is not None
    assert single_opt.pop_mkt < single_opt.pop_view


def test_web_words_handles_all_caps_phrases_without_breaking_tickers(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    assert node is not None
    node_bin: str = node
    cases = [
        ("TIME EXIT DUE", 1),
        ("REBALANCE DUE", 1),
        ("LOCKED-STUDY GUARDRAIL:", 0),
        ("OVER RISK BUDGET · LOWER COST STRIKE", 0),
        ("COST", 1),
        ("NVDA", 1),
        ("ATM IV", 1),
        ("BTC LONG", 1),
    ]
    script = (
        "const vm=require('vm');const c={console,document:{},window:{}};"
        "vm.createContext(c);vm.runInContext("
        + json.dumps(WORDS_JS + ";globalThis.w=wordsIn;")
        + ",c);console.log(JSON.stringify("
        + json.dumps(cases)
        + ".map(([t,g])=>c.w(t,g))));"
    )
    f = tmp_path / "words.js"
    f.write_text(script, encoding="utf-8")
    proc = subprocess.run([node_bin, str(f)], capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(proc.stdout)
    assert out[0] == "Time exit due"
    assert out[1] == "Rebalance due"
    assert out[2] == "Locked-study guardrail:"
    assert out[3] == "Over risk budget · Lower cost strike"
    assert out[4] == "COST"
    assert out[5] == "NVDA"
    assert out[6] == "ATM IV"
    assert out[7] == "BTC long"


def test_crypto_web_backoff_stops_offline_refresh_loop() -> None:
    calls = 0

    class FailingDesk:
        last = None
        paper_db = ":memory:"

        def clock(self) -> float:
            return 1_760_000_000.0

        def refresh(self, *, force: bool = False) -> None:
            nonlocal calls
            calls += 1
            raise DeskError("Offline network error")

    app = CryptoWebApp(
        desk=FailingDesk(),  # type: ignore[arg-type]
        run_async=lambda fn: fn(),
    )
    first = app.overview()
    assert calls == 1
    assert first["refreshing"] is False
    assert "Offline" in first["error"]

    # Immediate subsequent overview() polls must respect cooldown instead of re-triggering refresh
    second = app.overview()
    assert calls == 1
    assert second["refreshing"] is False

    # Explicit force=True (Scan now button) still bypasses cooldown
    app.start_refresh(force=True)
    assert calls == 2


def test_polymarket_filters_near_zero_lottery_noise() -> None:
    raw = [
        {
            "question": "Will Karim Bouamrane win the 2027 French presidential election?",
            "bestBid": 0.001, "bestAsk": 0.002, "volume24hr": 1_391_400,
            "endDate": "2027-04-19T00:00:00Z",
        },
        {
            "question": "Will the Fed increase interest rates by 25 bps after the January 2027 meeting?",
            "bestBid": 0.87, "bestAsk": 0.88, "volume24hr": 460_000,
            "endDate": "2027-01-28T00:00:00Z",
        },
        {
            "question": "Will the Fed hold rates with 99.5% certainty?",
            "bestBid": 0.99, "bestAsk": 1.00, "volume24hr": 300_000,
            "endDate": "2027-01-28T00:00:00Z",
        },
    ]
    parsed = parse_polymarket_macro(raw, today=dt.date(2026, 12, 28))
    assert len(parsed) == 1
    assert "increase interest rates by 25 bps" in parsed[0]["question"]

    cached = [
        {"question": "Will Karim Bouamrane win the 2027 French presidential election?", "prob_pct": 0.1, "end_date": "2027-04-19"},
        {"question": "Will Trump veto the chip export bill?", "prob_pct": 4.5, "end_date": "2027-04-01"},
    ]
    usable = usable_policy_markets(cached, saved="2026-12-28T18:00:00Z", on=dt.date(2026, 12, 28))
    assert [m["question"] for m in usable] == ["Will Trump veto the chip export bill?"]


def test_svg_spacing_helpers_present() -> None:
    assert "const W = 270, H = 88, pL = 36, pR = 20, pT = 20, pB = 22;" in UI_KIT_JS
    assert "const FAN_FONT = 10.5, FAN_CHAR = FAN_FONT * 0.72, FAN_GAP = 13;" in FAN_JS
