"""Unit, guardrail, HTTP route, and Node.js UI tests for Unified Cross-Desk Portfolio (Phase 3)."""
from __future__ import annotations

import datetime as dt
import json
import math
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk.wallet import WalletPosition, WalletSnapshot
from src.decision_hub.web_page import DECIDE_HTML
from src.portfolio_unified import (
    JOINT_CRISIS_SCENARIOS,
    build_unified_portfolio,
    compute_rolling_btc_spy_correlation,
)
from src.web_terminal import TERMINAL_HTML


def _build_fixture_dbs(tmp_path: Path) -> Dict[str, str]:
    """Create isolated synthetic OHLCV, chain_archive, own_picks, paper_trades, crypto_paper & market DBs."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2026-06-01", periods=110)
    # Correlated SPY, NVDA (~1.6x beta), SGOV (0 beta), BTC (~0.75 corr with SPY, ~2.2x beta)
    z_mkt = rng.normal(0.0, 0.01, size=len(dates))
    z_btc = 0.78 * z_mkt + math.sqrt(1.0 - 0.78 ** 2) * rng.normal(0.0, 0.01, size=len(dates))
    r_spy = z_mkt
    r_nvda = 1.6 * z_mkt + rng.normal(0.0, 0.006, size=len(dates))
    r_sgov = np.full(len(dates), 0.00015)
    r_btc = 2.4 * z_btc
    r_eth = 1.25 * r_btc + rng.normal(0.0, 0.008, size=len(dates))

    spy_px = 500.0 * np.exp(np.cumsum(r_spy))
    nvda_px = 120.0 * np.exp(np.cumsum(r_nvda))
    sgov_px = 100.0 * np.exp(np.cumsum(r_sgov))
    btc_px = 80_000.0 * np.exp(np.cumsum(r_btc))
    eth_px = 3_000.0 * np.exp(np.cumsum(r_eth))

    # 1. equity_ohlcv.db (intentionally give SPY a deliberately split-adjusted close != chain spot to test guardrail!)
    ohlcv_db = str(tmp_path / "equity_ohlcv.db")
    con = sqlite3.connect(ohlcv_db)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, open REAL, high REAL, low REAL, close REAL, volume REAL)")
    for i, d in enumerate(dates):
        ds = d.strftime("%Y-%m-%d")
        con.execute("INSERT INTO ohlcv VALUES (?,?,?,?,?,?,?)", ("SPY", ds, spy_px[i], spy_px[i], spy_px[i], spy_px[i], 1e6))
        con.execute("INSERT INTO ohlcv VALUES (?,?,?,?,?,?,?)", ("NVDA", ds, nvda_px[i], nvda_px[i], nvda_px[i], nvda_px[i], 1e6))
        con.execute("INSERT INTO ohlcv VALUES (?,?,?,?,?,?,?)", ("SGOV", ds, sgov_px[i], sgov_px[i], sgov_px[i], sgov_px[i], 1e6))
    con.commit()
    con.close()

    # 2. crypto_market.db (1d perp_candles for BTC & ETH)
    cr_mkt_db = str(tmp_path / "crypto_market.db")
    con = sqlite3.connect(cr_mkt_db)
    con.execute("CREATE TABLE perp_candles (coin TEXT, interval TEXT, open_time_ms INTEGER, close REAL)")
    for i, d in enumerate(dates):
        ms = int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
        con.execute("INSERT INTO perp_candles VALUES ('BTC','1d',?,?)", (ms, float(btc_px[i])))
        con.execute("INSERT INTO perp_candles VALUES ('ETH','1d',?,?)", (ms, float(eth_px[i])))
    con.commit()
    con.close()

    # 3. chain_archive.db (valid two-sided Bull Put on SPY with unadjusted spot = 550.0)
    chain_db = str(tmp_path / "chain_archive.db")
    con = sqlite3.connect(chain_db)
    con.execute(
        """
        CREATE TABLE chain_snapshots (
            snap_date TEXT, symbol TEXT, expiration TEXT, opt_type TEXT, strike REAL,
            spot REAL, bid REAL, ask REAL, iv REAL, delta REAL, gamma REAL, theta REAL, vega REAL
        )
        """
    )
    con.execute(
        "INSERT INTO chain_snapshots VALUES ('2026-11-01','SPY','2026-12-04','put',530.0,550.0,4.20,4.40,0.20,-0.28,0.010,-0.08,0.55)"
    )
    con.execute(
        "INSERT INTO chain_snapshots VALUES ('2026-11-01','SPY','2026-12-04','put',520.0,550.0,2.10,2.30,0.22,-0.16,0.007,-0.05,0.38)"
    )
    con.commit()
    con.close()

    # 4. own_picks.db (open NVDA long pick)
    picks_db = str(tmp_path / "own_picks.db")
    con = sqlite3.connect(picks_db)
    con.execute(
        """
        CREATE TABLE picks (
            pick_id INTEGER PRIMARY KEY, date TEXT, ticker TEXT, asset_class TEXT, side TEXT,
            entry_price REAL, shares REAL, stop_price REAL, target_price REAL, playbook_id TEXT, status TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO picks VALUES (1,'2026-11-01','NVDA','stock','LONG',?,20.0,?,150.0,'equity_pullback','OPEN')",
        (float(nvda_px[-1]), float(nvda_px[-1]) * 0.92),
    )
    con.commit()
    con.close()

    # 5. paper_trades.db (open SPY Bull Put 530/520)
    opts_db = str(tmp_path / "paper_trades.db")
    con = sqlite3.connect(opts_db)
    con.execute(
        """
        CREATE TABLE trades (
            id INTEGER PRIMARY KEY, ticker TEXT, strategy_name TEXT, expiration TEXT, opt_type TEXT,
            strike REAL, long_strike REAL, spot_price REAL, entry_price REAL, quantity REAL,
            entry_iv REAL, max_loss_usd REAL, status TEXT
        )
        """
    )
    con.execute(
        "INSERT INTO trades VALUES (1,'SPY','Bull Put Spread','2026-12-04','put',530.0,520.0,550.0,2.05,1,0.20,795.0,'OPEN')"
    )
    con.commit()
    con.close()

    # 6. crypto_paper.db (1 open desk BTC long + 1 locked shadow ETH position that MUST be ignored!)
    cr_paper_db = str(tmp_path / "crypto_paper.db")
    con = sqlite3.connect(cr_paper_db)
    con.execute(
        """
        CREATE TABLE positions (
            id INTEGER PRIMARY KEY, book TEXT, kind TEXT, coin TEXT, side TEXT, status TEXT,
            qty REAL, entry_px REAL, last_mark_px REAL, stop_px REAL, liq_px REAL,
            margin_usd REAL, spot_qty REAL, spot_entry_px REAL, last_spot_px REAL,
            planned_risk_usd REAL, leverage REAL
        )
        """
    )
    con.execute(
        "INSERT INTO positions VALUES (1,'desk','leverage','BTC','long','open',0.05,80000.0,80000.0,76000.0,70000.0,800.0,0,NULL,NULL,200.0,5.0)"
    )
    # Shadow book row MUST NEVER be counted in portfolio exposure or heat
    con.execute(
        "INSERT INTO positions VALUES (2,'shadow','leverage','ETH','long','open',100.0,3000.0,3000.0,2500.0,2000.0,50000.0,0,NULL,NULL,50000.0,5.0)"
    )
    con.commit()
    con.close()

    # 7. Profiles
    tfsa_prof = tmp_path / "tfsa_profile.json"
    tfsa_prof.write_text(
        json.dumps({
            "tfsa_usd": 15000.0,
            "taxable_usd": 5000.0,
            "risk_budget_usd": 500.0,
            "max_portfolio_heat_pct": 10.0,
            "core_holdings": {"SPY": 10.0, "SGOV": 50.0},
        }),
        encoding="utf-8",
    )
    cr_prof = tmp_path / "crypto_profile.json"
    cr_prof.write_text(
        json.dumps({
            "bankroll_usd": 10000.0,
            "max_portfolio_heat_pct": 10.0,
        }),
        encoding="utf-8",
    )

    return {
        "ohlcv_db": ohlcv_db,
        "cr_mkt_db": cr_mkt_db,
        "chain_db": chain_db,
        "picks_db": picks_db,
        "opts_db": opts_db,
        "cr_paper_db": cr_paper_db,
        "tfsa_prof": str(tfsa_prof),
        "cr_prof": str(cr_prof),
    }


def test_rolling_btc_spy_correlation_regimes() -> None:
    rng = np.random.default_rng(7)
    idx = [f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}" for i in range(100)]
    r_spy = rng.normal(0.0, 0.01, size=100)
    r_btc_pos = 0.85 * r_spy + 0.52 * rng.normal(0.0, 0.01, size=100)
    r_btc_neg = -0.80 * r_spy + 0.60 * rng.normal(0.0, 0.01, size=100)
    s_spy = pd.Series(500.0 * np.exp(np.cumsum(r_spy)), index=idx)
    c_pos = compute_rolling_btc_spy_correlation(s_spy, pd.Series(80000.0 * np.exp(np.cumsum(r_btc_pos)), index=idx))
    c_neg = compute_rolling_btc_spy_correlation(s_spy, pd.Series(80000.0 * np.exp(np.cumsum(r_btc_neg)), index=idx))

    assert c_pos["corr_30d"] is not None and c_pos["corr_30d"] > 0.45
    assert c_pos["corr_90d"] is not None and c_pos["corr_90d"] > 0.55
    assert c_pos["regime"] in ("TIGHT_COUPLING", "MODERATE_COUPLING")
    assert c_neg["corr_90d"] is not None and c_neg["corr_90d"] < -0.45
    assert c_neg["regime"] == "INVERSE_HEDGE"

    empty = compute_rolling_btc_spy_correlation(pd.Series(dtype=float), pd.Series(dtype=float))
    assert empty["corr_30d"] is None and empty["regime"] == "UNAVAILABLE"


def test_unified_portfolio_four_sleeves_greeks_heat_and_crisis_shocks(tmp_path: Path) -> None:
    fx = _build_fixture_dbs(tmp_path)

    # Inject a read-only HL wallet snapshot with an ETH long position & hourly funding carry
    wallet = WalletSnapshot(
        status="LIVE",
        note="test live",
        asof_ms=1762000000000,
        address="0x" + "1" * 40,
        account_value_usd=8000.0,
        open_risk_usd=300.0,
        positions=(
            WalletPosition(
                coin="ETH", side="long", size=1.0, entry_px=3000.0, mark_px=3000.0,
                value_usd=3000.0, unrealized_pnl_usd=0.0, return_on_equity=0.0,
                leverage=4.0, margin_mode="isolated", margin_used_usd=750.0,
                liq_px=2700.0, liq_dist_frac=0.10, alert_level="DANGER",
                funding_received_usd=0.0, hourly_carry_usd=-0.50,
                stop_px=2700.0, stop_coverage_frac=1.0, risk_to_stop_usd=300.0, flags=(),
            ),
        ),
    )

    out = build_unified_portfolio(
        profile_path=fx["tfsa_prof"],
        crypto_profile_path=fx["cr_prof"],
        ohlcv_db=fx["ohlcv_db"],
        chain_archive_db=fx["chain_db"],
        own_picks_db=fx["picks_db"],
        paper_trades_db=fx["opts_db"],
        crypto_paper_db=fx["cr_paper_db"],
        crypto_market_db=fx["cr_mkt_db"],
        crypto_intraday_dir=str(tmp_path / "no_intraday"),
        journal_db=str(tmp_path / "no_journal.db"),
        wallet_snapshot=wallet,
        include_cached_wallet=False,
        asof_date=dt.date(2026, 11, 2),
    )

    # 1. All 4 sleeves aggregated, AND shadow book row strictly excluded!
    assert out["sleeves"]["tfsa_core"]["count"] == 2
    assert out["sleeves"]["equity_picks"]["count"] == 1
    assert out["sleeves"]["options"]["count"] == 1
    assert out["sleeves"]["crypto"]["count"] == 2  # 1 desk paper BTC + 1 HL wallet ETH (shadow ignored!)
    assert out["capital"]["wallet_status"] == "LIVE"
    assert out["capital"]["crypto_desk_usd"] == pytest.approx(8000.0)
    assert out["capital"]["total_capital_usd"] == pytest.approx(28000.0)

    # 2. Cash ETF (SGOV) has beta 0, SPY has beta 1, Bull Put uses archived chain spot 550 (not OHLCV!)
    by_lbl = {p["symbol"] + ":" + p["sleeve"]: p for p in out["positions"]}
    assert by_lbl["SGOV:tfsa_core"]["beta_to_spy"] == 0.0
    assert by_lbl["SGOV:tfsa_core"]["spy_beta_delta_usd"] == 0.0
    opt_pos = by_lbl["SPY:options"]
    assert opt_pos["spot"] == pytest.approx(550.0)
    assert opt_pos["source"] == "paper_trades:chain_archive:2026-11-01"
    # Bull Put = short -0.28 put + long -0.16 put => net delta = +0.12 -> positive Δ$, positive Θ$, negative Vega$
    assert opt_pos["delta_usd"] > 0
    assert opt_pos["theta_day_usd"] > 0
    assert opt_pos["vega_1pct_usd"] < 0
    assert opt_pos["gamma_1pct_usd"] < 0

    # 3. Portfolio Greeks & crypto funding carry split
    g = out["greeks"]
    assert g["spy_beta_delta_usd"] > 0
    assert g["options_theta_day_usd"] > 0
    assert g["crypto_carry_day_usd"] == pytest.approx(-12.0)  # -0.50/hr * 24
    assert g["vega_1pct_usd"] < 0

    # 4. Rolling 30d/90d BTC-SPY correlation & correlation-adjusted combined heat
    assert out["correlation"]["corr_30d"] is not None and out["correlation"]["corr_30d"] > 0.3
    assert out["correlation"]["corr_90d"] is not None and out["correlation"]["corr_90d"] > 0.5
    h = out["heat"]
    assert h["naive_sum_risk_usd"] == pytest.approx(h["equity_tactical_risk_usd"] + h["crypto_tactical_risk_usd"], abs=0.05)
    # With positive correlation < 1, combined risk sits strictly between max(R_eq, R_cr) and R_eq + R_cr
    assert max(h["equity_tactical_risk_usd"], h["crypto_tactical_risk_usd"]) < h["combined_risk_usd"] <= h["naive_sum_risk_usd"]
    assert h["status"] in ("COOL", "NORMAL", "ELEVATED", "HOT")

    # 5. Exact 4 Joint Crisis Scenarios
    assert len(out["scenarios"]) == 4
    sc_by_id = {s["id"]: s for s in out["scenarios"]}
    assert set(sc_by_id.keys()) == {s.id for s in JOINT_CRISIS_SCENARIOS}
    # Crash (-7% SPY / +15 VIX / -15% BTC) loses across all long sleeves AND triggers liquidation on tight ETH/BTC longs
    crash = sc_by_id["crisis_7_15_15"]
    assert crash["total_pnl_usd"] < sc_by_id["pullback_3_5_7"]["total_pnl_usd"] < 0
    assert crash["options_pnl_usd"] < 0
    assert crash["liq_breach_count"] >= 1  # BTC liq 70k (-12.5%) & ETH liq 2700 (-10%) both breach on -15% BTC!
    # Rally (+5% SPY / -4 VIX / +12% BTC) profits strongly across sleeves
    rally = sc_by_id["rally_5_m4_12"]
    assert rally["total_pnl_usd"] > 0 and rally["options_pnl_usd"] > 0 and rally["crypto_pnl_usd"] > 0
    # Vol crush (+1% SPY / -5 VIX / +2% BTC) benefits short-vega Bull Put!
    assert sc_by_id["crush_1_m5_2"]["options_pnl_usd"] > 0


def test_decide_http_route_and_node_ui_for_both_pages(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fx = _build_fixture_dbs(tmp_path)
    sample = build_unified_portfolio(
        profile_path=fx["tfsa_prof"],
        crypto_profile_path=fx["cr_prof"],
        ohlcv_db=fx["ohlcv_db"],
        chain_archive_db=fx["chain_db"],
        own_picks_db=fx["picks_db"],
        paper_trades_db=fx["opts_db"],
        crypto_paper_db=fx["cr_paper_db"],
        crypto_market_db=fx["cr_mkt_db"],
        crypto_intraday_dir=str(tmp_path / "no_intraday"),
        journal_db=str(tmp_path / "no_journal.db"),
        include_cached_wallet=False,
        asof_date=dt.date(2026, 11, 2),
    )

    # Verify /decide HTTP route
    from src.decision_hub.web import DecisionWebApp
    import src.portfolio_unified as pu_mod

    monkeypatch.setattr(pu_mod, "build_unified_portfolio", lambda **kwargs: sample)
    app = DecisionWebApp()
    rep = app.handle("GET", "/decide/api/unified-portfolio", headers={"Host": "127.0.0.1:8000"})
    assert rep is not None and rep.status == 200
    parsed = json.loads(rep.body.decode("utf-8"))
    assert len(parsed["scenarios"]) == 4
    assert "spy_beta_delta_usd" in parsed["greeks"]

    # Verify HTML markers exist on both /decide and /desk
    for tok in ('id="h-xheat"', 'unified-portfolio', 'renderUnifiedPortfolioHtml', 'paintUnifiedHeatBadge'):
        assert tok in DECIDE_HTML, f"Missing {tok} in DECIDE_HTML"
        assert tok in TERMINAL_HTML, f"Missing {tok} in TERMINAL_HTML"
    assert 'id="tb-xheat"' in TERMINAL_HTML and 'id="b-unified"' in TERMINAL_HTML

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    pfile = tmp_path / "unified.json"
    pfile.write_text(json.dumps(sample), encoding="utf-8")

    # 1. Test /decide JS rendering (Unified Card + Header Badge)
    decide_js = tmp_path / "decide.js"
    decide_js.write_text(DECIDE_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    decide_runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const u = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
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
ctx.__S.unifiedPortfolio = u;
ctx.paintUnifiedHeatBadge(byId['h-xheat'] || (byId['h-xheat'] = fakeEl()), u);
const html = ctx.unifiedPortfolioCardHtml();
for (const tok of ['Unified Cross-Desk Portfolio Greeks', 'SPY-Beta Net Δ$', 'Net Θ$ / Day', 'Net Vega$ / 1% IV', 'Net Gamma$ / 1%', 'SPY -7% / VIX +15 / BTC -15%', 'SPY +5% / VIX -4 / BTC +12%', 'BTC–SPY Corr']) {
  if (!html.includes(tok)) throw new Error('/decide unified card missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in /decide unified card');
if (!byId['h-xheat'].textContent.includes('X-HEAT')) throw new Error('/decide header badge not updated');
console.log('decide_ok');
"""
    dr = tmp_path / "run_decide.js"
    dr.write_text(decide_runner, encoding="utf-8")
    r1 = subprocess.run([node, str(dr), str(decide_js), str(pfile)], capture_output=True, text=True)
    assert r1.returncode == 0, r1.stderr[-2000:]
    assert "decide_ok" in r1.stdout

    # 2. Test /desk JS rendering (Tab 4 Book + Header Badge + Topbar Pill)
    desk_js = tmp_path / "desk.js"
    desk_js.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    desk_runner = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const u = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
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
ctx.renderDeskUnifiedPortfolio(u);
const html = byId['b-unified'].innerHTML;
for (const tok of ['SPY-Beta Net Δ$', 'SPY -3% / VIX +5 / BTC -7%', 'SPY -7% / VIX +15 / BTC -15%', 'SPY +1% / VIX -5 / BTC +2%', 'TFSA Core', 'Options Book']) {
  if (!html.includes(tok)) throw new Error('/desk unified card missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in /desk unified card');
if (!byId['h-xheat'].textContent.includes('X-HEAT')) throw new Error('/desk h-xheat not updated');
if (!byId['tb-xheat'].textContent.includes('X-HEAT')) throw new Error('/desk tb-xheat not updated');
console.log('desk_ok');
"""
    dk = tmp_path / "run_desk.js"
    dk.write_text(desk_runner, encoding="utf-8")
    r2 = subprocess.run([node, str(dk), str(desk_js), str(pfile)], capture_output=True, text=True)
    assert r2.returncode == 0, r2.stderr[-2000:]
    assert "desk_ok" in r2.stdout
