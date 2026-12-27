"""Unit, DB-integration, and Node.js UI tests for Options Path Forensics & Pre-Trade Thesis Lock (Phase 1)."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src import fill_experiment as fe
from src import options_forensics as ofor
from src import own_picks as op
from src.paper_manager import PaperManager
from src.structure import staging
from src.utils import bs_delta, bs_gamma, bs_price, bs_theta, bs_vega
from src.web_terminal import TERMINAL_HTML


def _bs_quote(
    opt_type: str,
    spot: float,
    strike: float,
    snap_date: str,
    expiration: str,
    iv: float,
    *,
    spread: float = 0.04,
    rfr: float = ofor.DEFAULT_RFR,
    omit_greeks: bool = False,
) -> Dict[str, Any]:
    dte = max(1, (dt.date.fromisoformat(expiration) - dt.date.fromisoformat(snap_date)).days)
    t_yr = dte / 365.0
    px = float(bs_price(opt_type, spot, strike, t_yr, rfr, iv))
    bid = max(0.02, round(px - spread / 2.0, 4))
    ask = round(bid + spread, 4)
    return {
        "snap_date": snap_date,
        "type": opt_type,
        "strike": strike,
        "bid": bid,
        "ask": ask,
        "iv": iv,
        "delta": None if omit_greeks else float(bs_delta(opt_type, spot, strike, t_yr, rfr, iv)),
        "gamma": None if omit_greeks else float(bs_gamma(spot, strike, t_yr, rfr, iv)),
        "theta": None if omit_greeks else float(bs_theta(opt_type, spot, strike, t_yr, rfr, iv)),
        "vega": None if omit_greeks else float(bs_vega(spot, strike, t_yr, rfr, iv)),
        "spot": spot,
    }


def _seed_chain_db(db_path: Path, snap_rows: List[Dict[str, Any]], followup_rows: List[Dict[str, Any]] = ()) -> None:
    from src.chain_archive import ensure_db

    ensure_db(str(db_path))
    con = sqlite3.connect(str(db_path))
    try:
        for tbl, rows in (("chain_snapshots", snap_rows), ("chain_followups", list(followup_rows))):
            for r in rows:
                con.execute(
                    f"INSERT OR REPLACE INTO {tbl} "
                    "(symbol, snap_date, contract, type, strike, expiration, bid, ask, iv, delta, gamma, theta, vega, spot) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        r["symbol"], r["snap_date"], r["contract"], r["type"], r["strike"], r["expiration"],
                        r["bid"], r["ask"], r["iv"], r["delta"], r["gamma"], r["theta"], r["vega"], r["spot"],
                    ),
                )
        con.commit()
    finally:
        con.close()


def test_reconstruct_short_put_mfe_mae_counterfactual_and_greek_split() -> None:
    exp = "2027-01-15"
    strike = 550.0
    # Synthetic path: entry 2026-11-25 (51 DTE), dips on 11-27 (MAE), rallies on 12-04 (>50% TP!),
    # then pulls back before actual exit on 12-10.
    schedule = [
        ("2026-11-25", 575.0, 0.24),
        ("2026-11-27", 562.0, 0.27),  # adverse spot drop + IV spike -> MAE
        ("2026-12-01", 580.0, 0.22),
        ("2026-12-04", 595.0, 0.19),  # strong rally + IV crush -> MFE & triggers 50% TP!
        ("2026-12-10", 574.0, 0.22),  # gave back part of gains before closing
    ]
    qmap = {d: _bs_quote("put", s, strike, d, exp, iv) for d, s, iv in schedule}
    entry_mid = 0.5 * (qmap["2026-11-25"]["bid"] + qmap["2026-11-25"]["ask"])
    exit_mid = 0.5 * (qmap["2026-12-10"]["bid"] + qmap["2026-12-10"]["ask"])
    realized = round((entry_mid - exit_mid) * 100.0, 2)

    trade = {
        "entry_id": 11,
        "date": "2026-11-25 15:45:00",
        "exit_date": "2026-12-10 15:45:00",
        "ticker": "SPY",
        "expiration": exp,
        "strike": strike,
        "type": "put",
        "entry_price": entry_mid,
        "exit_price": exit_mid,
        "quantity": 1.0,
        "strategy_name": "Short Put",
        "status": "CLOSED",
        "pnl_usd": realized,
        "thesis_note": "Rich VRP near gamma flip",
        "setup_tag": "VOL_VRP",
        "chart_read_stance": "RICH VOL + PINNING GEX",
        "chart_read_interval": "CHAIN",
    }

    res = ofor.reconstruct_trade_forensics(trade, {(strike, "put"): qmap})
    assert res["path_available"] is True
    assert res["quote_days"] == 5
    assert res["mae_usd"] < 0.0 and res["mae_date"] == "2026-11-27"
    assert res["mfe_usd"] > 0.0 and res["mfe_date"] == "2026-12-04"
    assert res["mfe_usd"] > realized
    assert res["giveback_usd"] == pytest.approx(res["mfe_usd"] - realized, abs=0.05)
    assert res["edge_efficiency"] is not None and 0.0 < res["edge_efficiency"] < 1.0

    # Counterfactual should trigger 50% TP on 2026-12-04 and beat the later actual exit
    cf = res["counterfactual"]
    assert cf["available"] is True
    assert cf["trigger"] == "50% TP"
    assert cf["date"] == "2026-12-04"
    assert cf["delta_vs_actual_usd"] > 0.0

    # Greek attribution on synthetic Black-Scholes path: theta > 0 (short put), vega > 0 (IV fell 24->22),
    # and components sum exactly to path_pnl_usd with small Taylor residual.
    gk = res["greeks_pnl"]
    assert gk["available"] is True and gk["steps"] == 4
    assert gk["theta_usd"] > 0.0
    assert gk["vega_usd"] > 0.0
    total_parts = gk["delta_usd"] + gk["gamma_usd"] + gk["theta_usd"] + gk["vega_usd"] + gk["residual_usd"]
    assert total_parts == pytest.approx(gk["path_pnl_usd"], abs=0.05)
    assert abs(gk["residual_usd"]) < 0.25 * max(50.0, abs(gk["path_pnl_usd"]) + abs(res["mae_usd"]))
    assert res["thesis_note"] == "Rich VRP near gamma flip"
    assert res["setup_tag"] == "VOL_VRP"
    assert res["chart_read_stance"] == "RICH VOL + PINNING GEX"


def test_bull_put_spread_skips_missing_or_one_sided_quotes_and_uses_followups(tmp_path: Path) -> None:
    paper_db = tmp_path / "paper.db"
    chain_db = tmp_path / "chain.db"
    cfg_path = tmp_path / "cfg.json"
    cfg_path.write_text("{}", encoding="utf-8")

    exp = "2027-01-15"
    # Bull put 550 / 525, logged 2026-11-25, closed 2026-12-28 (after 21-DTE = 2026-12-25)
    s_days = [
        ("2026-11-25", 570.0, 0.22),
        ("2026-12-02", 568.0, 0.23),  # one-sided zero bid on long leg -> MUST be skipped, never filled!
        ("2026-12-10", 571.0, 0.22),  # in chain_snapshots
        ("2026-12-24", 572.0, 0.21),  # in chain_followups (22 DTE)
        ("2026-12-26", 571.5, 0.21),  # in chain_followups (20 DTE -> triggers 21 DTE exit!)
    ]
    snap_rows: List[Dict[str, Any]] = []
    fup_rows: List[Dict[str, Any]] = []
    entry_credit = 0.0
    exit_debit = 0.0
    for d, sp, iv in s_days:
        qs = _bs_quote("put", sp, 550.0, d, exp, iv, omit_greeks=(d == "2026-12-10"))
        ql = _bs_quote("put", sp, 525.0, d, exp, iv + 0.02)
        if d == "2026-11-25":
            entry_credit = 0.5 * (qs["bid"] + qs["ask"]) - 0.5 * (ql["bid"] + ql["ask"])
        if d == "2026-12-26":
            exit_debit = 0.5 * (qs["bid"] + qs["ask"]) - 0.5 * (ql["bid"] + ql["ask"])
        if d == "2026-12-02":
            ql["bid"] = 0.0  # invalid one-sided quote
        target = snap_rows if d <= "2026-12-10" else fup_rows
        for k, q in ((550.0, qs), (525.0, ql)):
            target.append({"symbol": "SPY", "contract": f"SPY_{exp}_P_{int(k)}", "expiration": exp, **q})

    _seed_chain_db(chain_db, snap_rows, fup_rows)

    pm = PaperManager(db_path=str(paper_db), config_path=str(cfg_path))
    ok = pm.log_trade({
        "date": "2026-11-25 15:45:00",
        "ticker": "SPY",
        "expiration": exp,
        "strike": 550.0,
        "long_strike": 525.0,
        "type": "put",
        "entry_price": entry_credit,
        "net_credit": entry_credit,
        "spread_width": 25.0,
        "max_loss_usd": (25.0 - entry_credit) * 100.0,
        "strategy_name": "Bull Put",
        "quality_score": 0.0,
        "allow_untradeable": True,
        "allow_unaffordable": True,
        "allow_unsized": True,
        "thesis_note": "O1 wide 60-120d SPY bull put",
        "setup_tag": "o1_bull_put",
        "chart_read_stance": "PINNING GEX",
        "chart_read_interval": "CHAIN",
    })
    assert ok is True

    # Also log a legacy trade from 2026-04-16 with NO archive quotes in window
    ok_old = pm.log_trade({
        "date": "2026-04-16 15:45:00",
        "ticker": "AAPL",
        "expiration": "2026-05-15",
        "strike": 200.0,
        "type": "put",
        "entry_price": 2.50,
        "strategy_name": "Short Put",
        "quality_score": 0.0,
        "allow_untradeable": True,
        "allow_unaffordable": True,
        "allow_unsized": True,
    })
    assert ok_old is True

    con = sqlite3.connect(str(paper_db))
    con.execute(
        "UPDATE trades SET status='CLOSED', exit_date='2026-12-28 15:45:00', exit_price=?, pnl_usd=? WHERE ticker='SPY'",
        (exit_debit + 0.30, round((entry_credit - (exit_debit + 0.30)) * 100.0, 2)),
    )
    con.execute(
        "UPDATE trades SET status='CLOSED', exit_date='2026-04-28 15:45:00', exit_price=1.50, pnl_usd=100.0 WHERE ticker='AAPL'"
    )
    con.commit()
    con.close()

    rep = ofor.build_options_forensics(paper_db=str(paper_db), chain_db=str(chain_db))
    assert rep["available"] is True
    assert rep["total_closed"] == 2
    assert rep["reconstructed_count"] == 1
    assert rep["missing_quotes_count"] == 1
    assert rep["chain_archive_range"] == ["2026-11-25", "2026-12-26"]

    by_tk = {t["ticker"]: t for t in rep["trades"]}
    spy = by_tk["SPY"]
    assert spy["path_available"] is True
    # 5 days seeded, 1 skipped because bid=0.0 -> exactly 4 valid quote days (including chain_followups!)
    assert spy["quote_days"] == 4
    assert "2026-12-02" not in [p["date"] for p in spy["path_points"]]
    assert "2026-12-26" in [p["date"] for p in spy["path_points"]]
    assert spy["counterfactual"]["available"] is True
    assert spy["counterfactual"]["trigger"] in ("50% TP", "21 DTE")
    assert spy["greeks_pnl"]["available"] is True  # even with omit_greeks on 12-10, BS fallback from IV+spot works!
    assert spy["thesis_note"] == "O1 wide 60-120d SPY bull put"
    assert spy["setup_tag"] == "O1_BULL_PUT"
    assert spy["chart_read_stance"] == "PINNING GEX"

    aapl = by_tk["AAPL"]
    assert aapl["path_available"] is False
    assert aapl["mfe_usd"] is None and aapl["mae_usd"] is None
    assert aapl["counterfactual"]["available"] is False
    assert aapl["greeks_pnl"]["available"] is False


def test_thesis_lock_persistence_in_own_picks_fills_and_staging(tmp_path: Path) -> None:
    # 1. Legacy own_picks.db migration + thesis lock storage
    picks_db = str(tmp_path / "own_picks.db")
    con = sqlite3.connect(picks_db)
    con.executescript(
        """
        CREATE TABLE picks (
            pick_id INTEGER PRIMARY KEY AUTOINCREMENT,
            date TEXT NOT NULL, ticker TEXT NOT NULL, asset_class TEXT NOT NULL DEFAULT 'stock',
            side TEXT NOT NULL DEFAULT 'LONG', entry_price REAL NOT NULL, shares REAL NOT NULL DEFAULT 1.0,
            stop_price REAL, target_price REAL, playbook_id TEXT NOT NULL DEFAULT 'discretionary',
            exit_date TEXT, exit_price REAL, status TEXT NOT NULL DEFAULT 'OPEN', notes TEXT DEFAULT ''
        );
        """
    )
    con.close()

    pid = op.log_equity_pick(
        "NVDA",
        130.0,
        shares=10.0,
        stop_price=121.0,
        playbook_id="equity_pullback",
        thesis_note="RSI(2) pullback to 50d SMA in FAVOR XLK",
        setup_tag="pullback",
        chart_read_stance="BULLISH PULLBACK",
        chart_read_interval="3M",
        db_path=picks_db,
    )
    rows = op.list_equity_picks(db_path=picks_db)
    assert len(rows) == 1 and rows[0]["pick_id"] == pid
    assert rows[0]["thesis_note"] == "RSI(2) pullback to 50d SMA in FAVOR XLK"
    assert rows[0]["setup_tag"] == "PULLBACK"
    assert rows[0]["chart_read_stance"] == "BULLISH PULLBACK"
    assert rows[0]["chart_read_interval"] == "3M"

    # 2. Real fills DB thesis lock storage via record_desk_real_fill
    fills_db = str(tmp_path / "fills.db")
    f_res = staging.record_desk_real_fill(
        {
            "broker": "ibkr",
            "ticker": "SPY",
            "structure": "O1 Bull Put 550/525",
            "side": "SELL",
            "bid": 2.40,
            "ask": 2.60,
            "limit_posted": 2.48,
            "filled": True,
            "fill_price": 2.48,
            "thesis_note": "Patient limit inside k<=0.35",
            "setup_tag": "O1_BULL_PUT",
            "chart_read_stance": "RICH VOL + PINNING GEX",
            "chart_read_interval": "CHAIN",
        },
        fills_db=fills_db,
    )
    assert f_res["ok"] is True
    con_f = sqlite3.connect(fills_db)
    con_f.row_factory = sqlite3.Row
    frow = dict(con_f.execute("SELECT * FROM real_fills WHERE fill_id=?", (f_res["fill_id"],)).fetchone())
    con_f.close()
    assert frow["thesis_note"] == "Patient limit inside k<=0.35"
    assert frow["setup_tag"] == "O1_BULL_PUT"
    assert frow["chart_read_stance"] == "RICH VOL + PINNING GEX"
    assert frow["chart_read_interval"] == "CHAIN"

    # 3. Staging ticket preserves supplied Chart Read stance & infers default setup tag
    prof_path = str(tmp_path / "profile.json")
    tkt = staging.build_trade_staging_ticket(
        {
            "asset_type": "option",
            "ticker": "SPY",
            "strategy": "O1 Bull Put",
            "spot": 580.0,
            "is_credit": True,
            "tfsa_legal": False,
            "mid_price": 2.50,
            "bid": 2.40,
            "ask": 2.60,
            "max_risk_usd": 1200.0,
            "expiration": (dt.date.today() + dt.timedelta(days=85)).isoformat(),
            "strike": 550.0,
            "long_strike": 525.0,
            "opt_type": "put",
            "thesis_note": "Wide 60-120d put credit",
            "chart_read_stance": "RICH VOL + PINNING GEX",
            "chart_read_interval": "CHAIN",
            "chart_read_tone": "good",
        },
        profile_path=prof_path,
        own_picks_db=picks_db,
        paper_db=str(tmp_path / "no_paper.db"),
        fills_db=fills_db,
        ohlcv_db=str(tmp_path / "no_ohlcv.db"),
    )
    tl = tkt["thesis_lock"]
    assert tl["thesis_note"] == "Wide 60-120d put credit"
    assert tl["setup_tag"] == "O1_BULL_PUT"
    assert tl["chart_read_stance"] == "RICH VOL + PINNING GEX"
    assert tl["chart_read_interval"] == "CHAIN"
    assert tkt["strike"] == 550.0 and tkt["long_strike"] == 525.0


DESK_NODE_RUNNER = r"""
const fs = require('fs');
const vm = require('vm');
const script = fs.readFileSync(process.argv[2], 'utf8');
const sampleOf = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));

const noop = () => {};
const fakeEl = () => ({
  innerHTML: '', textContent: '', value: '', className: '', checked: false, style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop },
  setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [],
  focus: noop, blur: noop, showModal: noop, close: noop, open: false,
});
const byId = {};
const ctx = {
  console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent,
  setTimeout: () => 0, clearTimeout: noop, setInterval: () => 0, clearInterval: noop, requestAnimationFrame: noop,
  innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' },
  URLSearchParams,
  document: {
    readyState: 'complete',
    documentElement: { setAttribute: noop, getAttribute: () => 'dark' },
    body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop },
    getElementById: id => (byId[id] || (byId[id] = fakeEl())),
    createElement: () => fakeEl(),
    querySelector: () => fakeEl(),
    querySelectorAll: () => [],
    addEventListener: noop,
  },
  addEventListener: noop,
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(script, ctx);

// 1. Render Options Path Forensics HTML with reconstructed & missing-quote trades
const html = ctx.renderOptionsForensicsHtml(sampleOf);
for (const tok of [
  'Closed Options', 'Median MFE / MAE', '50%TP / 21DTE CF', 'Approximate', 'Delta', 'Theta', 'Vega',
  '50% TP', 'VOL_VRP', 'RICH VOL + PINNING GEX', 'Rich VRP near gamma flip', 'No archived quotes', '<svg',
]) {
  if (!html.includes(tok)) throw new Error('Options Forensics HTML missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in Options Forensics HTML: ' + html.match(/.{40}(NaN|undefined).{40}/));

// 2. Empty state renders cleanly
const emptyHtml = ctx.renderOptionsForensicsHtml({ total_closed: 0, trades: [] });
if (!emptyHtml.includes('No closed paper option trades')) throw new Error('Empty forensics state missing');

// 3. Staging modal thesis lock population & Chart Read auto-attach
ctx.fetch = () => Promise.resolve({
  ok: true,
  json: () => Promise.resolve({
    ok: true,
    ticket: {
      ticker: 'SPY', asset_type: 'option', strategy: 'O1 Bull Put', tfsa_legal: false,
      is_credit: true, side: 'SELL', spot: 580, expiration: '2027-02-19', strike: 550, long_strike: 525,
      opt_type: 'put', mid: 2.5, bid: 2.4, ask: 2.6, gates: [], sizing: { qty: 1, fits_cap: true, note: '1 contract' },
      ladder: { p_mid: 2.5, step1_label: 'Step 1', step2_label: 'Step 2', abort_label: 'Abort' },
      broker_ticket: 'SELL 1x SPY', o1_verdict: { needed: 20, filled: 2, attempts: 3 },
      thesis_lock: {
        thesis_note: 'Wide put credit in pinning GEX',
        setup_tag: 'O1_BULL_PUT',
        chart_read_stance: 'RICH VOL + PINNING GEX',
        chart_read_interval: 'CHAIN',
        chart_read_tone: 'good',
      },
    },
  }),
});
ctx.openStageTicket({ ticker: 'SPY', asset_type: 'option' }).then(() => {
  if (byId['tm-thesis'].value !== 'Wide put credit in pinning GEX') throw new Error('tm-thesis not set');
  if (byId['tm-setup'].value !== 'O1_BULL_PUT') throw new Error('tm-setup not set');
  if (!byId['tm-cr-badge'].innerHTML.includes('RICH VOL + PINNING GEX')) throw new Error('tm-cr-badge missing stance');
  if (byId['tm-log-paper-btn'].textContent !== '+ Paper Log Option') throw new Error('tm-log-paper-btn label mismatch');
  console.log('ok');
}).catch(err => { console.error(err); process.exit(1); });
"""


def test_options_forensics_and_thesis_lock_render_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    for tok in ("b-opt-forensics", "tm-thesis", "tm-setup", "tm-cr-badge", "lg-thesis", "lg-setup", "lg-cr-badge"):
        assert tok in TERMINAL_HTML, f"Missing {tok} in TERMINAL_HTML"

    sample_of = {
        "available": True,
        "total_closed": 2,
        "reconstructed_count": 1,
        "missing_quotes_count": 1,
        "chain_archive_range": ["2026-11-25", "2026-12-11"],
        "summary": {
            "realized_pnl_usd": 220.0,
            "median_mfe_usd": 310.0,
            "median_mae_usd": -140.0,
            "median_edge_efficiency": 0.71,
            "giveback_total_usd": 90.0,
            "cf_count": 1,
            "cf_total_pnl_usd": 280.0,
            "cf_actual_matched_pnl_usd": 220.0,
            "cf_delta_total_usd": 60.0,
            "cf_triggers": {"50% TP": 1, "21 DTE": 0, "ACTUAL_EXIT": 0},
            "greeks_count": 1,
            "total_delta_usd": 85.0,
            "total_gamma_usd": -12.0,
            "total_theta_usd": 115.0,
            "total_vega_usd": 40.0,
            "total_residual_usd": -8.0,
        },
        "trades": [
            {
                "entry_id": 11,
                "ticker": "SPY",
                "strategy_name": "Short Put",
                "strikes_label": "-550P",
                "entry_date": "2026-11-25",
                "exit_date": "2026-12-10",
                "expiration": "2027-01-15",
                "realized_pnl_usd": 220.0,
                "path_available": True,
                "quote_days": 5,
                "mfe_usd": 310.0,
                "mae_usd": -140.0,
                "edge_efficiency": 0.71,
                "counterfactual": {"available": True, "trigger": "50% TP", "date": "2026-12-04", "dte": 42, "pnl_usd": 280.0, "delta_vs_actual_usd": 60.0},
                "greeks_pnl": {"available": True, "steps": 4, "delta_usd": 85.0, "gamma_usd": -12.0, "theta_usd": 115.0, "vega_usd": 40.0, "residual_usd": -8.0, "path_pnl_usd": 220.0},
                "path_points": [{"date": "2026-11-25", "pnl_usd": 0}, {"date": "2026-11-27", "pnl_usd": -140}, {"date": "2026-12-04", "pnl_usd": 310}, {"date": "2026-12-10", "pnl_usd": 220}],
                "thesis_note": "Rich VRP near gamma flip",
                "setup_tag": "VOL_VRP",
                "chart_read_stance": "RICH VOL + PINNING GEX",
                "note": "5 archived quote day(s)",
            },
            {
                "entry_id": 2,
                "ticker": "AAPL",
                "strategy_name": "Short Put",
                "strikes_label": "-200P",
                "entry_date": "2026-04-16",
                "exit_date": "2026-04-28",
                "expiration": "2026-05-15",
                "realized_pnl_usd": 100.0,
                "path_available": False,
                "quote_days": 0,
                "mfe_usd": None,
                "mae_usd": None,
                "edge_efficiency": None,
                "counterfactual": {"available": False},
                "greeks_pnl": {"available": False},
                "path_points": [],
                "note": "No archived quotes in window",
            },
        ],
    }

    js_file = tmp_path / "desk.js"
    js_file.write_text(TERMINAL_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    data_file = tmp_path / "of.json"
    data_file.write_text(json.dumps(sample_of), encoding="utf-8")
    runner = tmp_path / "run.js"
    runner.write_text(DESK_NODE_RUNNER, encoding="utf-8")
    res = subprocess.run([node, str(runner), str(js_file), str(data_file)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
