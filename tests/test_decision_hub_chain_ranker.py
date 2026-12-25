"""Offline tests for `/decide` SVI Market-Implied Outcome Distribution, Full-Chain Contract Ranker,
and Hyperliquid Crypto Structure Ranker.

Zero network calls; never touches `data/` or any LOCKED forward-study database.
"""
from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest
from scipy.stats import norm

from src.chain_archive import ensure_db
from src.decision_hub.chain_loader import load_equity_option_quotes
from src.decision_hub.chain_ranker import rank_crypto_structures, rank_equity_chain
from src.decision_hub.engine import DecisionHub
from src.decision_hub.journal import normalize_journal_vehicle
from src.decision_hub.market_odds import (
    HONEST_MARKET_ODDS_LABEL,
    analyze_equity_market_odds,
    fit_chain_svi_densities,
    summarize_expiry_surface,
)
from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price, build_equity_scenario_matrix
from src.decision_hub.web_page import DECIDE_HTML
from src.profile import UserProfile
from src.topdown.best_action import ActionCard, BestActionBundle
from src.topdown.hub import DiscoveryHub
from src.topdown.lenses import LensContext
from src.topdown.macro import MacroSnapshot
from src.topdown.sectors import SectorBoard


def _bs_delta(opt_type: str, spot: float, strike: float, T: float, r: float, sigma: float) -> float:
    d1 = (math.log(spot / strike) + (r + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    return float(norm.cdf(d1)) if opt_type == "call" else float(norm.cdf(d1) - 1.0)


def _synth_chain_rows(
    symbol: str,
    snap_date: str,
    spot: float,
    expirations: List[Tuple[int, float, float]],  # (dte, atm_iv, skew_slope)
    *,
    include_bad_rows: bool = True,
) -> List[Tuple[Any, ...]]:
    """Generate clean, arbitrage-free SVI-like two-sided option quotes across multiple expirations."""
    ref_dt = dt.date.fromisoformat(snap_date)
    rows: List[Tuple[Any, ...]] = []
    # Dense strikes spanning ~0.82*spot to 1.18*spot regardless of stock price
    step = max(2.5, round((spot * 0.025) / 2.5) * 2.5)
    base_k = round(spot / step) * step
    strikes = [base_k + i * step for i in range(-7, 8) if base_k + i * step > 0]

    for dte, atm_iv, skew_slope in expirations:
        exp_str = (ref_dt + dt.timedelta(days=dte)).isoformat()
        T = dte / 365.0
        for k in strikes:
            log_m = math.log(k / spot)
            # Smooth quadratic smile with realistic put skew
            iv = max(0.08, min(1.50, atm_iv - skew_slope * log_m + 0.35 * (log_m ** 2)))
            for ot in ("call", "put"):
                mid = bs_option_price(ot, spot, k, T, RISK_FREE_RATE, iv)
                if mid < 0.15:
                    continue
                half_sp = max(0.02, round(mid * 0.012, 2))  # ~2.4% tight spread
                bid = max(0.02, round(mid - half_sp, 2))
                ask = round(mid + half_sp, 2)
                delta = _bs_delta(ot, spot, k, T, RISK_FREE_RATE, iv)
                rows.append((
                    symbol, snap_date, f"{symbol}{exp_str.replace('-', '')}{ot[0].upper()}{int(k)}",
                    ot, float(k), exp_str, bid, ask, 50, 50, round(iv, 4), round(delta, 4),
                    0.01, -0.05, 0.25, 0.05, 2000, 350, snap_date, float(spot),
                    f"{snap_date}T19:00:00Z", "cboe",
                ))
        if include_bad_rows and dte >= 21:
            # Add one-sided (zero bid), low-OI, and extreme-spread contracts to test rejection ledger
            rows.append((
                symbol, snap_date, f"{symbol}{exp_str}C999_ZERO", "call", float(base_k + step),
                exp_str, 0.0, 2.50, 0, 10, atm_iv, 0.45, 0.01, -0.04, 0.2, 0.03,
                500, 10, snap_date, float(spot), f"{snap_date}T19:00:00Z", "cboe",
            ))
            rows.append((
                symbol, snap_date, f"{symbol}{exp_str}C_LOWOI", "call", float(base_k + 0.5 * step),
                exp_str, 4.90, 5.10, 5, 5, atm_iv, 0.48, 0.01, -0.04, 0.2, 0.03,
                4, 1, snap_date, float(spot), f"{snap_date}T19:00:00Z", "cboe",
            ))
            rows.append((
                symbol, snap_date, f"{symbol}{exp_str}C_WIDE", "call", float(base_k - 0.5 * step),
                exp_str, 4.00, 6.00, 10, 10, atm_iv, 0.55, 0.01, -0.04, 0.2, 0.03,
                800, 20, snap_date, float(spot), f"{snap_date}T19:00:00Z", "cboe",
            ))
    return rows


def _make_equity_hub(symbol: str, spot: float, snap_date: str) -> DiscoveryHub:
    end = dt.date.fromisoformat(snap_date)
    dates: List[str] = []
    cur = end - dt.timedelta(days=400)
    while len(dates) < 260:
        if cur.weekday() < 5 and cur <= end:
            dates.append(cur.isoformat())
        cur += dt.timedelta(days=1)
        if cur > end:
            break
    # Ensure last date == snap_date
    if not dates or dates[-1] != snap_date:
        dates.append(snap_date)
    n = len(dates)
    rng = np.random.default_rng(20261202)
    rets = rng.normal(0.0005, 0.018, size=n - 1)
    closes = np.empty(n, dtype=float)
    closes[-1] = spot
    for i in range(n - 2, -1, -1):
        closes[i] = closes[i + 1] / math.exp(float(rets[i]))
    vols = np.full(n, 20_000_000.0, dtype=float)
    ohlcv = {symbol: (dates, closes, vols), "SPY": (dates, closes * 4.0, vols)}
    return DiscoveryHub(
        built_at=f"{snap_date}T19:00Z",
        macro=MacroSnapshot(vol={}, spy={}),
        board=SectorBoard(as_of=snap_date, rows=[]),
        lenses=[],
        ctx=LensContext(ohlcv=ohlcv, board=SectorBoard(as_of=snap_date, rows=[]), snapshot=None),
        ohlcv=ohlcv,
    )


def _write_chain_db(tmp_path: Path, rows: List[Tuple[Any, ...]], name: str = "chain.db") -> str:
    db = str(tmp_path / name)
    ensure_db(db)
    with sqlite3.connect(db) as con:
        con.executemany(
            "INSERT INTO chain_snapshots (symbol, snap_date, contract, type, strike, expiration, bid, ask, "
            "bid_size, ask_size, iv, delta, gamma, theta, vega, rho, open_interest, volume, last_trade_time, "
            "spot, snapshot_ts, source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            rows,
        )
        con.commit()
    return db


def test_svi_market_odds_extracts_mode_ranges_skew_and_event_inflation(tmp_path: Path) -> None:
    snap = "2026-12-02"
    spot = 150.0
    rows = _synth_chain_rows(
        "NVDA", snap, spot,
        # 14 DTE front inflated (earnings in 10d), 45 DTE clean, 90 DTE clean
        expirations=[(14, 0.62, 0.25), (45, 0.40, 0.28), (90, 0.39, 0.24)],
        include_bad_rows=False,
    )
    ch_db = _write_chain_db(tmp_path, rows)
    bundle = load_equity_option_quotes("NVDA", direction="bull", horizon_days=30, chain_db=ch_db, today=dt.date(2026, 12, 2))
    assert bundle["by_exp_calls"] and bundle["by_exp_puts"]

    mo = analyze_equity_market_odds(
        symbol="NVDA",
        spot_px=spot,
        rv20=0.35,
        direction="bull",
        horizon_days=30.0,
        stop_px=spot * 0.93,
        target_px=spot * 1.12,
        breakeven_px=spot * 1.05,
        by_exp_calls=bundle["by_exp_calls"],
        by_exp_puts=bundle["by_exp_puts"],
        earnings_days=10,
        quote_source="archived_chain",
        quote_as_of=snap,
    )
    assert mo["available"] is True
    assert mo["honest_label"] == HONEST_MARKET_ODDS_LABEL
    assert "not a directional forecast" in mo["honest_label"].lower()
    assert mo["fit_quality"] is not None and mo["fit_quality"] >= 0.50
    assert mo["target_dte"] == 45
    assert mo["mode_px"] is not None and 120.0 < mo["mode_px"] < 180.0
    assert mo["range_50"][0] < mo["median_px"] < mo["range_50"][1]
    assert mo["cone_1sigma"][0] < mo["range_50"][0] < mo["range_50"][1] < mo["cone_1sigma"][1]

    odds = mo["odds"]
    assert 0.0 < odds["p_target"] < odds["p_breakeven"] < odds["p_positive_move"] < 1.0
    assert 0.0 < odds["p_stop"] < 0.60

    iv_s = mo["iv_surface"]
    assert iv_s["iv_regime"] in ("FAIR", "RICH", "CHEAP")
    assert iv_s["skew_25d_vp"] is not None and iv_s["skew_25d_vp"] > 0.0
    # Front 14 DTE expiry must be flagged as earnings-inflated (both earnings_days=10 and IV kink)
    front_exp = mo["expirations"][0]
    assert front_exp["dte"] == 14 and front_exp["earnings_inflated"] is True
    assert front_exp["expiration"] in iv_s["earnings_inflated_expirations"]


def test_svi_market_odds_refuses_lognormal_fallback_and_thin_quotes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Empty chains -> strictly unavailable
    mo_empty = analyze_equity_market_odds(
        symbol="THIN", spot_px=100.0, rv20=0.30, direction="bull", horizon_days=21.0,
        stop_px=95.0, target_px=110.0, breakeven_px=103.0,
        by_exp_calls={}, by_exp_puts={},
    )
    assert mo_empty["available"] is False
    assert mo_empty["mode_px"] is None and mo_empty["odds"]["p_breakeven"] is None

    # 2. Only 3 strikes (too thin) -> strictly unavailable
    thin_calls = {
        "2027-01-15": [
            {"type": "call", "strike": k, "dte": 44, "bid": 2.0, "ask": 2.2, "mid": 2.1, "spread_bps": 950.0, "iv": 0.30}
            for k in (100.0, 105.0, 110.0)
        ]
    }
    mo_thin = analyze_equity_market_odds(
        symbol="THIN", spot_px=100.0, rv20=0.30, direction="bull", horizon_days=21.0,
        stop_px=95.0, target_px=110.0, breakeven_px=103.0,
        by_exp_calls=thin_calls, by_exp_puts={},
    )
    assert mo_thin["available"] is False
    assert "insufficient" in mo_thin["unavailable_reason"].lower()

    # 3. Forced lognormal_fallback from rnd_from_smile -> MUST NOT pass as SVI!
    from src.decision_hub import market_odds as mo_mod
    from src.probability_lab.rnd import Density

    def _fake_fallback(ks: Any, ivs: Any, T: float, S: float, r: float, confidence_out: Any = None, **_: Any) -> Density:
        if confidence_out is not None:
            confidence_out["source"] = "lognormal_fallback"
            confidence_out["fit_quality"] = 0.0
        grid = np.linspace(50.0, 150.0, 50)
        pdf = np.ones_like(grid) / (grid[-1] - grid[0])
        return Density(grid, pdf)

    monkeypatch.setattr(mo_mod, "rnd_from_smile", _fake_fallback)
    wide_puts = {
        "2027-01-15": [
            {"type": "put", "strike": k, "dte": 44, "bid": 2.0, "ask": 2.1, "mid": 2.05, "spread_bps": 480.0, "iv": 0.32}
            for k in (85.0, 90.0, 95.0)
        ]
    }
    wide_calls = {
        "2027-01-15": [
            {"type": "call", "strike": k, "dte": 44, "bid": 2.0, "ask": 2.1, "mid": 2.05, "spread_bps": 480.0, "iv": 0.30}
            for k in (100.0, 105.0, 110.0, 115.0)
        ]
    }
    mo_fb = analyze_equity_market_odds(
        symbol="FALLBACK", spot_px=100.0, rv20=0.30, direction="bull", horizon_days=21.0,
        stop_px=95.0, target_px=110.0, breakeven_px=103.0,
        by_exp_calls=wide_calls, by_exp_puts=wide_puts,
    )
    assert mo_fb["available"] is False
    assert "lognormal" in mo_fb["unavailable_reason"].lower()


def test_full_chain_ranker_filters_tfsa_taxable_and_renormalizes_without_svi(tmp_path: Path) -> None:
    snap = "2026-12-02"
    spot = 150.0
    rows = _synth_chain_rows(
        "NVDA", snap, spot,
        # 12 DTE (<21 rejected), 35 DTE earnings-inflated, 75 DTE clean, 105 DTE clean
        expirations=[(12, 0.48, 0.20), (35, 0.58, 0.25), (75, 0.36, 0.25), (105, 0.37, 0.22)],
        include_bad_rows=True,
    )
    ch_db = _write_chain_db(tmp_path, rows)
    bundle = load_equity_option_quotes("NVDA", direction="bull", horizon_days=14, chain_db=ch_db, today=dt.date(2026, 12, 2))
    assert bundle["chain_stats"]["dropped_one_sided"] >= 3

    svi_fits = fit_chain_svi_densities(by_exp_calls=bundle["by_exp_calls"], by_exp_puts=bundle["by_exp_puts"], spot_px=spot)
    surface = summarize_expiry_surface(
        by_exp_calls=bundle["by_exp_calls"], by_exp_puts=bundle["by_exp_puts"],
        spot_px=spot, earnings_days=20, svi_fits=svi_fits,
    )

    # TFSA run: spreads must be blocked & logged in rejections
    scen_tfsa = build_equity_scenario_matrix(
        symbol="NVDA", direction="bull", spot_px=spot, sigma_annual=0.38,
        horizon_days=14, risk_budget_usd=600.0, max_capital_usd=10_000.0,
        account_type="tfsa", broker="wealthsimple_usd",
        option_quote_long=bundle["long_option"], option_quote_spread=bundle["debit_vertical"],
        option_quote_bull_put=bundle["bull_put_spread"],
    )
    shares_v = next(v for v in scen_tfsa["vehicles"] if v["id"] == "shares")
    rk_tfsa, vehs_tfsa = rank_equity_chain(
        symbol="NVDA", direction="bull", spot_px=spot, chain_spot=spot, rv20=0.38,
        horizon_days=14, risk_budget_usd=600.0, max_capital_usd=10_000.0, target_dist_frac=None,
        account_type="tfsa", broker="wealthsimple_usd", comm=0.0,
        cols=scen_tfsa["columns"], ckpts=scen_tfsa["checkpoints"], shares_vehicle=shares_v,
        by_exp_calls=bundle["by_exp_calls"], by_exp_puts=bundle["by_exp_puts"],
        svi_fits=svi_fits, expiry_surface=surface, chain_stats=bundle["chain_stats"],
        legacy_long_quote=bundle["long_option"], legacy_debit_quote=bundle["debit_vertical"],
        legacy_bull_put_quote=bundle["bull_put_spread"],
    )
    assert rk_tfsa["available"] is True and rk_tfsa["has_real_options"] is True
    assert all(r["family"] in ("long_option", "shares") for r in rk_tfsa["ranked"])
    rej_codes = {r["code"] for r in rk_tfsa["rejections"]}
    assert {"one_sided_quotes", "dte_out_of_range", "low_oi", "wide_spread", "tfsa_spread_blocked"} <= rej_codes
    assert len(rk_tfsa["why_winner_won"]) >= 3
    assert vehs_tfsa
    # The score has never been tested against outcomes, so #1 is named for what it measures, not "best".
    assert rk_tfsa["ranked"][0]["role"].startswith("#1 Structure Score")
    assert not any("Best" in r["role"] for r in rk_tfsa["ranked"])
    assert "never been tested" in rk_tfsa["honest_note"] and "PROFITABILITY_FINDINGS" in rk_tfsa["honest_note"]

    # Taxable run: single-leg, debit vertical, and credit spread families are all ranked
    scen_tax = build_equity_scenario_matrix(
        symbol="NVDA", direction="bull", spot_px=spot, sigma_annual=0.38,
        horizon_days=14, risk_budget_usd=1500.0, max_capital_usd=25_000.0,
        account_type="taxable", broker="ibkr_canada",
        option_quote_long=bundle["long_option"], option_quote_spread=bundle["debit_vertical"],
        option_quote_bull_put=bundle["bull_put_spread"],
    )
    shares_tax = next(v for v in scen_tax["vehicles"] if v["id"] == "shares")
    rk_tax, _ = rank_equity_chain(
        symbol="NVDA", direction="bull", spot_px=spot, chain_spot=spot, rv20=0.38,
        horizon_days=14, risk_budget_usd=1500.0, max_capital_usd=25_000.0, target_dist_frac=0.10,
        account_type="taxable", broker="ibkr_canada", comm=0.65,
        cols=scen_tax["columns"], ckpts=scen_tax["checkpoints"], shares_vehicle=shares_tax,
        by_exp_calls=bundle["by_exp_calls"], by_exp_puts=bundle["by_exp_puts"],
        svi_fits=svi_fits, expiry_surface=surface, chain_stats=bundle["chain_stats"],
        legacy_long_quote=bundle["long_option"], legacy_debit_quote=bundle["debit_vertical"],
        legacy_bull_put_quote=bundle["bull_put_spread"],
    )
    fams_tax = {r["family"] for r in rk_tax["ranked"]}
    assert {"long_option", "debit_vertical", "credit_spread"} <= fams_tax

    # No-SVI renormalization check: scores remain finite 0..100 with svi_breakeven_prob=None
    rk_nosvi, _ = rank_equity_chain(
        symbol="NVDA", direction="bull", spot_px=spot, chain_spot=spot, rv20=0.38,
        horizon_days=14, risk_budget_usd=1500.0, max_capital_usd=25_000.0, target_dist_frac=None,
        account_type="taxable", broker="ibkr_canada", comm=0.65,
        cols=scen_tax["columns"], ckpts=scen_tax["checkpoints"], shares_vehicle=shares_tax,
        by_exp_calls=bundle["by_exp_calls"], by_exp_puts=bundle["by_exp_puts"],
        svi_fits={}, expiry_surface=surface, chain_stats=bundle["chain_stats"],
    )
    for r in rk_nosvi["ranked"]:
        assert r["svi_breakeven_prob"] is None
        assert r["svi_renormalized"] is True
        assert r["score_breakdown"]["svi_breakeven_odds"]["points"] is None
        sb = r["score_breakdown"]
        expected = round(
            (sb["execution_friction"]["points"] + sb["payoff_efficiency"]["points"]
             + sb["iv_term_value"]["points"] + sb["budget_account_fit"]["points"]) / 80.0 * 100.0,
            1,
        )
        assert r["score_total"] == pytest.approx(expected, abs=0.11)


def test_clicking_ranked_contract_updates_evaluate_and_preserves_trust_contract(tmp_path: Path) -> None:
    snap = "2026-12-02"
    spot = 150.0
    rows = _synth_chain_rows(
        "NVDA", snap, spot,
        expirations=[(45, 0.36, 0.25), (90, 0.37, 0.24)],
        include_bad_rows=False,
    ) + _synth_chain_rows(
        "SPY", snap, 600.0,
        expirations=[(45, 0.18, 0.30), (90, 0.19, 0.28)],
        include_bad_rows=False,
    )
    ch_db = _write_chain_db(tmp_path, rows)
    hub = _make_equity_hub("NVDA", spot, snap)
    # Also make SPY close exactly 600.0
    d_spy, _, v_spy = hub.ohlcv["SPY"]
    hub.ohlcv["SPY"] = (d_spy, np.full(len(d_spy), 600.0, dtype=float), v_spy)

    o1_best = BestActionBundle(
        as_of=snap, execution_window="MIDDAY", execution_note="Liquid midday",
        actions=[ActionCard("TAXABLE_OPTIONS", "TAXABLE_ONLY", "PROMISING", "SPY O1", "O1", "w", tickers=("SPY",))],
    )
    now_ts = dt.datetime(2026, 12, 2, 19, 0, tzinfo=dt.timezone.utc).timestamp()
    dh = DecisionHub(
        equity_hub_loader=lambda: hub,
        equity_best_loader=lambda _h: o1_best,
        crypto_desk_loader=lambda: None,
        profile_loader=lambda: UserProfile(
            broker="ibkr_canada", account_type="taxable", tfsa_usd=15_000.0, taxable_usd=100_000.0, risk_budget_usd=3_000.0
        ),
        exec_window_fn=lambda: {"window": "MIDDAY", "note": "Liquid midday"},
        ohlcv_db=None,
        chain_db=ch_db,
        dolt_db=str(tmp_path / "no_dolt.db"),
        journal_db=str(tmp_path / "journal.db"),
        pick_log_db=str(tmp_path / "picks.db"),
        clock=lambda: now_ts,
    )

    # 1. Discretionary NVDA search: surfaces SVI market_odds & chain_ranking, stays strictly PAPER_ONLY (C2)
    res = dh.evaluate_idea(symbol="NVDA", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05, account_type="taxable")
    assert res["market_odds"]["available"] is True
    assert res["chain_ranking"]["available"] is True and res["chain_ranking"]["has_real_options"] is True
    # The top-ranked contract is a credit spread sold below the usual swings, which the cost check turns red.
    assert res["gate"]["verdict"] == "RESIZE_OR_SWITCH"
    assert res["gate"]["order_ticket"]["mode"] == "HOLD"
    as_shares = dh.evaluate_idea(symbol="NVDA", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
                                 account_type="taxable", vehicle_id="shares")
    assert as_shares["gate"]["verdict"] == "PAPER_ONLY"
    assert "PAPER ONLY" in as_shares["gate"]["order_ticket"]["plain_text"]

    # 2. Clicking a runner-up ranked option updates selected_vehicle_id, matrix, ladder, ticket & breakeven odds
    ranked_opts = [r for r in res["chain_ranking"]["ranked"] if r["family"] != "shares"]
    assert len(ranked_opts) >= 2
    for opt_pick in ranked_opts[:3]:
        vid = opt_pick["vehicle_id"]
        res_sel = dh.evaluate_idea(
            symbol="NVDA", asset_class="equity", direction="bull", horizon_days=21, stop_pct=0.05,
            account_type="taxable", vehicle_id=vid,
        )
        assert res_sel["selected_vehicle_id"] == vid
        assert res_sel["gate"]["verdict"] in ("PAPER_ONLY", "RESIZE_OR_SWITCH", "PASS", "WAIT")
        assert res_sel["gate"]["verdict"] != "PROCEED"
        assert res_sel["gate"]["walk_away_ladder"]["available"] is True
        if res_sel["gate"]["verdict"] == "PAPER_ONLY":
            assert "PAPER ONLY" in res_sel["gate"]["order_ticket"]["plain_text"]
        else:
            assert res_sel["gate"]["order_ticket"]["mode"] == "HOLD"
        assert res_sel["market_odds"]["odds"]["p_breakeven"] is not None

    # 3. Journal normalizes dynamic ranked IDs cleanly
    assert normalize_journal_vehicle("rank_long_20270219_150c") == "long_option"
    assert normalize_journal_vehicle("rank_debit_20270219_150_160c") == "debit_vertical"
    assert normalize_journal_vehicle("rank_credit_20270219_140_135p") == "credit_spread"
    logged = dh.log_entry({
        "asset_class": "equity", "symbol": "NVDA", "direction": "bull",
        "vehicle": "rank_debit_20270219_150_160c", "source": "my_idea",
        "thesis_tag": "trend", "conviction": 2, "thesis": "Ranked debit spread test.",
        "entry_px": spot, "max_risk_usd": 300.0,
    })
    assert logged["row"]["vehicle"] == "debit_vertical"

    # 4. Registered SPY O1 bull put STILL reaches PROCEED, while discretionary SPY long call stays PAPER_ONLY
    res_o1 = dh.evaluate_idea(
        symbol="SPY", asset_class="equity", direction="bull", horizon_days=60, stop_pct=0.05,
        account_type="taxable", signal_id="spy_o1_bull_put",
    )
    assert res_o1["selected_vehicle_id"] == "bull_put_spread"
    assert res_o1["gate"]["verdict"] == "PROCEED"

    res_spy_call = dh.evaluate_idea(
        symbol="SPY", asset_class="equity", direction="bull", horizon_days=14, stop_pct=0.05,
        account_type="taxable", signal_id="spy_o1_bull_put", vehicle_id="long_option_90d",
    )
    assert res_spy_call["evidence"]["matches"] is False
    assert res_spy_call["evidence"]["ok_for_real_money"] is False
    assert res_spy_call["gate"]["verdict"] != "PROCEED"


def test_crypto_structure_ranker_ranks_spot_perp_deribit_and_why_block() -> None:
    def _sim(coin: str, *, side: str = "long", liq_trap: bool = False, funding_usd: float = -4.5, deribit: bool = False) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        sim = {
            "coin": coin,
            "rv20": 0.65,
            "primary": {
                "plan": {
                    "side": side,
                    "entry_px": 100.0,
                    "stop_px": 95.0 if side == "long" else 105.0,
                    "stop_dist_frac": 0.05,
                    "hold_hours": 72.0,
                    "risk_usd": 100.0,
                    "notional_usd": 2000.0,
                    "qty": 20.0,
                    "margin_usd": 400.0,
                    "leverage": 5.0 if not liq_trap else 15.0,
                    "max_safe_leverage": 6.0,
                    "liq_px": 81.0 if not liq_trap else 94.0,
                    "stop_to_liq_ratio": 3.8 if not liq_trap else 1.2,
                    "liq_trap": liq_trap,
                    "funding_apr_simple": -0.15 if funding_usd < 0 else 0.40,
                    "order_mode": "maker_alo",
                },
                "required_edge": {
                    "round_trip_fee_usd": 0.6,
                    "round_trip_slip_usd": 0.0,
                    "funding_cost_usd": funding_usd,
                    "funding_is_tailwind": funding_usd < 0.0,
                    "total_friction_usd": 0.6 + funding_usd,
                    "loss_at_stop_usd": 100.0,
                    "breakeven_px": 99.8 if funding_usd < 0 else 100.8,
                    "breakeven_move_frac": -0.002 if funding_usd < 0 else 0.008,
                    "breakeven_favorable_drift_pct": 0.005,
                },
            },
            "orderbook": {
                "available": True,
                "best_bid": 99.95,
                "best_ask": 100.05,
                "hazards": [],
                "maker_alo_suggestion": {
                    "suggested_px": 99.96,
                    "basis": "structural_shelf",
                    "note": "Rest Maker ALO $0.01 ahead of $1.2M structural bid shelf at $99.95.",
                },
            },
            "vehicles": {"available": deribit, "verdict": "DERIBIT_OPTION" if deribit else "PERP"},
        }
        vehicles: List[Dict[str, Any]] = []
        if side == "long":
            vehicles.append({
                "id": "spot_1x", "name": f"1x Spot {coin} (no leverage)",
                "capital_required_usd": 2000.0, "max_loss_usd": 101.6, "cost_usd": 1.6, "cost_drag_pct": 1.5,
                "breakeven_px": 100.08, "breakeven_move_frac": 0.0008,
            })
        vehicles.append({
            "id": "hl_perp", "name": f"Hyperliquid Perp ({sim['primary']['plan']['leverage']:.1f}x isolated)",
            "capital_required_usd": 400.0, "max_loss_usd": 100.0, "cost_usd": 0.6 + funding_usd,
            "cost_drag_pct": 2.0 if funding_usd < 0 else 12.0,
            "breakeven_px": sim["primary"]["required_edge"]["breakeven_px"],
            "breakeven_move_frac": sim["primary"]["required_edge"]["breakeven_move_frac"],
        })
        if deribit:
            vehicles.append({
                "id": "deribit_option", "name": f"Deribit {coin} 30D ATM Call",
                "capital_required_usd": 100.0, "max_loss_usd": 100.0, "cost_usd": 14.0, "cost_drag_pct": 11.0,
                "breakeven_px": 105.0, "breakeven_move_frac": 0.05, "chop_loss_usd": -14.0,
            })
        scen = {"symbol": coin, "vehicles": vehicles, "recommended_id": "deribit_option" if deribit else ("spot_1x" if liq_trap else "hl_perp")}
        return sim, scen

    # 1. SOL safe perp with funding tailwind: hl_perp #1, Deribit explicitly unavailable
    sim_sol, scen_sol = _sim("SOL", side="long", liq_trap=False, funding_usd=-4.5, deribit=False)
    rk_sol = rank_crypto_structures(sim_result=sim_sol, scenarios=scen_sol, direction="bull")
    assert rk_sol["best_vehicle_id"] == "hl_perp"
    deribit_row = next(r for r in rk_sol["ranked"] if r["vehicle_id"] == "deribit_option")
    assert deribit_row["available"] is False and "never fabricated" in deribit_row["unavailable_reason"].lower()
    why = rk_sol["best_structure_why"]
    assert "99.96" in why["maker_alo_placement"]
    assert "clear" in why["l2_clearance"].lower()
    assert "pays you" in why["funding_drag"].lower() and "72h" in why["funding_drag"]
    assert "break even" in why["breakeven_hurdle"].lower()
    assert "paper-only" in rk_sol["paper_only_note"].lower()

    # 2. LIQ_TRAP on long perp -> 1x Spot beats Perp
    sim_trap, scen_trap = _sim("HYPE", side="long", liq_trap=True, funding_usd=12.0, deribit=False)
    rk_trap = rank_crypto_structures(sim_result=sim_trap, scenarios=scen_trap, direction="bull")
    assert rk_trap["best_vehicle_id"] == "spot_1x"

    # 3. BTC with Deribit verdict -> Deribit Option ranks #1
    sim_btc, scen_btc = _sim("BTC", side="long", liq_trap=False, funding_usd=5.0, deribit=True)
    rk_btc = rank_crypto_structures(sim_result=sim_btc, scenarios=scen_btc, direction="bull")
    assert rk_btc["best_vehicle_id"] == "deribit_option"

    # 4. Bear/short -> 1x Spot unavailable
    sim_sh, scen_sh = _sim("ETH", side="short", liq_trap=False, funding_usd=-2.0, deribit=False)
    rk_sh = rank_crypto_structures(sim_result=sim_sh, scenarios=scen_sh, direction="bear")
    assert rk_sh["best_vehicle_id"] == "hl_perp"
    spot_row = next(r for r in rk_sh["ranked"] if r["vehicle_id"] == "spot_1x")
    assert spot_row["available"] is False


def test_decide_html_surfaces_market_odds_and_chain_ranker_panels() -> None:
    for token in (
        "Market-Implied Outcome Distribution (SVI)",
        "Contracts Ranked by Structure Score (untested)",
        "Best Structure &amp; Why",
        "Why #1 won",
        "Why rejected expiries &amp; strikes were skipped",
        "Maker ALO limit placement",
        "L2 wall / stop-sweep clearance",
        "PAPER_ONLY",
        "signal_id",
        ".rcard",
    ):
        assert token in DECIDE_HTML
