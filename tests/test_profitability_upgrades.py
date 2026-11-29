"""Comprehensive unit tests for the profitability audit & Bloomberg desk upgrades."""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pandas as pd


class TestPhase1PricingSizingAndExecution(unittest.TestCase):
    def test_bs_charm_put_sign_matches_finite_difference_with_dividends(self) -> None:
        from src.utils import bs_charm, bs_delta

        S, K, T, r, sigma, q = 500.0, 480.0, 0.25, 0.045, 0.20, 0.025
        eps = 1e-4
        # Charm = -d(Delta)/dT per calendar day (change in delta as 1 calendar day passes)
        d_now = float(bs_delta("put", S, K, T, r, sigma, q=q))
        d_later = float(bs_delta("put", S, K, T - eps, r, sigma, q=q))
        fd_charm_per_day = ((d_later - d_now) / eps) / 365.0
        analytic = float(bs_charm("put", S, K, T, r, sigma, q=q))
        self.assertAlmostEqual(analytic, fd_charm_per_day, places=4)

        # Array path must match scalar path
        arr = bs_charm(np.array(["put"]), np.array([S]), np.array([K]), np.array([T]), r, np.array([sigma]), q=q)
        self.assertAlmostEqual(float(arr[0]), analytic, places=6)

    def test_candidate_verdict_refuses_synthetic_quotes(self) -> None:
        from src.candidate_verdict import _legs_of

        bad = {"bid": 1.20, "ask": 1.30, "quote_source": "synthetic"}
        self.assertIsNone(_legs_of(bad))

        ok = {"bid": 1.20, "ask": 1.30, "quote_source": "cboe"}
        self.assertEqual(_legs_of(ok), [{"bid": 1.20, "ask": 1.30, "side": "buy"}])

    def test_opra_etf_calibration_allows_120d_for_spy_not_single_stocks(self) -> None:
        from src.cost_calibration import in_calibration

        self.assertTrue(in_calibration(90, symbol="SPY"))
        self.assertTrue(in_calibration(120, symbol="QQQ"))
        self.assertFalse(in_calibration(121, symbol="SPY"))
        self.assertFalse(in_calibration(90, symbol="AAPL"))
        self.assertTrue(in_calibration(67, symbol="AAPL"))
        self.assertFalse(in_calibration(68))

    def test_spread_scoring_reads_live_columns_and_computes_net_vega_noise(self) -> None:
        from src.spread_scoring import _apply_structure_ev, _atm_iv_lookup

        df_scored = pd.DataFrame(
            [
                {
                    "symbol": "SPY",
                    "expiration": "2027-02-19",
                    "type": "put",
                    "strike": 500.0,
                    "underlying": 500.0,
                    "impliedVolatility": 0.20,
                    "hv_30d": 0.16,
                    "hv_252d": 0.17,
                    "dividend_yield": 0.013,
                    "vega_dollar": 0.55,
                    "ev_gross_per_contract": -45.0,
                    "ev_cost_per_contract": 6.0,
                    "ev_per_contract": -51.0,
                    "dte": 82,
                },
                {
                    "symbol": "SPY",
                    "expiration": "2027-02-19",
                    "type": "put",
                    "strike": 480.0,
                    "underlying": 500.0,
                    "impliedVolatility": 0.23,
                    "bid": 4.20,
                    "ask": 4.30,
                    "hv_30d": 0.16,
                    "hv_252d": 0.17,
                    "dividend_yield": 0.013,
                    "vega_dollar": 48.0,
                    "ev_gross_per_contract": -55.0,
                    "ev_cost_per_contract": 8.0,
                    "ev_per_contract": -63.0,
                    "dte": 82,
                },
                {
                    "symbol": "SPY",
                    "expiration": "2027-02-19",
                    "type": "put",
                    "strike": 460.0,
                    "underlying": 500.0,
                    "impliedVolatility": 0.26,
                    "bid": 1.80,
                    "ask": 1.90,
                    "hv_30d": 0.16,
                    "hv_252d": 0.17,
                    "dividend_yield": 0.013,
                    "vega_dollar": 35.0,
                    "ev_gross_per_contract": -35.0,
                    "ev_cost_per_contract": 7.0,
                    "ev_per_contract": -42.0,
                    "dte": 82,
                },
            ]
        )
        atm_map = _atm_iv_lookup(df_scored)
        self.assertAlmostEqual(atm_map[("SPY", "2027-02-19")], 0.20, places=4)
        short_leg = df_scored.iloc[1].to_dict()
        long_leg = df_scored.iloc[2].to_dict()
        spread = {"symbol": "SPY", "expiration": "2027-02-19", "dte": 82}
        _apply_structure_ev(
            spread,
            [short_leg],
            [long_leg],
            config={"auto_log": {"spread_ev_vol_model": "report"}},
            atm_iv=atm_map[("SPY", "2027-02-19")],
        )
        self.assertIsNotNone(spread.get("ev_skew_adj_per_contract"))
        self.assertGreater(float(spread.get("ev_noise") or 0.0), 1.0)

    def test_walk_away_ladder_respects_max_concession_k_and_debit_spread_cost(self) -> None:
        from src.structure.execution_plan import build_walk_away_ladder

        # Credit spread with k cap 0.35 (mid 2.00, bid/cross 1.80 => half=0.20 => max drop 0.07 => 1.93)
        lad_cr = build_walk_away_ladder(
            structure="Bull Put",
            is_credit=True,
            p_mid=2.00,
            p_cross=1.80,
            ev_view_gross_per_share=None,
            max_concession_k=0.35,
        )
        self.assertAlmostEqual(lad_cr.p_walk, 1.93, places=2)

        # Debit option with no fabricated EV (ev_view_gross_per_share=None) caps by k<=0.35
        lad_db = build_walk_away_ladder(
            structure="Long Call",
            is_credit=False,
            p_mid=5.00,
            p_cross=5.40,
            ev_view_gross_per_share=None,
            max_concession_k=0.35,
        )
        self.assertAlmostEqual(lad_db.p_walk, 5.14, places=2)

    def test_broad_index_cluster_grouping_and_refuse_mode(self) -> None:
        from src.book_sizing import open_risk_breakdown, sector_open_risk_for

        cfg = json.loads(Path("config.json").read_text(encoding="utf-8"))
        ps_cfg = dict(cfg["position_sizing"])
        self.assertEqual(ps_cfg["cluster_cap_mode"], "refuse")
        ps_cfg["sizing_start_date"] = "2026-01-01"

        con = sqlite3.connect(":memory:")
        con.execute(
            """CREATE TABLE trades (
                entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                date TEXT, status TEXT, ticker TEXT, strategy_name TEXT,
                entry_price REAL, strike REAL, max_loss_usd REAL,
                spread_width REAL, net_credit REAL, quantity REAL, capital_at_risk REAL
            )"""
        )
        for tk, car in (("SPY", 500.0), ("QQQ", 400.0), ("IWM", 300.0)):
            con.execute(
                """INSERT INTO trades (date, status, ticker, strategy_name, entry_price,
                    strike, max_loss_usd, spread_width, net_credit, quantity, capital_at_risk)
                   VALUES ('2026-11-20', 'OPEN', ?, 'Bull Put', 2.0, 500, ?, 10, 2.0, 1, ?)""",
                (tk, car, car),
            )
        bd = open_risk_breakdown(con, ps_cfg)
        con.close()
        self.assertAlmostEqual(bd.by_sector.get("BROAD_INDEX", 0.0), 1200.0, places=2)
        self.assertAlmostEqual(float(sector_open_risk_for(bd, "SPY") or 0.0), 1200.0, places=2)


class TestPhase2OptionsEngine(unittest.TestCase):
    def test_analyze_custom_legs_delta_dollars_not_divided_by_100(self) -> None:
        from src.tui.options_engine import OptionLeg, analyze_custom_legs

        leg = OptionLeg(
            opt_type="call",
            side="BUY",
            strike=500.0,
            expiration="2027-01-15",
            dte=45,
            bid=12.0,
            ask=12.4,
            mid=12.2,
            iv=0.20,
            delta=0.52,
            theta=-0.12,
            open_interest=5000,
            volume=500,
            qty=1,
        )
        an = analyze_custom_legs("SPY", 500.0, [leg])
        # ~0.52 * 100 * $500 = ~$26,000 (previously divided by 100 -> ~$260)
        self.assertGreater(abs(an.delta_dollars), 15000.0)

    def test_filter_option_rows_clean_allows_earn_unknown_and_supports_covered_call(self) -> None:
        from src.tui.options_engine import OptionScanRow, SCAN_STRATEGIES, filter_option_rows

        keys = [k for _, k in SCAN_STRATEGIES]
        self.assertIn("surface", keys)
        self.assertIn("covered_call", keys)

        base = dict(
            ticker="AAPL",
            spot=200.0,
            strategy="Covered Call",
            strategy_key="covered_call",
            expiration="2027-01-15",
            dte=45,
            strikes_label="$215C",
            is_credit=True,
            mid_price=2.40,
            walk_away_limit=2.32,
            friction_pct=0.05,
            max_risk_usd=19760.0,
            max_profit_usd=1740.0,
            ror_pct=8.8,
            short_delta=0.25,
            iv_pct=24.0,
            iv_vs_rv=1.10,
            skew_vp=2.0,
            min_oi=1200,
            total_vol=300,
            tfsa_legal=True,
            evidence_badge="WATCHLIST",
        )
        r_unk = OptionScanRow(**base, risk_flags=("EARN_UNKNOWN",))
        r_imm = OptionScanRow(**base, risk_flags=("EARN_4D",))
        r_div = OptionScanRow(**base, risk_flags=("DIV_ASSIGN_RISK",))

        res = filter_option_rows([r_unk, r_imm, r_div], "cc tfsa clean")
        self.assertEqual(len(res), 1)
        self.assertEqual(res[0].risk_flags, ("EARN_UNKNOWN",))


class TestPhase3DiscoveryTaxAndProfile(unittest.TestCase):
    def test_tfsa_tax_no_double_counting_overlapping_ticker(self) -> None:
        from src.profile import UserProfile
        from src.tfsa_tax import compute_tfsa_safety_report

        prof = UserProfile(tfsa_usd=15000.0, core_holdings={"SPY": 10.0})
        core_alloc = [{"ticker": "SPY", "target_weight": 0.50}]
        picks = [{"ticker": "SPY", "status": "OPEN", "entry_price": 500.0, "shares": 10.0}]
        rep_with_overlap = compute_tfsa_safety_report(
            profile=prof, core_allocation=core_alloc, equity_picks=picks
        )
        rep_core_only = compute_tfsa_safety_report(
            profile=prof, core_allocation=core_alloc, equity_picks=[]
        )
        # SPY must appear once, not twice
        spy_rows = [b for b in rep_with_overlap.tax_drag_rows if b.ticker == "SPY"]
        self.assertEqual(len(spy_rows), 1)
        self.assertEqual(rep_with_overlap.total_tax_drag_usd_yr, rep_core_only.total_tax_drag_usd_yr)

    def test_wealthsimple_csv_sell_closes_open_pick_fifo(self) -> None:
        from src.own_picks import list_equity_picks
        from src.profile import import_wealthsimple_csv_text

        csv_body = (
            "transaction_date,activity_type,symbol,quantity,unit_price,currency,amount\n"
            "2026-11-10,BUY,NVDA,10,120.00,USD,-1200.00\n"
            "2026-11-20,SELL,NVDA,10,138.00,USD,1380.00\n"
        )
        with tempfile.TemporaryDirectory() as td:
            prof_p = os.path.join(td, "tfsa_profile.json")
            picks_db = os.path.join(td, "own_picks.db")
            res = import_wealthsimple_csv_text(
                csv_body,
                filename="ws_test.csv",
                profile_path=prof_p,
                own_picks_db=picks_db,
            )
            self.assertEqual(res["picks_logged"], 1)
            self.assertEqual(res["picks_closed"], 1)
            picks = list_equity_picks(db_path=picks_db)
            self.assertEqual(len(picks), 1)
            self.assertEqual(picks[0]["status"], "CLOSED")
            self.assertAlmostEqual(float(picks[0]["exit_price"]), 138.0, places=2)

    def test_insider_cache_filters_test_fixtures_and_stale_rows(self) -> None:
        from src.radar.playbooks import load_playbooks
        from src.radar.scanners import scan_cached_insider_clusters

        reg = load_playbooks()
        today = dt.date.today().isoformat()
        stale = (dt.date.today() - dt.timedelta(days=90)).isoformat()
        fake_cache = {
            "FIRST": {"as_of": today, "summary": {"n_buyers": 4, "buy_value": 500000, "score": 0.9}},
            "OLDCO": {"as_of": stale, "summary": {"n_buyers": 3, "buy_value": 500000, "score": 0.8}},
            "REALCO": {"as_of": today, "summary": {"n_buyers": 3, "buy_value": 500000, "score": 0.8, "label": "STRONG"}},
        }
        with tempfile.TemporaryDirectory() as td:
            cp = os.path.join(td, "insider_cache.json")
            Path(cp).write_text(json.dumps(fake_cache), encoding="utf-8")
            opps = scan_cached_insider_clusters(
                reg, {}, insider_json=cp, insider_db=os.path.join(td, "no_such.db")
            )
            tickers = [o.ticker for o in opps]
            self.assertEqual(tickers, ["REALCO"])


class TestPhase4StagingAndWebTerminal(unittest.TestCase):
    def test_staging_heat_ticket_fill_close_and_attribution_end_to_end(self) -> None:
        from src.profile import UserProfile, save_profile
        from src.structure.staging import (
            build_pnl_attribution,
            build_trade_staging_ticket,
            close_paper_option,
            compute_portfolio_heat,
            record_desk_real_fill,
        )

        with tempfile.TemporaryDirectory() as td:
            prof_p = os.path.join(td, "profile.json")
            picks_db = os.path.join(td, "picks.db")
            paper_db = os.path.join(td, "paper.db")
            fills_db = os.path.join(td, "fills.db")

            save_profile(
                UserProfile(tfsa_usd=15000.0, risk_budget_usd=300.0, max_portfolio_heat_pct=10.0),
                path=prof_p,
            )

            # Seed an open paper option expiring in 10 days (should trigger 21DTE_EXIT alert)
            exp_10d = (dt.date.today() + dt.timedelta(days=10)).isoformat()
            con = sqlite3.connect(paper_db)
            con.execute(
                """CREATE TABLE trades (
                    entry_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    date TEXT, ticker TEXT, strategy_name TEXT, expiration TEXT,
                    strike REAL, long_strike REAL, type TEXT, entry_price REAL,
                    quantity REAL, spread_width REAL, net_credit REAL,
                    max_loss_usd REAL, capital_at_risk REAL, status TEXT,
                    exit_price REAL, exit_date TEXT, pnl_usd REAL, pnl_pct REAL, exit_reason TEXT
                )"""
            )
            con.execute(
                """INSERT INTO trades (date, ticker, strategy_name, expiration, strike, long_strike,
                    type, entry_price, quantity, spread_width, net_credit, max_loss_usd,
                    capital_at_risk, status)
                   VALUES (?, 'SPY', 'Bull Put', ?, 550, 540, 'put', 2.00, 1, 10, 2.00, 800, 800, 'OPEN')""",
                (dt.date.today().isoformat(), exp_10d),
            )
            con.commit()
            con.close()

            heat = compute_portfolio_heat(profile_path=prof_p, own_picks_db=picks_db, paper_db=paper_db)
            self.assertAlmostEqual(heat["option_risk_usd"], 800.0, places=2)
            self.assertEqual(heat["open_option_count"], 1)
            self.assertIn("21DTE_EXIT", heat["open_options"][0]["exit_alert"])

            # Stage an option whose 1-contract risk ($1,200) exceeds $300 budget -> qty MUST be 0
            ticket = build_trade_staging_ticket(
                {
                    "asset_type": "option",
                    "ticker": "SPY",
                    "strategy": "Bull Put",
                    "is_credit": True,
                    "tfsa_legal": False,
                    "mid_price": 2.40,
                    "bid": 2.20,
                    "ask": 2.60,
                    "max_risk_usd": 1200.0,
                    "expiration": "2027-02-19",
                    "strikes_label": "550/535",
                },
                profile_path=prof_p,
                own_picks_db=picks_db,
                paper_db=paper_db,
                fills_db=fills_db,
            )
            self.assertEqual(ticket["sizing"]["qty"], 0)
            gate_codes = {g["code"] for g in ticket["gates"]}
            self.assertIn("CRA_TFSA_PROHIBITED", gate_codes)
            self.assertIn("OVER_RISK_CAP", gate_codes)

            # Log real fill with separate limit_posted, fill_price & wait_seconds
            fill_res = record_desk_real_fill(
                {
                    "broker": "ibkr",
                    "ticker": "SPY",
                    "structure": "O1 Bull Put 550/535",
                    "side": "SELL",
                    "bid": 2.20,
                    "ask": 2.60,
                    "limit_posted": 2.40,
                    "fill_price": 2.36,
                    "wait_seconds": 95,
                    "filled": True,
                },
                fills_db=fills_db,
            )
            self.assertTrue(fill_res["ok"])
            self.assertAlmostEqual(fill_res["realized_k"], 0.20, places=2)
            self.assertTrue(fill_res["within_o1_budget"])

            # Close paper option for 50% profit ($2.00 -> $1.00 => +$100)
            cl = close_paper_option(1, 1.00, close_tag="PLAN_WORKED", paper_db=paper_db)
            self.assertTrue(cl["ok"])
            self.assertAlmostEqual(cl["pnl_usd"], 100.0, places=2)
            self.assertIn("PLAN_WORKED", cl["exit_reason"])

            attr = build_pnl_attribution(own_picks_db=picks_db, fills_db=fills_db, paper_db=paper_db)
            self.assertEqual(attr["closed_options_count"], 1)
            self.assertAlmostEqual(attr["closed_options_pnl_usd"], 100.0, places=2)
            self.assertEqual(attr["execution_slippage"]["fill_attempts"], 1)

    def test_web_terminal_html_markers_and_endpoints(self) -> None:
        from src.tui.state import DeskDataProvider
        from src.web_terminal import TERMINAL_HTML, build_desk_options_intel

        for marker in (
            "/desk/api/options/intel",
            "/desk/api/stage-ticket",
            "/desk/api/log-fill",
            "/desk/api/close-option",
            "/desk/reports",
            'id="tb-exec"',
            'id="tb-heat"',
            'id="ticket-modal"',
            'id="close-opt-modal"',
            'value="surface"',
            'value="covered_call"',
            "Flow &amp; Vol Intel",
        ):
            self.assertIn(marker, TERMINAL_HTML)

        with tempfile.TemporaryDirectory() as td:
            prov = DeskDataProvider(
                ohlcv_db=os.path.join(td, "none_eq.db"),
                chain_db=os.path.join(td, "none_ch.db"),
                own_picks_db=os.path.join(td, "none_pk.db"),
            )
            intel = build_desk_options_intel(provider=prov)
        self.assertIn("vol_rows", intel)
        self.assertIn("finra_rows", intel)

    def test_expanded_universes_broad_screener_and_discover_endpoint(self) -> None:
        from src.alpha.options_for_shares import CORE_CHAIN_UNIVERSE, EXPANDED_CHAIN_UNIVERSE
        from src.equity_playbooks.universe import build_dynamic_hotlist, build_expanded_universe
        from src.selector_study.db import AGREED_SYMBOLS
        from src.topdown.broad_screener import build_broad_stock_screen
        from src.topdown.synthetic import synthetic_ohlcv
        from src.tui.state import DeskDataProvider
        from src.web_terminal import TERMINAL_HTML, build_desk_discover

        # Frozen selector study invariant: indices [:40] MUST stay identical
        self.assertEqual(EXPANDED_CHAIN_UNIVERSE[:40], AGREED_SYMBOLS)
        self.assertEqual(len(CORE_CHAIN_UNIVERSE), 60)
        self.assertGreaterEqual(len(EXPANDED_CHAIN_UNIVERSE), 150)

        uni = build_expanded_universe()
        self.assertGreaterEqual(len(uni), 600)
        for sym in ("SPY", "QQQ", "NVDA", "RKLB", "HOOD", "XEQT.TO", "CBIL.TO"):
            self.assertIn(sym, uni)

        hot = build_dynamic_hotlist(limit=30)
        self.assertIsInstance(hot, list)

        # Verify broad screener deterministically on synthetic OHLCV (works on CI without local DBs)
        synth_rows = build_broad_stock_screen(synthetic_ohlcv(), min_dv20_m=0.0)
        self.assertGreater(len(synth_rows), 10)
        self.assertIn("ticker", synth_rows[0])
        self.assertIn("spot", synth_rows[0])

        with tempfile.TemporaryDirectory() as td:
            prov = DeskDataProvider(
                ohlcv_db=os.path.join(td, "none_eq.db"),
                chain_db=os.path.join(td, "none_ch.db"),
                own_picks_db=os.path.join(td, "none_pk.db"),
                cache_path=os.path.join(td, "none_radar.json"),
            )
            disc = build_desk_discover(provider=prov)
        self.assertEqual(len(disc["lenses"]), 11)
        self.assertIsInstance(disc["screener_count"], int)
        self.assertIn("universe_stats", disc)
        for marker in ("/desk/api/discover", "tab-discover", "oh-scope", "oh-tickers", "DISCOVERY (800+)", "apiFetch", "BUSY_OPS"):
            self.assertIn(marker, TERMINAL_HTML)

    def test_refresh_upcoming_earnings_yf_populates_future_dates_and_skips_etfs(self) -> None:
        from src.dolt_earnings import refresh_upcoming_earnings_yf

        future_d = (dt.date.today() + dt.timedelta(days=18)).isoformat()
        with tempfile.TemporaryDirectory() as td:
            edb = os.path.join(td, "dolt_options.db")
            res = refresh_upcoming_earnings_yf(
                ["SPY", "NVDA", "AAPL"],
                db_path=edb,
                fetcher=lambda sym: future_d if sym == "NVDA" else None,
            )
            self.assertEqual(res["checked"], 2)  # SPY excluded as ETF
            self.assertEqual(res["saved"], 1)
            con = sqlite3.connect(edb)
            rows = con.execute("SELECT symbol, date FROM earnings_cal").fetchall()
            con.close()
            self.assertEqual(rows, [("NVDA", future_d)])

    def test_finra_flow_loads_into_options_intel(self) -> None:
        from src.finra_flow import ensure_db
        from src.tui.options_engine import load_options_intel

        with tempfile.TemporaryDirectory() as td:
            fdb = os.path.join(td, "finra_flow.db")
            ensure_db(fdb)
            con = sqlite3.connect(fdb)
            con.execute(
                """INSERT INTO regsho_daily
                   (trade_date, symbol, short_vol, short_exempt_vol, total_vol, short_ratio, facilities, fetched_at)
                   VALUES ('2026-11-28', 'NVDA', 18000000, 0, 25000000, 0.72, 2, '2026-11-29T00:00:00Z')"""
            )
            con.commit()
            con.close()
            bundle = load_options_intel(
                chain_db=os.path.join(td, "none.db"),
                ohlcv_db=os.path.join(td, "none.db"),
                occ_db=os.path.join(td, "none.db"),
                finra_db=fdb,
            )
            self.assertEqual(len(bundle.finra_rows), 1)
            self.assertEqual(bundle.finra_rows[0]["symbol"], "NVDA")
            self.assertEqual(bundle.finra_rows[0]["signal_label"], "HIGH_SHORT_VOL")


class TestPhase5NotificationsAndProfile(unittest.TestCase):
    def test_filter_good_option_alerts_blocks_unverified_and_imminent_earnings(self) -> None:
        from src.notifications import filter_good_option_alerts

        base = dict(
            ticker="NVDA",
            strategy="Long Call",
            strategy_key="long_call",
            is_credit=False,
            tfsa_legal=True,
            friction_pct=0.04,
            iv_vs_rv=0.80,
            min_oi=1000,
            evidence_badge="WATCHLIST",
            ror_pct=None,
        )
        r_clean = SimpleNamespace(**base, risk_flags=())
        r_unk = SimpleNamespace(**base, risk_flags=("EARN_UNKNOWN",))
        r_bad = SimpleNamespace(**base, risk_flags=("EARN_3D",))
        out = filter_good_option_alerts([r_clean, r_unk, r_bad])
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0].risk_flags, ())

    def test_resolve_market_session_dst_aware(self) -> None:
        from src.notifications import resolve_market_session

        # 14:30 UTC in July (EDT = UTC-4 -> 10:30 AM ET => midday)
        summer = dt.datetime(2026, 7, 15, 14, 30, tzinfo=dt.timezone.utc)
        self.assertEqual(resolve_market_session("auto", now_utc=summer), "midday")
        # 14:30 UTC in Jan (EST = UTC-5 -> 9:30 AM ET => morning)
        winter = dt.datetime(2026, 1, 15, 14, 30, tzinfo=dt.timezone.utc)
        self.assertEqual(resolve_market_session("auto", now_utc=winter), "morning")

    def test_morning_api_embed_includes_best_action_and_heat(self) -> None:
        from src.notifications import build_morning_api_embed

        payload = {
            "snapshot": {"regime_posture": "RISK_ON", "spy_last": 600.0, "spy_chg_1d_pct": 0.4},
            "book": {"equity_picks": [], "exit_alerts": []},
            "execution_window": {"window": "OPTIMAL", "flag": None},
            "portfolio_heat": {"total_heat_usd": 300.0, "heat_cap_usd": 1500.0, "heat_pct": 2.0, "status": "OK"},
            "best_action": {
                "actions": [{"evidence_label": "PROVEN", "account": "TFSA", "headline": "Hold Core ETFs"}],
                "o1_fill_meter": "O1 fills: 3/20 (k=0.22)",
            },
        }
        emb = build_morning_api_embed(payload)
        names = [f["name"] for f in emb["fields"]]
        self.assertIn("Best Action & O1 Fill Meter", names)
        heat_field = next(f["value"] for f in emb["fields"] if "Heat" in f["name"])
        self.assertIn("$300", heat_field)

    def test_windows_toast_notification_xml_escaping(self) -> None:
        from src.notifications import send_windows_notification

        captured = []

        def _fake_run(cmd):
            captured.append(cmd)
            return SimpleNamespace(returncode=0)

        ok, backend = send_windows_notification("Options & Desk", "Alert <SPY> exit!", subtitle="Sub", runner=_fake_run)
        self.assertTrue(ok)
        self.assertEqual(backend, "windows-toast")
        self.assertEqual(len(captured), 1)
        joined = " ".join(captured[0])
        self.assertIn("Options &amp; Desk", joined)
        self.assertIn("&lt;SPY&gt;", joined)

    def test_saved_15k_wealthsimple_profile(self) -> None:
        from src.profile import UserProfile, load_profile, save_profile

        with tempfile.TemporaryDirectory() as td:
            prof_p = os.path.join(td, "tfsa_profile.json")
            save_profile(
                UserProfile(
                    broker="wealthsimple_usd",
                    account_type="tfsa",
                    tfsa_usd=15000.0,
                    risk_budget_usd=300.0,
                    cash_etf="SGOV",
                ),
                path=prof_p,
            )
            prof = load_profile(path=prof_p)
            self.assertEqual(prof.broker, "wealthsimple_usd")
            self.assertEqual(prof.account_type, "tfsa")
            self.assertAlmostEqual(prof.tfsa_usd, 15000.0, places=2)
            self.assertAlmostEqual(prof.risk_budget_usd, 300.0, places=2)
            self.assertEqual(prof.cash_etf, "SGOV")


if __name__ == "__main__":
    unittest.main()
