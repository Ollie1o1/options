"""Regression & unit tests for Tracks 1–5 of the Profit Implementation Plan."""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np

from src.decision_hub.execution_guards import (
    evaluate_crypto_line_geometry,
    evaluate_equity_execution_guards,
)
from src.decision_hub.ui import DECIDE_HTML
from src.equity_playbooks.rebalance import compute_tfsa_rebalance
from src.o1_fill_coach import _occ_symbol, build_o1_fill_coach_ticket
from src.odds import predmarket_gap_forward as pmf
from src.odds.pop_forward import ReadLocked
from src.profile import UserProfile, load_profile, save_profile
from src.profit_loop import build_profit_loop
from src.server_check import build_server_check
from src.tfsa_tax import check_ex_div_wht_warnings, estimate_wealthsimple_fx_economics
from src.web_terminal import TERMINAL_HTML


class TestTrack1TfsaFxAndBuyOnly(unittest.TestCase):
    def test_wealthsimple_fx_economics_10_mo_vs_100k_free_vs_cad(self) -> None:
        sub = estimate_wealthsimple_fx_economics(
            account_usd=10_000.0,
            rebalance_turnover_usd=2_000.0,
            ws_usd_account=True,
            ws_usd_monthly_fee_usd=10.0,
        )
        self.assertTrue(sub["ws_usd_account"])
        self.assertFalse(sub["premium_free_tier"])
        self.assertAlmostEqual(sub["usd_sub_annual_usd"], 120.0)
        self.assertAlmostEqual(sub["cad_fx_annual_est_usd"], 360.0)
        self.assertAlmostEqual(sub["annual_savings_usd"], 240.0)

        prem = estimate_wealthsimple_fx_economics(
            account_usd=105_000.0,
            rebalance_turnover_usd=5_000.0,
            ws_usd_account=True,
            ws_usd_monthly_fee_usd=10.0,
        )
        self.assertTrue(prem["premium_free_tier"])
        self.assertAlmostEqual(prem["usd_sub_annual_usd"], 0.0)
        self.assertIn("Premium $0/mo", prem["mode"])

        cad = estimate_wealthsimple_fx_economics(
            account_usd=10_000.0,
            rebalance_turnover_usd=2_000.0,
            ws_usd_account=False,
        )
        self.assertFalse(cad["ws_usd_account"])
        self.assertAlmostEqual(cad["active_annual_cost_usd"], 360.0)

    def test_ex_div_wht_warnings_in_spdr_window(self) -> None:
        warns = check_ex_div_wht_warnings(
            {"XLP": 2000.0, "GLD": 1500.0},
            account_type="tfsa",
            today=dt.date(2026, 12, 18),
        )
        self.assertTrue(any(w["ticker"] == "XLP" and w["imminent_ex_div"] for w in warns))
        self.assertFalse(any(w["ticker"] == "GLD" for w in warns))
        self.assertEqual(
            check_ex_div_wht_warnings({"XLP": 2000.0}, account_type="taxable", today=dt.date(2026, 12, 18)),
            [],
        )

    def test_buy_only_rebalance_emits_zero_sells(self) -> None:
        core = [
            {"ticker": "XLK", "target_weight": 0.30, "vol_scale": 0.90},
            {"ticker": "XLP", "target_weight": 0.30, "vol_scale": 0.90},
            {"ticker": "GLD", "target_weight": 0.30, "vol_scale": 0.90},
            {"ticker": "CASH", "target_weight": 0.10, "vol_scale": 0.90},
        ]
        plan = compute_tfsa_rebalance(
            core,
            account_usd=10_000.0,
            current_shares={"XLK": 25.0, "GLD": 10.0},
            spot_lookup={"XLK": 200.0, "XLP": 80.0, "GLD": 250.0},
            new_cash_usd=1_500.0,
            buy_only=True,
            ws_usd_account=True,
        )
        self.assertTrue(plan.buy_only_mode)
        self.assertEqual(plan.new_cash_usd, 1_500.0)
        self.assertFalse(any(o.action == "SELL" for o in plan.orders))
        buys = [o for o in plan.orders if o.action == "BUY"]
        self.assertTrue(any(o.ticker == "XLP" for o in buys))
        self.assertLessEqual(sum(o.delta_usd for o in buys), 1_500.01)

    def test_profile_persists_ws_usd_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = str(Path(td) / "profile.json")
            prof = UserProfile(tfsa_usd=12_000.0, ws_usd_account=True, ws_usd_monthly_fee_usd=10.0)
            save_profile(prof, path=p)
            loaded = load_profile(path=p)
            self.assertTrue(loaded.ws_usd_account)
            self.assertAlmostEqual(loaded.ws_usd_monthly_fee_usd, 10.0)


class TestTrack2O1CoachAndServerCheck(unittest.TestCase):
    def test_occ_symbol_and_h4_window_open_vs_closed(self) -> None:
        self.assertEqual(_occ_symbol("SPY", "2027-03-19", "put", 650.0), "SPY270319P00650000")
        et = ZoneInfo("America/New_York")
        t_open = build_o1_fill_coach_ticket(
            now=dt.datetime(2026, 12, 21, 12, 15, tzinfo=et),
            live=False,
            ohlcv_db="/nonexistent/ohlcv.db",
            chain_db="/nonexistent/chain.db",
            fills_db="/nonexistent/fills.db",
        )
        self.assertTrue(t_open["window_open"])
        t_closed = build_o1_fill_coach_ticket(
            now=dt.datetime(2026, 12, 21, 9, 40, tzinfo=et),
            live=False,
            ohlcv_db="/nonexistent/ohlcv.db",
            chain_db="/nonexistent/chain.db",
            fills_db="/nonexistent/fills.db",
        )
        self.assertFalse(t_closed["window_open"])

    def test_server_check_estimates_21d_spacing_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            est_db = Path(td) / "estimates_archive.db"
            con = sqlite3.connect(str(est_db))
            con.execute("CREATE TABLE estimate_snapshots (snap_date TEXT, symbol TEXT, canary_return REAL)")
            for d in ("2026-10-14", "2026-11-09", "2026-11-30", "2026-12-16"):
                for i in range(35):
                    con.execute("INSERT INTO estimate_snapshots VALUES (?, ?, ?)", (d, f"SYM{i}", 999.88))
            con.commit()
            con.close()

            sc = build_server_check(
                today=dt.date(2026, 12, 20),
                estimates_db=str(est_db),
                server_log_dir=str(Path(td) / "missing_logs"),
                o1_db=str(Path(td) / "no_o1.db"),
                trend_db=str(Path(td) / "no_trend.db"),
                fills_db=str(Path(td) / "no_fills.db"),
            )
            self.assertEqual(sc["estimates_jan15"]["spaced_count"], 3)
            self.assertFalse(sc["estimates_jan15"]["ready_for_jan15"])
            self.assertFalse(sc["server"]["deployed"])
            self.assertNotIn("999.88", json.dumps(sc))


class TestTrack3ExecutionGuards(unittest.TestCase):
    def test_crypto_line_geometry_breaks_draw_and_maker_vs_taker(self) -> None:
        import pandas as pd

        daily_df = pd.DataFrame(
            [
                {"high": 97_500.0, "low": 95_000.0, "close": 96_200.0},
                {"high": 96_800.0, "low": 95_400.0, "close": 96_000.0},
            ]
        )
        res = evaluate_crypto_line_geometry(
            coin="BTC",
            side="long",
            entry_px=96_000.0,
            stop_px=95_050.0,
            target_px=100_200.0,
            daily_df=daily_df,
        )
        codes = {w["code"] for w in res["warnings"]}
        self.assertIn("YESTERDAY_HL_STOP_TRAP", codes)
        self.assertIn("ROUND_NUMBER_TP_SNAP", codes)
        self.assertTrue(res["stop_trap"])
        self.assertLess(res["breakeven_maker_p"], res["breakeven_taker_p"])
        self.assertAlmostEqual(res["maker_vs_taker_bps_saved"], 6.0)

    def test_equity_execution_guards_open_wide_and_short_dte(self) -> None:
        res = evaluate_equity_execution_guards(
            selected_vehicle={"id": "long_call", "dte": 28, "is_credit": False},
            window_code="OPEN_WIDE",
            risk_usd=500.0,
            spread_bps=80.0,
        )
        codes = {w["code"] for w in res["warnings"]}
        self.assertIn("H4_OPEN_WIDE_PENALTY", codes)
        self.assertIn("SHORT_DTE_TAIL_RISK", codes)
        self.assertIsNotNone(res["est_open_wide_extra_usd"])


class TestTrack4PredmarketForwardStudy(unittest.TestCase):
    def test_predmarket_entropy_record_counts_and_read_lock(self) -> None:
        self.assertAlmostEqual(pmf.binary_entropy(0.5), 1.0, places=5)
        self.assertEqual(pmf.binary_entropy(0.0), 0.0)

        with tempfile.TemporaryDirectory() as td:
            pm_db = Path(td) / "predmarkets.db"
            con = sqlite3.connect(str(pm_db))
            con.execute(
                "CREATE TABLE pm_quotes (ticker TEXT, archived_at TEXT, series TEXT, title TEXT, "
                "yes_bid REAL, yes_ask REAL, last REAL, open_interest REAL, close_time TEXT)"
            )
            con.execute(
                "INSERT INTO pm_quotes VALUES ('KXFED-27JAN', '2026-12-21T16:30:00Z', 'KXFEDDECISION', "
                "'Fed Jan', 48, 52, 50, 500, '2027-01-29T19:00:00Z')"
            )
            con.commit()
            con.close()

            ohlcv_db = Path(td) / "equity_ohlcv.db"
            con = sqlite3.connect(str(ohlcv_db))
            con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
            base = dt.date(2026, 1, 1)
            for tk, p0 in (("SPY", 500.0), ("TLT", 90.0)):
                px = p0
                for i in range(360):
                    d = base + dt.timedelta(days=i)
                    if d.weekday() < 5 and d <= dt.date(2026, 12, 21):
                        px *= 1.0 + (0.002 if i % 2 == 0 else -0.0015)
                        con.execute("INSERT INTO ohlcv VALUES (?, ?, ?, ?, ?, ?)", (tk, d.isoformat(), px, px, px, 1e6))
            con.commit()
            con.close()

            log_path = str(Path(td) / "pm_gap.jsonl")
            rec = pmf.record(
                dt.date(2026, 12, 21),
                log_path=log_path,
                pm_db=str(pm_db),
                ohlcv_db=str(ohlcv_db),
                chain_db=str(Path(td) / "none.db"),
                heartbeat=False,
            )
            self.assertTrue(rec["pm_available"])
            self.assertEqual(rec["added"], 2)

            cnt = pmf.counts(log_path=log_path)
            self.assertEqual(cnt["total_rows"], 2)
            self.assertEqual(cnt["distinct_dates"], 1)

            with self.assertRaises(ReadLocked):
                pmf.read(dt.date(2027, 1, 10), log_path=log_path, ohlcv_db=str(ohlcv_db))

            interim = pmf.read(dt.date(2027, 1, 10), log_path=log_path, ohlcv_db=str(ohlcv_db), interim=True)
            self.assertEqual(interim["verdict"], "WAITING_SAMPLE")


class TestTrack5ProfitLoopAndUiSyntax(unittest.TestCase):
    def test_profit_loop_has_four_cards_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pl = build_profit_loop(
                now_utc=dt.datetime(2026, 12, 20, 15, 0, tzinfo=dt.timezone.utc),
                estimates_db=str(Path(td) / "missing.db"),
                server_log_dir=str(Path(td) / "missing_logs"),
            )
            self.assertEqual(len(pl["cards"]), 4)
            ids = [c["id"] for c in pl["cards"]]
            self.assertEqual(ids, ["tfsa_core", "o1_spy", "crypto_trend", "next_unlock_server"])

    def test_desk_and_decide_ui_markers_and_node_syntax(self) -> None:
        from src.web_desk.builders import build_freshness_banner

        fresh = build_freshness_banner(
            ohlcv_last="2026-12-18",
            chain_last="2026-12-18",
            now_utc=dt.datetime(2026, 12, 20, 18, 0, tzinfo=dt.timezone.utc),  # Sunday -> Fri 12-18 is latest!
        )
        self.assertEqual(fresh["level"], "FRESH")
        self.assertFalse(fresh["prices_need_update"])
        self.assertFalse(fresh["alpha_need_update"])

        stale = build_freshness_banner(
            ohlcv_last="2026-12-10",
            chain_last="2026-12-10",
            now_utc=dt.datetime(2026, 12, 20, 18, 0, tzinfo=dt.timezone.utc),
        )
        self.assertEqual(stale["level"], "STALE")
        self.assertTrue(stale["prices_need_update"])

        self.assertIn('id="t-profit-loop"', TERMINAL_HTML)
        self.assertIn('id="tb-fresh"', TERMINAL_HTML)
        self.assertIn("empty-toggle", TERMINAL_HTML)
        self.assertIn("profitLoopStripHtml", DECIDE_HTML)
        self.assertIn("executionGuardsHtml", DECIDE_HTML)

        node = shutil.which("node")
        if node is None:
            self.skipTest("node not installed")
        for label, html in (("TERMINAL_HTML", TERMINAL_HTML), ("DECIDE_HTML", DECIDE_HTML)):
            scripts = re.findall(r"<script[^>]*>(.*?)</script>", html, re.S)
            self.assertTrue(scripts, f"no script in {label}")
            for s in scripts:
                with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
                    tf.write(s)
                    js_path = tf.name
                try:
                    proc = subprocess.run([node, "--check", js_path], capture_output=True, text=True)
                    self.assertEqual(proc.returncode, 0, f"{label} JS syntax error: {proc.stderr}")
                finally:
                    Path(js_path).unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
