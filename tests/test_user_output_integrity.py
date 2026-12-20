"""Regression tests for user-facing output integrity, staleness guards, and cross-desk consistency."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List

import numpy as np

from src.alpha.macro_plumbing import _parse_csv_date, _read_local_vix_csv
from src.crypto_desk.web import _clean_user_error
from src.decision_hub.evidence import SIGNALS, signal_status
from src.equity_playbooks.rebalance import compute_tfsa_rebalance
from src.notifications import build_morning_embed, detect_action_events
from src.odds import service as odds_sv
from src.options_chart_read import build_ghost_race_read, build_rrg_read
from src.radar.schema import Opportunity, RadarSnapshot, TickerDossier
from src.structure.chain_data import load_archived_chain_slice
from src.topdown.card import build_evidence_card
from src.topdown.sectors import build_sector_board
from src.topdown.synthetic import synthetic_ohlcv
from src.tui.state import DeskDataProvider


def _make_ohlcv_db(path: Path, end_date: dt.date, *, tickers=("SPY", "NVDA"), n: int = 260) -> str:
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    dates: List[str] = []
    d = end_date
    while len(dates) < n:
        if d.weekday() < 5:
            dates.append(d.isoformat())
        d -= dt.timedelta(days=1)
    dates.reverse()
    rng = np.random.default_rng(7)
    for t in tickers:
        rets = rng.normal(0.0, 0.01, size=n)
        closes = 100.0 * np.exp(np.cumsum(rets))
        con.executemany(
            "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
            [(t, dates[i], float(closes[i]), float(closes[i] * 1.005), float(closes[i] * 0.995), 1e6) for i in range(n)],
        )
    con.commit()
    con.close()
    return str(path)


def _make_chain_db(path: Path, *, symbol: str, snap_date: str, spot: float, expiration: str) -> str:
    con = sqlite3.connect(str(path))
    con.execute(
        """
        CREATE TABLE chain_snapshots (
            symbol TEXT, snap_date TEXT, contract TEXT, type TEXT,
            strike REAL, expiration TEXT, bid REAL, ask REAL,
            iv REAL, delta REAL, theta REAL, open_interest INTEGER, volume INTEGER, spot REAL
        )
        """
    )
    rows = []
    for k in (spot * 0.90, spot * 0.95, spot, spot * 1.05, spot * 1.10):
        kr = round(k, 1)
        rows.append((symbol, snap_date, f"{symbol}P{kr}", "put", kr, expiration, 2.0, 2.2, 0.25, -0.25, -0.02, 500, 100, spot))
        rows.append((symbol, snap_date, f"{symbol}C{kr}", "call", kr, expiration, 2.0, 2.2, 0.25, 0.25, -0.02, 500, 100, spot))
    con.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()
    return str(path)


class UserOutputIntegrityTests(unittest.TestCase):
    def test_ohlcv_pipe_escalates_to_stale_and_triggers_alert(self) -> None:
        dp = DeskDataProvider()
        today = dt.date.today()
        fresh = (today - dt.timedelta(days=2)).isoformat()
        warn_d = (today - dt.timedelta(days=6)).isoformat()
        stale_d = (today - dt.timedelta(days=14)).isoformat()

        self.assertEqual(dp._compute_pipe_health(free_gb=30.0, ohlcv_syms=100, ohlcv_last=fresh)["ohlcv"]["status"], "OK")
        self.assertEqual(dp._compute_pipe_health(free_gb=30.0, ohlcv_syms=100, ohlcv_last=warn_d)["ohlcv"]["status"], "WARN")
        stale_pipe = dp._compute_pipe_health(free_gb=30.0, ohlcv_syms=100, ohlcv_last=stale_d)["ohlcv"]
        self.assertEqual(stale_pipe["status"], "STALE")
        self.assertIn("14d old", stale_pipe["detail"])

        snap = RadarSnapshot(
            generated_at=today.isoformat(),
            regime_posture="RISK_OFF",
            vix=23.7,
            vix_3m=None,
            vix_term="CACHE",
            spy_last=700.0,
            spy_chg_1d_pct=0.0,
            qqq_chg_1d_pct=0.0,
            next_macro_event="NFP",
            ohlcv_as_of=stale_d,
        )
        events = detect_action_events(snap, {"exit_alerts": [], "equity_picks": []}, {"pipes": {"ohlcv": stale_pipe}})
        self.assertTrue(any(e.category == "PIPE_RED" and "OHLCV" in e.body for e in events))

    def test_upcoming_readouts_come_dynamically_from_ledger(self) -> None:
        readouts = DeskDataProvider._load_upcoming_readouts(today=dt.date(2026, 12, 19))
        self.assertTrue(any("2027-01-15" in r and "pead-and-revisions" in r for r in readouts))
        self.assertTrue(any("2027-03-01" in r and "selector-liquidity-forward" in r for r in readouts))
        self.assertTrue(any("2027-06-01" in r and "locked studies" in r for r in readouts))

    def test_morning_embed_marks_stale_equity_data(self) -> None:
        stale_d = (dt.date.today() - dt.timedelta(days=12)).isoformat()
        fresh_d = dt.date.today().isoformat()
        base = dict(
            generated_at=fresh_d,
            regime_posture="RISK_ON",
            vix=18.0,
            vix_3m=20.0,
            vix_term="CONTANGO",
            spy_last=700.0,
            spy_chg_1d_pct=0.5,
            qqq_chg_1d_pct=0.6,
            next_macro_event="CPI",
        )
        emb_stale = build_morning_embed(RadarSnapshot(**base, ohlcv_as_of=stale_d), {"exit_alerts": [], "equity_picks": []}, {"pipes": {}})
        self.assertIn(f"[STALE: {stale_d}]", emb_stale["title"])
        self.assertIn("STALE EQUITY DATA", emb_stale["description"])

        emb_fresh = build_morning_embed(RadarSnapshot(**base, ohlcv_as_of=fresh_d), {"exit_alerts": [], "equity_picks": []}, {"pipes": {}})
        self.assertNotIn("STALE", emb_fresh["title"])
        self.assertNotIn("STALE EQUITY DATA", emb_fresh["description"])

    def test_archived_chain_slice_uses_its_own_spot_not_stale_caller_spot(self) -> None:
        with TemporaryDirectory() as td:
            today = dt.date.today()
            snap_d = (today - dt.timedelta(days=1)).isoformat()
            exp_d = (today + dt.timedelta(days=90)).isoformat()
            chain_db = _make_chain_db(Path(td) / "chains.db", symbol="SPY", snap_date=snap_d, spot=696.15, expiration=exp_d)
            sl = load_archived_chain_slice(
                "SPY",
                target_dte=90,
                min_dte=60,
                max_dte=120,
                spot=739.18,  # stale caller OHLCV close
                chain_db=chain_db,
                build_rnd=False,
            )
            self.assertIsNotNone(sl)
            assert sl is not None
            self.assertAlmostEqual(float(sl.spot or 0.0), 696.15, places=2)

    def test_evidence_card_surfaces_stale_and_chain_drift_warnings(self) -> None:
        o = synthetic_ohlcv()
        board = build_sector_board(o)
        dos = TickerDossier(
            ticker="NVDA",
            as_of="2026-12-19",
            spot=150.57,
            chg_1d_pct=-1.0,
            chg_5d_pct=-2.0,
            chg_21d_pct=-5.0,
            mom_12_1_pct=10.0,
            dist_sma20_pct=-3.0,
            dist_sma50_pct=-6.0,
            dist_sma200_pct=-10.0,
            rsi_2=15.0,
            rsi_14=38.0,
            rv_20_ann=45.0,
            spot_as_of="2026-12-03",
            risk_flags=["STALE_PRICES(16d:2026-12-03)", "CHAIN_SPOT_DRIFT($123.28@2026-12-16:-18.1%)"],
        )
        card = build_evidence_card("NVDA", ohlcv=o, board=board, dossier=dos, chain_db="/nonexistent.db", with_peer_iv=False)
        joined = " | ".join(card.warnings)
        self.assertIn("16d:2026-12-03", joined)
        self.assertIn("$123.28@2026-12-16", joined)

    def test_odds_and_weather_flag_stale_past_window(self) -> None:
        with TemporaryDirectory() as td:
            old_end = dt.date.today() - dt.timedelta(days=15)
            db = _make_ohlcv_db(Path(td) / "ohlcv.db", end_date=old_end, tickers=("SPY",), n=600)
            o = odds_sv.stock_odds("SPY", ohlcv_db=db, n_paths=1500, risk_budget_usd=300)
            self.assertTrue(o["stale"])
            self.assertGreaterEqual(o["stale_days"], 15)
            self.assertIn("STALE DATA", o["price_note"])
            w = odds_sv.stock_weather(ohlcv_db=db, vix=(old_end.isoformat(), 22.0), n_paths=1500)
            self.assertTrue(w["stale"])
            self.assertTrue(w["text"].startswith("[STALE "))

    def test_rebalance_plan_reports_price_staleness(self) -> None:
        old_d = (dt.date.today() - dt.timedelta(days=14)).isoformat()
        plan = compute_tfsa_rebalance(
            [
                {"ticker": "XLE", "target_weight": 0.5, "spot": 62.83, "vol_scale": 0.85, "as_of": old_d},
                {"ticker": "CASH", "target_weight": 0.5, "spot": 1.0, "vol_scale": 0.85, "as_of": old_d},
            ],
            account_usd=5000.0,
            fractional=True,
        )
        self.assertTrue(plan.prices_stale)
        self.assertEqual(plan.prices_as_of, old_d)
        self.assertGreaterEqual(int(plan.prices_stale_days or 0), 14)

    def test_rrg_read_respects_risk_off_and_core_horizon(self) -> None:
        rows = [
            {"etf": "XLP", "name": "Staples", "rs_63d_pct": 5.0, "rs_21d_pct": 4.0, "weight": 0.28, "posture": "FAVOR"},
            {"etf": "XLU", "name": "Utilities", "rs_63d_pct": 4.0, "rs_21d_pct": 3.0, "weight": 0.0, "posture": "NEUTRAL"},
            {"etf": "XLY", "name": "Discretionary", "rs_63d_pct": 3.0, "rs_21d_pct": 2.0, "weight": 0.0, "posture": "NEUTRAL"},
            {"etf": "XLC", "name": "Comms", "rs_63d_pct": 2.0, "rs_21d_pct": 2.0, "weight": 0.0, "posture": "NEUTRAL"},
            {"etf": "XLE", "name": "Energy", "rs_63d_pct": 2.0, "rs_21d_pct": -3.0, "weight": 0.28, "posture": "FAVOR"},
            {"etf": "XLK", "name": "Tech", "rs_63d_pct": -6.0, "rs_21d_pct": -5.0, "weight": 0.0, "posture": "AVOID"},
        ]
        rrg = build_rrg_read(rows, regime_posture="RISK_OFF")
        self.assertIn("RISK_OFF", rrg["stance"])
        self.assertEqual(rrg["stance_tone"], "warn")
        self.assertNotIn("Focus new long setups", rrg["course_of_action"]["primary"])
        # Core ETF XLE should not be placed in Non-core Fading/Avoid
        fading_line = [ln for ln in rrg["what_you_see"] if "Non-core Fading/Avoid" in ln][0]
        self.assertNotIn("XLE", fading_line)
        self.assertTrue(any("Core TFSA sleeve" in ln and "XLE" in ln for ln in rrg["what_you_see"]))

    def test_ghost_race_read_does_not_treat_waiting_guard_as_drawdown_stop(self) -> None:
        race = {"vm_ret_pct": 2.4, "spy_ret_pct": 0.7, "real_ret_pct": None, "vm_cash_only_boost_pct": 2.1}
        heat = {"total_heat_usd": 0.0, "heat_cap_usd": 500.0, "remaining_heat_usd": 500.0}

        waiting = build_ghost_race_read(race, heat=heat, sleeve_guard={"state": "WAITING"})
        self.assertNotIn("Respect the WAITING drawdown stop", waiting["course_of_action"]["primary"])
        self.assertNotEqual(waiting["stance_tone"], "warn")

        paused = build_ghost_race_read(race, heat=heat, sleeve_guard={"state": "PAUSE"})
        self.assertIn("PAUSE", paused["stance"])
        self.assertEqual(paused["stance_tone"], "warn")

    def test_equity_lens_confluence_is_not_real_money(self) -> None:
        self.assertFalse(SIGNALS["equity_lens_confluence"].real_money)
        st = signal_status("equity_lens_confluence")
        self.assertFalse(st["real_money"])
        self.assertFalse(st["proven"])

    def test_finder_routes_bear_regime_confluence_to_tier3_hold(self) -> None:
        from types import SimpleNamespace
        from src.decision_hub.finder import _collect_equity_tiers

        row_pb = SimpleNamespace(ticker="MSFT", why="RSI2=5.9", flags=("BEAR_REGIME",))
        row_rev = SimpleNamespace(ticker="MSFT", why="Revisions +4", flags=())
        row_clean_a = SimpleNamespace(ticker="AMD", why="Skew +4", flags=())
        row_clean_b = SimpleNamespace(ticker="AMD", why="Revisions +3", flags=())
        lenses = [
            SimpleNamespace(lens=SimpleNamespace(id="pullbacks", title="Uptrend pullbacks", label="PROMISING"), rows=[row_pb]),
            SimpleNamespace(lens=SimpleNamespace(id="revisions", title="Estimate revisions", label="TESTING"), rows=[row_rev, row_clean_b]),
            SimpleNamespace(lens=SimpleNamespace(id="opt_skew", title="Option flow", label="WATCHLIST"), rows=[row_clean_a]),
        ]
        hub = SimpleNamespace(lenses=lenses, ohlcv={}, best_action=None)
        _t1, t2, t3 = _collect_equity_tiers(hub, None)
        self.assertEqual([x["symbol"] for x in t2], ["AMD"])
        self.assertTrue(any(x["symbol"] == "MSFT" and x["badge"] == "REGIME HOLD" for x in t3))
        self.assertFalse(any(x["symbol"] == "MSFT" for x in t2))

    def test_csv_date_parser_and_clean_crypto_offline_error(self) -> None:
        self.assertEqual(_parse_csv_date("11/23/2026"), dt.date(2026, 11, 23))
        self.assertEqual(_parse_csv_date("2026-12-16"), dt.date(2026, 12, 16))
        raw_err = (
            "No live price for BTC: HTTPSConnectionPool(host='api.hyperliquid.xyz', port=443): "
            "Max retries exceeded with url: /info (Caused by NameResolutionError('nodename nor servname'))"
        )
        cleaned = _clean_user_error(raw_err)
        self.assertNotIn("HTTPSConnectionPool", cleaned)
        self.assertIn("Offline", cleaned)
        self.assertIn("No live price for BTC", cleaned)

    def test_guide_and_morning_ritual_import_without_rich(self) -> None:
        code = (
            "import sys; sys.modules['rich'] = None; sys.modules['rich.panel'] = None; "
            "from src.cli.guide import plain_english_action_plan; "
            "from src.cli.morning_ritual import build_morning_ritual; "
            "assert callable(plain_english_action_plan) and callable(build_morning_ritual)"
        )
        proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)


if __name__ == "__main__":
    unittest.main()
