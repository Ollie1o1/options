"""Regressions from the 2026-12-26 whole-system check: numbers and dates that were shown wrong."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pytest


@pytest.mark.parametrize("value, digits, text", [
    (-4460.4, 0, "-$4,460"), (5515.87, 0, "+$5,516"), (-1.58, 2, "-$1.58"), (0.0, 0, "+$0"), (-0.2, 0, "+$0"), (-0.2, 1, "-$0.2"),
])
def test_the_sign_goes_before_the_dollar(value: float, digits: int, text: str) -> None:
    from src.utils import signed_usd

    assert signed_usd(value, digits) == text


# ── Payoff chart ──────────────────────────────────────────────────────────

@pytest.mark.parametrize("direction, move", [("BULLISH", 0.08), ("BEARISH", -0.08)])
def test_the_payoff_line_agrees_with_the_risk_and_reward_beside_it(direction: str, move: float) -> None:
    from src.structure.express import compare_vehicles
    from src.structure.types import DetailedView

    payoffs: Dict[str, Any] = {}
    view = DetailedView(symbol="SPY", direction=direction, target_move_pct=move, horizon_days=30,
                        risk_budget_usd=500.0, account_type="taxable")
    rows = compare_vehicles(view, spot=740.0, iv=0.16, payoffs_out=payoffs)
    grid = np.linspace(1.0, 2200.0, 4000)
    assert {r.vehicle for r in rows} == set(payoffs)
    for r in rows:
        line = payoffs[r.vehicle](grid)
        if r.vehicle == "Shares":
            assert line.min() == pytest.approx(-r.capital_at_risk_usd, abs=r.friction_usd)
        elif r.vehicle != "Deep-ITM LEAPS":                 # the LEAPS still holds time value at the horizon
            assert line.min() == pytest.approx(-r.capital_at_risk_usd, abs=0.02), r.vehicle
        if "Spread" in r.vehicle or "Vertical" in r.vehicle:
            assert line.max() == pytest.approx(r.max_profit_usd, abs=0.02), r.vehicle


def test_the_chart_read_quotes_the_exact_result_at_the_target() -> None:
    from src.options_chart_read import build_sandbox_reads

    express = {
        "ticker": "SPY", "spot": 740.0, "iv_pct": 16.0, "view": {"direction": "BULLISH", "target_move_pct": 0.08, "horizon_days": 30},
        "vehicles": [{"vehicle": "Single Option", "ev_view_net_usd": 100.0, "recommended": True, "tfsa_legal": True}],
        "curve": {"prices": [780.0, 806.0], "pdf_norm": [1.0, 0.2], "vehicle_payoffs": [[1600.0, 4200.0]],
                  "pnl_at_target": [3525.0], "target_price": 799.2},
    }
    assert "yields $3,525 at target" in build_sandbox_reads(express)[0]["headline"]


# ── Market odds curve ─────────────────────────────────────────────────────

def test_a_broken_wing_is_rebuilt_flat_and_a_sound_one_is_left_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.probability_lab import rnd

    class Params:
        fit_quality = 0.9

        def __init__(self, slope: float) -> None:
            self.slope = slope

        def iv(self, k: np.ndarray) -> np.ndarray:
            return 0.17 + self.slope * np.maximum(np.asarray(k) - 0.08, 0.0)

    strikes = 700.0 * np.exp(np.linspace(-0.16, 0.08, 40))
    ivs = np.full(40, 0.17)
    got = []
    for slope in (12.0, 0.0):
        monkeypatch.setattr(rnd, "fit_svi_slice", lambda *a, _s=slope, **k: Params(_s))
        info: Dict[str, Any] = {}
        density = rnd.rnd_from_smile(strikes, ivs, 29 / 365.0, 700.0, 0.045, confidence_out=info)
        got.append((info["wings"], round(density.mean() / 700.0, 2)))
        if slope:
            loose = rnd.rnd_from_smile(strikes, ivs, 29 / 365.0, 700.0, 0.045, check_mean=False)
            assert loose.mean() / 700.0 > 1.02                     # the fault being guarded against
    assert got == [("flat", 1.0), ("svi", 1.0)]


# ── Dates ─────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("stamp, session", [
    ("2026-12-25", "2026-12-24"),               # Christmas
    ("2026-12-20T18:14:24Z", "2026-12-18"),     # a Sunday
    ("2026-12-23T12:00:00Z", "2026-12-22"),     # before the open
    ("2026-12-23T21:30:00Z", "2026-12-23"), ("", ""), ("n/a", ""),
])
def test_a_saved_close_belongs_to_the_session_that_made_it(stamp: str, session: str) -> None:
    from src.data_quality import session_of

    assert session_of(stamp) == session


def test_the_yahoo_fallback_keeps_each_bars_own_date() -> None:
    from src.macro_rates import yahoo_rates_fallback

    bars = {"^TNX": ("2026-12-24", 50.28), "^IRX": ("2026-12-23", 4.33), "^VIX": ("2026-12-24", 14.82)}
    snap = yahoo_rates_fallback(bars.get)
    assert (snap.vixcls, snap.dgs10) == (14.82, 5.028)
    assert snap.as_of == {"DGS10": "2026-12-24", "DGS3MO": "2026-12-23", "VIX": "2026-12-24"}


def test_a_cached_board_counts_the_days_to_the_next_event_from_today(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.radar import engine

    cache = tmp_path / "radar_cache.json"
    cache.write_text(json.dumps({"next_macro_event": "NFP 2027-01-08 (14d)", "opportunities": []}), encoding="utf-8")
    monkeypatch.setattr(engine, "repo_path", lambda p: str(p))
    monkeypatch.setattr(engine, "_next_verified_macro_event", lambda: "NFP 2027-01-08 (13d)")
    snap = engine.load_cached_radar(str(cache))
    assert snap is not None and snap.next_macro_event == "NFP 2027-01-08 (13d)"


def test_the_vix_curve_carries_the_session_it_closed_on() -> None:
    from src.alpha.macro_plumbing import MacroPlumbingSnapshot

    snap = MacroPlumbingSnapshot.from_dict({"updated_at": "2026-12-20T18:14:24Z", "vix_curve": {"vix": 17.39}})
    assert snap.vix_curve_as_of == "2026-12-18"
    assert MacroPlumbingSnapshot.from_dict(snap.to_dict()).vix_curve_as_of == "2026-12-18"


# ── Levels and win chance ─────────────────────────────────────────────────

def test_todays_own_close_is_not_a_support_under_itself() -> None:
    from src.levels import support_resistance_levels

    closes = [700.0 + i * 0.5 for i in range(79)] + [740.2300000001]
    out = support_resistance_levels(closes, current=740.23)
    assert all(x["level"] < 740.23 for x in out["supports"])
    assert not any("20d high" in x["label"] for x in out["supports"] + out["resistances"])


def test_no_calibrated_chance_for_a_trade_unlike_any_it_was_fitted_on() -> None:
    import pandas as pd

    from src import pop_calibration as pc

    rng = np.random.default_rng(3)
    n = 1500
    df = pd.DataFrame({
        "abs_delta": rng.uniform(0.25, 0.45, n), "dte": rng.uniform(9, 45, n), "entry_iv": 0.3, "iv_rank_score": 0.5,
        "credit_to_width": 0.0, "strategy": "Long Put", "won": (rng.random(n) < 0.45).astype(int),
        "entry_date": (pd.to_datetime("2026-01-01") + pd.to_timedelta(np.arange(n) // 10, "D")).strftime("%Y-%m-%d"),
    })
    model = pc.fit(df, features=["abs_delta", "dte"])
    rel = pd.DataFrame([{"bucket_lo": round(b / 10, 1), "n": 99, "realised": 0.45, "ci_lo": 0.4, "ci_hi": 0.5, "qualifies": True}
                        for b in range(10)])
    row = {"strategy_name": "Long Put", "delta": -0.35, "entry_iv": 0.3}
    assert pc.describe_row({**row, "dte": 30}, model, rel)
    assert pc.describe_row({**row, "T_years": 30 / 365.0}, model, rel) == pc.describe_row({**row, "dte": 30}, model, rel)
    assert pc.describe_row({**row, "dte": 85}, model, rel) is None


# ── What the pages draw ───────────────────────────────────────────────────

def _node(script: str) -> List[Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    run = subprocess.run([node, "-e", script], capture_output=True, text=True, timeout=60)
    assert run.returncode == 0, run.stderr[-800:]
    out: List[Any] = json.loads(run.stdout)
    return out


def _function(source: str, name: str) -> str:
    start = source.index(f"function {name}(")
    return source[start:source.index("\n}\n", start) + 3]


def test_the_pages_write_losses_and_old_curves_plainly() -> None:
    from src import web_chrome
    from src.web_desk.ui import js_core

    chrome = Path(web_chrome.__file__).read_text(encoding="utf-8").replace("\\\\", "\\")
    core = Path(js_core.__file__).read_text(encoding="utf-8").replace("\\\\", "\\")
    script = "\n".join([
        _function(chrome, "metricChipsHtml"), _function(chrome, "vixCurveSvg"), _function(core, "usd"),
        "const esc = String;", _function(core, "vixCurveBlock"),
        "const mp = {vix_curve: {vix9d: 14.3, vix: 17.4, vix3m: 20.3}, vix_curve_as_of: '2026-12-18'};",
        "console.log(JSON.stringify([usd(-1623), usd(-0.2), usd(5516, 0, true), usd(-1.58, 2), usd(null),"
        " metricChipsHtml('Avg +1.0% · AvgLoss -3.5%'), metricChipsHtml('Drawdown -17.3% vs SPY'),"
        " vixCurveBlock(mp, {vix_as_of: '2026-12-24'}, 'none'), vixCurveBlock({}, {}, 'none')]));",
    ])
    out = _node(script)
    assert out[:5] == ["-$1,623", "$0", "+$5,516", "-$1.58", "—"]
    assert "Avg loss" in out[5] and "Drawdown" not in out[5]
    assert "Drawdown" in out[6]
    assert 'class="warn"' in out[7] and "from the 2026-12-18 close" in out[7]
    assert out[8] == "none"


def test_changing_the_expiry_of_a_live_chain_asks_for_a_live_chain() -> None:
    from src.web_desk.ui import shell

    html = Path(shell.__file__).read_text(encoding="utf-8")
    assert html.count('onchange="loadWebChain(OH_CHAIN_LIVE)"') == 2


def test_dates_in_this_file_are_real_sessions() -> None:
    from src.data_quality import is_trading_day

    assert is_trading_day(dt.date(2026, 12, 24)) and not is_trading_day(dt.date(2026, 12, 25))


# ── Names that have to match the store they read ──────────────────────────

def test_the_radar_sees_the_shares_you_logged(tmp_path: Path) -> None:
    from src.own_picks import log_equity_pick
    from src.radar.scanners import load_open_exposure_map

    db = str(tmp_path / "own_picks.db")
    log_equity_pick(ticker="XLE", entry_price=62.0, shares=100, db_path=db)
    none = str(tmp_path / "none.db")
    out = load_open_exposure_map(own_picks_db=db, paper_db=none, longterm_db=none)
    assert out["tickers"] == {"XLE": ["own_pick"]}


def test_the_options_universe_counts_the_table_the_archive_writes(tmp_path: Path) -> None:
    from src.occ_archive import archive_occ_daily
    from src.topdown.broad_screener import _occ_symbol_count

    db = str(tmp_path / "occ.db")
    csv = "symbol,call_vol,put_vol,call_oi,put_oi\nSPY,900,800,5000,6000\nQQQ,700,600,4000,3000\n"
    archive_occ_daily(db_path=db, trade_date="2026-12-23", fetcher=lambda _u: csv)
    assert _occ_symbol_count(db) == 2


def test_day_counts_and_extreme_ratios_read_sensibly() -> None:
    from src.web_desk.ui import js_book_forensics, js_core

    core = Path(js_core.__file__).read_text(encoding="utf-8").replace("\\\\", "\\")
    book = Path(js_book_forensics.__file__).read_text(encoding="utf-8").replace("\\\\", "\\")
    script = "\n".join([
        "const RealDate = Date; Date = class extends RealDate { constructor(...a) { super(...(a.length ? a : [2026, 11, 26, 9])); } };",
        _function(core, "daysLeft"), _function(book, "edgeEff"),
        "console.log(JSON.stringify([daysLeft('2026-12-31', 7), daysLeft('2026-12-20', 1), daysLeft('', 7), edgeEff(-19.88), edgeEff(0.42), edgeEff(null)]));",
    ])
    assert _node(script) == [5, 0, 7, "below -100%", "42%", "—"]


class TestNothingIsInvented:
    """A ticker nobody has prices for used to be compared at $100.00 and 25% volatility, with an order ticket."""

    @staticmethod
    def _provider(tmp_path, bars=()):
        import sqlite3

        from src.tui.state import DeskDataProvider

        db = tmp_path / "ohlcv.db"
        with sqlite3.connect(db) as c:
            c.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
            c.executemany("INSERT INTO ohlcv VALUES (?,?,?,?,?,?)", bars)
        return DeskDataProvider(ohlcv_db=str(db), chain_db=str(tmp_path / "chains.db"), cache_path=str(tmp_path / "none.json"))

    @staticmethod
    def _bars(n=260):
        import datetime as dt

        day, out, px = dt.date(2025, 12, 1), [], 50.0
        while len(out) < n:
            if day.weekday() < 5:
                px *= 1.012 if len(out) % 2 else 0.99
                out.append(("REAL", day.isoformat(), px, px * 1.01, px * 0.99, 1e6))
            day += dt.timedelta(days=1)
        return out

    def test_payoff_stops_when_no_price_is_known(self, tmp_path):
        from src.web_desk.builders import build_desk_express

        d = build_desk_express(ticker="ZZZZQ", allow_live=False, provider=self._provider(tmp_path))
        assert d["unavailable"] and d["spot"] is None and d["vehicles"] == [] and d["chart_reads"] == []
        assert "No price found for ZZZZQ" in d["verdict"]

    def test_a_modelled_option_price_says_so(self, tmp_path):
        from src.cli.guide import plain_english_vehicle_verdict
        from src.cli.render import render_express_table
        from src.structure.express import MODELED_PRICE
        from src.structure.types import DetailedView, VehicleComparison
        from src.web_desk.builders import build_desk_express

        d = build_desk_express(ticker="REAL", allow_live=False, provider=self._provider(tmp_path, self._bars()))
        options = [v for v in d["vehicles"] if v["vehicle"] != "Shares"]
        assert options and all(v["entry_price_context"] == MODELED_PRICE for v in options)
        row = VehicleComparison(
            vehicle="Single Option", description="Buy 35d 52C @ $1.00", legs=1, tfsa_legal=True, capital_at_risk_usd=100.0,
            cash_outlay_usd=100.0, max_profit_usd=500.0, friction_usd=4.0, friction_pct_of_reward=4.0, ev_mkt_net_usd=1.0,
            ev_view_net_usd=50.0, pop_view=0.5, rr_ratio=2.0, theta_per_day_usd=-1.0, delta_dollars=100.0,
            walk_away_label="Cancel above $1.05", recommended=True, entry_price_context=MODELED_PRICE)
        view = DetailedView(symbol="REAL", direction="BULLISH", target_move_pct=0.08, horizon_days=30)
        assert "get a live quote before you order" in plain_english_vehicle_verdict([row], view)
        cells = [str(c) for col in render_express_table([row], symbol="REAL", spot=50.0, view_desc="x").columns for c in col.cells]
        assert any("modelled price, no quote" in c for c in cells)

    def test_the_command_line_asks_for_a_price(self, tmp_path):
        from click.testing import CliRunner

        from src.cli.express import express_cmd

        p = self._provider(tmp_path)
        obj = {"ohlcv_db": p.ohlcv_db, "chain_db": p.chain_db, "cache_path": p.cache_path}
        r = CliRunner().invoke(express_cmd, ["ZZZZQ"], obj=obj)
        assert r.exit_code == 1 and "No price found for ZZZZQ" in r.output and "$100" not in r.output

    def test_custom_legs_need_a_price(self):
        import pytest

        from src.web_desk.builders import run_desk_options_analyze

        with pytest.raises(ValueError, match="No price is known"):
            run_desk_options_analyze({"ticker": "ZZZZQ", "legs": [{"strike": 100, "opt_type": "call"}]})


def test_the_crypto_ticket_dialog_reads_fields_the_ticket_has():
    from src.crypto_desk.staging import LeverageTicket
    from src.decision_hub.ui import js_eval_scorecard as js
    import re

    src = "\n".join(v for v in vars(js).values() if isinstance(v, str))
    body = src[src.index("async function stageCryptoFromEval"):src.index("async function openAlertPreviewModal")]
    used = set(re.findall(r"\bt\.(\w+)", body)) - {"gates"}
    assert used and used <= set(LeverageTicket.__dataclass_fields__), used - set(LeverageTicket.__dataclass_fields__)


def test_an_unfilled_crypto_order_has_no_entry_price(tmp_path, monkeypatch):
    from src.crypto_desk import paper_book as pb
    from src.now_desk import positions as pos

    row = {"id": 7, "coin": "BTC", "side": "long", "status": "working", "entry_px": 0.0, "mark_px": 49_000.0, "mark_stale": False,
           "net_pnl_usd": 0.0, "notional_usd": 0.0, "created_ms": 1_782_000_000_000, "stop_px": 46_000.0, "planned_risk_usd": 200.0}
    db = tmp_path / "paper.db"
    db.write_bytes(b"")
    monkeypatch.setattr(pb, "mark_positions", lambda live, book, db_path: [dict(row), {**row, "id": 8, "status": "open", "entry_px": 48_500.0}]
                        if book == pb.BOOK_DESK else [])
    monkeypatch.setattr(pos, "_query", lambda *a, **k: [])
    import inspect

    kw = {p: str(db) if p == "crypto_paper_db" else str(tmp_path / f"{p}.db")
          for p in inspect.signature(pos.open_positions).parameters if p.endswith("_db")}
    rows = {r["id"]: r for r in pos.open_positions(**kw) if r["book"] == "crypto"}
    assert rows["crypto:7"]["entry"] is None and rows["crypto:7"]["what"] == "waiting to fill"
    assert rows["crypto:8"]["entry"] == 48_500.0


def test_the_vix_line_never_prints_a_file_name():
    from src.notifications import _vix_text

    assert _vix_text(14.82, "CACHE") == "14.8" and _vix_text(14.82, "UNKNOWN") == "14.8"
    assert _vix_text(14.82, "CONTANGO") == "14.8 (CONTANGO)" and _vix_text(None, None) == "—"


class TestFillFormQuotes:
    """Test O1 measures a fill as its distance from the middle of the real quote. A guessed bid or ask changes the answer."""

    LEGS = [{"side": "SELL", "bid": 9.00, "ask": 9.08}, {"side": "BUY", "bid": 4.84, "ask": 4.92}]

    @staticmethod
    def _js(expr):
        import json
        import re
        import shutil
        import subprocess

        import pytest

        from src.web_desk.ui import js_core

        if not shutil.which("node"):
            pytest.skip("node is not installed")
        src = "\n".join(v for v in vars(js_core).values() if isinstance(v, str))
        fn = re.search(r"function creditQuote\(.*?\n\}\n", src, re.S).group(0)
        out = subprocess.run(["node", "-e", f"{fn}console.log(JSON.stringify({expr}))"], capture_output=True, text=True, check=True)
        return json.loads(out.stdout)

    def test_a_spread_is_quoted_from_its_legs(self):
        import pytest

        from src.structure.staging import package_quote

        assert package_quote(self.LEGS, is_credit=True) == pytest.approx((4.08, 4.24))
        flipped = [{**leg, "side": "BUY" if leg["side"] == "SELL" else "SELL"} for leg in self.LEGS]
        assert package_quote(flipped, is_credit=False) == pytest.approx((4.08, 4.24))
        assert package_quote([self.LEGS[0], {"side": "BUY", "bid": None, "ask": 4.92}], is_credit=True) == (None, None)
        assert package_quote([], is_credit=True) == (None, None)

    def test_the_web_form_gets_the_same_quote_or_a_blank(self):
        from src.fill_experiment import compute_concession_pct

        q = self._js("creditQuote(4.16, 4.08)")
        assert q == {"mid_price": 4.16, "bid": 4.08, "ask": 4.24}
        # The fill that used to read k = 0.23 from one button and 1.00 from another.
        assert round(compute_concession_pct("SELL", q["bid"], q["ask"], 4.13), 3) == 0.375
        blank = self._js("[creditQuote(4.16, null), creditQuote(0, 4.08), creditQuote(4.16, 4.30)]")
        assert all(b["bid"] is None and b["ask"] is None for b in blank)

    def test_a_ticket_without_a_quote_leaves_the_form_blank(self, tmp_path):
        from src.structure.staging import build_trade_staging_ticket

        dbs = {"own_picks_db": str(tmp_path / "p.db"), "paper_db": str(tmp_path / "t.db"), "fills_db": str(tmp_path / "f.db"),
               "ohlcv_db": str(tmp_path / "o.db"), "profile_path": str(tmp_path / "profile.json")}
        base = {"asset_type": "option", "ticker": "SPY", "strategy": "Bull Put", "is_credit": True, "mid_price": 4.16, "max_risk_usd": 3087}
        got = build_trade_staging_ticket(base, **dbs)
        assert got["bid"] is None and got["ask"] is None and "No bid and ask are stored" in got["ladder"]["step1_label"]
        got = build_trade_staging_ticket({**base, "legs": self.LEGS}, **dbs)
        assert (got["bid"], got["ask"]) == (4.08, 4.24) and "No bid and ask" not in got["ladder"]["step1_label"]

    def test_the_terminal_form_opens_blank(self):
        from src.tui.widgets import LogFillModal

        m = LogFillModal(ticker="SPY")
        assert m._bid is None and m._ask is None and m._limit is None

    @staticmethod
    def _ticket(tmp_path, **kw):
        import datetime as dt

        from src.structure.staging import build_trade_staging_ticket

        dbs = {"own_picks_db": str(tmp_path / "p.db"), "paper_db": str(tmp_path / "t.db"), "fills_db": str(tmp_path / "f.db"),
               "ohlcv_db": str(tmp_path / "o.db"), "profile_path": str(tmp_path / "profile.json")}
        days = kw.pop("days", 85)
        base = {"asset_type": "option", "ticker": "SPY", "strategy": "O1 Bull Put", "is_credit": True, "mid_price": 4.16, "bid": 4.08,
                "ask": 4.24, "max_risk_usd": 3087, "strikes_label": "705/670",
                "expiration": (dt.date.today() + dt.timedelta(days=days)).isoformat()}
        return build_trade_staging_ticket({**base, **kw}, **dbs)

    def test_the_o1_trade_has_one_name_whichever_button_opened_it(self, tmp_path):
        a = self._ticket(tmp_path)["default_fill_structure"]
        b = self._ticket(tmp_path, strategy="ETF Wide Spread (60-120d)", direction="LONG", opt_type="put")["default_fill_structure"]
        assert a == b and a.startswith("O1 Bull Put 705/670 20")
        for other in ({"days": 7}, {"ticker": "QQQ"}, {"strategy": "ETF Bear Call Spread", "direction": "SHORT", "opt_type": "call"},
                      {"strategy": "ETF Wide Spread (60-120d)", "direction": "SHORT"}):
            assert not self._ticket(tmp_path, **other)["default_fill_structure"].startswith("O1"), other

    def test_following_the_abort_price_stays_inside_the_cap(self):
        from src.fill_experiment import compute_concession_pct
        from src.structure.execution_plan import build_walk_away_ladder

        for mid, half in ((4.16, 0.08), (4.165, 0.085), (2.10, 0.04), (0.50, 0.01), (5.36, 0.18), (2.71, 0.16)):
            lad = build_walk_away_ladder(structure="x", is_credit=True, p_mid=mid, p_cross=mid - half, max_concession_k=0.35)
            assert compute_concession_pct("SELL", mid - half, mid + half, lad.p_walk) <= 0.35 + 1e-6, (mid, half, lad.p_walk)
            lad = build_walk_away_ladder(structure="x", is_credit=False, p_mid=mid, p_cross=mid + half, max_concession_k=0.35)
            assert compute_concession_pct("BUY", mid - half, mid + half, lad.p_walk) <= 0.35 + 1e-6, (mid, half, lad.p_walk)

    def test_a_trade_with_no_price_gets_no_order(self, tmp_path):
        got = self._ticket(tmp_path, mid_price=0, bid=None, ask=None, max_risk_usd=0)
        assert "no price is stored" in got["broker_ticket"] and "$0.0" not in got["broker_ticket"]
        assert got["ladder"]["p_mid"] is None and got["sizing"]["qty"] == 0 and "NO_QUOTE" in {g["code"] for g in got["gates"]}


class TestPaperOptionTrades:
    @staticmethod
    def _log(db, name, opt_type, strike, long_strike, price):
        import sqlite3

        from src.tui.state import DeskDataProvider

        ok = DeskDataProvider(paper_db=db).log_paper_option(
            ticker="SPY", strategy_name=name, expiration="2027-03-19", strike=strike, opt_type=opt_type,
            entry_price=price, long_strike=long_strike, max_loss_usd=3000.0)
        assert ok
        with sqlite3.connect(db) as con:
            return con.execute("SELECT entry_id, strategy_name FROM trades ORDER BY entry_id DESC LIMIT 1").fetchone()

    @pytest.mark.parametrize("name, opt_type, strike, long_strike, entry, exit_px, pnl", [
        ("ETF Wide Spread (60-120d)", "put", 705.0, 670.0, 4.16, 2.08, 208.0),
        ("O1 Bull Put", "put", 705.0, 670.0, 4.16, 2.08, 208.0),
        ("ETF Bear Call Spread", "call", 269.0, 271.0, 0.60, 0.30, 30.0),
        ("Cash-Secured Put", "put", 650.0, None, 5.00, 2.00, 300.0),
        ("Bull Call Debit", "call", 269.0, 275.0, 2.00, 3.00, 100.0),
        ("Long Call", "call", 720.0, None, 3.00, 4.00, 100.0),
    ])
    def test_a_cheaper_buy_back_is_a_gain_on_what_was_sold(self, tmp_path, name, opt_type, strike, long_strike, entry, exit_px, pnl):
        from src.structure.staging import close_paper_option

        db = str(tmp_path / "paper.db")
        eid, _ = self._log(db, name, opt_type, strike, long_strike, entry)
        assert close_paper_option(eid, exit_px, paper_db=db)["pnl_usd"] == pytest.approx(pnl)
        with pytest.raises(ValueError, match="already closed"):
            close_paper_option(eid, 0.0, paper_db=db)

    def test_the_wide_spread_is_stored_under_a_name_every_reader_knows(self, tmp_path):
        from src.utils import is_short_position

        _, stored = self._log(str(tmp_path / "paper.db"), "ETF Wide Spread (60-120d)", "put", 705.0, 670.0, 4.16)
        assert "Bull Put" in stored and is_short_position(stored)

    def test_the_close_box_starts_empty_and_an_empty_box_is_not_zero(self):
        from src.web_desk.ui import js_book_forensics

        text = "\n".join(v for v in vars(js_book_forensics).values() if isinstance(v, str))
        assert "* 0.5).toFixed" not in text and "if (!raw || isNaN(px)" in text


class TestASaveShowsAtOnce:
    def test_the_saved_page_is_dropped_by_a_save_even_while_it_is_being_built(self):
        from src.web_desk import freshness

        freshness.invalidate_desk_overview_cache()
        rows = [1]

        def slow_build():
            seen = {"rows": list(rows)}
            rows.append(2)                                  # a save lands while this page is being put together
            freshness.invalidate_desk_overview_cache()
            return seen

        try:
            assert freshness.cached_overview_call(slow_build) == {"rows": [1]}
            assert freshness.cached_overview_call(lambda: {"rows": list(rows)}) == {"rows": [1, 2]}
            assert freshness.cached_overview_call(lambda: {"rows": "not rebuilt"}) == {"rows": [1, 2]}
        finally:
            freshness.invalidate_desk_overview_cache()

    def test_every_desk_post_is_either_listed_as_read_only_or_clears_the_page(self):
        import inspect
        import re

        from src.web_desk import server

        text = inspect.getsource(server)
        posts = set(re.findall(r'"(/desk/api/[a-z/-]+)"', text[text.index("def do_POST"):]))
        assert server.DESK_READ_ONLY_POSTS <= posts
        assert {"/desk/api/options/paper-log", "/desk/api/log-pick", "/desk/api/close-pick", "/desk/api/close-option",
                "/desk/api/log-fill", "/desk/api/fill-markout", "/desk/api/import-ws-csv"} <= posts - server.DESK_READ_ONLY_POSTS
        assert text.index("invalidate_desk_overview_cache()        # before the reply") < text.index("class _ReusableThreadingHTTPServer")
