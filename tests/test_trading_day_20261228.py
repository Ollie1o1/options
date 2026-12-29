"""Faults found by running the desk on a live trading day (2026-12-28), one test per fault."""
from __future__ import annotations

import datetime as dt
import json
import shutil
import sqlite3
import subprocess
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from src import chain_archive as ca
from src.decision_hub import journal as jmod

ET = ZoneInfo("America/New_York")
DAY = "2026-12-28"


def _et(hh: int, mm: int = 0, day: str = DAY) -> dt.datetime:
    return dt.datetime.combine(dt.date.fromisoformat(day), dt.time(hh, mm), ET)


# ── Journal: an option trade has no P&L until its own quote is known ─────────

@pytest.mark.parametrize("vehicle", sorted(jmod.OPTION_JOURNAL_VEHICLES))
def test_an_open_option_trade_shows_no_profit_worked_out_from_the_share_price(vehicle: str) -> None:
    row = {"id": 1, "asset_class": "equity", "symbol": "SPY", "direction": "bull", "vehicle": vehicle, "entry_px": 728.08,
           "stop_px": 691.676, "exit_date": "2027-02-05", "max_risk_usd": 3129.78}
    marked, alerts = jmod.mark_open_decisions([row], equity_marks={"SPY": (740.23, "2026-12-24")}, today=dt.date(2026, 12, 28))
    assert marked[0]["unrealized_usd"] is None and marked[0]["live_r"] is None
    assert marked[0]["mark_basis"] == "option_not_priced"
    assert marked[0]["mark_px"] == 740.23 and marked[0]["dist_to_stop_pct"] > 0      # the share price still guards the stop
    assert not [a for a in alerts if a["code"] == "TARGET_HIT"]


def test_an_open_option_trade_still_warns_when_the_share_price_passes_its_stop() -> None:
    row = {"id": 1, "asset_class": "equity", "symbol": "SPY", "direction": "bull", "vehicle": "bull_put_spread", "entry_px": 728.08,
           "stop_px": 691.676, "max_risk_usd": 3129.78}
    _, alerts = jmod.mark_open_decisions([row], equity_marks={"SPY": (690.0, "2026-12-24")}, today=dt.date(2026, 12, 28))
    assert [a["code"] for a in alerts] == ["STOP_HIT"]


# ── Option archive: midday quotes are replaced by the evening's ──────────────

def _quote(symbol: str, strike: float, bid: float) -> Dict[str, Any]:
    return {"symbol": symbol, "contract": f"{symbol}P{strike:g}", "type": "put", "strike": strike, "expiration": "2027-01-29",
            "bid": bid, "ask": bid + 0.1, "bid_size": 5, "ask_size": 5, "iv": 0.2, "delta": -0.25, "gamma": 0.01, "theta": -0.02,
            "vega": 0.1, "rho": 0.0, "open_interest": 100, "volume": 10, "last_trade_time": None, "spot": 600.0,
            "snapshot_ts": "x", "source": "test"}


def _stored(db: Path, table: str = "chain_snapshots") -> List[Any]:
    with closing(sqlite3.connect(db)) as con:
        return con.execute(f"SELECT symbol, contract, bid FROM {table} WHERE snap_date=? ORDER BY 1, 2", (DAY,)).fetchall()


def _archive(db: Path, symbols: List[str], bid: float, now: dt.datetime, strikes=(600.0,), fail=(), **kw: Any) -> Dict[str, Any]:
    stats: Dict[str, Any] = {}

    def fetch(s: str) -> List[Dict[str, Any]]:
        if s in fail:
            raise RuntimeError("feed error")
        return [_quote(s, k, bid) for k in strikes]

    ca.archive_symbols(symbols, db_path=str(db), today=DAY, now=now, fetcher=fetch, stats=stats, earnings_db="missing.db", **kw)
    return stats


def test_the_evening_run_replaces_quotes_stored_during_the_day(tmp_path: Path) -> None:
    db = tmp_path / "chains.db"
    _archive(db, ["SPY"], 1.0, _et(11), strikes=(600.0, 610.0))
    st = _archive(db, ["SPY"], 2.0, _et(18, 15), strikes=(600.0, 590.0))
    assert _stored(db) == [("SPY", "SPYP590", 2.0), ("SPY", "SPYP600", 2.0)]          # no midday contract is left behind
    assert (st["archived"], st["already"]) == (1, 0)
    assert _archive(db, ["SPY"], 3.0, _et(18, 45))["already"] == 1                    # closing quotes are kept
    assert _stored(db)[0][2] == 2.0


def test_the_evening_run_also_covers_a_stock_only_the_daytime_update_asked_for(tmp_path: Path) -> None:
    db = tmp_path / "chains.db"
    _archive(db, ["SPY", "HOTT"], 1.0, _et(11))
    st = _archive(db, ["SPY"], 2.0, _et(18, 15))
    assert [r[2] for r in _stored(db)] == [2.0, 2.0] and st["symbols"] == 2


def test_a_failed_evening_fetch_is_a_failure_even_though_midday_quotes_exist(tmp_path: Path) -> None:
    db = tmp_path / "chains.db"
    _archive(db, ["SPY"], 1.0, _et(11))
    st = _archive(db, ["SPY"], 2.0, _et(18, 15), fail=("SPY",))
    assert st["failed"] == ["SPY"] and st["already"] == 0 and not ca.archive_complete(st)
    assert _stored(db) == [("SPY", "SPYP600", 1.0)]
    with closing(sqlite3.connect(db)) as con:
        assert ca.daytime_symbols(con, DAY) == {"SPY"}


def test_a_second_update_during_the_day_keeps_the_first_quotes(tmp_path: Path) -> None:
    db = tmp_path / "chains.db"
    _archive(db, ["SPY"], 1.0, _et(11))
    assert _archive(db, ["SPY"], 2.0, _et(15))["already"] == 1


def test_an_earlier_day_and_quotes_without_a_time_are_left_alone(tmp_path: Path) -> None:
    db = tmp_path / "chains.db"
    _archive(db, ["SPY"], 1.0, _et(11))
    assert _archive(db, ["SPY"], 2.0, _et(18, 15, "2026-12-29"))["already"] == 1       # another day's evening
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("DELETE FROM archive_quote_times")
    assert _archive(db, ["SPY"], 2.0, _et(18, 15))["already"] == 1


def test_a_cloud_night_replaces_midday_quotes_on_the_pc(tmp_path: Path) -> None:
    from src import cloud_records as cr

    pc, night = tmp_path / "pc.db", tmp_path / "night.db"
    _archive(pc, ["SPY"], 1.0, _et(11), strikes=(600.0, 610.0))
    _archive(night, ["SPY"], 2.0, _et(18, 15))
    with closing(sqlite3.connect(pc)) as conn, conn:
        conn.execute("ATTACH DATABASE ? AS night", (str(night),))
        got = cr.merge_chain_day(conn, DAY)
        conn.commit()
        conn.execute("DETACH DATABASE night")
    assert got["symbols"] == 1 and _stored(pc) == [("SPY", "SPYP600", 2.0)]


def test_the_option_odds_study_never_starts_from_midday_quotes(tmp_path: Path) -> None:
    from src.odds import pop_forward as pf

    db = tmp_path / "chains.db"
    _archive(db, ["SPY"], 1.0, _et(11))
    got = pf.record(dt.date(2026, 12, 29), archive_db=str(db), ohlcv_db=str(tmp_path / "none.db"), log_path=str(tmp_path / "log.jsonl"),
                    accepted_for=lambda s: [])
    assert not any(got.values()) and not (tmp_path / "log.jsonl").exists()


# ── Prices: a stock that was bought out stops being waited for ───────────────

def _prices(path: Path, rows: Dict[str, List[str]]) -> str:
    from src.breakout.refresh import _SCHEMA

    with closing(sqlite3.connect(path)) as con, con:
        con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL, PRIMARY KEY(ticker,date))")
        con.executescript(_SCHEMA)
        for tk, days in rows.items():
            con.executemany("INSERT INTO ohlcv VALUES (?,?,1,1,1,1)", [(tk, d) for d in days])
    return str(path)


def _answers(path: str, ticker: str, days: List[str], error: str, accepted: int = 0) -> None:
    with closing(sqlite3.connect(path)) as con, con:
        con.executemany("INSERT INTO price_fetches(ticker,end_exclusive,fetched_at,source,adjustment,accepted,error) VALUES (?,?,?,'s','a',?,?)",
                        [(ticker, d, f"{d}T23:00:00+00:00", accepted, error) for d in days])


GONE = "Response omitted 25 previously stored dates (only 1 terminal bar(s) returned; symbol likely delisted/acquired); refused partial replacement"
SESSIONS = ["2026-12-10", "2026-12-11", "2026-12-14", "2026-12-15", "2026-12-16"]


def test_a_stock_the_provider_stopped_serving_is_no_longer_waited_for(tmp_path: Path) -> None:
    from src.breakout.refresh import inactive_ohlcv_tickers

    db = _prices(tmp_path / "p.db", {"GONE": SESSIONS, "HALT": SESSIONS, "BACK": SESSIONS, "NEWS": SESSIONS})
    late = ["2026-12-22", "2026-12-23", "2026-12-24"]
    _answers(db, "GONE", late, GONE)
    _answers(db, "HALT", late, "Provider left out the 2026-12-17 session")      # a halted stock keeps its history
    _answers(db, "BACK", late, GONE)
    _answers(db, "BACK", ["2026-12-26"], "", accepted=1)                        # served again since
    _answers(db, "NEWS", late[:1], GONE)                                        # one bad answer proves nothing
    got = inactive_ohlcv_tickers(db, through="2026-12-24")
    assert "GONE" in got and not {"HALT", "BACK", "NEWS"} & got


def test_the_marketaxess_takeover_is_on_the_list() -> None:
    from src.equity_playbooks.universe import DELISTED_OR_ACQUIRED

    assert "MKTX" in DELISTED_OR_ACQUIRED


def test_the_discover_record_does_not_wait_for_stocks_that_no_longer_trade(tmp_path: Path) -> None:
    from src.topdown import forward_log as F

    hub = SimpleNamespace(board=SimpleNamespace(as_of="2026-12-24"), snapshot=SimpleNamespace(ohlcv_as_of="2026-12-24", degraded_scanners=()),
                          lenses=[], ohlcv={"SPY": (["2026-12-24"], None, None), "AES": (["2026-11-27"], None, None)})
    with patch("src.topdown.hub.build_hub", return_value=hub):
        assert F.run_snapshot(db_path=str(tmp_path / "a.db"), expected_session="2026-12-24")["complete"] is True
        hub.ohlcv["NVDA"] = (["2026-12-23"], None, None)
        late = F.run_snapshot(db_path=str(tmp_path / "b.db"), expected_session="2026-12-24")
    assert late["complete"] is False and late["lagging"] == ["NVDA"]


# ── Figures on the screens ───────────────────────────────────────────────────

def _node(script: str) -> Any:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    out = subprocess.run([node, "-"], input=script, capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout)


def test_days_to_expiry_count_from_today_not_from_the_evening_of_the_quote() -> None:
    from src.structure.chain_data import days_left

    today = dt.date(2026, 12, 28)
    assert days_left("2027-03-19", 93, today=today) == 81
    assert days_left("2026-12-24", 8, today=today) == 0
    assert days_left("not a date", 30, today=today) == 30


def test_the_closed_options_total_counts_trades_that_hold_only_prices(tmp_path: Path) -> None:
    from src.structure.staging import build_pnl_attribution

    db = tmp_path / "paper.db"
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE trades (entry_id INTEGER, ticker TEXT, status TEXT, strategy_name TEXT, type TEXT, strike REAL, "
                    "expiration TEXT, entry_price REAL, exit_price REAL, net_credit REAL, quantity REAL, pnl_usd REAL)")
        con.executemany("INSERT INTO trades VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", [
            (1, "AAA", "CLOSED", "Long Call", "call", 100.0, "2026-12-18", 3.0, 1.0, None, 1.0, -200.0),
            (2, "BBB", "CLOSED", "Long Call", "call", 100.0, "2026-12-18", 4.0, 1.5, None, 2.0, None),
            (3, "CCC", "OPEN", "Long Call", "call", 100.0, "2027-01-15", 4.0, None, None, 1.0, None)])
    out = build_pnl_attribution(own_picks_db=str(tmp_path / "picks.db"), fills_db=str(tmp_path / "fills.db"), paper_db=str(db))
    assert out["closed_options_count"] == 2
    assert out["closed_options_pnl_usd"] == -700.0        # -$200 stored, and -$500 worked out from 4.00 to 1.50 on two


def test_a_record_that_holds_only_a_day_is_not_given_an_hour() -> None:
    from src.mission_control import _capture_label, _parse_ts_utc

    assert _capture_label(_parse_ts_utc("2026-12-28")) == "2026-12-28"
    assert _capture_label(_parse_ts_utc("2026-12-28T03:15:00+00:00")) == "2026-12-28 03:15 UTC"
    assert _capture_label(None) is None


def test_price_coverage_never_passes_its_target() -> None:
    from src.topdown import broad_screener as bs

    with patch.object(bs, "build_expanded_universe", return_value=["AAA", "BBB", "CCC"]):
        got = bs.get_universe_coverage_stats(ohlcv_tickers=["AAA", "BBB", "OLD1", "OLD2"], chain_db="none.db", occ_db="none.db")
    assert (got["ohlcv_count"], got["expanded_target_count"]) == (2, 3)


def test_a_put_bought_outright_makes_most_with_the_share_price_at_zero() -> None:
    from src.tui import options_engine as oe

    source = Path(oe.__file__).read_text(encoding="utf-8")
    assert "np.concatenate([[0.01], np.linspace(" in source


# ── Signals from another month ───────────────────────────────────────────────

def test_the_option_signal_list_leaves_out_a_stock_last_stored_weeks_ago(tmp_path: Path) -> None:
    from src.alpha import options_for_shares as ofs

    db = tmp_path / "chains.db"
    newest, old = dt.date.today() - dt.timedelta(days=2), dt.date.today() - dt.timedelta(days=20)
    with closing(sqlite3.connect(db)) as con, con:
        con.execute("CREATE TABLE chain_snapshots (symbol TEXT, snap_date TEXT, type TEXT, strike REAL, expiration TEXT, bid REAL, "
                    "ask REAL, iv REAL, delta REAL, gamma REAL, open_interest REAL, spot REAL)")
        for sym, day in (("NEW", newest), ("OLD", old)):
            con.execute("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                        (sym, day.isoformat(), "call", 100.0, "2027-06-18", 1.0, 1.1, 0.3, 0.5, 0.01, 10.0, 100.0))

    def fake(sym: str, day: str, rows: List[Dict[str, Any]], **_kw: Any) -> Any:
        return SimpleNamespace(ticker=sym, signal_label="NEUTRAL", cw_iv_spread_vp=0.0, put_smirk_vp=0.0)

    with patch.object(ofs, "_compute_ticker_signal", side_effect=fake):
        everyone = ofs._scan_option_signals_for_shares(chain_db=str(db), symbols=None, max_snap_age_days=30)
        by_name = ofs._scan_option_signals_for_shares(chain_db=str(db), symbols=["OLD"], max_snap_age_days=30)
    assert [s.ticker for s in everyone] == ["NEW"]
    assert [s.ticker for s in by_name] == ["OLD"]


def test_the_short_volume_list_holds_one_week(tmp_path: Path) -> None:
    from src import finra_flow as ff

    db = str(tmp_path / "finra.db")
    ff.ensure_db(db)
    with closing(sqlite3.connect(db)) as con, con:
        con.executemany("INSERT INTO regsho_daily (trade_date, symbol, short_vol, total_vol, short_ratio, fetched_at) VALUES (?,?,?,?,?,?)",
                        [("2026-12-24", "NEW", 6e5, 1e6, 0.6, "x"), ("2026-11-27", "OLD", 6e5, 1e6, 0.6, "x")])
    assert [r.symbol for r in ff.scan_finra_flow_signals(db_path=db)] == ["NEW"]
    assert [r.symbol for r in ff.scan_finra_flow_signals(db_path=db, symbols=["OLD"])] == ["OLD"]


# ── Prediction markets ───────────────────────────────────────────────────────

def test_other_countries_votes_and_side_bets_are_not_us_policy() -> None:
    from src.alpha.macro_plumbing import classify_policy_theme, unusable_policy_contract

    assert unusable_policy_contract("Will voter turnout in the first round of the 2026 Serbia presidential election be 35-40%?")
    assert unusable_policy_contract("Will Satoshi move any Bitcoin in 2026?")
    assert classify_policy_theme("Will Xavier Bertrand win the 2027 French presidential election?") == "macro_other"
    assert classify_policy_theme("Will Jon Ossoff win the 2028 US Presidential Election?") == "fiscal_policy"
    assert classify_policy_theme("Will Trump win the 2028 presidential election?") == "fiscal_policy"


# ── The morning check looks at every book ────────────────────────────────────

def test_the_morning_check_reports_exits_due_outside_the_stock_picks() -> None:
    from src.cli import morning_ritual as mr

    rows = [{"symbol": "AAPL", "book": "journal", "book_label": "Journal", "needs": [{"level": "act", "text": "Exit date is today"}]},
            {"symbol": "XYZ", "book": "journal", "book_label": "Journal", "needs": [{"level": "watch", "text": "Near its stop"}]},
            {"symbol": "SPY", "book": "core", "book_label": "Core", "needs": [{"level": "act", "text": "Rebalance"}]}]
    with patch("src.now_desk.positions.open_positions", return_value=rows):
        got = mr._other_open_positions(SimpleNamespace(), None)
    assert [r["symbol"] for r in got] == ["AAPL", "XYZ"]
    with patch("src.now_desk.positions.open_positions", side_effect=OSError("locked")):
        assert mr._other_open_positions(SimpleNamespace(), None) == []


# ── Crypto wording and signs ─────────────────────────────────────────────────

@pytest.mark.parametrize("regime, etf, want", [
    ("spot_outflows", 20.0, "Coinbase pays less than other exchanges"),
    ("spot_outflows", None, "Coinbase pays less than other exchanges"),
    ("spot_outflows", -300.0, "Persistent spot outflows"),
    ("spot_inflows", -20.0, "Coinbase pays more than other exchanges"),
    ("spot_inflows", 300.0, "Persistent spot inflows"),
])
def test_the_spot_flow_names_who_is_selling(regime: str, etf: Any, want: str) -> None:
    from src.crypto_desk.intermarket import spot_flow_label

    assert spot_flow_label({"regime": regime, "etf_5d_sum_usd_m": etf}) == want


def test_a_puts_break_even_is_shown_as_a_fall() -> None:
    from src.crypto_desk.ui import js_core, js_desk_book

    core = next(v for v in vars(js_core).values() if isinstance(v, str) and "const spct" in v)
    keep = "\n".join(ln for ln in core.splitlines() if ln.startswith(("const spct", "const beMove")))
    got = _node("const ok=x=>x!==null&&x!==undefined, na='-', pct=(x,d=1)=>(x*100).toFixed(d)+'%';\n" + keep +
                "\nconsole.log(JSON.stringify([beMove(0.064,true), beMove(0.064,false), beMove(null,true)]))")
    assert got == ["-6.4%", "+6.4%", "-"]
    page = "".join(v for v in vars(js_desk_book).values() if isinstance(v, str))
    assert "spct(v.option_be_frac" not in page and "spct(veh.long_option.breakeven_move_frac" not in page


def test_the_volatility_ratio_names_the_two_figures_it_is_made_of() -> None:
    from src.crypto_desk.vehicle import compare_perp_vs_option

    got = compare_perp_vs_option(coin="BTC", option_type="put", spot_px=88000.0, strike_px=85000.0, dte_days=30.0, option_iv=0.60,
                                 hourly_funding_rate=0.00001, rv_annual=0.64, dvol_annual=0.6336)
    assert "0.99" in got.verdict_reason and "index 63% against 64%" in got.verdict_reason


# ── Words, tables and the heat map ───────────────────────────────────────────

def test_codes_reach_the_page_as_words_and_file_names_stay_whole() -> None:
    from src.web_words import WORDS_JS

    script = "const document={addEventListener(){},querySelectorAll(){return []}}, window=globalThis;\n" + WORDS_JS + (
        "\nconsole.log(JSON.stringify(['chain: no_receipt; skipped_job', 'DECISION_HUB_PICKS', 'see docs/DECISION_RULE_20261015.md', "
        "'run src/daily_archive.py', 'daily_archive ran'].map(wordsIn)))")
    assert _node(script) == ["chain: no record; skipped job", "Ideas picks, forward", "see docs/DECISION_RULE_20261015.md",
                             "run src/daily_archive.py", "daily_archive ran"]


def test_row_stripes_do_not_paint_over_the_bars_in_a_cell() -> None:
    from src import web_chrome

    css = "".join(v for v in vars(web_chrome).values() if isinstance(v, str))
    stripes = [ln for ln in css.splitlines() if "nth-child(even)" in ln and "background" in ln]
    assert stripes and all("background-color" in ln for ln in stripes)


def test_the_log_form_keeps_the_idea_it_was_opened_for() -> None:
    from src.decision_hub.ui import js_core, js_eval_scorecard

    page = "".join(v for m in (js_core, js_eval_scorecard) for v in vars(m).values() if isinstance(v, str))
    assert "S.evalLogFor = d" in page and page.count("S.evalLogFor") >= 2


def test_the_launcher_prefers_the_environment_the_scheduled_jobs_use() -> None:
    source = (Path(__file__).resolve().parents[1] / "run.py").read_text(encoding="utf-8")
    assert source.index('".venv"') < source.index('"venv"')
    assert 'os.path.join(_project_root, "venv", ".' not in source


# ── News ideas: the contract's own words decide the side ─────────────────────

@pytest.mark.parametrize("question, theme, side", [
    ("Will the Fed increase interest rates by 25 bps after the January 2027 meeting?", "fed_rates", "bear"),
    ("Will the Fed decrease interest rates by 25 bps after the January 2027 meeting?", "fed_rates", "bull"),
    ("Will there be no change in Fed interest rates after the January 2027 meeting?", "fed_rates", None),
    ("US x Iran effective ceasefire continues through December 31, 2026?", "geopolitics", None),
    ("Will the US invade Iran?", "geopolitics", "bull"),
])
def test_a_policy_contract_points_the_way_it_reads(question: str, theme: str, side: Any) -> None:
    from src.decision_hub.thesis_engine import policy_question_side

    assert policy_question_side(question, theme) == side


def test_a_rate_rise_lists_what_it_helps_and_hurts_the_right_way_round() -> None:
    from src.decision_hub.thesis_engine import _transmission_for

    cut, hike = _transmission_for("fed_rates", "TLT", "bull"), _transmission_for("fed_rates", "TLT", "bear")
    assert "TLT" in cut["beneficiaries"] and "XLF" in cut["pressured"]
    assert "TLT" in hike["pressured"] and "XLF" in hike["beneficiaries"]


def test_a_contract_that_ends_in_two_years_makes_no_three_week_idea() -> None:
    from src.decision_hub.thesis_engine import _policy_contract_usable

    today = dt.date(2026, 12, 28)
    far = {"question": "Will Jon Ossoff win the 2028 US Presidential Election?", "end_date": "2028-11-08", "theme": "fiscal_policy"}
    near = {"question": "Will the Fed increase interest rates by 25 bps after the January 2027 meeting?", "end_date": "2027-01-28",
            "theme": "fed_rates"}
    assert not _policy_contract_usable(far, today) and _policy_contract_usable(near, today)


def test_an_idea_logged_on_the_wrong_side_of_a_fed_contract_is_not_graded() -> None:
    from src.decision_hub.thesis_engine import thesis_void_reason

    row = {"trigger_type": "ACTIVE_POLICY_EVENT", "title": "Fed & Interest Rates: Will the Fed increase interest rates by 25 bps?",
           "summary_json": "{}"}
    assert thesis_void_reason({**row, "direction": "bull"}) and thesis_void_reason({**row, "direction": "bear"}) is None


# ── Small print ──────────────────────────────────────────────────────────────

def test_a_simulated_profit_that_is_only_chance_gets_no_colour() -> None:
    from src.crypto_desk.ui import js_core

    core = next(v for v in vars(js_core).values() if isinstance(v, str) and "const evTxt" in v)
    body = core[core.index("const evTxt"):core.index("const beMove")]
    helpers = "\n".join(ln for ln in core.splitlines() if ln.startswith(("const usd", "const susd", "const sgn", "const ok", "const na")))
    out = _node(helpers + "\n" + body + "\nconsole.log(JSON.stringify([evTxt({ev_usd:7.26,ev_se_usd:3.9,n_paths:2000}), "
                "evTxt({ev_usd:-0.001,ev_se_usd:4,n_paths:2000}), evTxt({ev_usd:-18.9})]))")
    assert 'class=""' in out[0] and "± $8" in out[0]
    assert "-$0.00" not in out[1]
    assert 'class="warn"' in out[2] and "±" not in out[2]


def test_the_playbook_table_has_names_and_horizons() -> None:
    from src.radar.playbooks import list_playbooks
    from src.web_desk import builders

    rows = builders._playbook_rows(list_playbooks(include_closed=True))
    assert rows and all(r["horizon_label"] and r["label"] for r in rows)


def test_a_saved_time_is_shown_in_the_readers_own_time() -> None:
    from src.web_desk.ui import js_core

    page = "".join(v for v in vars(js_core).values() if isinstance(v, str))
    body = page[page.index("function stampText"):page.index("function usd(")]
    got = _node("process.env.TZ='America/New_York';\n" + body + "\nconsole.log(JSON.stringify([stampText('2026-12-27T23:13:05Z'), stampText('')]))")
    assert got[0].startswith("Dec 27") and "6:13" in got[0] and got[1] == ""


def test_the_heat_map_names_its_shocks_in_percent() -> None:
    from src import options_chart_read as ocr
    from src.profile import UserProfile

    read = ocr.build_position_heatmap_read(
        {"ticker": "SPY", "spot": 580.0, "structure_name": "Bull Put Spread", "is_credit": True, "tfsa_legal": False, "friction_pct": 0.04,
         "max_risk_usd": 450.0, "max_profit_usd": 150.0, "delta_dollars": 180.0, "theta_per_day_usd": 3.5, "vega_per_1pct_usd": -18.0,
         "pop_mkt": 0.72, "breakevens": [563.5], "grid_price_shocks": [-0.15, 0.0, 0.15], "grid_iv_shocks": [0.2, 0.0, -0.2],
         "grid_pnl": [[-410.0, -90.0, 80.0], [-360.0, 0.0, 120.0], [-290.0, 65.0, 145.0]]},
        profile=UserProfile(account_type="taxable", risk_budget_usd=300.0))
    text = json.dumps(read, default=str)
    assert "-15% px" in text and "-0% px" not in text


def test_a_small_chart_in_a_table_stays_a_table_cell() -> None:
    from src import web_chrome

    css = "".join(v for v in vars(web_chrome).values() if isinstance(v, str))
    assert "td.spark-box { display: table-cell; }" in css


def test_labels_are_not_left_half_in_capitals() -> None:
    from src.web_words import WORDS_JS

    script = "const document={addEventListener(){},querySelectorAll(){return []}}, window=globalThis;\n" + WORDS_JS + (
        "\nconsole.log(JSON.stringify(['AAPL: TIME EXIT DUE', 'TESTED SETUP', 'IN PROGRESS', '1Y BULL STACK', '2-LENS CONFLUENCE']"
        ".map(t => wordsIn(t, true))))")
    assert _node(script) == ["AAPL: time exit due", "Tested setup", "In progress", "1Y bull stack", "2-Lens confluence"]


def test_a_negative_dollar_figure_carries_its_sign_first() -> None:
    from src.crypto_desk import deribit_gex

    source = Path(deribit_gex.__file__).read_text(encoding="utf-8")
    assert 'return f"{sign}${av / 1e6:,.1f}M"' in source


def test_a_related_tickers_reason_is_turned_round_with_its_side(tmp_path: Path) -> None:
    from src.decision_hub import ripple_graph as rg

    db = tmp_path / "px.db"
    days = [(dt.date(2026, 11, 1) + dt.timedelta(days=i)).isoformat() for i in range(55)]
    _prices(db, {"TLT": days, "GLD": days, "XLF": days, "QQQ": days, "IWM": days})
    kw = dict(theme="fed_rates", primary_symbol="TLT", ohlcv_db=str(db), vol_db=str(tmp_path / "v.db"),
              crypto_market_db=str(tmp_path / "c.db"), limit=8)
    cut = {r["symbol"]: r for r in rg.rank_unpriced_ripples(primary_direction="bull", **kw)}
    hike = {r["symbol"]: r for r in rg.rank_unpriced_ripples(primary_direction="bear", **kw)}
    both = set(cut) & set(hike)
    assert both
    for sym in both:
        assert cut[sym]["direction"] != hike[sym]["direction"]
        assert not cut[sym]["rationale"].startswith("The reverse of") and hike[sym]["rationale"].startswith("The reverse of: ")


def _chain(expiries: Dict[str, int], iv: float = 0.30) -> Dict[str, List[Dict[str, Any]]]:
    return {exp: [{"dte": dte, "strike": 100.0 + k, "iv": iv, "mid": 3.0, "bid": 2.95, "ask": 3.05, "spread_bps": 300.0} for k in (-5, 0, 5)]
            for exp, dte in expiries.items()}


def test_an_expiry_before_earnings_is_not_marked_as_holding_them() -> None:
    """Quotes from 16 December, read on the 28th: 22 January was 37 days off then and is 25 now, before earnings in 31."""
    from src.decision_hub.market_odds import summarize_expiry_surface

    chain = _chain({"2027-01-22": 37, "2027-01-29": 44, "2027-03-19": 93})
    rows = summarize_expiry_surface(by_exp_calls=chain, by_exp_puts={}, spot_px=100.0, earnings_days=31, today=dt.date(2026, 12, 28))
    held = {r["expiration"]: r["contains_earnings"] for r in rows}
    assert held == {"2027-01-22": False, "2027-01-29": True, "2027-03-19": True}
    assert [r["days_left"] for r in rows] == [25, 32, 81]
    assert "32 days" in next(r for r in rows if r["expiration"] == "2027-01-29")["inflation_reason"]


def test_an_options_name_says_how_long_it_still_runs() -> None:
    from src.decision_hub.scenarios import _expiry_words

    assert _expiry_words("2027-03-19", 93.0, today=dt.date(2026, 12, 28)) == "2027-03-19, 81 days left"
    assert _expiry_words("2026-12-29", 13.0, today=dt.date(2026, 12, 28)) == "2026-12-29, 1 day left"
    assert _expiry_words(None, 90.0) == "about 90 days"


def test_the_risk_check_names_the_account_it_measures_against() -> None:
    """The bar at the top counts every book against all capital; this check counts one market against its own account."""
    from src.decision_hub.gate import evaluate_prebuy_gate

    v = {"id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False, "cost_drag_pct": 4.0, "cost_usd": 5.0,
         "right_1sd_usd": 200.0, "max_loss_usd": 300.0}
    kw = dict(symbol="SPY", direction="bull", spot_px=100.0, stop_px=95.0, target_px=110.0, horizon_days=3.0, risk_usd=300.0,
              equity_usd=15_000.0, selected_vehicle=v, all_vehicles=[v], spread_or_slip_bps=6.0, execution_window_note="OK",
              open_heat_usd=3_737.0, max_portfolio_heat_pct=10.0)
    for market, name in (("equity", "stock account"), ("crypto", "crypto account")):
        chk = next(c for c in evaluate_prebuy_gate(asset_class=market, **kw)["checks"] if c["id"] == "risk_budget")
        assert chk["status"] == "red" and "26.9%" in chk["headline"] and name in chk["headline"]


def test_a_stock_with_no_new_price_says_so_and_cannot_be_logged() -> None:
    from src.decision_hub.engine import price_behind_note
    from src.decision_hub.ui.js_eval_answer import JS_EVAL_ANSWER

    note = price_behind_note("MKTX", "2026-12-16", "2026-12-24")
    assert note and "2026-12-16" in note and "2026-12-24" in note
    assert price_behind_note("SPY", "2026-12-24", "2026-12-24") == ""
    assert price_behind_note("AAPL", "2026-12-23", "2026-12-24") == ""      # one missed night is not a dead stock
    assert "d.price_note" in JS_EVAL_ANSWER


def test_a_desk_command_never_starts_the_old_screener(monkeypatch: pytest.MonkeyPatch) -> None:
    """`python -m src web` used to open the old terminal screener, which runs its upkeep and can log paper trades."""
    import runpy
    import sys

    import src.cli.main as desk
    import src.options_screener as old

    ran: List[str] = []
    monkeypatch.setattr(old, "main", lambda: ran.append("old screener"))
    monkeypatch.setattr(desk.cli, "main", lambda *a, **k: ran.append("opt"))
    monkeypatch.setattr(sys, "prefix", sys.base_prefix + "-venv")
    for argv, want in ((["src", "web"], "opt"), (["src", "lab", "capture-health"], "opt"), (["src", "--help-me"], "old screener")):
        monkeypatch.setattr(sys, "argv", argv)
        ran.clear()
        runpy.run_module("src", run_name="__main__")
        assert ran == [want]


def test_the_bad_week_line_says_what_the_trade_adds_in_dollars() -> None:
    from src.decision_hub.gate import evaluate_prebuy_gate

    v = {"id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False, "cost_drag_pct": 4.0, "cost_usd": 5.0,
         "right_1sd_usd": 200.0, "max_loss_usd": 300.0}
    kw = dict(asset_class="equity", symbol="SPY", direction="bull", spot_px=100.0, stop_px=95.0, target_px=110.0, horizon_days=3.0,
              risk_usd=300.0, equity_usd=15_000.0, selected_vehicle=v, all_vehicles=[v], spread_or_slip_bps=6.0,
              execution_window_note="OK", open_heat_usd=0.0, max_portfolio_heat_pct=10.0)
    for added, words in ((251.0, "adds about $251 to"), (-80.0, "takes about $80 off")):
        gate = evaluate_prebuy_gate(book_impact={"available": True, "marginal_bad_week_usd": added}, **kw)
        assert words in next(c for c in gate["checks"] if c["id"] == "risk_budget")["detail"]


def test_nothing_is_cut_off_at_the_side_of_a_phone() -> None:
    from src import web_chrome
    from src.web_desk.ui.shell import SHELL_BODY

    css = "".join(v for v in vars(web_chrome).values() if isinstance(v, str))
    phone = css[css.index("/* Phones: wrap"):][:700]
    for rule in ("div.btn-pair { flex-wrap: wrap; }", ".seg { flex-wrap: wrap;", ".cr-compact .cr-fac { grid-template-columns: minmax(0, 1fr) auto; }"):
        assert rule in phone
    assert 'flex-wrap:wrap"><span id="l-mc-meta"' in "".join(line.strip() for line in SHELL_BODY.splitlines())


def test_a_missing_day_change_is_a_dash_and_never_plus_zero() -> None:
    from src.web_desk.ui import js_radar

    js = next(v for v in vars(js_radar).values() if isinstance(v, str) and "function chgCell(" in v)
    fn = js[js.index("function chgCell("):]
    fn = fn[:fn.index("\n}\n") + 3]
    assert _node(fn + "console.log(JSON.stringify([null, undefined, -0.04, 1.26, -2.5].map(chgCell)))") == [
        '<td class="num muted">—</td>', '<td class="num muted">—</td>', '<td class="num">0.0%</td>',
        '<td class="num good">+1.3%</td>', '<td class="num bad">-2.5%</td>']


def test_the_terminal_names_an_expiry_by_the_days_it_has_left() -> None:
    from src.tui.options_engine import clip_words, expiry_label, front_expiry

    today = dt.date(2026, 12, 28)
    legs = [SimpleNamespace(expiration="2027-03-19"), SimpleNamespace(expiration="2027-01-15")]
    assert expiry_label("2027-03-19", 93, today=today) == "03-19 (81d)"
    assert expiry_label("01-15/03-19", 30, legs, today=today) == "01-15/03-19 (18d)"
    assert front_expiry("01-15/03-19", legs) == "2027-01-15" and front_expiry("2027-03-19", ()) == "2027-03-19"
    assert clip_words("Weight 30% · 12-1m +38.5%", 40) == "Weight 30% · 12-1m +38.5%"
    assert clip_words("Weight 30% · 12-1m +38.5%", 23) == "Weight 30% · 12-1m…"       # never half a number


def test_the_terminals_key_hints_keep_their_letters() -> None:
    import re

    for name in ("options_tab", "widgets", "app"):
        source = (Path(__file__).parents[1] / "src" / "tui" / f"{name}.py").read_text(encoding="utf-8")
        assert not re.findall(r"(?<!\\)\[[a-z]\] [A-Z]\w+", source), name


def test_the_options_page_shows_both_dates_of_a_calendar() -> None:
    from src.web_desk.ui import js_options_hub

    js = "".join(v for v in vars(js_options_hub).values() if isinstance(v, str))
    assert "(r.expiration||'').slice(5)" not in js and "expiryCell(r)" in js
