"""The display bugs found in the 2026-12-23 interface audit: each test fails on the code as it was then."""
from __future__ import annotations

import datetime as dt
import json
import re
import shutil
import sqlite3
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

from src.alpha.macro_plumbing import (
    classify_policy_theme,
    mentions_any,
    unusable_policy_contract,
    usable_policy_markets,
)

UTC = dt.timezone.utc


# ── Prediction-market questions are matched on whole words ────────────────────

def test_words_are_matched_whole_not_as_parts_of_other_words() -> None:
    assert mentions_any("US tariffs on chips", ("tariff",)) and mentions_any("Fed cutting rates", ("cut",))
    assert not mentions_any("Warriors vs. Bucks", ("war",))
    assert classify_policy_theme("Warriors vs. Bucks") == "macro_other"
    assert classify_policy_theme("Will the US invade Iran?") == "geopolitics"


@pytest.mark.parametrize("question, usable", [
    ("Warriors vs. Bucks", False),
    ("Will Bitcoin reach $48,000 December 14-20?", False),
    ("Trump v. Slaughter ruling on the Fed", True),
    ("Will Congress approve $50 billion in tariff rebates?", True),
    ("Fed delays rate cuts after hot CPI", True),
])
def test_match_ups_and_price_bets_are_not_policy_events(question: str, usable: bool) -> None:
    assert (unusable_policy_contract(question) is None) is usable


def test_saved_contracts_lose_ended_ones_and_an_old_24h_move() -> None:
    saved = [{"question": "Fed cuts in January?", "end_date": "2027-01-28", "shift_24h_pts": 6.0, "theme": "x"},
             {"question": "Fed cuts in December?", "end_date": "2026-12-10", "shift_24h_pts": 6.0},
             {"question": "Warriors vs. Bucks", "end_date": "2027-01-28"}]
    today = dt.date(2026, 12, 24)
    fresh = usable_policy_markets(saved, saved="2026-12-24T09:00:00Z", on=today)
    assert [m["question"] for m in fresh] == ["Fed cuts in January?"]
    assert fresh[0]["shift_24h_pts"] == 6.0 and fresh[0]["theme"] == "fed_rates"
    assert usable_policy_markets(saved, saved="2026-12-15", on=today)[0]["shift_24h_pts"] is None


# ── Thesis log: bad rows are flagged, kept and never graded ───────────────────

def _thesis(title: str, trigger: str, sym: str) -> Dict[str, Any]:
    return {"thesis_id": title, "trigger_type": trigger, "thesis_type": "policy_macro", "asset_class": "equity",
            "primary_symbol": sym, "direction": "bull", "ref_px": 100.0, "horizon_days": 14, "title": title,
            "priced_in_check": {}, "course_of_action": {"suggested_stop_pct": 0.05}}


def test_unusable_theses_are_voided_not_deleted(tmp_path: Path) -> None:
    from src.decision_hub.thesis_engine import grade_thesis_forward_log, record_thesis_forward

    db = str(tmp_path / "log.db")
    cards = [_thesis("Geopolitics: Warriors vs. Bucks", "ACTIVE_POLICY_EVENT", "GLD"),
             _thesis("Rates: Fed cuts in January?", "POLICY_ODDS_SHOCK", "SPY"),
             _thesis("Drift: ACME vs. its guide", "POST_CATALYST_DRIFT", "ACME")]
    now = dt.datetime(2026, 12, 20, 15, 0, tzinfo=UTC)
    for _ in range(2):          # idempotent
        record_thesis_forward(cards, regime_posture="NEUTRAL", db_path=db, now_utc=now)
    with sqlite3.connect(db) as con:
        rows = dict(con.execute("SELECT symbol, void_reason FROM thesis_log").fetchall())
    assert set(rows) == {"GLD", "SPY", "ACME"}
    assert rows["GLD"] and rows["SPY"] is None and rows["ACME"] is None
    out = grade_thesis_forward_log(db_path=db, ohlcv_db=str(tmp_path / "none.db"), today=dt.date(2026, 12, 24))
    assert out["voided_count"] == 1 and out["pending_count"] == 2


# ── Finder: a bet against a ticker is not a vote for it ───────────────────────

def test_a_bear_call_is_not_a_vote_for_going_long() -> None:
    from src.decision_hub.finder import build_opportunity_finder
    from src.topdown.hub import DiscoveryHub, MacroSnapshot
    from src.topdown.lenses import Lens, LensContext, LensResult, LensRow
    from src.topdown.sectors import SectorBoard

    def lens(key: str) -> Lens:
        return Lens(key, key.title(), "WATCHLIST", key, "t", "s", "order")

    board = SectorBoard(as_of="2026-12-01", rows=[])
    hub = DiscoveryHub(
        built_at="2026-12-01T15:00Z", macro=MacroSnapshot(vol={}, spy={}), board=board,
        lenses=[
            LensResult(lens("etf_spreads"), [LensRow("IWM", None, why="Bear Call 30d", playbook_id="etf_bear_call"),
                                             LensRow("XLE", None, why="Bear Call 30d", playbook_id="etf_bear_call")]),
            LensResult(lens("edgar_events"), [LensRow("CVX", None, why="[GUIDANCE_CUT_8K] lowered outlook")]),
            LensResult(lens("leaders"), [LensRow(t, None, why="leader") for t in ("IWM", "CVX", "XLE")]),
            LensResult(lens("revisions"), [LensRow("XLE", None, why="revisions up")]),
        ],
        ctx=LensContext(ohlcv={}, board=board, snapshot=None), ohlcv={},
    )
    picks = {r["symbol"]: r for r in build_opportunity_finder(equity_hub=hub, asset_filter="equity")["tier2_confluence"]}
    assert "IWM" not in picks and "CVX" not in picks
    assert picks["XLE"]["direction"] == "bull"
    assert "One lens points the other way" in picks["XLE"]["friction_note"]


# ── Prices: the badge covers every ticker, not SPY alone ──────────────────────

def _prices(path: Path, last: Dict[str, str], skip: str = "") -> str:
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE ohlcv (ticker TEXT, date TEXT, close REAL)")
    con.execute("CREATE INDEX i ON ohlcv (ticker, date)")
    for tk, end in last.items():
        day = dt.date(2026, 12, 1)
        while day.isoformat() <= end:
            if day.weekday() < 5 and day.isoformat() != skip:
                con.execute("INSERT INTO ohlcv VALUES (?,?,?)", (tk, day.isoformat(), 100.0))
            day += dt.timedelta(days=1)
    con.commit()
    con.close()
    return str(path)


def test_coverage_names_the_tickers_that_matter_and_missing_days(tmp_path: Path) -> None:
    from src.price_coverage import clear_cache, coverage_notes, price_coverage

    clear_cache()
    db = _prices(tmp_path / "p.db", {"SPY": "2026-12-16", "XLE": "2026-12-11", "AAPL": "2026-12-16"}, skip="2026-12-15")
    cov = price_coverage("2026-12-16", ohlcv_db=db, priority=["SPY", "XLE"])
    assert (cov["tickers"], cov["behind"]) == (3, 1)
    assert cov["priority_behind"] == [{"ticker": "XLE", "last": "2026-12-11"}]
    assert cov["missing_sessions"] == ["2026-12-15"]
    assert coverage_notes(cov)[0].startswith("XLE (core sleeve or held) is behind")


def test_fetch_order_moves_the_important_names_first_and_drops_none() -> None:
    from src.price_coverage import fetch_order

    assert fetch_order(["AAPL", "XLE", "MSFT", "SPY"], ["SPY", "XLE", "QQQ"]) == ["SPY", "XLE", "AAPL", "MSFT"]


def _banner(**cov: Any) -> Dict[str, Any]:
    from src.web_desk.freshness import build_freshness_banner

    base = {"available": True, "expected": "2026-12-18", "tickers": 800, "behind": 0, "behind_share": 0.0,
            "priority_behind": [], "missing_sessions": []}
    return build_freshness_banner(ohlcv_last="2026-12-18", chain_last="2026-12-18", coverage={**base, **cov},
                                  now_utc=dt.datetime(2026, 12, 20, 18, 0, tzinfo=UTC))


def test_a_current_spy_no_longer_hides_old_prices() -> None:
    assert _banner()["level"] == "FRESH"
    held = _banner(behind=1, behind_share=0.001, priority_behind=[{"ticker": "XLE", "last": "2026-12-11"}])
    assert held["prices_need_update"] and "XLE" in held["detail"] and held["level"] != "FRESH"
    assert _banner(behind=300, behind_share=0.375)["prices_need_update"]
    few = _banner(behind=10, behind_share=0.0125)
    assert few["level"] == "FRESH" and "10 of 800" in few["detail"]


def test_decide_takes_its_badge_from_the_same_verdict(tmp_path: Path) -> None:
    from src.decision_hub.chain_loader import inspect_local_freshness
    from src.decision_hub.web_page import DECIDE_HTML

    out = inspect_local_freshness(ohlcv_db=str(tmp_path / "a.db"), chain_db=str(tmp_path / "b.db"))
    assert out["verdict"]["prices_need_update"] is True
    assert "status !== 'fresh'" not in DECIDE_HTML     # the server never sent that word, so the badge never went green


# ── Risk: positions logged in the journal count ───────────────────────────────

def _journal(path: Path, rows: List[Dict[str, Any]]) -> str:
    from src.decision_hub.journal import log_decision

    for r in rows:
        log_decision(db_path=str(path), source="my_idea", thesis_tag="trend", conviction=2, thesis="Trend still up.", **r)
    return str(path)


def test_journal_positions_count_toward_heat(tmp_path: Path) -> None:
    from src.portfolio_unified import build_unified_portfolio

    db = _prices(tmp_path / "p.db", {"SPY": "2026-12-16", "NVDA": "2026-12-16"})
    jr = _journal(tmp_path / "j.db", [
        dict(asset_class="equity", symbol="NVDA", direction="bull", vehicle="shares", entry_px=110.0, stop_px=105.0,
             max_risk_usd=100.0),                                       # 20 shares, now at 100: already down $200
        dict(asset_class="equity", symbol="SPY", direction="bull", vehicle="long_option", entry_px=100.0, stop_px=90.0,
             max_risk_usd=150.0)])
    none = str(tmp_path / "none.db")
    out = build_unified_portfolio(ohlcv_db=db, journal_db=jr, chain_archive_db=none, own_picks_db=none, paper_trades_db=none,
                                  crypto_paper_db=none, crypto_market_db=none, crypto_intraday_dir=str(tmp_path / "x"),
                                  include_cached_wallet=False, asof_date=dt.date(2026, 12, 17))
    pos = {p["symbol"]: p for p in out["positions"] if p["sleeve"] == "equity_picks"}
    assert pos["NVDA"]["qty"] == 20.0 and pos["NVDA"]["open_risk_usd"] == 200.0
    assert pos["SPY"]["open_risk_usd"] == 150.0 and pos["SPY"]["delta_usd"] == 0.0 and not pos["SPY"]["exposure_known"]
    assert out["heat"]["combined_risk_usd"] == 350.0


# ── Maintenance ends itself, keeping what it finished ─────────────────────────

def test_watchdog_saves_then_exits_only_when_over_time() -> None:
    from src.maintenance import RunWatchdog

    for elapsed, want in ((10.0, ["saved", 124]), (0.0, [])):
        calls: List[Any] = []
        ticks = iter([0.0])
        dog = RunWatchdog(lambda: calls.append("saved"), seconds=5.0, poll=0.01,
                          clock=lambda t=ticks, e=elapsed: next(t, e), exit_fn=calls.append)
        with dog:
            time.sleep(0.15)
        assert calls == want


# ── Page scripts ──────────────────────────────────────────────────────────────

def test_a_percent_move_does_not_become_a_win_rate_chip() -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    src = Path("src/web_chrome.py").read_text(encoding="utf-8")
    rx = re.search(r"/\(\?:\^\|\[\^\\d\.\+-\]\).*?/i", src)
    assert rx is not None
    script = (f"const rx = {rx.group(0)};"
              "console.log(JSON.stringify(['+3.25% (n=4)', '63% (n=40)', 'win 58% [51, 64]'].map(s => (s.match(rx)||[])[1]||null)))")
    out = subprocess.run([node, "-e", script], capture_output=True, text=True, check=True, timeout=30)
    assert json.loads(out.stdout) == [None, "63%", "58%"]


def test_forensics_are_asked_for_at_the_address_the_server_serves() -> None:
    from src.web_terminal import TERMINAL_HTML

    server = Path("src/web_desk/server.py").read_text(encoding="utf-8")
    asked = set(re.findall(r"/desk/api/options[/-]forensics", TERMINAL_HTML))
    assert asked == {"/desk/api/options/forensics"} and "/desk/api/options/forensics" in server
