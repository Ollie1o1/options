"""Offline tests for the pre-mortem, the verdict and the decision board."""
from __future__ import annotations

import dataclasses
import io
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from src.crypto_desk import decision as dc
from src.crypto_desk import scanners as sc
from src.crypto_desk.features import BookFeatures, book_features
from src.crypto_desk.hyperliquid import L2BookSnapshot
from src.crypto_desk.payload import GATE_TEXT, snapshot_payload
from src.crypto_desk.render import decision_board
from src.crypto_desk.staging import HARD_GATES, OpenExposure
from src.crypto_desk.web_page import CRYPTO_HTML
from tests.crypto_desk.test_cli_tui import run  # noqa: F401
from tests.crypto_desk.test_live import env  # noqa: F401
from tests.crypto_desk.test_micro_scanners import CALM, NEUTRAL, TREND, _carry, _features, _squeeze
from tests.crypto_desk.test_scanners import _make_perp

DAY = 86_400_000
ASSET = dataclasses.replace(_make_perp("XYZ", 100.0), day_ntl_vlm=100e6)
BOOK = BookFeatures(1_000.0, 100.0, 1.0, 1e6, 1e6, 0.0, 1.0, 1.0)


def _shout(**over: Any) -> sc.LeverageShout:
    s = dataclasses.replace(_squeeze(_features())[0], validation_status="LEAD", gates=(), actionable=True)
    return dataclasses.replace(s, **over)


def _decide(s: Optional[sc.LeverageShout] = None, **over: Any) -> dc.Decision:
    kw: Dict[str, Any] = dict(book=BOOK, gate=NEUTRAL, corr=0.2, tested=True, exposures=(), gate_text=GATE_TEXT)
    asset = over.pop("asset", ASSET)
    return dc.decide_shout(s if s is not None else _shout(), asset, **{**kw, **over})


def _decide_carry(o: Optional[sc.CarryOpportunity] = None, **over: Any) -> dc.Decision:
    kw: Dict[str, Any] = dict(book=BOOK, gate=NEUTRAL, tested=True, gate_text=GATE_TEXT)
    row = o if o is not None else dataclasses.replace(_carry()[0], validation_status="LEAD")
    return dc.decide_carry(row, over.pop("asset", ASSET), **{**kw, **over})


def _codes(d: dc.Decision, level: Optional[str] = None) -> List[str]:
    return [f.code for f in d.flags if level in (None, f.level)]


# ── Verdict ───────────────────────────────────────────────────────────────

def test_a_clean_candidate_with_evidence_is_actionable() -> None:
    d = _decide()
    assert (d.verdict, d.flags, d.reason) == (dc.ACTIONABLE, (), "")
    assert _decide_carry().verdict == dc.ACTIONABLE


@pytest.mark.parametrize("tier, tested, code", [("SPECULATIVE", False, "NOT_PROVEN"), ("SPECULATIVE", True, "NOT_PROVEN")])
def test_an_unproven_rule_is_never_actionable(tier: str, tested: bool, code: str) -> None:
    d = _decide(_shout(validation_status=tier), tested=tested)
    assert d.verdict == dc.WATCH and _codes(d) == [code]
    assert ("separate" in d.reason) is tested
    assert _decide_carry(_carry()[0], tested=tested).verdict == dc.WATCH


def test_verdict_rules() -> None:
    warn, fail = dc.Flag("A", "warn", ""), dc.Flag("B", "fail", "")
    assert dc.verdict_for([], "LEAD") == dc.verdict_for([], "VALIDATED") == dc.ACTIONABLE
    assert dc.verdict_for([], "SPECULATIVE") == dc.verdict_for([], "DEAD") == dc.WATCH
    assert dc.verdict_for([warn], "VALIDATED") == dc.WATCH
    assert dc.verdict_for([warn, fail], "VALIDATED") == dc.PASS


def test_a_failed_rule_is_a_pass_and_that_is_the_first_reason() -> None:
    d = _decide(_shout(validation_status="DEAD", gates=("NEGATIVE_NET_EV", "LIQ_TRAP", "STRATEGY_DEAD")))
    assert d.verdict == dc.PASS and d.reason == GATE_TEXT["STRATEGY_DEAD"] and _codes(d)[1] == "LIQ_TRAP"


# ── Liquidity ─────────────────────────────────────────────────────────────

@pytest.mark.parametrize("slip, verdict", [(5.0, dc.ACTIONABLE), (5.01, dc.PASS), (None, dc.PASS)])
def test_slippage_over_five_bps_is_rejected(slip: Optional[float], verdict: str) -> None:
    assert _decide(book=dataclasses.replace(BOOK, sell_slippage_bps=slip)).verdict == verdict
    assert _decide_carry(book=dataclasses.replace(BOOK, sell_slippage_bps=slip)).verdict == verdict


def test_slippage_is_read_from_the_side_the_trade_crosses() -> None:
    thin_asks = dataclasses.replace(BOOK, buy_slippage_bps=20.0)
    assert _decide(book=thin_asks).verdict == dc.ACTIONABLE                              # a short sells into bids
    assert "HIGH_SLIPPAGE" in _codes(_decide(_shout(side="long"), book=thin_asks), "fail")


@pytest.mark.parametrize("spread, code, verdict", [
    (5.0, None, dc.ACTIONABLE), (5.1, "WIDE_SPREAD", dc.WATCH), (10.0, "WIDE_SPREAD", dc.WATCH),
    (10.1, "EXTREME_SPREAD", dc.PASS), (None, "SPREAD_UNKNOWN", dc.WATCH),
])
def test_spread_limits(spread: Optional[float], code: Optional[str], verdict: str) -> None:
    d = _decide(book=dataclasses.replace(BOOK, spread_bps=spread))
    assert d.verdict == verdict and _codes(d) == ([code] if code else [])


@pytest.mark.parametrize("vlm, verdict", [(25e6, dc.ACTIONABLE), (24.9e6, dc.WATCH), (10e6, dc.WATCH), (9.9e6, dc.PASS), (float("nan"), dc.PASS)])
def test_volume_limits(vlm: float, verdict: str) -> None:
    assert _decide(asset=dataclasses.replace(ASSET, day_ntl_vlm=vlm)).verdict == verdict


def test_an_unread_book_is_a_warning_not_an_all_clear() -> None:
    d = _decide(book=None)
    assert d.verdict == dc.WATCH and _codes(d) == ["BOOK_UNREAD"]


# ── Bitcoin ───────────────────────────────────────────────────────────────

def test_a_fade_in_a_bitcoin_trend_is_rejected_even_if_the_scanner_gate_was_lost() -> None:
    assert "BTC_TREND_EXPANSION" in _codes(_decide(gate=TREND), "fail")


def test_unknown_regime_and_unknown_correlation_are_warnings() -> None:
    unknown = sc.BtcRegimeGate("unknown", "flat", "unknown")
    assert _codes(_decide(gate=unknown, corr=None)) == ["REGIME_UNKNOWN", "CORRELATION_UNKNOWN"]


def test_a_correlated_trade_against_bitcoin_is_flagged() -> None:
    momentum = _shout(playbook_id=sc.PLAYBOOK_XSECT_MOMENTUM)
    assert "AGAINST_BTC" in _codes(_decide(momentum, gate=TREND, corr=0.70), "fail")
    assert "AGAINST_BTC" not in _codes(_decide(momentum, gate=TREND, corr=0.69))
    quiet_up = sc.BtcRegimeGate("neutral", "up", "bull", 0.3, 1.2)
    assert "AGAINST_BTC" in _codes(_decide(momentum, gate=quiet_up, corr=0.9), "warn")
    assert "AGAINST_BTC" not in _codes(_decide(dataclasses.replace(momentum, side="long"), gate=quiet_up, corr=0.9))


def test_more_of_the_same_correlated_side_is_flagged() -> None:
    held = (OpenExposure("ETH", "short", 1000.0, 10.0),)
    assert _codes(_decide(corr=0.9, exposures=held)) == ["CORRELATED_BOOK"]
    assert _decide(corr=0.5, exposures=held).flags == ()
    assert _decide(corr=0.9, exposures=(OpenExposure("ETH", "long", 1000.0, 10.0),)).flags == ()


def test_carry_is_not_judged_on_bitcoin_direction() -> None:
    assert _decide_carry(gate=TREND).flags == ()


def _closes(values: Any) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({"open_time_ms": [i * DAY for i in range(n)], "open": values, "high": values, "low": values,
                         "close": values, "volume": 1.0}, index=pd.to_datetime([i * DAY for i in range(n)], unit="ms", utc=True))


def test_correlation_uses_completed_days_both_traded_and_needs_the_whole_window() -> None:
    ret = np.random.default_rng(1).normal(0, 0.02, 60)
    a, b = 100 * np.cumprod(1 + ret), 50 * np.cumprod(1 + 2 * ret)
    assert dc.btc_correlation(_closes(a), _closes(b), asof_ms=60 * DAY) == pytest.approx(1.0)
    crash = b.copy()
    crash[-1] = 1.0
    assert dc.btc_correlation(_closes(a), _closes(crash), asof_ms=60 * DAY - 1) == pytest.approx(1.0)
    assert dc.btc_correlation(_closes(a), _closes(crash), asof_ms=60 * DAY) != pytest.approx(1.0, abs=0.1)
    assert dc.btc_correlation(_closes(a[:30]), _closes(b[:30]), asof_ms=60 * DAY) is None
    assert dc.btc_correlation(_closes(a[:31]), _closes(b[:31]), asof_ms=60 * DAY) is not None
    assert dc.btc_correlation(None, _closes(b), asof_ms=60 * DAY) is None
    assert dc.btc_correlation(_closes(np.ones(60)), _closes(b), asof_ms=60 * DAY) is None


# ── Carry and evidence ────────────────────────────────────────────────────

def test_decaying_predicted_funding_rejects_either_carry_track() -> None:
    o = dataclasses.replace(_carry()[0], validation_status="LEAD")
    ok = dataclasses.replace(o, predicted_hl_funding_hourly=o.current_funding_hourly * 0.81)
    bad = dataclasses.replace(o, predicted_hl_funding_hourly=o.current_funding_hourly * 0.79, playbook_id=sc.PLAYBOOK_FUNDING_CARRY)
    assert _decide_carry(ok).verdict == dc.ACTIONABLE
    assert _codes(_decide_carry(bad), "fail") == ["FUNDING_DECAYING"]
    assert _codes(_decide_carry(dataclasses.replace(o, predicted_hl_funding_hourly=None))) == ["PREDICTION_UNKNOWN"]


def test_carry_shows_return_breakeven_and_exit() -> None:
    d = _decide_carry()
    assert "a year net on capital" in d.edge and "break-even 16h" in d.edge and "4.5%" in d.invalidation
    never = dataclasses.replace(_carry()[0], breakeven_hours=float("inf"))
    assert "break-even never" in _decide_carry(never).edge


def test_an_unmeasured_edge_is_a_warning_but_a_measured_loss_is_a_rejection() -> None:
    s = _shout(validation_status="SPECULATIVE", gates=("NEGATIVE_NET_EV",), actionable=False)
    d = _decide(s, tested=False)
    assert d.verdict == dc.WATCH and "EDGE_UNMEASURED" in _codes(d, "warn") and d.edge.startswith("edge unmeasured")
    assert _decide(s, tested=True).verdict == dc.PASS
    assert _decide(dataclasses.replace(s, expected_move_frac=0.01), tested=False).verdict == dc.PASS


def test_unconfirmed_skew_warns_and_every_account_gate_fails() -> None:
    assert _decide(_shout(gates=("SKEW_NOT_CONFIRMED",))).verdict == dc.WATCH
    for g in (*HARD_GATES, "MACRO_HEDGED_ONLY", "A_GATE_NOBODY_HAS_WRITTEN_YET"):
        assert _decide(_shout(gates=(g,))).verdict == dc.PASS, g


# ── Board ─────────────────────────────────────────────────────────────────

def _row(coin: str, verdict: str, tier: str = "LEAD", edge: Optional[float] = 0.1, flags: int = 0, **over: Any) -> dc.Decision:
    kw: Dict[str, Any] = dict(tested=True, regime_priority=False, side="long", playbook_id="p")
    kw.update(over)
    return dc.Decision(verdict=verdict, coin=coin, tier=tier, thesis="t", edge="e", invalidation="i", edge_value=edge,
                       flags=tuple(dc.Flag(f"F{i}", "warn", "") for i in range(flags)), **kw)


def test_ranking_is_verdict_then_evidence_then_flags_then_regime_then_edge() -> None:
    rows = [
        _row("H", dc.PASS, tier="VALIDATED", edge=9.0), _row("G", dc.WATCH, flags=2, edge=9.0), _row("F", dc.WATCH, flags=1),
        _row("E", dc.ACTIONABLE, edge=None), _row("D", dc.ACTIONABLE, edge=0.1), _row("C", dc.ACTIONABLE, edge=0.2),
        _row("B", dc.ACTIONABLE, edge=0.0, regime_priority=True), _row("A", dc.ACTIONABLE, tier="VALIDATED", edge=0.0),
    ]
    assert [d.coin for d in sorted(rows, key=dc._rank)] == list("ABCDEFGH")


def test_board_measures_slippage_for_the_size_each_candidate_would_trade() -> None:
    s = _shout()
    size = s.sizing_plan.notional_usd
    book = L2BookSnapshot("XYZ", 0, ((99.99, size * 1.1 / 99.99),), ((100.01, size * 1.1 / 100.01),))
    assert (book_features(book, size * 2) or BOOK).sell_slippage_bps is None
    bundle = sc.DeskScanBundle(0, 1, "chop", "DEPLOY", False, (), (), (), (), oi_compression=(s,), btc_gate=NEUTRAL)
    kw: Dict[str, Any] = dict(scoreboard=[{"strategy_id": s.playbook_id}], correlations={"XYZ": 0.1}, exposures=(), gate_text=GATE_TEXT)
    assert dc.build_board(bundle, {"XYZ": ASSET}, books={"XYZ": book}, **kw)[0].verdict == dc.ACTIONABLE
    big = dataclasses.replace(s, sizing_plan=dataclasses.replace(s.sizing_plan, notional_usd=size * 2))
    got = dc.build_board(dataclasses.replace(bundle, oi_compression=(big,)), {"XYZ": ASSET}, books={"XYZ": book}, **kw)[0]
    assert _codes(got) == ["THIN_BOOK"]
    assert _codes(dc.build_board(bundle, {"XYZ": ASSET}, books={}, **kw)[0]) == ["BOOK_UNREAD"]


@pytest.mark.parametrize("rows, words", [
    ([], "nothing is worth watching"), ([_row("A", dc.PASS)], "nothing is worth watching"),
    ([_row("A", dc.WATCH)], "Nothing is actionable. 1 to watch"), ([_row("A", dc.ACTIONABLE)], "1 actionable, 0 to watch"),
])
def test_headline_is_plain(rows: List[dc.Decision], words: str) -> None:
    assert words in dc.board_payload(rows, {})["headline"]


def _text(rows: List[dc.Decision], *, show_all: bool = False, width: int = 100) -> str:
    con = Console(width=width, record=True, file=io.StringIO())
    con.print(decision_board({"decisions": dc.board_payload(rows, {"p": "Rule"}), "market": {"gate": {"text": "Bitcoin neutral"}}}, show_all=show_all))
    return con.export_text()


def test_board_hides_passes_unless_asked_and_says_how_many() -> None:
    rows = [_row("AAA", dc.ACTIONABLE), _row("BBB", dc.WATCH, flags=1), _row("CCC", dc.PASS)]
    short, full = _text(rows), _text(rows, show_all=True)
    assert "CCC" not in short and "1 passed on. Add --all" in short
    assert "CCC" in full and "Add --all" not in full
    assert short.index("AAA") < short.index("BBB") and "Bitcoin neutral" in short


@pytest.mark.parametrize("width", [60, 100, 180])
def test_board_shows_thesis_edge_exit_and_every_flag(width: int) -> None:
    d = dataclasses.replace(_row("AAA", dc.WATCH, regime_priority=True), thesis="why-now", edge="net-edge", invalidation="exit-here",
                            flags=(dc.Flag("X", "fail", "broken-book"), dc.Flag("Y", "warn", "odd-funding")))
    text = _text([d], width=width)
    for token in ("WATCH", "AAA long", "why-now", "net-edge", "exit-here", "✗ broken-book", "! odd-funding", "fits the Bitcoin"):
        assert token in text


def test_regime_fit_is_carried_to_the_board() -> None:
    assert _decide(gate=CALM).regime_priority and not _decide(gate=NEUTRAL).regime_priority


def test_every_scanned_candidate_gets_one_verdict(env: Dict[str, Any]) -> None:  # noqa: F811
    d = snapshot_payload(env["desk"].refresh())
    rows = d["decisions"]["rows"]
    assert len(rows) == len(d["signals"]) + len(d["carry"]) + len(d["persistent_carry"]) > 0
    assert {r["verdict"] for r in rows} <= set(dc.VERDICTS) and sum(d["decisions"]["counts"].values()) == len(rows)
    assert all(r["flags"] and r["reason"] == r["flags"][0]["text"] for r in rows if r["verdict"] != "ACTIONABLE")
    assert all(r["thesis"] and r["edge"] and r["invalidation"] for r in rows)


def test_scan_defaults_to_the_board_and_all_adds_the_detail(run: Any) -> None:  # noqa: F811
    short, full = run("crypto", "scan").output, run("crypto", "scan", "--all").output
    assert "DECISION BOARD" in short and "DECISION BOARD" in full
    assert "HIGH RISK" not in short and "HIGH RISK" in full and "No coin pays" in full
    assert "Add --all" not in full


def test_web_page_draws_the_board() -> None:
    page = CRYPTO_HTML
    assert "Decision board" in page and "s.decisions" in page and "dec-pass" in page
