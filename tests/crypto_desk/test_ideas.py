"""Offline tests for the Longs / Shorts / No trade view (`src.crypto_desk.ideas`)."""
from __future__ import annotations

import io
from typing import Any, Dict, List

from rich.console import Console

from src.crypto_desk import ideas
from src.crypto_desk.payload import snapshot_payload
from src.crypto_desk.render import ideas_table
from tests.crypto_desk.test_live import env  # noqa: F401


def _row(coin: str, side: str, **over: Any) -> Dict[str, Any]:
    row: Dict[str, Any] = {
        "coin": coin, "side": side, "playbook_id": "xsect_momentum", "playbook": "Momentum", "actionable": True,
        "tier": "SPECULATIVE", "ev_source": "conservative_prior", "maker_ev_usd": 10.0, "taker_ev_usd": 5.0,
        "risk_usd": 100.0, "gates": [],
    }
    return {**row, **over}


def _coins(rows: List[Dict[str, Any]]) -> List[str]:
    return [r["coin"] for r in rows]


def test_sides_are_split_and_ranked_by_tier_then_value_per_dollar_risked() -> None:
    d = ideas.decide([
        _row("BIG", "long", maker_ev_usd=50.0, risk_usd=1000.0),
        _row("SMALL", "long", maker_ev_usd=10.0, risk_usd=50.0),
        _row("LEADER", "long", tier="LEAD", ev_source="oos_scoreboard", maker_ev_usd=1.0, risk_usd=100.0),
        _row("DOWN", "short"),
    ])
    assert _coins(d["longs"]) == ["LEADER", "SMALL", "BIG"]
    assert _coins(d["shorts"]) == ["DOWN"] and d["no_trade"] == []


def test_the_profile_order_mode_decides_which_expected_value_ranks() -> None:
    rows = [_row("A", "long", maker_ev_usd=20.0, taker_ev_usd=1.0), _row("B", "long", maker_ev_usd=10.0, taker_ev_usd=9.0)]
    assert _coins(ideas.decide(rows)["longs"]) == ["A", "B"]
    assert _coins(ideas.decide(rows, order_mode="taker")["longs"]) == ["B", "A"]


def test_blocked_candidates_go_to_no_trade_with_the_failed_test_named_first() -> None:
    gates = [{"code": "NEGATIVE_NET_EV", "text": "No value.", "hard": False},
             {"code": "STRATEGY_DEAD", "text": "Failed its test.", "hard": False}]
    d = ideas.decide([_row("X", "short", actionable=False, tier="DEAD", gates=gates)])
    assert d["shorts"] == [] and d["no_trade"][0]["why"] == "Failed its test."


def test_every_row_says_whether_its_strategy_was_tested() -> None:
    d = ideas.decide([
        _row("A", "long"), _row("B", "long", tier="SPECULATIVE", ev_source="oos_scoreboard", tested=True),
        _row("C", "short", tier="DEAD", actionable=False, tested=True), _row("D", "short", tier="LEAD", tested=True),
    ])
    labels = {r["coin"]: r["evidence"] for k in ("longs", "shorts", "no_trade") for r in d[k]}
    assert labels == {"A": "untested", "B": "tested, not proven", "C": "failed its test", "D": "lead, paper only"}


def test_unknown_risk_is_unavailable_and_ranks_last() -> None:
    d = ideas.decide([_row("NORISK", "long", risk_usd=0.0, maker_ev_usd=999.0), _row("OK", "long", maker_ev_usd=0.1)])
    assert _coins(d["longs"]) == ["OK", "NORISK"] and d["longs"][1]["ev_per_risk"] is None


def test_headline_is_plain_about_having_nothing_to_trade() -> None:
    blocked = _row("X", "long", actionable=False, tier="DEAD", gates=[{"code": "STRATEGY_DEAD", "text": "Failed.", "hard": False}])
    assert ideas.decide([blocked])["headline"] == "No trade: 0 of 1 candidates are clear."
    assert ideas.decide([])["headline"] == "No trade: no playbook has a signal in this scan."
    assert ideas.decide([_row("A", "long")])["headline"] == "1 long and 0 shorts are clear to paper trade."


def test_the_snapshot_carries_the_view_and_the_terminal_draws_it(env: Dict[str, Any]) -> None:  # noqa: F811
    d = snapshot_payload(env["desk"].refresh())
    view = d["ideas"]
    assert sum(len(view[k]) for k in ("longs", "shorts", "no_trade")) == len(d["signals"]) > 0
    for width in (80, 180):
        con = Console(width=width, record=True, file=io.StringIO())
        con.print(ideas_table(d))
        text = con.export_text()
        assert "LONGS" in text and "SHORTS" in text and "NO TRADE" in text and view["headline"] in text
        assert all(r["coin"] in text for k in ("longs", "shorts", "no_trade") for r in view[k])


def test_the_backdrop_is_worked_out_once_per_scan(env: Dict[str, Any], monkeypatch: Any) -> None:  # noqa: F811
    """The page asks every few seconds. Reading the backdrop from the price database each time took seconds during a scan."""
    asked: List[int] = []

    def regime() -> Dict[str, Any]:
        asked.append(1)
        if len(asked) == 1:
            raise RuntimeError("database busy")
        return {"posture": f"P{len(asked)}"}

    monkeypatch.setattr("src.regime_router.build_cross_asset_regime", regime)
    first = env["desk"].refresh()
    seen = [snapshot_payload(first)["cross_asset_regime"].get("posture") for _ in range(4)]
    assert seen == [None, "P2", "P2", "P2"]              # a failed read is tried again, a good one is kept
    second = env["desk"].refresh(force=True)
    assert second is not first
    assert snapshot_payload(second)["cross_asset_regime"]["posture"] == "P3"
