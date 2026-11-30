"""Offline tests for `src.crypto_desk.alerts` (quiet, action-only crypto notifications)."""
from __future__ import annotations

import dataclasses
from typing import Any, Dict, List

import pytest

from src.crypto_desk import alerts
from src.crypto_desk.staging import BookState
from src.crypto_desk.wallet import WalletPosition, WalletSnapshot
from tests.crypto_desk.test_live import NOW_MS, env  # noqa: F401  (pytest fixture)


def _wallet_pos(**over: Any) -> WalletPosition:
    base: Dict[str, Any] = dict(
        coin="BTC", side="long", size=0.1, entry_px=60_000.0, mark_px=60_000.0, value_usd=6_000.0,
        unrealized_pnl_usd=0.0, return_on_equity=0.0, leverage=5.0, margin_mode="isolated", margin_used_usd=1_200.0,
        liq_px=40_000.0, liq_dist_frac=0.33, alert_level="OK", funding_received_usd=0.0, hourly_carry_usd=0.0,
        stop_px=57_000.0, stop_coverage_frac=1.0, risk_to_stop_usd=300.0, flags=(),
    )
    base.update(over)
    return WalletPosition(**base)


def _snap(env: Dict[str, Any], **over: Any) -> Any:  # noqa: F811
    env["desk"].record_shadow = False
    snap = env["desk"].refresh()
    return dataclasses.replace(snap, **over) if over else snap


def _with_wallet(env: Dict[str, Any], *pos: WalletPosition) -> Any:  # noqa: F811
    return _snap(env, wallet=WalletSnapshot(status="LIVE", note="", asof_ms=NOW_MS, positions=tuple(pos)))


def _cats(events: List[Any]) -> List[str]:
    return [e.category for e in events]


def test_quiet_when_nothing_needs_action(env: Dict[str, Any]) -> None:  # noqa: F811
    assert alerts.detect_crypto_events(_snap(env)) == []


def test_speculative_and_dead_signals_never_ping(env: Dict[str, Any]) -> None:  # noqa: F811
    snap = _snap(env)
    assert snap.bundle.xsect_momentum and snap.bundle.xsect_momentum[0].validation_status == "SPECULATIVE"
    assert "SIGNAL" not in _cats(alerts.detect_crypto_events(snap))


def test_actionable_lead_signal_pings_with_every_order_number(env: Dict[str, Any]) -> None:  # noqa: F811
    snap = _snap(env)
    lead = dataclasses.replace(snap.bundle.xsect_momentum[0], validation_status="LEAD", actionable=True, gates=())
    snap = dataclasses.replace(snap, bundle=dataclasses.replace(snap.bundle, xsect_momentum=(lead,)))
    events = alerts.detect_crypto_events(snap)
    assert _cats(events) == ["SIGNAL"] and events[0].severity == "INFO"
    for token in (lead.coin, "stop", "liq", "x"):
        assert token.lower() in (events[0].title + events[0].body).lower()
    blocked = dataclasses.replace(lead, actionable=False, gates=("ILLIQUID_BOOK",))
    snap = dataclasses.replace(snap, bundle=dataclasses.replace(snap.bundle, xsect_momentum=(blocked,)))
    assert alerts.detect_crypto_events(snap) == []


@pytest.mark.parametrize("level,severity", [("CRITICAL", "CRITICAL"), ("DANGER", "CRITICAL"), ("WATCH", "WARN")])
def test_liquidation_proximity_on_the_live_wallet(env: Dict[str, Any], level: str, severity: str) -> None:  # noqa: F811
    ev = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(alert_level=level, liq_dist_frac=0.04)))
    assert [(e.category, e.severity) for e in ev] == [("LIQ_PROXIMITY", severity)]
    assert "4.0%" in ev[0].body


def test_unprotected_live_position_warns(env: Dict[str, Any]) -> None:  # noqa: F811
    ev = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(stop_px=None, stop_coverage_frac=0.0, flags=("NO_STOP",))))
    assert [(e.category, e.severity) for e in ev] == [("NO_STOP", "WARN")]
    unknown = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(flags=("STOPS_UNKNOWN",))))
    assert unknown == []


def test_stop_beyond_liquidation_is_critical(env: Dict[str, Any]) -> None:  # noqa: F811
    ev = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(flags=("STOP_BEYOND_LIQ",))))
    assert [(e.category, e.severity) for e in ev] == [("STOP_BEYOND_LIQ", "CRITICAL")]


def test_paper_exits_and_daily_loss_limit(env: Dict[str, Any]) -> None:  # noqa: F811
    snap = _snap(
        env,
        paper_events=({"id": 4, "coin": "SOL", "side": "long", "kind": "perp", "status": "closed",
                       "exit_reason": "stop_loss", "realized_pnl_usd": -51.2, "r_multiple": -1.02, "entry_px": 1.0,
                       "exit_px": 0.9},
                      {"id": 5, "coin": "ETH", "side": "long", "kind": "perp", "status": "open", "exit_reason": None,
                       "realized_pnl_usd": 0.0, "r_multiple": None, "entry_px": 1.0, "exit_px": None}),
        book_state=BookState(equity_usd=9_300.0, daily_pnl_usd=-700.0),
    )
    ev = alerts.detect_crypto_events(snap)
    assert set(_cats(ev)) == {"PAPER_EXIT", "DAILY_LOSS"}
    exit_ev = next(e for e in ev if e.category == "PAPER_EXIT")
    assert "-1.0R" in exit_ev.body and "SOL" in exit_ev.title


def test_carry_position_warns_when_funding_flips_or_margin_runs_low(env: Dict[str, Any]) -> None:  # noqa: F811
    row = {"id": 9, "coin": "BBB", "kind": "carry", "status": "open", "needs_rebalance": 1, "rebalance_px": 14.0}
    ev = alerts.detect_crypto_events(_snap(env, paper_rows=(row,)))
    assert "CARRY_MARGIN" in _cats(ev)


def test_macro_block_warns_once_posture_turns_hedged_only(env: Dict[str, Any]) -> None:  # noqa: F811
    snap = _snap(env)
    snap = dataclasses.replace(snap, macro=dataclasses.replace(
        snap.macro, posture="HEDGED_ONLY", reasons=("Contested macro binary resolves in 5.0h",)))
    ev = alerts.detect_crypto_events(snap)
    assert _cats(ev) == ["MACRO"] and "5.0h" in ev[0].body


def test_cooldown_suppresses_repeats_but_escalation_gets_through(env: Dict[str, Any]) -> None:  # noqa: F811
    state: Dict[str, Any] = {"sent": {}}
    danger = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(alert_level="DANGER", liq_dist_frac=0.08)))
    critical = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(alert_level="CRITICAL", liq_dist_frac=0.03)))
    now = 1_000_000.0
    assert alerts.filter_new(danger, state, now=now) == danger
    alerts.mark_sent(danger, state, now=now)
    assert alerts.filter_new(danger, state, now=now + 600) == []
    assert alerts.filter_new(critical, state, now=now + 600) == critical
    assert alerts.filter_new(danger, state, now=now + 7 * 3600) == danger


def test_old_state_entries_are_pruned(env: Dict[str, Any]) -> None:  # noqa: F811
    state: Dict[str, Any] = {"sent": {"old": 0.0}}
    alerts.mark_sent([], state, now=40 * 86_400.0)
    assert state["sent"] == {}


def test_embed_and_toast_are_built_without_sending_anything(env: Dict[str, Any]) -> None:  # noqa: F811
    ev = alerts.detect_crypto_events(_with_wallet(env, _wallet_pos(alert_level="CRITICAL", liq_dist_frac=0.03)))
    embed = alerts.build_crypto_embed(ev)
    assert "Crypto" in embed["title"] and len(embed["fields"]) == 1
    toast = alerts.summarize_toast(ev)
    assert toast is not None and toast[2] is True
    assert alerts.summarize_toast([]) is None
