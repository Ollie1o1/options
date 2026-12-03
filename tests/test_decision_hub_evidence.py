"""The evidence registry: every Decision Hub pick source reads its status from the research ledger."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict

from src.decision_hub import evidence as ev


def _ledger_with(study_id: str, status: str) -> Dict[str, Any]:
    led = copy.deepcopy(ev.load_ledger())
    for s in led["studies"]:
        if s["id"] == study_id:
            s["status"] = status
    return led


def test_every_signal_maps_to_registered_studies() -> None:
    ids = {s["id"] for s in ev.load_ledger()["studies"]}
    for spec in ev.SIGNALS.values():
        for lid in spec.ledger_ids:
            assert lid in ids, f"{spec.id} names unregistered study {lid}"


def test_current_statuses_follow_the_ledger() -> None:
    core = ev.signal_status("core_sleeve")
    assert (core["status"], core["label"], core["proven"]) == ("VALIDATED", "PROVEN", True)
    for sid in ("equity_pullback", "spy_o1_bull_put", "btc_trend_long", "eth_trend_long"):
        st = ev.signal_status(sid)
        assert (st["status"], st["label"], st["proven"]) == ("LEAD", "PROMISING", True), sid
    carry = ev.signal_status("crypto_funding_carry")
    assert carry["status"] == "CLOSED" and carry["label"] == "CLOSED" and carry["proven"] is False
    for sid in ("equity_lens_confluence", "crypto_compass_confluence", "my_idea"):
        st = ev.signal_status(sid)
        assert (st["status"], st["label"], st["proven"]) == ("UNTESTED", "UNPROVEN", False), sid


def test_status_changes_when_the_ledger_changes() -> None:
    st = ev.signal_status("core_sleeve", ledger=_ledger_with("vol-managed-outlook", "CLOSED"))
    assert st["status"] == "CLOSED" and st["proven"] is False
    assert ev.label_for("core_sleeve", ledger=_ledger_with("vol-managed-outlook", "CLOSED")) == "CLOSED"


def test_missing_ledger_fails_closed(tmp_path: Path) -> None:
    assert ev.load_ledger(str(tmp_path / "none.json")) == {}
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    assert ev.load_ledger(str(bad)) == {}
    st = ev.signal_status("core_sleeve", ledger={})
    assert st["status"] == "UNTESTED" and st["proven"] is False and st["label"] == "UNPROVEN"


def test_check_idea_requires_the_tested_rule() -> None:
    btc_short = ev.check_idea("btc_trend_long", asset_class="crypto", symbol="BTC", direction="bear")
    assert btc_short["matches"] is False and btc_short["ok_for_real_money"] is False
    assert ev.check_idea("btc_trend_long", asset_class="crypto", symbol="SOL", direction="bull")["matches"] is False
    assert ev.check_idea("spy_o1_bull_put", asset_class="equity", symbol="QQQ", direction="bull")["matches"] is False

    core = ev.check_idea("core_sleeve", asset_class="equity", symbol="XLK", direction="bull")
    assert core["matches"] is True and core["ok_for_real_money"] is True

    btc = ev.check_idea("btc_trend_long", asset_class="crypto", symbol="btc", direction="bull")
    assert btc["matches"] is True and btc["proven"] is True and btc["ok_for_real_money"] is False
    assert btc["reason"]

    unknown = ev.check_idea("not_a_signal", asset_class="equity", symbol="SPY", direction="bull")
    assert unknown["status"] == "UNTESTED" and unknown["matches"] is False and unknown["ok_for_real_money"] is False
    none_given = ev.check_idea(None, asset_class="equity", symbol="SPY", direction="bull")
    assert none_given["signal_id"] == "my_idea" and none_given["ok_for_real_money"] is False


def test_check_idea_requires_the_tested_vehicle() -> None:
    shares = ev.check_idea("core_sleeve", asset_class="equity", symbol="XLK", direction="bull", vehicle_id="shares")
    assert shares["ok_for_real_money"] is True
    calls = ev.check_idea("core_sleeve", asset_class="equity", symbol="XLK", direction="bull", vehicle_id="long_option_90d")
    assert calls["matches"] is False and "shares" in calls["reason"]
    o1_shares = ev.check_idea("spy_o1_bull_put", asset_class="equity", symbol="SPY", direction="bull", vehicle_id="shares")
    assert o1_shares["matches"] is False and o1_shares["ok_for_real_money"] is False
    perp = ev.check_idea("btc_trend_long", asset_class="crypto", symbol="BTC", direction="bull", vehicle_id="hl_perp")
    assert perp["matches"] is True
    any_vehicle = ev.check_idea("my_idea", asset_class="equity", symbol="SPY", direction="bull", vehicle_id="debit_vertical")
    assert any_vehicle["matches"] is True and any_vehicle["ok_for_real_money"] is False


def test_check_idea_requires_a_currently_shown_pick() -> None:
    off = ev.check_idea("core_sleeve", asset_class="equity", symbol="NVDA", direction="bull", vehicle_id="shares",
                        current_symbols=("XLE", "XLV"))
    assert off["matches"] is False and off["ok_for_real_money"] is False and "NVDA" in off["reason"]
    on = ev.check_idea("core_sleeve", asset_class="equity", symbol="xle", direction="bull", vehicle_id="shares",
                       current_symbols=("XLE", "XLV"))
    assert on["ok_for_real_money"] is True
    unknown = ev.check_idea("core_sleeve", asset_class="equity", symbol="XLE", direction="bull", vehicle_id="shares",
                            current_symbols=())
    assert unknown["matches"] is False
