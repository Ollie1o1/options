"""The desk's Levels screen with fake feeds: the background account read, the map, walls and the forward snapshot."""
from __future__ import annotations

from typing import Any, Dict

import pytest

from src.crypto_desk.live import DeskError
from tests.crypto_desk.test_live import env  # noqa: F401 - pytest fixture

ADDRS = ["0x" + f"{i:040x}" for i in range(1, 4)]


def wire(e: Dict[str, Any], *, board_fails: bool = False) -> None:
    desk, client = e["desk"], e["client"]
    px = client.assets["AAA"].mark_px

    def board() -> Any:
        if board_fails:
            raise RuntimeError("leaderboard down")
        return [{"ethAddress": a, "accountValue": "100", "windowPerformances": [["week", {"vlm": "5"}]]} for a in ADDRS]

    def state(payload: Dict[str, Any], *, weight: float) -> Any:
        assert payload["type"] == "clearinghouseState" and weight == 2.0
        return {"assetPositions": [
            {"position": {"coin": "AAA", "szi": "100", "positionValue": "5000000", "liquidationPx": str(px * 0.97)}},
            {"position": {"coin": "AAA", "szi": "-100", "positionValue": "300000", "liquidationPx": str(px * 1.05)}},
        ]}

    client.post_info_weighted = state
    desk.liq_leaderboard_fetch = board
    desk.liq_run_async = lambda fn: fn()


def test_levels_screen_with_map_walls_and_one_snapshot_a_day(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    out = env["desk"].coin_levels("AAA")
    assert out["coin"] == "AAA" and out["levels"]
    liq = out["liq"]
    assert liq["status"] == "ready" and liq["accounts_read"] == 3
    m = liq["map"]
    assert m["sampled_usd"] == pytest.approx(3 * 5_300_000)
    assert m["clusters"], "15M of longs against the fake open interest is a cluster"
    assert out["walls"] is not None
    assert all(x["p_touch"] is None for x in out["levels"]), "touch chances cover BTC, ETH and SOL only"
    assert out["snapshot_stored"] is True
    assert out["forward"]["snapshots"] == 1
    again = env["desk"].coin_levels("AAA")
    assert again["snapshot_stored"] is False and again["forward"]["snapshots"] == 1


def test_a_failed_account_read_leaves_the_levels_standing(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env, board_fails=True)
    out = env["desk"].coin_levels("AAA")
    assert out["liq"]["status"] == "failed" and "leaderboard down" in out["liq"]["error"]
    assert out["levels"] and out["snapshot_stored"] is False


def test_sweep_is_not_repeated_within_thirty_minutes(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    desk = env["desk"]
    assert desk.start_liq_sweep() is True
    assert desk.start_liq_sweep() is False
    env["clock"]["t"] += 1801
    assert desk.start_liq_sweep() is True


def test_unknown_coin_is_refused(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    with pytest.raises(DeskError):
        env["desk"].coin_levels("NOPE")


def test_lower_case_coin_is_found(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    assert env["desk"].coin_levels("aaa", with_map=False)["coin"] == "AAA"


def test_k_prefixed_coin_resolves_from_any_case(env: Dict[str, Any]) -> None:  # noqa: F811
    import dataclasses

    client = env["client"]
    client.candles["kPEPE"] = client.candles["AAA"].copy()
    client.assets["kPEPE"] = dataclasses.replace(client.assets["AAA"], coin="kPEPE")
    wire(env)
    for raw in ("kPEPE", "kpepe", "KPEPE"):
        out = env["desk"].coin_levels(raw, with_map=False)
        assert out["coin"] == "kPEPE" and out["levels"]


def test_levels_positioning_hlp_and_scan_sweeps(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    desk = env["desk"]
    desk.liq_hlp_vault_fetch = lambda: {"relationship": {"data": {"childAddresses": ["0x" + f"{99:040x}"]}}}
    out = desk.coin_levels("AAA")
    pos = out["positioning"]
    assert pos is not None and pos["hlp"] is not None
    assert pos["hlp"]["vaults_read"] == 2
    assert isinstance(out["sweeps"], list)
    assert out["micro_flow"] is not None and out["micro_flow"]["coin"] == "AAA"
    rad = desk.scan_sweeps(["AAA", "BBB"])
    assert rad["coins_scanned"] == ["AAA", "BBB"] and isinstance(rad["setups"], list) and not rad["errors"]


def test_coin_intraday_odds_and_trade_lab_k_prefix_with_micro_flow(env: Dict[str, Any]) -> None:  # noqa: F811
    import dataclasses
    import numpy as np

    client = env["client"]
    rng = np.random.default_rng(11)
    orig_get = client.get_candle_snapshot

    def get_with_vol(coin: str, interval: str, start_ms: int, end_ms: int) -> Any:
        rows = orig_get(coin, interval, start_ms, end_ms)
        if interval == "1h" and rows:
            px = float(rows[0]["close"])
            out_r = []
            for row in rows:
                px = px * float(np.exp(rng.normal(0.0, 0.006)))
                out_r.append({**row, "open": px, "high": px * 1.003, "low": px * 0.997, "close": px})
            return out_r
        return rows

    client.get_candle_snapshot = get_with_vol
    client.candles["kPEPE"] = client.candles["AAA"].copy()
    client.assets["kPEPE"] = dataclasses.replace(client.assets["AAA"], coin="kPEPE")

    io_res = env["desk"].coin_intraday_odds("AAA", side="long", stop_px=float(client.assets["AAA"].mark_px) * 0.97)
    assert io_res["coin"] == "AAA" and len(io_res["horizons"]) == 4 and io_res["trade_check"] is not None

    sim = env["desk"].simulate_trade("kpepe", side="long", stop_pct=0.04, hold_hours=24.0)
    assert sim["coin"] == "kPEPE" and sim["micro_flow"]["coin"] == "kPEPE" and sim.get("intraday_odds") is not None
