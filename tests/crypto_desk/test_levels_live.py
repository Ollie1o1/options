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


def test_levels_pass_the_cached_deribit_chain_without_fitting_a_surface(
        env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    """The screen reads only the chain; the SVI surface fit (about 1.7 s for BTC) was built and thrown away."""
    from src.crypto_desk import levels_screen as lsc
    from src.crypto_desk import pred_bridge
    from tests.crypto_desk.test_trade_lab import _make_deribit_chain

    wire(env)
    desk = env["desk"]
    px = float(env["client"].assets["BTC"].mark_px)
    fetched = {"n": 0}

    def chain(_coin: str) -> Any:
        fetched["n"] += 1
        return _make_deribit_chain(spot=px)

    desk.feeds.deribit_chain = chain
    fits = {"n": 0}
    real_fit = pred_bridge.build_deribit_surface

    def counting_fit(*a: Any, **k: Any) -> Any:
        fits["n"] += 1
        return real_fit(*a, **k)

    monkeypatch.setattr(pred_bridge, "build_deribit_surface", counting_fit)
    seen: Dict[str, Any] = {}
    real_build = lsc.build_screen

    def spy(*a: Any, **k: Any) -> Any:
        seen["chain"] = k.get("deribit_chain")
        return real_build(*a, **k)

    monkeypatch.setattr(lsc, "build_screen", spy)
    desk.coin_levels("BTC", with_map=False)
    desk.coin_levels("BTC", with_map=False)
    assert fits["n"] == 0, "Levels never uses the surface, so it must not fit one"
    assert fetched["n"] == 1, "the chain is cached between loads"
    assert seen["chain"] is not None and len(seen["chain"]) > 0


def _restarted(e: Dict[str, Any], pending: list) -> Any:
    """A second desk on the same databases, as after a server restart; its account read waits in `pending`."""
    from src.crypto_desk.live import CryptoDesk

    old = e["desk"]
    desk = CryptoDesk(old.feeds, market_db=old.market_db, paper_db=e["paper_db"], profile_path=e["profile_path"],
                      clock=lambda: e["clock"]["t"], evidence_path=None)
    wire({**e, "desk": desk})
    desk.liq_run_async = pending.append
    return desk


def test_after_a_restart_the_saved_read_shows_at_once_with_its_age_and_is_never_a_study_snapshot(
        env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    assert env["desk"].start_liq_sweep() is True          # read and saved, no screen built so no snapshot yet
    env["clock"]["t"] += 2 * 3600
    pending: list = []
    desk = _restarted(env, pending)
    out = desk.coin_levels("AAA")
    liq = out["liq"]
    assert liq["status"] == "reading" and len(pending) == 1, "a fresh read starts straight away"
    assert liq["saved"] is True and liq["map"]["clusters"] and out["positioning"] is not None
    assert liq["age_sec"] == pytest.approx(2 * 3600, abs=5)
    assert out["snapshot_stored"] is False and out["forward"]["snapshots"] == 0
    pending.pop()()                                        # the fresh read finishes
    fresh = desk.coin_levels("AAA")
    assert fresh["liq"]["status"] == "ready" and fresh["liq"]["saved"] is False
    assert fresh["snapshot_stored"] is True


def test_a_saved_read_under_thirty_minutes_old_still_starts_a_fresh_one(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    env["desk"].start_liq_sweep()
    env["clock"]["t"] += 60
    pending: list = []
    desk = _restarted(env, pending)
    assert desk.start_liq_sweep() is True and len(pending) == 1


def test_a_saved_read_older_than_a_day_is_not_shown(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    env["desk"].start_liq_sweep()
    env["clock"]["t"] += 25 * 3600
    desk = _restarted(env, [])
    liq = desk.coin_levels("AAA")["liq"]
    assert "map" not in liq and liq["status"] == "reading"


def _check_bars(bars: Any, limit: int) -> None:
    import math

    assert isinstance(bars, list) and 0 < len(bars) <= limit
    assert all(set(b) - {"v"} == {"t", "o", "h", "l", "c"} and b.get("v", 1.0) > 0 for b in bars)
    ts = [b["t"] for b in bars]
    assert ts == sorted(ts) and len(set(ts)) == len(ts) and ts[-1] < 10_000_000_000, "UTC seconds, oldest first"
    assert all(math.isfinite(b[k]) for b in bars for k in ("o", "h", "l", "c"))


def test_levels_carry_daily_and_hourly_bars_for_the_chart(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    chart = env["desk"].coin_levels("AAA", with_map=False)["chart"]
    _check_bars(chart["daily"], 180)
    _check_bars(chart["hourly"], 168)
    assert len(chart["hourly"]) == 168
    assert env["desk"].coin_levels("AAA", with_map=False, with_sweeps=False)["chart"]["hourly"] == []


def test_a_bad_bar_is_left_out_of_the_chart_never_filled() -> None:
    import pandas as pd

    from src.crypto_desk.live import _bars_payload

    df = pd.DataFrame({"open_time_ms": [86_400_000 * d for d in (1, 2, 3, 4)], "open": [1.0, 2.0, 3.0, 4.0],
                       "high": [1.5, float("nan"), 3.5, 4.5], "low": [0.5, 1.5, 2.5, 3.5], "close": [1.2, 2.2, 3.2, 4.2]})
    got = _bars_payload(df, 2)
    assert got == [{"t": 259_200, "o": 3.0, "h": 3.5, "l": 2.5, "c": 3.2}, {"t": 345_600, "o": 4.0, "h": 4.5, "l": 3.5, "c": 4.2}]
    assert [b["t"] for b in _bars_payload(df, 10)] == [86_400, 259_200, 345_600], "the NaN day is a gap"
    assert _bars_payload(None, 10) == [] and _bars_payload(pd.DataFrame(), 10) == []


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


def test_every_map_read_is_logged_once_for_the_intraday_forward_record(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.db import liq_map_intraday_count

    wire(env)
    env["desk"].coin_levels("AAA")
    env["desk"].coin_levels("AAA")                       # same read, same sweep_ms: stored once
    assert liq_map_intraday_count(db_path=env["desk"].market_db) == 1


def test_stored_candles_draw_at_once_without_asking_the_exchange(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    wire(env)
    desk = env["desk"]
    empty = desk.stored_candles("AAA", "1d")
    assert empty["bars"] == [] and empty["last_t"] is None, "nothing saved yet: say so, draw nothing"
    desk.coin_levels("AAA", with_map=False)

    def refuse(*_a: Any, **_k: Any) -> Any:
        raise AssertionError("stored candles must not use the network")

    desk._candles = refuse
    env["client"].candles = refuse
    got = desk.stored_candles("aaa", "1d")
    assert got["coin"] == "AAA" and got["stored"] is True
    _check_bars(got["bars"], 180)
    assert got["last_t"] == got["bars"][-1]["t"]
    _check_bars(desk.stored_candles("AAA", "1h")["bars"], 168)
    with pytest.raises(DeskError):
        desk.stored_candles("AAA", "5m")

    app = CryptoWebApp(desk=desk)
    r = app.handle("GET", "/crypto/api/candles/AAA?interval=1d&stored=1", headers={"Host": "127.0.0.1:8512"})
    assert r.status == 200 and b'"stored": true' in r.body.replace(b'"stored":true', b'"stored": true')


def test_the_range_ahead_is_the_odds_model_in_prices() -> None:
    from types import SimpleNamespace

    import numpy as np

    from src.crypto_desk.live import range_ahead

    close = np.column_stack([np.linspace(-0.1, 0.1, 101), np.linspace(-0.2, 0.2, 101)])
    one, two = range_ahead(SimpleNamespace(close=close), 200.0)
    assert (one["days"], two["days"]) == (1, 2)
    assert one["lo80"] == pytest.approx(200 * np.exp(-0.08)) and one["hi80"] == pytest.approx(200 * np.exp(0.08))
    assert two["lo50"] == pytest.approx(200 * np.exp(-0.1)) and two["hi50"] == pytest.approx(200 * np.exp(0.1))
    assert range_ahead(None, 200.0) == [] and range_ahead(SimpleNamespace(close=close), float("nan")) == []
    close[0, 1] = np.nan
    assert range_ahead(SimpleNamespace(close=close), 200.0) == [], "a broken day leaves no range at all"


def test_a_coin_without_odds_gets_no_range_ahead(env: Dict[str, Any]) -> None:  # noqa: F811
    wire(env)
    assert env["desk"].coin_levels("AAA", with_map=False)["range_ahead"] == []
