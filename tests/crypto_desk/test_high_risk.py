"""Offline tests for the high-risk section (`src.crypto_desk.high_risk`): small fixed stakes, paper only."""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import high_risk as hr
from src.crypto_desk import paper_book as pb
from src.crypto_desk.live import DeskError
from src.crypto_desk.payload import snapshot_payload
from tests.crypto_desk.test_live import env  # noqa: F401
from tests.crypto_desk.test_scanners import _make_perp

DAY = 86_400_000
NOW = 1_790_000_000_000


def _candles(sigma: float, *, n: int = 200, drift: float = 0.0, seed: int = 3, last: float = 10.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    px = np.exp(np.cumsum(rng.normal(drift, sigma, n)))
    px = px / px[-1] * last
    o = np.r_[px[0], px[:-1]]
    return pd.DataFrame({
        "open_time_ms": [NOW - (n - 1 - i) * DAY for i in range(n)], "open": o, "high": np.maximum(o, px) * (1 + sigma / 3),
        "low": np.minimum(o, px) * (1 - sigma / 3), "close": px,
    })


def _bet(**over: Any) -> hr.HighRiskBet:
    asset = _make_perp("AAA", 10.0, max_leverage=20)
    got = hr.build_bet(asset, _candles(0.05), "long", now_ms=NOW)
    assert got is not None
    import dataclasses

    return dataclasses.replace(got, **over) if over else got


# ── The bet ───────────────────────────────────────────────────────────────

def test_the_most_a_bet_can_lose_is_the_stake() -> None:
    b = _bet()
    assert b.stake_usd == hr.STAKE_USD == 100.0
    assert b.margin_usd + b.entry_fee_usd == pytest.approx(b.stake_usd)
    assert b.notional_usd == pytest.approx(b.margin_usd * b.leverage)
    assert b.loss_usd == b.stake_usd


@pytest.mark.parametrize("side", ["long", "short"])
def test_liquidation_is_on_the_losing_side_and_target_on_the_winning_side(side: str) -> None:
    b = hr.build_bet(_make_perp("AAA", 10.0, max_leverage=20), _candles(0.05), side, now_ms=NOW)
    assert b is not None
    if side == "long":
        assert b.liq_px < 10.0 < b.target_px
    else:
        assert b.target_px < 10.0 < b.liq_px
    assert b.win_usd > 0.0


@pytest.mark.parametrize("cap", [20, 5, 3])
def test_a_win_pays_well_over_the_stake(cap: int) -> None:
    b = hr.build_bet(_make_perp("AAA", 10.0, max_leverage=cap), _candles(0.03), "long", now_ms=NOW)
    assert b is not None and b.win_usd > 1.4 * b.loss_usd


def test_calmer_coins_get_more_leverage_and_the_cap_holds() -> None:
    calm = hr.build_bet(_make_perp("A", 10.0, max_leverage=50), _candles(0.02), "long", now_ms=NOW)
    wild = hr.build_bet(_make_perp("B", 10.0, max_leverage=50), _candles(0.07), "long", now_ms=NOW)
    assert calm is not None and wild is not None
    assert wild.leverage < calm.leverage <= hr.MAX_LEVERAGE
    for b in (calm, wild):
        assert b.p_liq_72h <= hr.MAX_P_LIQ
    low_cap = hr.build_bet(_make_perp("C", 10.0, max_leverage=3), _candles(0.02), "long", now_ms=NOW)
    assert low_cap is not None and low_cap.leverage <= 3


def test_a_coin_too_wild_for_even_the_lowest_leverage_is_skipped() -> None:
    assert hr.build_bet(_make_perp("A", 10.0, max_leverage=20), _candles(0.60), "long", now_ms=NOW) is None


def test_liquidation_chance_is_the_worse_of_history_and_the_volatility_model() -> None:
    df = _candles(0.05)
    far, near = hr.liquidation_chance(df, "long", 0.40), hr.liquidation_chance(df, "long", 0.05)
    assert 0.0 <= far < near <= 1.0
    crash = df.copy()
    crash.loc[crash.index[100:110], "low"] *= 0.3
    assert hr.liquidation_chance(crash, "long", 0.40) > far


def test_too_little_history_is_unavailable_not_guessed() -> None:
    assert hr.build_bet(_make_perp("A", 10.0), _candles(0.05).tail(30), "long", now_ms=NOW) is None


def test_costs_are_shown_as_the_expected_loss_without_an_edge() -> None:
    b = _bet()
    assert b.cost_usd > b.entry_fee_usd > 0.0
    assert b.ev_no_edge_usd == -b.cost_usd


def test_ideas_take_the_wildest_coins_and_split_them_by_recent_direction() -> None:
    assets = {c: _make_perp(c, 10.0, max_leverage=20) for c in ("UP", "DOWN", "FLAT", "CALM")}
    daily = {"UP": _candles(0.05, drift=0.06, seed=1), "DOWN": _candles(0.05, drift=-0.06, seed=2),
             "FLAT": _candles(0.05, seed=4), "CALM": _candles(0.005, seed=5)}
    out = hr.find_bets(assets, daily, now_ms=NOW)
    sides = {b.coin: b.side for b in (*out["longs"], *out["shorts"])}
    assert sides["UP"] == "long" and sides["DOWN"] == "short" and "CALM" not in sides
    assert all(b.evidence == "unproven" for b in (*out["longs"], *out["shorts"]))
    assert len(out["longs"]) <= hr.MAX_LISTED and len(out["shorts"]) <= hr.MAX_LISTED


# ── The paper book ────────────────────────────────────────────────────────

def _open(db: str, n: int = 0, **over: Any) -> int:
    return pb.open_high_risk(_bet(bet_id=f"H{n}", coin=f"C{n}", **over), now_ms=NOW, db_path=db)


@pytest.fixture()
def db(tmp_path: Any) -> str:
    return str(tmp_path / "p.db")


def test_at_most_three_bets_are_open_and_never_two_in_one_coin(db: str) -> None:
    for i in range(3):
        _open(db, i)
    with pytest.raises(pb.PaperBookError, match="three"):
        _open(db, 9)
    db2 = db + "2"
    _open(db2, 1)
    with pytest.raises(pb.PaperBookError, match="already"):
        pb.open_high_risk(_bet(bet_id="other", coin="C1"), now_ms=NOW, db_path=db2)


def test_bets_never_touch_the_main_desk_numbers(db: str) -> None:
    from src.crypto_desk.profile import CryptoProfile

    _open(db, 1)
    assert pb.list_positions(db_path=db) == []
    state = pb.book_state(CryptoProfile(), marks={"C1": 10.0}, now_ms=NOW, db_path=db)
    assert state.open_risk_usd == 0.0 and state.equity_usd == CryptoProfile().bankroll_usd
    assert pb.shadow_progress(db_path=db)["total"] == 0


def _bars(rows: list[tuple[float, float, float, float]]) -> pd.DataFrame:
    return pd.DataFrame([
        {"open_time_ms": NOW + i * 900_000, "open": o, "high": h, "low": lo, "close": c} for i, (o, h, lo, c) in enumerate(rows)
    ])


def test_liquidation_loses_the_stake_and_never_more_even_with_heavy_funding(db: str) -> None:
    pid = _open(db, 1)
    b = _bet()
    bars = _bars([(10.0, 10.0, 10.0, 10.0), (10.0, 10.0, b.liq_px * 0.5, b.liq_px * 0.5)])
    funding = pd.DataFrame({"time_ms": [NOW + 60_000], "funding_rate": [0.05]})
    pb.process_book({"C1": bars}, {"C1": funding}, now_ms=NOW + 3_600_000, db_path=db)
    row = next(r for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db) if r["id"] == pid)
    assert row["exit_reason"] == "liquidation"
    assert row["realized_pnl_usd"] == pytest.approx(-hr.STAKE_USD)


def test_the_target_pays_about_the_promised_win(db: str) -> None:
    pid = _open(db, 1)
    b = _bet()
    bars = _bars([(10.0, 10.0, 10.0, 10.0), (10.0, b.target_px * 1.02, 10.0, b.target_px)])
    pb.process_book({"C1": bars}, {}, now_ms=NOW + 3_600_000, db_path=db)
    row = next(r for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db) if r["id"] == pid)
    assert row["exit_reason"] == "take_profit"
    assert row["realized_pnl_usd"] == pytest.approx(b.win_usd, rel=0.10)


def test_the_clock_closes_a_bet_after_three_days(db: str) -> None:
    pid = _open(db, 1)
    bars = pd.DataFrame([{"open_time_ms": NOW + i * 3_600_000, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0}
                         for i in range(80)])
    pb.process_book({"C1": bars}, {}, now_ms=NOW + 80 * 3_600_000, db_path=db)
    row = next(r for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db) if r["id"] == pid)
    assert row["exit_reason"] == "time_exit"


def test_a_stale_bet_cannot_be_opened(db: str) -> None:
    with pytest.raises(pb.PaperBookError, match="expired"):
        pb.open_high_risk(_bet(created_ms=NOW - 3_600_000), now_ms=NOW, db_path=db)


def test_a_high_risk_bet_can_be_closed_by_hand(db: str) -> None:
    pid = _open(db, 1)
    out = pb.close_position(pid, px=10.0, now_ms=NOW + 1000, db_path=db)
    assert out["status"] == "closed" and out["realized_pnl_usd"] < 0.0


# ── The desk ──────────────────────────────────────────────────────────────

def test_the_snapshot_carries_the_section_with_its_limits(env: Dict[str, Any]) -> None:  # noqa: F811
    d = snapshot_payload(env["desk"].refresh())["high_risk"]
    assert d["stake_usd"] == 100.0 and d["max_open"] == 3 and d["open"] == []
    assert "unproven" in d["note"].lower()


def test_the_desk_opens_a_listed_bet_at_the_live_book(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(hr, "MIN_RV", 0.0)
    monkeypatch.setattr(hr, "MAX_P_LIQ", 1.0)
    desk = env["desk"]
    desk.refresh()
    with pytest.raises(DeskError, match="not listed"):
        desk.open_high_risk("NOPE", "long")
    found = [*desk.last.high_risk["longs"], *desk.last.high_risk["shorts"]]
    assert found
    pid = desk.open_high_risk(found[0].coin, found[0].side)
    d = snapshot_payload(desk.last)["high_risk"]
    assert [r["id"] for r in d["open"]] == [pid]
    assert desk.close_paper(pid)["status"] == "closed"


def test_the_web_button_opens_a_bet_only_with_the_desk_header(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import json

    from src.crypto_desk.web import CryptoWebApp

    monkeypatch.setattr(hr, "MIN_RV", 0.0)
    monkeypatch.setattr(hr, "MAX_P_LIQ", 1.0)
    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    app.handle("GET", "/crypto/api/overview", headers={"Host": "127.0.0.1"})
    found = [*app.desk.last.high_risk["longs"], *app.desk.last.high_risk["shorts"]][0]
    body = json.dumps({"coin": found.coin, "side": found.side}).encode()
    path = "/crypto/api/high-risk/open"
    no_header = app.handle("POST", path, headers={"Host": "127.0.0.1"}, body=body)
    assert no_header is not None and no_header.status == 403
    ok = app.handle("POST", path, headers={"Host": "127.0.0.1", "X-Crypto-Desk": "1"}, body=body)
    assert ok is not None and ok.status == 200
    again = app.handle("POST", path, headers={"Host": "127.0.0.1", "X-Crypto-Desk": "1"}, body=body)
    assert again is not None and again.status == 400


def test_the_terminal_shows_the_stake_the_warning_and_both_sides(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    import io

    from rich.console import Console

    from src.crypto_desk.render import high_risk_table

    monkeypatch.setattr(hr, "MIN_RV", 0.0)
    monkeypatch.setattr(hr, "MAX_P_LIQ", 1.0)
    d = snapshot_payload(env["desk"].refresh())
    for width in (80, 180):
        con = Console(width=width, record=True, file=io.StringIO())
        con.print(high_risk_table(d))
        text = con.export_text()
        assert "$100 per bet" in text and "Unproven" in text
        assert all(b["coin"] in text for side in ("longs", "shorts") for b in d["high_risk"][side])
