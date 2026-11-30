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


# ── Review fixes, 2026-11-30 ──────────────────────────────────────────────

BAR = 900_000


def test_the_promised_win_is_what_the_target_pays_to_the_cent(db: str) -> None:
    for i, side in enumerate(("long", "short")):
        b = hr.build_bet(_make_perp(f"C{i}", 10.0, max_leverage=20), _candles(0.05), side, now_ms=NOW)
        assert b is not None
        pid = pb.open_high_risk(b, now_ms=NOW, db_path=db)
        far = b.target_px * (1.02 if side == "long" else 0.98)
        bars = _bars([(10.0, 10.0, 10.0, 10.0), (10.0, max(10.0, far), min(10.0, far), b.target_px)])
        pb.process_book({f"C{i}": bars}, {}, now_ms=NOW + 3_600_000, db_path=db)
        row = next(r for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db) if r["id"] == pid)
        assert row["exit_reason"] == "take_profit"
        assert row["realized_pnl_usd"] == pytest.approx(b.win_usd, abs=0.01)


def _opening_bar(high: float, low: float) -> pd.DataFrame:
    start = NOW - NOW % BAR
    assert start < NOW
    return pd.DataFrame([
        {"open_time_ms": start, "open": 10.0, "high": high, "low": low, "close": 10.0},
        {"open_time_ms": start + BAR, "open": 10.0, "high": 10.0, "low": 10.0, "close": 10.0},
    ])


def test_the_bar_a_bet_opens_in_can_liquidate_it(db: str) -> None:
    pid = _open(db, 1)
    pb.process_book({"C1": _opening_bar(10.0, _bet().liq_px * 0.99)}, {}, now_ms=NOW + 2 * BAR, db_path=db)
    row = next(r for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db) if r["id"] == pid)
    assert row["exit_reason"] == "liquidation" and row["realized_pnl_usd"] == pytest.approx(-hr.STAKE_USD)


def test_the_bar_a_bet_opens_in_can_never_pay_the_target(db: str) -> None:
    _open(db, 1)
    pb.process_book({"C1": _opening_bar(_bet().target_px * 1.1, 10.0)}, {}, now_ms=NOW + 2 * BAR, db_path=db)
    assert [r["status"] for r in pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db)] == ["open"]


def test_an_open_bet_never_shows_a_loss_above_its_stake(db: str) -> None:
    _open(db, 1)
    row = pb.mark_positions({"C1": 0.01}, book=pb.BOOK_HIGH_RISK, db_path=db)[0]
    assert row["net_pnl_usd"] == pytest.approx(-hr.STAKE_USD) and row["r_now"] == pytest.approx(-1.0)


def test_a_closed_bet_can_be_tagged_but_a_shadow_position_cannot(db: str) -> None:
    pid = _open(db, 1)
    with pytest.raises(pb.PaperBookError, match="still open"):
        pb.tag_position(pid, "thesis_wrong", "", db_path=db)
    pb.close_position(pid, px=10.0, now_ms=NOW + 1000, db_path=db)
    pb.tag_position(pid, "thesis_wrong", "n", db_path=db)
    assert pb.list_positions(book=pb.BOOK_HIGH_RISK, db_path=db)[0]["close_tag"] == "thesis_wrong"
    with pb._connect(db, write=True) as conn:
        conn.execute("UPDATE positions SET book=? WHERE id=?", (pb.BOOK_SHADOW, pid))
    with pytest.raises(pb.PaperBookError, match="Shadow"):
        pb.tag_position(pid, "other", "", db_path=db)


def test_a_bet_from_an_old_scan_cannot_be_opened(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    monkeypatch.setattr(hr, "MIN_RV", 0.0)
    monkeypatch.setattr(hr, "MAX_P_LIQ", 1.0)
    desk = env["desk"]
    desk.refresh()
    found = [*desk.last.high_risk["longs"], *desk.last.high_risk["shorts"]][0]
    env["clock"]["t"] += 31 * 60
    with pytest.raises(DeskError, match="old"):
        desk.open_high_risk(found.coin, found.side)


def test_an_exit_alert_points_to_the_high_risk_view(env: Dict[str, Any], db: str) -> None:  # noqa: F811
    import dataclasses

    from src.crypto_desk.alerts import detect_crypto_events

    _open(db, 1)
    bars = _bars([(10.0, 10.0, 10.0, 10.0), (10.0, 10.0, _bet().liq_px * 0.9, 9.0)])
    events = pb.process_book({"C1": bars}, {}, now_ms=NOW + 3_600_000, db_path=db)
    env["desk"].record_shadow = False
    got = detect_crypto_events(dataclasses.replace(env["desk"].refresh(), paper_events=tuple(events)))
    assert [(e.category, e.cli_cmd) for e in got] == [("PAPER_EXIT", "opt crypto high-risk")]
    assert "high-risk" in got[0].title.lower()


def test_an_open_bet_without_a_live_price_says_so_in_the_terminal(db: str) -> None:
    import io

    from rich.console import Console

    from src.crypto_desk.payload import _paper_row
    from src.crypto_desk.render import high_risk_table

    _open(db, 1)
    for marks, expected in (({}, True), ({"C1": 10.0}, False)):
        rows = [_paper_row(r) for r in pb.mark_positions(marks, book=pb.BOOK_HIGH_RISK, db_path=db)]
        con = Console(width=160, record=True, file=io.StringIO())
        con.print(high_risk_table({"high_risk": hr.section({}, rows, pb.high_risk_summary(db_path=db))}))
        assert ("no live price" in con.export_text()) is expected
