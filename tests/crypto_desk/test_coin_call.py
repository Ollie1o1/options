"""Offline tests for the coin call (`src.crypto_desk.coin_call`): a lean whose size follows its evidence."""
from __future__ import annotations

import dataclasses
import io
import json
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import pytest
from rich.console import Console

from src.crypto_desk import coin_call as cc
from src.crypto_desk import paper_book as pb
from src.crypto_desk.feeds import get_deribit_usdc_chain
from src.crypto_desk.live import DeskError
from src.crypto_desk.payload import call_payload
from src.crypto_desk.pred_bridge import build_deribit_surface
from src.crypto_desk.render import call_panel
from tests.crypto_desk.test_live import env  # noqa: F401
from tests.crypto_desk.test_scanners import _make_perp

DAY = 86_400_000
MONDAY = 1_796_083_200_000 - (1_796_083_200_000 - 4 * DAY) % (7 * DAY)
NOW = MONDAY + 9 * 3_600_000


def _daily(drift: float, *, n: int = 200, last: float = 100.0, now: int = NOW) -> pd.DataFrame:
    px = np.exp(np.cumsum(np.full(n, drift)))
    px = px / px[-1] * last
    today = now - now % DAY
    return pd.DataFrame({"open_time_ms": [today - (n - i) * DAY for i in range(n)], "open": px, "high": px * 1.02,
                         "low": px * 0.98, "close": px})


def _surface(spot: float = 100.0, skew: float = 0.0, days: Tuple[float, ...] = (3.0, 10.0)) -> Any:
    rows = [{"underlying_price": spot, "strike": k, "type": t, "mark_iv": 60.0 - skew * (k / spot - 1.0) * 100.0,
             "expiration_timestamp_ms": NOW + int(d * DAY)}
            for d in days for k in np.arange(0.7, 1.31, 0.05) * spot for t in ("call", "put")]
    return build_deribit_surface(pd.DataFrame(rows), currency="BTC", now_ms=NOW, spot_px=spot)


def _call(coin: str = "BTC", drift: float = -0.01, *, held: Optional[List[Tuple[str, str]]] = None, surface: Any = None,
          funding: float = 0.0, price: float = 100.0, daily: Optional[pd.DataFrame] = None) -> cc.CoinCall:
    asset = dataclasses.replace(_make_perp(coin, price), funding_hourly=funding)
    return cc.build_call(coin, _daily(drift) if daily is None else daily, asset, now_ms=NOW, surface=surface,
                         held=held or [], bankroll_usd=10_000.0)


# ── Size follows evidence ─────────────────────────────────────────────────

@pytest.mark.parametrize("coin,drift,side,evidence,risk", [
    ("BTC", 0.01, "long", "supported", 1.0), ("BTC", -0.01, "short", "weak", 0.5),
    ("SOL", 0.01, "long", "weak", 0.5), ("SOL", -0.01, "short", "weak", 0.5), ("ETH", 0.01, "long", "supported", 1.0),
    ("ETH", -0.01, "short", "weak", 0.5),
])
def test_only_the_side_that_passed_its_test_gets_the_larger_size(
    coin: str, drift: float, side: str, evidence: str, risk: float
) -> None:
    c = _call(coin, drift)
    assert (c.side, c.evidence, c.risk_pct) == (side, evidence, risk)
    assert c.risk_usd == pytest.approx(10_000 * risk / 100)
    assert "supported" in c.headline if evidence == "supported" else "weak" in c.headline


def test_a_second_same_way_position_is_halved_and_says_why() -> None:
    c = _call("SOL", -0.01, held=[("BTC", "short")])
    assert c.risk_pct == 0.25 and c.halved_for == "BTC" and any("halved" in x for x in c.reasons_against)
    assert _call("SOL", -0.01, held=[("BTC", "long"), ("SOL", "short"), ("DOGE", "short")]).risk_pct == 0.5


def test_stop_is_two_atr_from_the_live_price_on_the_losing_side() -> None:
    up, down = _call(drift=0.001), _call(drift=-0.001)
    assert up.stop_px is not None and down.stop_px is not None
    assert up.stop_px < 100.0 < down.stop_px and up.stop_frac == pytest.approx(0.08, rel=0.1)


# ── No lean rather than a guess ───────────────────────────────────────────

def test_no_lean_has_no_size_stop_or_flip() -> None:
    n = 200
    px = np.r_[np.linspace(200, 80, n - 28), np.linspace(81, 100, 28)]
    df = _daily(0.0)
    for k in ("open", "close"):
        df[k] = px
    df["high"], df["low"] = px * 1.02, px * 0.98
    c = _call(daily=df)
    assert c.side is None and c.risk_usd == 0.0 and c.stop_px is None and c.flip_px is None
    assert "disagree" in c.evidence_text and c.evidence == "none"


@pytest.mark.parametrize("drop", [1, 40])
def test_a_missing_or_late_bar_gives_no_reading(drop: int) -> None:
    df = _daily(-0.01)
    c = _call(daily=df.drop(df.index[-drop]).reset_index(drop=True))
    assert c.side is None and "missing or late" in c.evidence_text


def test_the_forming_bar_never_changes_the_lean() -> None:
    df = _daily(-0.01)
    forming = pd.DataFrame([{"open_time_ms": NOW - NOW % DAY, "open": 100.0, "high": 900.0, "low": 99.0, "close": 900.0}])
    a, b = _call(daily=df), _call(daily=pd.concat([df, forming], ignore_index=True))
    assert a == b


def test_the_flip_price_is_where_the_next_close_ends_the_lean() -> None:
    for drift in (0.01, -0.01):
        df = _daily(drift)
        c = _call(daily=df)
        closes = df["close"].to_numpy()
        assert c.flip_px is not None
        s = 1 if drift > 0 else -1
        assert cc.lean(np.r_[closes, c.flip_px * (1 - s * 1e-6)]).side is None
        assert cc.lean(np.r_[closes, c.flip_px * (1 + s * 1e-6)]).side == c.side


def test_a_price_already_past_the_flip_is_called_out() -> None:
    c = _call(drift=-0.01)
    assert c.flip_px is not None
    late = _call(drift=-0.01, price=c.flip_px * 1.01)
    assert late.side == "short" and any("already past" in x for x in late.reasons_against)


# ── Odds ──────────────────────────────────────────────────────────────────

def test_odds_come_from_the_smile_and_are_near_even() -> None:
    c = _call(surface=_surface())
    assert c.odds is not None and 0.48 < c.odds.p_below < 0.56
    assert c.odds.sd_frac == pytest.approx(0.6 * (7 / 365) ** 0.5, rel=0.05)
    assert c.odds.p_touch_stop is not None and 0.0 < c.odds.p_touch_stop < 0.7
    assert any("options price" in x for x in c.reasons_against)


def test_odds_are_unavailable_rather_than_extended_past_the_listed_expiries() -> None:
    assert _call(surface=None).odds is None
    assert _call(surface=_surface(days=(1.0, 2.0))).odds is None
    assert _call(surface=_surface(days=(20.0, 40.0))).odds is None


def test_funding_is_for_the_side_that_receives_it() -> None:
    paid = _call(drift=-0.01, funding=0.0001)
    assert any("pays" in x for x in paid.reasons_for)
    charged = _call(drift=0.01, funding=0.0001)
    assert any("costs" in x for x in charged.reasons_against)


def test_the_sol_chain_reads_usdc_contracts_and_decimal_strikes() -> None:
    def get(url: str, params: Any, headers: Any, timeout: float) -> Any:
        base = {"mark_iv": 75.0, "underlying_price": 70.0}
        return {"result": [
            {**base, "instrument_name": "SOL_USDC-11DEC26-70-C"}, {**base, "instrument_name": "SOL_USDC-11DEC26-62d5-P"},
            {**base, "instrument_name": "XRP_USDC-11DEC26-2-C"}, {**base, "instrument_name": "SOL_USDC-11DEC26-80-C", "mark_iv": None},
        ]}

    df = get_deribit_usdc_chain("SOL", get_transport=get)
    assert sorted(df["strike"]) == [62.5, 70.0] and set(df["type"]) == {"call", "put"}
    assert df["expiration_timestamp_ms"].iloc[0] % DAY == 8 * 3_600_000


# ── Forward log ───────────────────────────────────────────────────────────

def test_calls_are_logged_only_on_the_first_day_of_the_utc_week() -> None:
    assert cc.log_week(MONDAY) == MONDAY and cc.log_week(MONDAY + DAY - 1) == MONDAY
    assert cc.log_week(MONDAY + DAY) is None and cc.log_week(MONDAY - 1) is None


def test_the_first_call_of_a_week_is_kept(tmp_path: Any) -> None:
    db = str(tmp_path / "p.db")
    pb.log_call(MONDAY, _call(), db_path=db)
    pb.log_call(MONDAY, _call(price=50.0), db_path=db)
    pb.log_call(MONDAY, _call("SOL"), db_path=db)
    assert pb.call_log_count(db_path=db) == 2 and pb.logged_calls(MONDAY, db_path=db) == {"BTC", "SOL"}
    with pb._connect(db) as conn:
        assert conn.execute("SELECT price FROM coin_calls WHERE coin='BTC'").fetchone()["price"] == 100.0


def test_a_scan_logs_once_a_week_and_never_with_recording_off(env: Dict[str, Any]) -> None:  # noqa: F811
    desk, t = env["desk"], env["clock"]
    t["t"] = cc._MONDAY_MS / 1000 + 7 * 86_400 * 2915 + 3600
    env["desk"].record_shadow = False
    desk.refresh(force=True)
    assert pb.call_log_count(db_path=env["paper_db"]) == 0
    desk.record_shadow = True
    for _ in range(2):
        t["t"] += 60
        desk.refresh(force=True)
    with pb._connect(env["paper_db"]) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM coin_calls")]
    assert {r["coin"] for r in rows} == {"BTC", "ETH"}                # SOL is not listed in this fake market
    assert all(r["side"] is None and r["stop_px"] is None for r in rows)   # its history is far behind: no lean, still logged


# ── The desk, the terminal and the web ────────────────────────────────────

@pytest.fixture()
def btc(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> Dict[str, Any]:  # noqa: F811
    now = int(env["clock"]["t"] * 1000)
    df = _daily(-0.005, now=now, last=env["client"].assets["BTC"].mark_px)
    df["volume"] = 1.0
    env["client"].candles["BTC"] = df
    env["client"].assets["BTC"] = dataclasses.replace(env["client"].assets["BTC"], sz_decimals=5)
    return env


def test_the_ticket_uses_the_call_size_and_cannot_be_raised(btc: Dict[str, Any]) -> None:
    desk = btc["desk"]
    desk.refresh()
    call = desk.coin_call("BTC")
    assert call.side == "short" and call.risk_pct == 0.5
    t = desk.stage_call("BTC")
    assert t.side == "short" and t.playbook_id == "coin_call" and t.risk_pct <= 0.5 + 1e-9
    assert t.risk_usd <= 10_000 * 0.005 * 1.05 and "NEGATIVE_NET_EV" in t.gates
    assert desk.stage_call("BTC", risk_pct=5.0).risk_pct <= 0.5 + 1e-9
    assert desk.stage_call("BTC", risk_pct=0.1).risk_pct <= 0.1 + 1e-9
    with pytest.raises(pb.PaperBookError, match="reason"):
        desk.open_paper(t.ticket_id)
    pid = desk.open_paper(t.ticket_id, override_reason="following the call")
    row = next(r for r in pb.list_positions(db_path=btc["paper_db"]) if r["id"] == pid)
    assert row["playbook_id"] == "coin_call" and row["validation_status"] == "WEAK" and row["target_px"] is None
    assert row["time_exit_ms"] - row["created_ms"] == 7 * DAY


def test_other_coins_and_no_lean_are_refused(btc: Dict[str, Any]) -> None:
    desk = btc["desk"]
    desk.refresh()
    with pytest.raises(DeskError, match="BTC, ETH, SOL only"):
        desk.coin_call("AAA")
    with pytest.raises(DeskError, match="nothing to size"):
        desk.stage_call("ETH")                                        # 80 bars of history: no reading


def test_the_terminal_card_shows_the_answer_and_both_cases() -> None:
    for coin, drift in (("BTC", 0.01), ("SOL", 0.01)):
        d = call_payload(_call(coin, drift, surface=_surface()), logged=3)
        for width in (80, 160):
            con = Console(width=width, record=True, file=io.StringIO())
            con.print(call_panel(d))
            text = " ".join(con.export_text().split())
            for token in ("lean", "Size", "Risk", "stop", "For", "Against", "2027-06-01", "3 weekly calls"):
                assert token in text
    none = call_payload(_call(daily=_daily(-0.01).iloc[:-1]), logged=0)
    con = Console(width=100, record=True, file=io.StringIO())
    con.print(call_panel(none))
    text = con.export_text()
    assert "no lean" in text and "Size" not in text and "unavailable" in text


def test_a_short_lean_is_shown_as_cash_with_no_size() -> None:
    d = call_payload(_call("BTC", -0.01, surface=_surface()), logged=3)
    assert d["side"] == "short"                                   # the logged call itself is unchanged
    con = Console(width=160, record=True, file=io.StringIO())
    con.print(call_panel(d))
    text = " ".join(con.export_text().split())
    assert "no tested trade, stay in cash" in text and "a daily close above" in text
    assert "Size" not in text and "at the stop" not in text


def test_the_web_serves_the_call_and_stages_it_only_with_the_desk_header(btc: Dict[str, Any]) -> None:
    from src.crypto_desk.web import CryptoWebApp

    app = CryptoWebApp(btc["desk"], run_async=lambda fn: fn())
    host = {"Host": "127.0.0.1"}
    app.handle("GET", "/crypto/api/overview", headers=host)
    got = app.handle("GET", "/crypto/api/call/BTC", headers=host)
    assert got is not None and got.status == 200
    d = json.loads(got.body)
    assert d["side"] == "short" and d["qty"] * d["price"] == pytest.approx(d["notional_usd"])
    bad = app.handle("GET", "/crypto/api/call/AAA", headers=host)
    assert bad is not None and bad.status == 400
    body = json.dumps({"coin": "BTC"}).encode()
    no = app.handle("POST", "/crypto/api/stage-call", headers=host, body=body)
    yes = app.handle("POST", "/crypto/api/stage-call", headers={**host, "X-Crypto-Desk": "1"}, body=body)
    assert no is not None and no.status == 403 and yes is not None and yes.status == 200
    assert json.loads(yes.body)["playbook_name"] == "Coin call"


def test_the_forward_log_is_counts_only_everywhere() -> None:
    assert set(call_payload(_call(), logged=1)) & {"outcome", "result", "hit_rate", "win_rate"} == set()


def test_rule_lean_drops_long_when_stop_is_nonpositive() -> None:
    df = _daily(0.01)
    # Huge intraday range makes 2 * ATR exceed price -> stop <= 0, matching build_call
    df["high"] = df["close"] * 3.0
    df["low"] = df["close"] * 0.1
    price = float(df["close"].iloc[-1])
    got, stop_frac = cc.rule_lean(df, NOW, price)
    assert got.side is None and stop_frac is None
