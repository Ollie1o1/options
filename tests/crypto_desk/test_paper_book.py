"""Offline tests for `src.crypto_desk.paper_book` (ring-fenced paper perp + carry ledger)."""
from __future__ import annotations

import csv
import dataclasses
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
import pytest

from src.crypto_desk import paper_book as pb
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.staging import LadderRung, LeverageTicket, build_leverage_ticket
from tests.crypto_desk.test_phase3_audit import ASOF
from tests.crypto_desk.test_staging import _carry, _case

T0 = ASOF + 60_000
BAR = 900_000
HOUR = 3_600_000
PROFILE = CryptoProfile()
FIRST_BAR = (T0 // BAR + 1) * BAR


@pytest.fixture()
def db(tmp_path: Path) -> str:
    return str(tmp_path / "crypto_paper.db")


def _ticket(**over: Any) -> LeverageTicket:
    """Long 10 AAA in one post-only order at 100, stop 95, target 110, 2x, liq ~52, 1 bp/h adverse funding."""
    base = build_leverage_ticket(**_case())
    defaults: Dict[str, Any] = dict(
        coin="AAA", side="long", order_mode="maker_alo", ref_px=100.0, rungs=(LadderRung(100.0, 10.0, 1000.0, 1.0),),
        qty=10.0, notional_usd=1000.0, avg_entry_px=100.0, leverage=2.0, margin_usd=500.0, stop_px=95.0,
        stop_dist_frac=0.05, target_px=110.0, liq_px=52.0, risk_usd=52.0, exit_slippage_bps=20.0,
        time_exit_ms=T0 + 48 * HOUR, orders_expire_ms=T0 + 4 * HOUR, created_ms=T0, gates=(), hard_gates=(),
        stageable=True,
    )
    defaults.update(over)
    return dataclasses.replace(base, ticket_id=f"L-{os.urandom(4).hex()}", **defaults)


def _bars(*ohlc: Tuple[float, float, float, float], start: int = FIRST_BAR) -> pd.DataFrame:
    rows = [{"open_time_ms": start + i * BAR, "open": o, "high": h, "low": l, "close": c}
            for i, (o, h, l, c) in enumerate(ohlc)]
    return pd.DataFrame(rows)


def _step(db: str, bars: pd.DataFrame, funding: Optional[Sequence[Tuple[int, float]]] = None, coin: str = "AAA",
          now: Optional[int] = None) -> List[Dict[str, Any]]:
    f = pd.DataFrame(list(funding or []), columns=["time_ms", "funding_rate"])
    end = int(bars["open_time_ms"].iloc[-1]) + BAR
    return pb.process_book({coin: bars}, {coin: f}, now_ms=now or end, db_path=db)


def _one(db: str) -> Dict[str, Any]:
    rows = pb.list_positions(db_path=db)
    assert len(rows) == 1
    return rows[0]


# ── Opening rules ─────────────────────────────────────────────────────────

def test_hard_gates_can_never_be_overridden(db: str) -> None:
    t = _ticket(gates=("LIQ_TRAP",), hard_gates=("LIQ_TRAP",), stageable=False)
    with pytest.raises(pb.PaperBookError, match="LIQ_TRAP"):
        pb.open_ticket(t, now_ms=T0, override_reason="i know best", db_path=db)
    assert pb.list_positions(db_path=db) == []


def test_soft_gates_need_a_written_reason_that_is_stored(db: str) -> None:
    t = _ticket(gates=("STRATEGY_DEAD",), hard_gates=(), stageable=False)
    with pytest.raises(pb.PaperBookError, match="reason"):
        pb.open_ticket(t, now_ms=T0, db_path=db)
    with pytest.raises(pb.PaperBookError, match="reason"):
        pb.open_ticket(t, now_ms=T0, override_reason="  ", db_path=db)
    pb.open_ticket(t, now_ms=T0, override_reason="forward sample", db_path=db)
    assert _one(db)["override_reason"] == "forward sample"


def test_same_ticket_cannot_be_opened_twice(db: str) -> None:
    t = _ticket()
    pb.open_ticket(t, now_ms=T0, db_path=db)
    with pytest.raises(pb.PaperBookError, match="already"):
        pb.open_ticket(t, now_ms=T0, db_path=db)


def test_expired_ticket_is_refused(db: str) -> None:
    with pytest.raises(pb.PaperBookError, match="expired"):
        pb.open_ticket(_ticket(), now_ms=T0 + 31 * 60_000, db_path=db)


# ── Passive fills ─────────────────────────────────────────────────────────

def test_resting_order_does_not_fill_on_a_touch_only_on_trade_through(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 102, 100.0, 101)))
    assert _one(db)["status"] == "working"
    _step(db, _bars((101, 102, 99.9, 101), start=FIRST_BAR + BAR))
    p = _one(db)
    assert p["status"] == "open" and p["entry_px"] == 100.0 and p["qty"] == 10.0
    assert p["entry_fee_usd"] == pytest.approx(1000.0 * 0.00015)


def test_bars_that_began_before_the_order_cannot_fill_it(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 102, 90.0, 101), start=FIRST_BAR - BAR))
    assert _one(db)["status"] == "working"


def test_unfilled_ladder_expires_and_never_counts_as_a_trade(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 102, 100.5, 101)), now=T0 + 5 * HOUR)
    p = _one(db)
    assert p["status"] == "cancelled" and p["exit_reason"] == "UNFILLED" and p["realized_pnl_usd"] == 0.0
    s = pb.summarize(PROFILE, db_path=db)
    assert s["closed_trades"] == 0 and s["orders_placed"] == 1 and s["orders_filled"] == 0


def test_partial_ladder_fill_sizes_the_position_to_what_actually_filled(db: str) -> None:
    t = _ticket(rungs=(LadderRung(100.0, 5.0, 500.0, 0.5), LadderRung(98.0, 5.0, 490.0, 0.5)))
    pb.open_ticket(t, now_ms=T0, db_path=db)
    _step(db, _bars((101, 101, 99.0, 99.5)))
    p = _one(db)
    assert p["qty"] == 5.0 and p["entry_px"] == 100.0 and p["margin_usd"] == pytest.approx(250.0)
    _step(db, _bars((99.5, 99.5, 97.5, 98), start=FIRST_BAR + BAR))
    p = _one(db)
    assert p["qty"] == 10.0 and p["entry_px"] == pytest.approx(99.0)


def test_taker_ticket_fills_at_once_with_taker_fees(db: str) -> None:
    pb.open_ticket(_ticket(order_mode="taker", rungs=(LadderRung(100.2, 10.0, 1002.0, 1.0),)), now_ms=T0, db_path=db)
    p = _one(db)
    assert p["status"] == "open" and p["entry_fee_usd"] == pytest.approx(1002.0 * 0.00045)


# ── Exits ─────────────────────────────────────────────────────────────────

def _open(db: str, **over: Any) -> None:
    pb.open_ticket(_ticket(**over), now_ms=T0, db_path=db)
    _step(db, _bars((101, 101, 99.9, 100.5)))
    assert _one(db)["status"] == "open"


def test_stop_fills_at_the_stop_less_slippage_and_pays_taker(db: str) -> None:
    _open(db)
    _step(db, _bars((100, 100, 94.0, 96), start=FIRST_BAR + BAR))
    p = _one(db)
    assert p["status"] == "closed" and p["exit_reason"] == "stop_loss"
    assert p["exit_px"] == pytest.approx(95.0 * (1 - 0.0020))
    assert p["exit_fee_usd"] == pytest.approx(10 * p["exit_px"] * 0.00045)
    expect = 10 * (p["exit_px"] - 100.0) - p["entry_fee_usd"] - p["exit_fee_usd"] + p["funding_usd"]
    assert p["realized_pnl_usd"] == pytest.approx(expect)
    assert p["r_multiple"] == pytest.approx(p["realized_pnl_usd"] / 52.0)


def test_gap_through_the_stop_fills_at_the_worse_open(db: str) -> None:
    _open(db)
    _step(db, _bars((92, 93, 91, 92), start=FIRST_BAR + BAR))
    assert _one(db)["exit_px"] == pytest.approx(92 * (1 - 0.0020))


def test_stop_wins_when_a_bar_touches_both_stop_and_target(db: str) -> None:
    _open(db)
    _step(db, _bars((100, 120, 90, 110), start=FIRST_BAR + BAR))
    assert _one(db)["exit_reason"] == "stop_loss"


def test_target_needs_a_trade_through_and_earns_maker_fees(db: str) -> None:
    _open(db)
    _step(db, _bars((105, 110.0, 104, 109), start=FIRST_BAR + BAR))
    assert _one(db)["status"] == "open"
    _step(db, _bars((109, 110.5, 108, 110), start=FIRST_BAR + 2 * BAR))
    p = _one(db)
    assert p["exit_reason"] == "take_profit" and p["exit_px"] == 110.0
    assert p["exit_fee_usd"] == pytest.approx(1100 * 0.00015)


def test_bar_that_fills_the_order_and_then_hits_the_stop_is_a_loss_not_a_survivor(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 101, 94.0, 99)))
    assert _one(db)["exit_reason"] == "stop_loss"


def test_bar_that_fills_the_order_cannot_also_claim_the_target(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 112, 99.0, 111)))
    assert _one(db)["status"] == "open"


def test_clock_exit_uses_the_first_bar_after_the_deadline(db: str) -> None:
    _open(db, time_exit_ms=FIRST_BAR + 2 * BAR)
    _step(db, _bars((101, 102, 100, 101), (102, 103, 101, 102.5), start=FIRST_BAR + BAR))
    p = _one(db)
    assert p["exit_reason"] == "time_exit" and p["exit_px"] == pytest.approx(102 * (1 - 0.0020))
    assert p["closed_ms"] == FIRST_BAR + 2 * BAR


def test_liquidation_before_the_stop_loses_the_whole_margin(db: str) -> None:
    _open(db, liq_px=96.0)
    _step(db, _bars((100, 100, 90, 91), start=FIRST_BAR + BAR))
    p = _one(db)
    assert p["exit_reason"] == "liquidation"
    assert p["realized_pnl_usd"] == pytest.approx(-500.0 - p["entry_fee_usd"] + p["funding_usd"])


def test_short_position_mirrors_every_rule(db: str) -> None:
    pb.open_ticket(_ticket(side="short", stop_px=105.0, target_px=90.0, liq_px=148.0), now_ms=T0, db_path=db)
    _step(db, _bars((99, 100.0, 98, 99)))
    assert _one(db)["status"] == "working"
    _step(db, _bars((99, 100.1, 98, 99), start=FIRST_BAR + BAR))
    assert _one(db)["status"] == "open"
    _step(db, _bars((99, 106, 98, 104), start=FIRST_BAR + 2 * BAR))
    p = _one(db)
    assert p["exit_reason"] == "stop_loss" and p["exit_px"] == pytest.approx(105 * 1.0020)
    assert p["realized_pnl_usd"] < 0


def test_reprocessing_the_same_bars_changes_nothing(db: str) -> None:
    _open(db)
    bars = _bars((100, 101, 99, 100), start=FIRST_BAR + BAR)
    fund = [(FIRST_BAR + BAR + 1, 0.0001)]
    _step(db, bars, fund)
    before = _one(db)
    _step(db, bars, fund)
    after = _one(db)
    assert {k: v for k, v in after.items() if k != "last_mark_ms"} == {k: v for k, v in before.items() if k != "last_mark_ms"}


# ── Funding ───────────────────────────────────────────────────────────────

def test_hourly_funding_is_charged_once_per_print_on_current_notional(db: str) -> None:
    _open(db)
    opened = _one(db)["opened_ms"]
    fund = [(opened - 1, 0.5), (opened + 10, 0.0001), (opened + 20, -0.0002)]
    _step(db, _bars((100, 101, 99, 100.0), start=FIRST_BAR + BAR), fund)
    p = _one(db)
    assert p["funding_usd"] == pytest.approx(-(10 * 100.0 * 0.0001) + (10 * 100.0 * 0.0002))


def test_funding_after_the_exit_is_not_charged(db: str) -> None:
    _open(db)
    bars = _bars((100, 100, 94, 95), start=FIRST_BAR + BAR)
    _step(db, bars, [(FIRST_BAR + 3 * BAR, 0.01)], now=FIRST_BAR + 4 * BAR)
    assert _one(db)["funding_usd"] == 0.0


def test_short_receives_positive_funding(db: str) -> None:
    pb.open_ticket(_ticket(side="short", order_mode="taker", stop_px=105.0, target_px=None, liq_px=148.0,
                           rungs=(LadderRung(100.0, 10.0, 1000.0, 1.0),)), now_ms=T0, db_path=db)
    _step(db, _bars((100, 101, 99, 100)), [(FIRST_BAR + 10, 0.0001)])
    assert _one(db)["funding_usd"] == pytest.approx(10 * 100 * 0.0001)


# ── Carry ─────────────────────────────────────────────────────────────────

def test_carry_pnl_is_basis_change_plus_funding_less_costs(db: str) -> None:
    t = dataclasses.replace(_carry(), created_ms=T0, gates=(), hard_gates=(), stageable=True)
    pb.open_ticket(t, now_ms=T0, db_path=db)
    p = _one(db)
    assert p["status"] == "open" and p["kind"] == "carry"
    _step(db, _bars((2.0, 2.01, 1.99, 2.0)), [(FIRST_BAR + 10, 0.0001)], coin="PUMP")
    pb.close_position(int(p["id"]), px=2.10, spot_px=2.10, now_ms=FIRST_BAR + 2 * BAR, db_path=db)
    p = _one(db)
    perp, spot = -p["qty"] * (2.10 - p["entry_px"]), p["spot_qty"] * (2.10 - p["spot_entry_px"])
    funding = p["qty"] * 2.0 * 0.0001
    assert p["funding_usd"] == pytest.approx(funding)
    assert p["realized_pnl_usd"] == pytest.approx(perp + spot + funding - p["entry_fee_usd"] - p["exit_fee_usd"])
    assert abs(perp + spot) < 0.01 * p["qty"] * 2.0


def test_manual_carry_close_needs_both_leg_prices(db: str) -> None:
    t = dataclasses.replace(_carry(), created_ms=T0, gates=(), hard_gates=(), stageable=True)
    pid = pb.open_ticket(t, now_ms=T0, db_path=db)
    with pytest.raises(pb.PaperBookError, match="spot"):
        pb.close_position(pid, px=2.1, now_ms=T0 + BAR, db_path=db)


# ── Book state, post-mortem, tax export ───────────────────────────────────

def test_book_state_feeds_sizing_with_equity_heat_and_daily_pnl(db: str) -> None:
    _open(db)
    st = pb.book_state(PROFILE, marks={"AAA": 103.0}, now_ms=FIRST_BAR + 2 * BAR, db_path=db)
    fee = _one(db)["entry_fee_usd"]
    assert st.equity_usd == pytest.approx(10_000 + 30.0 - fee)
    assert st.open_risk_usd == pytest.approx(52.0)
    assert [(e.coin, e.side) for e in st.exposures] == [("AAA", "long")]
    later = pb.book_state(PROFILE, marks={"AAA": 98.0}, now_ms=FIRST_BAR + 3 * BAR, db_path=db)
    assert later.daily_pnl_usd == pytest.approx(-50.0)
    next_day = pb.book_state(PROFILE, marks={"AAA": 98.0}, now_ms=FIRST_BAR + 100 * BAR, db_path=db)
    assert next_day.daily_pnl_usd == pytest.approx(0.0)


def test_changing_the_profile_bankroll_is_not_daily_profit(db: str) -> None:
    _open(db)
    pb.book_state(PROFILE, marks={"AAA": 100.0}, now_ms=FIRST_BAR + BAR, db_path=db)
    st = pb.book_state(CryptoProfile(bankroll_usd=20_000.0), marks={"AAA": 100.0}, now_ms=FIRST_BAR + BAR, db_path=db)
    assert st.equity_usd > 19_000 and st.daily_pnl_usd == pytest.approx(0.0)


def test_working_orders_reserve_heat_before_they_fill(db: str) -> None:
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    st = pb.book_state(PROFILE, marks={}, now_ms=T0, db_path=db)
    assert st.open_risk_usd == pytest.approx(52.0) and len(st.exposures) == 1


def test_missing_mark_keeps_the_last_seen_price_and_says_so(db: str) -> None:
    _open(db)
    rows = pb.mark_positions({}, db_path=db)
    assert rows[0]["mark_stale"] is True and rows[0]["unrealized_pnl_usd"] == pytest.approx(5.0)  # last close 100.5


def test_post_mortem_tags_are_restricted_to_closed_trades_and_known_tags(db: str) -> None:
    _open(db)
    pid = int(_one(db)["id"])
    with pytest.raises(pb.PaperBookError, match="open"):
        pb.tag_position(pid, "good_process", "", db_path=db)
    pb.close_position(pid, px=104.0, now_ms=FIRST_BAR + 2 * BAR, db_path=db)
    with pytest.raises(pb.PaperBookError, match="tag"):
        pb.tag_position(pid, "vibes", "", db_path=db)
    pb.tag_position(pid, "exited_early", "cut before target", db_path=db)
    assert _one(db)["close_tag"] == "exited_early" and _one(db)["close_note"] == "cut before target"


def test_summary_reports_r_multiples_costs_and_fill_rate(db: str) -> None:
    _open(db)
    pb.close_position(int(_one(db)["id"]), px=104.0, now_ms=FIRST_BAR + 2 * BAR, db_path=db)
    s = pb.summarize(PROFILE, db_path=db)
    p = _one(db)
    assert s["closed_trades"] == 1 and s["win_rate"] == 1.0
    assert s["realized_pnl_usd"] == pytest.approx(p["realized_pnl_usd"])
    assert s["avg_r"] == pytest.approx(p["r_multiple"]) and s["fill_rate"] == 1.0
    assert s["fees_usd"] == pytest.approx(p["entry_fee_usd"] + p["exit_fee_usd"])
    assert s["by_playbook"][0]["playbook_id"] == p["playbook_id"]


def test_tax_export_has_one_row_per_closed_trade_with_funding_separated(db: str, tmp_path: Path) -> None:
    _open(db)
    pb.close_position(int(_one(db)["id"]), px=104.0, now_ms=FIRST_BAR + 2 * BAR, db_path=db)
    out = tmp_path / "tax.csv"
    assert pb.export_tax_csv(str(out), db_path=db) == 1
    rows = list(csv.DictReader(out.open(encoding="utf-8")))
    r = rows[0]
    assert r["asset"] == "AAA" and r["side"] == "long" and float(r["proceeds_usd"]) == pytest.approx(1040.0)
    assert float(r["cost_usd"]) == pytest.approx(1000.0)
    net = float(r["proceeds_usd"]) - float(r["cost_usd"]) - float(r["fees_usd"]) + float(r["funding_usd"])
    assert float(r["net_pnl_usd"]) == pytest.approx(net, abs=0.02)


# ── Shadow book: the unbiased forward sample ──────────────────────────────

def test_shadow_log_records_gated_signals_once_and_stays_out_of_the_desk_book(db: str) -> None:
    t = _ticket(gates=("STRATEGY_DEAD", "NEGATIVE_NET_EV"), hard_gates=(), stageable=False)
    assert pb.open_shadow(t, now_ms=T0, db_path=db) is not None
    assert pb.open_shadow(_ticket(), now_ms=T0 + HOUR, db_path=db) is None      # same playbook + coin still live
    assert pb.list_positions(db_path=db) == []
    assert pb.book_state(PROFILE, marks={}, now_ms=T0, db_path=db).open_risk_usd == 0.0
    assert pb.summarize(PROFILE, db_path=db)["orders_placed"] == 0
    assert len(pb.list_positions(db_path=db, book="shadow")) == 1


def test_shadow_progress_exposes_counts_but_no_returns(db: str) -> None:
    pb.open_shadow(_ticket(), now_ms=T0, db_path=db)
    _step(db, _bars((101, 101, 99, 100)))
    prog = pb.shadow_progress(db_path=db)
    assert prog["total"] == 1 and prog["open"] == 1
    flat = str(prog).lower()
    assert not any(word in flat for word in ("pnl", "return", "win", "r_multiple", "bps"))


def test_every_connection_is_released_so_windows_can_delete_the_file(db: str) -> None:
    _open(db)
    pb.summarize(PROFILE, db_path=db)
    for suffix in ("", "-wal", "-shm"):
        if os.path.exists(db + suffix):
            os.remove(db + suffix)
    assert not os.path.exists(db)


def test_orders_do_not_expire_while_their_candles_are_unavailable(db: str) -> None:
    """A failed candle download must not turn a possible fill into an UNFILLED cancellation."""
    pb.open_ticket(_ticket(), now_ms=T0, db_path=db)
    pb.process_book({}, {}, now_ms=T0 + 6 * HOUR, db_path=db)
    assert _one(db)["status"] == "working"
    _step(db, _bars((101, 101, 99.0, 100)), now=T0 + 6 * HOUR)
    assert _one(db)["status"] == "open"


def test_concurrent_processes_cannot_open_the_same_shadow_signal_twice(db: str) -> None:
    import threading

    results: List[Optional[int]] = []
    barrier = threading.Barrier(6)

    def go() -> None:
        t = _ticket()
        barrier.wait()
        results.append(pb.open_shadow(t, now_ms=T0, db_path=db))

    pb.list_positions(db_path=db)
    threads = [threading.Thread(target=go) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert sum(r is not None for r in results) == 1
    assert len(pb.list_positions(db_path=db, book="shadow")) == 1


def test_concurrent_passes_apply_each_bar_once(db: str) -> None:
    import threading

    pb.open_ticket(_ticket(rungs=(LadderRung(100.0, 5.0, 500.0, 0.5), LadderRung(99.0, 5.0, 495.0, 0.5))), now_ms=T0, db_path=db)
    bars = _bars((101, 101, 98.0, 99), (99, 100, 98.5, 99))
    errors: List[BaseException] = []

    def go() -> None:
        try:
            _step(db, bars, [(FIRST_BAR + 2 * BAR - 1, 0.0001)])
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=go) for _ in range(6)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    assert errors == []
    p = _one(db)
    assert p["qty"] == 10.0 and p["entry_px"] == pytest.approx(99.5)
