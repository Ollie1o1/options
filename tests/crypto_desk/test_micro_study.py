"""Offline tests for the registered microstructure study, against hand-computed cases."""
from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from src.cli.main import cli
from src.crypto_desk import micro_study as ms
from src.crypto_desk.scanners import BtcRegimeGate

D, H = ms.DAY_MS, ms.HOUR_MS
T0 = ms.FIRST_DECISION + 40 * D
CALM = BtcRegimeGate("neutral", "flat", "chop", 0.5, 0.0)
TREND = BtcRegimeGate("trend_expansion", "up", "bull", 0.9, 2.0)


def coin(px: float = 100.0, volume: float = 1e5, rate: float = 1.25e-5, *, start: int = T0 - 60 * D, days: int = 90,
         premium: float = 0.0, oi: Any = None, spread: float = 2.0) -> ms.Coin:
    raw = [{"open_time_ms": start + i * D, "open": px, "high": px + spread, "low": px - spread, "close": px, "volume": volume}
           for i in range(days)]
    rng = np.random.default_rng(0)
    funding = {t: (rate + float(rng.normal(0, 1e-9)), premium) for t in range(start, start + days * D + 1, H)}
    return ms.Coin(ms.frame(raw), funding, oi, 20)


def bar(c: ms.Coin, day: int, o: float, h: float, lo: float, cl: float) -> None:
    c.rows[day] = (o, h, lo, cl)


def oi_jump(at: int, frac: float) -> pd.Series:
    return pd.Series([100.0, 100.0 * (1 + frac)], index=pd.to_datetime([at - D, at], unit="ms", utc=True))


def crowded(sign: float = 1.0, frac: float = 0.12, spread: float = 2.0) -> ms.Coin:
    c = coin(oi=oi_jump(T0, frac), spread=spread)
    c.funding[T0] = (sign * 5e-5, 0.0)
    return c


# ── Data ──────────────────────────────────────────────────────────────────

def test_nothing_at_or_after_the_spent_date_is_loaded() -> None:
    raw = [{"open_time_ms": ms.END + k * D, "open": 1, "high": 1, "low": 1, "close": 1, "volume": v} for k, v in ((-1, 1), (0, 1), (-2, 0))]
    assert list(ms.frame(raw)["open_time_ms"]) == [ms.END - D]
    prints = [{"time_ms": ms.END + 40, "funding_rate": 1e-5, "premium": 0.0}, {"time_ms": ms.END + H, "funding_rate": 1e-5, "premium": 0.0},
              {"time_ms": ms.END - H - 30, "funding_rate": 2e-5, "premium": None}]
    assert ms.parse_funding(prints) == {ms.END: (1e-5, 0.0)}


def test_volume_screen_uses_the_fourteen_days_before_and_needs_them_all() -> None:
    c = coin()
    assert c.adv(T0) == pytest.approx(1e7)
    c.value[T0] = 1e12
    assert c.adv(T0) == pytest.approx(1e7)
    del c.value[T0 - 14 * D]
    assert c.adv(T0) is None and c.adv(T0 + D) is not None


# ── Squeeze ───────────────────────────────────────────────────────────────

def test_crowded_longs_give_a_short_with_the_live_stop_and_target() -> None:
    sig = ms.squeeze_signal(crowded(), T0, CALM)
    assert sig is not None
    side, stop, target, z = sig
    assert (side, stop, target) == ("short", pytest.approx(103.0), pytest.approx(94.0)) and z > 2   # ATR 4, high 102
    long = ms.squeeze_signal(crowded(-1.0), T0, CALM)
    assert long is not None and (long[0], long[1], long[2]) == ("long", pytest.approx(97.0), pytest.approx(106.0))


def test_squeeze_needs_every_condition() -> None:
    assert ms.squeeze_signal(crowded(), T0, TREND) is None
    assert ms.squeeze_signal(crowded(frac=0.09), T0, CALM) is None
    c = crowded()
    c.oi = None
    assert ms.squeeze_signal(c, T0, CALM) is None
    c = crowded()
    bar(c, T0 - D, 100.0, 107.0, 100.0, 100.0)                 # 1.75 ATR day
    assert ms.squeeze_signal(c, T0, CALM) is None
    c = crowded()
    for t in range(T0 - 3 * H, T0 + 1, H):
        c.funding.pop(t)
    assert ms.squeeze_signal(c, T0, CALM) is None


def test_squeeze_does_not_see_the_entry_day() -> None:
    a, b = crowded(), crowded()
    bar(b, T0, 100.0, 500.0, 1.0, 400.0)
    b.funding[T0 + H] = (0.5, 0.0)
    assert ms.squeeze_signal(a, T0, CALM) == ms.squeeze_signal(b, T0, CALM)


def trade(c: ms.Coin, side: str = "short") -> ms.Trade:
    return ms.squeeze_trade("X", c, T0, side, 103.0 if side == "short" else 97.0, 94.0 if side == "short" else 106.0, 1e7)


def test_stop_beats_target_in_one_bar_and_pays_taker() -> None:
    c = coin(spread=0.5)
    bar(c, T0, 100.0, 104.0, 90.0, 95.0)
    t = trade(c)
    assert t.reason == "stop" and t.gross == pytest.approx(-0.03) and t.exit == T0 + D
    assert t.cost_rest == pytest.approx(0.00015 + 0.00045 + 0.0020)


def test_gap_through_the_stop_fills_at_the_worse_open() -> None:
    c = coin(spread=0.5)
    bar(c, T0 + D, 110.0, 111.0, 109.0, 110.0)
    assert trade(c).gross == pytest.approx(-0.10)
    bar(c, T0 + D, 90.0, 91.0, 89.0, 90.0)
    assert trade(c, "long").gross == pytest.approx(-0.10)


def test_target_and_time_exits() -> None:
    c = coin(spread=0.5)
    bar(c, T0 + D, 100.0, 100.5, 93.0, 99.0)
    t = trade(c)
    assert (t.reason, t.exit, t.gross) == ("target", T0 + 2 * D, pytest.approx(0.06)) and t.cost_rest == pytest.approx(0.0003)
    t = trade(coin(spread=0.5))
    assert (t.reason, t.exit, t.gross) == ("time", T0 + 3 * D, pytest.approx(0.0))
    assert t.prints == 72 and t.funding == pytest.approx(72 * 1.25e-5, rel=1e-3) and t.cost_cross == pytest.approx(0.0009 + 0.0040)


def test_favourable_funding_on_a_stopped_day_is_halved_and_a_cost_is_not() -> None:
    c = coin(spread=0.5)
    bar(c, T0, 100.0, 104.0, 99.0, 100.0)
    assert trade(c).funding == pytest.approx(12 * 1.25e-5, rel=1e-3)
    bar(c, T0, 100.0, 100.5, 96.0, 100.0)
    assert trade(c, "long").funding == pytest.approx(-24 * 1.25e-5, rel=1e-3)


def test_a_coin_that_stops_trading_exits_at_its_last_close() -> None:
    c = coin(spread=0.5)
    bar(c, T0, 100.0, 100.5, 98.0, 99.0)
    del c.rows[T0 + D]
    t = trade(c)
    assert (t.reason, t.exit, t.gross) == ("no_bar", T0 + D, pytest.approx(0.01))


# ── Carry ─────────────────────────────────────────────────────────────────

RATE = 8e-5


def test_carry_triggers_on_breakeven_and_steady_funding_only() -> None:
    assert ms.carry_signal(coin(rate=RATE), T0) == pytest.approx(RATE, rel=1e-3)
    assert ms.carry_signal(coin(rate=3.0e-5), T0) is None      # 36.7 hours to repay 11 bps
    c = coin(rate=RATE)
    for k in range(3):
        c.funding[T0 - k * H] = (RATE * 0.7, 0.0)
    assert ms.carry_signal(c, T0) is None


def test_carry_earns_funding_less_the_hurdle_on_capital() -> None:
    t = ms.carry_trade("X", coin(rate=RATE), T0, 1e7)
    assert t.reason == "time" and t.exit == T0 + 21 * D and t.scale == pytest.approx(0.8)          # 4x
    assert t.funding == pytest.approx(21 * 24 * RATE, rel=1e-3) and t.gross == pytest.approx(0.0)
    assert t.cost_rest == pytest.approx(0.0011)
    assert t.net("rest") == pytest.approx((t.funding - 0.0011) * 0.8 - 0.045 * 21 / 365)
    assert t.net("rest2x") == pytest.approx(t.net("rest") - 0.0011 * 0.8)
    assert t.cost_cross == pytest.approx(0.0009 + 0.0014 + 0.0040 + 0.0030)


def test_carry_basis_is_the_change_in_premium() -> None:
    c = coin(rate=RATE)
    c.funding[T0] = (RATE, 0.004)
    c.funding[T0 + 21 * D] = (RATE, 0.001)
    t = ms.carry_trade("X", c, T0, 1e7)
    assert t.gross == pytest.approx(0.003) and sum(t.daily.values()) == pytest.approx((t.gross + t.funding) * 0.8 - t.hurdle)


def test_carry_leaves_when_funding_fades_or_price_runs() -> None:
    c = coin(rate=RATE)
    for t_ in range(T0 + 2 * D + H, T0 + 3 * D + 1, H):
        c.funding[t_] = (0.0, 0.0)
    t = ms.carry_trade("X", c, T0, 1e7)
    assert (t.reason, t.exit) == ("funding_faded", T0 + 3 * D)
    lev, dist = ms.carry_leverage(c, 100.0)
    assert lev == 4.0 and dist >= 0.20
    c = coin(rate=RATE)
    bar(c, T0 + D, 100.0, 100.0 * (1 + 0.8 * dist), 99.0, 110.0)
    t = ms.carry_trade("X", c, T0, 1e7)
    assert t.reason == "price_rise" and t.cost_rest == pytest.approx(0.0011 + 0.0003 + 0.0020)


@pytest.mark.parametrize("close, want", [(100.0, -0.25), (110.0, -0.15), (200.0, 0.0)])
def test_a_liquidated_short_loses_its_margin_and_is_never_a_win(close: float, want: float) -> None:
    c = coin(rate=RATE)
    bar(c, T0 + D, 100.0, 300.0, 99.0, close)
    t = ms.carry_trade("X", c, T0, 1e7)
    assert t.reason == "liquidation" and t.gross == pytest.approx(want) and t.net("rest") <= want * t.scale + 0.002


# ── Book and reading ──────────────────────────────────────────────────────

def test_one_position_a_coin_and_no_entry_that_cannot_finish_before_the_spent_date() -> None:
    c = coin(rate=RATE, start=ms.FIRST_DECISION - 60 * D, days=376)
    got = ms.run_rule(ms.PLAYBOOK_PERSISTENT_CARRY, {"X": c}, {})
    assert got[0].entry == ms.FIRST_DECISION and all(a.exit <= b.entry for a, b in zip(got, got[1:]))
    assert max(t.exit for t in got) <= ms.END and len(got) == (ms.END - ms.FIRST_DECISION) // (21 * D)


def test_the_strongest_ten_are_taken_and_illiquid_coins_are_not() -> None:
    coins = {f"C{i:02d}": coin(rate=RATE + i * 1e-6, start=ms.FIRST_DECISION - 60 * D, days=100) for i in range(12)}
    coins["THIN"] = coin(rate=9e-4, volume=4.9e4, start=ms.FIRST_DECISION - 60 * D, days=100)
    got = ms.run_rule(ms.PLAYBOOK_PERSISTENT_CARRY, coins, {})
    first = [t.coin for t in got if t.entry == ms.FIRST_DECISION]
    assert first == [f"C{i:02d}" for i in range(11, 1, -1)]


def _t(coin_: str, day: int, r: float, cross: float = 0.0) -> ms.Trade:
    t = ms.Trade(coin_, "short", ms.FIRST_DECISION + day * D, ms.FIRST_DECISION + (day + 1) * D, "time", gross=r, cost_cross=cross)
    t.daily[t.entry] = r
    return t


def test_weekly_returns_count_empty_weeks_and_costs_once() -> None:
    t = _t("A", 8, 0.05)
    t.cost_rest = 0.01
    wk, dd = ms.weekly([t], "rest")
    assert len(wk) == (ms.END - ms.FIRST_DECISION) // D // 7 and wk[1] == pytest.approx(0.004) and wk.sum() == pytest.approx(0.004)
    assert ms.weekly([t], "rest2x")[0][1] == pytest.approx(0.003) and dd == 0.0
    assert ms.weekly([_t("A", 0, 0.5), _t("A", 1, -0.5)], "rest")[1] == pytest.approx(0.05 / 1.05)


BASE: Dict[str, Any] = {"trades": 40, "n_eff": 30, "net_bps": {"rest": 10.0, "cross": 1.0, "rest2x": 5.0}, "promotion": "promote",
                        "net_bps_without_top_coin": 5.0, "max_drawdown": 0.1}


@pytest.mark.parametrize("over, want", [
    ({}, "LEAD"), ({"trades": 19}, "INSUFFICIENT"), ({"n_eff": 9}, "INSUFFICIENT"), ({"promotion": "reject"}, "SPECULATIVE"),
    ({"max_drawdown": 0.35}, "SPECULATIVE"), ({"net_bps_without_top_coin": -1.0}, "SPECULATIVE"),
    ({"net_bps_without_top_coin": None}, "SPECULATIVE"), ({"net_bps": {"rest": 10.0, "cross": 0.0, "rest2x": 5.0}}, "SPECULATIVE"),
    ({"net_bps": {"rest": 10.0, "cross": 1.0, "rest2x": -1.0}}, "SPECULATIVE"), ({"net_bps": {"rest": 0.0, "cross": 1.0, "rest2x": 1.0}}, "DEAD"),
])
def test_registered_reading(over: Dict[str, Any], want: str) -> None:
    assert ms.classify({**BASE, **over}) == want


def test_summary_deflates_for_every_trial_and_counts_independent_trades() -> None:
    rng = np.random.default_rng(3)
    ts: List[ms.Trade] = [_t(f"C{i % 4}", 2 * (i // 2), float(r)) for i, r in enumerate(rng.normal(0.01, 0.03, 100))]
    s = ms.summarize(ts)
    assert s["trades"] == 100 and s["n_eff"] == 50 and s["n_trials"] == 13 and s["dsr"] < s["dsr_undeflated"]
    assert s["net_bps"]["rest"] == pytest.approx(np.mean([t.gross for t in ts]) * 1e4) and s["coins"] == 4
    assert ms.summarize(ts[:2]) == {"trades": 2, "verdict": "INSUFFICIENT"}


def test_audit_prints_no_funding_or_price() -> None:
    c = coin(px=123.456, rate=RATE, start=ms.FIRST_DECISION - 30 * D, days=60)
    text = " ".join(ms.audit({"X": c}, c.bars))
    assert "123" not in text and "8e-05" not in text and "eligible coin-days" in text


def test_the_run_is_refused_once_a_result_exists(monkeypatch: pytest.MonkeyPatch, tmp_path: Any) -> None:
    import src.paths

    (tmp_path / "docs").mkdir()
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(src.paths, "repo_path", lambda p: str(tmp_path / p))
    (tmp_path / "reports" / "crypto_micro_x.json").write_text("{}")
    res = CliRunner().invoke(cli, ["crypto", "validate-micro", "--run"])
    assert res.exit_code == 1 and "already been made" in res.output


def test_evaluate_gates_each_day_on_earlier_closes_only() -> None:
    c = coin(start=ms.FIRST_DECISION - 250 * D, days=ms.END // D - ms.FIRST_DECISION // D + 250)
    a = ms.evaluate({}, c.bars)
    assert sum(a["regime_days"].values()) == (ms.END - ms.FIRST_DECISION) // D
    assert a["oi_compression_squeeze"]["verdict"] == a["persistent_carry"]["verdict"] == "INSUFFICIENT"
