"""The registered levels estimator on made-up data (docs/PREREG_CRYPTO_LEVELS_20261208.md)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.crypto_desk import levels_study as ls
from src.crypto_desk import odds_model as om
from src.crypto_desk.idea_study import N_DAYS, Coin


def arr(*xs):
    return np.array(xs, dtype=float)


# ── touches and the weekly statistic ────────────────────────────────────────


def test_touch_outcome_above_and_rejection():
    hi, lo, cl = arr(101, 104, 106), arr(99, 100, 103), arr(100, 103.5, 105)
    assert ls.touch_outcome(hi, lo, cl, 103.8, True) == (1, 1)    # touched on day 2, closed back below
    assert ls.touch_outcome(hi, lo, cl, 105.0, True) == (1, 0)    # touched on day 3, closed above
    assert ls.touch_outcome(hi, lo, cl, 107.0, True) == (0, None)
    assert ls.touch_outcome(hi, lo, cl, 99.5, False) == (1, 1)    # day 1 low 99 <= 99.5, close 100 above it


def inst(week, level, above, p, touched, rej=None, tags=(), rel="none"):
    return ls.Inst(week, "X", level, above, p, touched, rej, tuple(tags), rel)


def test_weekly_diff_compares_levels_with_controls_in_the_same_cell():
    xs = [
        inst(1, True, True, 0.32, 1), inst(1, True, True, 0.35, 0),      # levels: excess +0.68, -0.35 -> mean 0.165
        inst(1, False, True, 0.31, 0), inst(1, False, True, 0.39, 1),    # controls: -0.31, +0.61 -> mean 0.15
        inst(1, True, False, 0.55, 1),                                   # no control in its cell: ignored
        inst(2, True, True, 0.12, 1), inst(2, False, True, 0.15, 0),     # week 2: 0.88 - (-0.15) = 1.03
    ]
    d = ls.weekly_diff(xs)
    assert d[1] == pytest.approx(0.165 - 0.15)
    assert d[2] == pytest.approx(1.03)
    only_tag = ls.weekly_diff(xs, keep=lambda x: "pwh" in x.tags)
    assert only_tag == {}


def test_weekly_diff_rejected_uses_touched_only():
    xs = [inst(1, True, True, 0.3, 1, 1), inst(1, True, True, 0.3, 0, None),
          inst(1, False, True, 0.3, 1, 0), inst(1, False, True, 0.3, 1, 0)]
    assert ls.weekly_diff(xs, measure="rejected") == {1: pytest.approx(1.0)}


def test_read_weekly_thresholds():
    w = {i: 0.05 + 0.01 * ((-1) ** i) for i in range(40)}
    r = ls.read_weekly(w, effect=0.03, labels=ls.H1_LABELS)
    assert r["reading"] == "DRAW" and r["t"] > 2.24
    r2 = ls.read_weekly({i: -v for i, v in w.items()}, effect=0.03, labels=ls.H1_LABELS)
    assert r2["reading"] == "REPEL"
    r3 = ls.read_weekly({i: 0.01 for i in range(40)} | {0: 0.02}, effect=0.03, labels=ls.H1_LABELS)
    assert r3["reading"] == "NO DIFFERENCE"


# ── the pullback order ──────────────────────────────────────────────────────


def bars(o, h, lo, c):
    return arr(*o), arr(*h), arr(*lo), arr(*c)


def test_long_fills_below_entry_then_hits_target():
    o, h, lo, c = bars([110, 109, 106, 108, 115], [111, 110, 107, 116, 121], [108, 108, 104, 107, 114],
                       [109, 109, 106, 115, 120])
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None
    assert (f.fill_i, f.fill_px, f.reason, f.exit_i, f.exit_px, f.exit_at) == (2, 105.0, "target", 4, 120.0, "intraday")


def test_limit_fills_at_a_gap_open_below_entry():
    o, h, lo, c = bars([110, 103, 104], [111, 104, 121], [108, 102, 103], [109, 103, 120])
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None and f.fill_px == 103.0 and f.reason == "target"


def test_fill_day_can_only_stop():
    o, h, lo, c = bars([110, 106], [111, 125], [108, 99], [109, 124])
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None and (f.reason, f.exit_i, f.exit_px) == ("stop", 1, 100.0)


def test_gap_through_stop_exits_at_open_and_stop_beats_target_in_a_bar():
    o, h, lo, c = bars([110, 106, 98], [111, 107, 99], [108, 104, 97], [109, 105, 98])
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None and (f.reason, f.exit_px, f.exit_at) == ("stop", 98.0, "open")
    o, h, lo, c = bars([110, 106, 106], [111, 107, 125], [108, 104, 99], [109, 105, 110])
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None and (f.reason, f.exit_px) == ("stop", 100.0)


def test_time_exit_after_seven_days_and_missing_day():
    n = 12
    o = np.full(n, 106.0); h = np.full(n, 107.0); lo = np.full(n, 104.5); c = np.full(n, 106.0)
    h[0], lo[0] = 111, 108
    f = ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f is not None and (f.fill_i, f.reason, f.exit_i, f.exit_at) == (1, "time", 8, "close")
    c2 = c.copy(); c2[4] = np.nan
    f2 = ls.simulate_order(o, h, lo, c2, 0, "long", entry=105.0, stop=100.0, target=120.0)
    assert f2 is not None and (f2.reason, f2.exit_i) == ("missing", 3)


def test_unfilled_order_expires_after_three_days():
    o, h, lo, c = bars([110] * 6, [111] * 6, [106] * 6, [109] * 6)
    assert ls.simulate_order(o, h, lo, c, 0, "long", entry=105.0, stop=100.0, target=120.0) is None


def test_short_mirror():
    o, h, lo, c = bars([90, 91, 94, 92, 85], [92, 92, 96, 93, 86], [89, 90, 93, 84, 79], [91, 91, 94, 85, 80])
    f = ls.simulate_order(o, h, lo, c, 0, "short", entry=95.0, stop=100.0, target=80.0)
    assert f is not None and (f.fill_i, f.fill_px, f.reason, f.exit_px) == (2, 95.0, "target", 80.0)


# ── R, costs and funding ────────────────────────────────────────────────────


def coin_flat(n_days=N_DAYS, px=100.0):
    c = Coin.empty()
    for a in (c.open_, c.high, c.low, c.close):
        a[:] = px
    c.high[:] = px * 1.01
    c.low[:] = px * 0.99
    c.qv[:] = 50_000_000.0
    return c


def test_trade_r_costs_and_funding_sign():
    c = coin_flat()
    t0 = 1300
    c.set_funding(np.array([ls._ms(t0 + 1) + 8 * 3_600_000, ls._ms(t0 + 1) + 16 * 3_600_000], dtype=np.int64),
                  np.array([0.0001, 0.0001]))
    p = ls.Panel("X", c)
    fill = ls.Fill(t0 + 1, 100.0, t0 + 1, 98.0, "stop", "intraday")
    tr = ls.trade_from_fill(p, fill, side="long", signal_i=t0, stop=98.0, target=110.0, confluence=False)
    assert tr.gross_bps == pytest.approx(-200.0)
    assert tr.cost_bps == pytest.approx(2 * 10.0 + 25.0)          # $50M volume: 10 bps a side, plus the stop
    assert tr.funding_bps == pytest.approx(-1.0)                   # only the 08:00 print is before 12:00
    assert tr.stop_bps == pytest.approx(200.0)
    assert tr.r == pytest.approx((-200 - 45 - 1) / 200)
    assert tr.r_2x == pytest.approx((-200 - 90 - 1) / 200)


def test_weekly_r_counts_empty_weeks():
    w = ls.weekly_r([])
    assert len(w) >= 47 and not w.any()


def test_verdicts():
    assert ls.h2_verdict(29, 1, 1, 5) == "INSUFFICIENT"
    assert ls.h2_verdict(30, 0.2, 0.1, 2.3) == "LEAD"
    assert ls.h2_verdict(30, 0.2, -0.1, 2.3) == "SPECULATIVE"
    assert ls.h2_verdict(30, -0.2, -0.3, -1) == "FAILED"


# ── wiring on a synthetic coin ──────────────────────────────────────────────


def trending_coin():
    """A steep steady rise with a 16-day rhythm, so the lean stays long and swings and legs keep forming."""
    c = Coin.empty()
    i = np.arange(N_DAYS)
    base = 50.0 * np.exp(0.01 * i) * (1.0 + 0.12 * np.sin(i * 2 * np.pi / 16.0))
    c.close[:] = base
    c.open_[:] = np.r_[base[0], base[:-1]]
    c.high[:] = np.maximum(c.open_, c.close) * 1.01
    c.low[:] = np.minimum(c.open_, c.close) * 0.99
    c.qv[:] = 30_000_000.0
    return c


def test_origin_instances_with_a_stub_model():
    p = ls.Panel("SYN", trending_coin())
    fit = om.GarchFit(0.1, 0.85, 0.0, 0.0004, 0.0004, np.array([-1.0, 1.0]), False, 1000)
    paths = om.simulate(fit, 7, n_paths=500, seed=1)
    got = ls.origin_instances(p, ls.FIRST_ORIGIN, forecast=lambda *a, **k: (fit, paths))
    assert got and any(x.is_level for x in got) and any(not x.is_level for x in got)
    assert all(0.0 <= x.p <= 1.0 for x in got)
    assert {x.lean_rel for x in got if x.is_level} <= {"with", "against"}


def test_run_h2_coin_one_order_per_leg_and_no_overlap():
    p = ls.Panel("SYN", trending_coin())
    trades = ls.run_h2_coin(p)
    assert trades
    assert all(t.side == "long" for t in trades)
    for a, b in zip(trades, trades[1:]):
        assert b.signal_i > a.exit_i
    assert all(math.isfinite(t.r) for t in trades)
