"""Key highs and lows, sweeps, zones, draws and the pullback leg (docs/PREREG_CRYPTO_LEVELS_20261208.md)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from src.crypto_desk import levels as lv

MON = 19_695  # 2023-12-04, a Monday (days since 1970-01-01)


def bars_from(highs, lows, *, start=MON - 60, closes=None, opens=None):
    h = np.asarray(highs, dtype=float)
    lo = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float) if closes is not None else (h + lo) / 2.0
    o = np.asarray(opens, dtype=float) if opens is not None else c.copy()
    return lv.Bars(day=np.arange(start, start + len(h), dtype=np.int64), open=o, high=h, low=lo, close=c)


def flat(n, px=100.0, rng=1.0, start=MON - 60):
    return bars_from([px + rng] * n, [px - rng] * n, start=start)


def test_weekday_and_week_start():
    assert lv.weekday(MON) == 0
    assert lv.week_start(MON + 6) == MON
    assert lv.week_start(MON + 7) == MON + 7


def test_atr_is_mean_true_range_of_last_14():
    b = flat(30, rng=1.0)
    assert lv.atr(b) == pytest.approx(2.0)
    assert lv.atr(flat(10)) is None


def test_swing_high_needs_two_lower_before_and_not_higher_after():
    highs = [100, 101, 105, 103, 102, 101, 100, 100]
    lows = [h - 2 for h in highs]
    b = bars_from(highs, lows, start=MON - 8)
    sw = [x for x in lv.swing_levels(b, asof_day=MON) if x.kind == "swing_high"]
    assert [x.price for x in sw] == [105]
    assert not sw[0].swept


def test_equal_right_side_high_does_not_sweep_but_higher_does():
    highs = [100, 101, 105, 105, 102, 101, 100]
    b = bars_from(highs, [h - 2 for h in highs], start=MON - 7)
    sw = [x for x in lv.swing_levels(b, asof_day=MON) if x.kind == "swing_high"]
    assert [x.price for x in sw] == [105] and not sw[0].swept
    highs2 = [100, 101, 105, 103, 102, 101, 106]
    b2 = bars_from(highs2, [h - 2 for h in highs2], start=MON - 7)
    sw2 = [x for x in lv.swing_levels(b2, asof_day=MON) if x.kind == "swing_high" and x.price == 105]
    assert sw2 and sw2[0].swept


def test_live_range_can_sweep():
    highs = [100, 101, 105, 103, 102, 101, 100]
    b = bars_from(highs, [h - 2 for h in highs], start=MON - 7)
    sw = [x for x in lv.swing_levels(b, asof_day=MON, live_high=105.5) if x.price == 105]
    assert sw[0].swept


def test_swings_older_than_90_days_are_ignored():
    highs = [100, 101, 120, 103, 102] + [100] * 95
    b = bars_from(highs, [h - 2 for h in highs], start=MON - 100)
    assert not [x for x in lv.swing_levels(b, asof_day=MON) if x.price == 120]


def test_period_levels_previous_day_week_month():
    n = 40
    start = MON - n                       # bars through Sunday MON-1
    highs = [100.0 + i for i in range(n)]
    lows = [h - 5 for h in highs]
    b = bars_from(highs, lows, start=start)
    got = {x.kind: x for x in lv.period_levels(b, asof_day=MON)}
    assert got["pdh"].price == highs[-1] and got["pdl"].price == lows[-1]
    week = [i for i in range(n) if MON - 7 <= start + i < MON]
    assert got["pwh"].price == max(highs[i] for i in week)
    assert got["pwl"].price == min(lows[i] for i in week)
    # previous calendar month of 2023-12-04 is November 2023 (days 19662..19691)
    nov = [i for i in range(n) if 19_662 <= start + i <= 19_691]
    assert got["pmh"].price == max(highs[i] for i in nov)
    assert got["pmh"].swept           # December bars traded above November's high
    assert not got["pwh"].swept


def test_period_level_missing_when_no_bar():
    b = flat(30, start=MON - 40)      # last bar is MON-11
    kinds = {x.kind for x in lv.period_levels(b, asof_day=MON)}
    assert "pdh" not in kinds and "pwh" not in kinds


def test_zones_merge_within_tolerance_and_sit_at_far_member():
    levels = [
        lv.Level(110.0, "swing_high", "high", MON - 10, False),
        lv.Level(110.4, "pwh", "high", MON - 3, False),
        lv.Level(114.0, "swing_high", "high", MON - 20, False),
        lv.Level(90.0, "pdl", "low", MON - 1, False),
        lv.Level(95.0, "swing_low", "low", MON - 5, True),   # swept: not a zone
    ]
    zs = lv.zones(levels, price=100.0, atr=2.0)
    above = [z for z in zs if z.above]
    assert [z.price for z in above] == [110.4, 114.0]
    assert set(above[0].tags) == {"swing_high", "pwh"}
    assert above[0].dist_atr == pytest.approx(5.2)
    below = [z for z in zs if not z.above]
    assert [z.price for z in below] == [90.0]


def test_equal_highs_tagged_only_for_two_swings_within_tolerance():
    levels = [
        lv.Level(110.0, "swing_high", "high", MON - 30, False),
        lv.Level(110.3, "swing_high", "high", MON - 10, False),
        lv.Level(120.0, "swing_high", "high", MON - 40, False),
    ]
    zs = lv.zones(levels, price=100.0, atr=2.0)
    assert "equal_highs" in zs[0].tags and zs[0].price == 110.3 and zs[0].members == 2
    assert "equal_highs" not in zs[1].tags


def test_draws_keep_zones_between_quarter_and_six_atr():
    levels = [
        lv.Level(100.3, "pdh", "high", MON - 1, False),   # 0.15 ATR: too close
        lv.Level(105.0, "pwh", "high", MON - 3, False),   # 2.5 ATR
        lv.Level(120.0, "pmh", "high", MON - 30, False),  # 10 ATR: too far
    ]
    d = lv.draws(lv.zones(levels, price=100.0, atr=2.0))
    assert [z.price for z in d] == [105.0]


def test_control_grid_skips_points_near_zones():
    zs = lv.zones([lv.Level(102.0, "pwh", "high", MON - 3, False)], price=100.0, atr=2.0)
    pts = lv.control_grid(price=100.0, atr=2.0, zones_=zs)
    ups = sorted(p for p in pts if p > 100)
    assert 102.0 not in ups and len(ups) == 11
    assert len([p for p in pts if p < 100]) == 12


def leg_bars():
    # up-leg from 100 (low, day 5) to 130 (high, day 14); then a mild pullback
    highs = [104, 103, 102, 101, 101, 102, 106, 110, 114, 118, 121, 124, 127, 129, 130, 128, 127, 126, 126, 125]
    lows = [h - 3 for h in highs]
    lows[4] = 98.0
    return bars_from(highs, lows, start=MON - len(highs))


def test_long_leg_midpoint_stop_and_target():
    b = leg_bars()
    a = lv.atr(b) or 0.0
    lg = lv.find_leg(b, "long", atr_=a)
    assert lg is not None
    assert lg.extreme == 130 and lg.origin == 98.0
    assert lg.entry == pytest.approx(130 - 0.5 * 32)
    assert lg.stop == pytest.approx(98.0 - 0.25 * a)
    assert lg.target == 130
    assert lg.height_atr == pytest.approx(32 / a)


def test_leg_too_old_or_too_small_is_none():
    b = leg_bars()
    assert lv.find_leg(b, "long", atr_=(lv.atr(b) or 0.0), max_age_days=3) is None
    assert lv.find_leg(b, "long", atr_=20.0) is None          # 32 < 3 * 20


def test_short_leg_mirrors():
    b = leg_bars()
    mirrored = lv.Bars(day=b.day, open=200 - b.open, high=200 - b.low, low=200 - b.high, close=200 - b.close)
    lg = lv.find_leg(mirrored, "short", atr_=(lv.atr(mirrored) or 0.0))
    assert lg is not None and lg.extreme == 70 and lg.origin == 102.0
    assert lg.entry == pytest.approx(70 + 16)
    assert lg.stop > lg.origin


def test_pullback_state():
    b = leg_bars()
    a = lv.atr(b) or 0.0
    lg = lv.find_leg(b, "long", atr_=a)
    assert lg is not None
    assert lv.pullback_state(lg, price=125.0) == "waiting"
    assert lv.pullback_state(lg, price=110.0) == "in_zone"
    assert lv.pullback_state(lg, price=lg.stop - 1) == "broken"
    assert lv.pullback_state(lg, price=131.0) == "extended"


def test_bars_from_frame_drops_bad_rows():
    import pandas as pd

    df = pd.DataFrame({"open_time_ms": [MON * 86_400_000, (MON + 1) * 86_400_000, (MON + 2) * 86_400_000],
                       "open": [1, 1, 1], "high": [2, float("nan"), 2], "low": [0.5, 0.5, 0.5], "close": [1, 1, 0]})
    b = lv.Bars.from_frame(df)
    assert list(b.day) == [MON]
    assert math.isclose(b.high[0], 2.0)
