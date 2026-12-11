"""Point-in-time intraday lines from 15-minute bars (pure, made-up bars)."""
from __future__ import annotations

import datetime as dt
from typing import List, Tuple

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import intraday_levels as il

BAR = 900_000
HOUR = 3_600_000
DAY = 86_400_000
MON = int(dt.datetime(2021, 3, 1, tzinfo=dt.timezone.utc).timestamp() * 1000)     # a Monday


def bars(start_ms: int, hl: List[Tuple[float, float]]) -> pd.DataFrame:
    """15-minute bars from (high, low) pairs; open/close at the midpoint."""
    hi = np.array([h for h, _ in hl], dtype=float)
    lo = np.array([low for _, low in hl], dtype=float)
    mid = (hi + lo) / 2
    return pd.DataFrame({"open_time_ms": start_ms + np.arange(len(hl), dtype=np.int64) * BAR, "open": mid,
                         "high": hi, "low": lo, "close": mid})


def flat(n: int, hi: float = 100.5, lo: float = 99.5) -> List[Tuple[float, float]]:
    return [(hi, lo)] * n


def kinds(lines, kind):
    return sorted(round(x.px, 4) for x in lines if x.kind == kind)


def test_prev_day_high_and_low_unswept_only():
    day1 = flat(96)
    day1[40] = (101.0, 99.5)
    day1[60] = (100.5, 99.0)
    day2 = flat(20)
    day2[10] = (101.2, 99.6)                           # takes out yesterday's high
    k = bars(MON, day1 + day2)
    lines = il.intraday_lines(k, asof_ms=MON + DAY + 20 * BAR, daily_atr=2.0)
    assert kinds(lines, "day_hl") == [99.0]
    low = next(x for x in lines if x.kind == "day_hl")
    assert low.side == "below"


def test_prev_day_needs_a_complete_day():
    day1 = flat(95)                                     # one bar missing
    k = bars(MON, day1 + flat(1))
    k = k[k["open_time_ms"] != MON + 50 * BAR]
    k = pd.concat([k, bars(MON + DAY, flat(8))], ignore_index=True)
    lines = il.intraday_lines(k, asof_ms=MON + DAY + 8 * BAR, daily_atr=2.0)
    assert kinds(lines, "day_hl") == []


def test_week_high_low_from_previous_monday_week():
    week = flat(7 * 96)
    week[100] = (103.0, 99.5)
    week[500] = (100.5, 97.0)
    k = bars(MON, week + flat(8))
    lines = il.intraday_lines(k, asof_ms=MON + 7 * DAY + 8 * BAR, daily_atr=2.0)
    assert kinds(lines, "week_hl") == [97.0, 103.0]


def test_swing_high_appears_only_once_confirmed():
    hl = flat(4 * 24 * 3)                               # three days of flat hours
    peak_hour = 60
    for j in range(4):
        hl[peak_hour * 4 + j] = (102.0, 99.5)
    k = bars(MON, hl)
    before = il.intraday_lines(k, asof_ms=MON + (peak_hour + 2) * HOUR, daily_atr=2.0)    # hour +1 done, +2 not
    after = il.intraday_lines(k, asof_ms=MON + (peak_hour + 3) * HOUR, daily_atr=2.0)
    assert 102.0 not in kinds(before, "swing_1h")
    assert 102.0 in kinds(after, "swing_1h")


def test_bars_after_asof_are_ignored():
    hl = flat(4 * 24 * 3)
    for j in range(4):
        hl[60 * 4 + j] = (102.0, 99.5)
    k = bars(MON, hl)
    asof = MON + 63 * HOUR
    a = il.intraday_lines(k, asof_ms=asof, daily_atr=2.0)
    b = il.intraday_lines(k[k["open_time_ms"] + BAR <= asof], asof_ms=asof, daily_atr=2.0)
    assert [(x.kind, x.px) for x in a] == [(x.kind, x.px) for x in b]


def test_equal_highs_merge_into_one_line_at_the_highest():
    hl = flat(4 * 24 * 3)
    for hour, top in ((30, 102.1), (50, 102.0)):          # the later peak must not take out the earlier
        for j in range(4):
            hl[hour * 4 + j] = (top, 99.5)
    k = bars(MON, hl)
    lines = il.intraday_lines(k, asof_ms=MON + 70 * HOUR, daily_atr=2.0)      # tolerance 0.2
    assert kinds(lines, "equal_1h") == [102.1]
    assert 102.0 not in kinds(lines, "swing_1h") and 102.1 not in kinds(lines, "swing_1h")


@pytest.mark.parametrize("price,step", [(97_000.0, 1000.0), (3_500.0, 100.0), (150.0, 10.0), (0.6, 0.01),
                                        (0.15, 0.01)])
def test_round_step_scales_with_price(price: float, step: float):
    assert il.round_step(price) == pytest.approx(step)


def test_round_lines_nearest_above_and_below():
    k = bars(MON, flat(8, hi=97_400.0, lo=97_300.0))
    lines = il.intraday_lines(k, asof_ms=MON + 8 * BAR, daily_atr=2000.0)
    assert kinds(lines, "round") == [97_000.0, 98_000.0]


def test_est_liq_clusters_become_lines():
    k = bars(MON, flat(8))
    cl = [{"px": 96.5, "side": "long_liq", "usd": 1e6, "share": 0.2}]
    lines = il.intraday_lines(k, asof_ms=MON + 8 * BAR, daily_atr=2.0, est_clusters=cl)
    est = [x for x in lines if x.kind == "est_liq"]
    assert len(est) == 1 and est[0].px == 96.5 and est[0].side == "below"
