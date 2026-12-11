"""Suggested plans: placement rules from what history measured about lines (pure, made-up lines)."""
from __future__ import annotations

import pytest

from src.crypto_desk import plan_suggest as ps
from src.crypto_desk.intraday_levels import Line


def L(px: float, kind: str, price: float = 100.0) -> Line:
    return Line(px, "above" if px > price else "below", kind, kind, 0)


def test_long_target_is_the_nearest_draw_line_in_range():
    lines = [L(101.0, "round"), L(103.0, "round"), L(105.0, "equal_1h"), L(97.0, "round")]
    out = ps.suggest(100.0, 4.0, lines)                  # stop 0.5 ATR = 98
    s = out["long"]
    assert s is not None
    assert s.stop == pytest.approx(98.0) and s.target == pytest.approx(103.0)   # 101 is only 0.5R
    assert s.reward_r == pytest.approx(1.5) and s.target_key == "line:round"


def test_stop_moves_a_quarter_atr_past_yesterdays_low():
    out = ps.suggest(100.0, 4.0, [L(98.5, "day_hl"), L(104.0, "equal_1h")])
    s = out["long"]
    assert s is not None
    assert s.stop == pytest.approx(97.5) and s.stop_moved_past == pytest.approx(98.5)
    assert s.stop_key == "line:day_hl"
    assert s.reward_r == pytest.approx(4.0 / 2.5)


def test_no_measured_target_in_range_gives_a_reason_not_a_plan():
    out = ps.suggest(100.0, 4.0, [L(100.5, "round"), L(103.0, "swing_1h"), L(140.0, "equal_1h")])
    assert out["long"] is None
    assert "1.5R" in out["reasons"]["long"]


def test_short_mirrors_long():
    out = ps.suggest(100.0, 4.0, [L(96.0, "round"), L(101.5, "day_hl")])
    s = out["short"]
    assert s is not None
    assert s.stop == pytest.approx(102.5) and s.stop_moved_past == pytest.approx(101.5)
    assert s.target == pytest.approx(96.0) and s.side == "short"


def test_only_lines_measured_to_draw_are_targets():
    out = ps.suggest(100.0, 4.0, [L(103.0, "swing_1h"), L(103.5, "day_hl"), L(104.0, "week_hl")])
    assert out["long"] is None


def test_bad_inputs_give_no_plans():
    assert ps.suggest(100.0, 0.0, [L(103.0, "round")])["long"] is None
    assert ps.suggest(float("nan"), 4.0, [L(103.0, "round")])["short"] is None
