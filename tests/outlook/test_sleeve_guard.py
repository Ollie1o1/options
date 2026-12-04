"""Pre-committed stop rules for the core sleeve report a state only, from the tested rule's own accounting."""
from __future__ import annotations

import datetime as dt
from typing import Dict, List, Tuple

import numpy as np

from src.outlook import sleeve_guard as sg
from src.outlook.backtest import BENCH, DEFAULT_UNIVERSE

START = "2026-12-04"


def _market(crash: float = 0.0, *, gap_after: int | None = None) -> Tuple[List[str], Dict[str, np.ndarray]]:
    """Calm uptrend for 300 sessions before START, then 40 sessions after with an optional one-day crash on day 5."""
    days: List[str] = []
    d = dt.date(2025, 9, 1)
    while len(days) < 340:
        if d.weekday() < 5:
            days.append(d.isoformat())
        d += dt.timedelta(days=1)
    first_after = next(i for i, x in enumerate(days) if x >= START)
    days = days[: first_after + 40]
    n = len(days)
    rng = np.random.default_rng(3)
    cols: Dict[str, np.ndarray] = {}
    for k, tk in enumerate([BENCH, *DEFAULT_UNIVERSE]):
        r = 0.0008 + 0.0001 * (k % 4) + rng.normal(0.0, 0.002, n)       # low vol: the sleeve is fully invested
        r[first_after + 5] = -crash
        cols[tk] = 100.0 * np.cumprod(1.0 + r)
        if gap_after is not None and tk != BENCH:
            cols[tk][first_after + gap_after] = np.nan
    return days, cols


def test_a_calm_market_is_ok() -> None:
    days, cols = _market()
    out = sg.evaluate(days, cols, start=START)
    assert out["state"] == "OK" and out["as_of"] == days[-1]


def test_a_drop_past_the_worst_backtest_drawdown_is_review_and_past_half_again_is_pause() -> None:
    assert sg.evaluate(*_market(crash=0.20), start=START)["state"] == "REVIEW"
    assert sg.evaluate(*_market(crash=0.30), start=START)["state"] == "PAUSE"


def test_the_state_never_carries_a_return_or_drawdown() -> None:
    out = sg.evaluate(*_market(crash=0.30), start=START)
    assert set(out) == {"state", "as_of", "sessions", "rules"}
    assert not any(isinstance(v, float) for v in out.values())


def test_a_missing_price_ends_the_path_and_is_never_filled() -> None:
    days, cols = _market(crash=0.30, gap_after=3)          # the gap comes before the crash
    out = sg.evaluate(days, cols, start=START)
    assert out["state"] == "OK"
    first_after = next(i for i, x in enumerate(days) if x >= START)
    assert out["as_of"] == days[first_after + 2]


def test_before_the_start_there_is_nothing_to_judge() -> None:
    days, cols = _market()
    cut = next(i for i, x in enumerate(days) if x >= START)
    out = sg.evaluate(days[:cut], {k: v[:cut] for k, v in cols.items()}, start=START)
    assert out["state"] == "WAITING" and out["sessions"] == 0


def test_the_forward_replay_is_the_backtested_rule() -> None:
    """Started on the estimator's own grid, the guard's equity reproduces its period returns to 1e-12."""
    from scripts.backtest_vol_managed_outlook import STEP, TURNOVER_COST, _simulate_arms
    from tests.outlook.test_vm_rotation_parity import _market as parity_market

    assert (sg.STEP, sg.TURNOVER_COST) == (STEP, TURNOVER_COST)
    dates, cols = parity_market()
    expected = _simulate_arms(dates, cols, DEFAULT_UNIVERSE)["period_rets"]["VM_OUTLOOK_TOP3"].tolist()
    path = sg.forward_equity(dates, cols, 253)                  # signal at 252, the estimator's first rebalance
    ends = [252 + STEP * (i + 1) + 1 for i in range(len(expected) - 1)]   # every period but the open-ended last
    got = [path[end] / (path[prev] if prev else 1.0) - 1.0 for prev, end in zip([0, *ends[:-1]], ends)]
    np.testing.assert_allclose(got, expected[: len(got)], rtol=0, atol=1e-12)


def test_no_price_archive_is_unavailable_not_waiting(tmp_path) -> None:
    assert sg.evaluate_local(str(tmp_path / "absent.db"))["state"] == "UNAVAILABLE"
