"""Pre-committed stop rules for the core sleeve (`VM_OUTLOOK_TOP3`), per docs/CORE_SLEEVE_STOP_RULES.md.

The sleeve was VALIDATED for drawdown control: its worst drawdown in the 2006-2026 backtest was 17.33%
(docs/RESULT_VOL_MANAGED_OUTLOOK_20261124.md). This replays the tested rule forward from START with the
estimator's own accounting (signal at t, execution at the next close, 21-session rebalances, 3 bps turnover,
daily compounding at the target weights) and reports a state only:

    OK       within the backtest's worst drawdown
    REVIEW   deeper than the worst backtest drawdown: no new money until reviewed
    PAUSE    deeper than 1.5x it: the claim the sleeve was validated on is broken
    WAITING  no session after START yet
    UNAVAILABLE  the local price archive could not be read

It never prints a return or a drawdown. The sleeve's picks are graded in the Decision Hub pick log, which is locked
until 2027-06-01, so the only thing this may reveal early is that a pre-committed limit was crossed. A missing close
for a held name ends the path on the last fully priced session; nothing is filled.
"""
from __future__ import annotations

import argparse
import json
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from src.outlook.backtest import BENCH
from src.outlook.vm_rotation import UNIVERSE, align_closes, target_weights

START = "2026-12-04"          # first session after the rules were written (2026-12-03)
WORST_BACKTEST_DD = 0.1733    # 2006-2026 extended universe; the 2019-2026 aligned run was 0.1724
REVIEW_DD = WORST_BACKTEST_DD
PAUSE_DD = 1.5 * WORST_BACKTEST_DD
STEP = 21                     # scripts/backtest_vol_managed_outlook.py
TURNOVER_COST = 0.0003        # 3 bps one-way, as in the estimator
RULES = "docs/CORE_SLEEVE_STOP_RULES.md"


def forward_equity(dates: Sequence[str], cols: Dict[str, np.ndarray], first: int) -> Dict[int, float]:
    """Equity by session index from `first`, with the estimator's accounting; stops at the first unpriced day.

    The signal is the close before the first forward session; the sleeve is bought at the next close and held at
    the target weights, compounding daily, until the next signal STEP sessions later. Turnover pays 3 bps one-way.
    """
    n = len(dates)
    equity = 1.0
    path: Dict[int, float] = {}
    prev: Dict[str, float] = {}
    t = first - 1
    while t + 1 < n:
        tgt = target_weights(dates, cols, t, universe=UNIVERSE)
        w = dict(tgt.weights) if tgt is not None else {}
        turnover = sum(abs(w.get(k, 0.0) - prev.get(k, 0.0)) for k in set(w) | set(prev))
        equity *= 1.0 - turnover * TURNOVER_COST
        for d in range(t + 2, min(t + 1 + STEP, n - 1) + 1):
            moves = [(wt, cols[tk][d], cols[tk][d - 1]) for tk, wt in w.items()]
            if any(not (np.isfinite(a) and np.isfinite(b) and b > 0) for _, a, b in moves):
                return path
            equity *= 1.0 + sum(wt * (a / b - 1.0) for wt, a, b in moves)
            path[d] = equity
        prev = w
        t += STEP
    return path


def _max_drawdown(dates: Sequence[str], cols: Dict[str, np.ndarray], first: int) -> tuple[Optional[float], int]:
    """Worst peak-to-trough of the forward equity, and the last index it could be priced on."""
    path = forward_equity(dates, cols, first)
    if not path:
        return None, first - 1
    peak, worst = 1.0, 0.0
    for d in sorted(path):
        peak = max(peak, path[d])
        worst = max(worst, 1.0 - path[d] / peak)
    return worst, max(path)


def evaluate(dates: Sequence[str], cols: Dict[str, np.ndarray], *, start: str = START) -> Dict[str, Any]:
    """The pre-committed state for the sleeve, from SPY-aligned closes."""
    first = next((i for i, d in enumerate(dates) if d >= start), None)
    if first is None or first < 1:
        return {"state": "WAITING", "as_of": None, "sessions": 0, "rules": RULES}
    worst, last = _max_drawdown(dates, cols, first)
    if worst is None:
        return {"state": "WAITING", "as_of": None, "sessions": 0, "rules": RULES}
    state = "PAUSE" if worst > PAUSE_DD else "REVIEW" if worst > REVIEW_DD else "OK"
    return {"state": state, "as_of": str(dates[last]), "sessions": last - first + 1, "rules": RULES}


def evaluate_local(ohlcv_db: str = "data/equity_ohlcv.db") -> Dict[str, Any]:
    """`evaluate` on the local price archive."""
    from src.radar.scanners import load_local_ohlcv_safe

    # Only the benchmark and the sleeve's universe are read. BENCH first keeps the default SPY probe, so
    # the lookback window and every loaded bar match a full load (which took about 1.2 s).
    ohlcv = load_local_ohlcv_safe(ohlcv_db, symbols=[BENCH, *[tk for tk in UNIVERSE if tk != BENCH]])
    if BENCH not in ohlcv:          # no prices is not "nothing to judge yet"
        return {"state": "UNAVAILABLE", "as_of": None, "sessions": 0, "rules": RULES}
    dates, cols = align_closes(ohlcv, UNIVERSE)
    return evaluate(dates, cols)


def main(argv: Optional[List[str]] = None) -> int:
    """Print the sleeve's state as JSON: OK, REVIEW, PAUSE or WAITING. Never a return."""
    argparse.ArgumentParser(description=main.__doc__).parse_args(argv)
    print(json.dumps(evaluate_local()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
