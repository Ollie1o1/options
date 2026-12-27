"""Walk-Away Limit-Order Ladder & Execution Plan builder (`src/structure/execution_plan.py`).

Computes exact limit prices so the trader never chases a negative-EV or
high-friction fill across Wealthsimple or IBKR.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple


def calibrated_limit_k(default: float = 0.35, min_fills: int = 10) -> float:
    """Return empirical realized concession `k` from `data/fills.db` when >= `min_fills`, else `default`."""
    try:
        from src.fill_experiment import DEFAULT_FILLS_DB, o1_fill_verdict
        from src.paths import repo_path

        v = o1_fill_verdict(db_path=repo_path(DEFAULT_FILLS_DB))
        if int(v.get("filled") or 0) >= min_fills and v.get("mean_k") is not None:
            return max(0.15, min(0.50, float(v["mean_k"])))
    except Exception:
        pass
    return float(default)


@dataclass(frozen=True)
class WalkAwayLadder:
    structure: str
    is_credit: bool
    p_mid: float
    p_step25: float
    p_walk: float
    p_cross: float
    half_spread: float
    step1_label: str
    step2_label: str
    abort_label: str
    never_chase_warning: bool


def cent_inside(limit: float, mid: float, *, is_credit: bool) -> float:
    """The last whole cent still inside `limit`: up for a credit, down for a debit, never past the middle.

    Plain rounding could print an abort price that breaks the cap it is named after ($4.132 became $4.13, k = 0.38).
    """
    if is_credit:
        cents = math.ceil(limit * 100.0 - 1e-6) / 100.0
        return round(min(cents, max(round(mid, 2), round(limit, 2))), 2)
    cents = math.floor(limit * 100.0 + 1e-6) / 100.0
    return round(max(cents, min(round(mid, 2), round(limit, 2))), 2)


def build_walk_away_ladder(
    *,
    structure: str,
    is_credit: bool,
    p_mid: float,
    p_cross: float,
    ev_view_gross_per_share: Optional[float] = None,
    exit_half_spread_per_share: float = 0.0,
    max_friction_to_credit: float = 0.25,
    max_concession_k: Optional[float] = None,
) -> WalkAwayLadder:
    """Compute exact 3-step limit ladder and HARD ABORT walk-away price.

    - For **debit** structures (`p_cross >= p_mid`):
      When `ev_view_gross_per_share` is supplied, caps debit at `ev_view_gross - exit_half_spread`.
      When `ev_view_gross_per_share` is `None` (no directional view / spread-cost-only mode),
      uses a pure spread-concession cap `p_mid + k * half` (default `k = calibrated_limit_k()`).
    - For **credit** structures (`p_cross <= p_mid`):
      Require round-trip concession <= `max_friction_to_credit` of credit received:
      `p_walk >= p_mid / (1 + f/2)`. When `max_concession_k` is provided (e.g. `0.35` for O1),
      also enforces `p_walk >= p_mid - max_concession_k * half` so tight SPY books never advise
      crossing 100% of the spread.
    """
    half = abs(float(p_cross) - float(p_mid))
    if not is_credit:
        # Debit: buyer wants lower price; stepping toward cross increases limit
        p_25 = float(p_mid) + 0.25 * half
        if ev_view_gross_per_share is None:
            k_cap = float(max_concession_k) if max_concession_k is not None else calibrated_limit_k()
            p_walk = cent_inside(min(float(p_cross), float(p_mid) + k_cap * half), float(p_mid), is_credit=False)
            warn = False
            step2_px = min(p_25, p_walk)
            abort_txt = f"HARD ABORT: Cancel if not filled by ${p_walk:.2f} (k<={k_cap:.2f} spread cap)"
        else:
            breakeven_debit = float(ev_view_gross_per_share) - float(exit_half_spread_per_share)
            p_walk = min(float(p_cross), max(0.01, breakeven_debit))
            warn = p_walk < float(p_mid)
            step2_px = min(p_25, p_walk) if not warn else p_walk
            abort_txt = f"HARD ABORT: Cancel if not filled by ${p_walk:.2f} (EV=0 walk-away)"
        return WalkAwayLadder(
            structure=structure,
            is_credit=False,
            p_mid=round(float(p_mid), 2),
            p_step25=round(step2_px, 2),
            p_walk=round(p_walk, 2),
            p_cross=round(float(p_cross), 2),
            half_spread=round(half, 3),
            step1_label=f"Step 1 (0-3m): Post BUY LIMIT @ ${p_mid:.2f} (mid, 0% conceded)",
            step2_label=(
                f"Step 2 (3-6m): Step to ${step2_px:.2f} (<=25% half-spread)"
                if not warn
                else f"Step 2: DO NOT STEP UP — breakeven limit ${p_walk:.2f} is below mid"
            ),
            abort_label=abort_txt,
            never_chase_warning=warn,
        )

    # Credit: seller wants higher credit; stepping toward cross decreases limit
    p_25 = max(float(p_cross), float(p_mid) - 0.25 * half)
    friction_floor = float(p_mid) / (1.0 + 0.5 * float(max_friction_to_credit))
    floors = [float(p_cross), friction_floor]
    k_note = f"<={max_friction_to_credit:.0%} friction ceiling"
    if max_concession_k is not None:
        k_floor = float(p_mid) - float(max_concession_k) * half
        floors.append(k_floor)
        k_note = f"k<={float(max_concession_k):.2f} & <={max_friction_to_credit:.0%} friction"
    p_walk = max(floors)
    warn = p_walk > float(p_mid) or p_cross <= 0
    if not warn:
        p_walk = cent_inside(p_walk, float(p_mid), is_credit=True)
    step2_px = max(p_25, p_walk)
    return WalkAwayLadder(
        structure=structure,
        is_credit=True,
        p_mid=round(float(p_mid), 2),
        p_step25=round(step2_px, 2),
        p_walk=round(p_walk, 2),
        p_cross=round(float(p_cross), 2),
        half_spread=round(half, 3),
        step1_label=f"Step 1 (0-3m): Post SELL LIMIT @ ${p_mid:.2f} credit (mid, 0% conceded)",
        step2_label=f"Step 2 (3-6m): Step to ${step2_px:.2f} credit (<=25% half-spread)",
        abort_label=f"HARD ABORT: Cancel if not filled at/above ${p_walk:.2f} ({k_note})",
        never_chase_warning=warn,
    )


def format_ladder_lines(ladder: WalkAwayLadder) -> Tuple[str, str, str]:
    return (ladder.step1_label, ladder.step2_label, ladder.abort_label)
