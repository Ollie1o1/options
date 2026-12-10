"""Suggested plans: stop and target placement from what history measured about lines. Never picks the side.

Rules (docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md for the measured parts):

1. Stop 0.5 daily ATR from entry. *Rule of thumb, untested.*
2. Yesterday's high or low between the entry and the stop, within 0.25 ATR of the stop, pushes the stop 0.25 ATR past
   it. *Measured:* once touched, those lines broke by a quarter ATR more often than other prices.
3. Target at the nearest line of a kind measured to be reached more often (equal 1h highs/lows, round numbers) that
   gives 1.5R to 6R. *Measured:* those kinds were reached within 24 hours more often than other prices at the same
   distance. No such line: no plan for that side, with the reason.

The estimated liquidation clusters (also measured to draw) are not available live: they need Binance open-interest
history the desk does not stream. Both sides are suggested; neither has a measured edge as a trade. Pure.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence

from src.crypto_desk.intraday_levels import Line

STOP_ATR = 0.5
BREAK_ATR = 0.25
MIN_R, MAX_R = 1.5, 6.0
DRAW_KINDS = ("equal_1h", "round")
RULES = (
    "Stop 0.5 daily ATR from entry (rule of thumb, untested).",
    "If yesterday's high or low sits just inside the stop, the stop moves a quarter ATR past it: those lines break "
    "through more often once touched (2022-23 holdout).",
    "Target at the nearest equal 1-hour high/low or round number giving 1.5R to 6R: those were reached more often "
    "than other prices (2022-23 holdout).",
    "Both sides are shown. Neither is a forecast and neither has a measured edge as a trade; risk stays capped.",
)


@dataclass(frozen=True)
class Suggestion:
    side: str
    entry: float
    stop: float
    target: float
    reward_r: float
    target_kind: str
    target_label: str
    target_key: str
    stop_moved_past: Optional[float] = None
    stop_key: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _px(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:.4g}"


def _one(side: str, price: float, atr: float, lines: Sequence[Line]) -> Dict[str, Any]:
    sign = 1 if side == "long" else -1
    stop = price - sign * STOP_ATR * atr
    moved: Optional[float] = None
    for ln in lines:
        inside = (stop < ln.px < price) if sign > 0 else (price < ln.px < stop)
        if ln.kind == "day_hl" and inside and abs(ln.px - stop) < BREAK_ATR * atr:
            new = ln.px - sign * BREAK_ATR * atr
            if (new < stop) if sign > 0 else (new > stop):
                stop, moved = new, ln.px
    risk = abs(price - stop)
    best: Optional[Line] = None
    best_r = 0.0
    for ln in lines:
        if ln.kind not in DRAW_KINDS or sign * (ln.px - price) <= 0:
            continue
        r = abs(ln.px - price) / risk
        if MIN_R <= r <= MAX_R and (best is None or abs(ln.px - price) < abs(best.px - price)):
            best, best_r = ln, r
    if best is None:
        t_near = price + sign * MIN_R * risk
        t_far = price + sign * MAX_R * risk
        lo_t, hi_t = (t_near, t_far) if sign > 0 else (max(0.0, t_far), t_near)
        return {"suggestion": None,
                "reason": f"No equal 1h high/low or round number {'above' if sign > 0 else 'below'} the price gives "
                          f"{MIN_R:g}R to {MAX_R:g}R ({_px(lo_t)}–{_px(hi_t)}) with this stop ({_px(stop)})."}
    return {"suggestion": Suggestion(side, price, stop, best.px, best_r, best.kind, best.label, f"line:{best.kind}",
                                     moved, "line:day_hl" if moved is not None else None), "reason": None}


def suggest(price: float, atr: float, lines: Sequence[Line]) -> Dict[str, Any]:
    """Long and short placement suggestions (each None with a reason when no measured target fits)."""
    out: Dict[str, Any] = {"long": None, "short": None, "reasons": {}, "rules": list(RULES)}
    if not (math.isfinite(price) and price > 0 and math.isfinite(atr) and atr > 0):
        out["reasons"] = {"long": "No usable price or ATR.", "short": "No usable price or ATR."}
        return out
    for side in ("long", "short"):
        res = _one(side, price, atr, lines)
        out[side] = res["suggestion"]
        if res["reason"]:
            out["reasons"][side] = res["reason"]
    return out


def lines_used(lines: Sequence[Line]) -> List[Dict[str, Any]]:
    return [{"px": x.px, "kind": x.kind, "label": x.label} for x in lines if x.kind in DRAW_KINDS + ("day_hl",)]
