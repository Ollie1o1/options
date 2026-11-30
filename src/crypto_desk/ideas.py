"""The plain answer: which longs and shorts are clear to paper trade, and why everything else is not.

Ranking is tier first, then expected value per dollar risked. Expected value in dollars would let a bigger
position outrank a better one.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

_TIER_RANK: Dict[str, int] = {"VALIDATED": 3, "LEAD": 2, "SPECULATIVE": 1, "DEAD": 0}


def _evidence(row: Mapping[str, Any]) -> str:
    tier = str(row.get("tier") or "")
    if tier == "DEAD":
        return "failed its test"
    if not row.get("tested"):
        return "untested"
    return {"VALIDATED": "validated", "LEAD": "lead, paper only"}.get(tier, "tested, not proven")


def _why(gates: Sequence[Mapping[str, Any]]) -> str:
    """The most decisive reason: a hard limit, then a failed strategy, then whatever else blocked it."""
    ordered = sorted(gates, key=lambda g: (not g.get("hard"), g.get("code") != "STRATEGY_DEAD"))
    return str(ordered[0]["text"]) if ordered else "Not clear to trade."


def decide(signals: Sequence[Mapping[str, Any]], *, order_mode: str = "maker_alo") -> Dict[str, Any]:
    """Split signals into ranked longs, ranked shorts and everything blocked."""
    key = "taker_ev_usd" if order_mode == "taker" else "maker_ev_usd"
    rows: List[Dict[str, Any]] = []
    for s in signals:
        risk, ev = float(s.get("risk_usd") or 0.0), s.get(key)
        per_risk: Optional[float] = float(ev) / risk if ev is not None and math.isfinite(ev) and risk > 0.0 else None
        rows.append({**s, "ev_per_risk": per_risk, "evidence": _evidence(s), "why": _why(s.get("gates") or [])})
    rows.sort(key=lambda r: (
        -_TIER_RANK.get(str(r["tier"]), 0), r["ev_per_risk"] is None, -(r["ev_per_risk"] or 0.0), str(r["coin"]),
    ))
    longs = [r for r in rows if r["actionable"] and r["side"] == "long"]
    shorts = [r for r in rows if r["actionable"] and r["side"] == "short"]
    blocked = [r for r in rows if not r["actionable"]]
    if longs or shorts:
        n_l, n_s = len(longs), len(shorts)
        headline = (f"{n_l} long{'' if n_l == 1 else 's'} and {n_s} short{'' if n_s == 1 else 's'} are clear to paper trade.")
    elif rows:
        headline = f"No trade: 0 of {len(rows)} candidates are clear."
    else:
        headline = "No trade: no playbook has a signal in this scan."
    return {"headline": headline, "longs": longs, "shorts": shorts, "no_trade": blocked, "order_mode": order_mode}


__all__ = ["decide"]
