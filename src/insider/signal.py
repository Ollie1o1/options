"""Pure cluster-buy scoring over parsed Form 4 transactions."""
from __future__ import annotations

import statistics
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

NOTABLE_VALUE = 100_000.0     # single insider open-market buy worth flagging


def _parse_iso(raw: Any) -> Optional[datetime]:
    s = str(raw or "")[:10]
    if len(s) != 10:
        return None
    try:
        return datetime.strptime(s, "%Y-%m-%d")
    except ValueError:
        return None


def _routine_owner_months(
    prior_transactions: Optional[Sequence[Dict[str, Any]]],
    cutoff: datetime,
) -> Set[Tuple[str, int]]:
    """Cohen-Malloy-Pomorski routine filter: (owner, month) pairs bought in >=2 prior years."""
    if not prior_transactions:
        return set()
    years_by_key: Dict[Tuple[str, int], Set[int]] = {}
    for t in prior_transactions:
        if t.get("code") != "P":
            continue
        owner = str(t.get("owner") or "").strip()
        dt_tx = _parse_iso(t.get("date"))
        if not owner or dt_tx is None or dt_tx >= cutoff:
            continue
        years_by_key.setdefault((owner, dt_tx.month), set()).add(dt_tx.year)
    return {k for k, yrs in years_by_key.items() if len(yrs) >= 2}


def _role_of(tx: Dict[str, Any]) -> str:
    rt = str(tx.get("role_tier") or "").strip().upper()
    if rt:
        return rt
    if tx.get("is_officer"):
        return "OFFICER"
    if tx.get("is_director"):
        return "DIRECTOR"
    return "OTHER"


def cluster_score(
    transactions: List[Dict[str, Any]],
    today: Optional[str] = None,
    window_days: int = 90,
    *,
    prior_transactions: Optional[Sequence[Dict[str, Any]]] = None,
    dist_52w_high_pct: Optional[float] = None,
) -> Dict[str, Any]:
    """Score opportunistic open-market insider activity in the trailing window.

    Only non-10b5-1 open-market purchases (code P) score — sells are reported
    but carry no signal (Cohen-Malloy-Pomorski: routine sells are noise).
    Rule 10b5-1 scheduled buys and calendar-routine buyers are excluded from
    opportunistic counts and tracked explicitly for auditability.

    Labels:
      CLUSTER BUY   (>=2 distinct opportunistic buyers)   score >= 0.8
      NOTABLE BUY   (1 officer/director, >= $100k)        0.50–0.79
      EXERCISE HOLD (option exercise & hold, no P buys)   0.35
      WEAK BUY      (any other opportunistic purchase)    0.30
      NONE                                                0.00
    """
    today_dt = datetime.strptime(today, "%Y-%m-%d") if today else datetime.now()
    cutoff = today_dt - timedelta(days=window_days)
    routine_keys = _routine_owner_months(prior_transactions, cutoff)

    buys: List[Dict[str, Any]] = []
    exercise_holds: List[Dict[str, Any]] = []
    sell_value = 0.0
    n_10b5_1_excluded = 0
    n_routine_excluded = 0
    latest_tx: Optional[str] = None
    latest_filed: Optional[str] = None

    for t in transactions:
        tx_dt = _parse_iso(t.get("date"))
        if tx_dt is None or tx_dt < cutoff or tx_dt > today_dt:
            continue
        code = str(t.get("code") or "")
        tx_iso = tx_dt.strftime("%Y-%m-%d")
        filed_iso = str(t.get("filed_date") or "")[:10]
        if code == "P":
            if bool(t.get("is_10b5_1")):
                n_10b5_1_excluded += 1
                continue
            owner_key = (str(t.get("owner") or "").strip(), tx_dt.month)
            if owner_key in routine_keys:
                n_routine_excluded += 1
                continue
            buys.append(t)
            if latest_tx is None or tx_iso > latest_tx:
                latest_tx = tx_iso
            if filed_iso and (latest_filed is None or filed_iso > latest_filed):
                latest_filed = filed_iso
        elif code == "M_HOLD":
            if not bool(t.get("is_10b5_1")):
                exercise_holds.append(t)
                if latest_tx is None or tx_iso > latest_tx:
                    latest_tx = tx_iso
                if filed_iso and (latest_filed is None or filed_iso > latest_filed):
                    latest_filed = filed_iso
        elif code == "S":
            sell_value += float(t.get("value") or 0)

    buyers = {str(b["owner"]) for b in buys if b.get("owner")}
    hold_buyers = {str(h["owner"]) for h in exercise_holds if h.get("owner")}
    buy_value = sum(float(b.get("value") or 0) for b in buys)
    roles = sorted({_role_of(b) for b in buys})
    has_c_suite = "CEO_CFO" in roles
    stake_incs = [
        float(b["stake_increase_pct"])
        for b in buys
        if b.get("stake_increase_pct") is not None
    ]
    med_stake_inc: Optional[float] = (
        round(float(statistics.median(stake_incs)), 1) if stake_incs else None
    )

    if len(buyers) >= 2:
        role_bonus = 0.05 if has_c_suite else 0.0
        stake_bonus = 0.05 if (med_stake_inc is not None and med_stake_inc >= 10.0) else 0.0
        score = min(1.0, 0.8 + 0.05 * (len(buyers) - 2) + role_bonus + stake_bonus)
        label = "CLUSTER BUY"
        conviction_tier = "CLUSTER_OPP"
    elif len(buyers) == 1:
        b = buys[0]
        if (b.get("is_officer") or b.get("is_director")) and buy_value >= NOTABLE_VALUE:
            c_bonus = 0.05 if has_c_suite else 0.0
            score = min(0.79, 0.5 + 0.2 * min(buy_value / 1_000_000.0, 1.0) + c_bonus)
            label = "NOTABLE BUY"
            conviction_tier = (
                "NOTABLE_EXEC"
                if (has_c_suite and (med_stake_inc is None or med_stake_inc >= 5.0))
                else "NOTABLE_BUY"
            )
        else:
            score, label, conviction_tier = 0.3, "WEAK BUY", "WEAK"
    elif hold_buyers:
        score, label, conviction_tier = 0.35, "EXERCISE HOLD", "EXERCISE_HOLD"
    else:
        score, label, conviction_tier = 0.0, "NONE", "NONE"

    return {
        "n_buyers": len(buyers),
        "n_opportunistic_buyers": len(buyers),
        "n_buys": len(buys),
        "buy_value": buy_value,
        "sell_value": sell_value,
        "score": round(score, 4),
        "label": label,
        "conviction_tier": conviction_tier,
        "window_days": window_days,
        "has_c_suite": has_c_suite,
        "top_roles": roles,
        "median_stake_increase_pct": med_stake_inc,
        "n_10b5_1_excluded": n_10b5_1_excluded,
        "n_routine_excluded": n_routine_excluded,
        "exercise_hold_buyers": len(hold_buyers),
        "latest_tx_date": latest_tx,
        "latest_filed_date": latest_filed,
        "dist_52w_high_pct": round(float(dist_52w_high_pct), 1) if dist_52w_high_pct is not None else None,
    }
