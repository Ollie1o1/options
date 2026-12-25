"""The core sleeve's state and the one answer the desk leads with, shared by `/desk`, `/decide` and the CLI.

Both pages used to work the rebalance and the stop-rule state out separately, and disagreed. They now call
`core_sleeve_state`. State only: the sleeve's forward returns are a locked read (docs/CORE_SLEEVE_STOP_RULES.md).
"""
from __future__ import annotations

from typing import Any, Dict, List, Mapping, Optional, Sequence

# docs/RESULT_VOL_MANAGED_OUTLOOK_20261124.md, 2006-2026 window, monthly, after 3 bps a side. History, not a forecast.
HISTORY: Dict[str, Any] = {
    "window": "2006 to 2026", "sleeve_cagr": 0.0990, "spy_cagr": 0.1065, "sleeve_max_dd": -0.1733, "spy_max_dd": -0.5501,
    "source": "docs/RESULT_VOL_MANAGED_OUTLOOK_20261124.md",
}
GUARD_BAD = ("REVIEW", "PAUSE")


def build_rebalance(
    core_allocation: Sequence[Dict[str, Any]], prof: Any, *, spot_lookup: Optional[Dict[str, float]] = None,
    sleeve_guard: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """The rebalance plan for this profile plus whether it is due, or {} when there is no allocation to compare with."""
    from src.equity_playbooks.rebalance import compute_tfsa_rebalance
    from src.profile import rebalance_due_status

    if not core_allocation:
        return {}
    plan = compute_tfsa_rebalance(
        core_allocation,
        account_usd=prof.tfsa_usd,
        current_shares=prof.core_holdings,
        spot_lookup=spot_lookup,
        fractional=prof.fractional_shares,
        drift_threshold_pct=prof.drift_threshold_pct,
        ws_usd_account=prof.ws_usd_account,
        ws_usd_monthly_fee_usd=prof.ws_usd_monthly_fee_usd,
        account_type=prof.account_type,
    )
    due, due_msg = rebalance_due_status(
        prof, max_drift_pct=plan.max_drift_pct, rebalance_recommended=plan.rebalance_recommended,
    )
    return {**plan.to_dict(), "due": due, "due_message": due_msg, "cash_etf": prof.cash_etf,
            "sleeve_guard": dict(sleeve_guard or {})}


def core_sleeve_state(prof: Any = None, *, ohlcv_db: str = "data/equity_ohlcv.db") -> Dict[str, Any]:
    """The same rebalance and guard the desk shows, from the cached board and local prices. {} when neither exists."""
    from src.outlook.sleeve_guard import evaluate_local
    from src.profile import load_profile
    from src.radar.engine import load_cached_radar
    from src.radar.scanners import load_local_ohlcv_safe

    prof = prof if prof is not None else load_profile()
    guard: Dict[str, Any] = {}
    try:
        guard = dict(evaluate_local(ohlcv_db))
    except Exception:
        pass
    snap = load_cached_radar()
    if snap is None or not snap.core_allocation:
        return {"sleeve_guard": guard} if guard else {}
    held = sorted(set(prof.core_holdings) | {str(r.get("ticker") or "").upper() for r in snap.core_allocation} - {"CASH", ""})
    spots: Dict[str, float] = {}
    try:
        bars = load_local_ohlcv_safe(ohlcv_db, symbols=["SPY", *[s for s in held if s != "SPY"]])
        spots = {sym: float(cs[-1]) for sym, (_d, cs, _v) in bars.items() if len(cs) > 0}
    except Exception:
        pass
    return build_rebalance(snap.core_allocation, prof, spot_lookup=spots, sleeve_guard=guard)


def _money(x: float) -> str:
    return f"${x:,.0f}"


def _orders(rebalance: Mapping[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for o in rebalance.get("orders") or []:
        if o.get("action") in ("BUY", "SELL"):
            out.append({"action": o["action"], "ticker": o["ticker"], "shares": abs(float(o.get("delta_shares") or 0.0)),
                        "usd": abs(float(o.get("delta_usd") or 0.0)), "price": o.get("spot")})
    return out


def build_today_answer(
    rebalance: Optional[Mapping[str, Any]], sleeve_guard: Optional[Mapping[str, Any]], prof: Any,
) -> Dict[str, Any]:
    """One answer for today: what to do with the core sleeve, why, what it costs a year, and what history shows."""
    reb = dict(rebalance or {})
    guard = str((sleeve_guard or reb.get("sleeve_guard") or {}).get("state") or "").upper()
    orders = _orders(reb)
    account = float(reb.get("account_usd") or getattr(prof, "tfsa_usd", 0.0) or 0.0)
    cash_etf = str(reb.get("cash_etf") or getattr(prof, "cash_etf", "SGOV"))
    cash = next((float(o.get("target_usd") or 0.0) for o in reb.get("orders") or [] if o.get("action") == "RESERVE"), 0.0)

    if not reb.get("orders"):
        state, action = "UNAVAILABLE", "No answer today: the core sleeve's target could not be worked out."
        why = "The price board has not loaded. Press Update prices, then look again."
    elif reb.get("prices_stale"):
        state, action = "STALE", "Update prices before you trade."
        why = f"The latest prices are from {reb.get('prices_as_of')}, too old to size orders from."
    elif guard in GUARD_BAD:
        state, action = guard, f"Hold. The sleeve's stop rule says {guard.lower()}."
        why = "Do not add money until the review in docs/CORE_SLEEVE_STOP_RULES.md is done."
    elif not reb.get("due"):
        state, action = "HOLD", "Nothing to trade today. Hold the core sleeve."
        why = str(reb.get("due_message") or "Your holdings are close to target.")
    elif not getattr(prof, "core_holdings", None):
        state = "START"
        action = f"Start the core sleeve: {len(orders)} ETF orders, about {_money(sum(o['usd'] for o in orders))}."
        why = ("No holdings are recorded, so the whole target shows as a buy. If you already hold these, enter your shares "
               "in Profile first.")
    else:
        state = "REBALANCE"
        action = f"Rebalance the core sleeve: {len(orders)} order{'s' if len(orders) != 1 else ''}, about {_money(sum(o['usd'] for o in orders))}."
        why = str(reb.get("due_message") or "Your holdings have drifted from target.")

    if state not in ("START", "REBALANCE"):
        orders = []          # nothing to act on: no page may list buys sized from old prices or against the stop rule
    fx = reb.get("fx_economics") or {}
    fee = fx.get("active_annual_cost_usd")
    from src.tfsa_tax import SLEEVE_ANNUAL_TURNOVER

    spread = account * SLEEVE_ANNUAL_TURNOVER * 0.0006          # the 6 bps a side `compute_tfsa_rebalance` charges
    cost: Optional[Dict[str, Any]] = None
    if fee is not None and account > 0:
        total = float(fee) + spread
        cost = {
            "usd_year": round(total, 2), "pct_year": round(total / account * 100.0, 2),
            "text": (f"About {_money(total)} a year on {_money(account)} ({total / account * 100.0:.1f}%): "
                     f"{_money(float(fee))} {'USD account fee' if fx.get('ws_usd_account') else 'currency conversion'}, "
                     f"{_money(spread)} trading spreads."
                     + (" The fee is billed in Canadian dollars and counted here at face value, so the true cost is a little lower."
                        if fx.get("ws_usd_account") and float(fee) > 0 else "")),
        }
    h = HISTORY
    fee_pct = float(fee) / account * 100.0 if (fee and account > 0) else 0.0
    return {
        "state": state, "action": action, "why": why, "orders": orders,
        "cash_text": f"Keep about {_money(cash)} in {cash_etf}." if (cash >= 1.0 and orders and state in ("START", "REBALANCE")) else "",
        "cost": cost, "guard": guard or "NOT CHECKED", "account_usd": account, "prices_as_of": reb.get("prices_as_of"),
        "history": {
            **h,
            "text": (f"{h['window']}: the sleeve returned {h['sleeve_cagr'] * 100:.1f}% a year against SPY's "
                     f"{h['spy_cagr'] * 100:.1f}%, and its worst drop was {abs(h['sleeve_max_dd']) * 100:.0f}% against "
                     f"{abs(h['spy_max_dd']) * 100:.0f}%. You give up some return for a much smaller loss."
                     + (f" Your account costs above would take about {fee_pct:.1f} points a year more off the sleeve."
                        if fee_pct >= 0.1 else "")),
        },
        "evidence": "VALIDATED",
    }


def o1_status(prof: Any, max_risk_usd: Optional[float]) -> Dict[str, Any]:
    """Why O1 stays on paper for this account: the risk cap and the account type, checked against one contract."""
    blocks: List[str] = []
    cap = float(getattr(prof, "risk_budget_usd", 0.0) or 0.0)
    if max_risk_usd is not None and cap < float(max_risk_usd):
        blocks.append(f"one contract risks about {_money(float(max_risk_usd))} and your cap per trade is {_money(cap)}")
    if float(getattr(prof, "taxable_usd", 0.0) or 0.0) <= 0.0:
        blocks.append("option spreads are not allowed in a TFSA and no taxable account is set")
    if max_risk_usd is None:
        blocks.append("there is no current quote to size one contract from")
    return {"paper_only": bool(blocks), "blocks": blocks,
            "text": f"Paper only: {'; '.join(blocks)}." if blocks else
            "Your cap and account allow one contract. It is still a lead, not a proven rule."}


__all__ = ["HISTORY", "build_rebalance", "build_today_answer", "core_sleeve_state", "o1_status"]
