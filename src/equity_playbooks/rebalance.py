"""TFSA Core Portfolio Rebalance Calculator for VALIDATED Playbook `VM_OUTLOOK_TOP3`.

Turns the target weights from `scan_vol_managed_outlook` (top-3 Outlook ETFs scaled by
`clip(0.14 / sigma_20, 0.25, 1.00)` + remainder in CASH/T-bills) into exact share
counts, BUY/SELL/HOLD delta orders, and drift checks so the user can execute their
monthly TFSA rebalance in 60 seconds with zero spreadsheet work.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence


@dataclass(frozen=True)
class RebalanceOrder:
    ticker: str
    action: str  # "BUY" | "SELL" | "HOLD" | "RESERVE"
    target_weight_pct: float
    current_weight_pct: float
    drift_pct: float
    spot: float
    current_shares: float
    target_shares: float
    delta_shares: float
    delta_usd: float
    target_usd: float


def _sessions_behind(as_of: Optional[str]) -> Optional[int]:
    """How many finished New York sessions are newer than `as_of`."""
    from src.breakout.refresh import completed_session
    from src.exchange_calendar import sessions

    try:
        newest = completed_session()
        if not as_of or newest is None:
            return None
        return len([d for d in sessions("SPY", as_of[:10], newest) if d > as_of[:10]]) if as_of[:10] < newest else 0
    except ValueError:
        return None


@dataclass(frozen=True)
class RebalancePlan:
    account_usd: float
    vol_scale: float
    spy_rv20: Optional[float]
    max_drift_pct: float
    rebalance_recommended: bool
    drift_threshold_pct: float
    fractional_shares: bool
    estimated_cash_after_usd: float
    # RV20 of the selected basket — the number that actually sets vol_scale
    # (clip(0.14 / basket_rv20, 0.25, 1.00)). spy_rv20 is shown for context only.
    basket_rv20: Optional[float] = None
    prices_as_of: Optional[str] = None
    prices_stale_days: Optional[int] = None
    buy_only_mode: bool = False
    new_cash_usd: float = 0.0
    turnover_usd: float = 0.0
    est_spread_cost_usd: float = 0.0
    fx_economics: Dict[str, Any] = field(default_factory=dict)
    ex_div_warnings: List[Dict[str, Any]] = field(default_factory=list)
    orders: List[RebalanceOrder] = field(default_factory=list)

    # Finished New York sessions the prices are missing; None when the calendar cannot say.
    prices_sessions_behind: Optional[int] = None

    @property
    def prices_stale(self) -> bool:
        """Two or more finished sessions missing. One is normal on the evening before the refresh has run."""
        if self.prices_sessions_behind is not None:
            return self.prices_sessions_behind >= 2
        return bool(self.prices_stale_days is not None and self.prices_stale_days > 4)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "account_usd": self.account_usd,
            "vol_scale": self.vol_scale,
            "spy_rv20": self.spy_rv20,
            "basket_rv20": self.basket_rv20,
            "prices_as_of": self.prices_as_of,
            "prices_stale": self.prices_stale,
            "prices_stale_days": self.prices_stale_days,
            "prices_sessions_behind": self.prices_sessions_behind,
            "buy_only_mode": self.buy_only_mode,
            "new_cash_usd": self.new_cash_usd,
            "turnover_usd": self.turnover_usd,
            "est_spread_cost_usd": self.est_spread_cost_usd,
            "fx_economics": dict(self.fx_economics),
            "ex_div_warnings": list(self.ex_div_warnings),
            "max_drift_pct": self.max_drift_pct,
            "rebalance_recommended": self.rebalance_recommended,
            "drift_threshold_pct": self.drift_threshold_pct,
            "fractional_shares": self.fractional_shares,
            "estimated_cash_after_usd": self.estimated_cash_after_usd,
            "orders": [asdict(o) for o in self.orders],
        }


def parse_holdings_spec(raw: str) -> Dict[str, float]:
    """Parse `'XLK:10,GLD:5.5,SMH:4'` into `{'XLK': 10.0, 'GLD': 5.5, 'SMH': 4.0}`."""
    out: Dict[str, float] = {}
    if not raw or not raw.strip():
        return out
    for part in raw.split(","):
        item = part.strip()
        if not item or ":" not in item:
            continue
        tk, qty_s = item.split(":", 1)
        tk_u = tk.strip().upper()
        try:
            qty = float(qty_s.strip())
        except ValueError:
            continue
        if tk_u and qty >= 0:
            out[tk_u] = out.get(tk_u, 0.0) + qty
    return out


def compute_tfsa_rebalance(
    core_allocation: Sequence[Dict[str, Any]],
    *,
    account_usd: float,
    current_shares: Optional[Dict[str, float]] = None,
    spot_lookup: Optional[Dict[str, float]] = None,
    fractional: bool = False,
    drift_threshold_pct: float = 5.0,
    min_order_usd: float = 25.0,
    new_cash_usd: float = 0.0,
    buy_only: bool = False,
    ws_usd_account: bool = True,
    ws_usd_monthly_fee_usd: float = 10.0,
    account_type: str = "tfsa",
) -> RebalancePlan:
    """Compute exact BUY/SELL/HOLD orders to align a TFSA account with `VM_OUTLOOK_TOP3`.

    When `buy_only=True` and `new_cash_usd > 0`, allocates only the incoming cash toward
    the most underweight target ETFs with zero SELL orders (minimizing spread/FX/CRA churn).
    """
    if account_usd <= 0:
        raise ValueError("account_usd must be positive")
    add_cash = max(0.0, float(new_cash_usd or 0.0))
    eff_account_usd = float(account_usd) + add_cash
    use_buy_only = bool(buy_only and add_cash > 0)
    cur_map = {str(k).upper(): float(v) for k, v in (current_shares or {}).items() if float(v) > 0}
    extra_spots = {str(k).upper(): float(v) for k, v in (spot_lookup or {}).items() if float(v) > 0}

    target_by_ticker: Dict[str, Dict[str, Any]] = {}
    vol_scale = 1.0
    spy_rv20: Optional[float] = None
    basket_rv20: Optional[float] = None
    prices_as_of: Optional[str] = None
    for row in core_allocation:
        tk = str(row.get("ticker", "")).upper()
        if not tk:
            continue
        target_by_ticker[tk] = dict(row)
        if row.get("vol_scale") is not None:
            vol_scale = float(row["vol_scale"])
        if row.get("spy_rv20") is not None:
            spy_rv20 = float(row["spy_rv20"])
        if row.get("basket_rv20") is not None:
            basket_rv20 = float(row["basket_rv20"])
        if row.get("as_of") and not prices_as_of:
            prices_as_of = str(row["as_of"])[:10]

    # Include any currently held ETFs that dropped out of the top-3 (must be SOLD)
    all_etfs: List[str] = [tk for tk in target_by_ticker if tk != "CASH"]
    for tk in sorted(cur_map.keys()):
        if tk != "CASH" and tk not in all_etfs:
            all_etfs.append(tk)

    orders: List[RebalanceOrder] = []
    max_drift = 0.0
    deployed_after = 0.0

    # Pre-compute buy-only cash allocation across underweight ETFs when buy_only=True.
    buy_only_alloc: Dict[str, float] = {}
    if use_buy_only:
        deficits: Dict[str, float] = {}
        for tk in all_etfs:
            t_row = target_by_ticker.get(tk)
            t_w = float(t_row.get("target_weight", 0.0)) if t_row else 0.0
            sp = (
                float(t_row["spot"])
                if (t_row and t_row.get("spot") and float(t_row["spot"]) > 0)
                else extra_spots.get(tk, 0.0)
            )
            cur_u = cur_map.get(tk, 0.0) * sp
            gap = max(0.0, eff_account_usd * t_w - cur_u)
            if gap >= min_order_usd and sp > 0:
                deficits[tk] = gap
        tot_def = sum(deficits.values())
        if tot_def > 0:
            scale = min(1.0, add_cash / tot_def)
            for tk, gap in deficits.items():
                buy_only_alloc[tk] = gap * scale

    for tk in all_etfs:
        t_row = target_by_ticker.get(tk)
        t_weight = float(t_row.get("target_weight", 0.0)) if t_row else 0.0
        spot = (
            float(t_row["spot"])
            if (t_row and t_row.get("spot") and float(t_row["spot"]) > 0)
            else extra_spots.get(tk, 0.0)
        )
        cur_sh = cur_map.get(tk, 0.0)
        cur_usd = cur_sh * spot
        cur_w = cur_usd / eff_account_usd if eff_account_usd > 0 else 0.0
        target_usd = eff_account_usd * t_weight

        if use_buy_only:
            alloc_usd = buy_only_alloc.get(tk, 0.0)
            if spot > 0 and alloc_usd >= min_order_usd:
                raw_delta = alloc_usd / spot
                delta_sh = round(raw_delta, 4) if fractional else float(int(raw_delta))
            else:
                delta_sh = 0.0
            target_sh = round(cur_sh + delta_sh, 4) if fractional else float(round(cur_sh + delta_sh))
        else:
            if spot > 0:
                raw_target_sh = target_usd / spot
                target_sh = round(raw_target_sh, 4) if fractional else float(int(raw_target_sh))
            else:
                target_sh = 0.0
            delta_sh = round(target_sh - cur_sh, 4) if fractional else float(round(target_sh - cur_sh))

        delta_usd = delta_sh * spot
        drift_pct = (t_weight - cur_w) * 100.0
        max_drift = max(max_drift, abs(drift_pct))

        if abs(delta_usd) < min_order_usd or abs(delta_sh) < 1e-6:
            action = "HOLD"
            delta_sh = 0.0
            delta_usd = 0.0
            deployed_after += cur_sh * spot
        elif delta_sh > 0:
            action = "BUY"
            deployed_after += (cur_sh + delta_sh) * spot
        else:
            action = "SELL"
            deployed_after += target_sh * spot

        orders.append(
            RebalanceOrder(
                ticker=tk,
                action=action,
                target_weight_pct=round(t_weight * 100.0, 1),
                current_weight_pct=round(cur_w * 100.0, 1),
                drift_pct=round(drift_pct, 1),
                spot=round(spot, 2),
                current_shares=round(cur_sh, 4),
                target_shares=round(target_sh, 4),
                delta_shares=round(delta_sh, 4),
                delta_usd=round(delta_usd, 2),
                target_usd=round(target_usd, 2),
            )
        )

    # Cash / T-bill reserve row
    cash_row = target_by_ticker.get("CASH")
    cash_target_w = float(cash_row.get("target_weight", 0.0)) if cash_row else max(0.0, 1.0 - sum(
        float(target_by_ticker[t].get("target_weight", 0.0)) for t in target_by_ticker if t != "CASH"
    ))
    est_cash_after = max(0.0, eff_account_usd - deployed_after)
    cur_etf_total = sum(cur_map.get(tk, 0.0) * (
        float(target_by_ticker[tk]["spot"]) if (tk in target_by_ticker and target_by_ticker[tk].get("spot"))
        else extra_spots.get(tk, 0.0)
    ) for tk in all_etfs)
    cur_cash_w = max(0.0, (eff_account_usd - cur_etf_total) / eff_account_usd)
    cash_drift = (cash_target_w - cur_cash_w) * 100.0
    max_drift = max(max_drift, abs(cash_drift))

    orders.append(
        RebalanceOrder(
            ticker="CASH/SGOV",
            action="RESERVE",
            target_weight_pct=round(cash_target_w * 100.0, 1),
            current_weight_pct=round(cur_cash_w * 100.0, 1),
            drift_pct=round(cash_drift, 1),
            spot=1.0,
            current_shares=round(max(0.0, eff_account_usd - cur_etf_total), 2),
            target_shares=round(est_cash_after, 2),
            delta_shares=0.0,
            delta_usd=round(est_cash_after - max(0.0, eff_account_usd - cur_etf_total), 2),
            target_usd=round(est_cash_after, 2),
        )
    )

    # Order SELLs first (free up cash), then BUYs, then HOLDs, then RESERVE
    action_rank = {"SELL": 0, "BUY": 1, "HOLD": 2, "RESERVE": 3}
    orders.sort(key=lambda o: (action_rank.get(o.action, 9), -abs(o.delta_usd), o.ticker))

    has_actionable = any(o.action in ("BUY", "SELL") for o in orders)
    rebalance_rec = bool(has_actionable and (max_drift >= drift_threshold_pct or not cur_map or use_buy_only))

    turnover_usd = round(sum(abs(o.delta_usd) for o in orders if o.action in ("BUY", "SELL")), 2)
    est_spread_cost_usd = round(turnover_usd * 0.0006, 2)  # 6 bps ETF half-spread
    buy_orders_usd = {o.ticker: float(o.delta_usd) for o in orders if o.action == "BUY" and o.delta_usd > 0}
    fx_econ: Dict[str, Any] = {}
    ex_div_warns: List[Dict[str, Any]] = []
    try:
        from src.tfsa_tax import SLEEVE_ANNUAL_TURNOVER, check_ex_div_wht_warnings, estimate_wealthsimple_fx_economics

        fx_econ = estimate_wealthsimple_fx_economics(
            account_usd=eff_account_usd,
            rebalance_turnover_usd=turnover_usd,
            annual_turnover_usd=eff_account_usd * SLEEVE_ANNUAL_TURNOVER,
            ws_usd_account=ws_usd_account,
            ws_usd_monthly_fee_usd=ws_usd_monthly_fee_usd,
        )
        ex_div_warns = check_ex_div_wht_warnings(buy_orders_usd, account_type=account_type)
    except Exception:
        pass

    prices_stale_days: Optional[int] = None
    if prices_as_of:
        try:
            prices_stale_days = max(0, (dt.date.today() - dt.date.fromisoformat(prices_as_of)).days)
        except ValueError:
            prices_stale_days = None

    return RebalancePlan(
        prices_sessions_behind=_sessions_behind(prices_as_of),
        account_usd=round(eff_account_usd, 2),
        vol_scale=round(vol_scale, 3),
        spy_rv20=round(spy_rv20, 4) if spy_rv20 is not None else None,
        max_drift_pct=round(max_drift, 1),
        rebalance_recommended=rebalance_rec,
        drift_threshold_pct=drift_threshold_pct,
        fractional_shares=fractional,
        estimated_cash_after_usd=round(est_cash_after, 2),
        basket_rv20=round(basket_rv20, 4) if basket_rv20 is not None else None,
        prices_as_of=prices_as_of,
        prices_stale_days=prices_stale_days,
        buy_only_mode=use_buy_only,
        new_cash_usd=round(add_cash, 2),
        turnover_usd=turnover_usd,
        est_spread_cost_usd=est_spread_cost_usd,
        fx_economics=fx_econ,
        ex_div_warnings=ex_div_warns,
        orders=orders,
    )
