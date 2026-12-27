"""JSON-safe views of the desk snapshot, shared by the web cockpit, the TUI and `opt --json crypto`.

Missing and infinite numbers become null. Nothing is defaulted to zero on the way out.
"""
from __future__ import annotations

import dataclasses
import math
import time
import weakref
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from src.crypto_desk.alerts import detect_crypto_events
from src.crypto_desk.hyperliquid import match_spot_for_perp
from src.crypto_desk.coin_call import READ_DATE, CoinCall
from src.crypto_desk.decision import board_payload, build_board
from src.crypto_desk.high_risk import section
from src.crypto_desk.ideas import decide
from src.crypto_desk.live import PLAYBOOK_LABELS, PLAYBOOK_ORDER, DeskSnapshot
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.scanners import CarryOpportunity, LeverageShout
from src.crypto_desk.coin_call import trend_call
from src.crypto_desk.research_gate import GATE
from src.crypto_desk.staging import HARD_GATES, MAX_GROSS_LEVERAGE, CarryTicket, LeverageTicket

FORWARD_READ_DATE = "2027-06-01"

GATE_TEXT: Dict[str, str] = {
    "LIQ_TRAP": "Liquidation is too close to the stop at this leverage.",
    "ILLIQUID_BOOK": "The order book is too thin or wide to exit at the stop.",
    "NO_L2_BOOK": "The live order book could not be read.",
    "WIDE_IMPACT_SPREAD": "The impact spread is wider than 60 bps.",
    "PORTFOLIO_HEAT": "Open risk already uses the heat budget.",
    "DAILY_LOSS_LIMIT": "Today's loss limit has been reached.",
    "STRATEGY_DEAD": "This playbook failed its walk-forward test.",
    "RESEARCH_CLOSED": "Its test is closed without a pass, so it cannot be opened, even on paper. It stays listed for the forward record.",
    "MACRO_HEDGED_ONLY": "A macro event is too close for directional risk.",
    "NEGATIVE_NET_EV": "Expected value after fees, slippage and funding is not positive.",
    "BELOW_MIN_NOTIONAL": "Below Hyperliquid's $10 minimum order.",
    "INSUFFICIENT_BANKROLL_MARGIN": "The margin needed is larger than the account.",
    "EXCEEDS_VENUE_MAX_LEVERAGE": "Above Hyperliquid's leverage limit for this size.",
    "EXCEEDS_USER_LEVERAGE_CAP": "Above your own leverage cap.",
    "LEVERAGE_BELOW_1X": "Leverage below 1x cannot be opened.",
    "STALE_SIGNAL": "The signal is more than 30 minutes old; scan again.",
    "PRICE_MOVED": "Price has moved too far since the signal.",
    "STOP_CROSSED": "Price is already through the stop.",
    "DUPLICATE_POSITION": "You already hold this coin.",
    "GROSS_EXPOSURE_CAP": f"Total exposure would pass {MAX_GROSS_LEVERAGE:.0f}x equity.",
    "UNOBSERVED_SPOT_PRICE": "No Hyperliquid spot pair, so the hedge price is unknown.",
    "THIN_HL_SPOT": "The Hyperliquid spot pair trades too little.",
    "AUTO_EXIT_TRIGGERED": "Funding has already triggered the exit rule.",
    "FUNDING_NOT_SUSTAINED_24H_72H": "Funding has not stayed high for 24 and 72 hours.",
    "ILLIQUID_PERP_BOOK": "The perp order book is too thin for this size.",
    "ILLIQUID_SPOT_BOOK": "The spot order book is too thin for this size.",
    "NON_POSITIVE_FUNDING": "Funding is not positive.",
    "IMMEDIATELY_LIQUIDATABLE": "This position would be liquidated at once.",
    "SKEW_NOT_CONFIRMED": "The order book does not lean against the crowd.",
    "SKEW_UNKNOWN": "The order book could not be read, so its lean is unknown.",
    "BTC_TREND_EXPANSION": "Bitcoin is trending with rising volatility; fades are suppressed.",
    "FUNDING_DECAYING": "Funding is fading: predicted or recent funding is below 80% of its level.",
    "FUNDING_STABILITY_UNKNOWN": "Too little funding history or no prediction, so stability is unknown.",
    "SLOW_CARRY_BREAKEVEN": "Funding needs more than 36 hours to repay the round trip.",
    "RETURN_BELOW_HURDLE": "The net return on posted capital is below the Treasury-bill hurdle.",
    "SLOW_BREAKEVEN": "Funding needs more than a week to repay the round trip.",
    "TIGHT_SHORT_LIQ_BUFFER": "The short leg would be liquidated by a move of less than 20%.",
    "NEGATIVE_BASIS_ENTRY": "The perp trades below spot, so the hedge starts with a loss.",
}


def clean(v: Any) -> Any:
    """Recursively convert dataclasses, tuples, numpy scalars and non-finite floats to JSON primitives."""
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return {f.name: clean(getattr(v, f.name)) for f in dataclasses.fields(v)}
    if isinstance(v, bool) or v is None or isinstance(v, (str, int)):
        return v
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, Mapping):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple, set, frozenset)):
        return [clean(x) for x in v]
    if hasattr(v, "item"):
        return clean(v.item())
    return str(v)


def gate_rows(gates: Tuple[str, ...]) -> List[Dict[str, Any]]:
    """Gate code, plain-language meaning and whether it can be overridden on paper."""
    out: List[Dict[str, Any]] = []
    for g in gates:
        code = g.split(" ", 1)[0]
        out.append({"code": code, "text": GATE_TEXT.get(code, g.replace("_", " ").capitalize()), "hard": code in HARD_GATES})
    return out


def _rail(
    *, side: str, entry: float, stop: Optional[float], liq: Optional[float], target: Optional[float],
    mark: Optional[float] = None, rungs: Tuple[float, ...] = (),
) -> Dict[str, Any]:
    """Prices for the to-scale liquidation rail. A liquidation price of zero means it cannot be liquidated."""
    return {
        "side": side, "entry": entry, "stop": stop, "liq": liq if liq and liq > 0.0 else None, "target": target,
        "mark": mark, "rungs": list(rungs),
    }


def shout_row(s: LeverageShout) -> Dict[str, Any]:
    plan = s.sizing_plan
    tp = bool((s.metrics.get("exit_plan") or {}).get("take_profit", True))
    return {
        "playbook_id": s.playbook_id,
        "playbook": PLAYBOOK_LABELS.get(s.playbook_id, s.playbook_name),
        "coin": s.coin,
        "side": s.side,
        "score": s.signal_score,
        "entry_px": s.entry_px,
        "stop_px": s.stop_px,
        "stop_dist_frac": s.stop_dist_frac,
        "target_px": s.target_px if tp else None,
        "time_exit_hours": (s.metrics.get("exit_plan") or {}).get("time_exit_hours"),
        "leverage": plan.active_leverage,
        "max_safe_leverage": s.max_safe_leverage,
        "liq_px": s.liq_px,
        "liq_dist_frac": s.liq_dist_frac,
        "stop_to_liq_ratio": plan.stop_to_liq_ratio,
        "notional_usd": plan.notional_usd,
        "margin_usd": plan.isolated_margin_usd,
        "risk_usd": plan.notional_usd * plan.effective_stop_loss_frac,
        "maker_ev_usd": s.net_ev.maker_net_ev_usd,
        "taker_ev_usd": s.net_ev.taker_net_ev_usd,
        "maker_ev_bps": s.net_ev.maker_net_ev_bps,
        "ev_source": s.metrics.get("ev_calibration_source"),
        "funding_apr": s.funding_apr_simple,
        "entry_slippage_bps": s.entry_slippage_bps,
        "exit_slippage_bps": s.exit_slippage_bps,
        "slippage_source": s.slippage_source,
        "rv20": s.rv_20_annual,
        "tier": s.validation_status,
        "tier_note": s.validation_note,
        "actionable": s.actionable,
        "gates": gate_rows(s.gates),
        "tags": list(s.tags),
        "rationale": s.rationale,
        "asof_ms": s.asof_ms,
        "rail": _rail(side=s.side, entry=s.entry_px, stop=s.stop_px, liq=s.liq_px, target=s.target_px if tp else None),
    }


def carry_row(o: CarryOpportunity) -> Dict[str, Any]:
    return {
        "playbook_id": o.playbook_id,
        "playbook": PLAYBOOK_LABELS.get(o.playbook_id, o.playbook_id),
        "coin": o.coin,
        "leverage": o.perp_leverage,
        "native_spot": o.spot_venue_tag == "HL_NATIVE_SPOT",
        "spot_pair": o.spot_pair,
        "perp_px": o.perp_px,
        "spot_px": o.spot_px_scaled,
        "basis_bps": o.spot_perp_basis_bps if o.spot_px_scaled is not None else None,
        "current_apr": o.current_funding_hourly * 8760.0,
        "predicted_apr": o.predicted_hl_funding_hourly * 8760.0 if o.predicted_hl_funding_hourly is not None else None,
        "avg_7d_apr": o.funding_7d_avg_apr,
        "positive_7d_frac": o.funding_7d_positive_frac,
        "net_capital_apr": o.capital_adjusted_apr,
        "cex_spread_apr": o.hl_vs_cex_funding_spread_apr,
        "breakeven_hours": o.breakeven_hours,
        "cost_bps": o.total_round_trip_cost_bps,
        "capital_usd": o.total_deployed_capital_usd,
        "notional_usd": o.notional_usd,
        "perp_liq_dist_frac": o.perp_short_liq_dist_frac,
        "exit_reason": o.auto_exit_reason,
        "tier": o.validation_status,
        "tier_note": o.validation_note,
        "actionable": o.actionable,
        "gates": gate_rows(o.gates),
        "tags": list(o.tags),
        "rationale": o.rationale,
    }


def call_payload(c: CoinCall, *, logged: int) -> Dict[str, Any]:
    out: Dict[str, Any] = clean(c)
    out["logged"], out["read_date"] = logged, READ_DATE
    notional = c.risk_usd / c.stop_frac if c.stop_frac else None
    out["notional_usd"], out["qty"] = notional, notional / c.price if notional else None
    return out


def ticket_payload(t: Union[LeverageTicket, CarryTicket]) -> Dict[str, Any]:
    out: Dict[str, Any] = clean(t)
    out["gates"] = gate_rows(t.gates)
    out["kind"] = "carry" if isinstance(t, CarryTicket) else "perp"
    if isinstance(t, LeverageTicket):
        out["checklist"] = [{"label": a, "ok": ok, "detail": d} for a, ok, d in t.checklist]
        out["rail"] = _rail(
            side=t.side, entry=t.avg_entry_px, stop=t.stop_px, liq=t.liq_px, target=t.target_px, mark=t.ref_px,
            rungs=tuple(r.px for r in t.rungs),
        )
    return out


def _scoreboard(snap: DeskSnapshot) -> List[Dict[str, Any]]:
    rows = {str(r["strategy_id"]): r for r in snap.scoreboard}
    out: List[Dict[str, Any]] = []
    for pid in PLAYBOOK_ORDER:
        r = rows.get(pid)
        base: Dict[str, Any] = {"playbook_id": pid, "label": PLAYBOOK_LABELS[pid], "tested": r is not None}
        if r is not None:
            d = r.get("details") or {}
            base.update({
                "status": r["status"], "run_ts": r["run_ts"], "horizon": r["horizon"], "windows": r["oos_windows"],
                "passing": r["oos_passing"], "sharpe": r["net_sharpe"], "max_drawdown_pct": r["max_drawdown_pct"],
                "win_rate": r["win_rate"], "maker_bps": r["avg_net_bps"], "taker_bps": d.get("avg_net_bps_taker"),
                "stress2x_bps": d.get("avg_stress2x_bps_maker"), "tstat": d.get("net_tstat_maker"),
                "trades": d.get("total_trades"), "oos_days": d.get("oos_days"), "notes": r["notes"],
                "caveats": d.get("caveats") or [], "blocks": d.get("window_returns") or [],
                "gross_price_bps": d.get("avg_gross_price_bps"), "gross_se_bps": d.get("se_gross_price_bps"),
                "funding_bps": d.get("avg_funding_bps"),
            })
        out.append(base)
    return out


def _divergence(snap: DeskSnapshot) -> Optional[Dict[str, Any]]:
    rep = snap.divergence
    if rep is None:
        return None
    exact = [s for s in rep.signals if not s.is_barrier_approx and s.dte_days >= 0.25]
    top = sorted(
        (s for s in rep.signals if s.direction_signal != "SUPPRESSED"),
        key=lambda s: (s.actionable, s.abs_divergence_pts - s.threshold_pts), reverse=True,
    )[:12]
    return {
        "compared": len(rep.signals),
        "actionable": rep.actionable_count,
        "mean_abs_pts": sum(s.abs_divergence_pts for s in exact) / len(exact) if exact else None,
        "points": [
            {"x": s.p_deribit_rnd, "y": s.p_pred, "u": s.underlying, "a": s.actionable, "t": s.title, "d": s.dte_days}
            for s in exact
        ][:600],
        "top": [
            {
                "venue": s.venue, "coin": s.underlying, "title": s.title, "rule": s.rule_type, "low": s.strike_low,
                "high": s.strike_high, "dte_days": s.dte_days, "pred": s.p_pred, "deribit": s.p_deribit_rnd,
                "bid": s.yes_bid, "ask": s.yes_ask, "gap_pts": s.divergence_pts, "threshold_pts": s.threshold_pts,
                "actionable": s.actionable, "barrier": s.is_barrier_approx, "tags": list(s.tags),
                "note": s.risk_neutral_note,
            }
            for s in top
        ],
    }


def _vehicle_row(v: Any) -> Dict[str, Any]:
    return {
        "coin": v.coin, "direction": v.direction, "verdict": v.verdict, "reason": v.verdict_reason,
        "strike": v.strike_px, "dte": v.dte_days, "premium_usd": v.option_premium_total_usd, "contracts": v.contracts,
        "iv": v.option_iv, "rv": v.rv_annual, "iv_rv": v.iv_rv_ratio, "vol_regime": v.vol_regime,
        "option_be_frac": v.option_breakeven_move_frac, "perp_be_frac": v.perp_breakeven_move_frac,
        "perp_notional_usd": v.perp_notional_usd, "perp_leverage": v.effective_leverage,
        "safe_leverage": v.safe_perp_leverage, "safe_margin_usd": v.safe_perp_margin_usd, "liq_px": v.liq_estimate.liq_px,
        "funding_cost_usd": v.funding_cost_usd, "theta_drag_usd": v.option_theta_drag_hold_usd,
        "vol_tax_usd": v.vol_tax_usd, "hold_hours": v.hold_hours, "liq_trap": v.liq_trap, "warnings": list(v.warnings),
    }


def _paper_row(r: Mapping[str, Any]) -> Dict[str, Any]:
    out = {k: v for k, v in r.items() if k not in ("ticket_json", "maker_fee", "taker_fee", "cost_half_frac")}
    out["playbook"] = "High risk" if r["playbook_id"] == "high_risk" else PLAYBOOK_LABELS.get(str(r["playbook_id"]), str(r["playbook_id"]))
    if r.get("kind") == "perp":
        entry = float(r["entry_px"]) if float(r["entry_px"]) > 0 else float(r.get("mark_px") or 0.0)
        out["rail"] = _rail(
            side=str(r["side"]), entry=entry, stop=r.get("stop_px"), liq=r.get("liq_px"), target=r.get("target_px"),
            mark=r.get("mark_px"),
        )
    return out


def profile_payload(p: CryptoProfile) -> Dict[str, Any]:
    return dict(clean(p.to_dict()))


def _with_closed(row: Dict[str, Any], closed_research: Mapping[str, str]) -> Dict[str, Any]:
    """A signal whose test is closed is shown as blocked, with that reason first."""
    if row.get("playbook_id") not in closed_research:
        return row
    return {**row, "actionable": False, "gates": [*gate_rows((GATE,)), *(row.get("gates") or [])]}


# The last scan shown and the backdrop that goes with it.
_backdrop_of: Tuple[Optional["weakref.ref[DeskSnapshot]"], Dict[str, Any]] = (None, {})


def _backdrop(snap: DeskSnapshot) -> Dict[str, Any]:
    """The market backdrop for one scan, worked out the first time that scan is shown.

    It reads some 8,000 stored prices. The page asks every few seconds, and while the next scan runs each of those rows has
    to win the interpreter back, so the answer took up to six seconds and the crypto screens stayed empty."""
    global _backdrop_of
    held, value = _backdrop_of
    if held is not None and held() is snap:
        return dict(value)
    try:
        from src.regime_router import build_cross_asset_regime

        xr = build_cross_asset_regime()
    except Exception:  # noqa: BLE001 - the desk stands without it, and the next request tries again
        return {}
    crypto = xr.get("crypto") or {}
    value = {
        "posture": xr.get("posture"),
        "headline": xr.get("headline"),
        "crypto_playbook": xr.get("crypto_playbook"),
        "crowding_state": crypto.get("crowding_state"),
        "crowding_note": crypto.get("crowding_note"),
        "etf_execution_note": crypto.get("etf_execution_note"),
    }
    _backdrop_of = (weakref.ref(snap), value)
    return dict(value)


def snapshot_payload(snap: DeskSnapshot, closed: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    b = snap.bundle
    p = snap.profile
    btc, eth = snap.assets.get("BTC"), snap.assets.get("ETH")
    st = snap.book_state
    heat_limit = st.equity_usd * p.max_portfolio_heat_pct / 100.0
    wallet = clean(dataclasses.replace(snap.wallet, positions=()))
    wallet["positions"] = [
        {**clean(w), "rail": _rail(side=w.side, entry=w.entry_px, stop=w.stop_px, liq=w.liq_px, target=None, mark=w.mark_px)}
        for w in snap.wallet.positions
    ]
    ctx = {k: ({a: c for a, c in v.items() if a not in ("history", "raw")} if isinstance(v, Mapping) else v)
           for k, v in snap.context.items()}
    closed_ids = snap.closed_research
    signals = [_with_closed(shout_row(s), closed_ids) for s in b.directional]
    tested = {str(r["strategy_id"]) for r in snap.scoreboard}
    for row in signals:
        row["tested"] = row["playbook_id"] in tested
    movers = sorted(
        (a for a in (snap.assets[c] for c in snap.universe)), key=lambda a: a.day_ntl_vlm, reverse=True
    )
    def _coin_spark(sym: str) -> List[float]:
        df = (snap.high_risk_daily or {}).get(sym)
        if df is None or df.empty or "close" not in df.columns:
            return []
        try:
            vals = df["close"].dropna().tail(21).tolist()
            return [round(float(x), 6) for x in vals if math.isfinite(float(x)) and float(x) > 0.0]
        except Exception:
            return []

    cross_regime = _backdrop(snap)

    payload = {
        "asof_ms": snap.asof_ms,
        "status": snap.status,
        "cross_asset_regime": cross_regime,
        "market": {
            "btc": {"px": btc.mark_px, "ret": btc.return_24h, "funding_apr": btc.funding_apr_simple} if btc else None,
            "eth": {"px": eth.mark_px, "ret": eth.return_24h, "funding_apr": eth.funding_apr_simple} if eth else None,
            "regime": b.btc_regime,
            "gate": {**clean(b.btc_gate), "text": b.btc_gate.text},
            "weekend_window": b.weekend_momentum_window,
            "universe_size": len(snap.universe),
            "context": ctx,
        },
        "macro": {
            "posture": snap.macro.posture, "multiplier": snap.macro.leverage_multiplier, "reasons": list(snap.macro.reasons),
            "data_status": snap.macro.data_status, "quotes": snap.macro.valid_macro_contracts,
            "next_contested_hours": snap.macro.nearest_contested_hours,
            "alerts": [{"title": a.title, "why": list(a.trigger_reasons), "severity": a.severity} for a in snap.macro.alerts[:6]],
        },
        "book": {
            "equity_usd": st.equity_usd, "open_risk_usd": st.open_risk_usd, "heat_limit_usd": heat_limit,
            "heat_frac": st.open_risk_usd / heat_limit if heat_limit > 0 else None, "daily_pnl_usd": st.daily_pnl_usd,
            "daily_limit_usd": p.bankroll_usd * p.daily_loss_limit_pct / 100.0, "gross_usd": st.gross_notional_usd,
            "gross_leverage": st.gross_notional_usd / st.equity_usd if st.equity_usd > 0 else None,
            "max_gross_leverage": MAX_GROSS_LEVERAGE,
        },
        "signals": signals,
        "decisions": board_payload(build_board(
            b, snap.assets, scoreboard=snap.scoreboard, correlations=snap.btc_correlation, exposures=st.exposures,
            books=snap.books,
            gate_text=GATE_TEXT,
            closed_research=closed_ids,
        ), PLAYBOOK_LABELS),
        "trend_calls": [
            trend_call(c, (snap.high_risk_daily or {}).get(c), now_ms=snap.asof_ms,
                       price=float(snap.assets[c].mark_px) if c in snap.assets else 0.0) for c in ("BTC", "ETH")
        ],
        "closed_research": dict(closed_ids),
        "ideas": decide(signals, order_mode=p.default_order_mode),
        "high_risk": section(snap.high_risk, [_paper_row(r) for r in snap.high_risk_rows], snap.high_risk_summary),
        "carry": [_with_closed(carry_row(o), closed_ids) for o in b.funding_carry],
        "persistent_carry": [_with_closed(carry_row(o), closed_ids) for o in b.persistent_carry],
        "vehicles": [_vehicle_row(v) for v in snap.vehicles],
        "divergence": _divergence(snap),
        "paper": {
            "open": [_paper_row(r) for r in snap.paper_rows],
            "closed": [_paper_row(r) for r in (closed or [])],
            "summary": snap.paper_summary,
        },
        "wallet": wallet,
        "scoreboard": _scoreboard(snap),
        "shadow": {**snap.shadow, "read_date": FORWARD_READ_DATE},
        "alerts": [dataclasses.asdict(e) for e in detect_crypto_events(snap)],
        "pipes": [dataclasses.asdict(x) for x in snap.pipes],
        "coins": [
            {
                "coin": a.coin, "px": a.mark_px, "ret": a.return_24h, "funding_apr": a.funding_apr_simple,
                "volume": a.day_ntl_vlm, "oi": a.open_interest_usd, "max_leverage": a.max_leverage,
                "spot": match_spot_for_perp(a.coin, snap.spots, perp_px=a.mark_px) is not None,
                "spark": _coin_spark(a.coin),
            }
            for a in movers
        ],
        "profile": profile_payload(p),
        "server_ms": int(time.time() * 1000),
    }
    return dict(clean(payload))


__all__ = [
    "FORWARD_READ_DATE", "GATE_TEXT", "carry_row", "clean", "gate_rows", "profile_payload", "shout_row",
    "snapshot_payload", "ticket_payload",
]
