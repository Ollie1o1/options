"""Steelman / Red-Team synthesis, Equity SPY-Beta Stress, Broker Ticket & 4-Check Pre-Buy Gate.

Turns raw live market data from either Option A (stocks/options) or Option B (crypto) into:
  1. Top facts FOR your direction vs Top facts AGAINST your direction (including Crypto L2 walls).
  2. Four Green/Amber/Red survival checks (Cost Wall, Execution/Liquidity, Catalyst/Regime, Risk Budget)
     with total portfolio heat, SPY/BTC-beta -10% shock, and Tilt / Cooldown Circuit Breaker.
  3. One honest action verdict (`PROCEED`, `PAPER_ONLY`, `WAIT`, `RESIZE_OR_SWITCH`, `PASS`), 3-step Walk-Away Limit
     Ladder (`src/structure/execution_plan.py`), and copyable Broker Order Ticket.
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.structure.execution_plan import build_walk_away_ladder, calibrated_limit_k
from src.topdown.portfolio_fit import is_target_only

SPY_SHOCK_GRID: Tuple[float, ...] = (-0.15, -0.10, -0.05, 0.05, 0.10, 0.15)
OPTION_VEHICLE_IDS: frozenset[str] = frozenset({
    "long_option_90d", "debit_vertical", "bull_put_spread", "credit_spread", "deribit_option",
})
MAX_TRADE_RISK_FRAC = 0.04         # the most of an account one trade may lose before the risk check fails
RANKED_OPTION_PREFIXES: Tuple[str, ...] = ("rank_long_", "rank_debit_", "rank_credit_")


def trade_risk_limit(risk_budget_usd: Optional[float], equity_usd: float) -> float:
    """The most one trade may risk: the profile's figure, but never more than the risk check accepts."""
    cap = round(equity_usd * MAX_TRADE_RISK_FRAC, 2)
    return max(50.0, min(float(risk_budget_usd), cap) if risk_budget_usd and risk_budget_usd > 0.0 else round(equity_usd * 0.02, 2))


def _exit_day(today: dt.date, horizon_days: float, asset_class: str) -> dt.date:
    """The planned exit: `horizon_days` from today, moved to the next trading session for stocks and options."""
    day = today + dt.timedelta(days=max(1, int(round(horizon_days))))
    if asset_class == "crypto":
        return day
    from src.odds.equity_model import sessions_between

    return next(iter(sessions_between(day - dt.timedelta(days=1), day + dt.timedelta(days=10))), day)


def is_option_vehicle_id(vehicle_id: str) -> bool:
    """Return True for static or dynamically ranked equity/crypto option vehicle IDs."""
    vid = str(vehicle_id or "").strip().lower()
    return vid in OPTION_VEHICLE_IDS or vid.startswith(RANKED_OPTION_PREFIXES)


def _fact(text: str, source: str, tag: str = "market_context", weight: int = 2) -> Dict[str, Any]:
    return {"text": text, "source": source, "tag": tag, "weight": weight}


def _fmt_px(px: Optional[float]) -> str:
    if px is None or not math.isfinite(px):
        return "n/a"
    if px >= 1000.0:
        return f"${px:,.2f}"
    if px >= 1.0:
        return f"${px:,.4g}"
    return f"${px:.6g}"


# ── Equity SPY-Beta Portfolio Stress ──────────────────────────────────────


def _logret_map(ohlcv: Mapping[str, Tuple[Sequence[str], Any, Any]], sym: str) -> Dict[str, float]:
    tup = ohlcv.get(sym)
    if tup is None:
        return {}
    ds, cs = tup[0], np.asarray(tup[1], dtype=float)
    out: Dict[str, float] = {}
    for i in range(1, len(cs)):
        if cs[i] > 0.0 and cs[i - 1] > 0.0 and math.isfinite(cs[i]) and math.isfinite(cs[i - 1]):
            out[str(ds[i])[:10]] = float(math.log(cs[i] / cs[i - 1]))
    return out


def estimate_spy_beta(
    ohlcv: Mapping[str, Tuple[Sequence[str], Any, Any]],
    symbol: str,
    *,
    window: int = 126,
    min_common: int = 40,
) -> Optional[float]:
    """Estimate trailing OLS beta vs SPY using daily log returns (`SPY` -> 1.0)."""
    sym = str(symbol or "").strip().upper()
    if not sym:
        return None
    if sym == "SPY":
        return 1.0
    if sym not in ohlcv or "SPY" not in ohlcv:
        return None
    a = _logret_map(ohlcv, sym)
    b = _logret_map(ohlcv, "SPY")
    common = sorted(set(a) & set(b))[-window:]
    if len(common) < min_common:
        return None
    x = np.asarray([a[d] for d in common], dtype=float)
    y = np.asarray([b[d] for d in common], dtype=float)
    var_y = float(np.var(y, ddof=1))
    if var_y <= 1e-14:
        return None
    beta = float(np.cov(x, y, ddof=1)[0, 1] / var_y)
    return beta if math.isfinite(beta) else None


def compute_equity_spy_stress(
    *,
    candidate_symbol: str,
    candidate_direction: str,
    candidate_notional_usd: float,
    candidate_max_loss_usd: float,
    candidate_vehicle_id: str,
    ohlcv: Mapping[str, Tuple[Sequence[str], Any, Any]],
    holdings: Sequence[Any] = (),
    core_holdings: Optional[Mapping[str, float]] = None,
    open_journal_equity: Sequence[Mapping[str, Any]] = (),
    equity_usd: float = 5_000.0,
    candidate_delta_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Compute SPY-beta shock stress across existing holdings + open equity journal + proposed trade."""
    eq = max(1.0, float(equity_usd))
    sym = str(candidate_symbol or "").strip().upper()
    cand_sign = 1.0 if str(candidate_direction).strip().lower() in ("bull", "long") else -1.0

    # Assemble normalized existing positions: (ticker, sign, notional_usd, max_loss_cap_usd_or_none, source)
    positions: List[Tuple[str, float, float, Optional[float], str]] = []

    if core_holdings:
        for tk, sh in core_holdings.items():
            t = str(tk).upper().strip()
            s_qty = float(sh or 0.0)
            if t and s_qty > 0.0 and t in ohlcv and len(ohlcv[t][1]) > 0:
                last_px = float(ohlcv[t][1][-1])
                if math.isfinite(last_px) and last_px > 0.0:
                    positions.append((t, 1.0, s_qty * last_px, None, "core_holdings"))

    for h in holdings:
        t = str(getattr(h, "ticker", "") or "").upper().strip()
        src = str(getattr(h, "source", "") or "holding")
        if not t:
            continue
        if is_target_only(src):
            continue
        sh_v = getattr(h, "shares", None)
        wt_v = getattr(h, "weight", None)
        if sh_v is not None and float(sh_v) > 0.0 and t in ohlcv and len(ohlcv[t][1]) > 0:
            last_px = float(ohlcv[t][1][-1])
            if math.isfinite(last_px) and last_px > 0.0:
                positions.append((t, 1.0, float(sh_v) * last_px, None, src))
        elif wt_v is not None and float(wt_v) > 0.0:
            positions.append((t, 1.0, float(wt_v) * eq, None, src))

    open_journal_heat_usd = 0.0
    for r in open_journal_equity:
        if str(r.get("asset_class") or "").lower() != "equity":
            continue
        rk = max(0.0, float(r.get("max_risk_usd") or 0.0))
        open_journal_heat_usd += rk
        t = str(r.get("symbol") or "").upper().strip()
        if not t or rk <= 0.0:
            continue
        sgn = 1.0 if str(r.get("direction") or "bull").lower() == "bull" else -1.0
        epx = float(r.get("entry_px") or 0.0)
        spx = float(r["stop_px"]) if r.get("stop_px") not in (None, "") else None
        if epx > 0.0 and spx is not None and abs(epx - spx) > 1e-9:
            stop_d = max(0.01, abs(epx - spx) / epx)
            ntl = min(eq * 2.0, rk / stop_d)
        else:
            ntl = rk * 10.0  # conservative 10% move proxy if no stop stored
        positions.append((t, sgn, ntl, rk, "journal"))

    betas: Dict[str, Optional[float]] = {sym: estimate_spy_beta(ohlcv, sym)}
    for t, _, _, _, _ in positions:
        if t not in betas:
            betas[t] = estimate_spy_beta(ohlcv, t)

    unmodeled: List[str] = sorted({t for t, b in betas.items() if b is None})
    cand_beta = betas.get(sym)
    cand_cap = max(0.0, float(candidate_max_loss_usd))
    cand_ntl = max(0.0, float(candidate_notional_usd))
    is_opt = is_option_vehicle_id(candidate_vehicle_id)

    shocks: List[Dict[str, Any]] = []
    shock_m10_pct: Optional[float] = None

    for sh in SPY_SHOCK_GRID:
        exist_pnl = 0.0
        events: List[Dict[str, str]] = []
        for t, sgn, ntl, cap, src in positions:
            b = betas.get(t)
            if b is None:
                continue
            move = max(-0.95, b * sh)
            pnl = sgn * ntl * move
            if cap is not None and pnl < -cap:
                pnl = -cap
                events.append({"symbol": t, "source": src, "event": "stop"})
            exist_pnl += pnl

        cand_pnl = 0.0
        if cand_beta is not None:
            c_move = max(-0.95, cand_beta * sh)
            if is_opt:
                # The option's delta in dollars of the share, its loss capped below at the most it can lose. Without a
                # delta: about 0.55 of a notional guessed from the premium, which understates it.
                eff_ntl = float(candidate_delta_usd) if candidate_delta_usd else max(cand_ntl, cand_cap * 3.0) * 0.55
                cand_pnl = cand_sign * eff_ntl * c_move
            else:
                cand_pnl = cand_sign * cand_ntl * c_move
            if cand_pnl < -cand_cap:
                cand_pnl = -cand_cap
                events.append({"symbol": sym, "source": "proposed", "event": "max_loss"})

        comb = exist_pnl + cand_pnl
        comb_pct = comb / eq
        if sh == -0.10:
            shock_m10_pct = comb_pct
        shocks.append({
            "spy_shock_pct": sh,
            "existing_pnl_usd": exist_pnl,
            "new_trade_pnl_usd": cand_pnl,
            "combined_pnl_usd": comb,
            "combined_equity_pct": comb_pct,
            "events": events,
        })

    return {
        "candidate_spy_beta": cand_beta,
        "existing_positions_count": len(positions),
        "open_journal_heat_usd": open_journal_heat_usd,
        "unmodeled_tickers": unmodeled,
        "shock_m10_equity_pct": shock_m10_pct,
        "shocks": shocks,
    }


# ── Steelman / Red-Team Synthesis ─────────────────────────────────────────


_BEARISH_WARNINGS = ("Below its 200-day average", "Post-earnings breakdown", "Sector ")


def build_steelman_redteam_equity(
    *,
    direction: str,
    symbol: str,
    card_dict: Optional[Mapping[str, Any]],
    analogues: Mapping[str, Any],
    scenario_matrix: Mapping[str, Any],
    execution_window: str,
    earnings_days: Optional[int] = None,
) -> Dict[str, Any]:
    """Extract top facts FOR and AGAINST an equity/option directional idea."""
    is_bull = direction == "bull"
    pros: List[Dict[str, Any]] = []
    cons: List[Dict[str, Any]] = []

    if card_dict:
        # A line goes on the side it points to: a live bear-call setup argues against buying the stock. A line that
        # points neither way is context, not a reason, and is left out.
        same = "bull" if is_bull else "bear"
        verdict = str(card_dict.get("verdict") or "")
        tested = verdict in ("TESTED SETUP", "SETUP + WARNINGS")
        for r, side in list(zip(card_dict.get("reasons") or [], card_dict.get("reason_sides") or []))[:4]:
            if side in ("bull", "bear"):
                (pros if side == same else cons).append(_fact(
                    str(r), "Evidence Card", "tested_rule" if tested else "market_context", 3 if tested else 2))
        for w in (card_dict.get("warnings") or [])[:4]:
            # A falling stock is a warning to a buyer and a reason for a bear; the rest can hurt either way.
            helps = not is_bull and str(w).startswith(_BEARISH_WARNINGS)
            (pros if helps else cons).append(_fact(str(w), "Evidence Card", "market_context" if helps else "risk_warning", 2 if helps else 3))

        lens_lists: Dict[str, List[str]] = {"for": [], "against": []}
        for h, side in zip(card_dict.get("lens_hits") or [], card_dict.get("lens_sides") or []):
            if side in ("bull", "bear", "risk"):
                lens_lists["for" if side == same else "against"].append(str(h[0] if isinstance(h, (list, tuple)) else h))
        for where, names in lens_lists.items():
            if names:
                (pros if where == "for" else cons).append(_fact(
                    f"On {len(names)} Discover list{'s' if len(names) != 1 else ''} pointing "
                    f"{'this way' if where == 'for' else 'against it'}: {', '.join(names[:3])}.",
                    "Discover Lenses", "confluence", 3,
                ))

        sec = card_dict.get("sector") or {}
        if sec.get("etf") and str(sec["etf"]).upper() != symbol.upper():
            rs = sec.get("rs_21d_pct")
            if isinstance(rs, (int, float)) and math.isfinite(rs) and abs(rs) >= 1.0:
                (pros if (rs > 0) == is_bull else cons).append(_fact(
                    f"Its sector fund {sec['etf']} is {abs(rs):.1f} points {'ahead of' if rs > 0 else 'behind'} SPY over the last month.",
                    "Sector Board", "market_context", 2,
                ))

    if earnings_days is not None and 0 <= earnings_days <= 10:
        cons.append(_fact(
            f"Earnings in {earnings_days} day{'s' if earnings_days != 1 else ''} — binary gap & IV-crush risk.",
            "Earnings Calendar", "catalyst_risk", 4,
        ))

    if analogues.get("available"):
        summ = analogues["summary"]
        hit = float(summ["favorable_hit_rate"])
        med = float(summ["median_favorable_ret"])
        wick = summ.get("stop_wick_rate")
        hl_note = " (intraday OHLC)" if analogues.get("intraday_extremes_used") else " (close-only)"
        msg = (
            f"In the {analogues['n_found']} closest past regimes, {hit * 100:.0f}% moved in your direction "
            f"(median {med * 100:+.1f}% over {analogues['horizon_bars']} bars)."
        )
        if hit >= 0.55 or hit <= 0.45:                      # near a coin flip it argues for neither side
            (pros if hit >= 0.55 else cons).append(_fact(msg, "Historical Analogues", "historical_context", 2))
        if wick is not None and wick >= 0.45:
            cons.append(_fact(
                f"{wick * 100:.0f}% of historical analogues wicked through your stop{hl_note} before the horizon ended.",
                "Historical Analogues", "stop_noise", 3,
            ))

    if execution_window and "WIDE" in execution_window.upper():
        cons.append(_fact(
            "Options spreads are historically widest early in the session; 12:00 and 15:45 ET are far tighter.",
            "Validated Execution Study", "validated_fact", 3,
        ))

    rec_id = scenario_matrix.get("recommended_id")
    rec_v = next((v for v in (scenario_matrix.get("vehicles") or []) if v["id"] == rec_id), None)
    if rec_v is not None:
        if rec_v["cost_drag_pct"] <= 12.0:
            pros.append(_fact(
                f"{rec_v['name']} keeps cost drag low ({rec_v['cost_drag_pct']:.1f}% of the gain on a 1σ favorable move).",
                "Scenario Matrix", "structural_cost", 2,
            ))
        elif rec_v["cost_drag_pct"] > 25.0:
            cons.append(_fact(
                f"Cost wall is heavy (fees, spread and decay are {rec_v['cost_drag_pct']:.0f}% of the gain on a 1σ move).",
                "Scenario Matrix", "structural_cost", 4,
            ))

    if not pros:
        pros.append(_fact(
            f"Clean defined-risk sizing available on {symbol}; no system rule confirms directional edge.",
            "System Honesty", "market_context", 1,
        ))
    if not cons:
        cons.append(_fact(
            "No registered single-name directional signal clears costs reliably; treat as discretionary sizing.",
            "Research Ledger", "research_ledger", 2,
        ))

    pros.sort(key=lambda x: -x["weight"])
    cons.sort(key=lambda x: -x["weight"])
    return {"for_side": pros[:4], "against_side": cons[:4]}


def build_steelman_redteam_crypto(
    *,
    direction: str,
    sim_result: Mapping[str, Any],
    analogues: Mapping[str, Any],
) -> Dict[str, Any]:
    """Extract top facts FOR and AGAINST a crypto directional idea from `trade_lab` + L2 walls + analogues."""
    want_lean = "long" if direction == "bull" else "short"
    opp_lean = "short" if want_lean == "long" else "long"
    pros: List[Dict[str, Any]] = []
    cons: List[Dict[str, Any]] = []

    p = sim_result["primary"]
    pl = p["plan"]
    rq = p["required_edge"]

    for pil in (sim_result.get("compass") or {}).get("pillars") or []:
        lean = pil.get("lean")
        item = _fact(f"{pil['label']}: {pil['value']} — {pil['detail']}", "Evidence Compass", str(pil["evidence_tag"]), 3)
        if lean == want_lean:
            pros.append(item)
        elif lean == opp_lean:
            cons.append(item)

    if rq.get("funding_is_tailwind"):
        pros.append(_fact(
            f"Funding tailwind: you earn ~${abs(float(rq['funding_cost_usd'])):,.2f} over {pl['hold_hours']:.0f}h at today's rate.",
            "Hyperliquid Funding", "structural_cost", 4,
        ))
    elif float(rq.get("funding_cost_usd") or 0.0) > 0.0:
        cons.append(_fact(
            f"Funding headwind: you pay ~${float(rq['funding_cost_usd']):,.2f} over {pl['hold_hours']:.0f}h before price moves.",
            "Hyperliquid Funding", "structural_cost", 3,
        ))

    if pl.get("liq_trap"):
        cons.append(_fact(
            f"LIQ TRAP: {pl['leverage']:.1f}x leverage puts liquidation too close to your stop (max safe {pl['max_safe_leverage']:.1f}x).",
            "Margin Engine", "hard_risk", 5,
        ))

    # L2 Order Book Walls, Spoof Risk & Air-Pockets (execution intelligence only — never alters odds)
    ob = sim_result.get("orderbook") or {}
    if ob.get("available"):
        for hz in (ob.get("hazards") or [])[:3]:
            wt = 5 if hz.get("severity") == "high" else 4
            cons.append(_fact(str(hz.get("detail") or hz.get("title") or ""), "Hyperliquid L2 Book", "l2_execution", wt))
        alo = ob.get("maker_alo_suggestion")
        if isinstance(alo, Mapping) and alo.get("basis") == "structural_shelf":
            pros.append(_fact(str(alo.get("note") or ""), "Hyperliquid L2 Book", "l2_execution", 3))

    be_fav = rq.get("breakeven_favorable_drift_pct")
    if isinstance(be_fav, (int, float)) and math.isfinite(be_fav) and be_fav > 0.025:
        cons.append(_fact(
            f"Requires {be_fav * 100:+.1f}% favorable drift over {pl['hold_hours']:.0f}h just to reach $0 EV.",
            "Required Edge Solver", "structural_cost", 3,
        ))

    if analogues.get("available"):
        summ = analogues["summary"]
        hit = float(summ["favorable_hit_rate"])
        wick = summ.get("stop_wick_rate")
        if hit >= 0.55 or hit <= 0.45:                      # near a coin flip it argues for neither side
            (pros if hit >= 0.55 else cons).append(_fact(
                f"Closest {analogues['n_found']} historical regimes: {hit * 100:.0f}% finished in your direction "
                f"(median {float(summ['median_favorable_ret']) * 100:+.1f}%).",
                "Historical Analogues", "historical_context", 2,
            ))
        if wick is not None and wick >= 0.45:
            cons.append(_fact(
                f"{wick * 100:.0f}% of similar past windows wicked your stop before exit.",
                "Historical Analogues", "stop_noise", 3,
            ))

    if not pros:
        pros.append(_fact(
            "Exact stop, liquidation rail, and bounded dollar risk are clearly defined before entry.",
            "Trade Lab", "market_context", 1,
        ))
    cons.append(_fact(
        "No directional crypto perp rule has proven modern out-of-sample alpha; size conservatively.",
        "Research Ledger", "research_ledger", 2,
    ))

    pros.sort(key=lambda x: -x["weight"])
    cons.sort(key=lambda x: -x["weight"])
    return {"for_side": pros[:4], "against_side": cons[:4]}


# ── Walk-Away Limit Ladder & Broker Order Ticket ──────────────────────────


def _build_gate_ladder(
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    spot_px: float,
    selected_vehicle: Mapping[str, Any],
    orderbook_analysis: Optional[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Return a structured 3-step Walk-Away Limit Ladder for options, shares, or crypto."""
    existing = selected_vehicle.get("walk_away_ladder")
    if isinstance(existing, Mapping) and existing.get("available"):
        return dict(existing)

    is_bull = direction == "bull"
    veh_id = str(selected_vehicle.get("id") or "")
    k_val = calibrated_limit_k()

    if veh_id == "deribit_option":
        return {
            "available": False, "structure": f"{symbol} {selected_vehicle.get('name') or veh_id}", "is_credit": False,
            "calibrated_k": round(k_val, 3), "quote_source": "deribit", "p_mid": None, "p_step25": None, "p_walk": None,
            "p_cross": None, "half_spread": None, "step1_label": "No bid and ask on Deribit right now",
            "step2_label": "Wait for a two-sided quote", "abort_label": "No limit price without a two-sided quote",
            "never_chase_warning": False,
        }

    if asset_class == "crypto":
        alo = (orderbook_analysis or {}).get("maker_alo_suggestion") if orderbook_analysis else None
        alo_px = float(alo["suggested_px"]) if isinstance(alo, Mapping) and alo.get("suggested_px") else spot_px
        best_b = (orderbook_analysis or {}).get("best_bid") if orderbook_analysis else None
        best_a = (orderbook_analysis or {}).get("best_ask") if orderbook_analysis else None
        p_mid = float(alo_px)
        p_step2 = float(best_b if (is_bull and best_b) else best_a if ((not is_bull) and best_a) else spot_px)
        p_walk = spot_px * (1.0015 if is_bull else 0.9985)
        action = "BUY" if is_bull else "SELL"
        return {
            "available": True,
            "structure": f"{symbol} {selected_vehicle.get('name') or veh_id}",
            "is_credit": not is_bull,
            "calibrated_k": round(k_val, 3),
            "quote_source": "hyperliquid_l2" if (orderbook_analysis and orderbook_analysis.get("available")) else "mark_px",
            "p_mid": p_mid,
            "p_step25": p_step2,
            "p_walk": p_walk,
            "p_cross": spot_px * (1.0025 if is_bull else 0.9975),
            "half_spread": abs(p_walk - p_mid),
            "step1_label": (
                f"Step 1 (Maker ALO): Post {action} LIMIT @ {_fmt_px(p_mid)}"
                + (" (ahead of structural shelf)" if isinstance(alo, Mapping) and alo.get("basis") == "structural_shelf" else " (passive touch)")
            ),
            "step2_label": f"Step 2 (Re-quote): Re-post Maker ALO @ {_fmt_px(p_step2)} (best {'bid' if is_bull else 'ask'})",
            "abort_label": f"HARD ABORT: Cancel if price moves past {_fmt_px(p_walk)} (never market-chase)",
            "never_chase_warning": False,
        }

    # Equity shares or theoretical option fallback
    if is_option_vehicle_id(veh_id):
        mid_opt = float(selected_vehicle.get("mid") or 0.0)
        if mid_opt > 0.0:
            est_cross = max(0.01, mid_opt - 0.05) if selected_vehicle.get("is_credit") else mid_opt + 0.05
            lad = build_walk_away_ladder(
                structure=f"{symbol} {selected_vehicle.get('name') or veh_id}",
                is_credit=bool(selected_vehicle.get("is_credit")),
                p_mid=mid_opt,
                p_cross=est_cross,
                max_concession_k=k_val,
            )
            out = dataclasses.asdict(lad)
            out["available"] = True
            out["calibrated_k"] = round(k_val, 3)
            out["quote_source"] = str(selected_vehicle.get("quote_source") or "theoretical_bs")
            return out

    # Shares: tight limit band (+0.05% step 2, +0.20% hard abort)
    action = "BUY" if is_bull else "SELL SHORT"
    p_mid = spot_px
    p_step2 = spot_px * (1.0008 if is_bull else 0.9992)
    p_walk = spot_px * (1.0025 if is_bull else 0.9975)
    return {
        "available": True,
        "structure": f"{symbol} {selected_vehicle.get('name') or 'Shares'}",
        "is_credit": not is_bull,
        "calibrated_k": round(k_val, 3),
        "quote_source": "equity_ohlcv",
        "p_mid": round(p_mid, 2),
        "p_step25": round(p_step2, 2),
        "p_walk": round(p_walk, 2),
        "p_cross": round(p_walk, 2),
        "half_spread": round(abs(p_walk - p_mid), 3),
        "step1_label": f"Step 1 (0-3m): Post {action} LIMIT @ ${p_mid:.2f} (last/mid)",
        "step2_label": f"Step 2 (3-6m): Step to ${p_step2:.2f} (<=8 bps concession)",
        "abort_label": f"HARD ABORT: Cancel if not filled by ${p_walk:.2f} (<=25 bps cap)",
        "never_chase_warning": False,
    }


def build_broker_order_ticket(
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    broker: str,
    selected_vehicle: Mapping[str, Any],
    ladder: Mapping[str, Any],
    stop_px: float,
    target_px: Optional[float],
    exit_date: str,
    max_loss_usd: float,
) -> Dict[str, Any]:
    """Build a clean, copyable Broker Order Ticket formatted for Wealthsimple / IBKR / Hyperliquid."""
    veh_id = str(selected_vehicle.get("id") or "")
    is_bull = direction == "bull"
    venue = (
        ("Deribit" if veh_id == "deribit_option" else "Hyperliquid")
        if asset_class == "crypto"
        else ("Wealthsimple USD" if "wealthsimple" in str(broker or "").lower() else "IBKR Canada")
    )

    lines: List[str] = [f"=== ORDER TICKET ({venue}) ==="]
    walk_px = float(ladder["p_walk"]) if ladder.get("p_walk") is not None else None
    entry_ref_px = float(ladder["p_mid"]) if ladder.get("p_mid") is not None else None
    gtc_tp50_limit_px: Optional[float] = None
    stop_limit_trigger_px: Optional[float] = None
    stop_limit_px: Optional[float] = None
    exit_21dte_date: Optional[str] = None

    fields: Dict[str, Any] = {
        "venue": venue,
        "symbol": symbol,
        "asset_class": asset_class,
        "direction": "LONG / BULL" if is_bull else "SHORT / BEAR",
        "vehicle_id": veh_id,
        "vehicle_name": str(selected_vehicle.get("name") or veh_id),
        "step1_limit_px": ladder.get("p_mid"),
        "step2_limit_px": ladder.get("p_step25"),
        "hard_abort_px": walk_px,
        "walk_away_limit_px": walk_px,
        "stop_px": stop_px,
        "target_px": target_px,
        "exit_date": exit_date,
        "max_loss_usd": max_loss_usd,
    }

    if veh_id == "deribit_option":
        # A coin option is always bought here, for a call and for a put, and priced as the option, never as the coin.
        strike, qty = selected_vehicle.get("strike"), selected_vehicle.get("qty")
        ot = str(selected_vehicle.get("opt_type") or ("call" if is_bull else "put")).upper()
        occ = selected_vehicle.get("contract")
        ref, fwd = selected_vehicle.get("mid"), selected_vehicle.get("forward_px")
        if isinstance(ref, (int, float)) and float(ref) > 0:
            gtc_tp50_limit_px = round(float(ref) * 1.50, 2)
        fields.update({"contract": occ, "strike": strike, "opt_type": ot, "contracts": qty, "quote_source": "deribit"})
        lines.append(f"Contract:   BUY TO OPEN {float(qty or 0.0):g} {symbol} of {occ or f'{strike} {ot}'}")
        b_v, a_v = selected_vehicle.get("bid"), selected_vehicle.get("ask")
        if isinstance(b_v, (int, float)) and isinstance(a_v, (int, float)):
            lines.append(f"Quote:      Bid ${float(b_v):,.2f} / Ask ${float(a_v):,.2f} per 1 {symbol}")
            if isinstance(fwd, (int, float)) and float(fwd) > 0:
                lines.append(
                    f"In {symbol}:     Bid {float(b_v) / float(fwd):.4f} / Ask {float(a_v) / float(fwd):.4f} "
                    f"(Deribit takes the order in {symbol}: divide a US$ price by {_fmt_px(float(fwd))})"
                )
        else:
            lines.append("Quote:      No bid and ask right now. Read the price on Deribit before ordering.")
    elif asset_class == "crypto":
        side_word = "LONG" if is_bull else "SHORT"
        ntl = float(selected_vehicle.get("notional_usd") or selected_vehicle.get("capital_required_usd") or 0.0)
        lev = float(selected_vehicle.get("leverage") or 1.0)
        qty = selected_vehicle.get("qty")
        margin = float(selected_vehicle.get("margin_usd") or selected_vehicle.get("capital_required_usd") or 0.0)
        mode = str(selected_vehicle.get("order_mode") or "maker_alo").upper()
        if entry_ref_px is not None and target_px is not None:
            gtc_tp50_limit_px = round(entry_ref_px + 0.5 * (target_px - entry_ref_px), 4)
        stop_limit_trigger_px = round(stop_px, 4)
        stop_limit_px = round(stop_px * (0.995 if is_bull else 1.005), 4)
        fields.update({"notional_usd": ntl, "leverage": lev, "qty": qty, "margin_usd": margin, "order_mode": mode})
        lines.append(f"Asset:      {symbol}-PERP ({side_word}) · {lev:.1f}x ISOLATED" if veh_id == "hl_perp" else f"Asset:      {symbol} ({selected_vehicle.get('name')})")
        lines.append(f"Size:       Notional ${ntl:,.0f} (Margin ${margin:,.0f}" + (f", Qty {float(qty):.4g})" if qty else ")"))
        lines.append(f"Order Type: {mode} (Post-Only Limit)")
    elif veh_id == "long_option_90d" or veh_id.startswith("rank_long_"):
        exp = str(selected_vehicle.get("expiration") or f"~{selected_vehicle.get('dte', 90)} DTE")
        strike = selected_vehicle.get("strike")
        ot = str(selected_vehicle.get("opt_type") or ("call" if is_bull else "put")).upper()
        n_c = int(selected_vehicle.get("contracts") or 1)
        occ = selected_vehicle.get("contract")
        qsrc = str(selected_vehicle.get("quote_source") or "theoretical_bs")
        k_txt = f"${float(strike):g}" if isinstance(strike, (int, float)) else "ATM"
        ref_deb = selected_vehicle.get("mid") or entry_ref_px
        if isinstance(ref_deb, (int, float)) and float(ref_deb) > 0:
            gtc_tp50_limit_px = round(float(ref_deb) * 1.50, 2)
            stop_limit_trigger_px = round(float(ref_deb) * 0.55, 2)
            stop_limit_px = round(max(0.05, float(ref_deb) * 0.50), 2)
        fields.update({"contract": occ, "expiration": exp, "strike": strike, "opt_type": ot, "contracts": n_c, "quote_source": qsrc})
        lines.append(f"Contract:   BUY TO OPEN {n_c}x {symbol} {exp} {k_txt} {ot}" + (f" [{occ}]" if occ else ""))
        b_v, a_v = selected_vehicle.get("bid"), selected_vehicle.get("ask")
        lines.append(
            f"Quote Src:  {qsrc.upper()}"
            + (f" (Bid ${float(b_v):.2f} / Ask ${float(a_v):.2f})" if isinstance(b_v, (int, float)) and isinstance(a_v, (int, float)) else "")
        )
    elif veh_id == "debit_vertical" or veh_id.startswith("rank_debit_"):
        exp = str(selected_vehicle.get("expiration") or f"~{selected_vehicle.get('dte', 45)} DTE")
        kl = selected_vehicle.get("long_strike")
        ks = selected_vehicle.get("short_strike")
        ot = str(selected_vehicle.get("opt_type") or ("call" if is_bull else "put")).upper()
        n_c = int(selected_vehicle.get("contracts") or 1)
        qsrc = str(selected_vehicle.get("quote_source") or "theoretical_bs")
        m_v, a_v = selected_vehicle.get("mid"), selected_vehicle.get("ask")
        ref_deb = m_v or entry_ref_px
        if isinstance(ref_deb, (int, float)) and float(ref_deb) > 0:
            gtc_tp50_limit_px = round(float(ref_deb) * 1.50, 2)
            stop_limit_trigger_px = round(float(ref_deb) * 0.55, 2)
            stop_limit_px = round(max(0.05, float(ref_deb) * 0.50), 2)
        sp_txt = (
            f"{float(kl):g}/{float(ks):g}"
            if isinstance(kl, (int, float)) and isinstance(ks, (int, float))
            else "ATM/OTM"
        )
        fields.update({"expiration": exp, "long_strike": kl, "short_strike": ks, "opt_type": ot, "contracts": n_c, "quote_source": qsrc})
        lines.append(f"Spread:     BUY {n_c}x {symbol} {exp} {sp_txt} {ot} DEBIT VERTICAL [TAXABLE_ONLY]")
        lines.append(
            f"Quote Src:  {qsrc.upper()}"
            + (f" (Mid ${float(m_v):.2f} / Natural ${float(a_v):.2f})" if isinstance(m_v, (int, float)) and isinstance(a_v, (int, float)) else "")
        )
    elif veh_id == "bull_put_spread" or veh_id.startswith("rank_credit_") or bool(selected_vehicle.get("is_credit")):
        exp = str(selected_vehicle.get("expiration") or f"~{selected_vehicle.get('dte', 90)} DTE")
        ks = selected_vehicle.get("short_strike")
        kl = selected_vehicle.get("long_strike")
        ot = str(selected_vehicle.get("opt_type") or "put").upper()
        ot_ch = "P" if ot.startswith("P") else "C"
        spread_lbl = "BULL PUT CREDIT" if ot_ch == "P" else "BEAR CALL CREDIT"
        n_c = int(selected_vehicle.get("contracts") or 1)
        qsrc = str(selected_vehicle.get("quote_source") or "archived_chain")
        b_v, m_v = selected_vehicle.get("credit_cross"), selected_vehicle.get("credit_mid")
        ref_cr = m_v or selected_vehicle.get("entry_credit") or entry_ref_px
        if isinstance(ref_cr, (int, float)) and float(ref_cr) > 0:
            gtc_tp50_limit_px = round(max(0.05, float(ref_cr) * 0.50), 2)
            stop_limit_trigger_px = round(float(ref_cr) * 2.00, 2)
            stop_limit_px = round(float(ref_cr) * 2.15, 2)
        if len(exp) >= 10:
            try:
                exit_21dte_date = (dt.date.fromisoformat(exp[:10]) - dt.timedelta(days=21)).isoformat()
            except ValueError:
                exit_21dte_date = None
        sp_txt = (
            f"{float(ks):g}/{float(kl):g}{ot_ch}"
            if isinstance(ks, (int, float)) and isinstance(kl, (int, float))
            else "OTM/WING"
        )
        fields.update({"expiration": exp, "short_strike": ks, "long_strike": kl, "opt_type": ot, "contracts": n_c, "quote_source": qsrc})
        lines.append(f"Spread:     SELL {n_c}x {symbol} {exp} {sp_txt} {spread_lbl} [TAXABLE_ONLY]")
        lines.append(
            f"Quote Src:  {qsrc.upper()}"
            + (f" (Natural Credit ${float(b_v):.2f} / Mid ${float(m_v):.2f})" if isinstance(b_v, (int, float)) and isinstance(m_v, (int, float)) else "")
        )
        if veh_id == "bull_put_spread" or selected_vehicle.get("is_o1_rule"):
            lines.append("Manage:     TP50 or 21 DTE exit · Log attempt + 5m markout via `opt lab log-fill` / `opt lab log-markout`")
    else:
        qty_sh = selected_vehicle.get("shares_qty")
        cap = float(selected_vehicle.get("capital_required_usd") or 0.0)
        if entry_ref_px is not None:
            gtc_tp50_limit_px = (
                round(entry_ref_px + 0.5 * (target_px - entry_ref_px), 2)
                if target_px is not None
                else round(entry_ref_px * (1.05 if is_bull else 0.95), 2)
            )
        stop_limit_trigger_px = round(stop_px, 2)
        stop_limit_px = round(stop_px * (0.995 if is_bull else 1.005), 2)
        fields.update({"shares_qty": qty_sh, "notional_usd": cap})
        lines.append(f"Order:      {'BUY' if is_bull else 'SELL SHORT'} {float(qty_sh or 0.0):.2f} sh {symbol} (~${cap:,.0f})")

    fields.update({
        "gtc_tp50_limit_px": gtc_tp50_limit_px,
        "stop_limit_trigger_px": stop_limit_trigger_px,
        "stop_limit_px": stop_limit_px,
        "exit_21dte_date": exit_21dte_date,
    })

    lines.append(f"Step 1:     {ladder.get('step1_label', _fmt_px(ladder.get('p_mid')))}")
    lines.append(f"Step 2:     {ladder.get('step2_label', _fmt_px(ladder.get('p_step25')))}")
    lines.append(f"Walk-Away:  {ladder.get('abort_label', _fmt_px(walk_px))}")
    if gtc_tp50_limit_px is not None:
        if veh_id == "bull_put_spread" or veh_id.startswith("rank_credit_") or bool(selected_vehicle.get("is_credit")):
            lines.append(f"GTC TP 50%: BUY TO CLOSE @ LIMIT ${gtc_tp50_limit_px:.2f} GTC (broker-native 50% profit capture)")
        elif is_option_vehicle_id(veh_id):
            lines.append(f"GTC TP 50%: SELL TO CLOSE @ LIMIT ${gtc_tp50_limit_px:.2f} GTC (+50% profit target)")
        elif asset_class == "crypto":
            lines.append(f"GTC TP 50%: Reduce-Only LIMIT @ {_fmt_px(gtc_tp50_limit_px)} (50% target scale-out)")
        else:
            lines.append(f"GTC TP 50%: {'SELL' if is_bull else 'BUY TO COVER'} LIMIT @ ${gtc_tp50_limit_px:.2f} GTC (50% target scale-out)")
    if stop_limit_trigger_px is not None and stop_limit_px is not None:
        if veh_id == "bull_put_spread" or veh_id.startswith("rank_credit_") or bool(selected_vehicle.get("is_credit")):
            lines.append(
                f"Stop-Limit: Trigger ${stop_limit_trigger_px:.2f} / Limit ${stop_limit_px:.2f} GTC "
                f"(2x credit cap; underlying invalidation {_fmt_px(stop_px)})"
            )
        elif is_option_vehicle_id(veh_id):
            lines.append(
                f"Stop-Limit: Option Trigger ${stop_limit_trigger_px:.2f} / Limit ${stop_limit_px:.2f} GTC "
                f"(underlying invalidation {_fmt_px(stop_px)})"
            )
        else:
            lines.append(
                f"Stop-Limit: Trigger {_fmt_px(stop_limit_trigger_px)} / Limit {_fmt_px(stop_limit_px)} GTC "
                "(0.5% collar prevents market-stop overshoot)"
            )
    else:
        lines.append(f"Stop Loss:  {_fmt_px(stop_px)} (underlying invalidation)")
    if target_px is not None:
        lines.append(f"Target:     {_fmt_px(target_px)}")
    time_line = f"Time Exit:  {exit_date}"
    if exit_21dte_date:
        time_line += f" (21-DTE close: {exit_21dte_date})"
    lines.append(f"{time_line} · Pre-accepted Max Loss: ${max_loss_usd:,.0f}")

    fields["plain_text"] = "\n".join(lines)
    return fields


# ── 4-Check Pre-Buy Survival Gate ─────────────────────────────────────────


def evaluate_prebuy_gate(
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    spot_px: float,
    stop_px: float,
    target_px: Optional[float],
    horizon_days: float,
    risk_usd: float,
    equity_usd: float,
    selected_vehicle: Mapping[str, Any],
    all_vehicles: Sequence[Mapping[str, Any]],
    spread_or_slip_bps: Optional[float],
    execution_window_note: str,
    execution_window_bad: bool = False,
    catalyst_block: bool = False,
    catalyst_warn: bool = False,
    catalyst_note: str = "No imminent binary event flagged.",
    liq_trap: bool = False,
    shock_10_pct_equity: Optional[float] = None,
    asof_date: Optional[dt.date] = None,
    open_heat_usd: float = 0.0,
    max_portfolio_heat_pct: Optional[float] = None,
    tilt_status: Optional[Mapping[str, Any]] = None,
    walk_away_ladder: Optional[Mapping[str, Any]] = None,
    orderbook_analysis: Optional[Mapping[str, Any]] = None,
    broker: str = "wealthsimple_usd",
    evidence: Optional[Mapping[str, Any]] = None,
    history_odds: Optional[Mapping[str, Any]] = None,
    market_vs_model: Optional[float] = None,
    book_impact: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Run the 4-check Pre-Buy Survival Gate plus the Tested Edge check; return verdict, Walk-Away Ladder & Ticket.

    `evidence` is `src.decision_hub.evidence.check_idea(...)` for this exact idea. PROCEED needs it green: a
    VALIDATED or LEAD rule matching the asset, symbol, side and vehicle, on a desk that may hold real money.
    Anything less is PAPER_ONLY. `None` means no registered test covers the idea. `pass_count` and
    `total_checks` count the four survival checks only (the journal's Process Score is defined over them).
    """
    checks: List[Dict[str, Any]] = []
    odds_brakes: List[Dict[str, Any]] = []
    veh_id = str(selected_vehicle.get("id") or "")
    is_option = is_option_vehicle_id(veh_id)
    is_credit_spread = (
        bool(selected_vehicle.get("is_credit"))
        or veh_id in ("bull_put_spread", "credit_spread")
        or veh_id.startswith("rank_credit_")
    )

    # Calibrated Odds pre-trade brakes (never fabricates odds; active only when history_odds / vol ratio exists)
    ho = history_odds if (isinstance(history_odds, Mapping) and history_odds.get("available", True)) else None
    ho_trade = ho.get("trade") if isinstance(ho, Mapping) and isinstance(ho.get("trade"), Mapping) else None
    p_stop_touched: Optional[float] = None
    p_liq_odds: Optional[float] = None
    liq_before_stop = False
    noise_floor_frac: Optional[float] = None
    max_safe_lev_odds: Optional[float] = None

    if ho is not None:
        side_key = "long" if direction == "bull" else "short"
        ns_map = ho.get("noise_stop")
        if isinstance(ns_map, Mapping) and ns_map.get(side_key) is not None:
            try:
                noise_floor_frac = float(ns_map[side_key])
            except (TypeError, ValueError):
                noise_floor_frac = None
        if ho_trade is not None:
            if ho_trade.get("p_stop_touched") is not None:
                try:
                    p_stop_touched = float(ho_trade["p_stop_touched"])
                except (TypeError, ValueError):
                    p_stop_touched = None
            if ho_trade.get("p_liq") is not None:
                try:
                    p_liq_odds = float(ho_trade["p_liq"])
                except (TypeError, ValueError):
                    p_liq_odds = None
            liq_before_stop = bool(ho_trade.get("liq_before_stop"))
        lev_tables = ho.get("leverage")
        if isinstance(lev_tables, Sequence):
            for tbl in lev_tables:
                if isinstance(tbl, Mapping) and tbl.get("side") == side_key:
                    msl = tbl.get("max_safe_leverage")
                    if msl is not None:
                        try:
                            max_safe_lev_odds = float(msl)
                        except (TypeError, ValueError):
                            pass

    # Brake (a): stop sits inside weekly noise (p_stop_touched >= 40%)
    if p_stop_touched is not None and p_stop_touched >= 0.40:
        nf_txt = f" (1-in-5 noise floor is {noise_floor_frac * 100:.1f}% away)" if noise_floor_frac is not None else ""
        odds_brakes.append({
            "code": "STOP_IN_NOISE",
            "level": "red" if p_stop_touched >= 0.60 else "amber",
            "metric": round(p_stop_touched, 4),
            "threshold": 0.40,
            "headline": f"Stop sits inside weekly noise ({p_stop_touched * 100:.0f}% touch chance >= 40%)",
            "detail": f"Calibrated GARCH odds estimate a {p_stop_touched * 100:.0f}% chance of getting stopped out by normal swings{nf_txt}. Widen stop and reduce size.",
        })

    # Brake (b): crypto leverage liquidation > 5% or liquidation before stop
    crypto_liq_brake_red = False
    if asset_class == "crypto" and veh_id == "hl_perp":
        if liq_before_stop:
            crypto_liq_brake_red = True
            safe_txt = f" Max safe leverage <= {max_safe_lev_odds:g}x." if max_safe_lev_odds is not None else ""
            odds_brakes.append({
                "code": "CRYPTO_LIQ_BEFORE_STOP",
                "level": "red",
                "metric": round(p_liq_odds, 4) if p_liq_odds is not None else None,
                "threshold": 0.05,
                "headline": "Liquidation triggers BEFORE your stop",
                "detail": f"Isolated liquidation sits inside your stop distance — you get liquidated instead of stopped.{safe_txt}",
            })
        elif p_liq_odds is not None and p_liq_odds > 0.05:
            crypto_liq_brake_red = True
            safe_txt = f" Cut leverage to <= {max_safe_lev_odds:g}x to stay under 5%." if max_safe_lev_odds is not None else " Lower leverage."
            odds_brakes.append({
                "code": "CRYPTO_LIQ_RISK",
                "level": "red",
                "metric": round(p_liq_odds, 4),
                "threshold": 0.05,
                "headline": f"Liquidation risk too high ({p_liq_odds * 100:.1f}% > 5% cap)",
                "detail": f"Calibrated Crypto Odds put liquidation probability at {p_liq_odds * 100:.1f}% over this window.{safe_txt}",
            })

    # Brake (c): short-vol credit spread staged while options are cheap vs calibrated GARCH vol (< 1.15x)
    cheap_vol_short_level: Optional[str] = None
    if is_credit_spread and market_vs_model is not None and math.isfinite(float(market_vs_model)):
        mvm = float(market_vs_model)
        if mvm < 1.15:
            cheap_vol_short_level = "red" if mvm < 1.00 else "amber"
            odds_brakes.append({
                "code": "CHEAP_VOL_SHORT",
                "level": cheap_vol_short_level,
                "metric": round(mvm, 3),
                "threshold": 1.15,
                "headline": f"Short-vol credit spread priced cheap ({mvm:.2f}x < 1.15x GARCH vol)",
                "detail": (
                    f"Option-implied 80% range is only {mvm:.2f}x calibrated GARCH swings (typical SPY premium ~1.29x; "
                    "minimum 1.15x required for short-vol edge). Avoid selling cheap options."
                ),
            })

    # 1. Cost Wall
    drag = float(selected_vehicle.get("cost_drag_pct") or 0.0)
    if drag <= 12.0:
        c_st, c_head = "green", f"Cost drag {drag:.1f}% of 1σ gain (clean)"
    elif drag <= 25.0:
        c_st, c_head = "amber", f"Cost drag {drag:.1f}% of 1σ gain (moderate)"
    else:
        c_st, c_head = "red", f"Cost wall breached ({drag:.0f}% eaten by friction/decay)"
    trading = float(selected_vehicle.get("cost_usd") or 0.0)
    given_up = max(trading, -float(selected_vehicle.get("chop_loss_usd") or 0.0), 0.0)      # what `cost_drag` divides
    quoted_option = asset_class == "equity" and bool(selected_vehicle.get("opt_type")) and bool(selected_vehicle.get("is_real_quote"))
    hold_days = max(1, int(round(horizon_days)))
    c_detail = (
        (f"To compare the choices: with patient limit fills and {hold_days} calendar day{'' if hold_days == 1 else 's'} of decay, "
         f"standing still gives up ${given_up:,.2f}" if quoted_option else f"If the price stands still this gives up ${given_up:,.2f}")
        + (f" (${trading:,.2f} of it to trade, the rest time decay)" if given_up > trading + 0.005 else "")
        + f"; a 1σ move in its favour makes ${float(selected_vehicle.get('right_1sd_usd') or 0.0):,.2f}."
        + (" The figures at the top pay the full spread and count from the day of the quote." if quoted_option else "")
    )
    if cheap_vol_short_level == "red":
        c_st = "red"
        c_head = f"Cheap short-vol ({float(market_vs_model or 0.0):.2f}x < 1.00x GARCH vol)"
        c_detail = f"Options priced below calibrated GARCH swings ({float(market_vs_model or 0.0):.2f}x vs 1.15x short-vol floor). {c_detail}"
    elif cheap_vol_short_level == "amber":
        if c_st == "green":
            c_st = "amber"
            c_head = f"Thin short-vol premium ({float(market_vs_model or 0.0):.2f}x < 1.15x GARCH)"
        c_detail = f"Option vol ratio {float(market_vs_model or 0.0):.2f}x is below 1.15x short-vol brake. {c_detail}"
    checks.append({
        "id": "cost_wall",
        "label": "Cost Wall",
        "status": c_st,
        "headline": c_head,
        "detail": c_detail,
    })

    # 2. Execution Timing & Liquidity (with real option spread tiers + crypto L2 wall/air-pocket hazards)
    e_detail_parts: List[str] = [execution_window_note] if execution_window_note else []
    if execution_window_bad:
        e_st, e_head = "red", "Poor liquidity window right now"
    elif spread_or_slip_bps is None:
        e_st, e_head = "amber", (
            "Theoretical option quote — real bid/ask spread unavailable"
            if is_option
            else "Live spread / order book unavailable"
        )
    elif (veh_id == "bull_put_spread" or bool(selected_vehicle.get("is_credit"))) and selected_vehicle.get("friction_pct") is not None:
        fric_pct = float(selected_vehicle["friction_pct"]) * 100.0
        if fric_pct <= 12.0:
            e_st, e_head = "green", f"Tight credit-spread friction ({fric_pct:.1f}% of credit)"
        elif fric_pct <= 25.0:
            e_st, e_head = "amber", f"Moderate credit-spread friction ({fric_pct:.1f}% of credit — use k<=0.35 ladder)"
        else:
            e_st, e_head = "red", f"Wide credit-spread friction ({fric_pct:.1f}% of credit > 25% cap)"
    elif is_option:
        sp_pct = spread_or_slip_bps / 100.0
        if spread_or_slip_bps <= 200.0:
            e_st, e_head = "green", f"Tight option spread ({sp_pct:.2f}% / {spread_or_slip_bps:.0f} bps)"
        elif spread_or_slip_bps <= 600.0:
            e_st, e_head = "amber", f"Moderate option spread ({sp_pct:.2f}% / {spread_or_slip_bps:.0f} bps — use ladder)"
        else:
            e_st, e_head = "red", f"Wide option spread ({sp_pct:.2f}% / {spread_or_slip_bps:.0f} bps)"
    else:
        if spread_or_slip_bps <= 10.0:
            e_st, e_head = "green", f"Tight execution (~{spread_or_slip_bps:.1f} bps)"
        elif spread_or_slip_bps <= 25.0:
            e_st, e_head = "amber", f"Moderate spread/slippage (~{spread_or_slip_bps:.1f} bps — use limit)"
        else:
            e_st, e_head = "red", f"Wide spread/slippage (~{spread_or_slip_bps:.1f} bps)"

    if orderbook_analysis and orderbook_analysis.get("available"):
        ob_hazards = orderbook_analysis.get("hazards") or []
        if ob_hazards:
            high_hz = [h for h in ob_hazards if h.get("severity") == "high"]
            if high_hz:
                e_st = "red"
                e_head = f"{high_hz[0].get('title', 'Severe L2 liquidity hazard')}"
            elif e_st == "green":
                e_st = "amber"
                e_head = f"{e_head} · L2 wall/stop warning"
            e_detail_parts.append(" ".join(str(h.get("title") or "") for h in ob_hazards[:2]))

    checks.append({
        "id": "execution_liquidity",
        "label": "Timing & Liquidity",
        "status": e_st,
        "headline": e_head,
        "detail": " | ".join(p for p in e_detail_parts if p),
    })

    # 3. Catalyst & Regime Guard
    if catalyst_block:
        cat_st, cat_head = "red", "Binary catalyst / macro hold active"
    elif catalyst_warn:
        cat_st, cat_head = "amber", "Catalyst or regime caution"
    else:
        cat_st, cat_head = "green", "No imminent binary landmine"
    checks.append({
        "id": "catalyst_regime",
        "label": "Catalyst & Regime",
        "status": cat_st,
        "headline": cat_head,
        "detail": catalyst_note,
    })

    # 4. Pre-Accepted Max Loss, Total Portfolio Heat, Beta Shock & Tilt Circuit Breaker
    eq = max(1.0, float(equity_usd))
    max_loss = float(selected_vehicle.get("max_loss_usd") or risk_usd)
    risk_pct_eq = (max_loss / eq) * 100.0
    total_heat_usd = max(0.0, float(open_heat_usd)) + max_loss
    total_heat_pct = (total_heat_usd / eq) * 100.0
    heat_breach = max_portfolio_heat_pct is not None and total_heat_pct > float(max_portfolio_heat_pct) + 1e-9
    heat_near = max_portfolio_heat_pct is not None and total_heat_pct > 0.80 * float(max_portfolio_heat_pct)
    market_word = "stock" if asset_class == "equity" else "crypto"
    tfsa_blocked = bool(selected_vehicle.get("tfsa_blocked"))
    shock_txt = (
        f"; -10% {'SPY' if asset_class == 'equity' else 'BTC'} shock moves book {shock_10_pct_equity * 100:+.1f}%."
        if shock_10_pct_equity is not None
        else "."
    )
    heat_txt = (
        f" Open {market_word} risk with this trade ${total_heat_usd:,.0f} ({total_heat_pct:.1f}% of the account, limit {float(max_portfolio_heat_pct):.0f}%)"
        if max_portfolio_heat_pct is not None
        else ""
    )

    if tfsa_blocked:
        r_st, r_head = "red", "Blocked by CRA TFSA rule"
        r_det = str(selected_vehicle.get("tfsa_note") or "Not permitted in TFSA.")
    elif liq_trap or crypto_liq_brake_red:
        r_st = "red"
        if liq_before_stop:
            r_head = "Liquidation before stop (leverage too high)"
            r_det = "Isolated liquidation triggers before your stop distance. Cut leverage or switch to 1x spot."
        elif p_liq_odds is not None and p_liq_odds > 0.05:
            r_head = f"Liquidation risk {p_liq_odds * 100:.1f}% > 5% cap"
            r_det = (
                f"Calibrated Crypto Odds put liquidation odds at {p_liq_odds * 100:.1f}%"
                + (f" (max safe <= {max_safe_lev_odds:g}x)." if max_safe_lev_odds is not None else ".")
            )
        else:
            r_head = "Liquidation trap (leverage too high)"
            r_det = "Liquidation sits within 3 stop-distances of entry. Lower leverage or switch vehicle."
    elif heat_breach and max_portfolio_heat_pct is not None:
        r_st, r_head = "red", f"Too much open {market_word} risk: {total_heat_pct:.1f}% of your {market_word} account, limit {float(max_portfolio_heat_pct):.0f}%"
        r_det = (
            f"Open {market_word} risk ${open_heat_usd:,.0f} + this trade ${max_loss:,.0f} = ${total_heat_usd:,.0f}, "
            f"over {float(max_portfolio_heat_pct):.0f}% of ${eq:,.0f}{shock_txt}"
        )
    elif risk_pct_eq > 4.0:
        r_st, r_head = "red", f"Oversized ({risk_pct_eq:.1f}% of equity at risk)"
        r_det = f"Max loss ${max_loss:,.0f} exceeds {MAX_TRADE_RISK_FRAC:.0%} of ${eq:,.0f} account equity{shock_txt}"
    elif risk_pct_eq > 2.0 or heat_near or (shock_10_pct_equity is not None and shock_10_pct_equity <= -0.08):
        r_st, r_head = "amber", f"Elevated risk ({risk_pct_eq:.1f}% on this trade, {total_heat_pct:.1f}% on all {market_word} trades)" if max_portfolio_heat_pct is not None else f"Elevated risk ({risk_pct_eq:.1f}% of equity)"
        r_det = f"Max loss ${max_loss:,.0f}.{heat_txt}{shock_txt}"
    else:
        r_st, r_head = "green", f"Bounded loss (${max_loss:,.0f} = {risk_pct_eq:.2f}% of equity)"
        r_det = f"Inside strict risk discipline.{heat_txt}{shock_txt}"

    # Apply calibrated weekly noise-stop warning onto risk_budget (keeps total_checks=4)
    if p_stop_touched is not None and p_stop_touched >= 0.40:
        if r_st == "green":
            r_st = "amber"
            r_head = f"Stop in weekly noise ({p_stop_touched * 100:.0f}% touch)"
        r_det = f"{r_det} NOISE STOP: {p_stop_touched * 100:.0f}% touch odds (>=40%)."

    if isinstance(book_impact, Mapping) and book_impact.get("available"):
        m_usd = book_impact.get("marginal_bad_week_usd")
        if isinstance(m_usd, (int, float)) and math.isfinite(float(m_usd)):
            size = abs(float(m_usd))
            effect = f"adds about ${size:,.0f} to" if float(m_usd) >= 0 else f"takes about ${size:,.0f} off"
            r_det = f"{r_det} In a bad week (1 in 20) this trade {effect} what the whole book loses."

    # Tilt / Cooldown Circuit Breaker downgrade (never hides data; lets paper practice continue)
    tilt_triggered = bool(tilt_status and tilt_status.get("triggered"))
    if tilt_triggered and tilt_status is not None:
        t_reasons = " ".join(str(x) for x in (tilt_status.get("reasons") or []))
        if int(tilt_status.get("trigger_count") or 1) >= 2:
            if r_st != "red":
                r_st = "red"
                r_head = f"Tilt cooldown active ({r_head})"
        elif r_st == "green":
            r_st = "amber"
            r_head = f"Tilt warning ({r_head})"
        r_det = f"{r_det} TILT BREAKER: {t_reasons} Paper practice remains open."

    checks.append({
        "id": "risk_budget",
        "label": "Max Loss & Account",
        "status": r_st,
        "headline": r_head,
        "detail": r_det.strip(),
    })

    pass_count = sum(1 for c in checks if c["status"] == "green")
    total_survival = len(checks)
    reds = {c["id"] for c in checks if c["status"] == "red"}

    # 5. Tested Edge: is this exact idea a rule that passed a registered test, on a real-money desk?
    ev = dict(evidence) if evidence is not None else None
    if ev is not None and ev.get("ok_for_real_money"):
        ev_st, ev_head = "green", f"Tested edge: {ev.get('title', 'rule')} ({ev.get('status', '')})"
    elif ev is not None and ev.get("proven") and ev.get("matches"):
        ev_st, ev_head = "amber", f"Tested lead on a paper-only desk ({ev.get('status', '')})"
    else:
        ev_st, ev_head = "red", "No tested edge for this exact idea"
    ev_check = {
        "id": "evidence",
        "label": "Tested Edge",
        "status": ev_st,
        "headline": ev_head,
        "detail": str((ev or {}).get("reason") or "No registered test covers this idea."),
        "verdict_gate": True,
    }
    checks.append(ev_check)
    better = next(
        (
            v for v in all_vehicles
            if v["id"] != selected_vehicle["id"]
            and v.get("available")
            and not v.get("tfsa_blocked")
            and not v.get("liq_trap")
            and float(v.get("cost_drag_pct") or 100.0) <= 22.0
            and float(v.get("max_loss_usd") or 0.0) / eq <= MAX_TRADE_RISK_FRAC
            and (
                max_portfolio_heat_pct is None
                or (open_heat_usd + float(v.get("max_loss_usd") or 0.0)) / eq * 100.0 <= float(max_portfolio_heat_pct)
            )
        ),
        None,
    )

    if ("risk_budget" in reds or "cost_wall" in reds) and better is not None and not (tilt_triggered and int((tilt_status or {}).get("trigger_count") or 0) >= 2):
        verdict = "RESIZE_OR_SWITCH"
        headline = f"Switch to {better['name']} (clears cost/risk guardrails better than {selected_vehicle['name']})."
    elif "risk_budget" in reds or "cost_wall" in reds:
        verdict = "PASS"
        headline = (
            "Cooldown active — pause real-money entries and practice on paper until discipline resets."
            if (tilt_triggered and int((tilt_status or {}).get("trigger_count") or 0) >= 2)
            else "Skip it for now: it risks or costs more than your limits allow."
        )
    elif ev_st != "green":
        verdict = "PAPER_ONLY"
        headline = (
            "Paper only — a tested lead, but this desk trades paper only."
            if ev_st == "amber"
            else "Paper only — no registered test backs this exact idea. Practice it on paper; "
            "nothing measured says it earns."
        )
    elif "execution_liquidity" in reds or "catalyst_regime" in reds:
        verdict = "WAIT"
        headline = "Wait for better entry — liquidity window or imminent catalyst is working against you."
    else:
        verdict = "PROCEED"
        headline = f"Ready to stage with a disciplined limit order ({pass_count}/4 green checks)."

    ladder = (
        dict(walk_away_ladder)
        if isinstance(walk_away_ladder, Mapping) and walk_away_ladder.get("available")
        else _build_gate_ladder(
            asset_class=asset_class,
            symbol=symbol,
            direction=direction,
            spot_px=spot_px,
            selected_vehicle=selected_vehicle,
            orderbook_analysis=orderbook_analysis,
        )
    )
    today = asof_date or dt.date.today()
    exit_date = _exit_day(today, horizon_days, asset_class).isoformat()
    limit_px: Optional[float] = (
        float(ladder["p_walk"]) if ladder.get("p_walk") is not None
        else None if str(selected_vehicle.get("id")) == "deribit_option"
        else spot_px * (1.0025 if direction == "bull" else 0.9975)
    )

    ticket = build_broker_order_ticket(
        asset_class=asset_class,
        symbol=symbol,
        direction=direction,
        broker=broker,
        selected_vehicle=selected_vehicle,
        ladder=ladder,
        stop_px=stop_px,
        target_px=target_px,
        exit_date=exit_date,
        max_loss_usd=max_loss,
    )
    ticket["mode"] = "REAL" if verdict == "PROCEED" else ("PAPER" if verdict == "PAPER_ONLY" else "HOLD")
    if verdict == "PAPER_ONLY":
        banner = (
            "=== PAPER ONLY — not for real money: paper-only desk ==="
            if ev_st == "amber"
            else "=== PAPER ONLY — not for real money: no tested edge ==="
        )
        ticket["plain_text"] = banner + "\n" + str(ticket.get("plain_text") or "")

    return {
        "verdict": verdict,
        "headline": headline,
        "pass_count": pass_count,
        "total_checks": total_survival,
        "evidence_check": ev_check,
        "evidence": ev,
        "checks": checks,
        "odds_brakes": odds_brakes,
        "book_impact": dict(book_impact) if isinstance(book_impact, Mapping) else None,
        "market_vs_model": round(float(market_vs_model), 3) if isinstance(market_vs_model, (int, float)) and math.isfinite(float(market_vs_model)) else None,
        "suggested_vehicle_id": better["id"] if verdict == "RESIZE_OR_SWITCH" and better is not None else selected_vehicle["id"],
        "tilt_status": dict(tilt_status) if tilt_status is not None else None,
        "portfolio_heat": {
            "open_heat_usd": float(open_heat_usd),
            "candidate_risk_usd": max_loss,
            "total_heat_usd": total_heat_usd,
            "total_heat_pct": total_heat_pct,
            "max_portfolio_heat_pct": float(max_portfolio_heat_pct) if max_portfolio_heat_pct is not None else None,
            "breached": heat_breach,
        },
        "walk_away_ladder": ladder,
        "order_ticket": ticket,
        "walk_away_plan": {
            "symbol": symbol,
            "asset_class": asset_class,
            "direction": direction,
            "vehicle": selected_vehicle["name"],
            "walk_away_limit_px": limit_px,
            "invalidation_stop_px": stop_px,
            "target_px": target_px,
            "exit_date": exit_date,
            "max_loss_usd": max_loss,
            "rule": str(ladder.get("abort_label") or "Post a limit order at or better than the walk-away price. If price runs away, let it go."),
        },
    }


__all__ = [
    "OPTION_VEHICLE_IDS",
    "RANKED_OPTION_PREFIXES",
    "SPY_SHOCK_GRID",
    "build_broker_order_ticket",
    "build_steelman_redteam_crypto",
    "build_steelman_redteam_equity",
    "compute_equity_spy_stress",
    "estimate_spy_beta",
    "evaluate_prebuy_gate",
    "is_option_vehicle_id",
]
