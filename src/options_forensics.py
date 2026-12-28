"""Options Path Forensics (`src/options_forensics.py`).

Reconstructs closed option trade paths in `paper_trades.db` from archived
two-sided quotes in `data/chain_archive.db` (`chain_snapshots` and
`chain_followups`) without ever filling or interpolating missing quotes.

For each closed trade whose legs have archived quotes in window, computes:
  - Daily mark-to-market P&L path (`path_points`)
  - Maximum Favorable Excursion (`mfe_usd`, `mfe_pct`, `mfe_date`)
  - Maximum Adverse Excursion (`mae_usd`, `mae_pct`, `mae_date`)
  - Edge efficiency (`realized_pnl_usd / mfe_usd`) and profit giveback
  - Mechanical 50%-TP / 21-DTE counterfactual exit & dollar delta vs actual exit
  - Approximate step-by-step Delta, Gamma, Theta, Vega, and Residual P&L split

Strictly read-only; never modifies `paper_trades.db` or `chain_archive.db`, and
never compares split/dividend-adjusted `equity_ohlcv.db` closes raw against
option strikes (spot comes exclusively from the archived chain quote rows).
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from pathlib import Path
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.capital_risk import capital_at_risk_for_row
from src.paths import repo_path
from src.utils import bs_delta, bs_gamma, bs_theta, bs_vega, is_short_position

DEFAULT_PAPER_DB = "paper_trades.db"
DEFAULT_CHAIN_DB = "data/chain_archive.db"
DEFAULT_RFR = 0.045
TP_COUNTERFACTUAL_PCT = 0.50
DTE_COUNTERFACTUAL = 21

LegSpec = Tuple[float, str, int]  # (strike, opt_type, sign: +1 long / -1 short)
LegKey = Tuple[float, str]        # (rounded_strike, opt_type)


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        x = float(val)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _parse_iso_date(raw: Any) -> Optional[dt.date]:
    s = str(raw or "").strip()[:10]
    if len(s) != 10:
        return None
    try:
        return dt.date.fromisoformat(s)
    except ValueError:
        return None


def _two_sided_mid(bid: Any, ask: Any) -> Optional[float]:
    """Return bid/ask midpoint only for valid two-sided uncrossed quotes (`bid > 0` and `ask >= bid`)."""
    b = _opt_float(bid)
    a = _opt_float(ask)
    if b is None or a is None or b <= 0.0 or a <= 0.0 or a < b:
        return None
    return 0.5 * (a + b)


def _classify_structure(row: Mapping[str, Any]) -> str:
    sn = str(row.get("strategy_name") or "").lower()
    sp = _opt_float(row.get("short_put_strike"))
    sc = _opt_float(row.get("short_call_strike"))
    if (sp and sp > 0 and sc and sc > 0) or "iron condor" in sn:
        return "iron_condor"
    ls = _opt_float(row.get("long_strike"))
    if (ls and ls > 0) or any(k in sn for k in ("bull put", "bear call", "debit", "vertical", "spread:")):
        return "spread"
    return "single"


def _is_credit_trade(row: Mapping[str, Any], structure: str) -> bool:
    nc = _opt_float(row.get("net_credit"))
    if nc is not None and nc > 0:
        return True
    sn = str(row.get("strategy_name") or "").lower()
    if any(tok in sn for tok in ("debit", "bull call", "bear put", "long call", "long put")):
        return False
    if structure == "iron_condor":
        return True
    return bool(is_short_position(str(row.get("strategy_name") or "")))


def _legs_for_trade(row: Mapping[str, Any]) -> Tuple[str, List[LegSpec]]:
    """Decompose a `paper_trades.db::trades` row into `(structure, [(strike, opt_type, sign)])`."""
    structure = _classify_structure(row)
    if structure == "iron_condor":
        legs: List[LegSpec] = []
        for col, opt_t, sign in (
            ("short_put_strike", "put", -1),
            ("long_put_strike", "put", +1),
            ("short_call_strike", "call", -1),
            ("long_call_strike", "call", +1),
        ):
            k = _opt_float(row.get(col))
            if k is not None and k > 0:
                legs.append((k, opt_t, sign))
        return structure, legs

    opt_t = str(row.get("type") or "").strip().lower()
    sn = str(row.get("strategy_name") or "").lower()
    if opt_t not in ("call", "put"):
        opt_t = "put" if "put" in sn else "call"

    if structure == "spread":
        k_primary = _opt_float(row.get("strike"))
        k_wing = _opt_float(row.get("long_strike"))
        if k_wing is None and sn.startswith("spread:"):
            parts = str(row.get("strategy_name") or "").split(":")
            if len(parts) > 1:
                k_wing = _opt_float(parts[1])
        if k_primary is None or k_primary <= 0 or k_wing is None or k_wing <= 0:
            return structure, []
        # Both paper_manager and web_terminal store the short leg in `strike` and the long leg in `long_strike`.
        return structure, [(k_primary, opt_t, -1), (k_wing, opt_t, +1)]

    k_single = _opt_float(row.get("strike"))
    if k_single is None or k_single <= 0:
        return structure, []
    sign = -1 if _is_credit_trade(row, structure) else +1
    return structure, [(k_single, opt_t, sign)]


def _strikes_label(legs: Sequence[LegSpec]) -> str:
    if not legs:
        return "—"
    return " / ".join(
        f"{'-' if s < 0 else '+'}{k:g}{t[0].upper()}" for k, t, s in legs
    )


def _quote_greeks(
    quote: Mapping[str, Any],
    *,
    strike: float,
    opt_type: str,
    dte: int,
    rfr: float = DEFAULT_RFR,
) -> Optional[Tuple[float, float, float, float, float, float]]:
    """Return `(spot, iv, delta, gamma, theta, vega)` for one leg quote, computing BS only when Greeks are missing.

    Never fabricates `spot` or `iv`: returns None if either is missing or invalid.
    """
    spot = _opt_float(quote.get("spot"))
    iv = _opt_float(quote.get("iv"))
    if spot is None or spot <= 0.0 or iv is None or not (0.01 <= iv <= 5.0):
        return None
    delta = _opt_float(quote.get("delta"))
    gamma = _opt_float(quote.get("gamma"))
    theta = _opt_float(quote.get("theta"))
    vega = _opt_float(quote.get("vega"))
    if delta is None or gamma is None or theta is None or vega is None:
        t_yr = max(dte, 1) / 365.0
        try:
            if delta is None:
                delta = float(bs_delta(opt_type, spot, strike, t_yr, rfr, iv))
            if gamma is None:
                gamma = float(bs_gamma(spot, strike, t_yr, rfr, iv))
            if theta is None:
                theta = float(bs_theta(opt_type, spot, strike, t_yr, rfr, iv))
            if vega is None:
                vega = float(bs_vega(spot, strike, t_yr, rfr, iv))
        except Exception:
            return None
    return (spot, iv, float(delta), float(gamma), float(theta), float(vega))


def realized_pnl_usd(trade: Mapping[str, Any]) -> Optional[float]:
    """Dollars a closed trade made: the stored figure, or its own entry and exit price where a row has none."""
    stored = _opt_float(trade.get("pnl_usd"))
    if stored is not None:
        return stored
    is_credit = _is_credit_trade(trade, _legs_for_trade(trade)[0])
    entry = (_opt_float(trade.get("net_credit")) or 0.0) if is_credit else 0.0
    if entry <= 0:
        entry = _opt_float(trade.get("entry_price")) or 0.0
    exit_px, qty = _opt_float(trade.get("exit_price")), _opt_float(trade.get("quantity")) or 1.0
    if exit_px is None or entry <= 0:
        return None
    return ((entry - exit_px) if is_credit else (exit_px - entry)) * 100.0 * (qty if qty > 0 else 1.0)


def reconstruct_trade_forensics(
    trade: Mapping[str, Any],
    quotes_by_leg: Mapping[LegKey, Mapping[str, Mapping[str, Any]]],
    *,
    tp_pct: float = TP_COUNTERFACTUAL_PCT,
    dte_exit: int = DTE_COUNTERFACTUAL,
    rfr: float = DEFAULT_RFR,
) -> Dict[str, Any]:
    """Reconstruct MAE/MFE, 50%-TP/21-DTE counterfactual, and approximate Δ/Γ/Θ/Vega split for one closed trade."""
    structure, legs = _legs_for_trade(trade)
    is_credit = _is_credit_trade(trade, structure)
    qty = _opt_float(trade.get("quantity")) or 1.0
    if qty <= 0:
        qty = 1.0

    raw_entry = _opt_float(trade.get("net_credit")) if is_credit else None
    if raw_entry is None or raw_entry <= 0:
        raw_entry = _opt_float(trade.get("entry_price")) or 0.0
    entry_px = float(raw_entry)
    exit_px = _opt_float(trade.get("exit_price"))

    realized_usd = realized_pnl_usd(trade)

    realized_pnl_pct = _opt_float(trade.get("pnl_pct"))
    if realized_pnl_pct is None and realized_usd is not None and entry_px > 0:
        realized_pnl_pct = realized_usd / (entry_px * 100.0 * qty)

    car = _opt_float(trade.get("capital_at_risk"))
    if car is None:
        car = _opt_float(capital_at_risk_for_row(dict(trade)))

    entry_d = _parse_iso_date(trade.get("date"))
    exit_d = _parse_iso_date(trade.get("exit_date"))
    exp_d = _parse_iso_date(trade.get("expiration"))
    entry_s = entry_d.isoformat() if entry_d else str(trade.get("date") or "")[:10]
    exit_s = exit_d.isoformat() if exit_d else str(trade.get("exit_date") or "")[:10]
    exp_s = exp_d.isoformat() if exp_d else str(trade.get("expiration") or "")[:10]
    held_days = (exit_d - entry_d).days if (entry_d and exit_d and exit_d >= entry_d) else None

    base_out: Dict[str, Any] = {
        "entry_id": int(trade.get("entry_id") or 0),
        "ticker": str(trade.get("ticker") or "").upper(),
        "strategy_name": str(trade.get("strategy_name") or ""),
        "structure": structure,
        "is_credit": is_credit,
        "entry_date": entry_s,
        "exit_date": exit_s,
        "expiration": exp_s,
        "strikes_label": _strikes_label(legs),
        "quantity": round(qty, 4),
        "entry_price": round(entry_px, 4),
        "exit_price": round(exit_px, 4) if exit_px is not None else None,
        "realized_pnl_usd": round(realized_usd, 2) if realized_usd is not None else None,
        "realized_pnl_pct": round(realized_pnl_pct, 4) if realized_pnl_pct is not None else None,
        "capital_at_risk": round(car, 2) if car is not None else None,
        "exit_reason": str(trade.get("exit_reason") or ""),
        "thesis_note": (str(trade.get("thesis_note")).strip() or None) if trade.get("thesis_note") is not None else None,
        "setup_tag": (str(trade.get("setup_tag")).strip() or None) if trade.get("setup_tag") is not None else None,
        "chart_read_stance": (
            (str(trade.get("chart_read_stance")).strip() or None)
            if trade.get("chart_read_stance") is not None
            else None
        ),
        "chart_read_interval": (
            (str(trade.get("chart_read_interval")).strip() or None)
            if trade.get("chart_read_interval") is not None
            else None
        ),
        "path_available": False,
        "quote_days": 0,
        "held_days": held_days,
        "mfe_usd": None,
        "mae_usd": None,
        "mfe_pct": None,
        "mae_pct": None,
        "mfe_date": None,
        "mae_date": None,
        "edge_efficiency": None,
        "giveback_usd": None,
        "counterfactual": {
            "available": False,
            "trigger": None,
            "date": None,
            "dte": None,
            "pnl_usd": None,
            "delta_vs_actual_usd": None,
        },
        "greeks_pnl": {
            "available": False,
            "steps": 0,
            "delta_usd": None,
            "gamma_usd": None,
            "theta_usd": None,
            "vega_usd": None,
            "residual_usd": None,
            "path_pnl_usd": None,
        },
        "path_points": [],
        "note": "",
    }

    if not legs or entry_px <= 0.0 or entry_d is None:
        base_out["note"] = "Missing legs, entry price, or entry date."
        return base_out

    # Find dates where EVERY leg has a valid two-sided quote (never fill missing legs).
    leg_maps: List[Tuple[LegSpec, Mapping[str, Mapping[str, Any]]]] = []
    for leg in legs:
        key: LegKey = (round(leg[0], 4), leg[1])
        m = quotes_by_leg.get(key)
        if not m:
            base_out["note"] = "No archived chain quotes for all legs in window."
            return base_out
        leg_maps.append((leg, m))

    common_dates = set(leg_maps[0][1].keys())
    for _leg, m in leg_maps[1:]:
        common_dates &= set(m.keys())

    end_bound = exp_s if (exp_s and (not exit_s or exp_s >= exit_s)) else exit_s
    ordered_dates = sorted(
        d for d in common_dates
        if d >= entry_s and (not end_bound or d <= end_bound)
    )
    if not ordered_dates:
        base_out["note"] = "No archived chain quotes in trade window."
        return base_out

    v0 = -entry_px if is_credit else +entry_px
    denom = entry_px * 100.0 * qty

    all_points: List[Dict[str, Any]] = []
    held_points: List[Dict[str, Any]] = []
    held_leg_quotes: List[Tuple[dt.date, int, List[Tuple[LegSpec, Mapping[str, Any], float]]]] = []

    for ds in ordered_dates:
        cur_d = _parse_iso_date(ds)
        if cur_d is None:
            continue
        dte = (exp_d - cur_d).days if exp_d is not None else 0
        leg_entries: List[Tuple[LegSpec, Mapping[str, Any], float]] = []
        valid_day = True
        signed_val = 0.0
        spot_val: Optional[float] = None
        for leg, qmap in leg_maps:
            q = qmap[ds]
            mid = _two_sided_mid(q.get("bid"), q.get("ask"))
            if mid is None:
                valid_day = False
                break
            signed_val += leg[2] * mid
            sp = _opt_float(q.get("spot"))
            if sp is not None and sp > 0 and spot_val is None:
                spot_val = sp
            leg_entries.append((leg, q, mid))
        if not valid_day:
            continue
        pnl_usd = (signed_val - v0) * 100.0 * qty
        pnl_pct = (pnl_usd / denom) if denom > 0 else 0.0
        pt: Dict[str, Any] = {
            "date": ds,
            "dte": dte,
            "spot": round(spot_val, 2) if spot_val is not None else None,
            "mark_val": round(signed_val, 4),
            "pnl_usd": round(pnl_usd, 2),
            "pnl_pct": round(pnl_pct, 4),
        }
        all_points.append(pt)
        if not exit_s or ds <= exit_s:
            held_points.append(pt)
            held_leg_quotes.append((cur_d, dte, leg_entries))

    if not held_points:
        base_out["note"] = "Archived quotes had no valid two-sided day inside held window."
        return base_out

    # 1. MFE / MAE over held window (entry starts at $0 P&L).
    mfe_usd = 0.0
    mae_usd = 0.0
    mfe_date: Optional[str] = None
    mae_date: Optional[str] = None
    for pt in held_points:
        p_val = float(pt["pnl_usd"])
        if p_val > mfe_usd:
            mfe_usd = p_val
            mfe_date = str(pt["date"])
        if p_val < mae_usd:
            mae_usd = p_val
            mae_date = str(pt["date"])

    mfe_pct = (mfe_usd / denom) if denom > 0 else None
    mae_pct = (mae_usd / denom) if denom > 0 else None
    edge_eff = (
        realized_usd / mfe_usd
        if (realized_usd is not None and mfe_usd > 1e-6)
        else None
    )
    giveback = (
        max(0.0, mfe_usd - realized_usd)
        if realized_usd is not None
        else None
    )

    # 2. Mechanical 50%-TP / 21-DTE Counterfactual over post-entry archived quotes.
    post_entry = [pt for pt in all_points if str(pt["date"]) > entry_s]
    cf: Dict[str, Any] = {
        "available": False,
        "trigger": None,
        "date": None,
        "dte": None,
        "pnl_usd": None,
        "delta_vs_actual_usd": None,
    }
    if post_entry:
        chosen: Optional[Tuple[str, Dict[str, Any]]] = None
        for pt in post_entry:
            if float(pt["pnl_pct"]) >= tp_pct:
                chosen = ("50% TP", pt)
                break
            if exp_d is not None and int(pt["dte"]) <= dte_exit:
                chosen = ("21 DTE", pt)
                break
        if chosen is not None:
            trig, pt = chosen
            cf_pnl = float(pt["pnl_usd"])
            cf = {
                "available": True,
                "trigger": trig,
                "date": str(pt["date"]),
                "dte": int(pt["dte"]),
                "pnl_usd": round(cf_pnl, 2),
                "delta_vs_actual_usd": (
                    round(cf_pnl - realized_usd, 2) if realized_usd is not None else None
                ),
            }
        elif realized_usd is not None:
            cf = {
                "available": True,
                "trigger": "ACTUAL_EXIT",
                "date": exit_s or str(post_entry[-1]["date"]),
                "dte": int(post_entry[-1]["dte"]),
                "pnl_usd": round(realized_usd, 2),
                "delta_vs_actual_usd": 0.0,
            }

    # 3. Approximate step-by-step Delta / Gamma / Theta / Vega P&L attribution across observed held dates.
    delta_usd = 0.0
    gamma_usd = 0.0
    theta_usd = 0.0
    vega_usd = 0.0
    path_attr_pnl = 0.0
    steps = 0

    for idx in range(1, len(held_leg_quotes)):
        prev_d, prev_dte, prev_legs = held_leg_quotes[idx - 1]
        cur_d, cur_dte, cur_legs = held_leg_quotes[idx]
        dt_days = max(0, (cur_d - prev_d).days)
        step_d = 0.0
        step_g = 0.0
        step_th = 0.0
        step_v = 0.0
        step_actual = 0.0
        step_ok = True
        for (leg_p, q_p, mid_p), (_leg_c, q_c, mid_c) in zip(prev_legs, cur_legs):
            strike, opt_t, sign = leg_p
            gp = _quote_greeks(q_p, strike=strike, opt_type=opt_t, dte=prev_dte, rfr=rfr)
            gc = _quote_greeks(q_c, strike=strike, opt_type=opt_t, dte=cur_dte, rfr=rfr)
            if gp is None or gc is None:
                step_ok = False
                break
            s_prev, iv_prev, d_prev, g_prev, th_prev, v_prev = gp
            s_cur, iv_cur, _d_cur, _g_cur, th_cur, v_cur = gc
            ds_px = s_cur - s_prev
            div_pts = (iv_cur - iv_prev) * 100.0
            mult = sign * 100.0 * qty
            step_d += mult * d_prev * ds_px
            step_g += mult * 0.5 * g_prev * (ds_px ** 2)
            step_th += mult * 0.5 * (th_prev + th_cur) * dt_days
            step_v += mult * 0.5 * (v_prev + v_cur) * div_pts
            step_actual += mult * (mid_c - mid_p)
        if step_ok:
            delta_usd += step_d
            gamma_usd += step_g
            theta_usd += step_th
            vega_usd += step_v
            path_attr_pnl += step_actual
            steps += 1

    greeks_pnl: Dict[str, Any]
    if steps > 0:
        residual_usd = path_attr_pnl - (delta_usd + gamma_usd + theta_usd + vega_usd)
        greeks_pnl = {
            "available": True,
            "steps": steps,
            "delta_usd": round(delta_usd, 2),
            "gamma_usd": round(gamma_usd, 2),
            "theta_usd": round(theta_usd, 2),
            "vega_usd": round(vega_usd, 2),
            "residual_usd": round(residual_usd, 2),
            "path_pnl_usd": round(path_attr_pnl, 2),
        }
    else:
        greeks_pnl = {
            "available": False,
            "steps": 0,
            "delta_usd": None,
            "gamma_usd": None,
            "theta_usd": None,
            "vega_usd": None,
            "residual_usd": None,
            "path_pnl_usd": None,
        }

    base_out.update(
        {
            "path_available": True,
            "quote_days": len(held_points),
            "mfe_usd": round(mfe_usd, 2),
            "mae_usd": round(mae_usd, 2),
            "mfe_pct": round(mfe_pct, 4) if mfe_pct is not None else None,
            "mae_pct": round(mae_pct, 4) if mae_pct is not None else None,
            "mfe_date": mfe_date,
            "mae_date": mae_date,
            "edge_efficiency": round(edge_eff, 4) if edge_eff is not None else None,
            "giveback_usd": round(giveback, 2) if giveback is not None else None,
            "counterfactual": cf,
            "greeks_pnl": greeks_pnl,
            "path_points": held_points,
            "note": f"{len(held_points)} archived quote day(s)",
        }
    )
    return base_out


def _load_closed_trades(paper_db: str, limit: int) -> List[Dict[str, Any]]:
    full = repo_path(paper_db)
    if not os.path.isfile(full):
        return []
    con = sqlite3.connect(Path(full).resolve().as_uri() + "?mode=ro", uri=True, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "trades" not in tables:
            return []
        cols = {str(r[1]) for r in con.execute("PRAGMA table_info(trades)")}
        wanted = [
            c for c in (
                "entry_id", "date", "ticker", "expiration", "strike", "long_strike",
                "short_put_strike", "long_put_strike", "short_call_strike", "long_call_strike",
                "type", "entry_price", "net_credit", "spread_width", "max_loss_usd",
                "capital_at_risk", "quantity", "strategy_name", "status",
                "exit_price", "exit_date", "pnl_pct", "pnl_usd", "exit_reason",
                "thesis_note", "setup_tag", "chart_read_stance", "chart_read_interval",
            )
            if c in cols
        ]
        if not wanted:
            return []
        order_col = "COALESCE(exit_date, date)" if "exit_date" in cols else "date"
        rows = con.execute(
            f"SELECT {', '.join(wanted)} FROM trades WHERE UPPER(status) = 'CLOSED' "
            f"ORDER BY {order_col} DESC, entry_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def _load_archive_quotes(
    chain_db: str,
    pairs: Sequence[Tuple[str, str]],
) -> Tuple[Dict[Tuple[str, str], Dict[LegKey, Dict[str, Dict[str, Any]]]], Optional[Tuple[str, str]]]:
    """Batch-load quotes from `chain_snapshots` and `chain_followups` (snapshots win on collision)."""
    full = repo_path(chain_db)
    if not os.path.isfile(full):
        return {}, None
    con = sqlite3.connect(Path(full).resolve().as_uri() + "?mode=ro", uri=True, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        tables = {str(r[0]) for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        avail_tables = [t for t in ("chain_followups", "chain_snapshots") if t in tables]
        if not avail_tables:
            return {}, None

        min_d: Optional[str] = None
        max_d: Optional[str] = None
        for tbl in avail_tables:
            r = con.execute(f"SELECT MIN(snap_date), MAX(snap_date) FROM {tbl}").fetchone()
            if r and r[0]:
                lo_s, hi_s = str(r[0]), str(r[1])
                min_d = lo_s if (min_d is None or lo_s < min_d) else min_d
                max_d = hi_s if (max_d is None or hi_s > max_d) else max_d
        date_range = (min_d, max_d) if (min_d and max_d) else None

        by_pair: Dict[Tuple[str, str], Dict[LegKey, Dict[str, Dict[str, Any]]]] = {}
        unique_pairs = sorted({(sym.upper(), exp[:10]) for sym, exp in pairs if sym and len(exp) >= 10})
        if not unique_pairs:
            return by_pair, date_range

        # Load `chain_followups` first, then overwrite with `chain_snapshots` so snapshots take priority.
        for tbl in avail_tables:
            for sym, exp in unique_pairs:
                rows = con.execute(
                    f"SELECT snap_date, type, strike, bid, ask, iv, delta, gamma, theta, vega, spot "
                    f"FROM {tbl} WHERE symbol = ? AND substr(expiration, 1, 10) = ?",
                    (sym, exp),
                ).fetchall()
                if not rows:
                    continue
                slot = by_pair.setdefault((sym, exp), {})
                for r in rows:
                    k = _opt_float(r["strike"])
                    ot = str(r["type"] or "").strip().lower()
                    sd = str(r["snap_date"] or "")[:10]
                    if k is None or ot not in ("call", "put") or len(sd) != 10:
                        continue
                    slot.setdefault((round(k, 4), ot), {})[sd] = dict(r)
        return by_pair, date_range
    finally:
        con.close()


def _med(xs: Sequence[float]) -> Optional[float]:
    return round(float(median(xs)), 4) if xs else None


def build_options_forensics(
    *,
    paper_db: str = DEFAULT_PAPER_DB,
    chain_db: str = DEFAULT_CHAIN_DB,
    limit: int = 100,
) -> Dict[str, Any]:
    """Reconstruct path forensics across closed option trades in `paper_trades.db`."""
    trades = _load_closed_trades(paper_db, limit=limit)
    pairs = [
        (str(t.get("ticker") or "").upper(), str(t.get("expiration") or "")[:10])
        for t in trades
    ]
    quotes_by_pair, archive_range = _load_archive_quotes(chain_db, pairs)

    results: List[Dict[str, Any]] = []
    for t in trades:
        pair = (str(t.get("ticker") or "").upper(), str(t.get("expiration") or "")[:10])
        rec = reconstruct_trade_forensics(t, quotes_by_pair.get(pair, {}))
        results.append(rec)

    reconstructed = [r for r in results if r["path_available"]]
    realized_vals = [float(r["realized_pnl_usd"]) for r in results if r["realized_pnl_usd"] is not None]
    mfes = [float(r["mfe_usd"]) for r in reconstructed if r["mfe_usd"] is not None]
    maes = [float(r["mae_usd"]) for r in reconstructed if r["mae_usd"] is not None]
    effs = [float(r["edge_efficiency"]) for r in reconstructed if r["edge_efficiency"] is not None]
    givebacks = [float(r["giveback_usd"]) for r in reconstructed if r["giveback_usd"] is not None]

    cf_rows = [r for r in reconstructed if r["counterfactual"]["available"] and r["counterfactual"]["pnl_usd"] is not None]
    cf_triggers = {"50% TP": 0, "21 DTE": 0, "ACTUAL_EXIT": 0}
    cf_total = 0.0
    cf_actual_matched = 0.0
    cf_delta_total = 0.0
    for r in cf_rows:
        trig = str(r["counterfactual"]["trigger"] or "")
        if trig in cf_triggers:
            cf_triggers[trig] += 1
        cf_total += float(r["counterfactual"]["pnl_usd"])
        if r["realized_pnl_usd"] is not None:
            cf_actual_matched += float(r["realized_pnl_usd"])
        if r["counterfactual"]["delta_vs_actual_usd"] is not None:
            cf_delta_total += float(r["counterfactual"]["delta_vs_actual_usd"])

    gk_rows = [r for r in reconstructed if r["greeks_pnl"]["available"]]
    tot_delta = sum(float(r["greeks_pnl"]["delta_usd"] or 0.0) for r in gk_rows)
    tot_gamma = sum(float(r["greeks_pnl"]["gamma_usd"] or 0.0) for r in gk_rows)
    tot_theta = sum(float(r["greeks_pnl"]["theta_usd"] or 0.0) for r in gk_rows)
    tot_vega = sum(float(r["greeks_pnl"]["vega_usd"] or 0.0) for r in gk_rows)
    tot_resid = sum(float(r["greeks_pnl"]["residual_usd"] or 0.0) for r in gk_rows)

    return {
        "available": len(results) > 0,
        "total_closed": len(results),
        "reconstructed_count": len(reconstructed),
        "missing_quotes_count": len(results) - len(reconstructed),
        "chain_archive_range": list(archive_range) if archive_range else None,
        "summary": {
            "realized_pnl_usd": round(sum(realized_vals), 2) if realized_vals else 0.0,
            "median_mfe_usd": round(float(median(mfes)), 2) if mfes else None,
            "median_mae_usd": round(float(median(maes)), 2) if maes else None,
            "median_edge_efficiency": _med(effs),
            "giveback_total_usd": round(sum(givebacks), 2) if givebacks else None,
            "cf_count": len(cf_rows),
            "cf_total_pnl_usd": round(cf_total, 2) if cf_rows else None,
            "cf_actual_matched_pnl_usd": round(cf_actual_matched, 2) if cf_rows else None,
            "cf_delta_total_usd": round(cf_delta_total, 2) if cf_rows else None,
            "cf_triggers": cf_triggers,
            "greeks_count": len(gk_rows),
            "total_delta_usd": round(tot_delta, 2) if gk_rows else None,
            "total_gamma_usd": round(tot_gamma, 2) if gk_rows else None,
            "total_theta_usd": round(tot_theta, 2) if gk_rows else None,
            "total_vega_usd": round(tot_vega, 2) if gk_rows else None,
            "total_residual_usd": round(tot_resid, 2) if gk_rows else None,
        },
        "trades": results,
    }


__all__ = [
    "DEFAULT_CHAIN_DB",
    "DEFAULT_PAPER_DB",
    "DTE_COUNTERFACTUAL",
    "TP_COUNTERFACTUAL_PCT",
    "build_options_forensics",
    "reconstruct_trade_forensics",
]
