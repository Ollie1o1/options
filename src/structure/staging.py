"""Shared Execution-Loop Engine (`src/structure/staging.py`): Portfolio Heat, Trade Staging & Attribution.

Single source of truth consumed by the Bloomberg Web Terminal (`src/web_terminal.py`),
FastAPI (`src/api.py`), and Textual TUI (`src/tui/`) to close the loop:
    Discover -> Auto-Size + Pre-Trade Gate -> Limit Ladder -> Fill k Log -> Book Exit -> Attribution.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from typing import Any, Dict, List, Optional, Sequence

from src.capital_risk import capital_at_risk_for_row
from src.fill_experiment import (
    DEFAULT_FILLS_DB,
    compute_concession_pct,
    fill_rate_summary,
    log_real_fill,
    o1_fill_verdict,
    o1_progress_line,
)
from src.own_picks import OWN_PICKS_DB, build_mistake_cost_report, list_equity_picks
from src.paths import repo_path
from src.profile import DEFAULT_PROFILE_PATH, load_profile
from src.radar.live_options import options_execution_window_guidance
from src.structure.execution_plan import build_walk_away_ladder, calibrated_limit_k


def compute_portfolio_heat(
    *,
    profile_path: str = DEFAULT_PROFILE_PATH,
    own_picks_db: str = OWN_PICKS_DB,
    paper_db: str = "paper_trades.db",
    ohlcv_db: str = "data/equity_ohlcv.db",
) -> Dict[str, Any]:
    """Compute live open risk (Portfolio Heat) across stocks + options vs `profile.max_portfolio_heat_pct`."""
    prof = load_profile(profile_path)
    total_acct = max(100.0, float(prof.tfsa_usd) + float(prof.taxable_usd))
    heat_cap_pct = float(prof.max_portfolio_heat_pct or 10.0)
    heat_cap_usd = round(total_acct * (heat_cap_pct / 100.0), 2)

    # 1. Open equity pick stop-risk (flagging NO_STOP with a conservative 7% modeled loss)
    eq_risk_usd = 0.0
    no_stop_tickers: List[str] = []
    open_eq_count = 0
    try:
        for p in list_equity_picks(status="OPEN", db_path=own_picks_db):
            open_eq_count += 1
            entry = float(p.get("entry_price") or 0.0)
            sh = float(p.get("shares") or 0.0)
            stop = p.get("stop_price")
            if entry <= 0 or sh <= 0:
                continue
            if stop is not None and float(stop) > 0:
                stop_dist = abs(entry - float(stop))
            else:
                stop_dist = entry * 0.07
                no_stop_tickers.append(str(p.get("ticker") or "").upper())
            eq_risk_usd += stop_dist * sh
    except Exception:
        pass

    # 2. Open paper/tracked option capital at risk + exit alerts (50% TP / 21 DTE / expiring)
    opt_risk_usd = 0.0
    open_opt_rows: List[Dict[str, Any]] = []
    full_pdb = repo_path(paper_db)
    today = dt.date.today()
    if os.path.exists(full_pdb):
        try:
            con = sqlite3.connect(f"file:{full_pdb}?mode=ro", uri=True, timeout=15.0)
            con.row_factory = sqlite3.Row
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "trades" in tables:
                    cols = {r[1] for r in con.execute("PRAGMA table_info(trades)")}
                    want = [
                        c for c in (
                            "entry_id", "date", "ticker", "strategy_name", "expiration",
                            "strike", "long_strike", "type", "entry_price", "quantity",
                            "spread_width", "net_credit", "max_loss_usd", "capital_at_risk",
                            "status", "exit_price", "exit_date", "pnl_usd", "pnl_pct", "exit_reason",
                        )
                        if c in cols
                    ]
                    if want:
                        rows = con.execute(
                            f"SELECT {', '.join(want)} FROM trades WHERE status = 'OPEN' ORDER BY entry_id DESC LIMIT 50"
                        ).fetchall()
                        for r in rows:
                            d = dict(r)
                            car = d.get("capital_at_risk")
                            if car is None:
                                car = capital_at_risk_for_row(d)
                            car_f = float(car) if car is not None and math.isfinite(float(car)) else 0.0
                            opt_risk_usd += max(0.0, car_f)
                            exp_s = str(d.get("expiration") or "")[:10]
                            dte_val: Optional[int] = None
                            exit_alert = ""
                            if len(exp_s) == 10:
                                try:
                                    dte_val = (dt.date.fromisoformat(exp_s) - today).days
                                    if dte_val <= 0:
                                        exit_alert = "EXPIRED"
                                    elif dte_val <= 21:
                                        exit_alert = f"21DTE_EXIT ({dte_val}d)"
                                except ValueError:
                                    pass
                            d["dte"] = dte_val
                            d["risk_usd"] = round(car_f, 2)
                            d["exit_alert"] = exit_alert
                            open_opt_rows.append(d)
            finally:
                con.close()
        except Exception:
            pass

    # 3. Cached USDCAD FX rate (zero network, reads equity_ohlcv.db if available)
    usdcad: Optional[float] = None
    full_ohlcv = repo_path(ohlcv_db)
    if os.path.exists(full_ohlcv):
        try:
            con_fx = sqlite3.connect(f"file:{full_ohlcv}?mode=ro", uri=True, timeout=15.0)
            try:
                r_fx = con_fx.execute(
                    "SELECT close FROM ohlcv WHERE ticker IN ('USDCAD=X', 'CAD=X') ORDER BY date DESC LIMIT 1"
                ).fetchone()
                if r_fx and r_fx[0] and float(r_fx[0]) > 0.5:
                    usdcad = round(float(r_fx[0]), 4)
            finally:
                con_fx.close()
        except Exception:
            pass

    total_heat_usd = round(eq_risk_usd + opt_risk_usd, 2)
    heat_pct = round((total_heat_usd / total_acct) * 100.0, 2)
    remaining_heat_usd = round(max(0.0, heat_cap_usd - total_heat_usd), 2)
    status = "OVER_CAP" if heat_pct >= heat_cap_pct else ("ELEVATED" if heat_pct >= 0.7 * heat_cap_pct else "OK")

    return {
        "account_total_usd": round(total_acct, 2),
        "tfsa_usd": round(float(prof.tfsa_usd), 2),
        "taxable_usd": round(float(prof.taxable_usd), 2),
        "risk_budget_usd": round(float(prof.risk_budget_usd), 2),
        "heat_cap_pct": heat_cap_pct,
        "heat_cap_usd": heat_cap_usd,
        "equity_risk_usd": round(eq_risk_usd, 2),
        "option_risk_usd": round(opt_risk_usd, 2),
        "total_heat_usd": total_heat_usd,
        "heat_pct": heat_pct,
        "remaining_heat_usd": remaining_heat_usd,
        "status": status,
        "open_equity_count": open_eq_count,
        "open_option_count": len(open_opt_rows),
        "open_options": open_opt_rows,
        "no_stop_tickers": sorted(set(no_stop_tickers)),
        "usdcad": usdcad,
        "tfsa_est_cad": round(float(prof.tfsa_usd) * usdcad, 0) if usdcad else None,
    }


def close_paper_option(
    entry_id: int,
    exit_price: float,
    *,
    exit_reason: str = "Manual Close (Desk)",
    close_tag: str = "",
    paper_db: str = "paper_trades.db",
) -> Dict[str, Any]:
    """Close an open option trade in `paper_trades.db` with honest P&L calculation."""
    full_pdb = repo_path(paper_db)
    if not os.path.exists(full_pdb):
        raise FileNotFoundError(f"paper DB not found: {paper_db}")
    now_s = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    con = sqlite3.connect(full_pdb, timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM trades WHERE entry_id = ?", (int(entry_id),)).fetchone()
        if row is None:
            raise ValueError(f"Trade #{entry_id} not found")
        d = dict(row)
        strat = str(d.get("strategy_name") or "")
        entry_px = float(d.get("net_credit") or d.get("entry_price") or 0.0)
        qty = float(d.get("quantity") or 1.0)
        exit_px = max(0.0, float(exit_price))
        is_short = any(tok in strat.lower() for tok in ("bull put", "bear call", "short", "iron condor", "covered call"))
        if entry_px > 0:
            pnl_per_sh = (entry_px - exit_px) if is_short else (exit_px - entry_px)
            pnl_pct = round(pnl_per_sh / entry_px, 4)
        else:
            pnl_per_sh = 0.0
            pnl_pct = 0.0
        pnl_usd = round(pnl_per_sh * 100.0 * qty, 2)
        tag_s = f" [{close_tag.upper().strip()}]" if close_tag and close_tag.strip() else ""
        full_reason = f"{exit_reason}{tag_s}"
        con.execute(
            "UPDATE trades SET status='CLOSED', exit_price=?, exit_date=?, pnl_pct=?, pnl_usd=?, exit_reason=? WHERE entry_id=?",
            (exit_px, now_s, pnl_pct, pnl_usd, full_reason, int(entry_id)),
        )
        con.commit()
        return {
            "ok": True,
            "entry_id": int(entry_id),
            "ticker": str(d.get("ticker") or ""),
            "strategy_name": strat,
            "exit_price": exit_px,
            "pnl_usd": pnl_usd,
            "pnl_pct": round(pnl_pct * 100.0, 2),
            "exit_reason": full_reason,
        }
    finally:
        con.close()


def build_trade_staging_ticket(
    payload: Dict[str, Any],
    *,
    profile_path: str = DEFAULT_PROFILE_PATH,
    own_picks_db: str = OWN_PICKS_DB,
    paper_db: str = "paper_trades.db",
    fills_db: str = DEFAULT_FILLS_DB,
) -> Dict[str, Any]:
    """Build a pre-trade gated, auto-sized execution ticket with Adaptive Limit Ladder."""
    prof = load_profile(profile_path)
    heat = compute_portfolio_heat(
        profile_path=profile_path, own_picks_db=own_picks_db, paper_db=paper_db
    )
    exec_win = options_execution_window_guidance()
    o1_v = o1_fill_verdict(db_path=repo_path(fills_db))

    asset_type = str(payload.get("asset_type") or "option").lower()  # "stock" | "option"
    ticker = str(payload.get("ticker") or "SPY").upper().strip()
    strategy = str(payload.get("strategy") or ("Shares" if asset_type == "stock" else "Bull Put"))
    spot = float(payload.get("spot") or payload.get("price") or 0.0)
    is_credit = bool(payload.get("is_credit", False))
    tfsa_legal = bool(payload.get("tfsa_legal", asset_type == "stock"))
    mid = float(payload.get("mid_price") or payload.get("price") or 0.0)
    bid = float(payload.get("bid") or max(0.01, mid - 0.05))
    ask = float(payload.get("ask") or (mid + 0.05))
    max_risk_per_unit = float(payload.get("max_risk_usd") or 0.0)
    expiration = str(payload.get("expiration") or "")
    strikes_label = str(payload.get("strikes_label") or "")

    gates: List[Dict[str, str]] = []
    blocked = False

    # 1. Account / CRA TFSA legality check
    if prof.account_type == "tfsa" and not tfsa_legal:
        gates.append({
            "level": "RED",
            "code": "CRA_TFSA_PROHIBITED",
            "msg": f"{strategy} is NOT allowed in a Canadian TFSA (requires IBKR taxable/margin).",
        })
    else:
        gates.append({"level": "GREEN", "code": "ACCOUNT_OK", "msg": f"Eligible in {prof.account_type.upper()}."})

    # 2. H4 OPRA execution clock (for options)
    if asset_type == "option":
        ew_flag = exec_win.get("flag")
        gates.append({
            "level": "RED" if ew_flag else "GREEN",
            "code": str(ew_flag or exec_win.get("window") or "OPTIMAL"),
            "msg": str(exec_win.get("note") or ""),
        })
        if strategy.upper().startswith("O1") or ("bull put" in strategy.lower() and ticker == "SPY"):
            if str(o1_v.get("verdict") or "") == "FAIL":
                blocked = True
                gates.append({
                    "level": "RED",
                    "code": "O1_FILL_K_FAIL",
                    "msg": f"O1 circuit breaker tripped: {o1_v.get('reason', 'realized k > 0.35')}.",
                })

    # 3. Pre-Mortem kill-switches (local cache, zero network)
    try:
        from src.alpha.macro_plumbing import load_macro_plumbing
        from src.alpha.premortem import build_premortem
        from src.tui.state import DeskDataProvider

        prov = DeskDataProvider()
        dos = prov.get_dossier(ticker, fetch_chain=False)
        pm = build_premortem(ticker, dos, macro=load_macro_plumbing(), account_type=prof.account_type)
        for sw in (pm.kill_switches or [])[:3]:
            gates.append({"level": "AMBER", "code": "PREMORTEM", "msg": str(sw)})
    except Exception:
        pass

    # 4. Auto-sizing respecting risk_budget_usd AND remaining portfolio heat
    eff_budget = min(float(prof.risk_budget_usd), float(heat["remaining_heat_usd"]))
    sizing: Dict[str, Any] = {}
    if asset_type == "stock":
        stop_px = payload.get("stop_price")
        stop_f = float(stop_px) if (stop_px is not None and stop_px != "") else round(spot * 0.93, 2)
        risk_per_sh = max(0.01, abs(spot - stop_f))
        max_notional = float(prof.tfsa_usd) * 0.20
        sh_by_risk = eff_budget / risk_per_sh if eff_budget > 0 else 0.0
        sh_by_cap = max_notional / spot if spot > 0 else 0.0
        raw_sh = min(sh_by_risk, sh_by_cap)
        qty_sh = round(raw_sh, 2) if prof.fractional_shares else float(int(math.floor(raw_sh)))
        sizing = {
            "unit": "shares",
            "qty": qty_sh,
            "notional_usd": round(qty_sh * spot, 2),
            "stop_price": stop_f,
            "total_risk_usd": round(qty_sh * risk_per_sh, 2),
            "fits_cap": qty_sh > 0,
            "note": (
                f"{qty_sh:g} sh (${qty_sh*spot:,.0f} · risk ${qty_sh*risk_per_sh:,.0f} @ stop ${stop_f:.2f})"
                if qty_sh > 0
                else f"0 shares fit remaining heat (${eff_budget:,.0f})"
            ),
        }
        ladder_dict: Dict[str, Any] = {
            "p_mid": round(spot, 2),
            "p_step25": round(spot, 2),
            "p_walk": round(spot * 1.001, 2),
            "p_cross": round(spot * 1.001, 2),
            "step1_label": f"Wealthsimple USD Limit BUY {qty_sh:g} sh {ticker} @ ${spot:.2f} (10:00-15:55 ET)",
            "step2_label": f"Set Stop alert @ ${stop_f:.2f} (max loss ${qty_sh*risk_per_sh:,.0f})",
            "abort_label": f"Never chase > ${spot * 1.005:.2f} (+50 bps)",
        }
        broker_ticket = f"BUY {qty_sh:g} {ticker} @ LIMIT ${spot:.2f} | STOP ${stop_f:.2f} | RISK ${qty_sh*risk_per_sh:,.0f}"
    else:
        risk_c = max(1.0, max_risk_per_unit if max_risk_per_unit > 0 else mid * 100.0)
        qty_c = int(math.floor(eff_budget / risk_c)) if eff_budget > 0 else 0
        k_cap = calibrated_limit_k()
        p_cross = bid if is_credit else ask
        lad = build_walk_away_ladder(
            structure=strategy,
            is_credit=is_credit,
            p_mid=mid,
            p_cross=p_cross,
            ev_view_gross_per_share=None,
            max_concession_k=k_cap,
        )
        sizing = {
            "unit": "contracts",
            "qty": qty_c,
            "risk_per_contract_usd": round(risk_c, 2),
            "total_risk_usd": round(qty_c * risk_c, 2),
            "fits_cap": qty_c >= 1,
            "note": (
                f"{qty_c} contract(s) fit · Max risk ${qty_c*risk_c:,.0f} (budget ${eff_budget:,.0f})"
                if qty_c >= 1
                else f"0 contracts fit — 1 contract risks ${risk_c:,.0f} vs ${eff_budget:,.0f} budget/heat cap"
            ),
        }
        if qty_c <= 0:
            gates.append({"level": "RED", "code": "OVER_RISK_CAP", "msg": sizing["note"]})
        ladder_dict = {
            "p_mid": lad.p_mid,
            "p_step25": lad.p_step25,
            "p_walk": lad.p_walk,
            "p_cross": lad.p_cross,
            "step1_label": lad.step1_label,
            "step2_label": lad.step2_label,
            "abort_label": lad.abort_label,
        }
        side_txt = "SELL" if is_credit else "BUY"
        broker_ticket = (
            f"{side_txt} {max(0, qty_c)}x {ticker} {strikes_label} {expiration} "
            f"@ ADAPTIVE LIMIT (Patient) ${lad.p_mid:.2f} -> WALK ${lad.p_walk:.2f} (k<={k_cap:.2f})"
        )

    is_o1_cand = ticker == "SPY" and "bull put" in strategy.lower()
    default_struct = f"O1 {strategy} {strikes_label} {expiration}".strip() if is_o1_cand else f"{strategy} {strikes_label}".strip()

    return {
        "ticker": ticker,
        "asset_type": asset_type,
        "strategy": strategy,
        "default_fill_structure": default_struct[:56],
        "is_credit": is_credit,
        "side": "SELL" if is_credit else "BUY",
        "tfsa_legal": tfsa_legal,
        "bid": round(bid, 2),
        "ask": round(ask, 2),
        "mid": round(mid, 2),
        "blocked": blocked,
        "gates": gates,
        "sizing": sizing,
        "ladder": ladder_dict,
        "broker_ticket": broker_ticket,
        "o1_fill_meter": o1_progress_line(o1_v),
        "heat_status": heat["status"],
    }


def build_pnl_attribution(
    *,
    own_picks_db: str = OWN_PICKS_DB,
    fills_db: str = DEFAULT_FILLS_DB,
    paper_db: str = "paper_trades.db",
) -> Dict[str, Any]:
    """3-Bucket Attribution: (1) Strategy Edge, (2) Execution Slippage (k), (3) Discipline Leaks."""
    mistakes = build_mistake_cost_report(db_path=own_picks_db)
    by_tag = {str(r["tag"]).upper(): r for r in (mistakes.get("by_tag") or [])}

    def _sum_tags(tags: Sequence[str]) -> Dict[str, Any]:
        cnt = sum(int(by_tag[t]["count"]) for t in tags if t in by_tag)
        pnl = round(sum(float(by_tag[t]["pnl_usd"]) for t in tags if t in by_tag), 2)
        wins = sum(int(by_tag[t]["wins"]) for t in tags if t in by_tag)
        return {"trades": cnt, "pnl_usd": pnl, "win_rate_pct": round(wins / cnt * 100.0, 1) if cnt else None}

    edge_bucket = _sum_tags(("PLAN_WORKED", "THESIS_WRONG", "REGIME_SHIFT", "TIME_EXIT", "UNTAGGED"))
    slippage_bucket = _sum_tags(("BAD_FILL",))
    discipline_bucket = _sum_tags(("BROKE_RULES",))

    fills_sum = fill_rate_summary(db_path=repo_path(fills_db))
    o1_v = o1_fill_verdict(db_path=repo_path(fills_db))

    closed_opt_count = 0
    closed_opt_pnl = 0.0
    full_pdb = repo_path(paper_db)
    if os.path.exists(full_pdb):
        try:
            con = sqlite3.connect(f"file:{full_pdb}?mode=ro", uri=True, timeout=15.0)
            try:
                tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                if "trades" in tables:
                    row = con.execute(
                        "SELECT COUNT(*), COALESCE(SUM(pnl_usd), 0.0) FROM trades WHERE status = 'CLOSED'"
                    ).fetchone()
                    if row:
                        closed_opt_count = int(row[0] or 0)
                        closed_opt_pnl = round(float(row[1] or 0.0), 2)
            finally:
                con.close()
        except Exception:
            pass

    return {
        "strategy_edge": edge_bucket,
        "execution_slippage": {
            **slippage_bucket,
            "fill_attempts": int(fills_sum.get("total_attempts") or 0),
            "fill_rate": fills_sum.get("overall_fill_rate"),
            "o1_filled": int(o1_v.get("filled") or 0),
            "o1_needed": int(o1_v.get("needed") or 20),
            "o1_mean_k": o1_v.get("mean_k"),
            "o1_verdict": str(o1_v.get("verdict") or "COLLECTING"),
            "o1_progress_line": o1_progress_line(o1_v),
        },
        "discipline_leaks": discipline_bucket,
        "closed_options_count": closed_opt_count,
        "closed_options_pnl_usd": closed_opt_pnl,
    }


def record_desk_real_fill(payload: Dict[str, Any], *, fills_db: str = DEFAULT_FILLS_DB) -> Dict[str, Any]:
    """Record a real brokerage limit-order attempt with separate `limit_posted`, `fill_price`, and `wait_seconds`."""
    broker = str(payload.get("broker") or "ibkr").lower().strip()
    ticker = str(payload["ticker"]).upper().strip()
    structure = str(payload.get("structure") or "Bull Put").strip()
    side = str(payload.get("side") or "SELL").upper().strip()
    bid = float(payload["bid"])
    ask = float(payload["ask"])
    limit_posted = float(payload["limit_posted"])
    filled = bool(payload.get("filled", True))
    raw_fp = payload.get("fill_price")
    fill_price = (
        float(raw_fp)
        if (filled and raw_fp is not None and raw_fp != "")
        else (limit_posted if filled else None)
    )
    raw_wait = payload.get("wait_seconds")
    wait_seconds = int(float(raw_wait)) if (raw_wait is not None and raw_wait != "") else None
    notes = str(payload.get("notes") or "")

    fid = log_real_fill(
        broker=broker,
        ticker=ticker,
        structure=structure,
        side=side,
        bid=bid,
        ask=ask,
        limit_posted=limit_posted,
        filled=filled,
        fill_price=fill_price,
        wait_seconds=wait_seconds,
        notes=notes,
        db_path=repo_path(fills_db),
    )
    eff_px = fill_price if fill_price is not None else limit_posted
    realized_k = round(compute_concession_pct(side, bid, ask, eff_px), 4)
    o1_v = o1_fill_verdict(db_path=repo_path(fills_db))
    return {
        "ok": True,
        "fill_id": fid,
        "realized_k": realized_k,
        "within_o1_budget": realized_k <= 0.35,
        "o1_verdict": o1_v,
        "o1_progress_line": o1_progress_line(o1_v),
    }


__all__ = [
    "compute_portfolio_heat",
    "close_paper_option",
    "build_trade_staging_ticket",
    "build_pnl_attribution",
    "record_desk_real_fill",
]
