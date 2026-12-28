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
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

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
from src.utils import is_short_position


def compute_portfolio_heat(
    *,
    profile_path: str = DEFAULT_PROFILE_PATH,
    own_picks_db: str = OWN_PICKS_DB,
    paper_db: str = "paper_trades.db",
    ohlcv_db: str = "data/equity_ohlcv.db",
    journal_db: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute live open risk (Portfolio Heat) across stocks, journal equity & options vs `profile.max_portfolio_heat_pct`."""
    prof = load_profile(profile_path)
    total_acct = max(100.0, float(prof.tfsa_usd) + float(prof.taxable_usd))
    heat_cap_pct = float(prof.max_portfolio_heat_pct or 10.0)
    heat_cap_usd = round(total_acct * (heat_cap_pct / 100.0), 2)

    # 1. Open equity pick stop-risk (flagging NO_STOP with a conservative 7% modeled loss)
    eq_risk_usd = 0.0
    journal_risk_usd = 0.0
    no_stop_tickers: List[str] = []
    open_eq_count = 0
    open_journal_count = 0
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

    # 1B. Open equity decisions logged in decision_journal.db (so /desk, /decide and Unified Book agree)
    eff_jdb = journal_db
    if eff_jdb is None and own_picks_db == OWN_PICKS_DB and paper_db == "paper_trades.db":
        eff_jdb = "data/decision_journal.db"
    if eff_jdb:
        full_jdb = repo_path(eff_jdb)
        if os.path.exists(full_jdb):
            try:
                con_j = sqlite3.connect(f"file:{full_jdb}?mode=ro", uri=True, timeout=15.0)
                con_j.row_factory = sqlite3.Row
                try:
                    j_tables = {r[0] for r in con_j.execute("SELECT name FROM sqlite_master WHERE type='table'")}
                    if "decisions" in j_tables:
                        for jr in con_j.execute(
                            "SELECT symbol, max_risk_usd, stop_px FROM decisions "
                            "WHERE LOWER(status) = 'open' AND LOWER(asset_class) = 'equity'"
                        ).fetchall():
                            open_journal_count += 1
                            open_eq_count += 1
                            rk = float(jr["max_risk_usd"] or 0.0)
                            if math.isfinite(rk) and rk > 0.0:
                                journal_risk_usd += rk
                                eq_risk_usd += rk
                            if jr["stop_px"] in (None, "", 0, 0.0):
                                sym_j = str(jr["symbol"] or "").upper().strip()
                                if sym_j:
                                    no_stop_tickers.append(sym_j)
                finally:
                    con_j.close()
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
                            "thesis_note", "setup_tag", "chart_read_stance", "chart_read_interval",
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
        "journal_risk_usd": round(journal_risk_usd, 2),
        "option_risk_usd": round(opt_risk_usd, 2),
        "total_heat_usd": total_heat_usd,
        "heat_pct": heat_pct,
        "remaining_heat_usd": remaining_heat_usd,
        "status": status,
        "open_equity_count": open_eq_count,
        "open_journal_count": open_journal_count,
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
        if str(d.get("status") or "").upper() != "OPEN":
            raise ValueError(f"Trade #{entry_id} is already closed")
        is_short = is_short_position(strat)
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


def _o1_name(payload: Mapping[str, Any], ticker: str, strategy: str, expiration: str, strikes: str) -> Optional[str]:
    """The fill name of a Test O1 trade, or None. Registered trade: SPY bull put, 60 to 120 days (the width is not checked).

    Only names starting with 'O1' count toward its 20 fills, so every screen has to name the same trade the same way.
    """
    low = strategy.lower()
    bull_put = "bull put" in low or ("wide spread" in low and str(payload.get("direction") or "LONG").upper() != "SHORT"
                                     and str(payload.get("opt_type") or "put").lower() == "put")
    if ticker != "SPY" or not bull_put:
        return None
    try:
        if not 60 <= (dt.date.fromisoformat(expiration[:10]) - dt.date.today()).days <= 120:
            return None
    except ValueError:
        return None
    return f"O1 Bull Put {strikes} {expiration[:10]}".replace("  ", " ")


def package_quote(legs: Iterable[Any], *, is_credit: bool) -> Tuple[Optional[float], Optional[float]]:
    """Bid and ask of a whole structure from its legs' own quotes. (None, None) when any leg has no usable quote.

    Test O1 measures a fill from these two, so they are quoted or left blank, never filled in.
    """
    bid = ask = 0.0
    seen = False
    for leg in legs:
        get = leg.get if isinstance(leg, Mapping) else (lambda k, _leg=leg: getattr(_leg, k, None))
        b, a, qty = get("bid"), get("ask"), int(get("qty") or 1)
        if b is None or a is None or not 0.0 <= float(b) <= float(a) or float(a) <= 0.0:
            return None, None
        ours = (str(get("side")).upper() == "SELL") == is_credit
        bid += qty * (float(b) if ours else -float(a))
        ask += qty * (float(a) if ours else -float(b))
        seen = True
    return (round(bid, 2), round(ask, 2)) if seen and bid > 0.0 else (None, None)


def build_trade_staging_ticket(
    payload: Dict[str, Any],
    *,
    profile_path: str = DEFAULT_PROFILE_PATH,
    own_picks_db: str = OWN_PICKS_DB,
    paper_db: str = "paper_trades.db",
    fills_db: str = DEFAULT_FILLS_DB,
    ohlcv_db: str = "data/equity_ohlcv.db",
) -> Dict[str, Any]:
    """Build a pre-trade gated, auto-sized execution ticket with Adaptive Limit Ladder, calibrated Odds brakes & whole-book impact."""
    prof = load_profile(profile_path)
    heat = compute_portfolio_heat(
        profile_path=profile_path, own_picks_db=own_picks_db, paper_db=paper_db, ohlcv_db=ohlcv_db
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
    legs = payload.get("legs") or []
    raw_bid, raw_ask = package_quote(legs, is_credit=is_credit) if legs else (payload.get("bid"), payload.get("ask"))
    quoted = bool(raw_bid and raw_ask and 0.0 < float(raw_bid) <= float(raw_ask))
    # Without a quote the ladder still needs a width, so it assumes one and says so; the fill form stays blank.
    bid = float(raw_bid or 0.0) if quoted else max(0.01, mid - 0.05)
    ask = float(raw_ask or 0.0) if quoted else mid + 0.05
    max_risk_per_unit = float(payload.get("max_risk_usd") or 0.0)
    expiration = str(payload.get("expiration") or "")
    strikes_label = str(payload.get("strikes_label") or "")
    strat_low = strategy.lower()
    o1_name = _o1_name(payload, ticker, strategy, expiration, strikes_label) if asset_type == "option" else None
    cand_dir = "bear" if ("bear" in strat_low or "long put" in strat_low or "short" in strat_low) else "bull"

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
        if o1_name is not None:
            if str(o1_v.get("verdict") or "") == "FAIL":
                blocked = True
                gates.append({
                    "level": "RED",
                    "code": "O1_FILL_K_FAIL",
                    "msg": f"O1 circuit breaker tripped: {o1_v.get('reason', 'realized k > 0.35')}.",
                })

        if payload.get("stored_quote"):
            from src.structure.chain_data import old_quote_note

            old = old_quote_note(ticker, quoted_at=spot or None, quote_day=payload.get("quote_day") or None, ohlcv_db=ohlcv_db)
            if old:
                gates.insert(0, {"level": "RED", "code": "OLD_OPTION_PRICE", "msg": old})

    # 3. Pre-Mortem kill-switches & auto-attached Chart Read stance (local cache, zero network)
    cr_stance = str(payload.get("chart_read_stance") or "").strip()[:80]
    cr_interval = str(payload.get("chart_read_interval") or "").strip()[:16]
    cr_tone = str(payload.get("chart_read_tone") or "info").strip()[:16] or "info"
    try:
        from dataclasses import asdict as _asdict
        from src.alpha.macro_plumbing import load_macro_plumbing
        from src.alpha.premortem import build_premortem
        from src.tui.state import DeskDataProvider

        prov = DeskDataProvider(ohlcv_db=ohlcv_db)
        dos = prov.get_dossier(ticker, fetch_chain=False)
        pm = build_premortem(ticker, dos, macro=load_macro_plumbing(), account_type=prof.account_type)
        for sw in (pm.kill_switches or [])[:3]:
            gates.append({"level": "AMBER", "code": "PREMORTEM", "msg": str(sw)})
        if not cr_stance:
            if asset_type == "option":
                try:
                    from src.options_chart_read import build_chain_surface_read

                    mat = prov.get_chain_matrix(ticker, expiration=expiration or None, allow_live=False)
                    if mat is not None:
                        c_read = build_chain_surface_read(_asdict(mat), profile=prof)
                        cr_stance = str(c_read.get("stance") or "")[:80]
                        cr_interval = str(c_read.get("context_label") or c_read.get("interval_label") or "CHAIN")[:16]
                        cr_tone = str(c_read.get("stance_tone") or "info")[:16]
                except Exception:
                    pass
            if not cr_stance:
                try:
                    from src.options_chart_read import build_equity_chart_read
                    from src.web_terminal import desk_price_history

                    ph = desk_price_history(ticker, repo_path(ohlcv_db), days=252)
                    if ph and ph.get("dates") and ph.get("close"):
                        e_read = build_equity_chart_read(
                            ticker, ph, dos.to_dict(), window_key="3M", window_days=63, profile=prof,
                        )
                        cr_stance = str(e_read.get("stance") or "")[:80]
                        cr_interval = str(e_read.get("interval_label") or "3M")[:16]
                        cr_tone = str(e_read.get("stance_tone") or "info")[:16]
                except Exception:
                    pass
    except Exception:
        pass

    # 4. Auto-sizing respecting risk_budget_usd AND remaining portfolio heat
    eff_budget = min(float(prof.risk_budget_usd), float(heat["remaining_heat_usd"]))
    sizing: Dict[str, Any] = {}
    gtc_tp50_limit_px: Optional[float] = None
    stop_limit_trigger_px: Optional[float] = None
    stop_limit_px: Optional[float] = None
    walk_away_limit_px: Optional[float] = None
    exit_21dte_date: Optional[str] = None
    stop_for_odds: Optional[float] = None

    if asset_type == "stock":
        stop_px = payload.get("stop_price")
        stop_f = float(stop_px) if (stop_px is not None and stop_px != "") else round(spot * 0.93, 2)
        stop_for_odds = stop_f if stop_f > 0 else None
        raw_tgt = payload.get("target_price")
        tgt_f = float(raw_tgt) if (raw_tgt is not None and raw_tgt != "") else None
        risk_per_sh = max(0.01, abs(spot - stop_f))
        max_notional = float(prof.tfsa_usd) * 0.20
        sh_by_risk = eff_budget / risk_per_sh if eff_budget > 0 else 0.0
        sh_by_cap = max_notional / spot if spot > 0 else 0.0
        raw_sh = min(sh_by_risk, sh_by_cap)
        qty_sh = round(raw_sh, 2) if prof.fractional_shares else float(int(math.floor(raw_sh)))
        gtc_tp50_limit_px = (
            round(spot + 0.5 * (tgt_f - spot), 2) if (tgt_f is not None and spot > 0)
            else (round(spot * 1.05, 2) if spot > 0 else None)
        )
        stop_limit_trigger_px = round(stop_f, 2)
        stop_limit_px = round(stop_f * 0.995, 2)
        walk_away_limit_px = round(spot * 1.005, 2)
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
            "p_walk": walk_away_limit_px,
            "p_cross": walk_away_limit_px,
            "step1_label": f"Wealthsimple USD Limit BUY {qty_sh:g} sh {ticker} @ ${spot:.2f} (10:00-15:55 ET)",
            "step2_label": f"Stop-Limit GTC: Trigger ${stop_limit_trigger_px:.2f} / Limit ${stop_limit_px:.2f} (max loss ${qty_sh*risk_per_sh:,.0f})",
            "abort_label": f"Walk-Away Abort: Never chase > ${walk_away_limit_px:.2f} (+50 bps)",
        }
        tp_txt = f" | GTC TP50 SELL LIMIT ${gtc_tp50_limit_px:.2f}" if gtc_tp50_limit_px is not None else ""
        broker_ticket = (
            f"BUY {qty_sh:g} {ticker} @ LIMIT ${spot:.2f} (WALK-AWAY ${walk_away_limit_px:.2f}){tp_txt} | "
            f"STOP-LIMIT ${stop_limit_trigger_px:.2f}/${stop_limit_px:.2f} GTC | RISK ${qty_sh*risk_per_sh:,.0f}"
        )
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
        walk_away_limit_px = round(float(lad.p_walk), 2)
        if mid > 0:
            if is_credit:
                gtc_tp50_limit_px = round(max(0.05, mid * 0.50), 2)
                stop_limit_trigger_px = round(mid * 2.00, 2)
                stop_limit_px = round(mid * 2.15, 2)
            else:
                gtc_tp50_limit_px = round(mid * 1.50, 2)
                stop_limit_trigger_px = round(mid * 0.55, 2)
                stop_limit_px = round(max(0.05, mid * 0.50), 2)
        if len(expiration) >= 10:
            try:
                exit_21dte_date = (dt.date.fromisoformat(expiration[:10]) - dt.timedelta(days=21)).isoformat()
            except ValueError:
                exit_21dte_date = None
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
        if qty_c <= 0 and mid > 0:
            gates.append({"level": "RED", "code": "OVER_RISK_CAP", "msg": sizing["note"]})
        if mid <= 0:
            gates.append({"level": "RED", "code": "NO_QUOTE", "msg": "No price is stored for this trade, so it cannot be sized."})
            sizing.update(qty=0, total_risk_usd=0.0, fits_cap=False, note="Not sized: no price is stored for this trade.")
            walk_away_limit_px = None
        ladder_dict = {
            "p_mid": lad.p_mid,
            "p_step25": lad.p_step25,
            "p_walk": lad.p_walk,
            "p_cross": lad.p_cross,
            "step1_label": lad.step1_label if quoted else f"No bid and ask are stored: steps assume a $0.10 wide market. {lad.step1_label}",
            "step2_label": lad.step2_label,
            "abort_label": lad.abort_label,
        }
        side_txt = "SELL" if is_credit else "BUY"
        tp_line = (
            f"GTC TP 50%: {'BUY' if is_credit else 'SELL'} TO CLOSE {max(1, qty_c)}x @ LIMIT ${gtc_tp50_limit_px:.2f} GTC"
            if gtc_tp50_limit_px is not None
            else ""
        )
        sl_line = (
            f"STOP-LIMIT: Trigger ${stop_limit_trigger_px:.2f} / Limit ${stop_limit_px:.2f} GTC"
            if (stop_limit_trigger_px is not None and stop_limit_px is not None)
            else ""
        )
        dte_line = f" | 21-DTE EXIT: {exit_21dte_date}" if exit_21dte_date else ""
        broker_ticket = (
            f"{side_txt} {max(0, qty_c)}x {ticker} {strikes_label} {expiration} "
            f"@ ADAPTIVE LIMIT (Patient) ${lad.p_mid:.2f} -> WALK-AWAY ${lad.p_walk:.2f} (k<={k_cap:.2f})"
            + (f"\n{tp_line} | {sl_line}{dte_line}" if tp_line else "")
        )
        if mid <= 0:
            ladder_dict = dict.fromkeys(ladder_dict)
            broker_ticket = f"{side_txt} {ticker} {strikes_label} {expiration}: no price is stored. Get a live quote before you order."

    # 5. Calibrated Odds pre-trade brakes (stop-in-noise >= 40% & cheap short-vol credit < 1.15x GARCH)
    p_stop_touched: Optional[float] = None
    market_vs_model: Optional[float] = None
    try:
        from src.odds import equity_model as _em
        from src.odds.equity_odds import build_equity_odds
        from src.odds.service import market_vs_model_vol

        hist = _em.load_history(ticker, repo_path(ohlcv_db))
        if not hist.empty and len(hist) >= _em.MIN_RETURNS:
            asof_d = dt.date.fromisoformat(str(hist["date"].iloc[-1]))
            ref_px = spot if spot > 0 else float(hist["close"].iloc[-1])
            exp_d: Optional[dt.date] = None
            if len(expiration) >= 10:
                try:
                    exp_d = dt.date.fromisoformat(expiration[:10])
                except ValueError:
                    exp_d = None
            h_days = int(payload.get("horizon_days") or 7)
            ho = build_equity_odds(
                ticker,
                hist,
                price=ref_px,
                asof=asof_d,
                horizon_days=max(1, h_days),
                expiry=exp_d if (asset_type == "option" and exp_d and exp_d > asof_d) else None,
                direction="long" if cand_dir == "bull" else "short",
                stop_px=stop_for_odds if (stop_for_odds and ((cand_dir == "bull" and stop_for_odds < ref_px) or (cand_dir == "bear" and stop_for_odds > ref_px))) else None,
                n_paths=6_000,
            )
            tr = ho.get("trade") or {}
            if tr.get("p_stop_touched") is not None:
                p_stop_touched = float(tr["p_stop_touched"])
                if p_stop_touched >= 0.40:
                    nf = (ho.get("noise_stop") or {}).get("long" if cand_dir == "bull" else "short")
                    nf_s = f" (1-in-5 noise floor {float(nf) * 100:.1f}% away)" if nf is not None else ""
                    gates.append({
                        "level": "RED" if p_stop_touched >= 0.60 else "AMBER",
                        "code": "STOP_IN_NOISE",
                        "msg": f"Stop sits inside weekly noise ({p_stop_touched * 100:.0f}% touch odds >= 40%{nf_s}). Widen stop and reduce size.",
                    })
            if asset_type == "option" and is_credit:
                raw_iv = payload.get("iv") if payload.get("iv") is not None else payload.get("iv_pct")
                iv_val: Optional[float] = float(raw_iv) if (raw_iv is not None and raw_iv != "") else None
                if iv_val is None:
                    # Fallback to latest archived chain ATM IV (zero network)
                    try:
                        ch_path = repo_path("data/chain_archive.db")
                        if os.path.exists(ch_path):
                            con_c = sqlite3.connect(f"file:{ch_path}?mode=ro", uri=True, timeout=5.0)
                            try:
                                row_iv = con_c.execute(
                                    "SELECT iv FROM chain_snapshots WHERE symbol=? AND iv > 0.02 AND iv < 4.0 "
                                    "AND spot > 0 ORDER BY snap_date DESC, ABS(strike - spot) ASC LIMIT 1",
                                    (ticker,),
                                ).fetchone()
                                if row_iv and row_iv[0]:
                                    iv_val = float(row_iv[0])
                            finally:
                                con_c.close()
                    except Exception:
                        pass
                mvm = market_vs_model_vol(ho, iv_val)
                if mvm is not None:
                    market_vs_model = mvm
                    if mvm < 1.15:
                        gates.append({
                            "level": "RED" if mvm < 1.00 else "AMBER",
                            "code": "CHEAP_VOL_SHORT",
                            "msg": f"Short-vol credit spread priced cheap vs calibrated GARCH ({mvm:.2f}x < 1.15x minimum — avoid selling cheap vol).",
                        })
    except Exception:
        pass

    # 6. Marginal whole-book 1-in-20 bad-week risk (before vs. after across equity + crypto holdings)
    book_impact: Dict[str, Any] = {"available": False, "reason": "Insufficient local price history for book simulation."}
    try:
        from src.odds.service import default_holdings, marginal_book_bad_week

        base_h = default_holdings(ohlcv_db=repo_path(ohlcv_db), profile_path=profile_path)
        cand_usd = (
            float(sizing.get("notional_usd") or 0.0)
            if asset_type == "stock"
            else max(float(sizing.get("total_risk_usd") or 0.0), max_risk_per_unit)
        )
        if cand_usd <= 0.0:
            cand_usd = max(100.0, float(prof.risk_budget_usd))
        book_impact = marginal_book_bad_week(
            base_h,
            candidate_ticker=ticker,
            candidate_usd=cand_usd,
            direction=cand_dir,
            ohlcv_db=repo_path(ohlcv_db),
            n_paths=6_000,
        )
    except Exception as exc:
        book_impact = {"available": False, "reason": str(exc) or type(exc).__name__}

    is_o1_cand = o1_name is not None
    plain_name = strategy[3:] if strategy.upper().startswith("O1 ") else strategy
    default_struct = o1_name or f"{plain_name} {strikes_label}".strip()
    thesis_note_in = str(payload.get("thesis_note") or "").strip()[:280]
    setup_tag_in = str(payload.get("setup_tag") or "").strip().upper()[:48]
    if not setup_tag_in:
        if is_o1_cand:
            setup_tag_in = "O1_BULL_PUT"
        elif "pullback" in strat_low:
            setup_tag_in = "PULLBACK"
        elif "covered call" in strat_low:
            setup_tag_in = "COVERED_CALL"
        elif "debit" in strat_low or "vertical" in strat_low:
            setup_tag_in = "DEBIT_VERTICAL"
        elif "bull put" in strat_low or "bear call" in strat_low or "iron condor" in strat_low:
            setup_tag_in = "VOL_VRP"

    def _opt_f(val: Any) -> Optional[float]:
        if val in (None, ""):
            return None
        try:
            v = float(val)
            return v if math.isfinite(v) else None
        except (TypeError, ValueError):
            return None

    raw_eiv = _opt_f(payload.get("iv"))
    if raw_eiv is None:
        raw_eiv = _opt_f(payload.get("iv_pct"))
    if raw_eiv is not None and raw_eiv > 2.5:
        raw_eiv = round(raw_eiv / 100.0, 4)

    from src.execution_coach import build_h4_option_timing_banner, build_options_k_audit
    from src.trader_review import compute_tilt_cooldown

    h4_banner = build_h4_option_timing_banner()
    k_audit = build_options_k_audit(fills_db=fills_db, recent_limit=5)
    tilt_guard = compute_tilt_cooldown(
        own_picks_db=own_picks_db,
        paper_trades_db=paper_db,
        profile_path=profile_path,
    )

    return {
        "ticker": ticker,
        "asset_type": asset_type,
        "strategy": strategy,
        "default_fill_structure": default_struct[:56],
        "is_credit": is_credit,
        "side": "SELL" if is_credit else "BUY",
        "tfsa_legal": tfsa_legal,
        "spot": round(spot, 2) if spot > 0 else None,
        "expiration": expiration[:10] if expiration else "",
        "strikes_label": strikes_label,
        "strike": _opt_f(payload.get("strike")),
        "long_strike": _opt_f(payload.get("long_strike")),
        "opt_type": str(payload.get("opt_type") or ("put" if "put" in strat_low else "call")).lower(),
        "entry_iv": raw_eiv,
        "entry_delta": _opt_f(payload.get("entry_delta")),
        "bid": round(bid, 2) if quoted else None,
        "ask": round(ask, 2) if quoted else None,
        "mid": round(mid, 2),
        "blocked": blocked,
        "gates": gates,
        "sizing": sizing,
        "ladder": ladder_dict,
        "broker_ticket": broker_ticket,
        "gtc_tp50_limit_px": gtc_tp50_limit_px,
        "stop_limit_trigger_px": stop_limit_trigger_px,
        "stop_limit_px": stop_limit_px,
        "walk_away_limit_px": walk_away_limit_px,
        "exit_21dte_date": exit_21dte_date,
        "p_stop_touched": round(p_stop_touched, 4) if p_stop_touched is not None else None,
        "market_vs_model": market_vs_model,
        "book_impact": book_impact,
        "o1_verdict": o1_v,
        "o1_fill_meter": o1_progress_line(o1_v),
        "heat_status": heat["status"],
        "tilt_guard": tilt_guard,
        "execution_coach": {
            "o1_sprint": _o1_sprint(fills_db),
            "h4_timing": h4_banner,
            "options_k": {
                "hurdle_k": k_audit["hurdle_k"],
                "n_attempts": k_audit["n_attempts"],
                "n_filled": k_audit["n_filled"],
                "fill_rate": k_audit["fill_rate"],
                "median_realized_k": k_audit["median_realized_k"],
                "mean_realized_k": k_audit["mean_realized_k"],
                "pct_within_hurdle": k_audit["pct_within_hurdle"],
                "status": k_audit["status"],
                "coaching_note": k_audit["coaching_note"],
            },
        },
        "thesis_lock": {
            "thesis_note": thesis_note_in,
            "setup_tag": setup_tag_in,
            "chart_read_stance": cr_stance,
            "chart_read_interval": cr_interval,
            "chart_read_tone": cr_tone,
        },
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
                    from src.options_forensics import realized_pnl_usd

                    # Older rows hold prices but no dollar result; summing the stored column alone left 12 of 28 out.
                    con.row_factory = sqlite3.Row
                    closed_rows = [dict(r) for r in con.execute("SELECT * FROM trades WHERE status = 'CLOSED'")]
                    closed_opt_count = len(closed_rows)
                    closed_opt_pnl = round(sum(realized_pnl_usd(r) or 0.0 for r in closed_rows), 2)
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


def _o1_sprint(fills_db: str) -> Optional[Dict[str, Any]]:
    """The O1 sprint counts for the staging modal; None when the fills file cannot be read."""
    try:
        from src.execution_coach import build_o1_sprint

        return build_o1_sprint(fills_db=fills_db)
    except Exception:
        return None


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
    thesis_note = str(payload.get("thesis_note") or "").strip()[:280]
    setup_tag = str(payload.get("setup_tag") or "").strip().upper()[:48]
    chart_read_stance = str(payload.get("chart_read_stance") or "").strip()[:80]
    chart_read_interval = str(payload.get("chart_read_interval") or "").strip()[:16]
    raw_ts = payload.get("ts_utc")
    ts_utc = str(raw_ts).strip() if raw_ts not in (None, "") else None
    from src.execution_coach import timing_bucket_for

    timing_bucket = str(payload.get("timing_bucket") or "").strip() or timing_bucket_for(ts_utc)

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
        thesis_note=thesis_note,
        setup_tag=setup_tag,
        chart_read_stance=chart_read_stance,
        chart_read_interval=chart_read_interval,
        timing_bucket=timing_bucket,
        ts_utc=ts_utc,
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
