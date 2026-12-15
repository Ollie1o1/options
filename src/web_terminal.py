"""Zero-reload Bloomberg Terminal × Amber CRT local Web Cockpit (`src/web_terminal.py`).

Served via `opt web` (automatically uses FastAPI/uvicorn if installed, or built-in stdlib
`ThreadingHTTPServer` with ZERO extra dependencies) and also mounted on `src/api.py` at `/desk`.
100% self-contained HTML + CSS + Vanilla JS + crisp inline SVG charts (zero external CDN
dependencies, works fully offline, live ETF spreads, live price & alpha refresh, interactive
Payoff + SVI Sandbox, Wealthsimple CSV drag-and-drop, CRA TFSA safety & 10s Post-Mortem tags).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sqlite3
import urllib.parse
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional

from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_vendor import vendor_asset


def _clean_json(v: Any) -> Any:
    """Recursively convert numpy scalars, NaN/inf, and Timestamps to JSON-safe primitives."""
    try:
        import numpy as np

        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            fv = float(v)
            return None if (math.isnan(fv) or math.isinf(fv)) else fv
        if isinstance(v, np.ndarray):
            return [_clean_json(x) for x in v.tolist()]
    except ImportError:
        pass
    if isinstance(v, float):
        return None if (math.isnan(v) or math.isinf(v)) else v
    if isinstance(v, dict):
        return {str(k): _clean_json(vv) for k, vv in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean_json(x) for x in v]
    if hasattr(v, "isoformat") and callable(v.isoformat):
        return v.isoformat()
    return v


def build_desk_overview(
    *,
    refresh: bool = False,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assemble full local cockpit JSON payload for `/desk` (100% offline-safe)."""
    from src.alpha.edgar_events import load_cached_edgar_events
    from src.alpha.formatters import format_macro_text
    from src.alpha.macro_plumbing import load_macro_plumbing
    from src.alpha.options_for_shares import scan_option_signals_for_shares
    from src.cli.guide import plain_english_action_plan
    from src.cli.morning_ritual import build_morning_ritual
    from src.equity_playbooks.rebalance import compute_tfsa_rebalance
    from src.occ_archive import scan_occ_uoa
    from src.profile import estimate_cash_yield_annual, load_profile, rebalance_due_status
    from src.radar.calendar_spreads import scan_etf_calendar_spreads
    from src.tfsa_tax import compute_tfsa_safety_report
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    snap = prov.get_radar(refresh=refresh)
    prof = load_profile()
    _y_ann, y_lbl = estimate_cash_yield_annual()

    sector_board: List[Dict[str, Any]] = []
    spot_lookup: Dict[str, float] = {}
    best_action_data: Dict[str, Any] = {}
    spy_spark: List[float] = []
    try:
        from src.topdown.best_action import build_best_action

        hub = prov.get_hub(refresh=refresh)
        sector_board = hub.board.to_dict().get("rows", [])
        spot_lookup = {
            sym: float(cs[-1])
            for sym, (_ds, cs, _vs) in (hub.ohlcv or {}).items()
            if len(cs) > 0
        }
        if "SPY" in (hub.ohlcv or {}):
            _sds, scs, _svs = hub.ohlcv["SPY"]
            spy_spark = [round(float(x), 2) for x in scs[-30:] if math.isfinite(float(x)) and float(x) > 0.0]
        best_action_data = build_best_action(hub, chain_db=prov.chain_db, live_options=False).to_dict()
    except Exception:
        pass

    exec_window: Dict[str, Any] = {}
    try:
        from src.radar.live_options import options_execution_window_guidance

        exec_window = options_execution_window_guidance()
    except Exception:
        pass

    portfolio_heat: Dict[str, Any] = {}
    attribution: Dict[str, Any] = {}
    try:
        from src.structure.staging import build_pnl_attribution, compute_portfolio_heat

        portfolio_heat = compute_portfolio_heat(
            own_picks_db=prov.own_picks_db,
            paper_db=prov.paper_db,
            ohlcv_db=prov.ohlcv_db,
        )
        attribution = build_pnl_attribution(
            own_picks_db=prov.own_picks_db,
            paper_db=prov.paper_db,
        )
    except Exception:
        pass

    finra_flow: List[Dict[str, Any]] = []
    try:
        from src.finra_flow import scan_finra_flow_signals

        finra_flow = [f.to_dict() for f in scan_finra_flow_signals(limit=15)]
    except Exception:
        pass

    capture_health_data: Dict[str, Any] = {}
    try:
        from src.capture_health import capture_health as _build_capture_health

        capture_health_data = _build_capture_health(
            days=5,
            chain_db=prov.chain_db,
            equity_db=prov.ohlcv_db,
        )
    except Exception:
        pass

    skew_signals: List[Dict[str, Any]] = []
    try:
        skew_signals = [
            s.to_dict()
            for s in scan_option_signals_for_shares(chain_db=prov.chain_db)[:20]
        ]
    except Exception:
        pass

    macro_text = ""
    macro_plumbing_data: Dict[str, Any] = {}
    try:
        mac_snap = load_macro_plumbing()
        macro_plumbing_data = mac_snap.to_dict()
        macro_text = format_macro_text(mac_snap, rich=False)
    except Exception:
        pass

    edgar_events: List[Dict[str, Any]] = []
    try:
        edgar_events = [e.to_dict() for e in load_cached_edgar_events(limit=30)]
    except Exception:
        pass

    occ_uoa: List[Dict[str, Any]] = []
    try:
        occ_uoa = [u.to_dict() for u in scan_occ_uoa(limit=15)]
    except Exception:
        pass

    calendar_spreads: List[Dict[str, Any]] = []
    try:
        calendar_spreads = [c.to_dict() for c in scan_etf_calendar_spreads(chain_db=prov.chain_db)[:12]]
    except Exception:
        pass

    ghost_race: Dict[str, Any] = {}
    try:
        race = prov.get_ghost_race()
        if race is not None:
            ghost_race = race.to_dict()
    except Exception:
        pass

    book: Dict[str, Any] = {}
    try:
        book = prov.get_book()
    except Exception:
        pass

    sleeve_guard: Dict[str, Any] = {"state": "UNAVAILABLE", "as_of": None, "sessions": 0, "rules": "docs/CORE_SLEEVE_STOP_RULES.md"}
    try:
        from src.outlook.sleeve_guard import evaluate_local

        sleeve_guard = evaluate_local(ohlcv_db=prov.ohlcv_db)
    except Exception:
        pass

    rebalance: Dict[str, Any] = {}
    try:
        plan = compute_tfsa_rebalance(
            snap.core_allocation,
            account_usd=prof.tfsa_usd,
            current_shares=prof.core_holdings,
            spot_lookup=spot_lookup,
            fractional=prof.fractional_shares,
            drift_threshold_pct=prof.drift_threshold_pct,
        )
        due, due_msg = rebalance_due_status(
            prof,
            max_drift_pct=plan.max_drift_pct,
            rebalance_recommended=plan.rebalance_recommended,
        )
        rebalance = {
            **plan.to_dict(),
            "due": due,
            "due_message": due_msg,
            "cash_etf": prof.cash_etf,
            "sleeve_guard": sleeve_guard,
        }
    except Exception:
        pass

    tfsa_safety: Dict[str, Any] = {}
    try:
        tfsa_safety = compute_tfsa_safety_report(
            profile=prof,
            core_allocation=snap.core_allocation,
            equity_picks=book.get("equity_picks") or [],
        ).to_dict()
    except Exception:
        pass

    morning_ritual: Dict[str, Any] = {}
    try:
        morning_ritual = build_morning_ritual(provider=prov, refresh=False)
    except Exception:
        pass

    health_info: Dict[str, Any] = {}
    try:
        health_info = prov.get_health()
    except Exception:
        pass

    playbooks: List[Dict[str, Any]] = []
    try:
        playbooks = [asdict(p) for p in prov.get_playbooks()]
    except Exception:
        pass

    universe_stats: Dict[str, Any] = {}
    try:
        from src.topdown.broad_screener import get_universe_coverage_stats

        universe_stats = get_universe_coverage_stats(
            ohlcv_db=prov.ohlcv_db,
            chain_db=prov.chain_db,
        )
    except Exception:
        pass

    cross_asset_regime: Dict[str, Any] = {}
    try:
        from src.regime_router import build_cross_asset_regime

        cross_asset_regime = build_cross_asset_regime(ohlcv_db=prov.ohlcv_db)
    except Exception:
        pass

    rrg_read: Optional[Dict[str, Any]] = None
    ghost_race_read: Optional[Dict[str, Any]] = None
    try:
        from src.options_chart_read import build_ghost_race_read, build_rrg_read

        rrg_read = build_rrg_read(sector_board)
        ghost_race_read = build_ghost_race_read(
            ghost_race, heat=portfolio_heat, sleeve_guard=sleeve_guard, profile=prof,
        )
    except Exception:
        pass

    options_forensics: Dict[str, Any] = {}
    try:
        from src.options_forensics import build_options_forensics

        options_forensics = build_options_forensics(
            paper_db=prov.paper_db, chain_db=prov.chain_db, limit=100,
        )
    except Exception:
        pass

    return _clean_json(
        {
            "snapshot": snap.to_dict(),
            "action_plan": plain_english_action_plan(snap),
            "best_action": best_action_data,
            "execution_window": exec_window,
            "portfolio_heat": portfolio_heat,
            "attribution": attribution,
            "options_forensics": options_forensics,
            "capture_health": capture_health_data,
            "universe_stats": universe_stats,
            "morning_ritual": morning_ritual,
            "profile": prof.to_dict(),
            "cash_yield_label": y_lbl,
            "tfsa_safety": tfsa_safety,
            "sector_board": sector_board,
            "rrg_read": rrg_read,
            "spy_spark": spy_spark,
            "cross_asset_regime": cross_asset_regime,
            "alpha": {
                "skew_signals": skew_signals,
                "macro_text": macro_text,
                "macro_plumbing": macro_plumbing_data,
                "edgar_events": edgar_events,
                "occ_uoa": occ_uoa,
                "calendar_spreads": calendar_spreads,
                "finra_flow": finra_flow,
            },
            "ghost_race": ghost_race,
            "ghost_race_read": ghost_race_read,
            "book": book,
            "rebalance": rebalance,
            "sleeve_guard": sleeve_guard,
            "health": health_info,
            "playbooks": playbooks,
        }
    )


def warm_desk_caches(*, run_async: Optional[Any] = None) -> None:
    """At server launch, build the desk's file-backed caches off the launching thread.

    Builds the overview once (which fills the shared Discover hub, skew scan and exit-quote check) and the
    Options-hub intel bundle, so the first page load reuses them instead of building them while the user
    waits. A request that arrives mid-build waits for that build rather than repeating it. Reads local files
    only; any failure is ignored, because each request builds what it needs anyway.
    """
    import threading

    def work() -> None:
        for build in (build_desk_overview, build_desk_options_intel):
            try:
                build()
            except Exception:  # noqa: BLE001 - a warm start is optional; the server must come up regardless
                pass

    (run_async or (lambda fn: threading.Thread(target=fn, daemon=True, name="desk-warm").start()))(work)


def _rolling_sma(values: List[Optional[float]], window: int, start: int) -> List[Optional[float]]:
    """Exact rolling simple moving average for indices [start, len(values)), None where short or gapped."""
    out: List[Optional[float]] = []
    for i in range(start, len(values)):
        if i < window - 1:
            out.append(None)
            continue
        win = values[i - window + 1 : i + 1]
        if any(v is None for v in win):
            out.append(None)
        else:
            out.append(math.fsum(v for v in win if v is not None) / window)
    return out


def desk_price_history(
    ticker: str,
    ohlcv_db: str,
    *,
    days: int = 252,
) -> Optional[Dict[str, Any]]:
    """Adjusted daily closes plus 50- and 200-day averages for one ticker from `equity_ohlcv.db`.

    Averages are computed over the full stored history and then cut to the last `days` sessions.
    Missing or non-finite closes remain None (gaps); nothing is filled or bridged. Returns None when
    the database, table, or usable rows are absent.
    """
    tk = (ticker or "").upper().strip()
    if not tk or not ohlcv_db or days <= 0 or not os.path.isfile(ohlcv_db):
        return None
    try:
        con = sqlite3.connect(ohlcv_db)
        try:
            rows = con.execute(
                "SELECT date, close FROM ohlcv WHERE ticker = ? ORDER BY date ASC",
                (tk,),
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    if not rows:
        return None

    dates: List[str] = []
    closes: List[Optional[float]] = []
    for raw_date, raw_close in rows:
        if not raw_date:
            continue
        dates.append(str(raw_date))
        if raw_close is None:
            closes.append(None)
            continue
        try:
            val = float(raw_close)
        except (TypeError, ValueError):
            closes.append(None)
            continue
        closes.append(val if (math.isfinite(val) and val > 0.0) else None)

    if not dates:
        return None
    start = max(0, len(dates) - days)
    sliced_closes = closes[start:]
    if not any(v is not None for v in sliced_closes):
        return None
    return {
        "dates": dates[start:],
        "close": sliced_closes,
        "sma50": _rolling_sma(closes, 50, start),
        "sma200": _rolling_sma(closes, 200, start),
        "adjusted": True,
    }


def build_desk_card(
    ticker: str,
    *,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """Assemble Evidence Card + deterministic Pre-Mortem Devil's Advocate for one ticker."""
    from src.alpha.macro_plumbing import load_macro_plumbing
    from src.alpha.options_for_shares import scan_option_signals_for_shares
    from src.alpha.premortem import build_premortem
    from src.profile import load_profile
    from src.tui.state import DeskDataProvider

    tk = ticker.upper().strip()
    prov = provider or DeskDataProvider()
    dos = prov.get_dossier(tk, fetch_chain=False)
    if dos.spot is None:
        dos = prov.get_dossier(tk, fetch_chain=True, allow_live_spot=True)
    hub = prov.get_hub()
    card = hub.card(tk, dossier=dos, chain_db=prov.chain_db)
    sk_rows = scan_option_signals_for_shares(chain_db=prov.chain_db, symbols=(tk,))
    mac = load_macro_plumbing()
    prof = load_profile()
    pm = build_premortem(
        tk,
        card.dossier,
        skew_signal=sk_rows[0] if sk_rows else None,
        macro=mac,
        account_type=prof.account_type,
    )
    dos_dict = card.dossier.to_dict()
    pm_dict = pm.to_dict()
    ph = desk_price_history(tk, getattr(prov, "ohlcv_db", ""), days=756)
    chart_reads: Dict[str, Any] = {}
    tf_strip: List[Dict[str, Any]] = []
    try:
        from src.options_chart_read import build_equity_timeframe_reads

        chart_reads, tf_strip = build_equity_timeframe_reads(
            tk,
            ph,
            dos_dict,
            card={"verdict": card.verdict, "reasons": list(card.reasons), "warnings": list(card.warnings)},
            premortem=pm_dict,
            profile=prof,
        )
    except Exception:
        pass
    return _clean_json(
        {
            "ticker": tk,
            "verdict": card.verdict,
            "verdict_style": card.verdict_style,
            "reasons": list(card.reasons),
            "warnings": list(card.warnings),
            "dossier": dos_dict,
            "premortem": pm_dict,
            "price_history": ph,
            "chart_reads": chart_reads,
            "timeframe_strip": tf_strip,
        }
    )


def build_desk_live_options(*, side: str = "bull_put") -> Dict[str, Any]:
    """Run live 60-120d wide ETF spread scan (Test O1 rule) with full skip reasons & warnings."""
    from src.radar.live_options import scan_live_etf_wide_spreads_detailed

    res = scan_live_etf_wide_spreads_detailed(side=side)
    return _clean_json(
        {
            "side": side,
            "count": len(res.opportunities),
            "opportunities": [o.to_dict() for o in res.opportunities],
            "skipped": dict(res.skipped),
            "warnings": list(res.warnings),
            "rate_source": res.rate_source,
        }
    )


def run_desk_price_update(*, expand: bool = False) -> Dict[str, Any]:
    """Refresh daily OHLCV prices + FRED rates (optionally expanding to ~800+ tickers) and rebuild radar."""
    from src.tui.state import DeskDataProvider

    prov = DeskDataProvider()
    res = prov.update_prices(expand_universe=bool(expand))
    prov.get_radar(refresh=True)
    return _clean_json({"ok": True, "expanded": bool(expand), "result": res})


def run_desk_alpha_refresh(*, chain_limit: int = 60, include_hotlist: bool = True) -> Dict[str, Any]:
    """Refresh live Macro Plumbing, SEC EDGAR, Expanded Chains (+ Dynamic Hotlist), OCC OI & FINRA flow."""
    from src.alpha.edgar_events import refresh_edgar_events
    from src.alpha.macro_plumbing import refresh_macro_plumbing
    from src.alpha.options_for_shares import EXPANDED_CHAIN_UNIVERSE
    from src.chain_archive import archive_symbols
    from src.equity_playbooks.universe import build_dynamic_hotlist
    from src.occ_archive import archive_occ_daily

    out: Dict[str, Any] = {}
    try:
        mac = refresh_macro_plumbing()
        out["macro"] = {"vix_curve": mac.vix_curve, "term": mac.vix_term_label, "errors": mac.errors}
    except Exception as exc:
        out["macro"] = {"error": str(exc)}
    try:
        ed = refresh_edgar_events()
        out["edgar"] = {"saved": ed.get("saved", 0), "errors": ed.get("errors", [])}
    except Exception as exc:
        out["edgar"] = {"error": str(exc)}
    try:
        out["occ"] = archive_occ_daily()
    except Exception as exc:
        out["occ"] = {"error": str(exc)}
    try:
        import datetime as _dt
        from src.finra_flow import fetch_ats_for_symbols, fetch_regsho_for_symbols

        f_syms = list(EXPANDED_CHAIN_UNIVERSE[: max(40, min(100, int(chain_limit)))])
        r_sho = fetch_regsho_for_symbols(f_syms, start_date=(_dt.date.today() - _dt.timedelta(days=25)).isoformat())
        r_ats = fetch_ats_for_symbols(f_syms, start_date=(_dt.date.today() - _dt.timedelta(days=45)).isoformat())
        out["finra"] = {"regsho_saved": r_sho.get("saved", 0), "ats_saved": r_ats.get("saved", 0)}
    except Exception as exc:
        out["finra"] = {"error": str(exc)}
    try:
        st: Dict[str, Any] = {}
        c_syms = list(EXPANDED_CHAIN_UNIVERSE[: max(1, int(chain_limit))])
        if include_hotlist:
            for hk in build_dynamic_hotlist(limit=20):
                if hk not in c_syms:
                    c_syms.append(hk)
        written = archive_symbols(c_syms, stats=st)
        out["chains"] = {"rows": written, "requested": len(c_syms), **st}
    except Exception as exc:
        out["chains"] = {"error": str(exc)}
    try:
        from src.dolt_earnings import refresh_upcoming_earnings_yf

        e_syms = list(EXPANDED_CHAIN_UNIVERSE[: max(40, min(120, int(chain_limit)))])
        out["earnings"] = refresh_upcoming_earnings_yf(e_syms)
    except Exception as exc:
        out["earnings"] = {"error": str(exc)}
    return _clean_json({"ok": True, **out})


def build_desk_express(
    *,
    ticker: str = "SPY",
    direction: str = "BULLISH",
    target_pct: float = 8.0,
    days: int = 30,
    risk_usd: float = 500.0,
    account_type: str = "tfsa",
    owns_100: bool = False,
    allow_live: bool = True,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """Compute interactive Payoff + SVI Probability Sandbox payload for one ticker/view."""
    import numpy as np
    from src.cli.guide import plain_english_vehicle_verdict
    from src.structure.chain_data import load_chain_for_horizon
    from src.structure.express import _build_lognormal_density, compare_vehicles
    from src.structure.types import DetailedView
    from src.tui.state import DeskDataProvider

    tk = str(ticker or "SPY").upper().strip() or "SPY"
    prov = provider or DeskDataProvider()
    dos = prov.get_dossier(tk, fetch_chain=False)
    if dos.spot is None and allow_live:
        dos = prov.get_dossier(tk, fetch_chain=True, allow_live_spot=True)
    spot = float(dos.spot) if dos.spot and dos.spot > 0 else 100.0
    iv = (
        (dos.atm_iv / 100.0)
        if dos.atm_iv is not None
        else ((dos.rv_20_ann / 100.0) if dos.rv_20_ann else 0.25)
    )

    dir_u = str(direction or "BULLISH").upper()
    if dir_u not in ("BULLISH", "BEARISH", "NEUTRAL"):
        dir_u = "BULLISH"
    t_move = float(target_pct) / 100.0
    if dir_u == "BEARISH" and t_move > 0:
        t_move = -t_move
    elif dir_u == "NEUTRAL":
        t_move = 0.0

    view = DetailedView(
        symbol=tk,
        direction=dir_u,
        target_move_pct=t_move,
        horizon_days=max(5, min(365, int(days))),
        risk_budget_usd=max(50.0, float(risk_usd)),
        account_type=str(account_type or "tfsa").lower(),
        owns_100_shares=bool(owns_100),
    )
    vehicles = compare_vehicles(
        view,
        spot=spot,
        iv=iv,
        chain_db=prov.chain_db,
        allow_live=(allow_live and dos.atm_iv is None),
    )

    # Build 41-point price & probability density curve for SVG rendering
    sl = load_chain_for_horizon(
        tk,
        target_dte=view.horizon_days,
        spot=spot,
        chain_db=prov.chain_db,
        allow_live=(allow_live and dos.atm_iv is None),
        build_rnd=True,
    )
    dens = sl.rnd_density if (sl is not None and sl.rnd_density is not None) else _build_lognormal_density(spot, iv, view.horizon_days / 365.0)
    rnd_source = sl.rnd_source if (sl is not None and sl.rnd_density is not None) else "lognormal"

    lo_px = round(spot * 0.78, 2)
    hi_px = round(spot * 1.24, 2)
    grid = np.linspace(lo_px, hi_px, 41)
    pdf_vals = np.interp(grid, dens.K, dens.pdf, left=0.0, right=0.0)
    max_pdf = float(np.max(pdf_vals)) if len(pdf_vals) else 1.0
    pdf_norm = [round(float(v) / max(max_pdf, 1e-12), 4) for v in pdf_vals]

    # Simple share payoff + per-vehicle horizon P&L curves across grid
    shares_qty = max(0.01, view.risk_budget_usd / max(spot, 1e-6))
    sgn = -1.0 if dir_u == "BEARISH" else 1.0
    share_pnl = [round(sgn * (float(px) - spot) * shares_qty, 2) for px in grid]

    vehicle_payoffs: List[List[float]] = []
    for v in vehicles:
        vn = str(v.vehicle)
        max_r = max(1.0, float(v.capital_at_risk_usd or view.risk_budget_usd))
        max_p = max(1.0, float(v.max_profit_usd or max_r))
        dd = float(v.delta_dollars or 0.0)
        th_tot = float(v.theta_per_day_usd or 0.0) * view.horizon_days
        if vn == "Shares":
            vehicle_payoffs.append(list(share_pnl))
        elif "Credit Spread" in vn:
            # Defined-risk credit spread payoff shape anchored to max profit & max loss
            curve_v = []
            for px in grid:
                pct = (float(px) - spot) / max(spot, 1e-6)
                if dir_u == "BEARISH":
                    # Bear call: profits if price stays below +5%, loses above
                    if pct <= 0.04:
                        val = max_p
                    elif pct >= 0.09:
                        val = -max_r
                    else:
                        val = max_p - ((pct - 0.04) / 0.05) * (max_p + max_r)
                else:
                    # Bull put: profits if price stays above -5%, loses below
                    if pct >= -0.04:
                        val = max_p
                    elif pct <= -0.09:
                        val = -max_r
                    else:
                        val = max_p - ((-0.04 - pct) / 0.05) * (max_p + max_r)
                curve_v.append(round(val, 2))
            vehicle_payoffs.append(curve_v)
        elif "Covered Call" in vn:
            # Long 100 shares capped at ~+6% + collected credit
            cap_px = spot * 1.06
            credit_est = max(0.0, max_p - 100.0 * (cap_px - spot))
            vehicle_payoffs.append([
                round(100.0 * (min(float(px), cap_px) - spot) + credit_est, 2) for px in grid
            ])
        elif "Debit Vertical" in vn:
            curve_v = []
            for px in grid:
                pct = (float(px) - spot) / max(spot, 1e-6)
                dir_pct = -pct if dir_u == "BEARISH" else pct
                if dir_pct <= 0.0:
                    val = -max_r
                elif dir_pct >= 0.08:
                    val = max_p
                else:
                    val = -max_r + (dir_pct / 0.08) * (max_p + max_r)
                curve_v.append(round(val, 2))
            vehicle_payoffs.append(curve_v)
        else:
            # Convex long option / Deep-ITM LEAPS approximation floored at -max_risk
            curve_v = []
            for px in grid:
                pct = (float(px) - spot) / max(spot, 1e-6)
                lin = dd * pct + 0.35 * abs(dd) * (pct * pct) * 4.0 + th_tot
                curve_v.append(round(max(-max_r, lin), 2))
            vehicle_payoffs.append(curve_v)

    out_express: Dict[str, Any] = {
        "ticker": tk,
        "spot": round(spot, 2),
        "iv_pct": round(iv * 100.0, 1),
        "rnd_source": rnd_source,
        "view": asdict(view),
        "verdict": plain_english_vehicle_verdict(vehicles, view),
        "vehicles": [asdict(v) for v in vehicles],
        "curve": {
            "prices": [round(float(x), 2) for x in grid],
            "pdf_norm": pdf_norm,
            "share_pnl": share_pnl,
            "vehicle_payoffs": vehicle_payoffs,
            "target_price": round(spot * (1.0 + t_move), 2),
        },
    }
    try:
        from src.options_chart_read import build_sandbox_reads
        from src.profile import load_profile

        out_express["chart_reads"] = build_sandbox_reads(out_express, profile=load_profile())
    except Exception:
        out_express["chart_reads"] = []
    return _clean_json(out_express)


def run_desk_live_quotes(tickers: List[str]) -> Dict[str, Any]:
    from src.tui.state import DeskDataProvider

    return _clean_json({"quotes": DeskDataProvider().get_live_quotes(tickers)})


def run_desk_log_pick(payload: Dict[str, Any]) -> Dict[str, Any]:
    from src.own_picks import log_equity_pick

    tk = str(payload.get("ticker") or "").upper().strip()
    px = float(payload.get("price") or 0)
    sh = float(payload.get("shares") or 1)
    pb = str(payload.get("playbook_id") or "discretionary").strip() or "discretionary"
    stop = float(payload["stop_price"]) if payload.get("stop_price") not in (None, "") else None
    tgt = float(payload["target_price"]) if payload.get("target_price") not in (None, "") else None
    note = str(payload.get("notes") or "")
    thesis = str(payload.get("thesis_note") or "")
    setup_tag = str(payload.get("setup_tag") or "")
    cr_stance = str(payload.get("chart_read_stance") or "")
    cr_iv = str(payload.get("chart_read_interval") or "")
    pid = log_equity_pick(
        tk,
        px,
        shares=sh,
        stop_price=stop,
        target_price=tgt,
        playbook_id=pb,
        notes=note,
        thesis_note=thesis,
        setup_tag=setup_tag,
        chart_read_stance=cr_stance,
        chart_read_interval=cr_iv,
    )
    return _clean_json({"ok": True, "pick_id": pid, "ticker": tk})


def run_desk_close_pick(payload: Dict[str, Any]) -> Dict[str, Any]:
    from src.own_picks import close_equity_pick

    pid = int(payload["pick_id"])
    exit_px = float(payload["exit_price"])
    tag = str(payload.get("close_tag") or "").upper().strip() or None
    notes = str(payload.get("notes") or "").strip() or None
    ok = close_equity_pick(pid, exit_px, notes=notes, close_tag=tag)
    return _clean_json({"ok": bool(ok), "pick_id": pid, "exit_price": exit_px, "close_tag": tag or ""})


def run_desk_import_ws_csv(payload: Dict[str, Any]) -> Dict[str, Any]:
    from src.profile import import_wealthsimple_csv_text

    csv_text = str(payload.get("csv_text") or "")
    filename = str(payload.get("filename") or "wealthsimple_upload.csv")
    if not csv_text.strip():
        raise ValueError("CSV text is empty")
    return _clean_json({"ok": True, **import_wealthsimple_csv_text(csv_text, filename=filename)})


def run_desk_update_profile(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Save TFSA balance, cash ETF, risk budget, and CRA room straight from Web Cockpit."""
    from src.profile import load_profile, save_profile

    prof = load_profile()
    if payload.get("tfsa_usd") not in (None, ""):
        prof.tfsa_usd = max(100.0, float(payload["tfsa_usd"]))
    if payload.get("risk_budget_usd") not in (None, ""):
        prof.risk_budget_usd = max(25.0, float(payload["risk_budget_usd"]))
    if payload.get("cash_etf"):
        prof.cash_etf = str(payload["cash_etf"]).upper().strip()
    if payload.get("account_type") in ("tfsa", "taxable"):
        prof.account_type = str(payload["account_type"]).lower()
    if payload.get("tfsa_room_cad") not in (None, ""):
        prof.tfsa_room_cad = max(0.0, float(payload["tfsa_room_cad"]))
    if payload.get("tfsa_contributed_ytd_cad") not in (None, ""):
        prof.tfsa_contributed_ytd_cad = max(0.0, float(payload["tfsa_contributed_ytd_cad"]))
    save_profile(prof)
    return _clean_json({"ok": True, "profile": prof.to_dict()})


def run_desk_core_holdings(payload: Dict[str, Any], *, profile_path: Optional[str] = None) -> Dict[str, Any]:
    """Replace the profile's Core holdings with the table typed on the desk (validated first; nothing saved on error)."""
    from src.profile import DEFAULT_PROFILE_PATH, load_profile, save_profile, validate_core_holdings

    holdings = validate_core_holdings(payload.get("holdings") if isinstance(payload, dict) else None)
    path = profile_path or DEFAULT_PROFILE_PATH
    prof = load_profile(path)
    prof.core_holdings = holdings
    save_profile(prof, path=path)
    return _clean_json({"ok": True, "core_holdings": dict(prof.core_holdings), "count": len(prof.core_holdings)})


def run_desk_apply_rebalance(*, provider: Optional[Any] = None, profile_path: Optional[str] = None) -> Dict[str, Any]:
    """Compute current VM_OUTLOOK_TOP3 target shares (using local OHLCV spots) and persist into profile."""
    from src.equity_playbooks.rebalance import compute_tfsa_rebalance
    from src.outlook.sleeve_guard import evaluate_local
    from src.profile import DEFAULT_PROFILE_PATH, apply_rebalance_to_profile, load_profile
    from src.radar.scanners import load_local_ohlcv_safe
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    snap = prov.get_radar(refresh=False)
    p_path = profile_path or DEFAULT_PROFILE_PATH
    prof = load_profile(p_path)
    ohlcv = load_local_ohlcv_safe(prov.ohlcv_db)
    spot_lookup = {sym: float(cs[-1]) for sym, (_ds, cs, _vs) in ohlcv.items() if len(cs) > 0}
    plan = compute_tfsa_rebalance(
        snap.core_allocation,
        account_usd=prof.tfsa_usd,
        current_shares=prof.core_holdings,
        spot_lookup=spot_lookup,
        fractional=prof.fractional_shares,
        drift_threshold_pct=prof.drift_threshold_pct,
    )
    target_map = {o.ticker: o.target_shares for o in plan.orders if o.action != "RESERVE"}
    updated = apply_rebalance_to_profile(prof, target_map, path=p_path)
    sleeve_guard = evaluate_local(ohlcv_db=prov.ohlcv_db)
    return _clean_json({
        "ok": True,
        "last_rebalance_date": updated.last_rebalance_date,
        "core_holdings": updated.core_holdings,
        "sleeve_guard": sleeve_guard,
    })


def build_desk_options_scan(
    *,
    strategy: str = "all",
    query: str = "",
    live: bool = False,
    scope: str = "auto",
    tickers: str = "",
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """Multi-strategy options scan with selectable universe scope (`archive` / `core60` / `broad150` / `hotlist` / `custom`)."""
    from src.alpha.options_for_shares import CORE_CHAIN_UNIVERSE, EXPANDED_CHAIN_UNIVERSE
    from src.equity_playbooks.universe import build_dynamic_hotlist
    from src.tui.options_engine import describe_cal_pop_for_row, filter_option_rows
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    sc = (scope or "auto").strip().lower()
    explicit_syms: Optional[List[str]] = None
    if tickers and tickers.strip():
        explicit_syms = [
            s.strip().upper()
            for s in tickers.replace(";", ",").replace(" ", ",").split(",")
            if s.strip()
        ]
    elif sc == "core60":
        explicit_syms = list(CORE_CHAIN_UNIVERSE)
    elif sc == "broad150":
        explicit_syms = list(EXPANDED_CHAIN_UNIVERSE)
    elif sc == "hotlist":
        explicit_syms = build_dynamic_hotlist(limit=40) or list(CORE_CHAIN_UNIVERSE[:25])

    rows, note = prov.scan_options(strategy=strategy, live=live, symbols=explicit_syms)
    filtered = filter_option_rows(rows, query)
    serialized: List[Dict[str, Any]] = []
    for r in filtered[:150]:
        d = r.to_dict()
        d["cal_pop_note"] = describe_cal_pop_for_row(r)
        serialized.append(d)
    return _clean_json(
        {
            "count": len(serialized),
            "total": len(rows),
            "scope": sc,
            "note": note,
            "rows": serialized,
        }
    )


def build_desk_discover(*, provider: Optional[Any] = None) -> Dict[str, Any]:
    """Assemble all 11 Evidence-Lensed Discovery Scanners + Broad Market 600+ Stock Screener (zero network)."""
    from src.topdown.broad_screener import build_broad_stock_screen, get_universe_coverage_stats
    from src.topdown.lenses import run_lenses
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    hub = prov.get_hub(refresh=False)
    lens_results = run_lenses(hub.ctx)
    posture_map = {r.etf: r.posture for r in hub.board.rows}
    screen_rows = build_broad_stock_screen(
        hub.ohlcv,
        posture_map=posture_map,
        chain_db=prov.chain_db,
        limit=650,
    )
    stats = get_universe_coverage_stats(
        ohlcv_count=len(hub.ohlcv),
        ohlcv_db=prov.ohlcv_db,
        chain_db=prov.chain_db,
    )
    return _clean_json(
        {
            "lenses": [lr.to_dict() for lr in lens_results],
            "screener_rows": screen_rows,
            "screener_count": len(screen_rows),
            "universe_stats": stats,
        }
    )


def build_desk_options_chain(
    *,
    ticker: str = "SPY",
    expiration: Optional[str] = None,
    band_pct: float = 0.12,
    live: bool = False,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """T-shaped Call | Strike | Put Chain Matrix + GEX + IV Smile + Term Structure."""
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    mat = prov.get_chain_matrix(
        ticker,
        expiration=expiration or None,
        band_pct=band_pct,
        allow_live=live,
    )
    if mat is None:
        return _clean_json({"found": False, "ticker": ticker.upper(), "error": f"No chain found for {ticker.upper()}"})
    chain_dict = asdict(mat)
    chart_read: Optional[Dict[str, Any]] = None
    try:
        from src.options_chart_read import build_chain_surface_read
        from src.profile import load_profile

        chart_read = build_chain_surface_read(chain_dict, profile=load_profile())
    except Exception:
        chart_read = None
    return _clean_json({"found": True, "chain": chain_dict, "chart_read": chart_read})


def run_desk_options_analyze(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Price 1-4 custom option legs with live Greeks, Walk-Away Ladder, Payoff curves & 2D Risk Surface."""
    from src.tui.options_engine import OptionLeg, analyze_custom_legs

    tk = str(payload.get("ticker") or "SPY").upper().strip()
    spot = float(payload.get("spot") or 100.0)
    days_elapsed = int(payload.get("days_elapsed") or 0)
    iv_shock_pct = float(payload.get("iv_shock_pct") or 0.0)
    raw_legs = payload.get("legs") or []
    legs: List[OptionLeg] = []
    for lg in raw_legs[:4]:
        legs.append(
            OptionLeg(
                opt_type=str(lg.get("opt_type") or "put").lower(),
                side=str(lg.get("side") or "BUY").upper(),
                strike=float(lg["strike"]),
                expiration=str(lg.get("expiration") or ""),
                dte=max(1, int(lg.get("dte") or 30)),
                bid=float(lg.get("bid") or 0.0),
                ask=float(lg.get("ask") or 0.0),
                mid=float(lg.get("mid") or 0.05),
                iv=float(lg.get("iv") or 0.25),
                delta=float(lg.get("delta") or 0.0),
                theta=float(lg.get("theta") or 0.0),
                open_interest=int(lg.get("open_interest") or 0),
                volume=int(lg.get("volume") or 0),
                qty=max(1, int(lg.get("qty") or 1)),
            )
        )
    if not legs:
        raise ValueError("At least one option leg is required")
    an = analyze_custom_legs(tk, spot, legs, days_elapsed=days_elapsed, iv_shock_pct=iv_shock_pct)
    an_dict = asdict(an)
    chart_read: Optional[Dict[str, Any]] = None
    try:
        from src.options_chart_read import build_position_heatmap_read
        from src.profile import load_profile

        chart_read = build_position_heatmap_read(an_dict, profile=load_profile())
    except Exception:
        chart_read = None
    return _clean_json({"ok": True, "analysis": an_dict, "chart_read": chart_read})


def run_desk_paper_log_option(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Log a paper option or spread straight into `paper_trades.db` from Web Cockpit."""
    from src.tui.state import DeskDataProvider

    prov = DeskDataProvider()
    ok = prov.log_paper_option(
        ticker=str(payload["ticker"]).upper().strip(),
        strategy_name=str(payload["strategy_name"]),
        expiration=str(payload["expiration"])[:10],
        strike=float(payload["strike"]),
        opt_type=str(payload.get("opt_type") or "put").lower(),
        entry_price=float(payload["entry_price"]),
        quantity=float(payload.get("quantity") or 1.0),
        long_strike=float(payload["long_strike"]) if payload.get("long_strike") not in (None, "") else None,
        max_loss_usd=float(payload["max_loss_usd"]) if payload.get("max_loss_usd") not in (None, "") else None,
        entry_iv=float(payload["entry_iv"]) if payload.get("entry_iv") not in (None, "") else None,
        entry_delta=float(payload["entry_delta"]) if payload.get("entry_delta") not in (None, "") else None,
        thesis_note=str(payload["thesis_note"]) if payload.get("thesis_note") not in (None, "") else None,
        setup_tag=str(payload["setup_tag"]) if payload.get("setup_tag") not in (None, "") else None,
        chart_read_stance=(
            str(payload["chart_read_stance"]) if payload.get("chart_read_stance") not in (None, "") else None
        ),
        chart_read_interval=(
            str(payload["chart_read_interval"]) if payload.get("chart_read_interval") not in (None, "") else None
        ),
    )
    return _clean_json({"ok": bool(ok)})


_OPTIONS_REPLAY_GYM: Optional[Any] = None


def _get_options_replay_gym() -> Any:
    global _OPTIONS_REPLAY_GYM
    if _OPTIONS_REPLAY_GYM is None:
        from src.options_replay_gym import OptionsReplayGym

        _OPTIONS_REPLAY_GYM = OptionsReplayGym()
    return _OPTIONS_REPLAY_GYM


def run_desk_options_replay_new(payload: Dict[str, Any], *, gym: Optional[Any] = None) -> Dict[str, Any]:
    """Sample a masked archived chain snapshot with real follow-up quotes for blind replay."""
    g = gym or _get_options_replay_gym()
    raw_seed = payload.get("seed")
    seed = int(raw_seed) if raw_seed is not None and raw_seed != "" else None
    tk = str(payload.get("ticker") or "").strip().upper() or None
    return _clean_json({"ok": True, "session": g.new_session(seed=seed, ticker=tk)})


def run_desk_options_replay_resolve(payload: Dict[str, Any], *, gym: Optional[Any] = None) -> Dict[str, Any]:
    """Resolve a blind options replay decision (vehicle + limit k) against archived follow-up quotes."""
    g = gym or _get_options_replay_gym()
    sid = str(payload.get("session_id") or "")
    veh = str(payload.get("vehicle") or "pass")
    k_val = float(payload.get("limit_k", 0.25))
    return _clean_json(g.resolve(sid, vehicle=veh, limit_k=k_val))


def build_desk_options_replay_stats(*, gym: Optional[Any] = None, limit: int = 50) -> Dict[str, Any]:
    """Return rolling 20/50 Options Replay Gym stats and recent reps."""
    g = gym or _get_options_replay_gym()
    return _clean_json(g.stats(limit=limit))


def build_desk_unified_portfolio() -> Dict[str, Any]:
    """Unified cross-desk portfolio Greeks, BTC-SPY correlation heat & 4-scenario joint crisis stress test."""
    from src.portfolio_unified import build_unified_portfolio

    return _clean_json(build_unified_portfolio())


def build_desk_execution_coach() -> Dict[str, Any]:
    """Execution Edge Coach: live H4 OPRA timing window, options realized k vs 0.35 hurdle & crypto maker audit."""
    from src.execution_coach import build_execution_coach

    return _clean_json(build_execution_coach())


def build_desk_pending_markouts(*, fills_db: Optional[str] = None, now: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Filled orders waiting for a post-fill markout, with the O1 sprint counts. No k or markout values."""
    from src.execution_coach import build_o1_sprint
    from src.fill_experiment import DEFAULT_FILLS_DB, list_pending_markouts
    from src.paths import repo_path

    path = fills_db or repo_path(DEFAULT_FILLS_DB)
    pending = list_pending_markouts(path, now=now)
    return _clean_json({"pending": pending, "count": len(pending),
                        "o1_sprint": build_o1_sprint(fills_db=path, now=now)})


def run_desk_fill_markout(payload: Dict[str, Any], *, fills_db: Optional[str] = None, now: Optional[dt.datetime] = None,
                          fetch_chain: Optional[Any] = None) -> Dict[str, Any]:
    """Save one fill's post-fill combo mid: the one typed in, or with `live` a live two-sided mid of its legs.

    A live mid that cannot be had honestly (no legs, a leg unquoted or one-sided) is refused with the reason, and
    nothing is saved: the desk then asks for the mid by hand. The reply never echoes the mid.
    """
    from src.execution_coach import build_o1_sprint, live_markout_mid
    from src.fill_experiment import DEFAULT_FILLS_DB, list_real_fills, update_fill_markout
    from src.paths import repo_path

    path = fills_db or repo_path(DEFAULT_FILLS_DB)
    fill_id = int(payload["fill_id"])
    raw_mid: Any = payload.get("mark_after_mid")
    raw_minutes: Any = payload.get("mark_after_minutes")
    minutes = float(raw_minutes) if raw_minutes not in (None, "") else None
    overwrite = bool(payload.get("overwrite"))
    source = "manual"
    if raw_mid in (None, ""):
        if not payload.get("live"):
            raise ValueError("mark_after_mid is required (or ask for the live mid)")
        row = next((r for r in list_real_fills(path, limit=100_000) if int(r["fill_id"]) == fill_id), None)
        if row is None:
            raise ValueError(f"Fill attempt #{fill_id} not found.")
        if row.get("mark_after_mid") is not None and not overwrite:
            raise ValueError(f"Fill attempt #{fill_id} already has a markout; pass overwrite to replace it.")
        live = live_markout_mid(row, fetch_chain=fetch_chain)
        if not live["available"]:
            raise ValueError(f"Live mid unavailable: {live['reason']}")
        raw_mid, source = live["mid"], "live"
    saved = update_fill_markout(fill_id, float(raw_mid), minutes, db_path=path, now=now, overwrite=overwrite)
    return _clean_json({**saved, "source": source, "o1_sprint": build_o1_sprint(fills_db=path, now=now)})


def build_desk_mission_control(*, verify_scripts: bool = True) -> Dict[str, Any]:
    """Locked-Study Mission Control: 14 locked studies countdown, >24h gap alerts & dry-run read checks ONLY."""
    from src.mission_control import build_mission_control

    return _clean_json(build_mission_control(verify_scripts=verify_scripts))


def build_desk_options_forensics(
    *,
    provider: Optional[Any] = None,
    limit: int = 100,
) -> Dict[str, Any]:
    """Reconstruct MAE/MFE, 50%-TP/21-DTE counterfactual, and Δ/Θ/Vega P&L split for closed paper options."""
    from src.options_forensics import build_options_forensics
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    return _clean_json(
        build_options_forensics(
            paper_db=prov.paper_db,
            chain_db=prov.chain_db,
            limit=max(1, min(500, int(limit))),
        )
    )


def build_desk_options_intel(*, provider: Optional[Any] = None) -> Dict[str, Any]:
    """Return local Flow & Vol Intel bundle (UOA, OCC, fixed IV/RV, Skew/GEX, FINRA, Calendars)."""
    from src.tui.state import DeskDataProvider

    prov = provider or DeskDataProvider()
    bundle = prov.get_options_intel()
    return _clean_json(asdict(bundle))


def run_desk_stage_ticket(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Build auto-sized, pre-trade-gated execution ticket & Adaptive Limit Ladder."""
    from src.structure.staging import build_trade_staging_ticket

    return _clean_json({"ok": True, "ticket": build_trade_staging_ticket(payload)})


def run_desk_log_fill(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Log a real brokerage limit-order fill attempt (`data/fills.db`) and return updated O1 k meter."""
    from src.structure.staging import record_desk_real_fill

    return _clean_json(record_desk_real_fill(payload))


def run_desk_close_option(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Close an open option position in `paper_trades.db` with realized P&L & Post-Mortem tag."""
    from src.structure.staging import close_paper_option

    return _clean_json(
        close_paper_option(
            entry_id=int(payload["entry_id"]),
            exit_price=float(payload["exit_price"]),
            close_tag=str(payload.get("close_tag") or ""),
        )
    )


def build_reports_index_html() -> str:
    """Return `reports/index.html` when built, or a clean live index of local report artifacts."""
    import datetime as _dt
    import html as _html
    from pathlib import Path as _Path
    from src.paths import repo_path as _rp

    rep_dir = _Path(_rp("reports"))
    idx_file = rep_dir / "index.html"
    if idx_file.is_file():
        return idx_file.read_text(encoding="utf-8", errors="replace")

    rows: List[str] = []
    if rep_dir.is_dir():
        files = sorted(
            (p for p in rep_dir.iterdir() if p.is_file() and p.suffix.lower() in (".md", ".html", ".svg", ".json", ".tsv")),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )
        for p in files[:60]:
            st = p.stat()
            ts = _dt.datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d %H:%M")
            kb = f"{st.st_size / 1024:.1f} KB"
            rows.append(
                f"<tr><td><code>{_html.escape(p.name)}</code></td>"
                f"<td style='color:var(--muted)'>{_html.escape(ts)}</td>"
                f"<td style='text-align:right;color:var(--muted)'>{_html.escape(kb)}</td></tr>"
            )
    body_rows = "".join(rows) or "<tr><td colspan='3' style='color:var(--muted)'>No report files found in reports/.</td></tr>"
    return (
        "<!doctype html><html lang='en' data-theme='dark'><head><meta charset='utf-8'/>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'/>"
        "<title>Options Desk — Local Reports</title>"
        f"<style>{SHARED_CSS}</style></head><body>"
        "<main class='wrap'><div class='box'>"
        "<div style='display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap;margin-bottom:12px'>"
        "<h2 style='margin:0'>Local Reports &amp; Track Record Artifacts</h2>"
        "<div style='display:flex;gap:8px'><a class='btn' href='/desk'>Back to Stocks Desk</a>"
        "<a class='btn' href='/guide#stocks'>Methodology Guide</a></div></div>"
        "<p class='muted'>No pre-built <code>reports/index.html</code> was found; showing local files in <code>reports/</code>. "
        "Open Markdown or JSON reports directly from your workspace, or rebuild the track record via <code>opt lab health</code>.</p>"
        "<table><thead><tr><th>File</th><th>Updated</th><th style='text-align:right'>Size</th></tr></thead>"
        f"<tbody>{body_rows}</tbody></table></div></main></body></html>"
    )


_FAVICON_SVG = (
    b'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 32">'
    b'<rect width="32" height="32" rx="7" fill="#13161b"/>'
    b'<polygon points="16,5 27,16 16,27 5,16" fill="#f5a623"/>'
    b'</svg>'
)


def serve_web_terminal(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Zero-dependency stdlib ThreadingHTTPServer serving `/desk` and all live JSON endpoints."""

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send(
            self, code: int, body: bytes, content_type: str, extra: Optional[Dict[str, str]] = None
        ) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            for name, value in (extra or {}).items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            if "Cache-Control" not in (extra or {}):
                self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _read_json(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(n) if n > 0 else b"{}"
            data = json.loads(raw.decode("utf-8"))
            return data if isinstance(data, dict) else {}

        def _crypto(self, method: str) -> bool:
            """Serve the ring-fenced Option B desk; False when the path belongs to the TFSA desk."""
            from src.crypto_desk import web as crypto_web

            if not crypto_web.is_crypto_path(self.path):
                return False
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 100_000)) if n > 0 else b""
            reply = crypto_web.get_app().handle(method, self.path, headers=dict(self.headers.items()), body=body)
            if reply is None:
                return False
            self._send(reply.status, reply.body, reply.content_type, reply.headers)
            return True

        def _decide(self, method: str) -> bool:
            """Serve the unified Decision Hub (`/decide`); False when the path belongs to another desk."""
            from src.decision_hub import web as decide_web

            if not decide_web.is_decide_path(self.path):
                return False
            n = int(self.headers.get("Content-Length") or 0)
            body = self.rfile.read(min(n, 100_000)) if n > 0 else b""
            reply = decide_web.get_app().handle(method, self.path, headers=dict(self.headers.items()), body=body)
            if reply is None:
                return False
            self._send(reply.status, reply.body, reply.content_type, reply.headers)
            return True

        def do_GET(self) -> None:
            if self._crypto("GET") or self._decide("GET"):
                return
            parsed = urllib.parse.urlparse(self.path)
            asset = vendor_asset(parsed.path)
            if asset is not None:
                self._send(200, asset.body, asset.content_type, asset.headers)
                return
            path = parsed.path.rstrip("/") or "/"
            qs = urllib.parse.parse_qs(parsed.query)
            if path in ("/", "/desk"):
                self._send(200, TERMINAL_HTML.encode("utf-8"), "text/html; charset=utf-8")
                return
            if path == "/favicon.ico":
                self._send(200, _FAVICON_SVG, "image/svg+xml", {"Cache-Control": "public, max-age=86400"})
                return
            if path == "/health":
                self._send(200, b'{"status":"ok"}', "application/json")
                return
            if path == "/desk/api/overview":
                ref = qs.get("refresh", ["0"])[0] in ("1", "true", "yes")
                try:
                    data = build_desk_overview(refresh=ref)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/live-options":
                side = qs.get("side", ["bull_put"])[0]
                try:
                    data = build_desk_live_options(side=side)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/quotes":
                raw_t = qs.get("tickers", [""])[0]
                syms = [x.strip().upper() for x in raw_t.split(",") if x.strip()]
                try:
                    data = run_desk_live_quotes(syms)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/express":
                try:
                    data = build_desk_express(
                        ticker=qs.get("ticker", ["SPY"])[0],
                        direction=qs.get("dir", ["BULLISH"])[0],
                        target_pct=float(qs.get("target", ["8"])[0]),
                        days=int(qs.get("days", ["30"])[0]),
                        risk_usd=float(qs.get("risk", ["500"])[0]),
                        account_type=qs.get("account", ["tfsa"])[0],
                        owns_100=qs.get("owns", ["0"])[0] in ("1", "true", "yes"),
                        allow_live=qs.get("live", ["1"])[0] not in ("0", "false"),
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/scan":
                try:
                    data = build_desk_options_scan(
                        strategy=qs.get("strategy", ["all"])[0],
                        query=qs.get("q", [""])[0],
                        live=qs.get("live", ["0"])[0] in ("1", "true", "yes"),
                        scope=qs.get("scope", ["auto"])[0],
                        tickers=qs.get("tickers", [""])[0],
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/discover":
                try:
                    data = build_desk_discover()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/chain":
                try:
                    data = build_desk_options_chain(
                        ticker=qs.get("ticker", ["SPY"])[0],
                        expiration=qs.get("exp", [""])[0] or None,
                        band_pct=float(qs.get("band", ["0.12"])[0]),
                        live=qs.get("live", ["0"])[0] in ("1", "true", "yes"),
                    )
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/intel":
                try:
                    data = build_desk_options_intel()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/forensics":
                try:
                    lim = int(qs.get("limit", ["100"])[0])
                    data = build_desk_options_forensics(limit=lim)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/options/replay/stats":
                try:
                    data = build_desk_options_replay_stats()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/unified-portfolio":
                try:
                    data = build_desk_unified_portfolio()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/execution-coach":
                try:
                    data = build_desk_execution_coach()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/pending-markouts":
                try:
                    data = build_desk_pending_markouts()
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/api/mission-control":
                try:
                    ver = qs.get("verify", ["1"])[0] not in ("0", "false")
                    data = build_desk_mission_control(verify_scripts=ver)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            if path == "/desk/reports":
                self._send(200, build_reports_index_html().encode("utf-8"), "text/html; charset=utf-8")
                return
            if path.startswith("/desk/api/card/"):
                tk = urllib.parse.unquote(path.split("/desk/api/card/", 1)[1]).strip()
                try:
                    data = build_desk_card(tk)
                    self._send(200, json.dumps(data).encode("utf-8"), "application/json")
                except Exception as exc:
                    self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")
                return
            self._send(404, b'{"error":"not found"}', "application/json")

        def do_POST(self) -> None:
            if self._crypto("POST") or self._decide("POST"):
                return
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path.rstrip("/") or "/"
            try:
                if path == "/desk/api/update-prices":
                    body = self._read_json()
                    data = run_desk_price_update(expand=bool(body.get("expand", False)))
                elif path == "/desk/api/alpha/refresh":
                    body = self._read_json()
                    data = run_desk_alpha_refresh(
                        chain_limit=int(body.get("chain_limit", 60)),
                        include_hotlist=bool(body.get("include_hotlist", True)),
                    )
                elif path == "/desk/api/log-pick":
                    data = run_desk_log_pick(self._read_json())
                elif path == "/desk/api/close-pick":
                    data = run_desk_close_pick(self._read_json())
                elif path == "/desk/api/import-ws-csv":
                    data = run_desk_import_ws_csv(self._read_json())
                elif path == "/desk/api/profile":
                    data = run_desk_update_profile(self._read_json())
                elif path == "/desk/api/rebalance-apply":
                    data = run_desk_apply_rebalance()
                elif path == "/desk/api/options/analyze":
                    data = run_desk_options_analyze(self._read_json())
                elif path == "/desk/api/options/paper-log":
                    data = run_desk_paper_log_option(self._read_json())
                elif path == "/desk/api/options/replay/new":
                    data = run_desk_options_replay_new(self._read_json())
                elif path == "/desk/api/options/replay/resolve":
                    data = run_desk_options_replay_resolve(self._read_json())
                elif path == "/desk/api/stage-ticket":
                    data = run_desk_stage_ticket(self._read_json())
                elif path == "/desk/api/log-fill":
                    data = run_desk_log_fill(self._read_json())
                elif path == "/desk/api/fill-markout":
                    data = run_desk_fill_markout(self._read_json())
                elif path == "/desk/api/core-holdings":
                    data = run_desk_core_holdings(self._read_json())
                elif path == "/desk/api/close-option":
                    data = run_desk_close_option(self._read_json())
                else:
                    self._send(404, b'{"error":"not found"}', "application/json")
                    return
                self._send(200, json.dumps(data).encode("utf-8"), "application/json")
            except Exception as exc:
                self._send(500, json.dumps({"error": str(exc)}).encode("utf-8"), "application/json")

    class _ReusableThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = _ReusableThreadingHTTPServer((host, int(port)), _Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


TERMINAL_HTML = """<!doctype html>
<html lang="en" data-theme="amber_crt">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Options Desk — Stocks &amp; TFSA</title>
<style>
/*SHARED_CSS*/
.cmd-inline { display:flex; align-items:center; gap:6px; flex:1 1 260px; max-width:400px; }
.cmd-inline input { flex:1 1 180px; min-width:140px; border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); }
.tool-group { margin-left:auto; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
.toast { font-size:11.5px; color:var(--info); padding:2px 8px; border-radius:4px; background:var(--blue-bg); border:1px solid color-mix(in srgb,var(--blue) 35%,var(--line)); max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.card h3 {
  margin:0 0 10px 0; font-size:14px; font-weight:700; color:var(--strong);
  border-bottom:1px solid color-mix(in srgb,var(--line) 75%,transparent); padding-bottom:8px;
  display:flex; justify-content:space-between; align-items:center; gap:8px 12px; flex-wrap:wrap;
}
.card h3 .sub-note { font-size:12px; font-weight:500; color:var(--muted); white-space:nowrap; }
.card h4 { margin:0 0 8px; font-size:13px; font-weight:700; color:var(--strong); }
.led-row { display:flex; flex-wrap:wrap; gap:8px; }
.led { padding:4px 9px; border-radius:5px; border:1px solid var(--line); background:var(--panel); font-size:11.5px; display:inline-flex; align-items:center; gap:5px; }
.led .dot { display:inline-block; width:7px; height:7px; border-radius:50%; flex-shrink:0; }
.dot.OK { background:var(--good); } .dot.WARN { background:var(--warn); } .dot.STALE { background:var(--bad); }
svg { width:100%; height:auto; display:block; }
.bar-wrap { height:8px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:999px; overflow:hidden; margin-top:4px; }
.bar-fill { height:100%; background:var(--amber); border-radius:999px; }
.mono-pre { white-space:pre-wrap; font-size:12px; color:var(--ink); margin:0; line-height:1.5; }
.dropzone {
  border:1px dashed color-mix(in srgb,var(--amber) 70%,var(--line)); border-radius:6px; padding:12px 14px;
  text-align:center; cursor:pointer; background:var(--bg); margin-top:10px; font-size:12.5px; color:var(--muted);
  transition:border-color .12s ease, background .12s ease, color .12s ease;
}
.dropzone:hover, .dropzone.over { background:var(--panel); border-style:solid; border-color:var(--amber); color:var(--strong); }
.ritual-step { border:1px solid var(--line); border-left:3px solid var(--amber); padding:10px 13px; margin:8px 0; background:var(--panel); border-radius:6px; }
.form-row { display:flex; gap:8px; flex-wrap:wrap; align-items:flex-end; margin-bottom:10px; }
.form-row label { display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--muted); }
.form-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(108px,1fr)); gap:8px 10px; align-items:end; margin-bottom:10px; }
.form-grid.cols-3 { grid-template-columns:repeat(3,minmax(0,1fr)); }
.form-grid.picks-grid { grid-template-columns:repeat(4,minmax(0,1fr)); }
.form-grid.picks-grid .span2 { grid-column:span 2; }
@media (max-width:720px) { .form-grid.cols-3, .form-grid.picks-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.inp { min-width:0; }
.modal-bg {
  position:fixed; inset:0; background:rgba(0,0,0,0.65); backdrop-filter:blur(2px); z-index:50;
  display:none; align-items:center; justify-content:center; padding:16px;
}
.modal-bg.open { display:flex; }
.modal-box {
  background:var(--surface); border:1px solid var(--line-strong); border-radius:var(--radius-lg);
  padding:18px 20px; width:420px; max-width:96vw; max-height:90vh; overflow-y:auto; box-shadow:var(--shadow-lg);
}
.modal-box.wide { width:640px; }
.gate-row { display:flex; gap:8px; align-items:flex-start; padding:6px 10px; margin:5px 0; border-radius:5px; background:var(--panel); border:1px solid var(--line); font-size:12px; }
.subcard { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; min-width:0; }
.subcard-head { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
.kpi-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
@media (max-width:1024px) { .kpi-grid { grid-template-columns:1fr; } }
.core-row { margin-bottom:10px; }
.core-row:last-child { margin-bottom:0; }
.core-top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:12.5px; }
.rebal-head { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
.svg-legend { display:flex; flex-wrap:wrap; gap:6px 16px; font-size:11.5px; margin-bottom:6px; align-items:center; }
.svg-legend span { display:inline-flex; align-items:center; gap:6px; }
.svg-legend i { display:inline-block; width:14px; height:3px; border-radius:2px; }
.btn-pair { display:inline-flex; gap:4px; align-items:center; }
.pulse-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
@media (max-width:1024px) { .pulse-grid { grid-template-columns:1fr; } }
.pulse-tile { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 13px; display:flex; flex-direction:column; gap:6px; min-width:0; }
.pulse-head { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; font-weight:600; }
.pulse-main { display:flex; align-items:center; justify-content:space-between; gap:10px; min-width:0; }
.pulse-val { font-family:var(--font-mono); font-size:19px; font-weight:700; color:var(--strong); line-height:1.15; white-space:nowrap; }
.pulse-sub { font-size:11.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; }
.chart-svg { cursor:crosshair; }
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Options Desk</span>
      <span class="switch" aria-label="Desk switcher">
        <a href="/decide" title="Unified Decision Hub: Find, Evaluate &amp; Scorecard (press d)">[★] Decide</a>
        <span aria-current="page">[A] TFSA</span>
        <a href="/crypto" title="Crypto &amp; Leverage desk (press b)">[B] Crypto</a>
        <a href="/guide#stocks" title="Platform Guide for Decide, Stocks &amp; Crypto (press g)">[?] Guide</a>
      </span>
      <span id="h-xheat" class="up-badge tone-cool" onclick="showTab('book'); scrollToUnifiedPortfolio()" title="Combined Cross-Desk Risk Heat (TFSA + Picks + Options + Crypto)">X-HEAT —</span>
      <span class="right">
        <span id="status-toast" class="toast" role="status">Ready</span>
        <button class="btn" id="b-cmd" onclick="openDeskCmd()" title="Command palette (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" onclick="loadAll(true)" title="Refresh desk data (press r)">Refresh</button>
        <button class="btn" id="b-density" onclick="toggleDensity()" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" onclick="cycleTheme()" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="ritual" onclick="showTab('ritual')">0 60s Ritual</button>
      <button role="tab" class="active" aria-selected="true" data-tab="today" onclick="showTab('today')">1 Today &amp; TFSA</button>
      <button role="tab" data-tab="sectors" onclick="showTab('sectors')">2 Sectors &amp; RRG</button>
      <button role="tab" data-tab="alpha" onclick="showTab('alpha')">3 Alpha Labs</button>
      <button role="tab" data-tab="book" onclick="showTab('book')">4 Ghost Race &amp; Book</button>
      <button role="tab" data-tab="lab" onclick="showTab('lab')">5 Mission Lab</button>
      <button role="tab" data-tab="card" onclick="showTab('card')">6 Evidence Card</button>
      <button role="tab" data-tab="sandbox" onclick="showTab('sandbox'); runSandbox()">7 Payoff Sandbox</button>
      <button role="tab" data-tab="options" title="OPTIONS HUB" onclick="showTab('options'); loadOptionsScan(false)">8 Options Hub</button>
      <button role="tab" data-tab="discover" title="DISCOVERY (800+)" onclick="showTab('discover'); loadDiscover(false)">9 Discovery (800+)</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="ctx-deck">
    <div class="ctx-row">
      <span id="tb-spy" class="pill">SPY —</span>
      <span id="tb-vix" class="pill">VIX —</span>
      <span id="tb-regime" class="pill">—</span>
      <span id="tb-exec" class="pill" title="H4 OPRA execution window (ET)">CLK —</span>
      <span id="tb-heat" class="pill" style="cursor:pointer" onclick="showTab('book')" title="Open portfolio heat vs cap">HEAT —</span>
      <span id="tb-xheat" class="pill info" style="cursor:pointer" onclick="showTab('book'); scrollToUnifiedPortfolio()" title="Combined Cross-Desk Risk Heat (BTC-SPY correlation adjusted)">X-HEAT —</span>
      <span id="tb-guard" class="pill info" style="cursor:pointer" onclick="showTab('book')" title="Core TFSA Sleeve drawdown stop-rule state (docs/CORE_SLEEVE_STOP_RULES.md)">SLEEVE —</span>
      <span id="tb-xregime" class="pill info" style="cursor:pointer" onclick="location.href='/decide?tab=thesis'" title="Cross-asset Macro x Vol x Trend Regime Posture (open Decide Catalyst &amp; Thesis tab)">POSTURE —</span>
      <span id="tb-uni" class="pill info" style="cursor:pointer" onclick="showTab('discover'); loadDiscover(false)" title="Tracked equities / expanded target &amp; archived chains">UNI —</span>
      <span id="tb-macro" class="muted" style="margin-left:auto">Next: —</span>
    </div>
    <div class="ctx-row subtle">
      <div class="cmd-inline">
        <input id="cmd-in" placeholder="[:] NVDA · NVDA WB · DISCOVER · SCAN"/>
        <button class="btn go" onclick="runCmd()">Go</button>
      </div>
      <div class="tool-group">
        <button class="btn good-btn" onclick="scanLiveEtfs('bull_put')">Live ETFs</button>
        <button class="btn" onclick="openQuickFillModal()">Log Fill</button>
        <button class="btn" onclick="updatePricesLive(false)">Upd Prices</button>
        <button class="btn" onclick="refreshAlphaLive()">Upd Alpha</button>
        <button class="btn" id="btn-live-tape" onclick="toggleLiveTape()">Live Tape: OFF</button>
        <a class="btn" href="/desk/reports" target="_blank">Reports</a>
      </div>
    </div>
  </div>
  <!-- [0] 60-SECOND MORNING RITUAL -->
  <div id="tab-ritual" class="tab">
    <div class="card">
      <h3>60-Second Morning Ritual <span id="r-grade" class="pill good">—</span></h3>
      <div id="r-steps">Loading morning checklist…</div>
    </div>
  </div>

  <!-- [1] TODAY -->
  <div id="tab-today" class="tab active">
    <div class="grid">
      <div class="card c12" id="t-pulse-card" style="padding:12px 14px">
        <div id="t-pulse" class="pulse-grid">
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
        </div>
      </div>
      <div class="card c12">
        <h3>
          <span>Best Action Today &amp; Calibrated 0DTE→240D Evidence Strip</span>
          <span id="t-o1-meter" class="muted" style="font-weight:400;text-transform:none"></span>
        </h3>
        <div id="t-best-actions" class="kpi-grid" style="margin-bottom:10px"></div>
        <div style="overflow-x:auto">
          <table id="t-dte-strip"><thead><tr><th>Bucket</th><th>Evidence</th><th>Example</th><th class="num">Mid / Limit(k≤.35)</th><th class="num">Fric%</th><th class="num">Cal P(Win)</th><th class="num">PF / Tail</th><th>Action</th></tr></thead><tbody></tbody></table>
        </div>
      </div>
      <div class="card c7">
        <h3>Morning Desk Dispatch <span id="t-asof" class="muted"></span></h3>
        <div id="t-plan">Loading…</div>
      </div>
      <div class="card c5">
        <h3><span>Core TFSA Sleeve (PROVEN · Wealthsimple USD)</span><span><span id="t-guard" class="pill info" style="margin-right:6px">SLEEVE —</span><span id="t-sgov" class="badge b-green"></span></span></h3>
        <div id="t-core"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Live 60-120d Wide ETF Spreads (Test O1 · Limit Only · Taxable)</span>
          <span class="btn-pair">
            <button class="btn good-btn" onclick="scanLiveEtfs('bull_put')">Scan Bull Puts</button>
            <button class="btn" onclick="scanLiveEtfs('bear_call')">Scan Bear Calls</button>
          </span>
        </h3>
        <div id="t-live-meta" class="muted" style="margin-bottom:8px">Click "Scan Bull Puts" or "Live ETFs" above to pull fresh Yahoo option chains live.</div>
        <div class="scroll"><table id="t-live-etfs"><thead><tr><th>Ticker</th><th>Exp / DTE</th><th>Strikes</th><th class="num">Short Δ</th><th class="num">Mid</th><th class="num">Min Limit</th><th class="num">Spread%</th><th class="num">Max Risk</th><th>Flags</th><th>Stage</th></tr></thead><tbody><tr><td colspan="10" class="muted">Not scanned yet — click Scan Bull Puts.</td></tr></tbody></table></div>
        <div id="t-live-skipped" class="muted" style="margin-top:6px;font-size:11.5px"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Unified Opportunity Radar <span class="sub-note">Click row for Evidence Card · Stage for auto-sized ticket</span></span>
          <button class="btn" id="btn-radar-div" onclick="toggleRadarDiversify()">Diversify: OFF</button>
        </h3>
        <div class="scroll"><table id="t-radar"><thead><tr><th>Tier</th><th>Ticker</th><th>Strategy</th><th>Dir</th><th class="num">Match</th><th class="num">Cost</th><th>Flags</th><th>Setup</th><th>Stage</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [2] SECTORS RRG -->
  <div id="tab-sectors" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3><span>4-Quadrant Sector Rotation Graph (RRG)</span><span class="sub-note">RS 3m vs Acceleration</span></h3>
        <div id="s-rrg"></div>
        <div id="s-rrg-read"></div>
      </div>
      <div class="card c6">
        <h3>16-ETF Outlook Ranking (PROVEN Order)</h3>
        <div class="scroll"><table id="s-board"><thead><tr><th>#</th><th>ETF</th><th>21d</th><th>Sector</th><th>Call</th><th class="num">Core%</th><th class="num">RS 1m</th><th class="num">RS 3m</th><th class="num">&gt;200d</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [3] ALPHA LABS -->
  <div id="tab-alpha" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3>Option-Implied Signals → Trade SHARES <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-skew"><thead><tr><th>Ticker</th><th class="num">Spot</th><th class="num">CW IV Spread</th><th class="num">Put Smirk</th><th class="num">Net GEX ($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Macro Plumbing &amp; Alt-Data <span class="pill info">CONTEXT</span></h3>
        <div id="a-macro">Loading…</div>
      </div>
      <div class="card c6">
        <h3>OCC Market-Wide Option Volume / OI Surges <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-occ"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th class="num">1d OI Δ%</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Taxable ETF Calendar Spreads (Front IV &gt; Back IV) <span class="pill warn">TAXABLE_ONLY</span></h3>
        <div class="scroll"><table id="a-cal"><thead><tr><th>ETF</th><th>Front/Back</th><th class="num">Strike</th><th class="num">IV Diff</th><th class="num">Mid Debit</th><th class="num">Fric%</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>FINRA Reg SHO Daily Short-Volume &amp; ATS Dark-Pool Flow <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-finra"><thead><tr><th>Ticker</th><th>Date</th><th class="num">Short%</th><th class="num">20d Avg%</th><th class="num">Z-Score</th><th class="num">ATS Avg Blk</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>SEC EDGAR Events (Form 10 Spinoffs · 13D Activists · 8-K Guidance · 10-K Supply Chain · Buybacks) <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-edgar"><thead><tr><th>Type</th><th>Ticker</th><th>Filed</th><th>Headline / Metric</th><th>Source</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [4] GHOST RACE & BOOK -->
  <div id="tab-book" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Portfolio Heat &amp; 3-Bucket P&amp;L Attribution (Edge vs Slippage vs Discipline)</span>
          <button class="btn good-btn" onclick="openQuickFillModal()">+ Log Real Fill</button>
        </h3>
        <div id="b-heat-strip" style="margin-bottom:10px"></div>
        <div id="b-attr-strip" class="kpi-grid"></div>
      </div>
      <div class="card c12" id="b-unified-card">
        <h3>
          <span>Unified Cross-Desk Portfolio Greeks &amp; Joint Crisis Stress Test</span>
          <span id="b-unified-meta" class="sub-note">TFSA Core + Equity Picks + Options (BS) + Crypto Paper / HL Wallet</span>
        </h3>
        <div id="b-unified"><span class="muted">Loading cross-desk Greeks &amp; joint crisis stress test…</span></div>
      </div>
      <div class="card c12">
        <h3><span>Ghost Benchmark Race (Normalized Base = 100)</span><span id="b-race-meta" class="sub-note"></span></h3>
        <div id="b-race-svg"></div>
        <div id="b-race-read"></div>
      </div>
      <div class="card c7">
        <h3><span>Open &amp; Closed Stock/ETF Picks (data/own_picks.db)</span><span id="lg-size-hint" class="sub-note"></span></h3>
        <div class="form-grid picks-grid">
          <label class="f">Ticker<input id="lg-tk" class="inp" placeholder="NVDA" oninput="syncPickChartReadBadge()"/></label>
          <label class="f">Entry $<input id="lg-px" class="inp" placeholder="125.00" oninput="autoSizePickShares()"/></label>
          <label class="f">Stop $<input id="lg-st" class="inp" placeholder="116.00" oninput="autoSizePickShares()"/></label>
          <label class="f">Shares<input id="lg-sh" class="inp" placeholder="Auto"/></label>
          <label class="f">Target $<input id="lg-tg" class="inp" placeholder="145.00"/></label>
          <label class="f span2">Playbook<select id="lg-pb" class="inp">
            <option value="equity_pullback">equity_pullback</option>
            <option value="vol_managed_outlook">vol_managed_outlook</option>
            <option value="discretionary">discretionary</option>
          </select></label>
          <button class="btn good-btn" style="min-height:var(--ctrl-h)" onclick="submitLogPick()">+ Log Pick</button>
        </div>
        <div class="thesis-lock">
          <div class="thesis-lock-head">
            <span>Pre-Trade Thesis Lock (optional)</span>
            <span id="lg-cr-badge" class="thesis-lock-meta"><span class="muted">Chart Read auto-attaches from Evidence Card</span></span>
          </div>
          <div class="thesis-lock-row">
            <input id="lg-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (e.g. RSI(2) pullback to 50d SMA in FAVOR sector)"/>
            <select id="lg-setup" aria-label="Pick setup tag">
              <option value="">Setup tag (optional)</option>
              <option value="PULLBACK">Uptrend Pullback</option>
              <option value="BREAKOUT">Breakout</option>
              <option value="VOL_MANAGED">Vol-Managed Core</option>
              <option value="EVENT_CATALYST">Catalyst / Drift</option>
              <option value="MEAN_REVERT">Mean Reversion</option>
              <option value="DISCRETIONARY">Discretionary</option>
            </select>
          </div>
        </div>
        <div class="scroll"><table id="b-picks"><thead><tr><th>ID</th><th>Date</th><th>Ticker</th><th>Playbook / Thesis</th><th class="num">Entry</th><th class="num">Now</th><th class="num">P&amp;L%</th><th>Status / Action</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c5">
        <h3>CRA TFSA Safety, 15% Tax-Drag &amp; Wealthsimple Sync</h3>
        <div id="b-safety"></div>
        <div class="form-grid cols-3" style="margin-top:8px">
          <label class="f">TFSA ($)<input id="pf-tfsa" class="inp" placeholder="15000" title="TFSA Balance (USD)"/></label>
          <label class="f">Risk ($)<input id="pf-risk" class="inp" placeholder="300" title="Per-trade risk budget (USD)"/></label>
          <label class="f">Cash ETF<input id="pf-cash" class="inp" placeholder="SGOV"/></label>
          <label class="f">Room CAD<input id="pf-room" class="inp" placeholder="7000"/></label>
          <label class="f">YTD CAD<input id="pf-ytd" class="inp" placeholder="0"/></label>
          <button class="btn go" style="min-height:var(--ctrl-h)" onclick="saveProfileWeb()">Save Profile</button>
        </div>
        <div id="ws-drop" class="dropzone" onclick="document.getElementById('ws-file').click()">
          Drop Wealthsimple Activity CSV here (or click to browse) — idempotent zero-typing sync
          <input type="file" id="ws-file" accept=".csv" style="display:none" onchange="handleWsFile(this.files[0])"/>
        </div>
        <div id="b-rebal" style="margin-top:12px"></div>
        <div id="b-core-holdings" style="margin-top:12px"></div>
      </div>
      <div class="card c12">
        <h3><span>Open Paper Options Book (paper_trades.db)</span><span class="sub-note">21 DTE / 50% TP Alerts &amp; 1-Click Close</span></h3>
        <div class="scroll"><table id="b-open-opts"><thead><tr><th>ID</th><th>Ticker</th><th>Strategy / Thesis</th><th>Exp / DTE</th><th>Strikes</th><th class="num">Entry</th><th class="num">Qty</th><th class="num">Risk $</th><th>Alert</th><th>Action</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12" id="b-exec-coach-card">
        <h3>
          <span>Execution Edge Coach (H4 OPRA Timing · Realized Limit k vs 0.35 O1 Hurdle)</span>
          <span id="b-ec-meta" class="sub-note">data/fills.db</span>
        </h3>
        <div id="b-o1-sprint"></div>
        <div id="b-exec-coach"><span class="muted">Loading execution edge audit…</span></div>
      </div>
      <div class="card c12" id="b-opt-forensics-card">
        <h3><span>Options Path Forensics (MAE / MFE · 50%-TP / 21-DTE Counterfactual · Δ/Θ/Vega Split)</span><span id="b-of-meta" class="sub-note">Reconstructed strictly from archived two-sided chain quotes</span></h3>
        <div id="b-opt-forensics"><span class="muted">Loading closed options path forensics…</span></div>
      </div>
    </div>
  </div>

  <!-- [5] MISSION LAB -->
  <div id="tab-lab" class="tab">
    <div class="grid">
      <div class="card c12" id="l-mission-control-card">
        <h3>
          <span>Locked-Study Mission Control · 2027 Unlock Readiness (Counts &amp; Capture Health ONLY)</span>
          <span style="display:flex;align-items:center;gap:8px">
            <span id="l-mc-meta" class="sub-note">14 locked studies · zero forward returns read</span>
            <button class="btn" onclick="loadMissionControl(true)">Re-verify Dry-Run</button>
          </span>
        </h3>
        <div id="l-mission-control"><span class="muted">Loading locked-study countdown &amp; capture-gap alerts…</span></div>
      </div>
      <div class="card c12">
        <h3>Data Pipeline Heartbeat LEDs</h3>
        <div id="l-leds" class="led-row"></div>
      </div>
      <div class="card c12">
        <h3>Daily Archive Capture Health (5-Session Proof) &amp; Test O1 Fill Meter</h3>
        <div id="l-capture">Loading capture health…</div>
      </div>
      <div class="card c6">
        <h3>10-Second Post-Mortem Mistake Cost Analytics</h3>
        <div class="scroll"><table id="l-mistakes"><thead><tr><th>Tag</th><th class="num">Trades</th><th class="num">Win%</th><th class="num">Avg Ret</th><th class="num">Net $</th></tr></thead><tbody></tbody></table></div>
        <h3 style="margin-top:16px">Preregistered Experiment Clocks</h3>
        <div id="l-clocks"></div>
      </div>
      <div class="card c6">
        <h3>Playbook Evidence Registry (configs/playbooks.json)</h3>
        <div class="scroll"><table id="l-playbooks"><thead><tr><th>Tier</th><th>Playbook</th><th>Accounts</th><th>Horizon</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [6] EVIDENCE CARD -->
  <div id="tab-card" class="tab">
    <div class="card">
      <h3 id="c-title">Evidence Card <span class="muted">Type any ticker in the command bar above</span></h3>
      <div id="c-body" class="muted">Select a ticker from Radar, Sectors, or type NVDA in the top command bar.</div>
    </div>
  </div>

  <!-- [7] INTERACTIVE PAYOFF + SVI SANDBOX -->
  <div id="tab-sandbox" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>Interactive Payoff &amp; SVI Probability Sandbox <span id="sb-meta" class="muted"></span></h3>
        <div class="form-row">
          <label>Ticker <input id="sb-tk" class="inp" style="width:76px" value="SPY"/></label>
          <label>Dir <select id="sb-dir" class="inp"><option value="BULLISH">BULLISH</option><option value="BEARISH">BEARISH</option><option value="NEUTRAL">NEUTRAL</option></select></label>
          <label>Target <input id="sb-tgt" type="range" min="-25" max="25" value="8" oninput="document.getElementById('sb-tgt-v').textContent=(this.value>=0?'+':'')+this.value+'%'" onchange="runSandbox()"/><span id="sb-tgt-v">+8%</span></label>
          <label>Days <input id="sb-days" type="range" min="7" max="180" value="30" oninput="document.getElementById('sb-days-v').textContent=this.value+'d'" onchange="runSandbox()"/><span id="sb-days-v">30d</span></label>
          <label>Risk $ <input id="sb-risk" class="inp" style="width:74px" value="300"/></label>
          <label>Acct <select id="sb-acct" class="inp" onchange="runSandbox()"><option value="tfsa">TFSA</option><option value="taxable">Taxable</option></select></label>
          <label><input id="sb-owns" type="checkbox" onchange="runSandbox()"/> Own 100sh</label>
          <button class="btn good-btn" onclick="runSandbox()">Run Sandbox</button>
        </div>
        <div id="sb-verdict" style="margin:6px 0;font-weight:700"></div>
      </div>
      <div class="card c6">
        <h3>SVI / Market Probability Curve &amp; Share Payoff</h3>
        <div id="sb-svg"></div>
        <div id="sb-chart-read"></div>
      </div>
      <div class="card c6">
        <h3>Vehicle Comparison &amp; Walk-Away Ticket <button class="btn" onclick="copyTicket()">Copy Ticket</button></h3>
        <div class="scroll"><table id="sb-table"><thead><tr><th>Vehicle</th><th>TFSA</th><th class="num">Risk</th><th class="num">Fric%</th><th class="num">Your Edge</th><th class="num">Win%</th></tr></thead><tbody></tbody></table></div>
        <pre id="sb-ticket" class="mono-pre" style="margin-top:10px;padding:10px 12px;background:var(--bg);border:1px solid var(--line);border-radius:6px"></pre>
      </div>
    </div>
  </div>

  <!-- [8] OPTIONS HUB (Multi-Strategy Scanner + T-Shaped Chain Matrix + Flow & Vol Intel) -->
  <div id="tab-options" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Multi-Strategy Options Scanner, T-Shaped Chain Matrix &amp; Flow Intel</span>
          <span>
            <button class="btn active" id="oh-btn-scan" onclick="showOptSub('scan')">Scanner</button>
            <button class="btn" id="oh-btn-chain" onclick="showOptSub('chain')">Chain Matrix</button>
            <button class="btn" id="oh-btn-intel" onclick="showOptSub('intel')">Flow &amp; Vol Intel</button>
            <button class="btn" id="oh-btn-replay" onclick="showOptSub('replay')">Replay</button>
          </span>
        </h3>
        <div id="oh-pane-scan">
          <div class="form-row">
            <select id="oh-strat" class="inp" onchange="loadOptionsScan(false)">
              <option value="all">All Strategies</option>
              <option value="surface">Surface Optimizer [BEST · TAX]</option>
              <option value="covered_call">Covered Calls [TFSA OK]</option>
              <option value="long_call">Long Call [TFSA OK]</option>
              <option value="long_put">Long Put [TFSA OK]</option>
              <option value="bull_put">Bull Put [O1 · TAX]</option>
              <option value="calendar">Calendar [WATCHLIST · TAX]</option>
              <option value="bear_call">Bear Call [CAUTION · TAX]</option>
              <option value="iron_condor">Iron Condor [CAUTION · TAX]</option>
              <option value="short_put">Short Put [TAXABLE]</option>
            </select>
            <select id="oh-scope" class="inp" title="Universe Scope for Archive / Live Options Scan">
              <option value="auto">Scope: All Archived DB</option>
              <option value="core60">Scope: Core Liquid (60)</option>
              <option value="broad150">Scope: Broad Market (190+)</option>
              <option value="hotlist">Scope: Dynamic Flow Hotlist (OCC/FINRA/EDGAR)</option>
              <option value="custom">Scope: Custom Tickers →</option>
            </select>
            <input id="oh-tickers" class="inp" style="width:170px" placeholder="Custom: RKLB,HOOD,SOFI,APP"/>
            <input id="oh-q" class="inp" style="width:210px" placeholder="Filter: tfsa clean fric<12% dte>=30" oninput="renderOptScanRows()"/>
            <button class="btn good-btn" onclick="document.getElementById('oh-strat').value='surface';loadOptionsScan(false)">Surface Best</button>
            <button class="btn" onclick="document.getElementById('oh-strat').value='covered_call';loadOptionsScan(false)">Covered Call</button>
            <button class="btn" onclick="document.getElementById('oh-q').value='tfsa clean';renderOptScanRows()">TFSA Clean</button>
            <button class="btn" onclick="document.getElementById('oh-q').value='fric<12%';renderOptScanRows()">Fric&lt;12%</button>
            <button class="btn" onclick="loadOptionsScan(false)">Archive Scan</button>
            <button class="btn good-btn" onclick="loadOptionsScan(true)">Live Scan</button>
            <span id="oh-scan-note" class="muted"></span>
          </div>
          <div class="grid">
            <div class="c7" style="overflow-x:auto">
              <table id="oh-scan-tbl"><thead><tr><th>Badge</th><th>Ticker</th><th>Strategy</th><th>Exp</th><th>Strikes</th><th class="num">Mid</th><th class="num">Ref Price</th><th class="num">Fric%</th><th class="num">Risk$</th><th>TFSA</th></tr></thead><tbody></tbody></table>
            </div>
            <div class="c5">
              <div id="oh-scan-insp" class="card" style="background:var(--panel)"><span class="muted">Click any candidate row to inspect its 2D Price×IV Risk Heatmap, Stage an auto-sized ticket, or log a real fill.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-chain" style="display:none">
          <div class="form-row">
            <input id="oh-ch-tk" class="inp" style="width:82px" value="SPY" placeholder="Ticker"/>
            <select id="oh-ch-exp" class="inp" onchange="loadWebChain(false)"><option value="">Default (~35d)</option></select>
            <select id="oh-ch-band" class="inp" onchange="loadWebChain(false)">
              <option value="0.12">±12%</option><option value="0.20">±20%</option><option value="0.0">All</option>
            </select>
            <button class="btn" onclick="loadWebChain(false)">Load Archive</button>
            <button class="btn good-btn" onclick="loadWebChain(true)">Live Yahoo</button>
            <button class="btn" onclick="clearWebLegs()">Clear Legs</button>
            <span id="oh-ch-meta" class="muted"></span>
          </div>
          <div class="grid">
            <div class="c7" style="max-height:520px;overflow:auto">
              <table id="oh-ch-tbl" class="no-sort"><thead><tr><th>Stage C</th><th class="num">C.OI</th><th class="num">C.IV</th><th class="num">C.Δ</th><th class="num">C.Bid/Ask</th><th style="text-align:center">STRIKE</th><th class="num">P.Bid/Ask</th><th class="num">P.Δ</th><th class="num">P.IV</th><th class="num">P.OI</th><th>Stage P</th></tr></thead><tbody></tbody></table>
            </div>
            <div class="c5">
              <div class="form-row">
                <label>T+<span id="oh-t-v">0</span>d <input id="oh-t-sl" type="range" min="0" max="60" value="0" oninput="document.getElementById('oh-t-v').textContent=this.value" onchange="analyzeWebLegs()"/></label>
                <label>IV <span id="oh-iv-v">0</span>% <input id="oh-iv-sl" type="range" min="-30" max="30" value="0" oninput="document.getElementById('oh-iv-v').textContent=(this.value>=0?'+':'')+this.value" onchange="analyzeWebLegs()"/></label>
              </div>
              <div id="oh-ch-insp" class="card" style="background:var(--panel)"><span class="muted">Load a ticker to view IV Smile, Dealer GEX walls, or click +B/-S on strikes to build a live multi-leg payoff &amp; 2D Risk Surface.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-intel" style="display:none">
          <div class="form-row">
            <button class="btn good-btn" onclick="loadOptionsIntel()">Refresh Local Intel</button>
            <span id="oh-intel-meta" class="muted">Zero-network Flow &amp; Vol Intel (UOA, OCC, Vol VRP, Skew/GEX, FINRA Reg SHO).</span>
          </div>
          <div class="grid">
            <div class="c6">
              <div class="subcard">
                <h4>Vol-Intel VRP (IV vs RV20 &amp; IV/RV Ratio)</h4>
                <div class="scroll"><table id="oi-vol"><thead><tr><th>Ticker</th><th class="num">IV%</th><th class="num">RV20%</th><th class="num">VRP(vp)</th><th class="num">IV/RV</th><th class="num">1d ΔIV</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>Unusual Options Activity (Chain Archive UOA)</h4>
                <div class="scroll"><table id="oi-uoa"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th>Flag</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>FINRA Reg SHO &amp; ATS Dark-Pool Flow</h4>
                <div class="scroll"><table id="oi-finra"><thead><tr><th>Ticker</th><th class="num">Short%</th><th class="num">20d%</th><th class="num">Z</th><th>Signal</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>OCC Surges &amp; Skew/GEX Leaders</h4>
                <div class="scroll"><table id="oi-skew"><thead><tr><th>Ticker</th><th class="num">Spot</th><th class="num">CW Spread</th><th class="num">Net GEX($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
          </div>
        </div>

        <div id="oh-pane-replay" style="display:none">
          <div class="form-row" style="justify-content:space-between;margin-bottom:8px">
            <span>
              <button class="btn good-btn" onclick="startOptionsReplay()">New Blind Chain</button>
              <label style="margin-left:8px">Limit k <input id="or-k" type="range" min="0" max="1" step="0.05" value="0.25" oninput="updateOptReplayK()"/> <b id="or-k-v">0.25</b> <span id="or-k-badge" class="pill good">O1 ≤0.35</span></label>
            </span>
            <span id="or-meta" class="muted">Masked historical archived chain surface · real follow-up quotes · zero lookahead</span>
          </div>
          <div id="or-body"><p class="muted">Click <b>New Blind Chain</b> to sample a masked archived chain snapshot with as-of GEX, IV Smile, Term Structure &amp; Chart Read.</p></div>
          <div id="or-stats" style="margin-top:12px"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- [9] BROAD MARKET DISCOVERY (11 Evidence Lenses + 800+ Stock & ETF Screener) -->
  <div id="tab-discover" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Broad Market Discovery (11 Evidence Lenses &amp; Full 800+ Stock/ETF Screener)</span>
          <span>
            <button class="btn active" id="disc-btn-screen" onclick="showDiscSub('screen')">Broad Screener</button>
            <button class="btn" id="disc-btn-lenses" onclick="showDiscSub('lenses')">11 Evidence Lenses</button>
            <button class="btn good-btn" onclick="updatePricesLive(true)">+ Expand to 800+ Tickers</button>
            <button class="btn" onclick="loadDiscover(true)">Reload</button>
          </span>
        </h3>
        <div id="d-uni-banner" class="muted" style="margin-bottom:8px">Loading universe coverage…</div>

        <div id="disc-pane-screen">
          <div class="form-row">
            <input id="ds-q" class="inp" style="width:200px" placeholder="Search ticker, sector, tag…" oninput="renderBroadScreener()"/>
            <select id="ds-sec" class="inp" onchange="renderBroadScreener()">
              <option value="">All Sectors</option>
              <option value="XLK">XLK Tech</option><option value="SMH">SMH Semis</option>
              <option value="XLF">XLF Financials</option><option value="XLV">XLV Healthcare</option>
              <option value="XLE">XLE Energy</option><option value="XLI">XLI Industrials</option>
              <option value="XLY">XLY Discr</option><option value="XLP">XLP Staples</option>
              <option value="XLC">XLC Comm</option><option value="XLB">XLB Materials</option>
              <option value="XLU">XLU Utilities</option><option value="XLRE">XLRE REITs</option>
            </select>
            <button class="btn active" id="dsp-all" onclick="setBroadPreset('all')">All</button>
            <button class="btn good-btn" id="dsp-favor_leaders" onclick="setBroadPreset('favor_leaders')">FAVOR Leaders</button>
            <button class="btn" id="dsp-pullbacks" onclick="setBroadPreset('pullbacks')">Pullbacks</button>
            <button class="btn" id="dsp-hot_flow" onclick="setBroadPreset('hot_flow')">Hot Flow</button>
            <button class="btn" id="dsp-near_high" onclick="setBroadPreset('near_high')">Near 52wH</button>
            <button class="btn" id="dsp-oversold" onclick="setBroadPreset('oversold')">RSI(2)≤15</button>
            <button class="btn" id="dsp-options" onclick="setBroadPreset('options')">Has Options</button>
            <button class="btn" id="dsp-etfs" onclick="setBroadPreset('etfs')">ETFs</button>
            <span id="ds-count" class="muted"></span>
          </div>
          <div style="max-height:560px;overflow:auto">
            <table id="ds-tbl">
              <thead><tr><th>Ticker</th><th>Sec</th><th class="num">Spot</th><th class="num">1d%</th><th class="num">5d%</th><th class="num">12-1m%</th><th class="num">vs 200d</th><th class="num">vs 52wH</th><th class="num">RSI(2)</th><th class="num">RV20%</th><th class="num">DV($M)</th><th>Tags / Flags</th><th>Action</th></tr></thead>
              <tbody><tr><td colspan="13" class="muted">Click [9] DISCOVERY to load full market screen…</td></tr></tbody>
            </table>
          </div>
        </div>

        <div id="disc-pane-lenses" style="display:none">
          <div class="form-row" id="dl-pills"></div>
          <div id="dl-body" class="grid"></div>
        </div>
      </div>
    </div>
  </div>
</main>

<!-- Post-Mortem Close Pick Modal -->
<div id="close-modal" class="modal-bg">
  <div class="modal-box">
    <h3 style="margin-top:0;color:var(--primary)">Close Pick &amp; 10-Second Post-Mortem</h3>
    <div id="cm-label" style="margin-bottom:8px"></div>
    <div class="form-row"><label>Exit Price <input id="cm-px" class="inp" style="width:110px"/></label></div>
    <div class="form-row">
      <label>Post-Mortem Tag
        <select id="cm-tag" class="inp">
          <option value="PLAN_WORKED">1. Plan Worked</option>
          <option value="BAD_FILL">2. Bad Fill / Slippage</option>
          <option value="THESIS_WRONG">3. Thesis Wrong</option>
          <option value="REGIME_SHIFT">4. Regime Shift</option>
          <option value="BROKE_RULES">5. Broke My Rules</option>
          <option value="TIME_EXIT">6. Time Exit</option>
        </select>
      </label>
    </div>
    <div class="form-row"><input id="cm-note" class="inp" style="width:100%" placeholder="Short note (optional)"/></div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmClosePick()">Close Pick</button>
    </div>
  </div>
</div>

<!-- Close Paper Option Modal -->
<div id="close-opt-modal" class="modal-bg">
  <div class="modal-box">
    <h3 style="margin-top:0;color:var(--primary)">Close Paper Option Position</h3>
    <div id="co-label" style="margin-bottom:8px"></div>
    <div class="form-row"><label>Exit Price ($) <input id="co-px" class="inp" style="width:110px" placeholder="0.50"/></label></div>
    <div class="form-row">
      <label>Post-Mortem Tag
        <select id="co-tag" class="inp">
          <option value="PLAN_WORKED">1. Plan Worked (50% TP / 21d)</option>
          <option value="BAD_FILL">2. Bad Fill / Slippage</option>
          <option value="THESIS_WRONG">3. Thesis Wrong</option>
          <option value="REGIME_SHIFT">4. Regime Shift</option>
          <option value="BROKE_RULES">5. Broke Rules</option>
          <option value="TIME_EXIT">6. Time Exit</option>
        </select>
      </label>
    </div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseOptModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmCloseOption()">Close Option</button>
    </div>
  </div>
</div>

<!-- Unified Trade Staging Drawer & Real Fill Logger Modal -->
<div id="ticket-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span id="tm-title">Trade Staging Ticket &amp; Limit Ladder</span>
      <button class="btn" onclick="hideTicketModal()">✕ Close</button>
    </h3>
    <div id="tm-h4-banner" style="display:none"></div>
    <div id="tm-cooldown-banner" style="display:none"></div>
    <div id="tm-gates"></div>
    <div id="tm-sizing" class="subcard" style="margin:8px 0"></div>
    <div id="tm-book-impact" class="subcard" style="margin:8px 0;display:none"></div>
    <div class="thesis-lock" id="tm-thesis-wrap">
      <div class="thesis-lock-head">
        <span>Pre-Trade Thesis Lock (optional)</span>
        <span id="tm-cr-badge" class="thesis-lock-meta"></span>
      </div>
      <div class="thesis-lock-row">
        <input id="tm-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (saved with paper log / pick / fill)"/>
        <select id="tm-setup" aria-label="Staged setup tag">
          <option value="">Setup tag (optional)</option>
          <option value="O1_BULL_PUT">O1 Bull Put</option>
          <option value="PULLBACK">Uptrend Pullback</option>
          <option value="COVERED_CALL">Covered Call</option>
          <option value="DEBIT_VERTICAL">Debit Vertical</option>
          <option value="VOL_VRP">Rich Vol / VRP</option>
          <option value="BREAKOUT">Breakout</option>
          <option value="EVENT_CATALYST">Catalyst / Drift</option>
          <option value="DISCRETIONARY">Discretionary</option>
        </select>
      </div>
    </div>
    <div id="tm-o1-sprint"></div>
    <pre id="tm-ladder" class="mono-pre" style="padding:8px;background:var(--panel);border-radius:3px;font-size:11px;margin-bottom:8px"></pre>
    <div class="subcard" style="margin-bottom:8px">
      <div class="form-row" style="justify-content:space-between;margin-bottom:6px">
        <b id="tm-o1" style="font-size:11.5px;color:var(--strong)"></b>
        <span id="tm-o1-status" class="muted" style="font-size:11px"></span>
      </div>
      <div class="form-row" style="justify-content:space-between;margin-bottom:0">
        <span class="btn-pair">
          <button class="btn good-btn" onclick="quickLogFill(true)">✓ Log Limit Filled</button>
          <button class="btn" onclick="quickLogFill(false)">✕ Log Limit Aborted</button>
          <button class="btn" id="tm-log-paper-btn" onclick="logStagedWithThesis()">+ Paper Log with Thesis</button>
        </span>
        <button class="btn" onclick="copyStagedTicket()">Copy Broker Ticket</button>
      </div>
    </div>
    <hr style="border:0;border-top:1px solid var(--border);margin:10px 0"/>
    <h4 style="margin:0 0 6px;color:var(--primary)">Log Real Brokerage Fill Attempt (data/fills.db · Calibrates k)</h4>
    <div class="form-row">
      <select id="lf-broker" class="inp">
        <option value="wealthsimple">Wealthsimple</option>
        <option value="ibkr">IBKR</option>
      </select>
      <input id="lf-tk" class="inp" style="width:72px" placeholder="Ticker"/>
      <input id="lf-struct" class="inp" style="width:190px" placeholder="O1 Bull Put 550/520"/>
      <select id="lf-side" class="inp" onchange="updateLiveFillK()">
        <option value="BUY">BUY</option>
        <option value="SELL">SELL</option>
      </select>
    </div>
    <div class="form-row">
      <label>Bid <input id="lf-bid" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Ask <input id="lf-ask" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Limit <input id="lf-lim" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Fill <input id="lf-fill" class="inp" style="width:68px" placeholder="opt" oninput="updateLiveFillK()"/></label>
      <label>Wait(s) <input id="lf-wait" class="inp" style="width:60px" placeholder="120"/></label>
      <label><input id="lf-filled" type="checkbox" checked onchange="updateLiveFillK()"/> Filled</label>
    </div>
    <div class="form-row" style="justify-content:space-between">
      <span id="lf-k-badge" class="pill info">k = —</span>
      <span>
        <input id="lf-notes" class="inp" style="width:200px" placeholder="Notes (optional)"/>
        <button class="btn good-btn" onclick="submitRealFill()">Save Real Fill</button>
      </span>
    </div>
  </div>
</div>

<!-- O1 sprint: fills waiting for a post-fill markout -->
<div id="markout-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span>Post-Fill Markouts (combo mid 15+ minutes after each fill)</span>
      <button class="btn" onclick="hideMarkoutModal()">✕ Close</button>
    </h3>
    <p class="muted" style="font-size:12px;margin:0 0 8px">A live mid is used only when every saved leg has a two-sided quote; otherwise type the mid you see. Nothing is filled in. Values stay hidden until the O1 read at 20 fills.</p>
    <div id="markout-list"></div>
  </div>
</div>

<!-- Unified Command Palette Modal -->
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Command palette">
  <input id="cmd-dlg-in" class="cmd-input" type="search" placeholder="Jump: NVDA, SPY WB, CHAIN QQQ, SCAN bull_put, sectors, decide, crypto, density…" autocomplete="off"/>
  <div id="cmd-dlg-list" class="cmd-list"></div>
</dialog>

<script>
/*THEME_JS*/
/*UI_KIT_JS*/
let STATE = null;
let LIVE_TAPE_TIMER = null;
let CLOSING_PICK_ID = null;
let CLOSING_OPT_ID = null;
let LAST_TICKET_TEXT = '';
let LAST_STAGED_TICKET = '';
let LAST_STAGED_OBJ = null;
let LAST_SCAN_READ = null;
let RADAR_DIVERSIFY = false;
let SB_INIT_DONE = false;
let OH_INTEL_LOADED = false;
const BUSY_OPS = {};

async function apiFetch(url, opts = {}) {
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = { error: `HTTP ${resp.status} ${resp.statusText || 'Invalid response'}` };
  }
  if (!resp.ok) {
    throw new Error(data?.detail || data?.error || `HTTP ${resp.status}`);
  }
  if (data && typeof data === 'object' && data.error && data.ok === false) {
    throw new Error(data.error);
  }
  return data;
}

function setToast(msg, popTone) {
  const el = document.getElementById('status-toast');
  if (el) { el.textContent = msg; el.title = msg; }
  if (popTone && typeof showHudToast === 'function') showHudToast(msg, popTone);
}

function showTab(id) {
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('#tabs button').forEach(el => {
    const on = el.dataset.tab === id;
    el.classList.toggle('active', on);
    el.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  const pane = document.getElementById('tab-' + id);
  if (pane) pane.classList.add('active');
}

function _anyModalOpen() {
  return !!document.querySelector('.modal-bg.open');
}
function _closeOpenModals() {
  document.querySelectorAll('.modal-bg.open').forEach(el => el.classList.remove('open'));
}
document.addEventListener('click', e => {
  if (e.target && e.target.classList && e.target.classList.contains('modal-bg')) _closeOpenModals();
});

const DESK_CMDS = [
  ['TODAY', '1 Today & TFSA cockpit'],
  ['SECTORS', '2 Sectors & 5-Week Comet RRG'],
  ['ALPHA', '3 Alpha Labs (Skew, GEX, Macro, EDGAR)'],
  ['BOOK', '4 Ghost Benchmark Race & TFSA Book'],
  ['LAB', '5 Mission Lab & Pipeline Health'],
  ['SANDBOX', '7 Interactive Payoff + SVI Sandbox'],
  ['OPTIONS', '8 Multi-Strategy Options Hub'],
  ['DISCOVER', '9 Broad Discovery (800+ Screener)'],
  ['RITUAL', '0 60-Second Morning Ritual'],
  ['SPY', 'Evidence Card: SPY'],
  ['QQQ', 'Evidence Card: QQQ'],
  ['NVDA', 'Evidence Card: NVDA'],
  ['CHAIN SPY', 'T-Shaped Options Chain + Dealer GEX & IV Smile'],
  ['SPY WB', 'Payoff + SVI Sandbox for SPY'],
  ['SCAN bull_put', 'Scan 60-120d Bull Put spreads'],
  ['SCAN covered_call', 'Scan TFSA Covered Calls'],
  ['DECIDE', 'Go to [★] Decide Hub (/decide)'],
  ['CRYPTO', 'Go to [B] Crypto Desk (/crypto)'],
  ['GUIDE', 'Go to [?] Platform Guide (/guide#stocks)'],
  ['THEME', 'Cycle Dark / Slate / Paper theme'],
  ['DENSITY', 'Toggle Comfortable / Compact density'],
];
function openDeskCmd() {
  const dlg = document.getElementById('cmd-dlg');
  const inp = document.getElementById('cmd-dlg-in');
  if (!dlg || !inp) return;
  inp.value = '';
  renderDeskCmd('');
  if (!dlg.open) dlg.showModal();
  inp.focus();
}
function renderDeskCmd(q) {
  const list = document.getElementById('cmd-dlg-list');
  if (!list) return;
  const s = String(q || '').trim().toLowerCase();
  const hits = DESK_CMDS.filter(([k, d]) => !s || k.toLowerCase().includes(s) || d.toLowerCase().includes(s)).slice(0, 12);
  let html = hits.map(([k, d]) =>
    `<button class="cmd-item" type="button" onclick="pickDeskCmd('${esc(k)}')"><b>${esc(k)}</b><span class="muted">${esc(d)}</span></button>`
  ).join('');
  if (s && !hits.some(([k]) => k.toLowerCase() === s)) {
    html = `<button class="cmd-item" type="button" onclick="pickDeskCmd('${esc(q.trim())}')"><b>Run “${esc(q.trim().toUpperCase())}”</b><span class="muted">Ticker card or desk command</span></button>` + html;
  }
  list.innerHTML = html;
}
function pickDeskCmd(raw) {
  const dlg = document.getElementById('cmd-dlg');
  if (dlg && dlg.open) dlg.close();
  runCmdText(raw);
}
(function wireDeskCmd() {
  const dlg = document.getElementById('cmd-dlg');
  const inp = document.getElementById('cmd-dlg-in');
  if (!dlg || !inp) return;
  inp.addEventListener('input', () => renderDeskCmd(inp.value));
  inp.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); pickDeskCmd(inp.value); }
  });
  dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
})();

document.addEventListener('keydown', e => {
  const cmdDlg = document.getElementById('cmd-dlg');
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    openDeskCmd();
    return;
  }
  if (cmdDlg && cmdDlg.open) return;
  if (e.key === 'Escape' && _anyModalOpen()) { _closeOpenModals(); return; }
  if (document.activeElement && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) {
    if (e.key === 'Enter' && document.activeElement.id === 'cmd-in') runCmd();
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
  if (_anyModalOpen() || e.ctrlKey || e.metaKey || e.altKey) return;
  const map = {'0':'ritual','1':'today','2':'sectors','3':'alpha','4':'book','5':'lab','6':'card','7':'sandbox','8':'options','9':'discover'};
  if (map[e.key]) { showTab(map[e.key]); if (e.key === '7') runSandbox(); if (e.key === '8') loadOptionsScan(false); if (e.key === '9') loadDiscover(false); }
  else if (e.key === '/') { e.preventDefault(); openDeskCmd(); }
  else if (e.key === ':') { e.preventDefault(); document.getElementById('cmd-in').focus(); }
  else if (e.key === 't' || e.key === 'T') cycleTheme();
  else if (e.key === 'r') loadAll(true);
  else if (e.key === 'd') location.href = '/decide';
  else if (e.key === 'b' || e.key === 'B') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#stocks';
});

function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

async function runCmd() {
  await runCmdText(document.getElementById('cmd-in').value);
}

async function runCmdText(input) {
  const raw = String(input || '').trim();
  if (!raw) return;
  const parts = raw.split(/\\s+/);
  const cmd = parts[0].toUpperCase();
  const arg = (parts[1] || '').toUpperCase();
  if (cmd === 'DECIDE') { location.href = '/decide'; return; }
  if (cmd === 'CRYPTO') { location.href = '/crypto'; return; }
  if (cmd === 'GUIDE') { location.href = '/guide#stocks'; return; }
  if (cmd === 'THEME') { cycleTheme(); return; }
  if (cmd === 'DENSITY') { toggleDensity(); return; }
  if (['RITUAL','MORNING'].includes(cmd)) { showTab('ritual'); return; }
  if (['TODAY','SECTORS','ALPHA','BOOK','LAB'].includes(cmd)) { showTab(cmd.toLowerCase()); return; }
  if (cmd === 'SANDBOX') { showTab('sandbox'); await runSandbox(); return; }
  if (['DISCOVER','DISCOVERY','SCREEN','SCREENER','LENSES'].includes(cmd)) { showTab('discover'); await loadDiscover(false); return; }
  if (['OPTIONS','OPT','SCAN'].includes(cmd)) {
    showTab('options'); showOptSub('scan');
    if (arg) document.getElementById('oh-strat').value = arg.toLowerCase();
    await loadOptionsScan(false); return;
  }
  if (cmd === 'CHAIN') {
    if (arg) document.getElementById('oh-ch-tk').value = arg;
    showTab('options'); showOptSub('chain'); await loadWebChain(false); return;
  }
  if (arg === 'CHAIN') {
    document.getElementById('oh-ch-tk').value = cmd;
    showTab('options'); showOptSub('chain'); await loadWebChain(false); return;
  }
  if (['SKEW','GEX','EDGAR','MACRO','OCC'].includes(cmd)) { showTab('alpha'); return; }
  if (['REB','REBAL'].includes(cmd)) { showTab('book'); return; }
  if (arg === 'WB' || arg === 'SANDBOX') {
    document.getElementById('sb-tk').value = cmd;
    showTab('sandbox');
    await runSandbox();
    return;
  }
  await openCard(cmd);
}

async function scanLiveEtfs(side = 'bull_put') {
  setToast('Scanning live 60-120d ETF spreads…');
  showTab('today');
  try {
    const resp = await fetch('/desk/api/live-options?side=' + encodeURIComponent(side));
    const d = await resp.json();
    const opps = d.opportunities || [];
    const skipped = d.skipped || {};
    const warns = d.warnings || [];
    window._LIVE_ETF_OPPS = opps;
    document.getElementById('t-live-meta').textContent =
      `${opps.length} live ${side.replace('_',' ')} spread(s) passed <=25% cost · r = ${d.rate_source || 'cache'}` +
      (warns.length ? ' · warnings: ' + warns.slice(0,2).join('; ') : '');
    document.querySelector('#t-live-etfs tbody').innerHTML = opps.map((o, idx) => {
      const ex = o.extra || {};
      return `<tr class="clickable" onclick="document.getElementById('sb-tk').value='${esc(o.ticker)}';showTab('sandbox');runSandbox()">
        <td><b>${esc(o.ticker)}</b></td>
        <td>${esc(ex.expiration || '')} (${ex.dte || ''}d)</td>
        <td>${ex.short_strike ?? '—'} / ${ex.long_strike ?? '—'}</td>
        <td class="num">${ex.short_delta != null ? Number(ex.short_delta).toFixed(2) : '—'}</td>
        <td class="num good">$${Number(ex.credit_mid || 0).toFixed(2)}</td>
        <td class="num"><b>$${Number(ex.walk_away_limit || 0).toFixed(2)}</b></td>
        <td class="num">${esc(o.friction_label || '')}</td>
        <td class="num">$${Number(ex.max_risk_usd || 0).toLocaleString()}</td>
        <td class="warn">${esc((o.risk_flags || []).join(', '))}</td>
        <td><button class="btn good-btn" onclick="event.stopPropagation();stageLiveEtf(${idx})">Stage</button></td></tr>`;
    }).join('') || '<tr><td colspan="10" class="muted">0 live ETF spreads cleared <=25% spread cost right now.</td></tr>';
    const skipPairs = Object.entries(skipped).map(([k,v]) => `<b>${esc(k)}</b>: ${esc(v)}`);
    document.getElementById('t-live-skipped').innerHTML = skipPairs.length ? 'Not shown: ' + skipPairs.join(' · ') : '';
    setToast(`Live ETFs: ${opps.length} found`);
  } catch (err) {
    setToast('Live ETF error: ' + err);
  }
}

async function updatePricesLive(expand = false) {
  if (BUSY_OPS.prices) { setToast('Price update already running…'); return; }
  BUSY_OPS.prices = true;
  setToast(expand ? 'Expanding OHLCV universe to 800+ liquid stocks & ETFs (may take ~1-2 min)…' : 'Updating daily OHLCV prices & FRED…');
  try {
    const d = await apiFetch('/desk/api/update-prices', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({expand: !!expand})
    });
    const r = d.result || {};
    setToast(`Prices ${expand ? 'expanded' : 'updated'} (${r.updated || 0} new / ${r.symbols || 0} syms)`);
    DISCOVER_DATA = null;
    await loadAll(true);
    if (document.getElementById('tab-discover')?.classList.contains('active')) await loadDiscover(true);
  } catch (err) {
    setToast('Price update failed: ' + (err?.message || err));
  } finally {
    BUSY_OPS.prices = false;
  }
}

async function refreshAlphaLive() {
  if (BUSY_OPS.alpha) { setToast('Alpha refresh already running…'); return; }
  BUSY_OPS.alpha = true;
  setToast('Refreshing Macro VIX, EDGAR, Earnings, OCC, FINRA & 60+ Hotlist Option Chains…');
  try {
    const d = await apiFetch('/desk/api/alpha/refresh', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chain_limit: 60, include_hotlist: true})
    });
    setToast(`Alpha refreshed: chains ${d.chains?.archived ?? 0}/${d.chains?.requested ?? 60}, earn ${d.earnings?.saved ?? 0}, EDGAR ${d.edgar?.saved ?? 0}, FINRA ${d.finra?.regsho_saved ?? 0}`);
    DISCOVER_DATA = null;
    await loadAll(true);
  } catch (err) {
    setToast('Alpha refresh failed: ' + (err?.message || err));
  } finally {
    BUSY_OPS.alpha = false;
  }
}

function toggleLiveTape() {
  const btn = document.getElementById('btn-live-tape');
  if (LIVE_TAPE_TIMER) {
    clearInterval(LIVE_TAPE_TIMER);
    LIVE_TAPE_TIMER = null;
    btn.textContent = 'LIVE TAPE: OFF';
    btn.classList.remove('active');
    setToast('Live tape stopped');
    return;
  }
  btn.textContent = 'LIVE TAPE: ON';
  btn.classList.add('active');
  pollLiveQuotes();
  LIVE_TAPE_TIMER = setInterval(pollLiveQuotes, 60000);
}

async function pollLiveQuotes() {
  const picks = (STATE?.book?.equity_picks || []).filter(p => p.status === 'OPEN').map(p => p.ticker);
  const syms = Array.from(new Set(['SPY', 'QQQ', ...picks]));
  try {
    const resp = await fetch('/desk/api/quotes?tickers=' + encodeURIComponent(syms.join(',')));
    const d = await resp.json();
    const q = d.quotes || {};
    if (q.SPY) {
      const chg = q.SPY.chg_1d_pct != null ? ` (${q.SPY.chg_1d_pct>=0?'+':''}${q.SPY.chg_1d_pct.toFixed(1)}%)` : '';
      document.getElementById('tb-spy').textContent = `SPY $${q.SPY.price.toFixed(2)}${chg}`;
    }
    setToast('Live quotes polled @ ' + new Date().toLocaleTimeString());
  } catch {}
}

async function runSandbox() {
  const tk = document.getElementById('sb-tk').value.trim().toUpperCase() || 'SPY';
  const dir = document.getElementById('sb-dir').value;
  const tgt = document.getElementById('sb-tgt').value;
  const days = document.getElementById('sb-days').value;
  const risk = document.getElementById('sb-risk').value || '500';
  const acct = document.getElementById('sb-acct').value;
  const owns = document.getElementById('sb-owns').checked ? '1' : '0';
  setToast(`Running sandbox for ${tk}…`);
  try {
    const url = `/desk/api/express?ticker=${encodeURIComponent(tk)}&dir=${dir}&target=${tgt}&days=${days}&risk=${risk}&account=${acct}&owns=${owns}`;
    const resp = await fetch(url);
    const d = await resp.json();
    document.getElementById('sb-meta').textContent = `${d.ticker} $${Number(d.spot||0).toFixed(2)} · IV ${d.iv_pct}% · RND: ${d.rnd_source}`;
    document.getElementById('sb-verdict').textContent = d.verdict || '';
    document.getElementById('sb-svg').innerHTML = renderSandboxSVG(d);
    const rows = d.vehicles || [];
    document.querySelector('#sb-table tbody').innerHTML = rows.map((v, i) => `<tr class="clickable" onclick="showTicket(${i})">
      <td>${v.recommended ? '★ ' : ''}<b>${esc(v.vehicle)}</b><div class="muted" style="font-size:11px">${esc(v.description)}</div></td>
      <td class="${v.tfsa_legal?'good':'warn'}">${v.tfsa_legal?'OK':'TAX'}</td>
      <td class="num">$${Number(v.capital_at_risk_usd||0).toLocaleString()}</td>
      <td class="num">${Number(v.friction_pct_of_reward||0).toFixed(1)}%</td>
      <td class="num ${v.ev_view_net_usd>=0?'good':'bad'}">$${Number(v.ev_view_net_usd||0).toFixed(0)}</td>
      <td class="num">${(Number(v.pop_view||0)*100).toFixed(0)}%</td></tr>`).join('');
    window._SB_DATA = d;
    window._SB_ROWS = rows;
    const recIdx = Math.max(0, rows.findIndex(v => v.recommended));
    showTicket(recIdx);
    setToast(`Sandbox ready: ${d.ticker}`);
  } catch (err) {
    setToast('Sandbox error: ' + err);
  }
}

function showTicket(idx) {
  const v = (window._SB_ROWS || [])[idx];
  if (!v) return;
  if (window._SB_DATA) {
    document.getElementById('sb-svg').innerHTML = renderSandboxSVG(window._SB_DATA, idx);
    const sbReadEl = document.getElementById('sb-chart-read');
    const sbRead = (window._SB_DATA.chart_reads || [])[idx] || null;
    if (sbReadEl) sbReadEl.innerHTML = sbRead ? renderChartReadCard(sbRead, { compact: true, title: 'Sandbox Payoff & Density Read', factorsOpen: false }) : '';
  }
  const lines = [
    `ORDER TICKET // ${v.vehicle} (${v.tfsa_legal ? 'TFSA LEGAL' : 'TAXABLE ONLY'})`,
    `Plan: ${v.description}`,
    `Max Risk: $${Number(v.capital_at_risk_usd||0).toLocaleString()} · Friction: ${Number(v.friction_pct_of_reward||0).toFixed(1)}%`,
    ...(v.walk_away_steps && v.walk_away_steps.length ? v.walk_away_steps : [v.walk_away_label || '']),
    `Delta $: $${Number(v.delta_dollars||0).toFixed(0)} · Theta/day: $${Number(v.theta_per_day_usd||0).toFixed(2)}`,
    ...(v.caution ? ['CAUTION: ' + v.caution] : []),
  ];
  LAST_TICKET_TEXT = lines.join('\\n');
  document.getElementById('sb-ticket').textContent = LAST_TICKET_TEXT;
}

function copyTicket() {
  if (!LAST_TICKET_TEXT) return;
  navigator.clipboard?.writeText(LAST_TICKET_TEXT).then(() => setToast('Order ticket copied!', 'good')).catch(() => setToast('Copy blocked by browser', 'warn'));
}

function renderSandboxSVG(d, vehIdx = 0) {
  const c = d.curve || {};
  const px = c.prices || [], pdf = c.pdf_norm || [];
  const vpAll = c.vehicle_payoffs || [];
  const pnl = (vpAll[vehIdx] && vpAll[vehIdx].length === px.length) ? vpAll[vehIdx] : (c.share_pnl || []);
  const vehName = ((d.vehicles || [])[vehIdx] || {}).vehicle || 'Shares';
  if (px.length < 2) return '<div class="muted">No curve data.</div>';
  const W = 560, H = 236, pL = 52, pR = 16, pT = 22, pB = 30;
  const loX = px[0], hiX = px[px.length - 1];
  const minP = Math.min(-10, ...pnl), maxP = Math.max(10, ...pnl);
  const sx = x => pL + ((x - loX) / Math.max(hiX - loX, 1e-6)) * (W - pL - pR);
  const syPdf = p => H - pB - p * (H - pT - pB) * 0.85;
  const syPnl = v => H - pB - ((v - minP) / Math.max(maxP - minP, 1e-6)) * (H - pT - pB);
  const y0N = syPnl(0);
  const y0 = y0N.toFixed(1);
  const areaPts = `${sx(loX).toFixed(1)},${H-pB} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPdf(pdf[i]).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${H-pB}`;
  const posPts = `${sx(loX).toFixed(1)},${y0} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(Math.max(0, pnl[i])).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${y0}`;
  const negPts = `${sx(loX).toFixed(1)},${y0} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(Math.min(0, pnl[i])).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${y0}`;
  const pnlPts = px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(pnl[i]).toFixed(1)}`).join(' ');
  const xSpotN = sx(d.spot);
  const xTgtN = sx(c.target_price || d.spot);
  const xSpot = xSpotN.toFixed(1), xTgt = xTgtN.toFixed(1);
  const spotAnchor = xSpotN < pL + 48 ? 'start' : xSpotN > W - pR - 48 ? 'end' : 'middle';
  const tgtAnchor = xTgtN < pL + 56 ? 'start' : xTgtN > W - pR - 56 ? 'end' : 'middle';
  window._SB_SVG_STATE = { px, pdf, pnl, spot: Number(d.spot || 0), vehName, W, H, pL, pR, pT, pB, loX, hiX, minP, maxP };
  return `<div class="svg-legend">
      <span style="color:var(--info)"><i style="background:var(--info)"></i>Market Density (${esc(d.rnd_source)})</span>
      <span style="color:var(--primary)"><i style="background:var(--primary)"></i>${esc(vehName)} P&amp;L ($${Math.round(minP)} to $${Math.round(maxP)})</span>
      <span class="muted" style="margin-left:auto;font-size:11px">Hover to scrub</span>
    </div><svg class="chart-svg" viewBox="0 0 ${W} ${H}" onmousemove="sbHover(event,this)" onmouseleave="sbLeave(this)">
    <polygon points="${areaPts}" fill="var(--info)" opacity="0.18"/>
    <polygon points="${posPts}" fill="var(--good)" opacity="0.13"/>
    <polygon points="${negPts}" fill="var(--bad)" opacity="0.13"/>
    <line x1="${pL}" y1="${pT}" x2="${W-pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
    <line x1="${pL}" y1="${y0}" x2="${W-pR}" y2="${y0}" stroke="var(--line-strong)" stroke-dasharray="4,3"/>
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".5"/>
    <line x1="${xSpot}" y1="${pT}" x2="${xSpot}" y2="${H-pB}" stroke="var(--muted)" stroke-dasharray="3,3"/>
    <line x1="${xTgt}" y1="${pT}" x2="${xTgt}" y2="${H-pB}" stroke="var(--good)" stroke-width="1.6"/>
    <polyline points="${pnlPts}" fill="none" stroke="var(--primary)" stroke-width="2.4" stroke-linejoin="round"/>
    <text x="${pL-6}" y="${pT+4}" text-anchor="end" fill="var(--good)" font-size="9.5">+$${Math.round(maxP)}</text>
    <text x="${pL-6}" y="${(y0N+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5">$0</text>
    <text x="${pL-6}" y="${H-pB+3}" text-anchor="end" fill="var(--bad)" font-size="9.5">-$${Math.abs(Math.round(minP))}</text>
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9.5">$${Number(loX).toFixed(0)}</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9.5">$${Number(hiX).toFixed(0)}</text>
    <text x="${xSpot}" y="${pT-6}" text-anchor="${spotAnchor}" fill="var(--muted)" font-size="10">Spot $${d.spot}</text>
    <text x="${xTgt}" y="${H-8}" text-anchor="${tgtAnchor}" fill="var(--good)" font-size="10">Target $${c.target_price}</text>
    <line class="sb-hx" x1="0" y1="${pT}" x2="0" y2="${H-pB}" stroke="var(--amber)" stroke-width="1" stroke-dasharray="2,2" style="display:none"/>
    <circle class="sb-hd" cx="0" cy="0" r="4" fill="var(--amber)" stroke="var(--bg)" stroke-width="1.5" style="display:none"/>
  </svg>`;
}
function sbHover(e, svg) {
  const st = window._SB_SVG_STATE;
  if (!st || !st.px.length) return;
  const r = svg.getBoundingClientRect();
  const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * st.W;
  const frac = Math.max(0, Math.min(1, (mx - st.pL) / Math.max(1, st.W - st.pL - st.pR)));
  const idx = Math.max(0, Math.min(st.px.length - 1, Math.round(frac * (st.px.length - 1))));
  const price = st.px[idx], v = st.pnl[idx], den = st.pdf[idx] || 0;
  const x = st.pL + ((price - st.loX) / Math.max(st.hiX - st.loX, 1e-6)) * (st.W - st.pL - st.pR);
  const y = st.H - st.pB - ((v - st.minP) / Math.max(st.maxP - st.minP, 1e-6)) * (st.H - st.pT - st.pB);
  const hx = svg.querySelector('.sb-hx'), hd = svg.querySelector('.sb-hd');
  if (hx) { hx.setAttribute('x1', x.toFixed(1)); hx.setAttribute('x2', x.toFixed(1)); hx.style.display = ''; }
  if (hd) { hd.setAttribute('cx', x.toFixed(1)); hd.setAttribute('cy', y.toFixed(1)); hd.style.display = ''; }
  const move = st.spot > 0 ? ((price / st.spot - 1) * 100) : 0;
  const pCol = v >= 0 ? 'var(--good)' : 'var(--bad)';
  hudTip(e, `<div class="ht-h"><span>$${Number(price).toFixed(2)}</span><span class="${move>=0?'good':'bad'}">${move>=0?'+':''}${move.toFixed(1)}%</span></div>` +
    `<div class="ht-r"><span>${esc(st.vehName)} P&amp;L</span><b style="color:${pCol}">${v>=0?'+':''}$${Math.round(v).toLocaleString()}</b></div>` +
    `<div class="ht-r"><span>Rel. Density</span><b>${(den*100).toFixed(0)}%</b></div>`);
}
function sbLeave(svg) {
  const hx = svg.querySelector('.sb-hx'), hd = svg.querySelector('.sb-hd');
  if (hx) hx.style.display = 'none';
  if (hd) hd.style.display = 'none';
  hudTip(null);
}

async function saveProfileWeb() {
  const body = {
    tfsa_usd: document.getElementById('pf-tfsa').value,
    risk_budget_usd: document.getElementById('pf-risk').value,
    cash_etf: document.getElementById('pf-cash').value,
    tfsa_room_cad: document.getElementById('pf-room').value,
    tfsa_contributed_ytd_cad: document.getElementById('pf-ytd').value,
  };
  const resp = await fetch('/desk/api/profile', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  if (d.ok) { setToast('Saved TFSA profile!', 'good'); await loadAll(false); }
  else setToast('Profile error: ' + (d.error || ''), 'bad');
}

function autoSizePickShares() {
  const px = parseFloat(document.getElementById('lg-px').value);
  const st = parseFloat(document.getElementById('lg-st').value);
  const hint = document.getElementById('lg-size-hint');
  if (!(px > 0)) { if (hint) hint.textContent = ''; return; }
  const pf = STATE?.profile || {};
  const heat = STATE?.portfolio_heat || {};
  const riskBudget = Math.min(Number(pf.risk_budget_usd || 300), Number(heat.remaining_heat_usd ?? pf.risk_budget_usd ?? 300));
  const effStop = (st > 0 && st !== px) ? st : (px * 0.93);
  const riskPerSh = Math.max(0.01, Math.abs(px - effStop));
  const maxNotional = Number(pf.tfsa_usd || 15000) * 0.20;
  const rawSh = Math.min(riskBudget / riskPerSh, maxNotional / px);
  const sh = pf.fractional_shares !== false ? Math.max(0, Math.round(rawSh * 100) / 100) : Math.max(0, Math.floor(rawSh));
  document.getElementById('lg-sh').value = sh > 0 ? String(sh) : '0';
  if (hint) hint.textContent = `Auto: ${sh} sh ($${Math.round(sh*px).toLocaleString()} · risk $${Math.round(sh*riskPerSh)} @ $${effStop.toFixed(2)} stop)`;
}

async function applyRebalanceWeb() {
  const resp = await fetch('/desk/api/rebalance-apply', { method: 'POST' });
  const d = await resp.json();
  if (d.ok) { setToast(`Rebalance saved (${d.last_rebalance_date})`, 'good'); await loadAll(false); }
  else setToast('Rebalance save error: ' + (d.error || ''), 'bad');
}

function activePickChartRead(ticker) {
  const tk = String(ticker || '').trim().toUpperCase();
  if (tk && _CARD_DATA && String(_CARD_DATA.ticker || '').toUpperCase() === tk) {
    const r = (_CARD_DATA.chart_reads || {})[_CARD_TF] || (_CARD_DATA.chart_reads || {})['1Y'] || null;
    if (r && r.stance) return { stance: r.stance, interval: r.interval_label || _CARD_TF || '1Y', tone: r.stance_tone || 'info' };
  }
  return null;
}
function syncPickChartReadBadge() {
  const badge = document.getElementById('lg-cr-badge');
  if (!badge) return;
  const tk = (document.getElementById('lg-tk')?.value || '').trim().toUpperCase();
  const cr = activePickChartRead(tk);
  if (cr) {
    const tone = String(cr.tone || 'info').replace(/[^a-z]/g, '') || 'info';
    badge.innerHTML = `<span class="cr-stance tone-${tone}" title="Auto-attached from Evidence Card">${esc(cr.interval)} · ${esc(cr.stance)}</span>`;
  } else {
    badge.innerHTML = '<span class="muted">Chart Read auto-attaches from Evidence Card</span>';
  }
}

async function submitLogPick() {
  if (!document.getElementById('lg-sh').value) autoSizePickShares();
  const tk = document.getElementById('lg-tk').value.trim().toUpperCase();
  const cr = activePickChartRead(tk);
  const body = {
    ticker: tk,
    price: Number(document.getElementById('lg-px').value),
    shares: Number(document.getElementById('lg-sh').value || 1),
    stop_price: document.getElementById('lg-st').value || null,
    target_price: document.getElementById('lg-tg').value || null,
    playbook_id: document.getElementById('lg-pb').value,
    thesis_note: (document.getElementById('lg-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('lg-setup')?.value || '').trim(),
    chart_read_stance: cr ? cr.stance : '',
    chart_read_interval: cr ? cr.interval : '',
  };
  if (!body.ticker || !(body.price > 0) || !(body.shares > 0)) { setToast('Enter valid ticker, price & shares'); return; }
  const resp = await fetch('/desk/api/log-pick', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  if (d.ok) {
    setToast(`Logged pick #${d.pick_id} (${body.ticker})`, 'good');
    document.getElementById('lg-tk').value = '';
    document.getElementById('lg-px').value = '';
    document.getElementById('lg-sh').value = '';
    if (document.getElementById('lg-thesis')) document.getElementById('lg-thesis').value = '';
    if (document.getElementById('lg-setup')) document.getElementById('lg-setup').value = '';
    syncPickChartReadBadge();
    await loadAll(false);
  } else setToast('Log error: ' + (d.error || 'failed'), 'bad');
}

function openCloseModal(pid, ticker, curPx) {
  CLOSING_PICK_ID = pid;
  document.getElementById('cm-label').textContent = `Closing Pick #${pid} — ${ticker}`;
  document.getElementById('cm-px').value = curPx != null ? Number(curPx).toFixed(2) : '';
  document.getElementById('cm-note').value = '';
  document.getElementById('close-modal').classList.add('open');
}
function hideCloseModal() { document.getElementById('close-modal').classList.remove('open'); }
async function confirmClosePick() {
  const px = Number(document.getElementById('cm-px').value);
  if (!(px > 0) || !CLOSING_PICK_ID) { setToast('Enter valid exit price'); return; }
  const body = {
    pick_id: CLOSING_PICK_ID,
    exit_price: px,
    close_tag: document.getElementById('cm-tag').value,
    notes: document.getElementById('cm-note').value.trim(),
  };
  const resp = await fetch('/desk/api/close-pick', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  hideCloseModal();
  if (d.ok) { setToast(`Closed #${d.pick_id} [${d.close_tag}]`, 'good'); await loadAll(false); }
  else setToast('Close failed: ' + (d.error || ''), 'bad');
}

function openCloseOptModal(eid, ticker, strat, entryPx) {
  CLOSING_OPT_ID = eid;
  document.getElementById('co-label').textContent = `Closing Option #${eid} — ${ticker} ${strat} (Entry $${Number(entryPx||0).toFixed(2)})`;
  document.getElementById('co-px').value = entryPx != null ? (Number(entryPx) * 0.5).toFixed(2) : '';
  document.getElementById('close-opt-modal').classList.add('open');
}
function hideCloseOptModal() { document.getElementById('close-opt-modal').classList.remove('open'); }
async function confirmCloseOption() {
  const px = Number(document.getElementById('co-px').value);
  if (isNaN(px) || px < 0 || !CLOSING_OPT_ID) { setToast('Enter valid exit price (>= 0)'); return; }
  const resp = await fetch('/desk/api/close-option', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ entry_id: CLOSING_OPT_ID, exit_price: px, close_tag: document.getElementById('co-tag').value }),
  });
  const d = await resp.json();
  hideCloseOptModal();
  if (d.ok) {
    setToast(`Closed #${d.entry_id} ${d.ticker}: P&L $${Number(d.pnl_usd||0).toFixed(2)} (${Number(d.pnl_pct||0).toFixed(1)}%)`, 'good');
    await loadAll(false);
  } else setToast('Close option failed: ' + (d.error || ''), 'bad');
}

async function handleWsFile(file) {
  if (!file) return;
  const text = await file.text();
  setToast(`Importing ${file.name}…`);
  const resp = await fetch('/desk/api/import-ws-csv', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ filename: file.name, csv_text: text }),
  });
  const d = await resp.json();
  if (d.ok) {
    setToast(`Imported ${file.name}: ${d.core_updates} core, ${d.picks_logged} logged, ${d.picks_closed || 0} closed (${d.skipped_duplicates} dupes)`, 'good');
    await loadAll(false);
  } else setToast('CSV import error: ' + (d.error || ''), 'bad');
}
(function wireDrop() {
  const dz = document.getElementById('ws-drop');
  if (!dz) return;
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('over');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleWsFile(e.dataTransfer.files[0]);
  });
})();

let _cardSeq = 0;
let _CARD_DATA = null;
let _CARD_TF = '1Y';
const _CARD_TF_DAYS = { '1M': 21, '3M': 63, '6M': 126, '1Y': 252, 'MAX': null };
function setCardTimeframe(tf) {
  const d = _CARD_DATA;
  if (!d) return;
  const key = (tf in _CARD_TF_DAYS) ? tf : '1Y';
  _CARD_TF = key;
  const tk = String(d.ticker || '').toUpperCase();
  const bar = document.getElementById('c-tf-bar');
  if (bar) {
    bar.querySelectorAll('button[data-card-tf]').forEach(b => {
      const on = b.getAttribute('data-card-tf') === key;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  const ph = d.price_history;
  const allDates = (ph && Array.isArray(ph.dates)) ? ph.dates : [];
  const allCloses = (ph && Array.isArray(ph.close)) ? ph.close : [];
  const allS50 = (ph && Array.isArray(ph.sma50)) ? ph.sma50 : [];
  const allS200 = (ph && Array.isArray(ph.sma200)) ? ph.sma200 : [];
  const lim = _CARD_TF_DAYS[key];
  const st = (lim != null && allDates.length > lim) ? (allDates.length - lim) : 0;
  const dates = allDates.slice(st), closes = allCloses.slice(st), s50 = allS50.slice(st), s200 = allS200.slice(st);
  const overlays = [];
  if (s50.some(v => v != null && isFinite(v))) {
    overlays.push({ name: 'SMA 50', color: 'var(--blue)', data: dates.map((t, i) => ({ time: t, value: s50[i] })) });
  }
  if (s200.some(v => v != null && isFinite(v))) {
    overlays.push({ name: 'SMA 200', color: 'var(--muted)', data: dates.map((t, i) => ({ time: t, value: s200[i] })) });
  }
  pcMount('c-px', 'card:' + tk, {
    kind: 'line',
    name: 'Adj Close',
    height: 290,
    fmt: v => '$' + Number(v).toFixed(2),
    label: tk + ' ' + key + ' adjusted daily close with 50- and 200-day averages',
    empty: 'No price history in local OHLCV cache for ' + tk + '.',
    data: dates.map((t, i) => ({ time: t, value: closes[i] })),
    overlays,
  });
  if (typeof pcZoom === 'function') pcZoom('card:' + tk, 'fit');
  const readEl = document.getElementById('c-chart-read');
  const read = (d.chart_reads || {})[key] || (d.chart_reads || {})['1Y'] || null;
  if (readEl) {
    const acts = `<button type="button" class="btn good-btn" onclick="stageActiveCardStock()">Stage Shares</button>` +
      `<button type="button" class="btn go" onclick="document.getElementById('sb-tk').value='${esc(tk)}';showTab('sandbox');runSandbox()">Open in Sandbox</button>` +
      `<button type="button" class="btn" onclick="openWebChainFromScan('${esc(tk)}','');showTab('options')">Inspect Option Chain</button>`;
    readEl.innerHTML = read ? renderChartReadCard(read, {
      title: 'Personalized Chart Read',
      activeIv: key,
      tfAttr: 'data-card-tf',
      actionsHtml: acts,
      factorsOpen: true,
    }) : '';
    readEl.querySelectorAll('[data-card-tf]').forEach(btn => {
      btn.onclick = () => setCardTimeframe(btn.getAttribute('data-card-tf'));
    });
  }
  syncPickChartReadBadge();
}
function stageActiveCardStock() {
  const d = _CARD_DATA;
  if (!d) return;
  const spot = Number(d.dossier?.spot || (d.price_history?.close || []).slice(-1)[0] || 0);
  const read = (d.chart_reads || {})[_CARD_TF] || (d.chart_reads || {})['1Y'] || null;
  openStageTicket({
    asset_type: 'stock',
    ticker: d.ticker,
    strategy: 'TFSA Shares',
    spot,
    price: spot,
    stop_price: spot > 0 ? Number((spot * 0.93).toFixed(2)) : null,
    tfsa_legal: true,
    chart_read_stance: read ? (read.stance || '') : '',
    chart_read_interval: read ? (read.interval_label || _CARD_TF) : _CARD_TF,
    chart_read_tone: read ? (read.stance_tone || 'info') : 'info',
  });
}
async function openCard(ticker) {
  const seq = ++_cardSeq;
  showTab('card');
  document.getElementById('c-title').innerHTML = `EVIDENCE CARD // ${esc(ticker)}`;
  document.getElementById('c-body').innerHTML = 'Loading evidence card…';
  try {
    const resp = await fetch('/desk/api/card/' + encodeURIComponent(ticker));
    const d = await resp.json();
    if (seq !== _cardSeq) return;
    _CARD_DATA = d;
    const tk = String(d.ticker || ticker).toUpperCase();
    const dos = d.dossier || {};
    const prem = d.premortem || {};
    const risks = (prem.kill_switches || []).map(x => `<li class="warn">${esc(x)}</li>`).join('');
    const flags = (dos.risk_flags || []).map(f => `<span class="pill bad">${esc(f)}</span>`).join(' ');
    const swatch = col => `<i style="display:inline-block;width:10px;height:2px;background:${col};vertical-align:middle;margin:0 4px 2px 6px"></i>`;
    const tfBtns = ['1M', '3M', '6M', '1Y', 'MAX'].map(k =>
      `<button type="button" class="btn${k === '1Y' ? ' active' : ''}" data-card-tf="${k}" aria-pressed="${k === '1Y' ? 'true' : 'false'}" onclick="setCardTimeframe('${k}')">${k}</button>`
    ).join('');
    document.getElementById('c-body').innerHTML = `
      <div class="grid">
        <div class="card c12">
          <h3>
            <span>Adjusted Daily Close <span class="muted">split- &amp; dividend-adjusted${swatch('var(--amber)')}Adj Close${swatch('var(--blue)')}SMA 50${swatch('var(--muted)')}SMA 200</span></span>
            <span id="c-tf-bar" class="btn-pair" role="group" aria-label="Chart timeframe">${tfBtns}</span>
          </h3>
          <div id="c-px"></div>
          <div id="c-chart-read"></div>
          <p class="muted" style="font-size:11.5px;margin:6px 0 0">Closes from local OHLCV cache are split- and dividend-adjusted (do not compare directly against option strikes; no strikes are drawn). Averages stay blank until 50 or 200 sessions exist. Drag to pan · scroll to zoom.</p>
        </div>
        <div class="card c6">
          <h3>Verdict &amp; Structure <button class="btn" onclick="document.getElementById('sb-tk').value='${esc(ticker)}';showTab('sandbox');runSandbox()">Open in Sandbox</button></h3>
          <p><span class="pill ${d.verdict_style === 'green' ? 'good' : d.verdict_style === 'red' ? 'bad' : 'warn'}">${esc(d.verdict)}</span>
          <b>${esc(ticker)}</b> $${Number(dos.spot || 0).toFixed(2)} ${flags}</p>
          <ul>${(d.reasons || []).map(r => `<li>${esc(r)}</li>`).join('')}${(d.warnings || []).map(w => `<li class="warn">⚠ ${esc(w)}</li>`).join('')}</ul>
          <p class="muted">Trend vs 200d: ${dos.dist_sma200_pct ?? '—'}% · 12-1m: ${dos.mom_12_1_pct ?? '—'}% · RSI(2): ${dos.rsi_2 ?? '—'} · ATM IV: ${dos.atm_iv ?? '—'}%</p>
        </div>
        <div class="card c6">
          <h3>Pre-Mortem Devil's Advocate</h3>
          <p class="muted">${esc(prem.summary || 'Deterministic pre-trade risk check.')}</p>
          <ul>${risks || '<li class="good">No immediate deterministic red flags.</li>'}</ul>
        </div>
      </div>`;
    setCardTimeframe('1Y');
  } catch (err) {
    if (seq !== _cardSeq) return;
    document.getElementById('c-body').innerHTML = `<span class="bad">Failed to load card: ${esc(err)}</span>`;
  }
}

function renderRRG(rows) {
  const pts = (rows || []).filter(r => r.rs_63d_pct != null && r.rs_21d_pct != null).map(r => {
    const x = Number(r.rs_63d_pct);
    const y = Number(r.rs_21d_pct) - Number(r.rs_63d_pct) / 3.0;
    const rawTrail = Array.isArray(r.rrg_trail) ? r.rrg_trail.filter(p => Array.isArray(p) && p.length >= 2 && isFinite(Number(p[0])) && isFinite(Number(p[1]))) : [];
    const trail = rawTrail.length >= 2 ? rawTrail.map(p => [Number(p[0]), Number(p[1])]) : [[x, y]];
    return {
      etf: r.etf, name: r.name || '', posture: r.posture || '',
      weight: Number(r.weight || 0), rs21: Number(r.rs_21d_pct), rs63: x,
      pct200: r.pct_above_200d, x, y, trail,
      core: Number(r.weight || 0) > 0, avoid: r.posture === 'AVOID',
    };
  });
  if (!pts.length) return '<div class="muted">No sector RS data.</div>';
  window._RRG_PTS = pts;
  const W = 560, H = 330, pL = 40, pR = 20, pT = 22, pB = 28;
  const allX = pts.flatMap(p => [p.x, ...p.trail.map(t => t[0])]);
  const allY = pts.flatMap(p => [p.y, ...p.trail.map(t => t[1])]);
  const maxX = Math.max(5, ...allX.map(Math.abs)) * 1.15;
  const maxY = Math.max(3, ...allY.map(Math.abs)) * 1.15;
  const sx = x => pL + ((x + maxX) / (2 * maxX)) * (W - pL - pR);
  const sy = y => pT + ((maxY - y) / (2 * maxY)) * (H - pT - pB);
  const mx = sx(0), my = sy(0);
  const tails = pts.map(p => {
    if (p.trail.length < 2) return '';
    const col = p.core ? 'var(--good)' : (p.avoid ? 'var(--bad)' : 'var(--primary)');
    let segs = '';
    for (let i = 1; i < p.trail.length; i++) {
      const frac = i / (p.trail.length - 1);
      const sw = (0.9 + frac * (p.core ? 2.1 : 1.4)).toFixed(2);
      const op = (0.18 + frac * 0.64).toFixed(2);
      const [x0, y0] = p.trail[i - 1], [x1, y1] = p.trail[i];
      segs += `<line x1="${sx(x0).toFixed(1)}" y1="${sy(y0).toFixed(1)}" x2="${sx(x1).toFixed(1)}" y2="${sy(y1).toFixed(1)}" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" stroke-linecap="round"/>`;
      if (i < p.trail.length - 1) {
        segs += `<circle cx="${sx(x1).toFixed(1)}" cy="${sy(y1).toFixed(1)}" r="1.7" fill="${col}" fill-opacity="${op}"/>`;
      }
    }
    return segs;
  }).join('');
  const placed = pts.map((p, idx) => {
    const cxN = sx(p.x), cyN = sy(p.y);
    const flip = cxN > W - pR - 56;
    return { p, idx, cxN, cyN, flip, lx: flip ? cxN - 9 : cxN + 9, ly: cyN + 3.5 };
  });
  for (let pass = 0; pass < 5; pass++) {
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i], b = placed[j];
        if (Math.abs(a.lx - b.lx) < 38 && Math.abs(a.ly - b.ly) < 12) {
          const push = (12 - Math.abs(a.ly - b.ly)) / 2 + 0.6;
          if (a.ly <= b.ly) { a.ly -= push; b.ly += push; }
          else { a.ly += push; b.ly -= push; }
          a.ly = Math.max(pT + 14, Math.min(H - pB - 6, a.ly));
          b.ly = Math.max(pT + 14, Math.min(H - pB - 6, b.ly));
        }
      }
    }
  }
  const dots = placed.map(o => {
    const p = o.p, idx = o.idx;
    const cx = o.cxN.toFixed(1), cy = o.cyN.toFixed(1);
    const col = p.core ? 'var(--good)' : (p.avoid ? 'var(--bad)' : 'var(--primary)');
    const r = p.core ? 6.2 : 4.2;
    const halo = p.core ? `<circle cx="${cx}" cy="${cy}" r="10.5" fill="${col}" fill-opacity="0.18"/>` : '';
    const leader = Math.abs(o.ly - (o.cyN + 3.5)) > 6
      ? `<line x1="${cx}" y1="${cy}" x2="${o.lx.toFixed(1)}" y2="${(o.ly - 3).toFixed(1)}" stroke="${col}" stroke-opacity="0.4" stroke-width="0.8"/>` : '';
    return `<g style="cursor:pointer" onclick="openCard('${esc(p.etf)}')" onmousemove="rrgTip(event,${idx})" onmouseleave="hudTip(null)">
      ${halo}${leader}
      <circle cx="${cx}" cy="${cy}" r="12" fill="transparent"/>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" stroke="var(--bg)" stroke-width="1.5"/>
      <text x="${o.lx.toFixed(1)}" y="${o.ly.toFixed(1)}" text-anchor="${o.flip ? 'end' : 'start'}" fill="${col}" font-size="10" font-weight="${p.core?800:500}">${p.core?'★':''}${esc(p.etf)}</text>
    </g>`;
  }).join('');
  return `<div class="svg-legend"><span class="muted">5-week comet tails point toward current rotation</span><span class="muted" style="margin-left:auto">Hover dot for details · Click for card</span></div><svg viewBox="0 0 ${W} ${H}">
    <rect x="${mx}" y="${pT}" width="${W-pR-mx}" height="${my-pT}" fill="var(--good)" opacity="0.06"/>
    <rect x="${pL}" y="${pT}" width="${mx-pL}" height="${my-pT}" fill="var(--warn)" opacity="0.04"/>
    <rect x="${pL}" y="${my}" width="${mx-pL}" height="${H-pB-my}" fill="var(--bad)" opacity="0.06"/>
    <line x1="${pL}" y1="${my}" x2="${W-pR}" y2="${my}" stroke="var(--border)" stroke-dasharray="4,3"/>
    <line x1="${mx}" y1="${pT}" x2="${mx}" y2="${H-pB}" stroke="var(--border)" stroke-dasharray="4,3"/>
    <rect x="${pL}" y="${pT}" width="${W-pL-pR}" height="${H-pT-pB}" fill="none" stroke="var(--line)" stroke-opacity=".55"/>
    <text x="${W-pR-6}" y="${pT+14}" text-anchor="end" fill="var(--good)" font-size="10" font-weight="700">LEADING ↗</text>
    <text x="${pL+6}" y="${pT+14}" fill="var(--warn)" font-size="10" font-weight="700">↖ IMPROVING</text>
    <text x="${pL+6}" y="${H-pB-6}" fill="var(--bad)" font-size="10" font-weight="700">↙ LAGGING</text>
    <text x="${W-pR-6}" y="${H-pB-6}" text-anchor="end" fill="var(--muted)" font-size="10" font-weight="700">WEAKENING ↘</text>
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9">-${maxX.toFixed(0)}%</text>
    <text x="${mx}" y="${H-8}" text-anchor="middle" fill="var(--muted)" font-size="9">RS 3m (0%)</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9">+${maxX.toFixed(0)}%</text>
    <text x="${pL-5}" y="${pT+8}" text-anchor="end" fill="var(--muted)" font-size="9">+${maxY.toFixed(0)}</text>
    <text x="${pL-5}" y="${H-pB}" text-anchor="end" fill="var(--muted)" font-size="9">-${maxY.toFixed(0)}</text>
    ${tails}
    ${dots}
  </svg>`;
}
function rrgTip(e, idx) {
  const p = (window._RRG_PTS || [])[idx];
  if (!p) return;
  const q = p.x >= 0 ? (p.y >= 0 ? 'LEADING' : 'WEAKENING') : (p.y >= 0 ? 'IMPROVING' : 'LAGGING');
  const qCol = q === 'LEADING' ? 'var(--good)' : (q === 'LAGGING' ? 'var(--bad)' : 'var(--warn)');
  hudTip(e, `<div class="ht-h"><span>${esc(p.etf)} · ${esc(p.name)}</span><span style="color:${qCol}">${q}</span></div>` +
    `<div class="ht-r"><span>Posture / Core</span><b>${esc(p.posture)} · ${(p.weight*100).toFixed(0)}%</b></div>` +
    `<div class="ht-r"><span>RS 1m / 3m</span><b>${p.rs21>=0?'+':''}${p.rs21.toFixed(1)}% / ${p.rs63>=0?'+':''}${p.rs63.toFixed(1)}%</b></div>` +
    `<div class="ht-r"><span>Acceleration</span><b>${p.y>=0?'+':''}${p.y.toFixed(1)}</b></div>` +
    `<div class="ht-r"><span>Breadth &gt;200d</span><b>${p.pct200!=null?Number(p.pct200).toFixed(0)+'%':'—'}</b></div>`);
}

function renderGhostSVG(race) {
  const spy = race?.spy || [], vm = race?.vm_outlook_sgov || [], real = race?.real_book || [], dates = race?.dates || [];
  if (spy.length < 2) return '<div class="muted">No OHLCV history available for Ghost Race.</div>';
  const W = 940, H = 236, pL = 50, pR = 16, pT = 16, pB = 28;
  const all = [...spy, ...vm, ...real];
  const lo = Math.min(...all) - 1, hi = Math.max(...all) + 1;
  const sx = i => pL + (i / Math.max(spy.length - 1, 1)) * (W - pL - pR);
  const sy = v => pT + ((hi - v) / Math.max(hi - lo, 1e-6)) * (H - pT - pB);
  const poly = arr => arr.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const vmArea = `${sx(0).toFixed(1)},${(H-pB).toFixed(1)} ${poly(vm)} ${sx(vm.length-1).toFixed(1)},${(H-pB).toFixed(1)}`;
  const y100 = sy(100);
  const yTicks = [hi, 100, lo].filter((v, i, a) => i === 0 || Math.abs(v - a[i-1]) > (hi - lo) * 0.14);
  const d0 = String(dates[0] || '').slice(0, 10);
  const dMid = String(dates[Math.floor(dates.length / 2)] || '').slice(0, 10);
  const d1 = String(dates[dates.length - 1] || '').slice(0, 10);
  window._GHOST_RACE = { spy, vm, real, dates, W, H, pL, pR, pT, pB, lo, hi };
  return `<div class="svg-legend">
      <span style="color:var(--primary);font-weight:700"><i style="background:var(--primary)"></i>VM_OUTLOOK+SGOV ${race.vm_ret_pct >= 0 ? '+' : ''}${race.vm_ret_pct}% (+${race.vm_cash_only_boost_pct}% T-bill)</span>
      <span style="color:var(--muted)"><i style="background:var(--muted)"></i>SPY ${race.spy_ret_pct >= 0 ? '+' : ''}${race.spy_ret_pct}%</span>
      <span style="color:var(--good)"><i style="background:var(--good)"></i>Real Book ${race.real_ret_pct == null ? '— (log picks to race)' : (race.real_ret_pct >= 0 ? '+' : '') + race.real_ret_pct + '%'}</span>
      <span class="muted" style="margin-left:auto;font-size:11px">Hover to scrub</span>
    </div><svg class="chart-svg" viewBox="0 0 ${W} ${H}" onmousemove="ghostHover(event,this)" onmouseleave="ghostLeave(this)">
    <defs><linearGradient id="ghVmGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="var(--primary)" stop-opacity="0.22"/><stop offset="100%" stop-color="var(--primary)" stop-opacity="0.01"/></linearGradient></defs>
    ${yTicks.map(v => {
      const yy = sy(v).toFixed(1);
      const pct = v - 100;
      const lbl = (pct >= 0 ? '+' : '') + pct.toFixed(0) + '%';
      return `<line x1="${pL}" y1="${yy}" x2="${W-pR}" y2="${yy}" stroke="var(--line)" stroke-opacity="${Math.abs(v-100)<0.1?'.8':'.35'}" stroke-dasharray="4,4"/><text x="${pL-6}" y="${(sy(v)+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5">${lbl}</text>`;
    }).join('')}
    <line x1="${pL}" y1="${y100.toFixed(1)}" x2="${W-pR}" y2="${y100.toFixed(1)}" stroke="var(--border)" stroke-dasharray="4,4"/>
    <polygon points="${vmArea}" fill="url(#ghVmGrad)"/>
    <polyline points="${poly(spy)}" fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="4,3"/>
    <polyline points="${poly(vm)}" fill="none" stroke="var(--primary)" stroke-width="2.4" stroke-linejoin="round"/>
    ${real.length >= 2 ? `<polyline points="${poly(real)}" fill="none" stroke="var(--good)" stroke-width="2.2" stroke-linejoin="round"/>` : ''}
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9.5">${esc(d0)}</text>
    <text x="${((pL+W-pR)/2).toFixed(1)}" y="${H-8}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${esc(dMid)}</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9.5">${esc(d1)}</text>
    <line class="gh-x" x1="0" y1="${pT}" x2="0" y2="${H-pB}" stroke="var(--amber)" stroke-width="1" stroke-dasharray="2,2" style="display:none"/>
    <circle class="gh-dv" cx="0" cy="0" r="3.8" fill="var(--primary)" stroke="var(--bg)" stroke-width="1.4" style="display:none"/>
    <circle class="gh-ds" cx="0" cy="0" r="3.2" fill="var(--muted)" stroke="var(--bg)" stroke-width="1.2" style="display:none"/>
  </svg>`;
}
function ghostHover(e, svg) {
  const g = window._GHOST_RACE;
  if (!g || g.spy.length < 2) return;
  const r = svg.getBoundingClientRect();
  const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * g.W;
  const frac = Math.max(0, Math.min(1, (mx - g.pL) / Math.max(1, g.W - g.pL - g.pR)));
  const i = Math.max(0, Math.min(g.spy.length - 1, Math.round(frac * (g.spy.length - 1))));
  const sx = g.pL + (i / Math.max(g.spy.length - 1, 1)) * (g.W - g.pL - g.pR);
  const sy = v => g.pT + ((g.hi - v) / Math.max(g.hi - g.lo, 1e-6)) * (g.H - g.pT - g.pB);
  const vVm = g.vm[i], vSpy = g.spy[i], vReal = g.real[i];
  const lx = svg.querySelector('.gh-x'), dv = svg.querySelector('.gh-dv'), ds = svg.querySelector('.gh-ds');
  if (lx) { lx.setAttribute('x1', sx.toFixed(1)); lx.setAttribute('x2', sx.toFixed(1)); lx.style.display = ''; }
  if (dv && vVm != null) { dv.setAttribute('cx', sx.toFixed(1)); dv.setAttribute('cy', sy(vVm).toFixed(1)); dv.style.display = ''; }
  if (ds && vSpy != null) { ds.setAttribute('cx', sx.toFixed(1)); ds.setAttribute('cy', sy(vSpy).toFixed(1)); ds.style.display = ''; }
  const fmtR = v => v == null ? '—' : ((v - 100 >= 0 ? '+' : '') + (v - 100).toFixed(1) + '%');
  const alpha = (vVm != null && vSpy != null) ? (vVm - vSpy) : null;
  hudTip(e, `<div class="ht-h"><span>${esc(String(g.dates[i] || 'Day ' + (i+1)).slice(0, 10))}</span><span class="muted">Base = 100</span></div>` +
    `<div class="ht-r"><span>VM+SGOV</span><b style="color:var(--primary)">${fmtR(vVm)}</b></div>` +
    `<div class="ht-r"><span>SPY</span><b>${fmtR(vSpy)}</b></div>` +
    (alpha != null ? `<div class="ht-r"><span>Alpha vs SPY</span><b style="color:${alpha>=0?'var(--good)':'var(--bad)'}">${alpha>=0?'+':''}${alpha.toFixed(1)}%</b></div>` : '') +
    (vReal != null ? `<div class="ht-r"><span>Real Book</span><b style="color:var(--good)">${fmtR(vReal)}</b></div>` : ''));
}
function ghostLeave(svg) {
  svg.querySelectorAll('.gh-x,.gh-dv,.gh-ds').forEach(el => { el.style.display = 'none'; });
  hudTip(null);
}

function toggleRadarDiversify() {
  RADAR_DIVERSIFY = !RADAR_DIVERSIFY;
  const btn = document.getElementById('btn-radar-div');
  if (btn) {
    btn.textContent = 'Diversify: ' + (RADAR_DIVERSIFY ? 'ON' : 'OFF');
    btn.classList.toggle('active', RADAR_DIVERSIFY);
  }
  renderRadarTable();
}

function renderRadarTable() {
  let opps = (STATE?.snapshot?.opportunities || []).slice();
  if (RADAR_DIVERSIFY) {
    const seenTk = new Set();
    const seenPb = {};
    opps = opps.filter(o => {
      const tk = String(o.ticker || '');
      const pb = String(o.playbook_id || o.playbook_label || '');
      if (seenTk.has(tk)) return false;
      seenPb[pb] = (seenPb[pb] || 0) + 1;
      if (seenPb[pb] > 3) return false;
      seenTk.add(tk);
      return true;
    });
  }
  window._RADAR_VIEW = opps;
  const maxConf = Math.max(3, ...opps.map(o => Number(o.confluence_count || 0)));
  document.querySelector('#t-radar tbody').innerHTML = opps.map((o, idx) => {
    const cf = Number(o.confluence_count || 0);
    const cfPct = Math.min(100, Math.round((cf / maxConf) * 100));
    return `<tr class="clickable" onclick="openCard('${esc(o.ticker)}')">
    <td><span class="pill ${o.evidence_tier==='VALIDATED'?'good':o.evidence_tier==='LEAD'?'info':'warn'}">${esc(o.evidence_tier)}</span></td>
    <td><b>${esc(o.ticker)}</b></td><td>${esc(o.playbook_label)}</td>
    <td class="${o.direction==='LONG'?'good':o.direction==='SHORT'?'bad':'muted'}">${esc(o.direction)}</td>
    <td class="num cbar" style="--p:${cfPct}%;--cbar-c:var(--amber)">${cf}</td><td class="num">${esc(o.friction_label)}</td>
    <td class="warn">${esc((o.risk_flags||[]).join(', ')||'—')}</td><td>${esc(o.setup_summary)}</td>
    <td><button class="btn good-btn" onclick="event.stopPropagation();stageRadarOpp(${idx})">Stage</button></td></tr>`;
  }).join('') || '<tr><td colspan="9" class="muted">No radar setups right now.</td></tr>';
}

function stageRadarOpp(idx) {
  const o = (window._RADAR_VIEW || [])[idx];
  if (!o) return;
  const ex = o.extra || {};
  const isOpt = Boolean(ex.short_strike || String(o.playbook_id || '').includes('spread') || String(o.playbook_label || '').toLowerCase().includes('spread'));
  if (isOpt) {
    openStageTicket({
      asset_type: 'option',
      ticker: o.ticker,
      strategy: o.playbook_label || 'Bull Put',
      spot: Number(ex.spot || 0),
      is_credit: true,
      tfsa_legal: false,
      mid_price: Number(ex.credit_mid || 0),
      bid: Number(ex.credit_cross || ex.walk_away_limit || Math.max(0.05, Number(ex.credit_mid || 0) - 0.05)),
      ask: Number(ex.credit_mid || 0) + 0.05,
      max_risk_usd: Number(ex.max_risk_usd || 0),
      expiration: ex.expiration || '',
      strike: ex.short_strike ?? null,
      long_strike: ex.long_strike ?? null,
      opt_type: String(o.playbook_label || '').toLowerCase().includes('call') ? 'call' : 'put',
      strikes_label: ex.short_strike != null ? `${ex.short_strike}/${ex.long_strike}` : '',
      iv: ex.short_iv ?? ex.iv ?? ex.atm_iv ?? null,
    });
  } else {
    const px = Number(ex.spot || ex.price || ex.last || 0);
    const stopPx = ex.stop_price != null ? Number(ex.stop_price) : (px > 0 ? Number((px * 0.93).toFixed(2)) : null);
    openStageTicket({
      asset_type: 'stock',
      ticker: o.ticker,
      strategy: o.playbook_label || 'Shares',
      spot: px,
      price: px,
      stop_price: stopPx,
      tfsa_legal: true,
    });
  }
}

function stageLiveEtf(idx) {
  const o = (window._LIVE_ETF_OPPS || [])[idx];
  if (!o) return;
  const ex = o.extra || {};
  openStageTicket({
    asset_type: 'option',
    ticker: o.ticker,
    strategy: o.playbook_label || 'O1 Bull Put',
    spot: Number(ex.spot || 0),
    is_credit: true,
    tfsa_legal: false,
    mid_price: Number(ex.credit_mid || 0),
    bid: Number(ex.credit_cross || ex.walk_away_limit || Math.max(0.05, Number(ex.credit_mid || 0) - 0.05)),
    ask: Number(ex.credit_mid || 0) + 0.05,
    max_risk_usd: Number(ex.max_risk_usd || 0),
    expiration: ex.expiration || '',
    strike: ex.short_strike ?? null,
    long_strike: ex.long_strike ?? null,
    opt_type: String(o.playbook_label || '').toLowerCase().includes('call') ? 'call' : 'put',
    strikes_label: `${ex.short_strike ?? ''}/${ex.long_strike ?? ''}`,
    iv: ex.short_iv ?? ex.iv ?? ex.atm_iv ?? null,
  });
}

function stageBestActionDte(idx) {
  const r = (STATE?.best_action?.dte_rows || [])[idx];
  if (!r || !r.ticker) return;
  const mid = Number(r.credit_mid || 0);
  const lim = Number(r.limit_k035 || Math.max(0.05, mid - 0.05));
  openStageTicket({
    asset_type: 'option',
    ticker: r.ticker,
    strategy: r.bucket_key === '60_120D' ? 'O1 Bull Put' : 'Bull Put',
    is_credit: true,
    tfsa_legal: false,
    mid_price: mid,
    bid: lim,
    ask: mid + Math.max(0.02, mid - lim),
    max_risk_usd: Number(r.max_risk_usd || 0),
    expiration: r.expiration || '',
    strikes_label: r.strikes || '',
  });
}

async function loadAll(refresh = false) {
  const url = '/desk/api/overview' + (refresh ? '?refresh=1' : '');
  try {
    STATE = await apiFetch(url);
  } catch (err) {
    const msg = err?.message || String(err);
    setToast('Connection error — click REFRESH (' + msg + ')');
    const tp = document.getElementById('t-plan');
    if (tp) tp.innerHTML = `<p class="bad">Desk backend unreachable (${esc(msg)}). Make sure <code>Launch_Options_Desk.bat</code> or <code>.venv\\Scripts\\opt.exe web</code> is running, then <button class="btn" onclick="loadAll(false)">Retry</button>.</p>`;
    return;
  }
  const s = STATE.snapshot || {};
  // The header comes from the last saved radar scan; say which session its numbers are from, and flag it when the
  // price database already holds a newer session than the scan used.
  const latestBar = STATE.health?.pipes?.ohlcv?.as_of || '';
  const asOfTag = (d) => d ? ` · ${String(d).slice(5)}` : '';
  const spyEl = document.getElementById('tb-spy');
  spyEl.textContent = s.spy_last != null
    ? `SPY $${Number(s.spy_last).toFixed(2)} (${s.spy_chg_1d_pct>=0?'+':''}${Number(s.spy_chg_1d_pct||0).toFixed(1)}%)${asOfTag(s.ohlcv_as_of)}`
    : 'SPY —';
  const spyStale = !!(s.ohlcv_as_of && latestBar && s.ohlcv_as_of < latestBar);
  spyEl.classList.toggle('warn', spyStale);
  spyEl.title = spyStale ? `From the last saved scan (${s.ohlcv_as_of}); prices through ${latestBar} are on disk. Click REFRESH to rescan.` : `Close of ${s.ohlcv_as_of || 'unknown session'}`;
  const vixEl = document.getElementById('tb-vix');
  vixEl.textContent = `VIX ${s.vix!=null?Number(s.vix).toFixed(1):'—'} ${s.vix_term||''}${asOfTag(s.vix_as_of)}`;
  const vixStale = !!(s.vix_as_of && latestBar && s.vix_as_of < latestBar);
  vixEl.classList.toggle('warn', vixStale);
  vixEl.title = vixStale ? `VIX reading from ${s.vix_as_of}; newer prices are on disk.` : `VIX as of ${s.vix_as_of || 'unknown'}`;
  const reg = document.getElementById('tb-regime');
  reg.textContent = s.regime_posture || '—';
  reg.className = 'pill ' + (s.regime_posture === 'RISK_ON' ? 'good' : s.regime_posture === 'RISK_OFF' ? 'bad' : 'warn');

  // H4 Execution Clock & Portfolio Heat topbar pills
  const ew = STATE.execution_window || {};
  const tbExec = document.getElementById('tb-exec');
  if (tbExec) {
    tbExec.textContent = ew.flag ? `CLK ${ew.flag}` : `CLK ${ew.window || 'OK'}`;
    tbExec.className = 'pill ' + (ew.flag ? 'bad' : (ew.window === 'OPTIMAL' ? 'good' : 'info'));
    tbExec.title = ew.note || '';
  }
  const ht = STATE.portfolio_heat || {};
  const tbHeat = document.getElementById('tb-heat');
  if (tbHeat && ht.heat_cap_usd != null) {
    tbHeat.textContent = `HEAT $${Number(ht.total_heat_usd||0).toFixed(0)}/${Number(ht.heat_cap_usd||0).toFixed(0)} (${Number(ht.heat_pct||0).toFixed(1)}%)`;
    tbHeat.className = 'pill ' + (ht.status === 'OVER_CAP' ? 'bad' : ht.status === 'ELEVATED' ? 'warn' : 'good');
  }
  const sg = STATE.sleeve_guard || STATE.rebalance?.sleeve_guard || {};
  const sgSt = String(sg.state || 'WAITING').toUpperCase();
  const sgCls = sgSt === 'OK' ? 'good' : (sgSt === 'PAUSE' ? 'bad' : (sgSt === 'REVIEW' ? 'warn' : 'info'));
  const sgTip = `VM_OUTLOOK_TOP3 guard: ${sgSt} (${sg.sessions || 0} sessions${sg.as_of ? ' as of ' + sg.as_of : ''}) · ${sg.rules || 'docs/CORE_SLEEVE_STOP_RULES.md'}`;
  for (const gid of ['tb-guard', 't-guard']) {
    const gel = document.getElementById(gid);
    if (gel) {
      gel.textContent = `SLEEVE: ${sgSt}`;
      gel.className = 'pill ' + sgCls;
      gel.title = sgTip;
    }
  }
  const xr = STATE.cross_asset_regime || {};
  const tbXr = document.getElementById('tb-xregime');
  if (tbXr && xr.posture) {
    const xp = String(xr.posture);
    const xCls = xp === 'RISK_ON_QUIET' ? 'good' : (xp === 'EVENT_SHOCK_BACKWARDATION' || xp === 'MACRO_HEADWIND_DEFENSIVE' ? 'bad' : 'warn');
    tbXr.textContent = 'POSTURE: ' + xp.replace(/_/g, ' ');
    tbXr.className = 'pill ' + xCls;
    tbXr.title = `${xr.headline || ''} · Options: ${(xr.options_playbook && xr.options_playbook.bias) || ''} · Click to open /decide Thesis Radar`;
  }
  const us = STATE.universe_stats || {};
  const tbUni = document.getElementById('tb-uni');
  if (tbUni && us.ohlcv_count != null) {
    tbUni.textContent = `UNI ${us.ohlcv_count}/${us.expanded_target_count || 800} · OPT ${us.archived_chains_count || 0}`;
    tbUni.title = `Equities in OHLCV: ${us.ohlcv_count} (expandable to ${us.expanded_target_count}) · Archived Options: ${us.archived_chains_count} · Broad Options: ${us.broad_options_count} · Flow Hotlist: ${us.hotlist_count}`;
  }

  document.getElementById('tb-macro').textContent = 'Next: ' + (s.next_macro_event || '—');
  document.getElementById('t-asof').textContent = (s.generated_at || '').slice(0, 16);

  // [0] Morning Ritual
  const mr = STATE.morning_ritual || {};
  document.getElementById('r-grade').textContent = mr.status_grade || 'READY';
  document.getElementById('r-steps').innerHTML = (mr.steps || []).map(st =>
    `<div class="ritual-step"><b>${st.step}. ${esc(st.title)}</b> <span class="pill info">${esc(st.status)}</span><div>${esc(st.headline)}</div><div class="muted">${esc(st.detail)}</div></div>`
  ).join('');

  // [1] Market & Vol Telemetry Strip (SPY 30d tape, CBOE VIX Term Structure, Liquidity & Heat)
  const mp = STATE.alpha?.macro_plumbing || {};
  const vc = mp.vix_curve || {};
  const vixSvg = typeof vixCurveSvg === 'function' ? vixCurveSvg(vc, mp.vix_term_label || s.vix_term) : '';
  const spyChg = Number(s.spy_chg_1d_pct || 0);
  const spyCol = spyChg >= 0 ? 'var(--good)' : 'var(--bad)';
  const spySpark = typeof sparkSvg === 'function' ? sparkSvg(STATE.spy_spark || [], {w: 138, h: 36}) : '';
  const vixTermLbl = mp.vix_term_label || s.vix_term || '—';
  const vixTermCls = String(vixTermLbl).toUpperCase().includes('BACKWARD') ? 'bad' : (String(vixTermLbl).toUpperCase().includes('CONTANGO') ? 'good' : 'warn');
  const hPctMini = Math.min(100, Math.round((Number(ht.heat_pct||0) / Math.max(1, Number(ht.heat_cap_pct||10))) * 100));
  const liqB = mp.fed_net_liquidity_b != null ? `$${(Number(mp.fed_net_liquidity_b)/1000).toFixed(2)}T` : null;
  const liq4w = mp.fed_liq_chg_4w_b != null ? `${Number(mp.fed_liq_chg_4w_b)>=0?'+':''}${Number(mp.fed_liq_chg_4w_b).toFixed(0)}B` : null;
  const pulseEl = document.getElementById('t-pulse');
  if (pulseEl) {
    pulseEl.innerHTML = `
      <div class="pulse-tile">
        <div class="pulse-head"><span>SPY Tape · 30d</span><span class="pill ${s.regime_posture==='RISK_ON'?'good':s.regime_posture==='RISK_OFF'?'bad':'warn'}">${esc(s.regime_posture || '—')}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.spy_last != null ? '$' + Number(s.spy_last).toFixed(2) : '—'}</div>
            <div class="pulse-sub"><span style="color:${spyCol};font-weight:700">${spyChg>=0?'+':''}${spyChg.toFixed(2)}% 1d</span><span>As of ${esc(s.ohlcv_as_of || '—')}</span></div>
          </div>
          <div>${spySpark}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span>CBOE VIX Term Curve</span><span class="pill ${vixTermCls}">${esc(vixTermLbl)}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.vix != null ? Number(s.vix).toFixed(1) : '—'}</div>
            <div class="pulse-sub"><span>${vc.vix3m ? '3M ' + Number(vc.vix3m).toFixed(1) : 'Spot VIX'}</span><span>${esc(s.vix_as_of || '')}</span></div>
          </div>
          <div style="flex:1;max-width:210px">${vixSvg || '<span class="muted" style="font-size:11px">Run Upd Alpha for 9D/3M/6M curve</span>'}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span>Liquidity &amp; Book Heat</span><span class="pill ${ht.status==='OVER_CAP'?'bad':ht.status==='ELEVATED'?'warn':'good'}">${Number(ht.heat_pct||0).toFixed(1)}% / ${Number(ht.heat_cap_pct||10)}%</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${liqB ? esc(liqB) : ('$' + Number(ht.remaining_heat_usd||0).toFixed(0))}</div>
            <div class="pulse-sub">${liqB ? `<span>Fed Net Liq</span>${liq4w ? `<span class="${Number(mp.fed_liq_chg_4w_b)>=0?'good':'bad'}">4w ${esc(liq4w)}</span>` : ''}` : `<span>Heat room left</span><span>${esc(STATE.profile?.cash_etf||'SGOV')} ${esc(STATE.cash_yield_label||'')}</span>`}</div>
          </div>
        </div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${hPctMini}%;background:${ht.status==='OVER_CAP'?'var(--bad)':ht.status==='ELEVATED'?'var(--warn)':'var(--good)'}"></div></div>
      </div>`;
  }

  // [1] Best Action Today & Calibrated 0DTE->240D Strip
  const ba = STATE.best_action || {};
  document.getElementById('t-o1-meter').textContent = ba.o1_fill_meter || STATE.attribution?.execution_slippage?.o1_progress_line || '';
  document.getElementById('t-best-actions').innerHTML = (ba.actions || []).map(a => {
    const cls = ['PROVEN','PROMISING'].includes(a.evidence_label) ? 'good' : (a.evidence_label === 'WAIT' ? 'info' : 'warn');
    const tk0 = (a.tickers || [])[0] || '';
    const stageBtn = tk0 ? `<button class="btn" onclick="openCard('${esc(tk0)}')">Inspect ${esc(tk0)}</button>` : '';
    const chips = typeof metricChipsHtml === 'function' ? metricChipsHtml(`${a.prob_text || ''} ${a.why || ''}`) : '';
    return `<div class="subcard">
      <div class="subcard-head"><span><span class="pill ${cls}">${esc(a.evidence_label)}</span> <span class="pill info">${esc(a.account)}</span></span>${stageBtn}</div>
      <div style="font-weight:700;color:var(--ink-strong)">${esc(a.headline)}</div>
      ${chips}
      <div style="font-size:12px;margin-top:4px" class="good">${esc(a.prob_text)}</div>
      ${a.sizing_text ? `<div style="font-size:12px;margin-top:4px"><b>Sizing:</b> ${esc(a.sizing_text)}</div>` : ''}
      <div class="muted" style="font-size:11.5px;margin-top:4px">${esc(a.why)}</div>
    </div>`;
  }).join('') || '<div class="muted">Best-action summary unavailable until OHLCV cache loads.</div>';

  document.querySelector('#t-dte-strip tbody').innerHTML = (ba.dte_rows || []).map((r, idx) => {
    const bCls = r.evidence_label === 'PROMISING' ? 'good' : (r.evidence_label === 'CLOSED' ? 'bad' : 'warn');
    const pwin = r.p_win != null ? `${(r.p_win*100).toFixed(0)}% (n=${r.n_backtest||0})` : '—';
    const pfTail = r.pf != null ? `PF ${Number(r.pf).toFixed(2)}${r.avg_loss!=null ? ' · Tail '+(Number(r.avg_loss)*100).toFixed(0)+'%' : ''}` : '—';
    const exTxt = r.ticker ? `<b>${esc(r.ticker)}</b> ${esc(r.strikes||'')} (${r.dte??'—'}d)` : '<span class="muted">No live quote</span>';
    const midTxt = r.credit_mid != null ? `$${Number(r.credit_mid).toFixed(2)}${r.limit_k035!=null ? ' / <b>$'+Number(r.limit_k035).toFixed(2)+'</b>' : ''}` : '—';
    const fricVal = r.friction_pct != null ? Number(r.friction_pct) * 100 : null;
    const fricTxt = fricVal != null ? `${fricVal.toFixed(1)}%` : '—';
    const fricPct = fricVal != null ? Math.min(100, Math.round(fricVal * 2.5)) : 0;
    const fricCol = fricVal == null ? 'var(--line)' : (fricVal <= 12 ? 'var(--good)' : fricVal <= 22 ? 'var(--warn)' : 'var(--bad)');
    return `<tr>
      <td><b>${esc(r.bucket_label)}</b></td>
      <td><span class="pill ${bCls}">${esc(r.evidence_label)}</span></td>
      <td>${exTxt}</td>
      <td class="num">${midTxt}</td>
      <td class="num ${fricVal!=null?'cbar':''}" style="--p:${fricPct}%;--cbar-c:${fricCol}">${fricTxt}</td>
      <td class="num">${esc(pwin)}</td>
      <td class="num">${esc(pfTail)}</td>
      <td>${r.ticker ? `<button class="btn good-btn" onclick="stageBestActionDte(${idx})">Stage</button>` : '<span class="muted">—</span>'}</td></tr>`;
  }).join('') || '<tr><td colspan="8" class="muted">No DTE calibration buckets loaded.</td></tr>';

  // [1] Today plan, Core & Radar
  document.getElementById('t-plan').innerHTML = (STATE.action_plan || []).map(x => `<p style="margin:6px 0">${esc(x)}</p>`).join('');
  document.getElementById('t-sgov').textContent = `${STATE.profile?.cash_etf || 'SGOV'} @ ${STATE.cash_yield_label || ''}`;
  document.getElementById('t-core').innerHTML = (s.core_allocation || []).map(c => {
    const pct = (Number(c.target_weight||0)*100).toFixed(1);
    const tk = c.ticker === 'CASH' ? (STATE.profile?.cash_etf || 'SGOV') + ' (Cash)' : c.ticker;
    return `<div class="core-row"><div class="core-top"><b>${esc(tk)}</b><span class="mono">${pct}%</span></div><div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
  }).join('');
  renderRadarTable();

  // [2] Sectors + RRG
  const rows = STATE.sector_board || [];
  document.getElementById('s-rrg').innerHTML = renderRRG(rows);
  const rrgReadEl = document.getElementById('s-rrg-read');
  if (rrgReadEl) rrgReadEl.innerHTML = STATE.rrg_read ? renderChartReadCard(STATE.rrg_read, { title: 'Sector Rotation Read', factorsOpen: false }) : '';
  const maxRs63 = Math.max(8, ...rows.map(r => Math.abs(Number(r.rs_63d_pct || 0))));
  document.querySelector('#s-board tbody').innerHTML = rows.map(r => {
    const rs63 = r.rs_63d_pct != null ? Number(r.rs_63d_pct) : null;
    const barP = rs63 != null ? Math.min(100, Math.round((Math.abs(rs63) / maxRs63) * 100)) : 0;
    const barC = rs63 != null && rs63 >= 0 ? 'var(--good)' : 'var(--bad)';
    const sp = typeof sparkSvg === 'function' ? sparkSvg(r.spark_21d || [], {w: 58, h: 18}) : '';
    return `<tr class="clickable" onclick="openCard('${esc(r.etf)}')">
    <td>${r.rank}</td><td><b>${esc(r.etf)}</b></td><td class="spark-box">${sp || '—'}</td><td>${esc(r.name)}</td>
    <td class="${r.posture==='FAVOR'?'good':r.posture==='AVOID'?'bad':'muted'}">${esc(r.posture)}</td>
    <td class="num">${(Number(r.weight||0)*100).toFixed(0)}%</td>
    <td class="num ${r.rs_21d_pct>=0?'good':'bad'}">${r.rs_21d_pct!=null?Number(r.rs_21d_pct).toFixed(1)+'%':'—'}</td>
    <td class="num ${rs63!=null?(rs63>=0?'good cbar':'bad cbar'):''}" style="--p:${barP}%;--cbar-c:${barC}">${rs63!=null?rs63.toFixed(1)+'%':'—'}</td>
    <td class="num">${r.pct_above_200d!=null?Number(r.pct_above_200d).toFixed(0)+'%':'—'}</td></tr>`;
  }).join('');

  // [3] Alpha Labs
  const alpha = STATE.alpha || {};
  document.querySelector('#a-skew tbody').innerHTML = (alpha.skew_signals || []).slice(0, 12).map(x => `<tr class="clickable" onclick="openCard('${esc(x.ticker)}')">
    <td><b>${esc(x.ticker)}</b></td><td class="num">$${Number(x.spot||0).toFixed(2)}</td>
    <td class="num ${x.cw_iv_spread_vp>=0?'good':'bad'}">${x.cw_iv_spread_vp!=null?x.cw_iv_spread_vp.toFixed(2)+'vp':'—'}</td>
    <td class="num">${x.put_smirk_vp!=null?x.put_smirk_vp.toFixed(2)+'vp':'—'}</td>
    <td class="num ${x.net_gex_m>=0?'good':'bad'}">${x.net_gex_m!=null?x.net_gex_m.toFixed(1):'—'}</td>
    <td>${esc(x.signal_label)}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">Click UPD ALPHA above to archive live option chains.</td></tr>';
  const macroVisual = vixSvg ? `<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--line)"><div style="flex:1;min-width:210px">${vixSvg}</div><div class="mchips">${liqB?`<span class="mchip"><span>Fed Net Liq</span><b>${esc(liqB)}</b></span>`:''}${liq4w?`<span class="mchip ${Number(mp.fed_liq_chg_4w_b)>=0?'good':'bad'}"><span>4w Δ</span><b>${esc(liq4w)}</b></span>`:''}<span class="mchip ${vixTermCls}"><span>VIX Curve</span><b>${esc(vixTermLbl)}</b></span></div></div>` : '';
  document.getElementById('a-macro').innerHTML = macroVisual + `<pre class="mono-pre">${esc(alpha.macro_text || 'Click UPD ALPHA to populate macro plumbing.')}</pre>`;
  document.querySelector('#a-occ tbody').innerHTML = (alpha.occ_uoa || []).slice(0, 12).map(u => `<tr class="clickable" onclick="openCard('${esc(u.symbol)}')">
    <td><b>${esc(u.symbol)}</b></td><td class="num">${Number(u.total_vol||0).toLocaleString()}</td>
    <td class="num">${Number(u.total_oi||0).toLocaleString()}</td>
    <td class="num">${u.vol_to_oi!=null?u.vol_to_oi.toFixed(2)+'x':'—'}</td>
    <td class="num">${u.oi_delta_pct!=null?(u.oi_delta_pct>=0?'+':'')+u.oi_delta_pct.toFixed(1)+'%':'—'}</td>
    <td>${esc(u.signal_label)}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">Click UPD ALPHA or run `opt alpha archive-occ`.</td></tr>';
  document.querySelector('#a-cal tbody').innerHTML = (alpha.calendar_spreads || []).slice(0, 10).map(c => `<tr class="clickable" onclick="openCard('${esc(c.ticker)}')">
    <td><b>${esc(c.ticker)}</b></td><td>${c.front_dte}d / ${c.back_dte}d</td>
    <td class="num">$${c.strike} ${esc(c.opt_type[0].toUpperCase())}</td>
    <td class="num good">+${Number(c.iv_diff_vp).toFixed(1)}vp</td>
    <td class="num">$${Number(c.net_debit_mid).toFixed(2)}</td>
    <td class="num">${(Number(c.friction_pct)*100).toFixed(1)}%</td></tr>`).join('') || '<tr><td colspan="6" class="muted">No front-rich ETF calendars right now.</td></tr>';
  document.querySelector('#a-finra tbody').innerHTML = (alpha.finra_flow || []).slice(0, 15).map(f => `<tr class="clickable" onclick="openCard('${esc(f.symbol)}')">
    <td><b>${esc(f.symbol)}</b></td><td>${esc(f.trade_date||'')}</td>
    <td class="num">${(Number(f.short_ratio||0)*100).toFixed(1)}%</td>
    <td class="num">${f.avg_20d_ratio!=null?(Number(f.avg_20d_ratio)*100).toFixed(1)+'%':'—'}</td>
    <td class="num ${(f.ratio_z||0)>=1.5?'warn':(f.ratio_z||0)<=-1.5?'good':''}">${f.ratio_z!=null?Number(f.ratio_z).toFixed(2):'—'}</td>
    <td class="num">${f.ats_avg_block!=null?Math.round(f.ats_avg_block).toLocaleString():'—'}</td>
    <td><span class="pill ${f.signal_label==='LOW_SHORT_VOL_ACCUM'?'good':f.signal_label==='HIGH_SHORT_VOL'?'warn':'info'}">${esc(f.signal_label||'')}</span></td></tr>`).join('') || '<tr><td colspan="7" class="muted">No FINRA Reg SHO cache yet — click UPD ALPHA or run `opt alpha finra-flow --refresh`.</td></tr>';
  document.querySelector('#a-edgar tbody').innerHTML = (alpha.edgar_events || []).slice(0, 20).map(e => `<tr class="clickable" onclick="openCard('${esc(e.ticker)}')">
    <td><span class="pill warn">${esc(e.event_type)}</span></td><td><b>${esc(e.ticker)}</b></td>
    <td>${esc(e.filed_date)}</td><td>${esc(e.summary)}</td><td class="muted">${esc(e.source)}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Click UPD ALPHA to fetch SEC EDGAR filings.</td></tr>';

  // [4] Portfolio Heat, 3-Bucket Attribution, Open Paper Options, Ghost Race & Book
  const hPctBar = Math.min(100, Math.round((Number(ht.heat_pct||0) / Math.max(1, Number(ht.heat_cap_pct||10))) * 100));
  const fxTxt = ht.usdcad ? ` · USDCAD ${ht.usdcad} (TFSA ≈ $${Number(ht.tfsa_est_cad||0).toLocaleString()} CAD)` : '';
  const noStopWarn = (ht.no_stop_tickers || []).length ? ` · <span class="bad">NO STOP: ${esc(ht.no_stop_tickers.join(', '))}</span>` : '';
  document.getElementById('b-heat-strip').innerHTML =
    `<div style="font-size:12px"><b>Open Heat:</b> $${Number(ht.total_heat_usd||0).toFixed(0)} / $${Number(ht.heat_cap_usd||0).toFixed(0)} (${Number(ht.heat_pct||0).toFixed(1)}% of $${Number(ht.account_total_usd||0).toLocaleString()} · Equities $${Number(ht.equity_risk_usd||0).toFixed(0)} + Options $${Number(ht.option_risk_usd||0).toFixed(0)} · Remaining $${Number(ht.remaining_heat_usd||0).toFixed(0)})${fxTxt}${noStopWarn}</div>` +
    `<div class="bar-wrap" style="height:9px"><div class="bar-fill" style="width:${hPctBar}%;background:${ht.status==='OVER_CAP'?'var(--bad)':ht.status==='ELEVATED'?'var(--warn)':'var(--good)'}"></div></div>`;

  const attr = STATE.attribution || {};
  const bEdge = attr.strategy_edge || {}, bSlip = attr.execution_slippage || {}, bDisc = attr.discipline_leaks || {};
  document.getElementById('b-attr-strip').innerHTML = `
    <div class="subcard">
      <div class="muted" style="font-size:11px">1. STRATEGY EDGE (Stocks + Closed Opts)</div>
      <div style="font-size:15px;font-weight:700" class="${(bEdge.pnl_usd||0)>=0?'good':'bad'}">$${Number(bEdge.pnl_usd||0).toFixed(0)} <span class="muted" style="font-size:11px">(${bEdge.trades||0} trades${bEdge.win_rate_pct!=null?' · '+bEdge.win_rate_pct+'% win':''})</span></div>
      <div class="muted" style="font-size:11px">Closed Paper Opts: ${attr.closed_options_count||0} ($${Number(attr.closed_options_pnl_usd||0).toFixed(0)})</div>
    </div>
    <div class="subcard">
      <div class="muted" style="font-size:11px">2. EXECUTION SLIPPAGE (k &amp; BAD_FILL)</div>
      <div style="font-size:15px;font-weight:700" class="${(bSlip.pnl_usd||0)>=0?'good':'bad'}">$${Number(bSlip.pnl_usd||0).toFixed(0)} <span class="muted" style="font-size:11px">(${bSlip.fill_attempts||0} fills logged)</span></div>
      <div class="muted" style="font-size:11px">${esc(bSlip.o1_progress_line || 'Log real limit fills to calibrate k <= 0.35')}</div>
    </div>
    <div class="subcard">
      <div class="muted" style="font-size:11px">3. DISCIPLINE LEAKS (BROKE_RULES)</div>
      <div style="font-size:15px;font-weight:700" class="${(bDisc.pnl_usd||0)>=0?'good':'bad'}">$${Number(bDisc.pnl_usd||0).toFixed(0)} <span class="muted" style="font-size:11px">(${bDisc.trades||0} trades)</span></div>
      <div class="muted" style="font-size:11px">Target: $0 unforced rule-break drag</div>
    </div>`;

  function _thesisMetaHtml(obj) {
    const bits = [];
    if (obj.setup_tag) bits.push(`<span class="pf-tag setup">${esc(obj.setup_tag)}</span>`);
    if (obj.chart_read_stance) {
      const iv = obj.chart_read_interval ? esc(obj.chart_read_interval) + ' · ' : '';
      bits.push(`<span class="pf-tag stance">${iv}${esc(obj.chart_read_stance)}</span>`);
    }
    if (obj.thesis_note) bits.push(`<span class="pf-note">${esc(obj.thesis_note)}</span>`);
    return bits.length ? `<div style="margin-top:3px;display:flex;flex-wrap:wrap;gap:3px">${bits.join('')}</div>` : '';
  }

  document.querySelector('#b-open-opts tbody').innerHTML = (ht.open_options || []).map(o => `<tr>
    <td>#${o.entry_id}</td><td><b>${esc(o.ticker)}</b></td><td>${esc(o.strategy_name)}${_thesisMetaHtml(o)}</td>
    <td>${esc((o.expiration||'').slice(0,10))} (${o.dte!=null?o.dte+'d':'—'})</td>
    <td>${o.strike ?? '—'}${o.long_strike!=null ? ' / '+o.long_strike : ''}</td>
    <td class="num">$${Number(o.net_credit || o.entry_price || 0).toFixed(2)}</td>
    <td class="num">${o.quantity ?? 1}</td>
    <td class="num">$${Number(o.risk_usd || 0).toLocaleString()}</td>
    <td class="${o.exit_alert?'bad':'muted'}">${esc(o.exit_alert || 'HOLD')}</td>
    <td><button class="btn" onclick="openCloseOptModal(${o.entry_id},'${esc(o.ticker)}','${esc(o.strategy_name)}',${Number(o.net_credit || o.entry_price || 0)})">Close</button></td></tr>`).join('') || '<tr><td colspan="10" class="muted">No open paper option positions in paper_trades.db.</td></tr>';

  const ofEl = document.getElementById('b-opt-forensics');
  if (ofEl) ofEl.innerHTML = renderOptionsForensicsHtml(STATE.options_forensics);
  const ofMeta = document.getElementById('b-of-meta');
  if (ofMeta && STATE.options_forensics) {
    const of = STATE.options_forensics;
    const rng = Array.isArray(of.chain_archive_range) ? ` · archive ${of.chain_archive_range[0]}..${of.chain_archive_range[1]}` : '';
    ofMeta.textContent = `${of.reconstructed_count || 0}/${of.total_closed || 0} closed with archived paths${rng}`;
  }

  const race = STATE.ghost_race || {};
  document.getElementById('b-race-meta').textContent = `${(race.dates||[])[0]||''} .. ${(race.dates||[]).slice(-1)[0]||''}`;
  document.getElementById('b-race-svg').innerHTML = renderGhostSVG(race);
  const raceReadEl = document.getElementById('b-race-read');
  if (raceReadEl) raceReadEl.innerHTML = STATE.ghost_race_read ? renderChartReadCard(STATE.ghost_race_read, { title: 'Portfolio Curve & Heat Read', factorsOpen: false }) : '';
  document.querySelector('#b-picks tbody').innerHTML = (STATE.book?.equity_picks || []).map(p => `<tr>
    <td>#${p.pick_id}</td><td>${esc((p.date||'').slice(0,10))}</td><td><b>${esc(p.ticker)}</b></td>
    <td>${esc(p.playbook_id)}${_thesisMetaHtml(p)}</td><td class="num">$${Number(p.entry_price||0).toFixed(2)}</td>
    <td class="num">${p.current_price!=null?'$'+Number(p.current_price).toFixed(2):'—'}</td>
    <td class="num ${(p.unrealized_pct||0)>=0?'good':'bad'}">${p.unrealized_pct!=null?Number(p.unrealized_pct).toFixed(1)+'%':'—'}</td>
    <td>${p.status === 'OPEN'
      ? `<button class="btn" onclick="openCloseModal(${p.pick_id},'${esc(p.ticker)}',${p.current_price ?? p.entry_price})">Close</button> <span class="warn">${esc(p.exit_signal||'')}</span>`
      : `<span class="muted">CLOSED ${p.close_tag ? '['+esc(p.close_tag)+']' : ''}</span>`}</td></tr>`).join('') || '<tr><td colspan="8" class="muted">No stock/ETF picks logged yet.</td></tr>';

  const sf = STATE.tfsa_safety || {};
  const craCls = sf.cra_status === 'SAFE_INVESTOR' ? 'good' : (sf.cra_status === 'WATCH_CADENCE' ? 'warn' : 'bad');
  document.getElementById('b-safety').innerHTML =
    `<p><span class="pill ${craCls}">${esc(sf.cra_status || 'SAFE_INVESTOR')}</span> ` +
    `<b>${sf.trades_ytd ?? 0}</b> YTD trades · 15% US Div Drag: <b>$${Number(sf.total_tax_drag_usd_yr||0).toFixed(2)}/yr</b> (${Number(sf.weighted_tax_drag_bps||0).toFixed(0)} bps)` +
    (sf.room_remaining_cad != null ? ` · TFSA Room Left: <b>$${Number(sf.room_remaining_cad).toLocaleString()} CAD</b>` : '') +
    `</p>` + (sf.cra_notes || []).map(n => `<div class="muted" style="font-size:11px;margin-bottom:3px">• ${esc(n)}</div>`).join('');

  const pf = STATE.profile || {};
  document.getElementById('pf-tfsa').value = pf.tfsa_usd ?? '';
  document.getElementById('pf-risk').value = pf.risk_budget_usd ?? '';
  document.getElementById('pf-cash').value = pf.cash_etf ?? 'SGOV';
  document.getElementById('pf-room').value = pf.tfsa_room_cad ?? '';
  document.getElementById('pf-ytd').value = pf.tfsa_contributed_ytd_cad ?? '';
  const coreEl = document.getElementById('b-core-holdings');
  if (coreEl) coreEl.innerHTML = coreHoldingsEditorHtml(pf.core_holdings || {});
  if (!SB_INIT_DONE) {
    if (pf.risk_budget_usd) document.getElementById('sb-risk').value = String(pf.risk_budget_usd);
    if (pf.account_type) document.getElementById('sb-acct').value = String(pf.account_type).toLowerCase();
    SB_INIT_DONE = true;
  }

  const reb = STATE.rebalance || {};
  const rebSg = reb.sleeve_guard || STATE.sleeve_guard || {};
  const rebSgSt = String(rebSg.state || 'WAITING').toUpperCase();
  const rebSgCls = rebSgSt === 'OK' ? 'good' : (rebSgSt === 'PAUSE' ? 'bad' : (rebSgSt === 'REVIEW' ? 'warn' : 'info'));
  const rebSgNote = rebSgSt === 'PAUSE' ? ' · PAUSE: drawdown limit exceeded' : (rebSgSt === 'REVIEW' ? ' · REVIEW: no new capital until reviewed' : '');
  document.getElementById('b-rebal').innerHTML = `<div class="rebal-head"><div><span class="pill ${rebSgCls}" style="margin-right:6px">SLEEVE: ${esc(rebSgSt)}</span><b>${esc(reb.due_message||'')}</b><div class="muted" style="font-size:12px">Account $${Number(reb.account_usd||0).toLocaleString()} USD · ${esc(STATE.profile?.cash_etf||'SGOV')} reserve $${Number(reb.estimated_cash_after_usd||0).toLocaleString()}${esc(rebSgNote)}</div></div><button class="btn good-btn" onclick="applyRebalanceWeb()">Apply &amp; Save Rebalance</button></div>` +
    `<div class="scroll"><table><thead><tr><th>Action</th><th>ETF</th><th class="num">Order Sh</th><th class="num">Delta $</th></tr></thead><tbody>` +
    (reb.orders||[]).map(o => `<tr><td class="${o.action==='BUY'?'good':o.action==='SELL'?'bad':'muted'}">${esc(o.action)}</td><td><b>${esc(o.ticker)}</b></td><td class="num">${o.delta_shares||0}</td><td class="num">$${Number(o.delta_usd||0).toFixed(0)}</td></tr>`).join('') + '</tbody></table></div>';

  // [5] Lab LEDs, Capture Health, Mistakes & Playbooks
  const pipes = STATE.health?.pipes || {};
  document.getElementById('l-leds').innerHTML = Object.entries(pipes).map(([k, v]) =>
    `<div class="led"><span class="dot ${esc(v.status)}"></span><b>${esc(k.toUpperCase())}</b> <span class="muted">${esc(v.detail)}</span></div>`).join('');

  const ch = STATE.capture_health || {};
  const chSess = ch.sessions || [];
  const verN = (ch.verified_sessions || []).length;
  const chHtml = `<p style="margin:4px 0"><b>Verified Sessions: ${verN} / ${chSess.length}</b> · ${esc(bSlip.o1_progress_line || '')}</p>` +
    (chSess.length ? `<div class="scroll"><table><thead><tr><th>Session</th><th>State</th><th>Chain Job</th><th>Research Job</th><th>Issues</th></tr></thead><tbody>` +
    chSess.map(sr => {
      const iss = Object.entries(sr.issues || {}).map(([k, v]) => `${k}: ${(v||[]).join('; ')}`).join(' · ');
      return `<tr><td><b>${esc(sr.session)}</b></td><td><span class="pill ${sr.state==='verified'?'good':sr.state==='pending'?'info':'warn'}">${esc(sr.state)}</span></td><td>${esc(sr.chain_job)}</td><td>${esc(sr.research_job)}</td><td class="muted">${esc(iss || 'Clean')}</td></tr>`;
    }).join('') + '</tbody></table></div>' : '<span class="muted">No session receipts yet — install Windows scheduled task via scripts/install_archive_task.ps1.</span>');
  document.getElementById('l-capture').innerHTML = chHtml;

  const mrows = STATE.book?.mistake_costs?.by_tag || [];
  document.querySelector('#l-mistakes tbody').innerHTML = mrows.map(m => `<tr>
    <td><b>${esc(m.tag)}</b></td><td class="num">${m.count}</td>
    <td class="num">${Number(m.win_rate_pct||0).toFixed(0)}%</td>
    <td class="num ${m.avg_ret_pct>=0?'good':'bad'}">${m.avg_ret_pct>=0?'+':''}${Number(m.avg_ret_pct||0).toFixed(1)}%</td>
    <td class="num ${m.pnl_usd>=0?'good':'bad'}">$${Number(m.pnl_usd||0).toFixed(0)}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Close picks with Post-Mortem tags to measure mistake costs.</td></tr>';
  document.getElementById('l-clocks').innerHTML = (STATE.health?.readouts || []).map(r => `<p style="margin:6px 0">⏱ ${esc(r)}</p>`).join('');
  document.querySelector('#l-playbooks tbody').innerHTML = (STATE.playbooks || []).map(p => `<tr>
    <td><span class="pill ${p.evidence_tier==='VALIDATED'?'good':p.evidence_tier==='LEAD'?'info':'warn'}">${esc(p.evidence_tier)}</span></td>
    <td><b>${esc(p.id)}</b></td><td>${esc((p.accounts||[]).join(', '))}</td><td>${esc(p.horizon_label)}</td></tr>`).join('');
  loadUnifiedPortfolio();
  loadExecutionCoach();
  loadMissionControl(false);
}

function mcAgeText(h) {
  if (h == null) return '—';
  return h >= 48 ? (h / 24).toFixed(1) + 'd ago' : Math.round(h) + 'h ago';
}

function renderCloudRecorderStrip(cloud) {
  if (!cloud) return '';
  const cls = h => h === 'OK' ? 'good' : (h === 'STALE' ? 'bad' : (h === 'PARTIAL' || h === 'NO_STATUS' ? 'warn' : 'info'));
  const head = '<div class="mc-cloud-head"><b>Cloud Recorder Health</b><span class="muted">options-data · as of the last sync on this PC · statuses &amp; counts only</span></div>';
  if (!cloud.configured) {
    return `<div class="mc-cloud">${head}<div class="mc-cloud-job"><span class="pill info">NOT_SET_UP</span>` +
      `<span class="muted">No options-data clone on this PC. Set up once: <code>opt lab cloud-sync --setup URL</code></span></div></div>`;
  }
  const job = (title, j) => {
    j = j || {};
    const parts = Object.entries(j.parts || {}).map(([k, v]) => `${k} ${v}`).join(' · ');
    const c = j.counts || {};
    const counts = [
      c.chain_symbols != null ? `${c.chain_symbols}/${c.chain_requested != null ? c.chain_requested : '?'} chain symbols` : '',
      c.estimate_symbols != null ? `${c.estimate_symbols} estimate symbols` : '',
    ].filter(Boolean).join(' · ');
    return `<div class="mc-cloud-job"><span class="pill ${cls(j.health)}">${esc(j.health || '—')}</span>` +
      `<b>${esc(title)}</b><span class="mono">${esc(j.night || '—')}</span>` +
      `<span class="muted">${esc(parts || 'no parts reported')}</span>` +
      (counts ? `<span class="muted">${esc(counts)}</span>` : '') +
      `<span class="muted mono mc-cloud-age">${esc(j.recorded_at_utc || '—')} · ${esc(mcAgeText(j.age_hours))}</span></div>`;
  };
  return `<div class="mc-cloud">${head}${job('Stocks + estimates', cloud.stocks)}${job('Crypto studies', cloud.crypto)}</div>`;
}

function renderMissionControl(mc) {
  const box = document.getElementById('l-mission-control');
  if (!box) return;
  if (!mc || !mc.summary || !Array.isArray(mc.studies)) {
    box.innerHTML = '<p class="muted">Locked-study mission control unavailable.</p>';
    return;
  }
  const sm = mc.summary;
  const meta = document.getElementById('l-mc-meta');
  if (meta) {
    meta.textContent = `${sm.total_locked || 0} locked · ${sm.dry_run_verified_count || 0}/${sm.total_locked || 0} read scripts verified · ${mc.asof_utc || ''}`;
  }
  const nxtDays = sm.next_unlock_days != null ? `${sm.next_unlock_days}d` : '—';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Locked Studies</span><b>${sm.total_locked || 0}</b><small>${sm.healthy_count || 0} capture healthy · ${sm.quiet_count || 0} quiet · ${sm.waiting_count || 0} waiting</small></div>
    <div class="pf-kpi"><span>Next Unlock</span><b class="warn">${esc(sm.next_unlock_date || '—')} (${esc(nxtDays)})</b><small>${esc(sm.next_unlock_label || '')}</small></div>
    <div class="pf-kpi"><span>&gt;24h Gap Alerts</span><b class="${(sm.gap_alert_count || 0) > 0 ? 'bad' : 'good'}">${sm.gap_alert_count || 0}</b><small>${sm.missing_count || 0} missing archive(s)</small></div>
    <div class="pf-kpi"><span>Read Scripts Dry-Run</span><b class="${sm.dry_run_verified_count === sm.total_locked ? 'good' : 'warn'}">${sm.dry_run_verified_count || 0} / ${sm.total_locked || 0}</b><small>Import &amp; signature verified (zero outcomes read)</small></div>
  </div>`;

  const guard = `<div class="mc-guard"><b>LOCKED-STUDY GUARDRAIL:</b> ${esc(mc.guardrail_notice || '')}</div>`;
  const alerts = Array.isArray(mc.gap_alerts) ? mc.gap_alerts : [];
  const alertHtml = alerts.length
    ? `<div class="mc-alerts">${alerts.map(a => `<div class="mc-alert-item ${a.health === 'MISSING' ? '' : 'warn'}">
        <span class="pill ${a.health === 'MISSING' ? 'bad' : 'warn'}">${esc(a.health || 'GAP_ALERT')}</span>
        <b>${esc(a.label || a.id)}</b>
        <span class="muted mono">${esc(a.read_date || 'sample')} ${a.days_remaining != null ? '(' + a.days_remaining + 'd)' : ''}</span>
        <span>${esc(a.reason || '')}</span>
        <code class="muted" style="margin-left:auto;font-size:11px">${esc(a.archive_path || '')}</code>
      </div>`).join('')}</div>`
    : '<p class="good" style="font-size:12px;margin:0 0 8px">All daily locked-study capture feeds are within their 24h freshness window.</p>';

  const rows = mc.studies.map(s => {
    const hCls = (s.health === 'OK' || s.health === 'OK_QUIET') ? 'good' : (s.health === 'MISSING' ? 'bad' : (s.health === 'GAP_ALERT' ? 'warn' : 'info'));
    const hb = s.heartbeat || null;
    const hbTxt = hb && hb.last_run_utc ? `heartbeat ${mcAgeText(hb.age_hours)}${hb.source ? ' (' + hb.source + ')' : ''}` : '';
    const rs = s.read_script || {};
    const dryPill = rs.dry_run_ok
      ? `<span class="pill good" title="${esc(rs.module + '.' + rs.signature)}">DRY-RUN OK</span>`
      : `<span class="pill bad" title="${esc(rs.error || 'Verify failed')}">DRY-RUN ERR</span>`;
    const ageTxt = s.age_hours != null ? (s.age_hours >= 48 ? (s.age_hours / 24).toFixed(1) + 'd ago' : Math.round(s.age_hours) + 'h ago') : '—';
    const dRem = s.days_remaining != null ? `<span class="muted mono">(${s.days_remaining}d)</span>` : '';
    return `<tr>
      <td class="mono" style="white-space:nowrap"><b>${esc(s.read_date || '20 fills')}</b> ${dRem}</td>
      <td><b>${esc(s.label || s.id)}</b><div class="muted" style="font-size:11px">${esc(s.target_note || '')}</div></td>
      <td class="num mono">${Number(s.row_count || 0).toLocaleString()}<div class="muted" style="font-size:10.5px">${esc(s.archive_path || '')}</div></td>
      <td style="white-space:nowrap">${esc(s.last_capture_utc || '—')}<div class="muted" style="font-size:10.5px">${esc(ageTxt)}</div>${hbTxt ? `<div class="muted" style="font-size:10.5px">${esc(hbTxt)}</div>` : ''}</td>
      <td><span class="pill ${hCls}">${esc(s.health || '')}</span><div class="muted" style="font-size:10.5px">${esc(s.gap_reason || '')}</div></td>
      <td>${dryPill}<div class="muted mono" style="font-size:10.5px">${esc(rs.command || '')}</div></td>
    </tr>`;
  }).join('');

  box.innerHTML = guard + kpis + renderCloudRecorderStrip(mc.cloud_recorder) + alertHtml +
    `<div class="scroll"><table><thead><tr><th>Unlock Date</th><th>Locked Study</th><th class="num">Captured Rows</th><th>Last Capture</th><th>Capture Health</th><th>Read Script Dry-Run</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

async function loadMissionControl(force) {
  try {
    const mc = await apiFetch('/desk/api/mission-control?verify=1');
    renderMissionControl(mc);
    if (force) setToast('Re-verified all locked study capture counts & read scripts (zero outcomes read)', 'good');
  } catch (err) {
    const box = document.getElementById('l-mission-control');
    if (box) box.innerHTML = `<p class="muted">Mission control unavailable (${esc(err?.message || err)}).</p>`;
  }
}

function renderTicketCooldownBanner(tk) {
  const el = document.getElementById('tm-cooldown-banner');
  if (!el) return;
  const tg = tk && tk.tilt_guard ? tk.tilt_guard : null;
  if (!tg || !tg.triggered) {
    el.style.display = 'none';
    el.innerHTML = '';
    return;
  }
  const hi = tg.severity === 'high_tilt';
  const rTxt = (tg.reasons || []).map(r => esc(r)).join(' ');
  el.style.display = 'block';
  el.className = 'tilt-banner' + (hi ? ' high' : '');
  el.innerHTML = `<div class="ec-banner-head"><span>SOFT COOLDOWN GUARD (${hi ? 'HIGH TILT' : 'SOFT COOLDOWN'})</span><span class="pill ${hi ? 'bad' : 'warn'}">${tg.consecutive_losses || 0} loss streak · ${Number(tg.daily_loss_util_pct || 0).toFixed(0)}% daily cap</span></div>` +
    `<div>${rTxt}</div>` +
    `<div class="muted" style="font-size:11.5px;margin-top:3px">${esc(tg.prompt || '')}</div>` +
    `<label class="tilt-ack"><input type="checkbox" id="tm-tilt-ack"/> I paused and confirm this trade still passes my written rules (optional soft check)</label>`;
}

function renderTicketH4Banner(tk) {
  const el = document.getElementById('tm-h4-banner');
  if (!el) return;
  const ec = tk && tk.execution_coach ? tk.execution_coach : null;
  const h4 = ec && ec.h4_timing ? ec.h4_timing : null;
  const okA = ec && ec.options_k ? ec.options_k : null;
  if (!h4 || (tk && tk.asset_type === 'stock')) {
    el.style.display = 'none';
    el.innerHTML = '';
    return;
  }
  const sev = 'sev-' + String(h4.severity || 'info').replace(/[^a-z]/g, '');
  const kLine = okA && okA.median_realized_k != null
    ? `Your realized median k: <b>${Number(okA.median_realized_k).toFixed(2)}</b> vs ${Number(okA.hurdle_k || 0.35).toFixed(2)} O1 hurdle (${okA.n_filled || 0}/${okA.n_attempts || 0} filled)`
    : `O1 hurdle: work limits inside k <= ${Number((okA && okA.hurdle_k) || 0.35).toFixed(2)} (${(okA && okA.n_filled) || 0} fills logged)`;
  el.style.display = 'block';
  el.className = 'ec-banner ' + sev;
  el.innerHTML = `<div class="ec-banner-head"><span>${esc(h4.headline || '')}</span><span class="pill ${h4.severity==='danger'?'bad':h4.severity==='warn'?'warn':h4.severity==='optimal'?'good':'info'}">${esc(h4.et_time || '')}</span></div>` +
    `<div>${esc(h4.detail || '')}</div>` +
    `<div class="ec-banner-meta"><span>Spread regime: <b>${esc(h4.spread_hint || '')}</b></span><span>Optimal: <b>${esc(h4.next_optimal_window || '')}</b></span><span>${kLine}</span></div>`;
}

function renderDeskExecutionCoach(ec) {
  const box = document.getElementById('b-exec-coach');
  if (!box) return;
  if (!ec || !ec.h4_timing || !ec.options_k) {
    box.innerHTML = '<p class="muted">Execution coach unavailable.</p>';
    return;
  }
  const h4 = ec.h4_timing;
  const okA = ec.options_k;
  const cm = ec.crypto_maker || {};
  const meta = document.getElementById('b-ec-meta');
  if (meta) meta.textContent = `${h4.et_time || ''} · ${okA.n_attempts || 0} option fill attempts logged`;
  const sev = 'sev-' + String(h4.severity || 'info').replace(/[^a-z]/g, '');
  const medK = okA.median_realized_k != null ? Number(okA.median_realized_k).toFixed(2) : '—';
  const meanK = okA.mean_realized_k != null ? Number(okA.mean_realized_k).toFixed(2) : '—';
  const fr = okA.fill_rate != null ? Math.round(okA.fill_rate * 100) + '%' : '—';
  const inH = okA.pct_within_hurdle != null ? Math.round(okA.pct_within_hurdle * 100) + '%' : '—';
  const kCls = okA.status === 'BEAT_HURDLE' ? 'good' : okA.status === 'OVER_HURDLE' ? 'bad' : okA.status === 'AT_HURDLE' ? 'warn' : '';
  const winRows = (okA.by_window_et || []).map(w => `<tr><td>${esc(w.window)}</td><td class="num">${w.filled}/${w.attempts}</td><td class="num">${w.fill_rate!=null?Math.round(w.fill_rate*100)+'%':'—'}</td><td class="num ${w.median_k!=null?(w.median_k<=0.35?'good':'bad'):''}">${w.median_k!=null?Number(w.median_k).toFixed(2):'—'}</td></tr>`).join('');
  const winTbl = winRows ? `<div class="scroll" style="margin-top:8px"><table><thead><tr><th>ET Execution Window</th><th class="num">Filled / Att</th><th class="num">Fill%</th><th class="num">Median k</th></tr></thead><tbody>${winRows}</tbody></table></div>` : '';
  const crFr = cm.maker_fill_rate != null ? Math.round(cm.maker_fill_rate * 100) + '%' : '—';
  box.innerHTML = `<div class="ec-banner ${sev}">
      <div class="ec-banner-head"><span>${esc(h4.headline || '')}</span><span class="pill ${h4.severity==='danger'?'bad':h4.severity==='warn'?'warn':h4.severity==='optimal'?'good':'info'}">${esc(h4.spread_hint || '')}</span></div>
      <div>${esc(h4.detail || '')}</div>
    </div>
    <div class="pf-kpis">
      <div class="pf-kpi"><span>Realized Median k</span><b class="${kCls}">${medK}</b><small>Mean ${meanK} vs ${Number(okA.hurdle_k || 0.35).toFixed(2)} O1 hurdle</small></div>
      <div class="pf-kpi"><span>Options Limit Fill Rate</span><b>${fr}</b><small>${okA.n_filled || 0} filled / ${okA.n_attempts || 0} attempts</small></div>
      <div class="pf-kpi"><span>Within k &lt;= 0.35</span><b class="${kCls}">${inH}</b><small>${esc(okA.status || 'COLLECTING')}</small></div>
      <div class="pf-kpi"><span>Crypto Maker ALO Fill%</span><b>${crFr}</b><small>${cm.maker_orders_filled || 0} filled · ${cm.maker_orders_missed || 0} missed · saved $${Number(cm.estimated_fee_saved_usd || 0).toFixed(2)}</small></div>
    </div>
    <p class="muted" style="font-size:12px;margin:4px 0">${esc(okA.coaching_note || '')}</p>
    ${winTbl}`;
  renderO1SprintTargets(ec.o1_sprint);
}

function o1SprintBarHtml(sp) {
  if (!sp) return '';
  const n = Number(sp.filled || 0), tgt = Number(sp.target || 20) || 20;
  const left = sp.remaining != null ? Number(sp.remaining) : Math.max(0, tgt - n);
  const pct = Math.max(0, Math.min(100, Math.round(100 * n / tgt)));
  const pend = Number(sp.pending_markouts || 0);
  return `<div class="o1-sprint">
    <div class="o1-sprint-head"><b>O1 20-Fill Sprint</b><span class="mono">${n} / ${tgt} fills</span>
      <span class="muted">${left} to go · ${Number(sp.attempts || 0)} attempts</span>
      <span class="o1-sprint-actions">
        <button type="button" class="btn" onclick="openMarkoutModal()"><span class="pill ${pend ? 'warn' : 'good'}">${pend} pending markout${pend === 1 ? '' : 's'}</span></button>
        <button type="button" class="btn" onclick="openQuickFillLog()">Quick-Log Fill</button>
      </span></div>
    <div class="o1-bar" role="progressbar" aria-valuemin="0" aria-valuemax="${tgt}" aria-valuenow="${n}"><span style="width:${pct}%"></span></div>
    <div class="muted" style="font-size:11px">${esc(sp.note || '')}</div>
  </div>`;
}

function renderO1SprintTargets(sp) {
  if (!sp) return;
  for (const id of ['b-o1-sprint', 'tm-o1-sprint']) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = o1SprintBarHtml(sp);
  }
}

function renderMarkoutList(data) {
  const box = document.getElementById('markout-list');
  if (!box) return;
  const rows = data && Array.isArray(data.pending) ? data.pending : [];
  if (!rows.length) {
    box.innerHTML = '<p class="muted">No filled orders are waiting for a markout.</p>';
    return;
  }
  box.innerHTML = rows.map(p => {
    const id = Number(p.fill_id);
    const mins = Number(p.age_minutes);
    const age = isFinite(mins) ? (mins >= 120 ? (mins / 60).toFixed(1) + 'h' : Math.round(mins) + 'm') : '—';
    const live = p.has_legs
      ? `<button type="button" class="btn" onclick="saveMarkout(${id}, true)">Fetch live mid</button>`
      : `<span class="muted" title="Log fills with legs (opt desk log-fill --legs) to fetch a live mid">no legs: type the mid</span>`;
    return `<div class="markout-row"><b class="mono">#${id}</b><span>${esc(p.ticker || '')}</span><span>${esc(p.structure || '')}</span>` +
      `<span class="pill info">${esc(p.side || '')}</span><span class="muted mono">${esc(age)} ago</span>` +
      `<input id="mo-mid-${id}" class="inp" style="width:84px" placeholder="combo mid" inputmode="decimal" aria-label="Combo mid for fill ${id}"/>` +
      `${live}<button type="button" class="btn good-btn" onclick="saveMarkout(${id}, false)">Save markout</button></div>`;
  }).join('');
}

async function openMarkoutModal() {
  const modal = document.getElementById('markout-modal');
  if (modal) modal.classList.add('open');
  const box = document.getElementById('markout-list');
  if (box) box.innerHTML = '<p class="muted">Loading fills waiting for a markout…</p>';
  try {
    const d = await apiFetch('/desk/api/pending-markouts');
    renderMarkoutList(d);
    renderO1SprintTargets(d.o1_sprint);
  } catch (err) {
    if (box) box.innerHTML = `<p class="muted">Pending markouts unavailable (${esc(err?.message || err)}).</p>`;
  }
}

function hideMarkoutModal() {
  const modal = document.getElementById('markout-modal');
  if (modal) modal.classList.remove('open');
}

async function saveMarkout(id, live) {
  const body = { fill_id: id };
  if (live) {
    body.live = true;
  } else {
    const inp = document.getElementById('mo-mid-' + id);
    const v = parseFloat(inp ? String(inp.value || '').trim() : '');
    if (!isFinite(v) || v < 0) { setToast('Type the combo mid first, or fetch a live one', 'warn'); return; }
    body.mark_after_mid = v;
  }
  try {
    const d = await apiFetch('/desk/api/fill-markout', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    setToast(`Markout saved for #${id} (${d.source}, ${Math.round(Number(d.mark_after_minutes || 0))}m after the fill)`, 'good');
    renderO1SprintTargets(d.o1_sprint);
    renderMarkoutList(await apiFetch('/desk/api/pending-markouts'));
  } catch (err) {
    setToast('Markout not saved: ' + (err?.message || err), 'bad');
  }
}

function openQuickFillLog() {
  hideMarkoutModal();
  // A quick-logged fill is its own order: drop the last staged ticket so its Chart Read and thesis are not attached.
  LAST_STAGED_OBJ = null;
  const title = document.getElementById('tm-title');
  if (title) title.textContent = 'Quick-Log Real Fill Attempt';
  for (const id of ['tm-gates', 'tm-sizing', 'tm-ladder', 'tm-o1-status']) {
    const el = document.getElementById(id);
    if (el) { el.innerHTML = ''; el.textContent = ''; }
  }
  for (const id of ['tm-book-impact', 'tm-h4-banner', 'tm-cooldown-banner', 'tm-log-paper-btn']) {
    const el = document.getElementById(id);
    if (el) el.style.display = 'none';
  }
  const crBadge = document.getElementById('tm-cr-badge');
  if (crBadge) crBadge.innerHTML = '<span class="muted">No cached Chart Read</span>';
  for (const id of ['lf-tk', 'lf-bid', 'lf-ask', 'lf-lim', 'lf-fill', 'lf-wait', 'lf-notes', 'tm-thesis', 'tm-setup']) {
    const el = document.getElementById(id);
    if (el) el.value = '';
  }
  const filledCb = document.getElementById('lf-filled');
  if (filledCb) filledCb.checked = true;
  const st = document.getElementById('lf-struct');
  if (st) st.value = 'O1 ';
  if (typeof updateLiveFillK === 'function') updateLiveFillK();
  const modal = document.getElementById('ticket-modal');
  if (modal) modal.classList.add('open');
  const tk = document.getElementById('lf-tk');
  if (tk) tk.focus();
}

function coreRowHtml(tk, sh) {
  return `<tr class="core-row"><td><input class="inp core-tk" value="${esc(tk)}" maxlength="10" placeholder="VTI" aria-label="Ticker"/></td>` +
    `<td class="num"><input class="inp core-sh" value="${esc(String(sh))}" inputmode="decimal" placeholder="0" aria-label="Shares"/></td>` +
    `<td><button type="button" class="btn" onclick="this.closest('tr').remove()" aria-label="Remove row">✕</button></td></tr>`;
}

function coreHoldingsEditorHtml(h) {
  const rows = Object.entries(h || {}).sort((a, b) => a[0].localeCompare(b[0]));
  return `<div class="core-hold">
    <div class="core-hold-head"><b>Core Holdings</b><span class="muted">60-second sync · powers the SPY-beta Δ$ in Unified Portfolio</span></div>
    ${rows.length ? '' : '<p class="muted" style="margin:4px 0">No Core holdings saved yet. Add each ETF and its share count.</p>'}
    <table class="core-tbl"><thead><tr><th>Ticker</th><th class="num">Shares</th><th></th></tr></thead>
      <tbody id="core-rows">${rows.map(([tk, sh]) => coreRowHtml(tk, sh)).join('')}</tbody></table>
    <div class="form-row" style="margin-top:6px">
      <button type="button" class="btn" onclick="addCoreRow()">+ Add row</button>
      <button type="button" class="btn go" onclick="saveCoreHoldings()">Save Core Holdings</button>
    </div>
  </div>`;
}

function addCoreRow() {
  const body = document.getElementById('core-rows');
  if (body) body.insertAdjacentHTML('beforeend', coreRowHtml('', ''));
}

async function saveCoreHoldings() {
  const holdings = [];
  document.querySelectorAll('#core-rows tr.core-row').forEach(tr => {
    const tk = String((tr.querySelector('.core-tk') || {}).value || '').trim();
    const sh = String((tr.querySelector('.core-sh') || {}).value || '').trim();
    if (tk) holdings.push({ ticker: tk, shares: sh === '' ? 0 : sh });
  });
  try {
    const d = await apiFetch('/desk/api/core-holdings', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ holdings }),
    });
    if (STATE.profile) STATE.profile.core_holdings = d.core_holdings;
    const el = document.getElementById('b-core-holdings');
    if (el) el.innerHTML = coreHoldingsEditorHtml(d.core_holdings || {});
    setToast(`Saved ${d.count} Core holding(s)`, 'good');
    if (typeof loadUnifiedPortfolio === 'function') loadUnifiedPortfolio();
  } catch (err) {
    setToast('Core holdings not saved: ' + (err?.message || err), 'bad');
  }
}

async function loadExecutionCoach() {
  try {
    const ec = await apiFetch('/desk/api/execution-coach');
    renderDeskExecutionCoach(ec);
  } catch (err) {
    const box = document.getElementById('b-exec-coach');
    if (box) box.innerHTML = `<p class="muted">Execution coach unavailable (${esc(err?.message || err)}).</p>`;
  }
}

let UNIFIED_PORTFOLIO = null;
function scrollToUnifiedPortfolio() {
  setTimeout(() => {
    const el = document.getElementById('b-unified-card');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, 40);
}
function renderDeskUnifiedPortfolio(u) {
  UNIFIED_PORTFOLIO = u;
  const hBadge = document.getElementById('h-xheat');
  if (hBadge && typeof paintUnifiedHeatBadge === 'function') paintUnifiedHeatBadge(hBadge, u);
  const tbBadge = document.getElementById('tb-xheat');
  if (tbBadge && u && u.heat) {
    const st = String(u.heat.status || 'COOL').toUpperCase();
    tbBadge.textContent = u.heat.badge_text || 'X-HEAT —';
    tbBadge.className = 'pill ' + (st === 'HOT' ? 'bad' : st === 'ELEVATED' ? 'warn' : st === 'NORMAL' ? 'info' : 'good');
    tbBadge.title = hBadge ? hBadge.title : '';
  }
  const meta = document.getElementById('b-unified-meta');
  if (meta && u && u.asof) {
    meta.textContent = `${u.total_positions || 0} open across desks · as of ${u.asof}`;
  }
  const box = document.getElementById('b-unified');
  if (box && typeof renderUnifiedPortfolioHtml === 'function') {
    box.innerHTML = renderUnifiedPortfolioHtml(u);
  }
}
async function loadUnifiedPortfolio() {
  try {
    const u = await apiFetch('/desk/api/unified-portfolio');
    renderDeskUnifiedPortfolio(u);
  } catch (err) {
    const box = document.getElementById('b-unified');
    if (box) box.innerHTML = `<p class="muted">Unified cross-desk portfolio unavailable (${esc(err?.message || err)}).</p>`;
  }
}

// ── Options Path Forensics Renderer (Tab 4 Book) ──
function _fmtSignedUsd(v) {
  if (v == null || !isFinite(Number(v))) return '—';
  const n = Number(v);
  return (n >= 0 ? '+$' : '-$') + Math.abs(Math.round(n)).toLocaleString();
}
function renderOptionsGreeksSvg(sum) {
  if (!sum || !(sum.greeks_count > 0)) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">Step-by-step Δ / Θ / Vega P&amp;L split requires at least 2 archived quote days per closed trade.</p>';
  }
  const items = [
    { label: 'Delta', val: Number(sum.total_delta_usd || 0) },
    { label: 'Gamma', val: Number(sum.total_gamma_usd || 0) },
    { label: 'Theta', val: Number(sum.total_theta_usd || 0) },
    { label: 'Vega', val: Number(sum.total_vega_usd || 0) },
    { label: 'Resid', val: Number(sum.total_residual_usd || 0) },
  ];
  const maxAbs = Math.max(10, ...items.map(x => Math.abs(x.val)));
  const W = 360, rowH = 28, H = items.length * rowH + 16, xMid = 195, halfW = 100;
  let g = `<line x1="${xMid}" x2="${xMid}" y1="6" y2="${H - 8}" stroke="var(--line-strong)"/>`;
  items.forEach((it, idx) => {
    const cy = 18 + idx * rowH;
    const bw = Math.max(2, (Math.abs(it.val) / maxAbs) * halfW);
    const bx = it.val >= 0 ? xMid : xMid - bw;
    const col = it.label === 'Resid' ? 'var(--muted)' : (it.val >= 0 ? 'var(--good)' : 'var(--bad)');
    g += `<text x="6" y="${cy + 3.5}" style="fill:var(--ink);font-weight:600">${it.label}</text>`;
    g += `<rect x="${bx.toFixed(1)}" y="${cy - 7}" width="${bw.toFixed(1)}" height="14" rx="2" fill="${col}" fill-opacity=".85"/>`;
    g += `<text x="${W - 4}" y="${cy + 3.5}" text-anchor="end" style="fill:${col};font-weight:700">${_fmtSignedUsd(it.val)}</text>`;
  });
  return `<svg class="pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Approximate Greek P&amp;L attribution">${g}</svg>
    <p class="muted" style="font-size:11px;margin:4px 0 0">Approximate Taylor decomposition across ${sum.greeks_count} reconstructed closed trade(s); Residual = higher-order / spread / unobserved gaps.</p>`;
}
function renderOptionsMaeMfeSvg(trades) {
  const pts = (trades || []).filter(t => t.path_available && t.mae_usd != null && t.mfe_usd != null);
  if (!pts.length) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">MAE vs MFE plot starts once closed paper options overlap archived chain snapshots.</p>';
  }
  const maxMae = Math.max(50, ...pts.map(t => Math.abs(Number(t.mae_usd)))) * 1.1;
  const maxMfe = Math.max(50, ...pts.map(t => Math.max(0, Number(t.mfe_usd)))) * 1.1;
  const W = 360, H = 170, m = { l: 48, r: 16, t: 12, b: 26 };
  const X = v => m.l + (Math.max(0, v) / maxMae) * (W - m.l - m.r);
  const Y = v => H - m.b - (Math.max(0, v) / maxMfe) * (H - m.t - m.b);
  let g = '';
  for (let i = 0; i <= 3; i++) {
    const yv = maxMfe * i / 3, xv = maxMae * i / 3;
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(yv).toFixed(1)}" y2="${Y(yv).toFixed(1)}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<text x="${m.l - 6}" y="${(Y(yv) + 3.5).toFixed(1)}" text-anchor="end">+$${Math.round(yv)}</text>`;
    g += `<text x="${X(xv).toFixed(1)}" y="${H - 8}" text-anchor="middle">-$${Math.round(xv)}</text>`;
  }
  const diag = Math.min(maxMae, maxMfe);
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(diag).toFixed(1)}" y2="${Y(diag).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="4 3" stroke-opacity=".5"/>`;
  pts.forEach(t => {
    const ax = Math.abs(Number(t.mae_usd)), ay = Math.max(0, Number(t.mfe_usd));
    const col = Number(t.realized_pnl_usd || 0) >= 0 ? 'var(--good)' : 'var(--bad)';
    const title = `#${t.entry_id} ${t.ticker} ${t.strategy_name}: Realized ${_fmtSignedUsd(t.realized_pnl_usd)} · MAE ${_fmtSignedUsd(t.mae_usd)} · MFE ${_fmtSignedUsd(t.mfe_usd)}`;
    g += `<circle cx="${X(ax).toFixed(1)}" cy="${Y(ay).toFixed(1)}" r="4.5" fill="${col}" fill-opacity=".85" stroke="var(--surface)" stroke-width="1.3"><title>${esc(title)}</title></circle>`;
  });
  return `<svg class="pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Options MAE vs MFE scatter">${g}</svg>
    <p class="muted" style="font-size:11px;margin:4px 0 0">|MAE| drawdown ($) vs MFE peak ($) across ${pts.length} reconstructed trade(s).</p>`;
}
function renderOptionsForensicsHtml(of) {
  if (!of || !(of.total_closed > 0)) {
    return '<p class="muted">No closed paper option trades in <code>paper_trades.db</code> yet. Close an open paper option to see MAE/MFE, 50%-TP/21-DTE counterfactual, and Δ/Θ/Vega attribution.</p>';
  }
  const sum = of.summary || {};
  const trades = Array.isArray(of.trades) ? of.trades : [];
  const cfTr = sum.cf_triggers || {};
  const rng = Array.isArray(of.chain_archive_range) ? `${of.chain_archive_range[0]} .. ${of.chain_archive_range[1]}` : 'none';
  const covNote = of.missing_quotes_count > 0
    ? `<p class="muted" style="font-size:11.5px;margin:0 0 10px"><b>Quote coverage:</b> ${of.reconstructed_count} of ${of.total_closed} closed trades overlap archived chains (${esc(rng)}). Missing dates are never fabricated or interpolated.</p>`
    : '';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Closed Options</span><b>${of.total_closed}</b><small>${of.reconstructed_count || 0} with archived paths</small></div>
    <div class="pf-kpi"><span>Realized P&amp;L</span><b class="${Number(sum.realized_pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(sum.realized_pnl_usd)}</b><small>ledger closed total</small></div>
    <div class="pf-kpi"><span>Median MFE / MAE</span><b><span class="good">${_fmtSignedUsd(sum.median_mfe_usd)}</span> / <span class="bad">${_fmtSignedUsd(sum.median_mae_usd)}</span></b><small>giveback ${sum.giveback_total_usd!=null?'$'+Math.round(sum.giveback_total_usd).toLocaleString():'—'}</small></div>
    <div class="pf-kpi"><span>Median Edge Eff</span><b>${sum.median_edge_efficiency!=null?Math.round(Number(sum.median_edge_efficiency)*100)+'%':'—'}</b><small>realized / peak MFE</small></div>
    <div class="pf-kpi"><span>50%TP / 21DTE CF Δ</span><b class="${Number(sum.cf_delta_total_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(sum.cf_delta_total_usd)}</b><small>${sum.cf_count||0} trades (${cfTr['50% TP']||0} TP · ${cfTr['21 DTE']||0} 21d)</small></div>
    <div class="pf-kpi"><span>Greek Split (Δ/Θ/V)</span><b>${sum.greeks_count>0?`${_fmtSignedUsd(sum.total_delta_usd)} / ${_fmtSignedUsd(sum.total_theta_usd)} / ${_fmtSignedUsd(sum.total_vega_usd)}`:'—'}</b><small>${sum.greeks_count||0} attributed trades</small></div>
  </div>`;
  const charts = `<div class="pf-charts">
    <div class="pf-chart-box"><h3><span>Approximate Δ / Γ / Θ / Vega Split</span><span class="muted" style="font-size:11px">USD</span></h3>${renderOptionsGreeksSvg(sum)}</div>
    <div class="pf-chart-box"><h3><span>Closed Trade MAE vs MFE</span><span class="muted" style="font-size:11px">drawdown vs peak</span></h3>${renderOptionsMaeMfeSvg(trades)}</div>
  </div>`;
  const rowsHtml = trades.slice(0, 40).map(t => {
    const cf = t.counterfactual || {};
    const gk = t.greeks_pnl || {};
    const cfTxt = cf.available
      ? `<span class="pill ${Number(cf.delta_vs_actual_usd||0)>0?'warn':'good'}">${esc(cf.trigger || '')}</span> <span class="${Number(cf.delta_vs_actual_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(cf.delta_vs_actual_usd)}</span>`
      : '<span class="muted">—</span>';
    const gkTxt = gk.available
      ? `<span class="mono" style="font-size:11px">Δ${_fmtSignedUsd(gk.delta_usd)} · Θ${_fmtSignedUsd(gk.theta_usd)} · V${_fmtSignedUsd(gk.vega_usd)}</span>`
      : '<span class="muted">—</span>';
    const pathVals = Array.isArray(t.path_points) ? t.path_points.map(p => Number(p.pnl_usd)) : [];
    const spark = pathVals.length >= 2 && typeof sparkSvg === 'function' ? sparkSvg(pathVals, { w: 72, h: 20 }) : '';
    const metaBits = [];
    if (t.setup_tag) metaBits.push(`<span class="pf-tag setup">${esc(t.setup_tag)}</span>`);
    if (t.chart_read_stance) metaBits.push(`<span class="pf-tag stance">${esc(t.chart_read_stance)}</span>`);
    if (t.thesis_note) metaBits.push(`<span class="pf-note">${esc(t.thesis_note)}</span>`);
    const pathCell = t.path_available
      ? `${spark} <span class="muted" style="font-size:10.5px">${t.quote_days}d</span>${metaBits.length ? ' ' + metaBits.join(' ') : ''}`
      : `<span class="muted" style="font-size:11px">${esc(t.note || 'No archived quotes')}</span>${metaBits.length ? ' ' + metaBits.join(' ') : ''}`;
    return `<tr>
      <td>#${t.entry_id}</td>
      <td><b>${esc(t.ticker)}</b> ${esc(t.strategy_name)}<br/><span class="muted" style="font-size:10.5px">${esc(t.strikes_label)}</span></td>
      <td>${esc(t.entry_date)} → ${esc(t.exit_date)}<br/><span class="muted" style="font-size:10.5px">exp ${esc(t.expiration)}</span></td>
      <td class="num ${Number(t.realized_pnl_usd||0)>=0?'good':'bad'}"><b>${_fmtSignedUsd(t.realized_pnl_usd)}</b></td>
      <td class="num">${t.path_available ? `<span class="bad">${_fmtSignedUsd(t.mae_usd)}</span> / <span class="good">${_fmtSignedUsd(t.mfe_usd)}</span>` : '<span class="muted">—</span>'}</td>
      <td class="num">${t.edge_efficiency!=null?Math.round(Number(t.edge_efficiency)*100)+'%':'—'}</td>
      <td>${cfTxt}</td>
      <td>${gkTxt}</td>
      <td>${pathCell}</td>
    </tr>`;
  }).join('');
  return `${covNote}${kpis}${charts}
    <div class="scroll"><table id="b-opt-forensics-tbl"><thead><tr><th>ID</th><th>Trade</th><th>Window</th><th class="num">Realized</th><th class="num">MAE / MFE</th><th class="num">Eff</th><th>50%TP / 21DTE CF</th><th>Δ / Θ / Vega</th><th>Path &amp; Thesis</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
}

// ── Unified Trade Staging Modal & Real Fill Logger ──
async function openStageTicket(payload, focusFill = false) {
  setToast(`Staging ticket for ${payload.ticker || ''}…`);
  try {
    const resp = await fetch('/desk/api/stage-ticket', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload),
    });
    const d = await resp.json();
    if (!d.ok || !d.ticket) { setToast('Stage error: ' + (d.error || '')); return; }
    const tk = d.ticket;
    LAST_STAGED_OBJ = { ticket: tk, request: payload };
    document.getElementById('tm-title').textContent = `Stage Ticket // ${tk.ticker} ${tk.strategy} (${tk.tfsa_legal ? 'TFSA OK' : 'TAXABLE ONLY'})`;
    renderTicketH4Banner(tk);
    renderTicketCooldownBanner(tk);
    document.getElementById('tm-gates').innerHTML = (tk.gates || []).map(g => {
      const cls = g.level === 'GREEN' ? 'good' : (g.level === 'RED' ? 'bad' : 'warn');
      return `<div class="gate-row"><span class="pill ${cls}">${esc(g.code)}</span><span>${esc(g.msg)}</span></div>`;
    }).join('');
    const sz = tk.sizing || {};
    document.getElementById('tm-sizing').innerHTML =
      `<b>Auto-Size (${esc(tk.heat_status || 'OK')}):</b> <span class="${sz.fits_cap?'good':'bad'}">${esc(sz.note || '')}</span>` +
      (tk.market_vs_model != null ? ` · <span class="${tk.market_vs_model < 1.15 ? 'warn' : 'good'}">IV/GARCH ${Number(tk.market_vs_model).toFixed(2)}x</span>` : '');
    const tl = tk.thesis_lock || {};
    const thEl = document.getElementById('tm-thesis');
    if (thEl) thEl.value = tl.thesis_note || '';
    const suEl = document.getElementById('tm-setup');
    if (suEl) suEl.value = tl.setup_tag || '';
    const crBadge = document.getElementById('tm-cr-badge');
    if (crBadge) {
      if (tl.chart_read_stance) {
        const tCls = String(tl.chart_read_tone || 'info').replace(/[^a-z]/g, '') || 'info';
        const ivP = tl.chart_read_interval ? `${esc(tl.chart_read_interval)} · ` : '';
        crBadge.innerHTML = `<span class="cr-stance tone-${tCls}" title="Auto-attached Chart Read stance">${ivP}${esc(tl.chart_read_stance)}</span>`;
      } else {
        crBadge.innerHTML = '<span class="muted">No cached Chart Read</span>';
      }
    }
    const logBtn = document.getElementById('tm-log-paper-btn');
    if (logBtn) {
      const canOptLog = tk.asset_type === 'option' && tk.strike != null && tk.expiration;
      const canStockLog = tk.asset_type === 'stock' && (Number(tk.spot || tk.mid || 0) > 0);
      logBtn.style.display = (canOptLog || canStockLog) ? '' : 'none';
      logBtn.textContent = tk.asset_type === 'stock' ? '+ Log Stock Pick' : '+ Paper Log Option';
    }
    const bi = tk.book_impact || null;
    const biEl = document.getElementById('tm-book-impact');
    if (biEl) {
      if (bi && bi.available) {
        const dUsd = Number(bi.marginal_bad_week_usd || 0);
        const dCls = bi.hedging ? 'good' : (dUsd > 0 ? 'warn' : '');
        const strPart = bi.after_stress_usd != null ? ` · Stressed -$${Number(bi.before_stress_usd||0).toFixed(0)} → -$${Number(bi.after_stress_usd).toFixed(0)}` : '';
        const crTag = (bi.cross_asset_crypto || []).length ? ` [Equity+${bi.cross_asset_crypto.join('/')}]` : '';
        biEl.style.display = 'block';
        biEl.innerHTML = `<b>Whole-Book 1-in-20 Bad Week${esc(crTag)} <span class="pill info">DESCRIPTIVE</span>:</b> ` +
          `-$${Number(bi.before_bad_week_usd||0).toFixed(0)} (${(Number(bi.before_bad_week_pct||0)*100).toFixed(1)}%) → ` +
          `<b>-$${Number(bi.after_bad_week_usd||0).toFixed(0)} (${(Number(bi.after_bad_week_pct||0)*100).toFixed(1)}%)</b> ` +
          `<span class="${dCls}">(${dUsd>=0?'+':''}$${dUsd.toFixed(0)} marginal)</span>${esc(strPart)}`;
      } else {
        biEl.style.display = 'none';
      }
    }
    const lad = tk.ladder || {};
    LAST_STAGED_TICKET = `${tk.broker_ticket}\\n${lad.step1_label || ''}\\n${lad.step2_label || ''}\\n${lad.abort_label || ''}`;
    document.getElementById('tm-ladder').textContent = LAST_STAGED_TICKET;
    renderModalO1Readout(tk.o1_verdict, tk.o1_fill_meter);
    const tmSprint = document.getElementById('tm-o1-sprint');
    if (tmSprint) tmSprint.innerHTML = o1SprintBarHtml(tk.execution_coach && tk.execution_coach.o1_sprint);
    const stEl = document.getElementById('tm-o1-status');
    if (stEl) stEl.textContent = '';

    // Pre-fill Real Fill Logger inputs cleanly
    document.getElementById('lf-broker').value = tk.tfsa_legal ? 'wealthsimple' : 'ibkr';
    document.getElementById('lf-tk').value = tk.ticker || '';
    document.getElementById('lf-struct').value = tk.default_fill_structure || tk.strategy || '';
    document.getElementById('lf-side').value = tk.side || 'BUY';
    document.getElementById('lf-bid').value = tk.bid != null ? Number(tk.bid).toFixed(2) : '';
    document.getElementById('lf-ask').value = tk.ask != null ? Number(tk.ask).toFixed(2) : '';
    document.getElementById('lf-lim').value = lad.p_mid != null ? Number(lad.p_mid).toFixed(2) : '';
    document.getElementById('lf-fill').value = '';
    document.getElementById('lf-wait').value = '';
    document.getElementById('lf-notes').value = '';
    document.getElementById('lf-filled').checked = true;
    updateLiveFillK();
    document.getElementById('ticket-modal').classList.add('open');
    if (focusFill) document.getElementById('lf-fill').focus();
    setToast(`Staged ${tk.ticker}`);
  } catch (err) {
    setToast('Stage ticket error: ' + err);
  }
}

function currentStagedThesisMeta() {
  const tl = (LAST_STAGED_OBJ && LAST_STAGED_OBJ.ticket && LAST_STAGED_OBJ.ticket.thesis_lock) || {};
  return {
    thesis_note: (document.getElementById('tm-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('tm-setup')?.value || '').trim(),
    chart_read_stance: tl.chart_read_stance || '',
    chart_read_interval: tl.chart_read_interval || '',
  };
}

async function logStagedWithThesis() {
  if (!LAST_STAGED_OBJ || !LAST_STAGED_OBJ.ticket) return;
  const tk = LAST_STAGED_OBJ.ticket;
  const meta = currentStagedThesisMeta();
  if (tk.asset_type === 'stock') {
    const px = Number(tk.spot || tk.mid || 0);
    const sh = Math.max(0.01, Number((tk.sizing || {}).qty || 1));
    const stopPx = (tk.sizing || {}).stop_price ?? null;
    const pb = String(tk.strategy || '').toLowerCase().includes('pullback') ? 'equity_pullback' : 'discretionary';
    const resp = await fetch('/desk/api/log-pick', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ ticker: tk.ticker, price: px, shares: sh, stop_price: stopPx, playbook_id: pb, ...meta }),
    });
    const d = await resp.json();
    setToast(d.ok ? `Logged stock pick #${d.pick_id} (${tk.ticker}) with thesis` : ('Pick log err: ' + (d.error || '')), d.ok ? 'good' : 'bad');
    if (d.ok) { hideTicketModal(); await loadAll(false); }
  } else {
    if (tk.strike == null || !tk.expiration) { setToast('Missing strike/expiration for paper log', 'warn'); return; }
    const qty = Math.max(1, Number((tk.sizing || {}).qty || 1));
    const resp = await fetch('/desk/api/options/paper-log', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        ticker: tk.ticker, strategy_name: tk.strategy, expiration: tk.expiration,
        strike: tk.strike, long_strike: tk.long_strike ?? null, opt_type: tk.opt_type || 'put',
        entry_price: tk.mid, quantity: qty, max_loss_usd: (tk.sizing || {}).risk_per_contract_usd ?? null,
        entry_iv: tk.entry_iv ?? null, entry_delta: tk.entry_delta ?? null, ...meta,
      }),
    });
    const d = await resp.json();
    setToast(d.ok ? `Paper-logged ${tk.ticker} ${tk.strategy} with thesis` : ('Paper log err: ' + (d.error || '')), d.ok ? 'good' : 'bad');
    if (d.ok) { hideTicketModal(); await loadAll(false); }
  }
}

function openQuickFillModal() {
  openStageTicket({
    asset_type: 'option', ticker: 'SPY', strategy: 'O1 Bull Put',
    is_credit: true, tfsa_legal: false, mid_price: 2.50, bid: 2.35, ask: 2.65, max_risk_usd: 1500,
  }, true);
}
function hideTicketModal() { document.getElementById('ticket-modal').classList.remove('open'); }
function copyStagedTicket() {
  if (!LAST_STAGED_TICKET) return;
  navigator.clipboard?.writeText(LAST_STAGED_TICKET).then(() => setToast('Broker ticket copied!', 'good')).catch(() => setToast('Copy blocked', 'warn'));
}
function updateLiveFillK() {
  const side = document.getElementById('lf-side').value;
  const bid = parseFloat(document.getElementById('lf-bid').value);
  const ask = parseFloat(document.getElementById('lf-ask').value);
  const lim = parseFloat(document.getElementById('lf-lim').value);
  const fp = parseFloat(document.getElementById('lf-fill').value);
  const eff = !isNaN(fp) ? fp : lim;
  const badge = document.getElementById('lf-k-badge');
  if (!badge) return;
  if (isNaN(bid) || isNaN(ask) || isNaN(eff) || ask <= bid) {
    badge.textContent = 'k = —'; badge.className = 'pill info'; return;
  }
  const mid = (bid + ask) / 2.0, half = (ask - bid) / 2.0;
  const k = side === 'SELL' ? (mid - eff) / half : (eff - mid) / half;
  badge.textContent = `k = ${k.toFixed(2)} (${k <= 0.35 ? 'PASS <=0.35' : 'OVER 0.35'})`;
  badge.className = 'pill ' + (k <= 0.35 ? 'good' : 'bad');
}
function renderModalO1Readout(o1, fallbackLine) {
  const el = document.getElementById('tm-o1');
  if (!el) return;
  if (o1 && typeof o1 === 'object' && o1.needed != null) {
    const att = Number(o1.attempts || 0), fil = Number(o1.filled || 0), need = Number(o1.needed || 20);
    const rate = o1.fill_rate != null ? `${Math.round(Number(o1.fill_rate) * 100)}%` : '—';
    const medK = o1.median_k != null ? Number(o1.median_k).toFixed(2) : '—';
    const tgt = o1.target_k != null ? Number(o1.target_k).toFixed(2) : '0.35';
    el.textContent = `O1 Fills: ${att} att · ${fil}/${need} filled (${rate}) · med k ${medK} vs ${tgt} · ${o1.verdict || 'COLLECTING'}`;
  } else {
    el.textContent = fallbackLine || '';
  }
}

async function quickLogFill(filled) {
  document.getElementById('lf-filled').checked = !!filled;
  const lim = parseFloat(document.getElementById('lf-lim').value);
  if (filled && !document.getElementById('lf-fill').value && !isNaN(lim)) {
    document.getElementById('lf-fill').value = lim.toFixed(2);
  }
  if (!filled) document.getElementById('lf-fill').value = '';
  const body = {
    broker: document.getElementById('lf-broker').value,
    ticker: document.getElementById('lf-tk').value.trim().toUpperCase(),
    structure: document.getElementById('lf-struct').value.trim(),
    side: document.getElementById('lf-side').value,
    bid: parseFloat(document.getElementById('lf-bid').value),
    ask: parseFloat(document.getElementById('lf-ask').value),
    limit_posted: lim,
    fill_price: filled ? (document.getElementById('lf-fill').value !== '' ? parseFloat(document.getElementById('lf-fill').value) : lim) : null,
    wait_seconds: document.getElementById('lf-wait').value !== '' ? parseInt(document.getElementById('lf-wait').value, 10) : null,
    filled: !!filled,
    notes: document.getElementById('lf-notes').value.trim() || (filled ? '1-click filled' : '1-click aborted'),
    ...currentStagedThesisMeta(),
  };
  if (!body.ticker || isNaN(body.bid) || isNaN(body.ask) || isNaN(body.limit_posted)) {
    setToast('Fill in Ticker, Bid, Ask, and Limit price'); return;
  }
  const resp = await fetch('/desk/api/log-fill', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
  });
  const d = await resp.json();
  if (d.ok) {
    renderModalO1Readout(d.o1_verdict, d.o1_progress_line);
    const stEl = document.getElementById('tm-o1-status');
    if (stEl) stEl.textContent = `Logged #${d.fill_id} (${filled ? 'FILLED' : 'ABORTED'}, k=${Number(d.realized_k||0).toFixed(2)})`;
    setToast(`Fill #${d.fill_id} saved (${filled ? 'FILLED' : 'ABORTED'}, k=${Number(d.realized_k||0).toFixed(2)})`, filled ? 'good' : 'warn');
    await loadAll(false);
  } else setToast('Log fill error: ' + (d.error || ''), 'bad');
}

async function submitRealFill() {
  const body = {
    broker: document.getElementById('lf-broker').value,
    ticker: document.getElementById('lf-tk').value.trim().toUpperCase(),
    structure: document.getElementById('lf-struct').value.trim(),
    side: document.getElementById('lf-side').value,
    bid: parseFloat(document.getElementById('lf-bid').value),
    ask: parseFloat(document.getElementById('lf-ask').value),
    limit_posted: parseFloat(document.getElementById('lf-lim').value),
    fill_price: document.getElementById('lf-fill').value !== '' ? parseFloat(document.getElementById('lf-fill').value) : null,
    wait_seconds: document.getElementById('lf-wait').value !== '' ? parseInt(document.getElementById('lf-wait').value, 10) : null,
    filled: document.getElementById('lf-filled').checked,
    notes: document.getElementById('lf-notes').value.trim(),
    ...currentStagedThesisMeta(),
  };
  if (!body.ticker || isNaN(body.bid) || isNaN(body.ask) || isNaN(body.limit_posted)) {
    setToast('Fill in Ticker, Bid, Ask, and Limit price'); return;
  }
  const resp = await fetch('/desk/api/log-fill', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
  });
  const d = await resp.json();
  if (d.ok) {
    hideTicketModal();
    setToast(`Fill #${d.fill_id} saved (k=${Number(d.realized_k||0).toFixed(2)}) · ${d.o1_progress_line || ''}`, 'good');
    await loadAll(false);
  } else setToast('Log fill error: ' + (d.error || ''), 'bad');
}

// ── [8] OPTIONS HUB (Scanner + T-Shaped Chain Matrix + Flow & Vol Intel) ──
let OH_SCAN_ROWS = [];
let OH_CHAIN = null;
let OH_CHAIN_READ = null;
let OH_LEGS = [];
let OR_SESSION = null;
let OR_SELECTED_VEH = 'bull_put';
let OR_RESOLUTION = null;
let OR_STATS = null;

function showOptSub(sub) {
  document.getElementById('oh-pane-scan').style.display = sub === 'scan' ? 'block' : 'none';
  document.getElementById('oh-pane-chain').style.display = sub === 'chain' ? 'block' : 'none';
  document.getElementById('oh-pane-intel').style.display = sub === 'intel' ? 'block' : 'none';
  const rpPane = document.getElementById('oh-pane-replay');
  if (rpPane) rpPane.style.display = sub === 'replay' ? 'block' : 'none';
  document.getElementById('oh-btn-scan').classList.toggle('active', sub === 'scan');
  document.getElementById('oh-btn-chain').classList.toggle('active', sub === 'chain');
  document.getElementById('oh-btn-intel').classList.toggle('active', sub === 'intel');
  const rpBtn = document.getElementById('oh-btn-replay');
  if (rpBtn) rpBtn.classList.toggle('active', sub === 'replay');
  if (sub === 'chain' && !OH_CHAIN) loadWebChain(false);
  if (sub === 'intel' && !OH_INTEL_LOADED) loadOptionsIntel();
  if (sub === 'replay' && !OR_STATS) loadOptionsReplayStats();
}

function updateOptReplayK() {
  const k = parseFloat(document.getElementById('or-k')?.value || '0.25');
  const vEl = document.getElementById('or-k-v');
  if (vEl) vEl.textContent = k.toFixed(2);
  const bEl = document.getElementById('or-k-badge');
  if (bEl) {
    bEl.textContent = k <= 0.35 ? 'O1 ≤0.35' : 'OVER 0.35';
    bEl.className = 'pill ' + (k <= 0.35 ? 'good' : 'bad');
  }
}

function renderOptionsReplayStatsHtml(st) {
  if (!st || !(st.total_reps > 0)) {
    return '<p class="muted" style="font-size:12px">No options replay reps logged yet. Resolve your first blind chain to track win rate, RoR, and limit k discipline.</p>';
  }
  const r20 = st.rolling_20 || {}, r50 = st.rolling_50 || {};
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Total Reps</span><b>${st.total_reps}</b><small>${st.trade_reps || 0} trades · ${st.pass_reps || 0} pass</small></div>
    <div class="pf-kpi"><span>Total P&amp;L</span><b class="${Number(st.total_pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(st.total_pnl_usd)}</b><small>Win rate ${st.win_rate!=null?Math.round(st.win_rate*100)+'%':'—'}</small></div>
    <div class="pf-kpi"><span>Mean RoR / k</span><b>${st.mean_ror_pct!=null?(st.mean_ror_pct>=0?'+':'')+Number(st.mean_ror_pct).toFixed(1)+'%':'—'}</b><small>Mean k ${st.mean_k!=null?Number(st.mean_k).toFixed(2):'—'} · O1 pass ${st.o1_k_pass_rate!=null?Math.round(st.o1_k_pass_rate*100)+'%':'—'}</small></div>
    <div class="pf-kpi"><span>Rolling 20 / 50</span><b>${r20.mean_ror_pct!=null?(r20.mean_ror_pct>=0?'+':'')+Number(r20.mean_ror_pct).toFixed(1)+'%':'—'} / ${r50.mean_ror_pct!=null?(r50.mean_ror_pct>=0?'+':'')+Number(r50.mean_ror_pct).toFixed(1)+'%':'—'}</b><small>${r20.n||0}/20 · ${r50.n||0}/50</small></div>
  </div>`;
  const rows = (st.recent_reps || []).slice(0, 15).map(r => `<tr>
    <td>#${r.id}</td><td><b>${esc(r.ticker)}</b> <span class="muted">${esc(r.entry_date)}→${esc(r.followup_date)}</span></td>
    <td>${esc(r.vehicle)}</td><td class="num">${Number(r.limit_k||0).toFixed(2)}</td>
    <td class="num ${Number(r.spot_ret_pct||0)>=0?'good':'bad'}">${Number(r.spot_ret_pct||0)>=0?'+':''}${Number(r.spot_ret_pct||0).toFixed(1)}%</td>
    <td class="num ${Number(r.pnl_usd||0)>=0?'good':'bad'}"><b>${_fmtSignedUsd(r.pnl_usd)}</b></td>
    <td class="num">${r.ror_pct!=null?(r.ror_pct>=0?'+':'')+Number(r.ror_pct).toFixed(1)+'%':'—'}</td>
    <td class="muted">${esc(r.best_vehicle || '—')}</td></tr>`).join('');
  return `<div class="subcard"><h4>Options Replay Gym History</h4>${kpis}
    <div class="scroll"><table><thead><tr><th>#</th><th>Revealed Window</th><th>Vehicle</th><th class="num">k</th><th class="num">Spot Δ</th><th class="num">P&amp;L $</th><th class="num">RoR%</th><th>Best</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
}

function renderOptionsReplayHtml(sess, selVeh, res) {
  if (!sess) {
    return '<p class="muted">Click <b>New Blind Chain</b> to sample a masked archived chain snapshot with as-of GEX, IV Smile, Term Structure &amp; Chart Read.</p>';
  }
  const sf = sess.surface || {};
  const mchips = `<div class="mchips" style="margin-bottom:8px">
    <span class="mchip"><span>Masked</span><b>${esc(sess.alias)}</b></span>
    <span class="mchip"><span>Spot</span><b>$${sf.spot ?? '—'}</b></span>
    <span class="mchip"><span>DTE</span><b>${sf.dte ?? '—'}d</b></span>
    <span class="mchip"><span>ATM IV</span><b>${sf.atm_iv_pct!=null?sf.atm_iv_pct+'%':'—'}</b></span>
    <span class="mchip"><span>IV/RV</span><b>${sf.iv_vs_rv!=null?sf.iv_vs_rv+'x':'—'}</b></span>
    <span class="mchip"><span>25d Skew</span><b>${sf.skew_25d_vp!=null?sf.skew_25d_vp+'vp':'—'}</b></span>
    <span class="mchip ${sf.gex_regime==='PINNING'?'good':sf.gex_regime==='AMPLIFYING'?'bad':''}"><span>GEX</span><b>${sf.net_gex_m!=null?(sf.net_gex_m>=0?'+':'')+sf.net_gex_m+'M':'—'} (${esc(sf.gex_regime||'?')})</b></span>
    <span class="mchip good"><span>Call Wall</span><b>$${sf.call_wall ?? '—'}</b></span>
    <span class="mchip bad"><span>Put Wall</span><b>$${sf.put_wall ?? '—'}</b></span>
  </div>`;
  const surfCol = `<div class="c7">
    ${mchips}
    ${typeof renderGexSvg === 'function' ? renderGexSvg(sf) : ''}
    ${typeof renderIvSmileSvg === 'function' ? renderIvSmileSvg(sf) : ''}
    ${typeof renderChainTermSvg === 'function' ? renderChainTermSvg(sf.term_points) : ''}
    ${sess.chart_read ? renderChartReadCard(sess.chart_read, { compact: true, title: 'As-Of Chain Surface Read (Masked)', factorsOpen: false }) : ''}
  </div>`;

  let rightCol = '';
  if (res && res.reveal) {
    const rev = res.reveal, ch = res.chosen || {};
    const cmpRows = (res.comparison || []).map(c => `<tr class="${c.chosen?'active-row':''}">
      <td><b>${esc(c.label)}</b> ${c.chosen?'<span class="pill info">YOUR PICK</span>':''} ${c.key===res.best_vehicle?'<span class="pill good">BEST</span>':''}</td>
      <td>${c.tfsa_legal?'<span class="good">TFSA</span>':'<span class="warn">TAX</span>'}</td>
      <td class="num ${Number(c.pnl_usd||0)>=0?'good':'bad'}"><b>${c.available?_fmtSignedUsd(c.pnl_usd):'n/a'}</b></td>
      <td class="num muted">${c.available?_fmtSignedUsd(c.pnl_cross_usd):'n/a'}</td>
      <td class="num">${c.ror_pct!=null?(c.ror_pct>=0?'+':'')+Number(c.ror_pct).toFixed(1)+'%':'—'}</td></tr>`).join('');
    rightCol = `<div class="c5"><div class="subcard">
      <h4>Revealed · ${esc(rev.ticker)} (${esc(rev.entry_date)} → ${esc(rev.followup_date)})</h4>
      <p style="font-size:12px">Spot <b>$${rev.spot_entry} → $${rev.spot_followup}</b> (<span class="${rev.spot_ret_pct>=0?'good':'bad'}">${rev.spot_ret_pct>=0?'+':''}${rev.spot_ret_pct}%</span>) · Exp ${esc(rev.expiration)} (${rev.dte_entry}d → ${rev.dte_followup}d)${rev.atm_iv_entry!=null&&rev.atm_iv_followup!=null?` · ATM IV ${rev.atm_iv_entry}% → ${rev.atm_iv_followup}%`:''}</p>
      <div class="pf-kpis">
        <div class="pf-kpi"><span>Chosen P&amp;L (k=${Number(res.limit_k).toFixed(2)})</span><b class="${Number(ch.pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(ch.pnl_usd)}</b><small>Crossed ${_fmtSignedUsd(ch.pnl_cross_usd)} · Slip $${Math.round(ch.slip_usd||0)}</small></div>
        <div class="pf-kpi"><span>Return on Risk</span><b class="${Number(ch.ror_pct||0)>=0?'good':'bad'}">${ch.ror_pct!=null?(ch.ror_pct>=0?'+':'')+Number(ch.ror_pct).toFixed(1)+'%':'—'}</b><small>${res.within_o1_k?'✓ k ≤ 0.35 O1 pass':'⚠ k > 0.35 wide fill'}</small></div>
      </div>
      <div class="scroll"><table><thead><tr><th>Vehicle</th><th>Acct</th><th class="num">P&amp;L (k)</th><th class="num">Crossed</th><th class="num">RoR%</th></tr></thead><tbody>${cmpRows}</tbody></table></div>
      <div style="margin-top:10px"><button class="btn good-btn" onclick="startOptionsReplay()">Next Blind Chain →</button></div>
    </div></div>`;
  } else {
    const cards = (sess.vehicles || []).map(v => {
      const sel = v.key === selVeh;
      const dis = !v.available;
      return `<div class="subcard" style="margin-bottom:7px;cursor:${dis?'not-allowed':'pointer'};opacity:${dis?0.5:1};border-color:${sel?'var(--amber)':'var(--line)'}" onclick="${dis?'':`selectOptReplayVeh('${esc(v.key)}')`}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
          <b>${esc(v.label)}</b>
          <span>${v.tfsa_legal?'<span class="pill good">TFSA</span>':'<span class="pill warn">TAXABLE</span>'} ${sel?'<span class="pill info">SELECTED</span>':''}</span>
        </div>
        <div class="muted" style="font-size:11.5px;margin-top:3px">${esc(v.summary)}</div>
        ${v.available && v.key !== 'pass' ? `<div class="mono" style="font-size:11px;margin-top:3px">Bid/Ask $${v.bid}/${v.ask} · Mid $${v.mid} · Fric ${(Number(v.friction_pct||0)*100).toFixed(1)}% · Risk $${Math.round(v.max_risk_usd||0).toLocaleString()}</div>` : ''}
      </div>`;
    }).join('');
    rightCol = `<div class="c5"><div class="subcard">
      <h4>Choose Vehicle (${sess.hold_days || '?'}d archived follow-up)</h4>
      ${cards}
      <button class="btn good-btn" style="width:100%;margin-top:6px" onclick="resolveOptionsReplay()">Resolve vs Archived Follow-Up →</button>
    </div></div>`;
  }
  return `<div class="grid">${surfCol}${rightCol}</div>`;
}

function selectOptReplayVeh(key) {
  OR_SELECTED_VEH = key;
  const el = document.getElementById('or-body');
  if (el) el.innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, OR_RESOLUTION);
}

async function loadOptionsReplayStats() {
  try {
    const resp = await fetch('/desk/api/options/replay/stats');
    OR_STATS = await resp.json();
    const el = document.getElementById('or-stats');
    if (el) el.innerHTML = renderOptionsReplayStatsHtml(OR_STATS);
  } catch {}
}

async function startOptionsReplay() {
  setToast('Sampling masked historical chain…');
  try {
    const resp = await fetch('/desk/api/options/replay/new', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await resp.json();
    if (!d.ok || !d.session) { setToast('Replay error: ' + (d.error || 'failed'), 'bad'); return; }
    OR_SESSION = d.session;
    OR_RESOLUTION = null;
    const avail = (OR_SESSION.vehicles || []).find(v => v.available && v.key !== 'pass');
    OR_SELECTED_VEH = avail ? avail.key : 'pass';
    document.getElementById('or-body').innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, null);
    setToast(`Loaded blind ${OR_SESSION.alias} (${OR_SESSION.dte_entry} DTE)`);
  } catch (err) { setToast('Replay error: ' + err, 'bad'); }
}

async function resolveOptionsReplay() {
  if (!OR_SESSION) return;
  const k = parseFloat(document.getElementById('or-k')?.value || '0.25');
  try {
    const resp = await fetch('/desk/api/options/replay/resolve', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ session_id: OR_SESSION.session_id, vehicle: OR_SELECTED_VEH, limit_k: k }),
    });
    const d = await resp.json();
    if (!d.ok) { setToast('Resolve error: ' + (d.error || 'failed'), 'bad'); return; }
    OR_RESOLUTION = d;
    if (d.stats) OR_STATS = d.stats;
    document.getElementById('or-body').innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, OR_RESOLUTION);
    document.getElementById('or-stats').innerHTML = renderOptionsReplayStatsHtml(OR_STATS);
    setToast(`Revealed ${d.reveal?.ticker}: ${_fmtSignedUsd(d.chosen?.pnl_usd)}`, Number(d.chosen?.pnl_usd||0)>=0?'good':'warn');
  } catch (err) { setToast('Resolve error: ' + err, 'bad'); }
}

async function loadOptionsIntel() {
  setToast('Loading local Flow & Vol Intel…');
  try {
    const resp = await fetch('/desk/api/options/intel');
    const d = await resp.json();
    OH_INTEL_LOADED = true;
    document.getElementById('oh-intel-meta').textContent = `As of ${d.as_of || 'local cache'} · ${(d.vol_rows||[]).length} VRP · ${(d.uoa_rows||[]).length} UOA · ${(d.finra_rows||[]).length} FINRA`;
    document.querySelector('#oi-vol tbody').innerHTML = (d.vol_rows || []).slice(0, 15).map(v => `<tr class="clickable" onclick="openCard('${esc(v.symbol)}')">
      <td><b>${esc(v.symbol)}</b></td><td class="num">${v.iv_pct!=null?v.iv_pct+'%':'—'}</td>
      <td class="num">${v.rv_pct!=null?v.rv_pct+'%':'—'}</td>
      <td class="num ${(v.vrp_vp||0)>=0?'good':'bad'}">${v.vrp_vp!=null?(v.vrp_vp>=0?'+':'')+v.vrp_vp+'vp':'—'}</td>
      <td class="num">${v.iv_rv_ratio!=null?Number(v.iv_rv_ratio).toFixed(2)+'x':'—'}</td>
      <td class="num">${v.iv_chg_vp!=null?(v.iv_chg_vp>=0?'+':'')+v.iv_chg_vp+'vp':'—'}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">No archived VRP rows yet.</td></tr>';
    document.querySelector('#oi-uoa tbody').innerHTML = (d.uoa_rows || []).slice(0, 15).map(u => `<tr class="clickable" onclick="openCard('${esc(u.symbol||u.ticker)}')">
      <td><b>${esc(u.symbol||u.ticker||'')}</b></td><td class="num">${Number(u.total_volume||u.volume||0).toLocaleString()}</td>
      <td class="num">${Number(u.total_oi||u.open_interest||0).toLocaleString()}</td>
      <td class="num">${u.vol_oi_ratio!=null?Number(u.vol_oi_ratio).toFixed(2)+'x':'—'}</td>
      <td>${esc((u.flags||[]).join(', ') || u.signal || 'ACTIVE')}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Need >=2 archived sessions for day-over-day UOA.</td></tr>';
    document.querySelector('#oi-finra tbody').innerHTML = (d.finra_rows || []).slice(0, 15).map(f => `<tr class="clickable" onclick="openCard('${esc(f.symbol)}')">
      <td><b>${esc(f.symbol)}</b></td><td class="num">${(Number(f.short_ratio||0)*100).toFixed(1)}%</td>
      <td class="num">${f.avg_20d_ratio!=null?(Number(f.avg_20d_ratio)*100).toFixed(1)+'%':'—'}</td>
      <td class="num">${f.ratio_z!=null?Number(f.ratio_z).toFixed(2):'—'}</td>
      <td><span class="pill ${f.signal_label==='LOW_SHORT_VOL_ACCUM'?'good':'warn'}">${esc(f.signal_label||'')}</span></td></tr>`).join('') || '<tr><td colspan="5" class="muted">No FINRA Reg SHO cache yet.</td></tr>';
    document.querySelector('#oi-skew tbody').innerHTML = (d.skew_rows || []).slice(0, 15).map(x => `<tr class="clickable" onclick="openCard('${esc(x.ticker)}')">
      <td><b>${esc(x.ticker)}</b></td><td class="num">$${Number(x.spot||0).toFixed(2)}</td>
      <td class="num ${(x.cw_iv_spread_vp||0)>=0?'good':'bad'}">${x.cw_iv_spread_vp!=null?Number(x.cw_iv_spread_vp).toFixed(2)+'vp':'—'}</td>
      <td class="num ${(x.net_gex_m||0)>=0?'good':'bad'}">${x.net_gex_m!=null?Number(x.net_gex_m).toFixed(1):'—'}</td>
      <td>${esc(x.signal_label||'')}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">No Skew/GEX rows yet.</td></tr>';
    setToast('Options Intel loaded');
  } catch (err) {
    setToast('Options Intel error: ' + err);
  }
}

async function loadOptionsScan(live = false) {
  if (BUSY_OPS.optScan) { setToast('Options scan already running…'); return; }
  BUSY_OPS.optScan = true;
  const strat = document.getElementById('oh-strat').value || 'all';
  const customTk = (document.getElementById('oh-tickers')?.value || '').trim();
  const scope = customTk ? 'custom' : (document.getElementById('oh-scope')?.value || 'auto');
  setToast(live ? `Running live options scan (${scope})…` : `Scanning archived chains (${scope})…`);
  try {
    const url = `/desk/api/options/scan?strategy=${encodeURIComponent(strat)}&live=${live ? 1 : 0}&scope=${encodeURIComponent(scope)}&tickers=${encodeURIComponent(customTk)}`;
    const d = await apiFetch(url);
    OH_SCAN_ROWS = d.rows || [];
    document.getElementById('oh-scan-note').textContent = d.note || '';
    renderOptScanRows();
    setToast(`Options scan (${scope}): ${OH_SCAN_ROWS.length} candidates`);
  } catch (err) {
    setToast('Options scan error: ' + (err?.message || err));
  } finally {
    BUSY_OPS.optScan = false;
  }
}

function renderOptScanRows() {
  const q = (document.getElementById('oh-q').value || '').trim().toLowerCase();
  const toks = q ? q.split(/\\s+/) : [];
  const filtered = OH_SCAN_ROWS.filter(r => toks.every(t => {
    if (['bull_put','bear_call','long_call','long_put','iron_condor','calendar','short_put','covered_call'].includes(t)) return r.strategy_key === t;
    if (t === 'cc') return r.strategy_key === 'covered_call';
    if (t === 'tfsa') return !!r.tfsa_legal;
    if (t === 'taxable') return !r.tfsa_legal;
    if (t === 'clean') return !(r.risk_flags||[]).some(f => (f.startsWith('EARN_') && f !== 'EARN_UNKNOWN') || f === 'WIDE_SPREAD' || f === 'HIST_WEAK_EDGE' || f === 'DIV_ASSIGN_RISK');
    if (t.startsWith('fric<')) { const lim = parseFloat(t.slice(5)) / (t.includes('%') ? 100 : 1); return r.friction_pct <= lim; }
    if (t.startsWith('dte>=')) return r.dte >= parseInt(t.slice(5), 10);
    if (t.startsWith('risk<')) return r.max_risk_usd <= parseFloat(t.slice(5));
    return `${r.ticker} ${r.strategy} ${r.strikes_label} ${r.expiration} ${(r.risk_flags||[]).join(' ')}`.toLowerCase().includes(t);
  }));
  window._OH_VIEW_ROWS = filtered;
  document.querySelector('#oh-scan-tbl tbody').innerHTML = filtered.slice(0, 120).map((r, i) => {
    const fVal = Number(r.friction_pct || 0) * 100;
    const fCol = fVal <= 12 ? 'var(--good)' : fVal <= 22 ? 'var(--warn)' : 'var(--bad)';
    return `<tr class="clickable" onclick="inspectOptRow(${i})">
    <td><span class="pill ${r.evidence_badge==='PROMISING'?'good':r.evidence_badge==='CAUTION'?'bad':'warn'}">${esc(r.evidence_badge)}</span></td>
    <td><b>${esc(r.ticker)}</b></td><td>${esc(r.strategy)}</td><td>${esc((r.expiration||'').slice(5))} (${r.dte}d)</td>
    <td>${esc(r.strikes_label)}</td>
    <td class="num ${r.is_credit?'good':''}">${r.is_credit?'+':'-'}$${Number(r.mid_price||0).toFixed(2)}</td>
    <td class="num">$${Number(r.walk_away_limit||0).toFixed(2)}</td>
    <td class="num cbar ${fVal<=12?'good':fVal<=22?'warn':'bad'}" style="--p:${Math.min(100,Math.round(fVal*2.5))}%;--cbar-c:${fCol}">${fVal.toFixed(1)}%</td>
    <td class="num">$${Number(r.max_risk_usd||0).toLocaleString()}</td>
    <td class="${r.tfsa_legal?'good':'warn'}">${r.tfsa_legal?'OK':'TAX'}</td></tr>`;
  }).join('') || '<tr><td colspan="10" class="muted">No candidates matched.</td></tr>';
  if (filtered.length) inspectOptRow(0);
}

function renderHeatmapHTML(an) {
  const ps = an.grid_price_shocks || [], ivs = an.grid_iv_shocks || [], grid = an.grid_pnl || [];
  if (!grid.length) return '';
  const flat = grid.flat().map(Math.abs);
  const mx = Math.max(1, ...flat);
  let h = '<div class="scroll"><table class="no-sort"><thead><tr><th>IV\\Px</th>' + ps.map(p => `<th class="num">${p>=0?'+':''}${Math.round(p*100)}%</th>`).join('') + '</tr></thead><tbody>';
  ivs.forEach((iv, ri) => {
    h += `<tr><td class="muted">${iv>=0?'+':''}${Math.round(iv*100)}%</td>`;
    (grid[ri] || []).forEach(v => {
      const f = v / mx;
      const cls = f > 0.08 ? 'good' : (f < -0.08 ? 'bad' : 'muted');
      const bg = f > 0.08 ? `color-mix(in srgb,var(--good) ${Math.round(Math.min(28, f*28))}%,transparent)` : (f < -0.08 ? `color-mix(in srgb,var(--bad) ${Math.round(Math.min(28, -f*28))}%,transparent)` : 'transparent');
      h += `<td class="num ${cls}" style="background:${bg}">${v>=0?'+':''}${Math.round(v)}</td>`;
    });
    h += '</tr>';
  });
  return h + '</tbody></table></div>';
}

function stageOptScanRow(idx, focusFill = false) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  const mid = Number(r.mid_price || 0);
  const half = Math.max(0.02, mid * Number(r.friction_pct || 0.08) * 0.5);
  const legs = r.legs || [];
  const primary = legs.find(l => l.side === 'SELL') || legs[0] || null;
  const wing = legs.find(l => l !== primary) || null;
  const cr = LAST_SCAN_READ && LAST_SCAN_READ.ticker === r.ticker ? LAST_SCAN_READ.read : null;
  openStageTicket({
    asset_type: 'option',
    ticker: r.ticker,
    strategy: r.strategy,
    spot: Number(r.spot || 0),
    is_credit: !!r.is_credit,
    tfsa_legal: !!r.tfsa_legal,
    mid_price: mid,
    bid: Number(Math.max(0.01, mid - half).toFixed(2)),
    ask: Number((mid + half).toFixed(2)),
    max_risk_usd: Number(r.max_risk_usd || 0),
    expiration: (r.expiration || '').slice(0, 10),
    strike: primary ? primary.strike : null,
    long_strike: wing ? wing.strike : null,
    opt_type: primary ? primary.opt_type : 'put',
    entry_delta: r.short_delta ?? null,
    strikes_label: r.strikes_label || '',
    iv_pct: r.iv_pct ?? null,
    thesis_note: (document.getElementById('oh-scan-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('oh-scan-setup')?.value || '').trim(),
    chart_read_stance: cr ? (cr.stance || '') : '',
    chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'SURFACE') : '',
    chart_read_tone: cr ? (cr.stance_tone || 'info') : 'info',
  }, focusFill);
}

async function inspectOptRow(idx) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  const box = document.getElementById('oh-scan-insp');
  let heatHtml = '', ladHtml = '', greekHtml = '', readHtml = '';
  LAST_SCAN_READ = null;
  if (r.legs && r.legs.length) {
    try {
      const resp = await fetch('/desk/api/options/analyze', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ ticker: r.ticker, spot: r.spot, legs: r.legs, days_elapsed: 0, iv_shock_pct: 0 }),
      });
      const d = await resp.json();
      if (d.ok && d.analysis) {
        const an = d.analysis;
        greekHtml = `<p class="muted">Δ$ ${an.delta_dollars} · Θ/d $${an.theta_per_day_usd} · Vega $${an.vega_per_1pct_usd} · Mkt Δ-PoP ${Math.round(an.pop_mkt*100)}% · BE ${(an.breakevens||[]).map(b=>'$'+b).join(', ')}</p>`;
        heatHtml = `<h4 style="margin:8px 0 4px;color:var(--primary)">2D Price × IV Risk Surface ($)</h4>` + renderHeatmapHTML(an);
        ladHtml = `<pre class="mono-pre" style="margin-top:8px;font-size:11px">${esc(an.ladder.step1_label)}\\n${esc(an.ladder.step2_label)}\\n${esc(an.ladder.abort_label)}</pre>`;
        if (d.chart_read) {
          LAST_SCAN_READ = { ticker: r.ticker, read: d.chart_read };
          readHtml = renderChartReadCard(d.chart_read, { compact: true, title: 'Candidate Risk Surface Read', factorsOpen: false });
        }
      }
    } catch {}
  }
  const calHtml = r.cal_pop_note ? `<p class="good" style="font-size:12px">${esc(r.cal_pop_note)}</p>` : '';
  const crSt = LAST_SCAN_READ?.read?.stance ? `<span class="cr-stance tone-${String(LAST_SCAN_READ.read.stance_tone||'info').replace(/[^a-z]/g,'')}">${esc(LAST_SCAN_READ.read.stance)}</span>` : '<span class="muted">Chart Read auto-attaches</span>';
  const thesisLockHtml = `<div class="thesis-lock">
    <div class="thesis-lock-head"><span>Pre-Trade Thesis Lock (optional)</span><span class="thesis-lock-meta">${crSt}</span></div>
    <div class="thesis-lock-row">
      <input id="oh-scan-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis for Paper / Stage"/>
      <select id="oh-scan-setup" aria-label="Scanner setup tag"><option value="">Setup tag</option><option value="O1_BULL_PUT">O1 Bull Put</option><option value="VOL_VRP">Rich Vol / VRP</option><option value="COVERED_CALL">Covered Call</option><option value="DEBIT_VERTICAL">Debit Vertical</option><option value="DISCRETIONARY">Discretionary</option></select>
    </div>
  </div>`;
  box.innerHTML = `
    <div class="form-row" style="justify-content:space-between">
      <b>${esc(r.ticker)} ${esc(r.strategy)} ${esc(r.strikes_label)}</b>
      <span>
        <button class="btn good-btn" onclick="stageOptScanRow(${idx}, false)">Stage Ticket</button>
        <button class="btn" onclick="stageOptScanRow(${idx}, true)">Log Fill</button>
        <button class="btn" onclick="openWebChainFromScan('${esc(r.ticker)}','${esc((r.expiration||'').slice(0,10))}')">Chain</button>
        <button class="btn" onclick="paperLogWebScan(${idx})">Paper</button>
      </span>
    </div>
    <p class="muted">Spot $${r.spot} · Exp ${esc(r.expiration)} (${r.dte}d) · ${r.tfsa_legal?'<span class="good">TFSA OK</span>':'<span class="warn">TAXABLE ONLY</span>'} · Flags: ${esc((r.risk_flags||[]).join(', ')||'Clean')}</p>
    ${thesisLockHtml}${calHtml}${greekHtml}${heatHtml}${ladHtml}${readHtml}`;
}

function openWebChainFromScan(tk, exp) {
  document.getElementById('oh-ch-tk').value = tk;
  showOptSub('chain');
  loadWebChain(false, exp);
}

async function paperLogWebScan(idx) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  const legs = r.legs || [];
  const primary = legs.find(l => l.side === 'SELL') || legs[0] || { strike: r.spot, opt_type: 'put' };
  const wing = legs.find(l => l !== primary) || null;
  const cr = LAST_SCAN_READ && LAST_SCAN_READ.ticker === r.ticker ? LAST_SCAN_READ.read : null;
  const resp = await fetch('/desk/api/options/paper-log', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      ticker: r.ticker, strategy_name: r.strategy, expiration: (r.expiration||'').slice(0,10),
      strike: primary.strike, long_strike: wing ? wing.strike : null, opt_type: primary.opt_type,
      entry_price: r.mid_price, quantity: 1, max_loss_usd: r.max_risk_usd,
      entry_iv: r.iv_pct ? r.iv_pct/100 : null, entry_delta: r.short_delta,
      thesis_note: (document.getElementById('oh-scan-thesis')?.value || '').trim(),
      setup_tag: (document.getElementById('oh-scan-setup')?.value || '').trim(),
      chart_read_stance: cr ? (cr.stance || '') : '',
      chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'SURFACE') : '',
    }),
  });
  const d = await resp.json();
  setToast(d.ok ? `Paper-logged ${r.ticker} ${r.strategy} into paper_trades.db` : ('Paper log err: ' + (d.error||'')), d.ok ? 'good' : 'bad');
  if (d.ok) await loadAll(false);
}

async function loadWebChain(live = false, forceExp = null) {
  const tk = (document.getElementById('oh-ch-tk').value || 'SPY').trim().toUpperCase();
  const exp = forceExp != null ? forceExp : (document.getElementById('oh-ch-exp').value || '');
  const band = document.getElementById('oh-ch-band').value || '0.12';
  setToast(`Loading ${tk} ${live?'live':'archived'} chain…`);
  try {
    const url = `/desk/api/options/chain?ticker=${encodeURIComponent(tk)}&exp=${encodeURIComponent(exp)}&band=${band}&live=${live?1:0}`;
    const resp = await fetch(url);
    const d = await resp.json();
    if (!d.found) {
      document.getElementById('oh-ch-meta').textContent = d.error || 'Chain unavailable';
      document.querySelector('#oh-ch-tbl tbody').innerHTML = '<tr><td colspan="11" class="muted">No archived chain — click Live Yahoo.</td></tr>';
      return;
    }
    OH_CHAIN = d.chain;
    OH_CHAIN_READ = d.chart_read || null;
    OH_LEGS = [];
    const expSel = document.getElementById('oh-ch-exp');
    expSel.innerHTML = (OH_CHAIN.available_expirations || []).map(([e, dt]) =>
      `<option value="${esc(e)}" ${e === OH_CHAIN.expiration ? 'selected' : ''}>${esc(e)} (${dt}d)</option>`
    ).join('');
    document.getElementById('oh-ch-meta').textContent =
      `${OH_CHAIN.ticker} $${OH_CHAIN.spot} · ATM IV ${OH_CHAIN.atm_iv_pct ?? '—'}% · 1σ ±${OH_CHAIN.expected_move_pct ?? '—'}% · Net GEX $${OH_CHAIN.net_gex_m ?? '—'}M [${OH_CHAIN.source}]`;
    document.querySelector('#oh-ch-tbl tbody').innerHTML = (OH_CHAIN.rows || []).map((row, ri) => {
      const c = row.call, p = row.put;
      const tags = (row.tags || []).join('·');
      const isSpot = (row.tags || []).includes('SPOT');
      return `<tr style="${isSpot ? 'background:var(--panel);font-weight:700' : ''}">
        <td>${c ? `<span class="btn-pair"><button class="btn" onclick="stageWebLeg(${ri},'call','BUY')">+B</button><button class="btn" onclick="stageWebLeg(${ri},'call','SELL')">-S</button></span>` : ''}</td>
        <td class="num">${c ? c.open_interest.toLocaleString() : '—'}</td>
        <td class="num">${c && c.iv!=null ? Math.round(c.iv*100)+'%' : '—'}</td>
        <td class="num">${c && c.delta!=null ? c.delta.toFixed(2) : '—'}</td>
        <td class="num">${c ? c.bid.toFixed(2)+'/'+c.ask.toFixed(2) : '—'}</td>
        <td style="text-align:center;color:${isSpot?'var(--primary)':'var(--ink-strong)'}"><b>${row.strike}</b> ${tags ? `<span class="muted" style="font-size:10px">${esc(tags)}</span>` : ''}</td>
        <td class="num">${p ? p.bid.toFixed(2)+'/'+p.ask.toFixed(2) : '—'}</td>
        <td class="num">${p && p.delta!=null ? p.delta.toFixed(2) : '—'}</td>
        <td class="num">${p && p.iv!=null ? Math.round(p.iv*100)+'%' : '—'}</td>
        <td class="num">${p ? p.open_interest.toLocaleString() : '—'}</td>
        <td>${p ? `<span class="btn-pair"><button class="btn" onclick="stageWebLeg(${ri},'put','BUY')">+B</button><button class="btn" onclick="stageWebLeg(${ri},'put','SELL')">-S</button></span>` : ''}</td></tr>`;
    }).join('');
    renderWebChainDefaultInspector();
    setToast(`Loaded ${OH_CHAIN.ticker} (${(OH_CHAIN.rows||[]).length} strikes)`);
  } catch (err) {
    setToast('Chain error: ' + err);
  }
}

function gexTip(e, strike, val) {
  const col = val >= 0 ? 'var(--good)' : 'var(--bad)';
  const lbl = `${val >= 0 ? '+' : ''}$${Number(val).toFixed(1)}M`;
  hudTip(e, `<div class="ht-h"><span>Strike $${strike}</span><span style="color:${col}">${lbl}</span></div>` +
    `<div class="ht-r"><span>Dealer Gamma</span><b>${val >= 0 ? 'Stabilizing (+)' : 'Amplifying (-)'}</b></div>`);
}
function smileTip(e, strike, side, iv) {
  hudTip(e, `<div class="ht-h"><span>$${strike} ${esc(side)}</span><b>${Number(iv).toFixed(1)}% IV</b></div>`);
}
function termTip(e, dte, iv) {
  hudTip(e, `<div class="ht-h"><span>${dte} DTE</span><b>${Number(iv).toFixed(1)}% ATM IV</b></div>`);
}

function renderGexSvg(chain) {
  const gex = (chain.gex_by_strike || []).slice(0, 10).slice().sort((a, b) => Number(b.strike) - Number(a.strike));
  if (!gex.length) return '<div class="muted" style="font-size:11.5px">GEX profile unavailable for this chain.</div>';
  const W = 400, rowH = 18, pL = 52, pR = 54, pT = 14, pB = 10;
  const H = pT + pB + gex.length * rowH;
  const mx = Math.max(0.1, ...gex.map(g => Math.abs(Number(g.gex_m || 0))));
  const midX = pL + (W - pL - pR) / 2;
  const halfW = (W - pL - pR) / 2 - 4;
  const bars = gex.map((g, i) => {
    const val = Number(g.gex_m || 0);
    const y = pT + i * rowH;
    const bw = Math.max(2, (Math.abs(val) / mx) * halfW);
    const bx = val >= 0 ? midX : midX - bw;
    const col = val >= 0 ? 'var(--good)' : 'var(--bad)';
    const lbl = `${val >= 0 ? '+' : ''}$${val.toFixed(1)}M`;
    const isSpot = chain.spot && Math.abs(Number(g.strike) - Number(chain.spot)) <= Math.max(1, Number(chain.spot) * 0.005);
    return `<g onmousemove="gexTip(event,${Number(g.strike)},${val})" onmouseleave="hudTip(null)">
      <text x="${pL-6}" y="${y+12}" text-anchor="end" font-size="9.5" fill="${isSpot?'var(--amber)':'var(--ink)'}" font-weight="${isSpot?700:400}">$${g.strike}</text>
      <rect x="${bx.toFixed(1)}" y="${y+3}" width="${bw.toFixed(1)}" height="${rowH-6}" rx="2" fill="${col}" fill-opacity="0.82"/>
      <text x="${W-pR+4}" y="${y+12}" text-anchor="start" font-size="9" fill="${col}">${lbl}</text>
    </g>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${midX.toFixed(1)}" y1="${pT-2}" x2="${midX.toFixed(1)}" y2="${H-pB+2}" stroke="var(--line-strong)" stroke-dasharray="2,2"/>
    <text x="${midX-6}" y="9" text-anchor="end" font-size="8.5" fill="var(--bad)">-GEX (Put)</text>
    <text x="${midX+6}" y="9" text-anchor="start" font-size="8.5" fill="var(--good)">+GEX (Call)</text>
    ${bars}
  </svg>`;
}

function renderIvSmileSvg(chain) {
  const rows = chain.rows || [];
  const cPts = rows.filter(r => r.call && r.call.iv > 0.01 && r.call.iv < 3.0).map(r => [Number(r.strike), Number(r.call.iv) * 100]);
  const pPts = rows.filter(r => r.put && r.put.iv > 0.01 && r.put.iv < 3.0).map(r => [Number(r.strike), Number(r.put.iv) * 100]);
  const all = [...cPts, ...pPts];
  if (all.length < 3) return '';
  const W = 400, H = 124, pL = 38, pR = 14, pT = 16, pB = 22;
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.max(0, Math.min(...ys) * 0.90), yMax = Math.max(...ys) * 1.08 + 1;
  const sx = x => pL + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * (W - pL - pR);
  const sy = y => pT + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pT - pB);
  const poly = pts => pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
  const spotX = chain.spot >= xMin && chain.spot <= xMax ? sx(chain.spot) : null;
  return `<div class="svg-legend" style="margin-top:8px"><span style="color:var(--blue)"><i style="background:var(--blue)"></i>Call IV</span><span style="color:var(--amber)"><i style="background:var(--amber)"></i>Put IV</span><span class="muted" style="margin-left:auto">Strike Smile</span></div>
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${pL}" y1="${pT}" x2="${W-pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".6"/>
    ${spotX != null ? `<line x1="${spotX.toFixed(1)}" y1="${pT}" x2="${spotX.toFixed(1)}" y2="${H-pB}" stroke="var(--muted)" stroke-dasharray="3,3"/><text x="${spotX.toFixed(1)}" y="${pT-4}" text-anchor="middle" font-size="8.5" fill="var(--muted)">Spot $${chain.spot}</text>` : ''}
    ${cPts.length >= 2 ? `<polyline fill="none" stroke="var(--blue)" stroke-width="1.8" points="${poly(cPts)}"/>` : ''}
    ${pPts.length >= 2 ? `<polyline fill="none" stroke="var(--amber)" stroke-width="1.8" points="${poly(pPts)}"/>` : ''}
    ${cPts.map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2.8" fill="var(--blue)" onmousemove="smileTip(event,${x},'Call',${y.toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('')}
    ${pPts.map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2.8" fill="var(--amber)" onmousemove="smileTip(event,${x},'Put',${y.toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('')}
    <text x="${pL-5}" y="${pT+4}" text-anchor="end" font-size="9" fill="var(--muted)">${yMax.toFixed(0)}%</text>
    <text x="${pL-5}" y="${H-pB}" text-anchor="end" font-size="9" fill="var(--muted)">${yMin.toFixed(0)}%</text>
    <text x="${pL}" y="${H-5}" text-anchor="start" font-size="9" fill="var(--muted)">$${xMin}</text>
    <text x="${W-pR}" y="${H-5}" text-anchor="end" font-size="9" fill="var(--muted)">$${xMax}</text>
  </svg>`;
}

function renderChainTermSvg(termPts) {
  const pts = (termPts || []).filter(p => Array.isArray(p) && p.length >= 2 && Number(p[1]) > 0).map(p => [Number(p[0]), Number(p[1])]);
  if (pts.length < 2) return '';
  const W = 400, H = 92, pL = 38, pR = 16, pT = 14, pB = 20;
  const ys = pts.map(p => p[1]);
  const yMin = Math.max(0, Math.min(...ys) * 0.90), yMax = Math.max(...ys) * 1.08 + 1;
  const sx = i => pL + (i / Math.max(1, pts.length - 1)) * (W - pL - pR);
  const sy = y => pT + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pT - pB);
  const inv = pts[0][1] > pts[pts.length - 1][1] * 1.04;
  const col = inv ? 'var(--bad)' : 'var(--good)';
  const path = pts.map(([d, iv], i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ',' + sy(iv).toFixed(1)).join(' ');
  return `<div class="muted" style="font-size:11px;margin-top:6px">IV Term Structure (${inv ? 'Backwardation' : 'Contango'})</div>
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".5"/>
    <path d="${path}" fill="none" stroke="${col}" stroke-width="2"/>
    ${pts.map(([d, iv], i) => `<circle cx="${sx(i).toFixed(1)}" cy="${sy(iv).toFixed(1)}" r="3.2" fill="${col}" onmousemove="termTip(event,${d},${iv.toFixed(2)})" onmouseleave="hudTip(null)"/><text x="${sx(i).toFixed(1)}" y="${H-5}" text-anchor="middle" font-size="8.5" fill="var(--muted)">${d}d</text><text x="${sx(i).toFixed(1)}" y="${(sy(iv)-6).toFixed(1)}" text-anchor="middle" font-size="8.5" fill="var(--strong)">${iv.toFixed(0)}%</text>`).join('')}
  </svg>`;
}

function renderWebChainDefaultInspector() {
  if (!OH_CHAIN) return;
  const term = (OH_CHAIN.term_points || []).map(([d, iv]) => `${d}d: <b>${iv}%</b>`).join(' · ');
  document.getElementById('oh-ch-insp').innerHTML = `
    <b>${esc(OH_CHAIN.ticker)} Dealer GEX, IV Smile &amp; Term Structure</b>
    <div class="mchips" style="margin:6px 0 8px">
      <span class="mchip"><span>Flip</span><b>$${OH_CHAIN.gamma_flip ?? '—'}</b></span>
      <span class="mchip good"><span>Call Wall</span><b>$${OH_CHAIN.call_wall ?? '—'}</b></span>
      <span class="mchip bad"><span>Put Wall</span><b>$${OH_CHAIN.put_wall ?? '—'}</b></span>
    </div>
    ${renderGexSvg(OH_CHAIN)}
    ${renderIvSmileSvg(OH_CHAIN)}
    ${renderChainTermSvg(OH_CHAIN.term_points) || `<p style="font-size:11px;margin-top:6px">Term IV: ${term || '—'}</p>`}
    ${OH_CHAIN_READ ? renderChartReadCard(OH_CHAIN_READ, { compact: true, title: 'Chain Surface Read & Playbook', factorsOpen: false }) : ''}
    <p class="muted" style="margin-top:8px;font-size:11px">Click +B / -S on any strike row to stage 1–4 legs and simulate live T+Nd &amp; IV-shocked 2D Risk Surface.</p>`;
}

function clearWebLegs() { OH_LEGS = []; renderWebChainDefaultInspector(); setToast('Cleared staged legs'); }

function stageWebLeg(rowIdx, optType, side) {
  if (!OH_CHAIN || OH_LEGS.length >= 4) return;
  const row = OH_CHAIN.rows[rowIdx];
  const c = optType === 'call' ? row.call : row.put;
  if (!c) return;
  OH_LEGS.push({
    opt_type: optType, side, strike: c.strike, expiration: OH_CHAIN.expiration, dte: OH_CHAIN.dte,
    bid: c.bid, ask: c.ask, mid: c.mid, iv: c.iv || (OH_CHAIN.atm_iv_pct ? OH_CHAIN.atm_iv_pct/100 : 0.25),
    delta: c.delta || 0, theta: c.theta || 0, open_interest: c.open_interest || 0, volume: c.volume || 0, qty: 1,
  });
  analyzeWebLegs();
}

function stageWebChainLegs() {
  const an = window._OH_LAST_ANALYSIS;
  if (!an || !OH_CHAIN) return;
  const half = Math.max(0.02, Math.abs(Number(an.net_mid || 0) - Number(an.net_cross || an.net_mid || 0)));
  const primary = OH_LEGS.find(l => l.side === 'SELL') || OH_LEGS[0] || null;
  const wing = OH_LEGS.find(l => l !== primary) || null;
  const cr = window._OH_LAST_READ || OH_CHAIN_READ || null;
  openStageTicket({
    asset_type: 'option',
    ticker: OH_CHAIN.ticker,
    strategy: an.structure_name,
    spot: OH_CHAIN.spot,
    is_credit: !!an.is_credit,
    tfsa_legal: !!an.tfsa_legal,
    mid_price: Number(an.net_mid || 0),
    bid: Number(Math.max(0.01, Number(an.net_mid || 0) - half).toFixed(2)),
    ask: Number((Number(an.net_mid || 0) + half).toFixed(2)),
    max_risk_usd: Number(an.max_risk_usd || 0),
    expiration: (OH_CHAIN.expiration || '').slice(0, 10),
    strike: primary ? primary.strike : null,
    long_strike: wing ? wing.strike : null,
    opt_type: primary ? primary.opt_type : 'put',
    entry_delta: primary ? primary.delta : null,
    strikes_label: OH_LEGS.map(l => `${l.strike}${l.opt_type[0].toUpperCase()}`).join('/'),
    iv_pct: OH_CHAIN.atm_iv_pct ?? null,
    thesis_note: (document.getElementById('oh-ch-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('oh-ch-setup')?.value || '').trim(),
    chart_read_stance: cr ? (cr.stance || '') : '',
    chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'CHAIN') : '',
    chart_read_tone: cr ? (cr.stance_tone || 'info') : 'info',
  });
}

async function paperLogWebChainLegs() {
  const an = window._OH_LAST_ANALYSIS;
  if (!an || !OH_CHAIN || !OH_LEGS.length) return;
  const primary = OH_LEGS.find(l => l.side === 'SELL') || OH_LEGS[0];
  const wing = OH_LEGS.find(l => l !== primary) || null;
  const cr = window._OH_LAST_READ || OH_CHAIN_READ || null;
  const resp = await fetch('/desk/api/options/paper-log', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      ticker: OH_CHAIN.ticker, strategy_name: an.structure_name, expiration: (OH_CHAIN.expiration||'').slice(0,10),
      strike: primary.strike, long_strike: wing ? wing.strike : null, opt_type: primary.opt_type,
      entry_price: an.net_mid, quantity: 1, max_loss_usd: an.max_risk_usd,
      entry_iv: primary.iv || null, entry_delta: primary.delta || null,
      thesis_note: (document.getElementById('oh-ch-thesis')?.value || '').trim(),
      setup_tag: (document.getElementById('oh-ch-setup')?.value || '').trim(),
      chart_read_stance: cr ? (cr.stance || '') : '',
      chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'CHAIN') : '',
    }),
  });
  const d = await resp.json();
  setToast(d.ok ? `Paper-logged ${OH_CHAIN.ticker} ${an.structure_name}` : ('Paper log err: ' + (d.error||'')), d.ok ? 'good' : 'bad');
  if (d.ok) await loadAll(false);
}

async function analyzeWebLegs() {
  if (!OH_CHAIN || !OH_LEGS.length) { renderWebChainDefaultInspector(); return; }
  const days = parseInt(document.getElementById('oh-t-sl').value || '0', 10);
  const ivShk = parseFloat(document.getElementById('oh-iv-sl').value || '0');
  const prevThesis = document.getElementById('oh-ch-thesis')?.value || '';
  const prevSetup = document.getElementById('oh-ch-setup')?.value || '';
  const resp = await fetch('/desk/api/options/analyze', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ ticker: OH_CHAIN.ticker, spot: OH_CHAIN.spot, legs: OH_LEGS, days_elapsed: days, iv_shock_pct: ivShk }),
  });
  const d = await resp.json();
  if (!d.ok || !d.analysis) return;
  const an = d.analysis;
  window._OH_LAST_ANALYSIS = an;
  window._OH_LAST_READ = d.chart_read || OH_CHAIN_READ || null;
  const cr = window._OH_LAST_READ;
  const crSt = cr && cr.stance ? `<span class="cr-stance tone-${String(cr.stance_tone||'info').replace(/[^a-z]/g,'')}">${esc(cr.stance)}</span>` : '<span class="muted">Chart Read auto-attaches</span>';
  const legLines = OH_LEGS.map(l => `<span class="pill ${l.side==='BUY'?'good':'bad'}">${l.side} ${l.strike}${l.opt_type[0].toUpperCase()}</span>`).join(' ');
  const chThesisHtml = `<div class="thesis-lock">
    <div class="thesis-lock-head"><span>Pre-Trade Thesis Lock (optional)</span><span class="thesis-lock-meta">${crSt}</span></div>
    <div class="thesis-lock-row">
      <input id="oh-ch-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis for Stage / Paper Log" value="${esc(prevThesis)}"/>
      <select id="oh-ch-setup" aria-label="Chain setup tag"><option value="">Setup tag</option><option value="O1_BULL_PUT" ${prevSetup==='O1_BULL_PUT'?'selected':''}>O1 Bull Put</option><option value="VOL_VRP" ${prevSetup==='VOL_VRP'?'selected':''}>Rich Vol / VRP</option><option value="COVERED_CALL" ${prevSetup==='COVERED_CALL'?'selected':''}>Covered Call</option><option value="DEBIT_VERTICAL" ${prevSetup==='DEBIT_VERTICAL'?'selected':''}>Debit Vertical</option><option value="DISCRETIONARY" ${prevSetup==='DISCRETIONARY'?'selected':''}>Discretionary</option></select>
    </div>
  </div>`;
  document.getElementById('oh-ch-insp').innerHTML = `
    <div class="form-row" style="justify-content:space-between">
      <span><b>${esc(an.structure_name)}</b> ${an.tfsa_legal?'<span class="pill good">TFSA OK</span>':'<span class="pill warn">TAXABLE</span>'}</span>
      <span>
        <button class="btn good-btn" onclick="stageWebChainLegs()">Stage Ticket</button>
        <button class="btn" onclick="paperLogWebChainLegs()">Paper Log</button>
      </span>
    </div>
    <div style="margin:6px 0">${legLines}</div>
    <p class="muted" style="font-size:12px">Net ${an.is_credit?'Credit':'Debit'} <b>$${an.net_mid}</b> · Fric ${(an.friction_pct*100).toFixed(1)}% · Risk $${Number(an.max_risk_usd).toLocaleString()} · BE ${(an.breakevens||[]).map(b=>'$'+b).join(', ')||'—'}<br>
    Δ$ ${an.delta_dollars} · Θ/d $${an.theta_per_day_usd} · Vega $${an.vega_per_1pct_usd} · Mkt Δ-PoP ${Math.round(an.pop_mkt*100)}%</p>
    ${chThesisHtml}
    ${renderHeatmapHTML(an)}
    <pre class="mono-pre" style="margin-top:6px;font-size:11px">${esc(an.ladder.step1_label)}\\n${esc(an.ladder.abort_label)}</pre>
    ${d.chart_read ? renderChartReadCard(d.chart_read, { compact: true, title: '2D Risk Surface & Greek Read', factorsOpen: false }) : ''}`;
}
// ── [9] BROAD MARKET DISCOVERY (11 Evidence Lenses + 800+ Stock/ETF Screener) ──
let DISCOVER_DATA = null;
let BROAD_PRESET = 'all';
let ACTIVE_LENS = 'ALL';

function showDiscSub(sub) {
  document.getElementById('disc-pane-screen').style.display = sub === 'screen' ? 'block' : 'none';
  document.getElementById('disc-pane-lenses').style.display = sub === 'lenses' ? 'block' : 'none';
  document.getElementById('disc-btn-screen').classList.toggle('active', sub === 'screen');
  document.getElementById('disc-btn-lenses').classList.toggle('active', sub === 'lenses');
}

async function loadDiscover(force = false) {
  if (DISCOVER_DATA && !force) { renderBroadScreener(); renderDiscoverLenses(); return; }
  if (BUSY_OPS.discover) { setToast('Discovery scan already running…'); return; }
  BUSY_OPS.discover = true;
  setToast('Scanning all tracked equities & 11 discovery lenses…');
  try {
    DISCOVER_DATA = await apiFetch('/desk/api/discover');
    const u = DISCOVER_DATA.universe_stats || {};
    const hotPreview = (u.hotlist_tickers || []).slice(0, 12).join(', ');
    document.getElementById('d-uni-banner').innerHTML =
      `<b>OHLCV Coverage:</b> ${u.ohlcv_count || 0} / ${u.expanded_target_count || 800} tickers` +
      ` · <b>Archived Options:</b> ${u.archived_chains_count || 0} (Broad list: ${u.broad_options_count || 190})` +
      ` · <b>OCC Universe:</b> ${(u.occ_symbols_count || 0).toLocaleString()} syms` +
      ` · <b>Dynamic Flow Hotlist (${u.hotlist_count || 0}):</b> <span class="warn">${esc(hotPreview || 'click UPD ALPHA')}</span>`;
    renderBroadScreener();
    renderDiscoverLenses();
    setToast(`Discovery ready: ${DISCOVER_DATA.screener_count || 0} liquid tickers screened`);
  } catch (err) {
    setToast('Discovery error: ' + (err?.message || err));
  } finally {
    BUSY_OPS.discover = false;
  }
}

function setBroadPreset(preset) {
  BROAD_PRESET = preset;
  ['all','favor_leaders','pullbacks','hot_flow','near_high','oversold','options','etfs'].forEach(p => {
    const el = document.getElementById('dsp-' + p);
    if (el) el.classList.toggle('active', p === preset);
  });
  renderBroadScreener();
}

function renderBroadScreener() {
  const rows = DISCOVER_DATA?.screener_rows || [];
  const q = (document.getElementById('ds-q')?.value || '').trim().toLowerCase();
  const sec = (document.getElementById('ds-sec')?.value || '').trim().toUpperCase();
  const filtered = rows.filter(r => {
    const tags = r.tags || [];
    if (sec && r.sector_etf !== sec) return false;
    if (BROAD_PRESET === 'favor_leaders' && !(tags.includes('FAVOR_SEC') && (r.mom_12_1_pct || 0) > 10 && !(r.flags || []).includes('BELOW_200D'))) return false;
    if (BROAD_PRESET === 'pullbacks' && !(tags.includes('PULLBACK') || tags.includes('NEAR_PULLBACK'))) return false;
    if (BROAD_PRESET === 'hot_flow' && !tags.includes('HOT_FLOW')) return false;
    if (BROAD_PRESET === 'near_high' && !tags.includes('NEAR_52W_HIGH')) return false;
    if (BROAD_PRESET === 'oversold' && !(r.rsi_2 != null && r.rsi_2 <= 15)) return false;
    if (BROAD_PRESET === 'options' && !r.in_chain_archive) return false;
    if (BROAD_PRESET === 'etfs' && r.asset_class !== 'etf') return false;
    if (q) {
      const hay = `${r.ticker} ${r.sector_etf} ${r.sector_posture} ${tags.join(' ')} ${(r.flags||[]).join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  window._BROAD_VIEW = filtered;
  const cnt = document.getElementById('ds-count');
  if (cnt) cnt.textContent = `${filtered.length} / ${rows.length} shown`;
  document.querySelector('#ds-tbl tbody').innerHTML = filtered.slice(0, 150).map((r, i) => {
    const tagPills = (r.tags || []).slice(0, 4).map(t => `<span class="pill ${t==='PULLBACK'||t==='FAVOR_SEC'||t==='LEADER'?'good':t==='HOT_FLOW'?'info':'warn'}">${esc(t)}</span>`).join(' ');
    const flagPills = (r.flags || []).slice(0, 2).map(f => `<span class="pill bad">${esc(f)}</span>`).join(' ');
    return `<tr class="clickable" onclick="openCard('${esc(r.ticker)}')">
      <td><b>${esc(r.ticker)}</b></td>
      <td class="${r.sector_posture==='FAVOR'?'good':r.sector_posture==='AVOID'?'bad':'muted'}">${esc(r.sector_etf)}</td>
      <td class="num">$${Number(r.spot||0).toFixed(2)}</td>
      <td class="num ${(r.chg_1d_pct||0)>=0?'good':'bad'}">${r.chg_1d_pct>=0?'+':''}${Number(r.chg_1d_pct||0).toFixed(1)}%</td>
      <td class="num ${(r.chg_5d_pct||0)>=0?'good':'bad'}">${r.chg_5d_pct>=0?'+':''}${Number(r.chg_5d_pct||0).toFixed(1)}%</td>
      <td class="num cbar ${(r.mom_12_1_pct||0)>=0?'good':'bad'}" style="--p:${Math.min(100,Math.round(Math.abs(Number(r.mom_12_1_pct||0))*1.4))}%;--cbar-c:${(r.mom_12_1_pct||0)>=0?'var(--good)':'var(--bad)'}">${r.mom_12_1_pct!=null?(r.mom_12_1_pct>=0?'+':'')+r.mom_12_1_pct+'%':'—'}</td>
      <td class="num ${(r.dist_sma200_pct||0)>=0?'good':'bad'}">${r.dist_sma200_pct!=null?(r.dist_sma200_pct>=0?'+':'')+r.dist_sma200_pct+'%':'—'}</td>
      <td class="num">${r.dist_52w_high_pct!=null?r.dist_52w_high_pct+'%':'—'}</td>
      <td class="num ${(r.rsi_2!=null && r.rsi_2<=15)?'good':''}">${r.rsi_2!=null?r.rsi_2:'—'}</td>
      <td class="num">${r.rv20_pct!=null?r.rv20_pct+'%':'—'}</td>
      <td class="num">${r.dv20_m!=null?Math.round(r.dv20_m).toLocaleString():'—'}</td>
      <td>${tagPills} ${flagPills}</td>
      <td>
        <button class="btn good-btn" onclick="event.stopPropagation();stageBroadStock(${i})">Stage</button>
        <button class="btn" onclick="event.stopPropagation();openWebChainFromScan('${esc(r.ticker)}','');showTab('options')">Opt</button>
      </td></tr>`;
  }).join('') || '<tr><td colspan="13" class="muted">No tickers matched current filter.</td></tr>';
}

function stageBroadStock(idx) {
  const r = (window._BROAD_VIEW || [])[idx];
  if (!r) return;
  const px = Number(r.spot || 0);
  openStageTicket({
    asset_type: 'stock',
    ticker: r.ticker,
    strategy: (r.tags || []).includes('PULLBACK') ? 'Uptrend Pullback (Shares)' : 'TFSA Shares',
    spot: px,
    price: px,
    stop_price: px > 0 ? Number((px * 0.93).toFixed(2)) : null,
    tfsa_legal: true,
  });
}

function selectDiscLens(id) {
  ACTIVE_LENS = id;
  renderDiscoverLenses();
}

function renderDiscoverLenses() {
  const lenses = DISCOVER_DATA?.lenses || [];
  const pillBox = document.getElementById('dl-pills');
  if (pillBox) {
    pillBox.innerHTML = `<button class="btn ${ACTIVE_LENS==='ALL'?'active':''}" onclick="selectDiscLens('ALL')">All (${lenses.length})</button>` +
      lenses.map(lr => {
        const l = lr.lens || {};
        const n = (lr.rows || []).length;
        return `<button class="btn ${ACTIVE_LENS===l.id?'active':''}" onclick="selectDiscLens('${esc(l.id)}')">${esc(l.title.split('(')[0].trim())} (${n})</button>`;
      }).join('');
  }
  const shown = ACTIVE_LENS === 'ALL' ? lenses : lenses.filter(lr => (lr.lens || {}).id === ACTIVE_LENS);
  document.getElementById('dl-body').innerHTML = shown.map(lr => {
    const l = lr.lens || {};
    const rows = lr.rows || [];
    const cls = ['PROVEN','PROMISING'].includes(l.label) ? 'good' : (l.label === 'AVOID' ? 'bad' : 'warn');
    const bodyHtml = rows.length
      ? `<div class="scroll"><table><thead><tr><th>Ticker</th><th>Sec</th><th>Why</th><th>Flags</th><th>Action</th></tr></thead><tbody>` +
        rows.slice(0, 15).map(r => `<tr class="clickable" onclick="openCard('${esc(r.ticker)}')">
          <td><b>${esc(r.ticker)}</b></td><td class="muted">${esc(r.sector_etf || '—')}</td>
          <td>${esc(r.why || '')}</td>
          <td class="warn">${esc((r.flags || []).join(', ') || '—')}</td>
          <td><button class="btn" onclick="event.stopPropagation();document.getElementById('sb-tk').value='${esc(r.ticker)}';showTab('sandbox');runSandbox()">WB</button></td></tr>`).join('') + '</tbody></table></div>'
      : `<div class="muted">${esc(lr.note || '0 matches on current snapshot.')}</div>`;
    return `<div class="card c6">
      <h3><span>${esc(l.title)}</span> <span class="pill ${cls}">${esc(l.label)}</span></h3>
      <div class="muted" style="font-size:11px;margin-bottom:6px">${esc(l.evidence || '')}</div>
      ${bodyHtml}
    </div>`;
  }).join('');
}

loadAll(false);
</script>
</body>
</html>
""".replace("/*SHARED_CSS*/", SHARED_CSS).replace(
    "/*THEME_JS*/", theme_js("desk-bloomberg-theme", fn_name="cycleTheme", btn_id="b-theme")
).replace("/*UI_KIT_JS*/", UI_KIT_JS)
