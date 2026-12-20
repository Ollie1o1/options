"""JSON builders and actions behind the /desk endpoints (`build_desk_*`, `run_desk_*`).

Moved verbatim from `src/web_terminal.py`, which still re-exports every name.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
from typing import Any, Callable, Dict, List, Optional, Tuple


_OVERVIEW_TTL_S = 60.0
_overview_lock = threading.Lock()
_overview_inflight: Optional[threading.Event] = None
_overview_cache_ts: float = 0.0
_overview_cache_data: Optional[Dict[str, Any]] = None


def invalidate_desk_overview_cache() -> None:
    """Drop the in-memory `/desk/api/overview` cache after any price/alpha/profile mutation."""
    global _overview_cache_ts, _overview_cache_data
    with _overview_lock:
        _overview_cache_ts = 0.0
        _overview_cache_data = None


def build_freshness_banner(
    *,
    ohlcv_last: Optional[str] = None,
    chain_last: Optional[str] = None,
    now_utc: Optional[dt.datetime] = None,
) -> Dict[str, Any]:
    """Build an unmistakable 3-tier freshness verdict: FRESH / RECOMMENDED / STALE.

    Compares local OHLCV & chain archive dates against the latest completed NYSE session so
    weekends and market holidays never falsely tell the user to refresh.
    """
    from src.breakout.refresh import completed_session
    from src.data_quality import is_trading_day

    now = now_utc or dt.datetime.now(dt.timezone.utc)
    expected = completed_session(now) or now.date().isoformat()

    def _sessions_behind(actual: Optional[str]) -> Optional[int]:
        if not actual or len(str(actual)) < 10:
            return None
        try:
            a_d = dt.date.fromisoformat(str(actual)[:10])
            e_d = dt.date.fromisoformat(expected[:10])
        except ValueError:
            return None
        if a_d >= e_d:
            return 0
        gap = 0
        cur = a_d + dt.timedelta(days=1)
        while cur <= e_d and gap < 30:
            if is_trading_day(cur):
                gap += 1
            cur += dt.timedelta(days=1)
        return gap

    eq_gap = _sessions_behind(ohlcv_last)
    ch_gap = _sessions_behind(chain_last)
    prices_need = eq_gap is None or eq_gap >= 1
    alpha_need = ch_gap is None or ch_gap >= 2

    # Check live crypto snapshot freshness (non-blocking read of in-memory singleton)
    crypto_status = "warming"
    crypto_refreshing = False
    crypto_age_sec: Optional[int] = None
    try:
        from src.crypto_desk.web import get_app as _get_crypto_app

        capp = _get_crypto_app()
        crypto_refreshing = bool(getattr(capp, "_refreshing", False))
        snap = getattr(capp.desk, "last", None)
        if snap is not None:
            crypto_age_sec = max(0, int(capp.desk.clock() - snap.asof_ms / 1000.0))
            crypto_status = "fresh" if crypto_age_sec <= 300 else "stale"
        elif crypto_refreshing:
            crypto_status = "refreshing"
        else:
            crypto_status = "empty"
    except Exception:
        pass

    reasons: List[str] = []
    if eq_gap is None:
        reasons.append("OHLCV cache empty — click Upd Prices")
    elif eq_gap >= 1:
        reasons.append(f"Prices {eq_gap} session(s) behind {expected} (last {ohlcv_last}) — click Upd Prices")
    if ch_gap is None:
        reasons.append("Option chains empty — click Upd Alpha")
    elif ch_gap >= 2:
        reasons.append(f"Chains {ch_gap} sessions behind {expected} (last {chain_last}) — click Upd Alpha")

    max_gap = max((g for g in (eq_gap, ch_gap) if g is not None), default=99)
    if eq_gap is None or max_gap >= 4:
        level = "STALE"
        badge = "OUT OF DATE — Update Needed"
    elif prices_need or alpha_need:
        level = "RECOMMENDED"
        badge = "UPDATE RECOMMENDED"
    else:
        level = "FRESH"
        badge = "UP TO DATE — No Refresh Needed"

    detail = (
        f"Aligned with latest NYSE session ({expected}). No need to click Upd Prices or Upd Alpha."
        if level == "FRESH"
        else " · ".join(reasons)
    )
    return {
        "level": level,
        "badge": badge,
        "detail": detail,
        "expected_session": expected,
        "ohlcv_last": ohlcv_last,
        "ohlcv_sessions_behind": eq_gap,
        "chain_last": chain_last,
        "chain_sessions_behind": ch_gap,
        "prices_need_update": prices_need,
        "alpha_need_update": alpha_need,
        "crypto_status": crypto_status,
        "crypto_refreshing": crypto_refreshing,
        "crypto_age_sec": crypto_age_sec,
    }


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
    """Assemble full local cockpit JSON payload for `/desk` (100% offline-safe).

    Uses a 60s single-flight in-memory cache for default calls (`provider is None, refresh=False`)
    so concurrent startup warmers and browser tab switches share one build and return in <5ms.
    """
    global _overview_inflight, _overview_cache_ts, _overview_cache_data

    if provider is not None:
        return _build_desk_overview_uncached(refresh=refresh, provider=provider)

    while True:
        with _overview_lock:
            now_m = time.monotonic()
            if (
                not refresh
                and _overview_cache_data is not None
                and (now_m - _overview_cache_ts) < _OVERVIEW_TTL_S
            ):
                return dict(_overview_cache_data)
            wait_ev = _overview_inflight
            if wait_ev is None:
                my_ev = threading.Event()
                _overview_inflight = my_ev
                break
        wait_ev.wait(timeout=30.0)

    try:
        data = _build_desk_overview_uncached(refresh=refresh, provider=None)
        with _overview_lock:
            _overview_cache_data = data
            _overview_cache_ts = time.monotonic()
        return dict(data)
    finally:
        with _overview_lock:
            ev = _overview_inflight
            _overview_inflight = None
            if ev is not None:
                ev.set()


def _build_desk_overview_uncached(
    *,
    refresh: bool = False,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    """Uncached parallel builder for `/desk/api/overview`."""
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

    def _safe_call(fn: Callable[[], Any], default: Any) -> Any:
        try:
            return fn()
        except Exception:
            return default

    def _build_hub_block() -> Tuple[List[Dict[str, Any]], Dict[str, float], Dict[str, Any], List[float]]:
        from src.topdown.best_action import build_best_action

        hub = prov.get_hub(refresh=refresh)
        sb = hub.board.to_dict().get("rows", [])
        sl = {
            sym: float(cs[-1])
            for sym, (_ds, cs, _vs) in (hub.ohlcv or {}).items()
            if len(cs) > 0
        }
        sp: List[float] = []
        if "SPY" in (hub.ohlcv or {}):
            _sds, scs, _svs = hub.ohlcv["SPY"]
            sp = [round(float(x), 2) for x in scs[-30:] if math.isfinite(float(x)) and float(x) > 0.0]
        ba = build_best_action(hub, chain_db=prov.chain_db, live_options=False).to_dict()
        return sb, sl, ba, sp

    def _build_heat_attr() -> Tuple[Dict[str, Any], Dict[str, Any]]:
        from src.structure.staging import build_pnl_attribution, compute_portfolio_heat

        return (
            compute_portfolio_heat(own_picks_db=prov.own_picks_db, paper_db=prov.paper_db, ohlcv_db=prov.ohlcv_db),
            build_pnl_attribution(own_picks_db=prov.own_picks_db, paper_db=prov.paper_db),
        )

    def _build_macro() -> Tuple[str, Dict[str, Any]]:
        mac_snap = load_macro_plumbing()
        return format_macro_text(mac_snap, rich=False), mac_snap.to_dict()

    def _build_capture_health() -> Dict[str, Any]:
        from src.capture_health import capture_health as _ch

        return _ch(days=5, chain_db=prov.chain_db, equity_db=prov.ohlcv_db)

    def _build_sleeve_guard() -> Dict[str, Any]:
        from src.outlook.sleeve_guard import evaluate_local

        return evaluate_local(ohlcv_db=prov.ohlcv_db)

    def _build_universe_stats() -> Dict[str, Any]:
        from src.topdown.broad_screener import get_universe_coverage_stats

        return get_universe_coverage_stats(ohlcv_db=prov.ohlcv_db, chain_db=prov.chain_db)

    def _build_cross_regime() -> Dict[str, Any]:
        from src.regime_router import build_cross_asset_regime

        return build_cross_asset_regime(ohlcv_db=prov.ohlcv_db)

    def _build_finra() -> List[Dict[str, Any]]:
        from src.finra_flow import scan_finra_flow_signals

        return [f.to_dict() for f in scan_finra_flow_signals(limit=15)]

    def _build_ghost() -> Dict[str, Any]:
        race = prov.get_ghost_race()
        return race.to_dict() if race is not None else {}

    # Run independent local SQLite/analysis sections concurrently (cuts cold wall-clock ~3-4x)
    with ThreadPoolExecutor(max_workers=6) as pool:
        f_hub = pool.submit(_safe_call, _build_hub_block, ([], {}, {}, []))
        f_cap = pool.submit(_safe_call, _build_capture_health, {})
        f_health = pool.submit(_safe_call, prov.get_health, {})
        f_heat = pool.submit(_safe_call, _build_heat_attr, ({}, {}))
        f_finra = pool.submit(_safe_call, _build_finra, [])
        f_skew = pool.submit(_safe_call, lambda: [s.to_dict() for s in scan_option_signals_for_shares(chain_db=prov.chain_db)[:20]], [])
        f_macro = pool.submit(_safe_call, _build_macro, ("", {}))
        f_edgar = pool.submit(_safe_call, lambda: [e.to_dict() for e in load_cached_edgar_events(limit=30)], [])
        f_occ = pool.submit(_safe_call, lambda: [u.to_dict() for u in scan_occ_uoa(limit=15)], [])
        f_cal = pool.submit(_safe_call, lambda: [c.to_dict() for c in scan_etf_calendar_spreads(chain_db=prov.chain_db)[:12]], [])
        f_ghost = pool.submit(_safe_call, _build_ghost, {})
        f_book = pool.submit(_safe_call, prov.get_book, {})
        f_guard = pool.submit(_safe_call, _build_sleeve_guard, {"state": "UNAVAILABLE", "as_of": None, "sessions": 0, "rules": "docs/CORE_SLEEVE_STOP_RULES.md"})
        f_uni = pool.submit(_safe_call, _build_universe_stats, {})
        f_xreg = pool.submit(_safe_call, _build_cross_regime, {})
        f_pb = pool.submit(_safe_call, lambda: [asdict(p) for p in prov.get_playbooks()], [])
        f_ritual = pool.submit(_safe_call, lambda: build_morning_ritual(provider=prov, refresh=False), {})

        sector_board, spot_lookup, best_action_data, spy_spark = f_hub.result()
        capture_health_data = f_cap.result()
        health_info = f_health.result()
        portfolio_heat, attribution = f_heat.result()
        finra_flow = f_finra.result()
        skew_signals = f_skew.result()
        macro_text, macro_plumbing_data = f_macro.result()
        edgar_events = f_edgar.result()
        occ_uoa = f_occ.result()
        calendar_spreads = f_cal.result()
        ghost_race = f_ghost.result()
        book = f_book.result()
        sleeve_guard = f_guard.result()
        universe_stats = f_uni.result()
        cross_asset_regime = f_xreg.result()
        playbooks = f_pb.result()
        morning_ritual = f_ritual.result()

    exec_window: Dict[str, Any] = {}
    try:
        from src.radar.live_options import options_execution_window_guidance

        exec_window = options_execution_window_guidance()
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
            ws_usd_account=prof.ws_usd_account,
            ws_usd_monthly_fee_usd=prof.ws_usd_monthly_fee_usd,
            account_type=prof.account_type,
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

    rrg_read: Optional[Dict[str, Any]] = None
    ghost_race_read: Optional[Dict[str, Any]] = None
    try:
        from src.options_chart_read import build_ghost_race_read, build_rrg_read

        rrg_read = build_rrg_read(sector_board, regime_posture=snap.regime_posture)
        ghost_race_read = build_ghost_race_read(
            ghost_race, heat=portfolio_heat, sleeve_guard=sleeve_guard, profile=prof,
        )
    except Exception:
        pass

    # Options forensics (100 reconstructed closed-trade paths, ~180 KB) is lazy-loaded
    # via `/desk/api/options-forensics` when the user opens Tab 4 (Book) so `/overview` stays fast.
    options_forensics: Dict[str, Any] = {"lazy": True}

    profit_loop: Dict[str, Any] = {}
    try:
        from src.profit_loop import build_profit_loop

        profit_loop = build_profit_loop(rebalance=rebalance, sleeve_guard=sleeve_guard)
    except Exception:
        pass

    chain_last = None
    try:
        pipes = health_info.get("pipes") or {}
        chain_last = (pipes.get("chains") or {}).get("as_of")
    except Exception:
        chain_last = None
    freshness_banner = build_freshness_banner(
        ohlcv_last=health_info.get("ohlcv_last") or snap.ohlcv_as_of,
        chain_last=chain_last,
    )

    return _clean_json(
        {
            "snapshot": snap.to_dict(),
            "profit_loop": profit_loop,
            "freshness_banner": freshness_banner,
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
    invalidate_desk_overview_cache()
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
