"""Freshness banner, 60s single-flight overview cache, and bidirectional surface warming for `/desk`, `/crypto`, `/decide`."""
from __future__ import annotations

import datetime as dt
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

_OVERVIEW_TTL_S = 60.0
_overview_lock = threading.Lock()
_overview_inflight: Optional[threading.Event] = None
_overview_cache_ts: float = 0.0
_overview_cache_data: Optional[Dict[str, Any]] = None
_overview_changes = 0                  # counts saves, so a page built before one is not kept after it
_CROSS_WARMED: set[str] = set()


def invalidate_desk_overview_cache() -> None:
    """Drop the in-memory `/desk/api/overview` cache after anything the page shows was changed."""
    global _overview_cache_ts, _overview_cache_data, _overview_changes
    with _overview_lock:
        _overview_changes += 1
        _overview_cache_ts = 0.0
        _overview_cache_data = None


def cached_overview_call(
    builder: Callable[[], Dict[str, Any]],
    *,
    refresh: bool = False,
) -> Dict[str, Any]:
    """Single-flight 60s TTL cache wrapper for default `build_desk_overview` calls."""
    global _overview_inflight, _overview_cache_ts, _overview_cache_data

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
                changes = _overview_changes
                break
        wait_ev.wait(timeout=30.0)

    try:
        data = builder()
        with _overview_lock:
            if changes == _overview_changes:
                _overview_cache_data = data
                _overview_cache_ts = time.monotonic()
        return dict(data)
    finally:
        with _overview_lock:
            ev = _overview_inflight
            _overview_inflight = None
            if ev is not None:
                ev.set()


def build_freshness_banner(
    *,
    ohlcv_last: Optional[str] = None,
    chain_last: Optional[str] = None,
    now_utc: Optional[dt.datetime] = None,
    ohlcv_db: Optional[str] = None,
    coverage: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build an unmistakable 3-tier freshness verdict: FRESH / RECOMMENDED / STALE.

    Compares local OHLCV & chain archive dates against the latest completed NYSE session so
    weekends and market holidays never falsely tell the user to refresh. `ohlcv_last` is SPY's date; with `ohlcv_db`
    (or a ready `coverage` from `src.price_coverage`) the verdict also covers every other ticker, the core sleeve's and
    held ones first. `/desk` and `/decide` both take their badge from here, so they cannot disagree.
    """
    from src.breakout.refresh import completed_session
    from src.data_quality import is_trading_day
    from src.price_coverage import BEHIND_SHARE_WARN, coverage_notes, price_coverage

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
    if coverage is None and ohlcv_db:
        coverage = price_coverage(expected[:10], ohlcv_db=ohlcv_db)
    cov = coverage or {}
    lead_behind = bool(cov.get("priority_behind"))
    many_behind = float(cov.get("behind_share") or 0.0) > BEHIND_SHARE_WARN
    skipped_day = bool(cov.get("missing_sessions"))
    prices_need = eq_gap is None or eq_gap >= 1 or lead_behind or many_behind or skipped_day
    alpha_need = ch_gap is None or ch_gap >= 2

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
        reasons.append("OHLCV cache empty — click Update prices")
    elif eq_gap >= 1:
        reasons.append(f"Prices {eq_gap} session(s) behind {expected} (last {ohlcv_last}) — click Update prices")
    elif lead_behind or many_behind:
        reasons.append(f"SPY has the {expected} close, but " + "; ".join(coverage_notes(cov)[: 1 + lead_behind]) + " — click Update prices")
    if skipped_day:
        reasons.append(coverage_notes({"missing_sessions": cov["missing_sessions"], "holes": cov.get("holes")})[0] + " — click Update prices")
    if ch_gap is None:
        reasons.append("Option chains empty — click Update options data")
    elif ch_gap >= 2:
        reasons.append(f"Chains {ch_gap} sessions behind {expected} (last {chain_last}) — click Update options data")

    max_gap = max((g for g in (eq_gap, ch_gap) if g is not None), default=99)
    if eq_gap is None or max_gap >= 4:
        level = "STALE"
        badge = "OUT OF DATE — Update Needed"
    elif prices_need or alpha_need:
        level = "RECOMMENDED"
        badge = "SOME PRICES ARE OLD" if (not eq_gap and not alpha_need) else "UPDATE RECOMMENDED"
    else:
        level = "FRESH"
        badge = "PRICES AND OPTION QUOTES UP TO DATE"

    detail = (
        f"Aligned with latest NYSE session ({expected}). No need to click Update prices or Update options data."
        if level == "FRESH"
        else " · ".join(reasons) + "."
    )
    if level == "FRESH" and cov.get("behind"):
        detail += f" {cov['behind']} of {cov['tickers']} tickers are still waiting for that close; none is in the core sleeve or held."
    return {
        "level": level,
        "badge": badge,
        "detail": detail,
        "expected_session": expected,
        "ohlcv_last": ohlcv_last,
        "ohlcv_sessions_behind": eq_gap,
        "chain_last": chain_last,
        "chain_sessions_behind": ch_gap,
        "coverage": cov or None,
        "prices_need_update": prices_need,
        "alpha_need_update": alpha_need,
        "crypto_status": crypto_status,
        "crypto_refreshing": crypto_refreshing,
        "crypto_age_sec": crypto_age_sec,
    }


def _warm_steps() -> List[Tuple[str, Callable[[], Any]]]:
    """What is built ahead of need, in the order a person meets it: the front page, the desks behind it, the slow reads."""
    from src import web_terminal
    from src.crypto_desk import web as crypto_web
    from src.decision_hub import web as decide_web
    from src.now_desk import web as now_web

    front = now_web.get_app()

    def decide() -> None:
        hub = decide_web.get_app().hub
        hub.freshness()
        hub.finder(asset_filter="all")

    return [
        ("front page: stocks", front._stocks),
        ("front page: data", front.data),
        ("front page: positions", front.positions),
        ("front page: to do", front.attention),
        ("crypto scan", lambda: crypto_web.get_app().start_refresh(force=False)),
        ("stocks today", lambda: web_terminal.build_desk_overview()),
        ("ideas and checks", decide),
        ("options intel", lambda: web_terminal.build_desk_options_intel()),
        ("liquidation map", crypto_web.warm_levels_map),
    ]


def warm_all_surfaces(*, run_async: Optional[Callable[[Callable[[], None]], None]] = None) -> None:
    """Build every desk's first screen in the background, one at a time and never while a page is waiting.

    They used to start together, and because all of them share one process the front page took six seconds to fill."""
    from src.web_pace import ensure_loaded, run_quietly, wait_first_request

    def work() -> None:
        ensure_loaded()
        steps = _warm_steps()
        run_quietly([s for s in steps if s[0].startswith("front page")])
        wait_first_request()
        run_quietly([s for s in steps if not s[0].startswith("front page")])

    (run_async or (lambda fn: threading.Thread(target=fn, daemon=True, name="web-warm").start()))(work)


def ensure_cross_surface_warm(*, origin: str = "desk") -> None:
    """When a user visits one cockpit surface, ensure the other surfaces are warming in the background."""
    from src.web_terminal import warm_desk_caches

    if origin in _CROSS_WARMED:
        return
    _CROSS_WARMED.add(origin)

    if origin != "crypto":
        def _kick_crypto() -> None:
            try:
                from src.crypto_desk.web import get_app, warm_levels_map

                app = get_app()
                if app.desk.last is None:
                    app.start_refresh(force=False)
                warm_levels_map()
            except Exception:  # noqa: BLE001
                pass

        threading.Thread(target=_kick_crypto, daemon=True, name="cross-warm-crypto").start()

    if origin != "desk":
        warm_desk_caches()
