"""Zero-reload Bloomberg Terminal × Amber CRT local Web Cockpit (`src/web_terminal.py`).

Served via `opt web` (automatically uses FastAPI/uvicorn if installed, or built-in stdlib
`ThreadingHTTPServer` with ZERO extra dependencies) and also mounted on `src/api.py` at `/desk`.
100% self-contained HTML + CSS + Vanilla JS + crisp inline SVG charts (zero external CDN
dependencies, works fully offline, live ETF spreads, live price & alpha refresh, interactive
Payoff + SVI Sandbox, Wealthsimple CSV drag-and-drop, CRA TFSA safety & 10s Post-Mortem tags).

Facade: the code lives in `src/web_desk/` (`builders.py`, `server.py`, `ui/`). Every name callers and tests used
from here is re-exported, so `from src.web_terminal import ...` keeps working unchanged.
"""
from __future__ import annotations

from typing import Any, Optional

from src.web_desk.builders import (
    _clean_json,
    _get_options_replay_gym,
    build_desk_card,
    build_desk_discover,
    build_desk_option_costs,
    build_desk_execution_coach,
    build_desk_express,
    build_desk_live_options,
    build_desk_mission_control,
    build_desk_options_chain,
    build_desk_options_forensics,
    build_desk_options_intel,
    build_desk_options_replay_stats,
    build_desk_options_scan,
    build_desk_overview,
    build_desk_pending_markouts,
    build_desk_unified_portfolio,
    run_desk_alpha_refresh,
    run_desk_apply_rebalance,
    run_desk_close_option,
    run_desk_close_pick,
    run_desk_core_holdings,
    run_desk_fill_markout,
    run_desk_import_ws_csv,
    run_desk_live_quotes,
    run_desk_log_fill,
    run_desk_log_pick,
    run_desk_options_analyze,
    run_desk_options_replay_new,
    run_desk_options_replay_resolve,
    run_desk_paper_log_option,
    run_desk_price_update,
    run_desk_stage_ticket,
    run_desk_update_profile,
)
from src.web_desk.price_history import _rolling_sma, desk_price_history
from src.web_desk.sides import build_desk_sides
from src.web_desk.freshness import (
    build_freshness_banner,
    ensure_cross_surface_warm,
    invalidate_desk_overview_cache,
    warm_all_surfaces,
)
from src.web_desk.server import _FAVICON_SVG, build_reports_index_html, serve_web_terminal
from src.web_desk.ui import TERMINAL_HTML, build_terminal_html


# Kept here, not in builders: it looks the two builders up on this module, so code (and tests) that replace
# `src.web_terminal.build_desk_overview` / `build_desk_options_intel` still change what the warm start runs.
def warm_desk_caches(*, run_async: Optional[Any] = None) -> None:
    """At server launch, build the desk's file-backed caches off the launching thread.

    Builds the overview once (which fills the shared Discover hub, skew scan and exit-quote check) and the
    Options-hub intel bundle in parallel, so the first page load reuses them instead of building them while
    the user waits. A request that arrives mid-build waits for that build rather than repeating it. Reads
    local files only; any failure is ignored, because each request builds what it needs anyway.
    """
    import threading

    def _safe(fn: Any) -> None:
        try:
            fn()
        except Exception:  # noqa: BLE001 - a warm start is optional; the server must come up regardless
            pass

    if run_async is not None:
        def work() -> None:
            for build in (build_desk_overview, build_desk_options_intel):
                _safe(build)
        run_async(work)
        return

    for name, build in (
        ("desk-warm-overview", build_desk_overview),
        ("desk-warm-intel", build_desk_options_intel),
    ):
        threading.Thread(target=_safe, args=(build,), daemon=True, name=name).start()


__all__ = [
    "TERMINAL_HTML",
    "build_desk_card",
    "build_desk_sides",
    "build_desk_discover",
    "build_desk_option_costs",
    "build_desk_execution_coach",
    "build_desk_express",
    "build_desk_live_options",
    "build_desk_mission_control",
    "build_desk_options_chain",
    "build_desk_options_forensics",
    "build_desk_options_intel",
    "build_desk_options_replay_stats",
    "build_desk_options_scan",
    "build_desk_overview",
    "build_desk_pending_markouts",
    "build_desk_unified_portfolio",
    "build_reports_index_html",
    "build_terminal_html",
    "desk_price_history",
    "run_desk_alpha_refresh",
    "run_desk_apply_rebalance",
    "run_desk_close_option",
    "run_desk_close_pick",
    "run_desk_core_holdings",
    "run_desk_fill_markout",
    "run_desk_import_ws_csv",
    "run_desk_live_quotes",
    "run_desk_log_fill",
    "run_desk_log_pick",
    "run_desk_options_analyze",
    "run_desk_options_replay_new",
    "run_desk_options_replay_resolve",
    "run_desk_paper_log_option",
    "run_desk_price_update",
    "run_desk_stage_ticket",
    "run_desk_update_profile",
    "serve_web_terminal",
    "warm_desk_caches",
]
