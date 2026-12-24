"""
FastAPI server exposing the options screener as a local HTTP API.

Start with:
    uvicorn src.api:app --host 127.0.0.1 --port 8000
"""

import os
import sys
import math
import time
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List, Optional
from concurrent.futures import ThreadPoolExecutor

# ── Resolve project root so load_config("config.json") finds the file ──────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import Body, FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

# ── Internal imports (after chdir so relative paths resolve) ───────────────
from .paths import load_project_env
from .options_screener import run_scan, load_config, setup_logging
from .data_fetching import get_market_context, get_vix_level, determine_vix_regime

load_project_env()

logger = logging.getLogger("api")
app = FastAPI(title="Options Screener API", version="1.0.0")
_executor = ThreadPoolExecutor(max_workers=6)

# ── Market context TTL cache (60s) ─────────────────────────────────────────
_market_cache: Dict[str, Any] = {}
_market_cache_ts: float = 0.0
_MARKET_TTL = 60.0


# ── Serialization helpers ──────────────────────────────────────────────────

def _clean_value(v: Any) -> Any:
    """Recursively convert numpy scalars, NaN/inf, and Timestamps to JSON-safe types."""
    # Lazy import numpy to avoid hard dep at module load
    try:
        import numpy as np
        import pandas as pd
        if isinstance(v, (np.integer,)):
            return int(v)
        if isinstance(v, (np.floating,)):
            fv = float(v)
            if math.isnan(fv) or math.isinf(fv):
                return None
            return fv
        if isinstance(v, np.ndarray):
            return [_clean_value(x) for x in v.tolist()]
        if isinstance(v, pd.Timestamp):
            return v.isoformat()
    except ImportError:
        pass
    if isinstance(v, float):
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    if isinstance(v, dict):
        return {k: _clean_value(vv) for k, vv in v.items()}
    if isinstance(v, list):
        return [_clean_value(x) for x in v]
    return v


def _serialize_picks(picks_df, n: int = 10) -> List[Dict]:
    """Return top-N picks as a list of clean dicts, sorted by quality_score desc."""
    if picks_df is None or picks_df.empty:
        return []

    df = picks_df.copy()

    # Ensure dte column exists
    if "dte" not in df.columns:
        if "T_years" in df.columns:
            df["dte"] = (df["T_years"] * 365).round(0).astype(int)
        else:
            df["dte"] = None

    # Sort and take top N
    if "quality_score" in df.columns:
        df = df.sort_values("quality_score", ascending=False)
    df = df.head(n)

    wanted = [
        "symbol", "type", "strike", "expiration", "dte",
        "premium", "prob_profit", "quality_score", "delta",
        "ev_per_contract", "premium_bucket",
        "quote_source", "quote_as_of", "quote_age_min", "quote_freshness",
        "iv_solved", "iv_residual_pct", "iv_verified",
    ]
    cols = [c for c in wanted if c in df.columns]

    rows = []
    for _, row in df[cols].iterrows():
        rows.append({c: _clean_value(row[c]) for c in cols})
    return rows


def _build_market_response(trend: str, regime: str, macro_risk: bool, tnx_change: float) -> Dict:
    vix = None
    vix_regime = None
    try:
        vix = get_vix_level()
        vix_regime = determine_vix_regime(vix)
    except Exception:
        pass

    return _clean_value({
        "market_trend": trend,
        "volatility_regime": regime,
        "macro_risk_active": macro_risk,
        "tnx_change_pct": tnx_change,
        "vix_level": vix,
        "vix_regime": vix_regime,
    })


def _default_scan_args(config: Dict) -> Dict:
    filters = config.get("filters", {})
    return dict(
        mode="Standard scan",
        budget=config.get("default_budget", 750),
        max_expiries=config.get("max_expirations", 4),
        min_dte=filters.get("min_days_to_expiration", 7),
        max_dte=filters.get("max_days_to_expiration", 45),
        trader_profile="neutral",
        verbose=False,
        compact=True,
    )


# ── Endpoints ──────────────────────────────────────────────────────────────

@app.get("/market")
async def market_endpoint():
    """Return current market context: VIX level/regime, trend, macro risk."""
    global _market_cache, _market_cache_ts
    now = time.monotonic()
    if now - _market_cache_ts < _MARKET_TTL and _market_cache:
        return JSONResponse(_market_cache)

    import asyncio
    loop = asyncio.get_event_loop()
    trend, regime, macro_risk, tnx_change = await loop.run_in_executor(
        _executor, get_market_context
    )
    result = _build_market_response(trend, regime, macro_risk, tnx_change)
    _market_cache = result
    _market_cache_ts = now
    return JSONResponse(result)


@app.get("/top")
async def top_endpoint(n: int = Query(default=10, ge=1, le=50)):
    """Return top N picks from the liquid_large_cap watchlist."""
    import asyncio

    config = load_config("config.json")
    tickers = config.get("watchlists", {}).get("liquid_large_cap", [])
    if not tickers:
        raise HTTPException(status_code=500, detail="liquid_large_cap watchlist is empty")

    args = _default_scan_args(config)
    scan_logger = setup_logging()

    loop = asyncio.get_event_loop()
    trend, regime, macro_risk, tnx_change = await loop.run_in_executor(
        _executor, get_market_context
    )

    def _run():
        return run_scan(
            tickers=tickers,
            logger=scan_logger,
            market_trend=trend,
            volatility_regime=regime,
            macro_risk_active=macro_risk,
            tnx_change_pct=tnx_change,
            **args,
        )

    result = await loop.run_in_executor(_executor, _run)
    picks = _serialize_picks(result.picks, n=n)
    return JSONResponse({
        "watchlist": "liquid_large_cap",
        "count": len(picks),
        "picks": picks,
    })


@app.get("/scan/{symbol}")
async def scan_symbol(symbol: str):
    """Scan a single ticker and return its top picks."""
    import asyncio

    symbol = symbol.upper().strip()
    config = load_config("config.json")
    args = _default_scan_args(config)
    scan_logger = setup_logging()

    loop = asyncio.get_event_loop()
    trend, regime, macro_risk, tnx_change = await loop.run_in_executor(
        _executor, get_market_context
    )

    def _run():
        return run_scan(
            tickers=[symbol],
            logger=scan_logger,
            market_trend=trend,
            volatility_regime=regime,
            macro_risk_active=macro_risk,
            tnx_change_pct=tnx_change,
            **args,
        )

    try:
        result = await loop.run_in_executor(_executor, _run)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    picks = _serialize_picks(result.picks, n=10)
    return JSONResponse({
        "symbol": symbol,
        "count": len(picks),
        "picks": picks,
        "market_context": _clean_value({
            k: v for k, v in result.market_context.items()
            if k != "sector_ctx"
        }),
    })


@app.get("/watchlist/{name}")
async def scan_watchlist(name: str, n: int = Query(default=10, ge=1, le=50)):
    """Scan any named watchlist from config.json."""
    import asyncio

    config = load_config("config.json")
    watchlists = config.get("watchlists", {})
    if name not in watchlists:
        raise HTTPException(
            status_code=404,
            detail=f"Watchlist '{name}' not found. Available: {list(watchlists.keys())}",
        )

    tickers = watchlists[name]
    args = _default_scan_args(config)
    scan_logger = setup_logging()

    loop = asyncio.get_event_loop()
    trend, regime, macro_risk, tnx_change = await loop.run_in_executor(
        _executor, get_market_context
    )

    def _run():
        return run_scan(
            tickers=tickers,
            logger=scan_logger,
            market_trend=trend,
            volatility_regime=regime,
            macro_risk_active=macro_risk,
            tnx_change_pct=tnx_change,
            **args,
        )

    try:
        result = await loop.run_in_executor(_executor, _run)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    picks = _serialize_picks(result.picks, n=n)
    return JSONResponse({
        "watchlist": name,
        "tickers_scanned": len(tickers),
        "count": len(picks),
        "picks": picks,
    })


@app.get("/health")
async def health():
    return {"status": "ok"}


# ── Bloomberg × Amber CRT Local Web Cockpit (`/desk`) ──────────────────────

def _build_desk_overview(
    *,
    refresh: bool = False,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    from .web_terminal import build_desk_overview

    return build_desk_overview(refresh=refresh, provider=provider)


def _build_desk_card(
    ticker: str,
    *,
    provider: Optional[Any] = None,
) -> Dict[str, Any]:
    from .web_terminal import build_desk_card

    return build_desk_card(ticker, provider=provider)


@app.get("/", response_class=HTMLResponse)
@app.get("/desk", response_class=HTMLResponse)
async def desk_terminal_page():
    """Serve the zero-reload Bloomberg × Amber CRT local Web Cockpit."""
    from .web_terminal import TERMINAL_HTML, ensure_cross_surface_warm

    ensure_cross_surface_warm(origin="desk")
    return HTMLResponse(content=TERMINAL_HTML)


@app.get("/favicon.ico")
async def desk_favicon():
    from .web_terminal import _FAVICON_SVG

    return Response(content=_FAVICON_SVG, media_type="image/svg+xml", headers={"Cache-Control": "public, max-age=86400"})


@app.get("/desk/api/overview")
async def desk_api_overview(refresh: int = Query(default=0, ge=0, le=1)):
    import asyncio

    loop = asyncio.get_event_loop()
    payload = await loop.run_in_executor(_executor, lambda: _build_desk_overview(refresh=bool(refresh)))
    return JSONResponse(payload)


@app.get("/desk/api/card/{ticker}")
async def desk_api_card(ticker: str):
    import asyncio

    loop = asyncio.get_event_loop()
    try:
        payload = await loop.run_in_executor(_executor, lambda: _build_desk_card(ticker))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(payload)


@app.get("/desk/api/live-options")
async def desk_api_live_options(side: str = Query(default="bull_put")):
    import asyncio
    from .web_terminal import build_desk_live_options

    loop = asyncio.get_event_loop()
    try:
        payload = await loop.run_in_executor(_executor, lambda: build_desk_live_options(side=side))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(payload)


@app.get("/desk/api/quotes")
async def desk_api_quotes(tickers: str = Query(default="SPY,QQQ")):
    import asyncio
    from .web_terminal import run_desk_live_quotes

    syms = [x.strip().upper() for x in tickers.split(",") if x.strip()]
    loop = asyncio.get_event_loop()
    payload = await loop.run_in_executor(_executor, lambda: run_desk_live_quotes(syms))
    return JSONResponse(payload)


@app.get("/desk/api/express")
async def desk_api_express(
    ticker: str = Query(default="SPY"),
    dir: str = Query(default="BULLISH"),
    target: float = Query(default=8.0),
    days: int = Query(default=30),
    risk: float = Query(default=500.0),
    account: str = Query(default="tfsa"),
    owns: int = Query(default=0),
    live: int = Query(default=1),
):
    import asyncio
    from .web_terminal import build_desk_express

    loop = asyncio.get_event_loop()
    try:
        payload = await loop.run_in_executor(
            _executor,
            lambda: build_desk_express(
                ticker=ticker,
                direction=dir,
                target_pct=target,
                days=days,
                risk_usd=risk,
                account_type=account,
                owns_100=bool(owns),
                allow_live=bool(live),
            ),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(payload)


@app.post("/desk/api/update-prices")
async def desk_api_update_prices(body: Dict[str, Any] = Body(default={})):
    import asyncio
    from .web_terminal import run_desk_price_update

    expand = bool((body or {}).get("expand", False))
    loop = asyncio.get_event_loop()
    try:
        payload = await loop.run_in_executor(_executor, lambda: run_desk_price_update(expand=expand))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(payload)


@app.post("/desk/api/alpha/refresh")
async def desk_api_alpha_refresh(body: Dict[str, Any] = Body(default={})):
    import asyncio
    from .web_terminal import run_desk_alpha_refresh

    limit = int((body or {}).get("chain_limit", 60))
    include_hotlist = bool((body or {}).get("include_hotlist", True))
    loop = asyncio.get_event_loop()
    try:
        payload = await loop.run_in_executor(
            _executor,
            lambda: run_desk_alpha_refresh(chain_limit=limit, include_hotlist=include_hotlist),
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))
    return JSONResponse(payload)


@app.post("/desk/api/log-pick")
async def desk_api_log_pick(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_log_pick

    try:
        return JSONResponse(run_desk_log_pick(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/close-pick")
async def desk_api_close_pick(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_close_pick

    try:
        return JSONResponse(run_desk_close_pick(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/import-ws-csv")
async def desk_api_import_ws_csv(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_import_ws_csv

    try:
        return JSONResponse(run_desk_import_ws_csv(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/profile")
async def desk_api_profile(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_update_profile

    try:
        return JSONResponse(run_desk_update_profile(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/rebalance-apply")
async def desk_api_rebalance_apply():
    from .web_terminal import run_desk_apply_rebalance

    try:
        return JSONResponse(run_desk_apply_rebalance())
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/desk/api/options/scan")
async def desk_api_options_scan(
    strategy: str = Query(default="all"),
    q: str = Query(default=""),
    live: int = Query(default=0, ge=0, le=1),
    scope: str = Query(default="auto"),
    tickers: str = Query(default=""),
):
    import asyncio
    from .web_terminal import build_desk_options_scan

    try:
        data = await asyncio.to_thread(
            build_desk_options_scan,
            strategy=strategy,
            query=q,
            live=bool(live),
            scope=scope,
            tickers=tickers,
        )
        return JSONResponse(data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/desk/api/options/costs")
async def desk_api_option_costs(days: int = Query(default=2, ge=1, le=3), budget: str = Query(default="fit")):
    import asyncio
    from .web_terminal import build_desk_option_costs

    try:
        return JSONResponse(await asyncio.to_thread(build_desk_option_costs, days=days, budget=budget))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/desk/api/discover")
async def desk_api_discover():
    import asyncio
    from .web_terminal import build_desk_discover

    try:
        return JSONResponse(await asyncio.to_thread(build_desk_discover))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.get("/desk/api/options/chain")
async def desk_api_options_chain(
    ticker: str = Query(default="SPY"),
    exp: str = Query(default=""),
    band: float = Query(default=0.12),
    live: int = Query(default=0, ge=0, le=1),
):
    import asyncio
    from .web_terminal import build_desk_options_chain

    try:
        data = await asyncio.to_thread(
            build_desk_options_chain,
            ticker=ticker,
            expiration=exp or None,
            band_pct=band,
            live=bool(live),
        )
        return JSONResponse(data)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/desk/api/options/analyze")
async def desk_api_options_analyze(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_options_analyze

    try:
        return JSONResponse(run_desk_options_analyze(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/options/paper-log")
async def desk_api_options_paper_log(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_paper_log_option

    try:
        return JSONResponse(run_desk_paper_log_option(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/desk/api/options/intel")
async def desk_api_options_intel():
    import asyncio
    from .web_terminal import build_desk_options_intel

    try:
        return JSONResponse(await asyncio.to_thread(build_desk_options_intel))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/desk/api/stage-ticket")
async def desk_api_stage_ticket(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_stage_ticket

    try:
        return JSONResponse(run_desk_stage_ticket(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/log-fill")
async def desk_api_log_fill(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_log_fill

    try:
        return JSONResponse(run_desk_log_fill(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/desk/api/pending-markouts")
async def desk_api_pending_markouts():
    import asyncio
    from .web_terminal import build_desk_pending_markouts

    try:
        return JSONResponse(await asyncio.to_thread(build_desk_pending_markouts))
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/desk/api/fill-markout")
async def desk_api_fill_markout(body: Dict[str, Any] = Body(...)):
    import asyncio
    from .web_terminal import run_desk_fill_markout

    try:
        return JSONResponse(await asyncio.to_thread(run_desk_fill_markout, body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/core-holdings")
async def desk_api_core_holdings(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_core_holdings

    try:
        return JSONResponse(run_desk_core_holdings(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/desk/api/close-option")
async def desk_api_close_option(body: Dict[str, Any] = Body(...)):
    from .web_terminal import run_desk_close_option

    try:
        return JSONResponse(run_desk_close_option(body))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.get("/desk/reports", response_class=HTMLResponse)
async def desk_reports_hub():
    from .web_terminal import build_reports_index_html

    return HTMLResponse(content=build_reports_index_html())


# ── Vendored browser libraries (src/vendor, pinned and versioned) ─────────

@app.get("/static/vendor/{name}")
async def static_vendor(name: str):
    """Serve a pinned third-party browser file (src/web_vendor.py); 404 for anything else."""
    from .web_vendor import vendor_asset

    got = vendor_asset("/static/vendor/" + name)
    if got is None:
        raise HTTPException(status_code=404, detail="not found")
    return Response(content=got.body, media_type=got.content_type, headers=got.headers)


# ── Option B crypto desk (`/crypto`, ring-fenced) ──────────────────────────

@app.api_route("/crypto", methods=["GET", "POST"])
@app.api_route("/crypto/{rest:path}", methods=["GET", "POST"])
async def crypto_desk_route(request: Request, rest: str = ""):
    """Delegate every crypto request to the shared handler used by the stdlib server."""
    import asyncio

    from .crypto_desk.web import get_app
    from .web_terminal import ensure_cross_surface_warm

    if rest == "":
        ensure_cross_surface_warm(origin="crypto")

    body = await request.body()
    raw_path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    loop = asyncio.get_event_loop()
    reply = await loop.run_in_executor(
        _executor,
        lambda: get_app().handle(request.method, raw_path, headers=dict(request.headers), body=body),
    )
    if reply is None:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(
        content=reply.body,
        status_code=reply.status,
        media_type=reply.content_type,
        headers={"Cache-Control": "no-store", **reply.headers},
    )


# ── Front page (`/` and `/now`) ─────────────────────────────────────────────

@app.get("/")
@app.get("/now")
@app.get("/now/{rest:path}")
async def front_page_route(request: Request, rest: str = ""):
    """Delegate the front page to the handler the stdlib server uses."""
    import asyncio

    from .now_desk.web import get_app

    loop = asyncio.get_event_loop()
    reply = await loop.run_in_executor(
        _executor, lambda: get_app().handle("GET", request.url.path, headers=dict(request.headers)))
    if reply is None:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(content=reply.body, status_code=reply.status, media_type=reply.content_type,
                    headers={"Cache-Control": "no-store", **reply.headers})


# ── Unified Decision Hub (`/decide`) ────────────────────────────────────────

@app.api_route("/decide", methods=["GET", "POST"])
@app.api_route("/decide/{rest:path}", methods=["GET", "POST"])
@app.api_route("/guide", methods=["GET"])
async def decision_hub_route(request: Request, rest: str = ""):
    """Delegate `/decide` requests to the shared Decision Hub handler."""
    import asyncio

    from .decision_hub.web import get_app

    body = await request.body()
    raw_path = request.url.path + (f"?{request.url.query}" if request.url.query else "")
    loop = asyncio.get_event_loop()
    reply = await loop.run_in_executor(
        _executor,
        lambda: get_app().handle(request.method, raw_path, headers=dict(request.headers), body=body),
    )
    if reply is None:
        raise HTTPException(status_code=404, detail="Not found")
    return Response(
        content=reply.body,
        status_code=reply.status,
        media_type=reply.content_type,
        headers={"Cache-Control": "no-store", **reply.headers},
    )
