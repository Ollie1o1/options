"""Crypto data layer: Deribit options + Binance funding + yfinance spot history.

All public endpoints — no API key required for the read-only data we need.
Times are UTC throughout. Caching via src.crypto.cache (SQLite WAL).
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests

from . import cache as _cache

_DERIBIT_BASE = "https://www.deribit.com/api/v2/public"
_BINANCE_FAPI = "https://fapi.binance.com/fapi/v1"
_BYBIT_BASE   = "https://api.bybit.com/v5/market"
_OKX_BASE     = "https://www.okx.com/api/v5/public"
_DYDX_BASE    = "https://indexer.dydx.trade/v4"
_LLAMA_BASE   = "https://stablecoins.llama.fi"
_HTTP_TIMEOUT = 10
_USER_AGENT = "options-screener-crypto/1.0"

# DefiLlama stablecoin IDs.
_LLAMA_STABLECOIN_IDS = {"USDT": 1, "USDC": 2, "DAI": 3, "FDUSD": 113, "PYUSD": 144}

# Funding cycle hours per exchange. Used to normalize all rates to "per 8h"
# so they're directly comparable in the dashboard / divergence math.
_FUNDING_CYCLE_HOURS = {
    "binance": 8,
    "bybit":   8,
    "okx":     8,
    "dydx":    1,   # dYdX v4 funds hourly
}


def _http_get(url: str, params: Optional[dict] = None) -> Optional[dict]:
    """Single GET with timeout + user-agent. Returns parsed JSON or None on failure."""
    try:
        r = requests.get(
            url,
            params=params or {},
            timeout=_HTTP_TIMEOUT,
            headers={"User-Agent": _USER_AGENT},
        )
        if r.status_code != 200:
            return None
        return r.json()
    except (requests.RequestException, ValueError):
        return None


# ── Deribit ──────────────────────────────────────────────────────────────

def get_index_price(currency: str = "BTC") -> Optional[float]:
    """Spot index price for currency (BTC or ETH) in USD."""
    cache_key = f"index_{currency.upper()}"
    cached = _cache.get("deribit_index", cache_key)
    if cached is not None:
        return float(cached.get("price"))
    data = _http_get(
        f"{_DERIBIT_BASE}/get_index_price",
        {"index_name": f"{currency.lower()}_usd"},
    )
    if not data or "result" not in data:
        return None
    price = data["result"].get("index_price")
    if price is None:
        return None
    _cache.put("deribit_index", cache_key, {"price": float(price)})
    return float(price)


def get_options_chain(currency: str = "BTC") -> pd.DataFrame:
    """Full Deribit options chain (every active expiry, every strike, both sides).

    Returns a DataFrame with columns: instrument_name, underlying_price, strike,
    type ('call' / 'put'), expiration (UTC date), dte, mark_iv, bid_iv, ask_iv,
    bid_price, ask_price, mark_price, mid_price, volume, open_interest,
    underlying_index, expiration_timestamp_ms.

    Empty DataFrame on fetch failure.
    """
    cache_key = f"chain_{currency.upper()}"
    cached = _cache.get("deribit_chain", cache_key)
    if cached is not None:
        df = pd.DataFrame(cached)
        if df.empty or (
            "underlying_index" in df.columns and "expiration_timestamp_ms" in df.columns
        ):
            if not df.empty and "expiration" in df.columns:
                df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
            return df

    data = _http_get(
        f"{_DERIBIT_BASE}/get_book_summary_by_currency",
        {"currency": currency.upper(), "kind": "option"},
    )
    if not data or "result" not in data:
        return pd.DataFrame()
    rows: List[dict] = []
    now_ms = int(_dt.datetime.now(_dt.timezone.utc).timestamp() * 1000)
    for item in data["result"]:
        name = item.get("instrument_name", "")
        # BTC-2MAY26-67000-C  →  base/expiry/strike/option-type
        try:
            _, exp_str, strike_str, kind = name.split("-")
            # Deribit options expire at 08:00 UTC on the expiration date.
            exp_date = _dt.datetime.strptime(exp_str, "%d%b%y").replace(
                hour=8, tzinfo=_dt.timezone.utc
            )
            strike = float(strike_str)
            opt_type = "call" if kind.upper() == "C" else "put"
        except (ValueError, AttributeError):
            continue
        underlying = item.get("underlying_price") or item.get("estimated_delivery_price")
        if not underlying or underlying <= 0:
            continue
        bid_p = item.get("bid_price") or 0.0
        ask_p = item.get("ask_price") or 0.0
        mark_p = item.get("mark_price") or 0.0
        # Deribit prices are in BTC/ETH terms; convert to USD per contract for clarity
        bid_usd = float(bid_p) * float(underlying)
        ask_usd = float(ask_p) * float(underlying)
        mark_usd = float(mark_p) * float(underlying)
        mid_usd = (bid_usd + ask_usd) / 2 if (bid_usd > 0 and ask_usd > 0) else mark_usd
        raw_exp_ts = item.get("expiration_timestamp")
        if raw_exp_ts is not None:
            try:
                exp_ts_ms = int(raw_exp_ts)
            except (TypeError, ValueError):
                exp_ts_ms = int(exp_date.timestamp() * 1000)
        else:
            exp_ts_ms = int(exp_date.timestamp() * 1000)
        dte_days = max(0.0, (exp_ts_ms - now_ms) / (1000 * 86400))
        rows.append({
            "instrument_name": name,
            "underlying_price": float(underlying),
            "strike": strike,
            "type": opt_type,
            "expiration": exp_date.date().isoformat(),
            "dte": dte_days,
            "mark_iv": float(item.get("mark_iv") or 0.0) / 100.0,  # Deribit reports IV as percent
            "bid_iv": float(item.get("bid_iv") or 0.0) / 100.0,
            "ask_iv": float(item.get("ask_iv") or 0.0) / 100.0,
            "bid_price": bid_usd,
            "ask_price": ask_usd,
            "mark_price": mark_usd,
            "mid_price": mid_usd,
            "volume": float(item.get("volume") or 0.0),
            "open_interest": float(item.get("open_interest") or 0.0),
            "underlying_index": str(item.get("underlying_index") or ""),
            "expiration_timestamp_ms": exp_ts_ms,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    df["spread_pct"] = (df["ask_price"] - df["bid_price"]) / df["mark_price"].replace(0, float("nan"))
    _cache.put("deribit_chain", cache_key, df.to_dict("records"))
    df["expiration"] = pd.to_datetime(df["expiration"]).dt.date
    return df


# ── Binance funding (perp) ───────────────────────────────────────────────

def get_funding_rate(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    """Latest funding rate + mark/index price from Binance USDT-M perp.

    Returns dict {funding_rate, mark_price, index_price, basis_pct} or None.
    funding_rate is the *next* funding (8h interval typically); annualize by × 3 × 365.
    """
    cache_key = f"funding_{symbol.upper()}"
    cached = _cache.get("binance_funding", cache_key)
    if cached is not None:
        return cached
    data = _http_get(f"{_BINANCE_FAPI}/premiumIndex", {"symbol": symbol.upper()})
    if not data or "lastFundingRate" not in data:
        return None
    try:
        out = {
            "funding_rate": float(data["lastFundingRate"]),
            "mark_price": float(data["markPrice"]),
            "index_price": float(data["indexPrice"]),
        }
        out["basis_pct"] = (out["mark_price"] - out["index_price"]) / out["index_price"]
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    _cache.put("binance_funding", cache_key, out)
    return out


# ── Cross-exchange funding ───────────────────────────────────────────────

def _normalize_to_8h(rate: float, cycle_hours: int) -> float:
    """Scale a funding rate to per-8h-equivalent for cross-venue comparison."""
    if cycle_hours <= 0:
        return rate
    return float(rate) * (8.0 / float(cycle_hours))


def _funding_binance(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    data = _http_get(f"{_BINANCE_FAPI}/premiumIndex", {"symbol": symbol.upper()})
    if not data or "lastFundingRate" not in data:
        return None
    try:
        rate_native = float(data["lastFundingRate"])
        return {
            "exchange": "binance",
            "cycle_hours": _FUNDING_CYCLE_HOURS["binance"],
            "rate_native": rate_native,
            "rate_8h": _normalize_to_8h(rate_native, _FUNDING_CYCLE_HOURS["binance"]),
            "mark_price": float(data["markPrice"]),
            "index_price": float(data["indexPrice"]),
        }
    except (KeyError, ValueError):
        return None


def _funding_bybit(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    data = _http_get(
        f"{_BYBIT_BASE}/tickers",
        {"category": "linear", "symbol": symbol.upper()},
    )
    if not data or data.get("retCode") != 0:
        return None
    try:
        items = data.get("result", {}).get("list", [])
        if not items:
            return None
        item = items[0]
        rate_native = float(item.get("fundingRate") or 0)
        return {
            "exchange": "bybit",
            "cycle_hours": _FUNDING_CYCLE_HOURS["bybit"],
            "rate_native": rate_native,
            "rate_8h": _normalize_to_8h(rate_native, _FUNDING_CYCLE_HOURS["bybit"]),
            "mark_price": float(item.get("markPrice") or 0),
            "index_price": float(item.get("indexPrice") or 0),
        }
    except (KeyError, ValueError, TypeError):
        return None


def _funding_okx(currency: str = "BTC") -> Optional[Dict[str, Any]]:
    inst = f"{currency.upper()}-USDT-SWAP"
    data = _http_get(f"{_OKX_BASE}/funding-rate", {"instId": inst})
    if not data or data.get("code") != "0":
        return None
    try:
        items = data.get("data", [])
        if not items:
            return None
        item = items[0]
        rate_native = float(item.get("fundingRate") or 0)
        # OKX funding-rate endpoint is funding-only — fetch mark/index separately.
        ticker = _http_get(f"https://www.okx.com/api/v5/market/ticker", {"instId": inst})
        mark = idx = 0.0
        if ticker and ticker.get("code") == "0":
            try:
                row = ticker.get("data", [])[0]
                mark = float(row.get("last") or row.get("markPx") or 0)
                idx  = float(row.get("idxPx") or mark)
            except (KeyError, ValueError, IndexError):
                pass
        return {
            "exchange": "okx",
            "cycle_hours": _FUNDING_CYCLE_HOURS["okx"],
            "rate_native": rate_native,
            "rate_8h": _normalize_to_8h(rate_native, _FUNDING_CYCLE_HOURS["okx"]),
            "mark_price": mark,
            "index_price": idx,
        }
    except (KeyError, ValueError, TypeError):
        return None


def _funding_dydx(currency: str = "BTC") -> Optional[Dict[str, Any]]:
    ticker = f"{currency.upper()}-USD"
    data = _http_get(f"{_DYDX_BASE}/perpetualMarkets", {"ticker": ticker})
    if not data:
        return None
    try:
        market = data.get("markets", {}).get(ticker)
        if not market:
            return None
        # dYdX `nextFundingRate` is per-hour. Mark price not directly exposed
        # via this endpoint; oraclePrice is the closest proxy.
        rate_native = float(market.get("nextFundingRate") or 0)
        oracle = float(market.get("oraclePrice") or 0)
        return {
            "exchange": "dydx",
            "cycle_hours": _FUNDING_CYCLE_HOURS["dydx"],
            "rate_native": rate_native,
            "rate_8h": _normalize_to_8h(rate_native, _FUNDING_CYCLE_HOURS["dydx"]),
            "mark_price": oracle,
            "index_price": oracle,
        }
    except (KeyError, ValueError, TypeError):
        return None


def get_aggregated_funding(currency: str = "BTC") -> Dict[str, Any]:
    """Funding rate from all 4 venues + cross-venue divergence stats.

    Returns a dict with structure::

        {
          'exchanges': {
            'binance': { rate_native, rate_8h, mark_price, index_price, cycle_hours, ... },
            'bybit':   {...},
            'okx':     {...},
            'dydx':    {...},
          },
          'divergence': {
            'max_8h':   highest rate observed across venues
            'min_8h':   lowest rate observed across venues
            'spread_bps': (max_8h - min_8h) in basis points
            'mean_8h':  cross-venue mean
            'std_8h':   cross-venue std
            'venue_count': number of venues that responded
          }
        }

    All rates normalized to per-8h equivalent. Divergence omitted if fewer
    than 2 venues respond.
    """
    cache_key = f"agg_funding_{currency.upper()}"
    cached = _cache.get("binance_funding", cache_key, ttl=60)  # 1-min TTL across all venues
    if cached is not None:
        return cached

    sym_usdt = f"{currency.upper()}USDT"
    results: Dict[str, Optional[Dict[str, float]]] = {
        "binance": _funding_binance(sym_usdt),
        "bybit":   _funding_bybit(sym_usdt),
        "okx":     _funding_okx(currency),
        "dydx":    _funding_dydx(currency),
    }
    exchanges = {k: v for k, v in results.items() if v is not None}
    out: Dict[str, Any] = {"exchanges": exchanges, "divergence": {}}
    if len(exchanges) >= 2:
        rates = [e["rate_8h"] for e in exchanges.values()]
        max_r = max(rates)
        min_r = min(rates)
        mean_r = sum(rates) / len(rates)
        var_r = sum((r - mean_r) ** 2 for r in rates) / len(rates)
        std_r = var_r ** 0.5
        out["divergence"] = {
            "max_8h": max_r,
            "min_8h": min_r,
            "spread_bps": (max_r - min_r) * 10000,
            "mean_8h": mean_r,
            "std_8h": std_r,
            "venue_count": len(exchanges),
        }
    _cache.put("binance_funding", cache_key, out)
    return out


# ── Open Interest ────────────────────────────────────────────────────────

def _oi_binance_now(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    """Current Binance USDT-M open interest (BTC-denominated)."""
    data = _http_get(f"{_BINANCE_FAPI}/openInterest", {"symbol": symbol.upper()})
    if not data or "openInterest" not in data:
        return None
    try:
        return {
            "exchange": "binance",
            "oi_native": float(data["openInterest"]),
            "ts_ms": int(data.get("time") or 0),
        }
    except (KeyError, ValueError):
        return None


def _oi_bybit_now(symbol: str = "BTCUSDT") -> Optional[Dict[str, Any]]:
    """Bybit OI is on the ticker payload."""
    data = _http_get(f"{_BYBIT_BASE}/tickers",
                     {"category": "linear", "symbol": symbol.upper()})
    if not data or data.get("retCode") != 0:
        return None
    try:
        items = data.get("result", {}).get("list", [])
        if not items:
            return None
        return {
            "exchange": "bybit",
            "oi_native": float(items[0].get("openInterest") or 0),
            "ts_ms": 0,
        }
    except (KeyError, ValueError):
        return None


def _oi_okx_now(currency: str = "BTC") -> Optional[Dict[str, Any]]:
    """OKX OI from the public open-interest endpoint."""
    inst = f"{currency.upper()}-USDT-SWAP"
    data = _http_get(f"{_OKX_BASE}/open-interest",
                     {"instType": "SWAP", "instId": inst})
    if not data or data.get("code") != "0":
        return None
    try:
        items = data.get("data", [])
        if not items:
            return None
        return {
            "exchange": "okx",
            "oi_native": float(items[0].get("oiCcy") or 0),  # in BTC
            "oi_usd":    float(items[0].get("oiUsd") or 0),
            "ts_ms": int(items[0].get("ts") or 0),
        }
    except (KeyError, ValueError):
        return None


def _oi_dydx_now(currency: str = "BTC") -> Optional[Dict[str, Any]]:
    """dYdX OI from the perpetualMarkets payload."""
    ticker = f"{currency.upper()}-USD"
    data = _http_get(f"{_DYDX_BASE}/perpetualMarkets", {"ticker": ticker})
    if not data:
        return None
    try:
        market = data.get("markets", {}).get(ticker)
        if not market:
            return None
        return {
            "exchange": "dydx",
            "oi_native": float(market.get("openInterest") or 0),
            "ts_ms": 0,
        }
    except (KeyError, ValueError):
        return None


def get_aggregated_oi(currency: str = "BTC") -> Dict[str, Any]:
    """Current open interest across the 4 perp venues + total.

    Returns dict::

        {
          'exchanges': {'binance': {oi_native, ...}, 'bybit': {...}, 'okx': {...}, 'dydx': {...}},
          'total_native': sum of native-units OI across venues that responded,
          'venue_count': how many responded
        }
    """
    cache_key = f"agg_oi_{currency.upper()}"
    cached = _cache.get("binance_funding", cache_key, ttl=120)
    if cached is not None:
        return cached

    sym_usdt = f"{currency.upper()}USDT"
    results: Dict[str, Optional[Dict[str, float]]] = {
        "binance": _oi_binance_now(sym_usdt),
        "bybit":   _oi_bybit_now(sym_usdt),
        "okx":     _oi_okx_now(currency),
        "dydx":    _oi_dydx_now(currency),
    }
    exchanges = {k: v for k, v in results.items() if v is not None}
    total = sum(float(v.get("oi_native") or 0) for v in exchanges.values())
    out = {
        "exchanges": exchanges,
        "total_native": total,
        "venue_count": len(exchanges),
    }
    _cache.put("binance_funding", cache_key, out)
    return out


def get_oi_history(symbol: str = "BTCUSDT", days: int = 30) -> pd.DataFrame:
    """Daily OI history from Binance USDT-M (last `days`).

    Binance gives the most reliable historical OI feed of the four — Bybit
    only provides last 200 daily bars and is sometimes flaky; OKX has no
    public history. We use Binance as the canonical history reference
    since it carries the largest BTC-perp OI by volume.

    Returns DataFrame with columns: ts (UTC datetime), oi_native (BTC),
    oi_usd, day (date).
    """
    cache_key = f"oi_history_{symbol.upper()}_{days}"
    cached = _cache.get("binance_funding", cache_key, ttl=900)
    if cached is not None:
        df = pd.DataFrame(cached)
        if not df.empty and "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"])
        return df
    data = _http_get(
        "https://fapi.binance.com/futures/data/openInterestHist",
        {"symbol": symbol.upper(), "period": "1d", "limit": int(days)},
    )
    if not data or not isinstance(data, list):
        return pd.DataFrame()
    rows = []
    for item in data:
        try:
            rows.append({
                "ts_ms": int(item["timestamp"]),
                "oi_native": float(item["sumOpenInterest"]),
                "oi_usd":    float(item.get("sumOpenInterestValue") or 0),
            })
        except (KeyError, ValueError):
            continue
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    df["day"] = df["ts"].dt.date
    _cache.put("binance_funding", cache_key, df.drop(columns=["ts"]).to_dict("records"))
    return df


def oi_z_score(history: pd.DataFrame) -> Optional[float]:
    """Z-score of latest OI vs the 30-day distribution.

    Positive z = OI building (leverage being added), negative z = unwinding.
    Magnitude > 1.5 is a meaningful surge in either direction.
    """
    if history is None or history.empty or "oi_native" not in history.columns:
        return None
    s = history["oi_native"].astype(float).dropna()
    if len(s) < 5:
        return None
    mean = float(s.mean())
    std = float(s.std())
    latest = float(s.iloc[-1])
    if std <= 0:
        return None
    return (latest - mean) / std


# ── Stablecoin supply (DefiLlama) ────────────────────────────────────────

def get_stablecoin_snapshot(symbols: Tuple[str, ...] = ("USDT", "USDC")) -> Dict[str, Dict[str, float]]:
    """Current circulating supply + day/week/month deltas per stablecoin.

    DefiLlama already publishes day/week/month rear-view comparisons in the
    main `/stablecoins` payload — we don't need a history pull just for the
    snapshot view. Returns dict::

        {'USDT': {'circulating': 189_526_000_000, 'prev_day': ..., 'prev_week': ...,
                  'prev_month': ..., 'pct_change_7d': ..., 'pct_change_30d': ...}}

    Empty dict on failure.
    """
    cache_key = f"stablecoin_snapshot_{'-'.join(symbols)}"
    cached = _cache.get("binance_funding", cache_key, ttl=3600)  # 1h — slow signal
    if cached is not None:
        return cached
    data = _http_get(f"{_LLAMA_BASE}/stablecoins", {"includePrices": "true"})
    if not data or "peggedAssets" not in data:
        return {}
    out: Dict[str, Dict[str, float]] = {}
    targets = set(s.upper() for s in symbols)
    for asset in data["peggedAssets"]:
        sym = str(asset.get("symbol", "")).upper()
        if sym not in targets:
            continue
        try:
            cur     = float((asset.get("circulating") or {}).get("peggedUSD") or 0)
            prev_d  = float((asset.get("circulatingPrevDay") or {}).get("peggedUSD") or 0)
            prev_w  = float((asset.get("circulatingPrevWeek") or {}).get("peggedUSD") or 0)
            prev_m  = float((asset.get("circulatingPrevMonth") or {}).get("peggedUSD") or 0)
        except (KeyError, ValueError, TypeError):
            continue
        if cur <= 0:
            continue
        out[sym] = {
            "circulating": cur,
            "prev_day": prev_d,
            "prev_week": prev_w,
            "prev_month": prev_m,
            "pct_change_24h": (cur - prev_d) / prev_d if prev_d > 0 else 0.0,
            "pct_change_7d":  (cur - prev_w) / prev_w if prev_w > 0 else 0.0,
            "pct_change_30d": (cur - prev_m) / prev_m if prev_m > 0 else 0.0,
        }
    if out:
        _cache.put("binance_funding", cache_key, out)
    return out


def get_stablecoin_history(symbol: str = "USDT", days: int = 90) -> pd.DataFrame:
    """Daily circulating supply history for a single stablecoin (DefiLlama).

    Returns DataFrame with columns: ts (UTC datetime), circulating (USD),
    sorted ascending by ts, last `days` rows.
    """
    sym = symbol.upper()
    if sym not in _LLAMA_STABLECOIN_IDS:
        return pd.DataFrame()
    cache_key = f"stablecoin_history_{sym}_{days}"
    cached = _cache.get("binance_funding", cache_key, ttl=3600)
    if cached is not None:
        df = pd.DataFrame(cached)
        if not df.empty and "ts" in df.columns:
            df["ts"] = pd.to_datetime(df["ts"])
        return df
    sid = _LLAMA_STABLECOIN_IDS[sym]
    data = _http_get(f"{_LLAMA_BASE}/stablecoincharts/all", {"stablecoin": str(sid)})
    if not data or not isinstance(data, list):
        return pd.DataFrame()
    rows = []
    for item in data:
        try:
            ts = int(item["date"])
            cur = float((item.get("totalCirculating") or {}).get("peggedUSD") or 0)
        except (KeyError, ValueError, TypeError):
            continue
        if cur <= 0:
            continue
        rows.append({"ts_unix": ts, "circulating": cur})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows).sort_values("ts_unix").tail(int(days)).reset_index(drop=True)
    df["ts"] = pd.to_datetime(df["ts_unix"], unit="s", utc=True)
    _cache.put("binance_funding", cache_key, df.drop(columns=["ts"]).to_dict("records"))
    return df


def stablecoin_flow_z_score(history: pd.DataFrame, window: int = 7) -> Optional[Dict[str, Any]]:
    """Compute z-score of the most-recent `window`-day pct change vs the
    full distribution of rolling `window`-day pct changes in `history`.

    Returns dict with: latest_pct_change, mean, std, z_score. None if data
    is too sparse to compute.
    """
    if history is None or history.empty or len(history) < window + 30:
        return None
    s = history["circulating"].astype(float)
    pct = s.pct_change(window).dropna()
    if pct.empty:
        return None
    latest = float(pct.iloc[-1])
    mean = float(pct.mean())
    std = float(pct.std())
    if std <= 0:
        return None
    return {
        "latest_pct_change": latest,
        "mean": mean,
        "std": std,
        "z_score": (latest - mean) / std,
    }


def get_aggregated_stablecoin_flow() -> Dict[str, Any]:
    """Combined USDT + USDC supply flow signal.

    Pulls 90-day supply history for both, computes weighted (by current
    supply) average of their 7-day pct change z-scores. The combined
    z-score is what the scoring component reads.

    Returns::

        {
          'snapshot': {'USDT': {...}, 'USDC': {...}},  # current state
          'usdt_flow': {z_score, latest_pct_change, ...} or None,
          'usdc_flow': {...},
          'combined_z': float or None,        # supply-weighted average z
          'combined_pct_7d': float or None,   # supply-weighted average 7d pct change
        }
    """
    cache_key = "agg_stablecoin_flow_v1"
    cached = _cache.get("binance_funding", cache_key, ttl=3600)
    if cached is not None:
        return cached

    snapshot = get_stablecoin_snapshot(("USDT", "USDC"))
    usdt_hist = get_stablecoin_history("USDT", days=120)
    usdc_hist = get_stablecoin_history("USDC", days=120)
    usdt_flow = stablecoin_flow_z_score(usdt_hist, window=7) if not usdt_hist.empty else None
    usdc_flow = stablecoin_flow_z_score(usdc_hist, window=7) if not usdc_hist.empty else None

    weights = {}
    if "USDT" in snapshot:
        weights["USDT"] = float(snapshot["USDT"]["circulating"])
    if "USDC" in snapshot:
        weights["USDC"] = float(snapshot["USDC"]["circulating"])
    total_w = sum(weights.values())

    combined_z = None
    combined_pct = None
    if total_w > 0:
        wsum = 0.0
        zsum = 0.0
        psum = 0.0
        if usdt_flow is not None and "USDT" in weights:
            wsum += weights["USDT"]
            zsum += float(usdt_flow["z_score"]) * weights["USDT"]
            psum += float(usdt_flow["latest_pct_change"]) * weights["USDT"]
        if usdc_flow is not None and "USDC" in weights:
            wsum += weights["USDC"]
            zsum += float(usdc_flow["z_score"]) * weights["USDC"]
            psum += float(usdc_flow["latest_pct_change"]) * weights["USDC"]
        if wsum > 0:
            combined_z = zsum / wsum
            combined_pct = psum / wsum

    out: Dict[str, Any] = {
        "snapshot": snapshot,
        "usdt_flow": usdt_flow,
        "usdc_flow": usdc_flow,
        "combined_z": combined_z,
        "combined_pct_7d": combined_pct,
    }
    _cache.put("binance_funding", cache_key, out)
    return out


def get_funding_history(symbol: str = "BTCUSDT", limit: int = 100) -> pd.DataFrame:
    """Last `limit` funding rates (8h bars) for z-score computation."""
    cache_key = f"funding_history_{symbol.upper()}_{limit}"
    cached = _cache.get("binance_funding", cache_key, ttl=900)  # 15 min
    if cached is not None:
        return pd.DataFrame(cached)
    data = _http_get(
        f"{_BINANCE_FAPI}/fundingRate",
        {"symbol": symbol.upper(), "limit": int(limit)},
    )
    if not data or not isinstance(data, list):
        return pd.DataFrame()
    rows = []
    for item in data:
        try:
            rows.append({
                "funding_time": int(item["fundingTime"]),
                "funding_rate": float(item["fundingRate"]),
            })
        except (KeyError, ValueError):
            continue
    df = pd.DataFrame(rows)
    if not df.empty:
        _cache.put("binance_funding", cache_key, df.to_dict("records"))
    return df


# ── yfinance spot history (for realized vol + 200d MA) ───────────────────

def get_spot_history(currency: str = "BTC", days: int = 365) -> pd.DataFrame:
    """Daily OHLC history for the spot via yfinance. Used for realized vol + MA."""
    cache_key = f"yf_history_{currency.upper()}_{days}"
    cached = _cache.get("yf_history", cache_key)
    if cached is not None:
        df = pd.DataFrame(cached)
        if not df.empty and "Date" in df.columns:
            df["Date"] = pd.to_datetime(df["Date"])
        return df
    try:
        import yfinance as yf
    except ImportError:
        return pd.DataFrame()
    sym = f"{currency.upper()}-USD"
    try:
        t = yf.Ticker(sym)
        h = t.history(period=f"{int(days)}d", interval="1d")
    except Exception:
        return pd.DataFrame()
    if h is None or h.empty:
        return pd.DataFrame()
    h = h.reset_index()
    if "Date" in h.columns:
        h["Date"] = h["Date"].astype(str)
    _cache.put("yf_history", cache_key, h.to_dict("records"))
    h["Date"] = pd.to_datetime(h["Date"])
    return h


def realized_vol(returns: pd.Series, window: int = 30, annualize: bool = True) -> float:
    """Standard realized vol from log returns. Annualized by sqrt(365) (24/7 market)."""
    if returns is None or returns.empty:
        return float("nan")
    r = returns.dropna().tail(window)
    if r.empty:
        return float("nan")
    sd = float(r.std())
    if not math.isfinite(sd):
        return float("nan")
    return sd * math.sqrt(365) if annualize else sd
