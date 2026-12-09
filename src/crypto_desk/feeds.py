"""Supplemental crypto market, derivatives, macro-liquidity, and read-only wallet feeds.

Zero-key feeds (work out of the box):
  - Deribit cached DVOL (`get_volatility_index_data`) & Deribit chain wrapper
    (delegating directly to `src.crypto.data_fetching.get_options_chain`)
  - Kraken Futures public perpetual tickers (`futures.kraken.com/derivatives/api/v3/tickers`)
  - DefiLlama stablecoin liquidity flow (reusing `src.crypto.data_fetching.get_aggregated_stablecoin_flow`)
  - Alternative.me Crypto Fear & Greed Index (`api.alternative.me/fng/`)
  - Bybit v5 public historical Open Interest proxy (`/v5/market/open-interest`)

Optional keyed feeds (gracefully return unavailable when env vars unset):
  - `COINALYZE_API_KEY`: aggregated historical OI & liquidation cascades
  - `COINGECKO_API_KEY`: market cap / FDV metadata
  - `HELIUS_API_KEY`: read-only Solana SPL & SOL balances for public Phantom address

All network calls accept injectable GET/POST transports for deterministic offline tests.
"""
from __future__ import annotations

import math
import os
import time
from typing import Any, Callable, Dict, FrozenSet, List, Optional, Sequence

import pandas as pd
import requests

from src.crypto_desk.db import (
    DEFAULT_MARKET_DB_PATH,
    cache_get,
    cache_put,
    canonical_coin_key,
    insert_oi_snapshots,
    load_oi_snapshots,
)
from src.crypto_desk.profile import validate_solana_address

_USER_AGENT = "options-crypto-desk/1.0"
_DERIBIT_PUBLIC = "https://www.deribit.com/api/v2/public"
_KRAKEN_FUTURES_TICKERS = "https://futures.kraken.com/derivatives/api/v3/tickers"
_KRAKEN_MAX_HOURLY_FUNDING = 0.0025  # Kraken Futures protocol cap: +-0.25%/hr (+-2%/8h)
_ALTERNATIVE_FNG = "https://api.alternative.me/fng/"
_BYBIT_OI_URL = "https://api.bybit.com/v5/market/open-interest"
_COINALYZE_BASE = "https://api.coinalyze.net/v1"
_COINGECKO_MARKETS = "https://api.coingecko.com/api/v3/coins/markets"
_HELIUS_RPC_BASE = "https://mainnet.helius-rpc.com/"

GetTransport = Callable[[str, Optional[Dict[str, Any]], Optional[Dict[str, str]], float], Any]
PostTransport = Callable[[str, Dict[str, Any], Optional[Dict[str, str]], float], Any]

# Map Hyperliquid 1000x `k`-prefixed meme coins to external venue linear USDT perp tickers
_BYBIT_SYMBOL_OVERRIDES: Dict[str, str] = {
    "kPEPE": "1000PEPEUSDT",
    "kBONK": "1000BONKUSDT",
    "kSHIB": "SHIB1000USDT",
    "kFLOKI": "1000FLOKIUSDT",
    "kLUNC": "1000LUNCUSDT",
    "kDOGS": "DOGSUSDT",
    "kNEIRO": "NEIROETHUSDT",
    "PUMP": "PUMPFUNUSDT",
    "JELLY": "JELLYJELLYUSDT",
    "LAYER": "SOLAYERUSDT",
}
# Bybit lists a different asset under the same ticker (prices differ by two orders of magnitude)
_BYBIT_IMPOSTERS: FrozenSet[str] = frozenset({"PURR"})

_COINALYZE_SYMBOL_OVERRIDES: Dict[str, str] = {
    "kPEPE": "1000PEPEUSDT_PERP.A",
    "kBONK": "1000BONKUSDT_PERP.A",
    "kSHIB": "1000SHIBUSDT_PERP.A",
    "kFLOKI": "1000FLOKIUSDT_PERP.A",
    "kLUNC": "1000LUNCUSDT_PERP.A",
}


def _to_bybit_linear_symbol(coin: str) -> str:
    c = canonical_coin_key(coin)
    if c in _BYBIT_SYMBOL_OVERRIDES:
        return _BYBIT_SYMBOL_OVERRIDES[c]
    if c.startswith("k") and len(c) >= 3:
        return f"1000{c[1:].upper()}USDT"
    return f"{c.upper()}USDT"


def _to_coinalyze_symbol(coin: str) -> str:
    c = canonical_coin_key(coin)
    if c in _COINALYZE_SYMBOL_OVERRIDES:
        return _COINALYZE_SYMBOL_OVERRIDES[c]
    if c.startswith("k") and len(c) >= 3:
        return f"1000{c[1:].upper()}USDT_PERP.A"
    return f"{c.upper()}USDT_PERP.A"

_BYBIT_INTERVAL_MAP: Dict[str, str] = {
    "5m": "5min",
    "5min": "5min",
    "15m": "15min",
    "15min": "15min",
    "30m": "30min",
    "30min": "30min",
    "1h": "1h",
    "4h": "4h",
    "1d": "1d",
    "daily": "1d",
}

_COINALYZE_INTERVAL_MAP: Dict[str, str] = {
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "1h": "1hour",
    "2h": "2hour",
    "4h": "4hour",
    "6h": "6hour",
    "12h": "12hour",
    "1d": "daily",
    "daily": "daily",
}


def _default_get(
    url: str,
    params: Optional[Dict[str, Any]],
    headers: Optional[Dict[str, str]],
    timeout: float,
) -> Any:
    hdrs = {"User-Agent": _USER_AGENT}
    if headers:
        hdrs.update(headers)
    resp = requests.get(url, params=params or {}, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _default_post(
    url: str,
    payload: Dict[str, Any],
    headers: Optional[Dict[str, str]],
    timeout: float,
) -> Any:
    hdrs = {"Content-Type": "application/json", "User-Agent": _USER_AGENT}
    if headers:
        hdrs.update(headers)
    resp = requests.post(url, json=payload, headers=hdrs, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or val == "":
        return default
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


# ── 1. Deribit DVOL (Cached) & Chain Wrapper ──────────────────────────────

def get_deribit_dvol(
    currency: str = "BTC",
    *,
    days: int = 365,
    ttl_sec: int = 900,
    now_ms: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Optional[Dict[str, Any]]:
    """Fetch and cache Deribit DVOL daily history (`BTC` or `ETH`) + IV percentile/z-score."""
    ccy = str(currency or "BTC").strip().upper()
    cache_key = f"{ccy}_{int(days)}d"
    now_sec = int(now_ms // 1000) if now_ms is not None else int(time.time())
    cached = cache_get("deribit_dvol", cache_key, ttl_override=ttl_sec, now_ts=now_sec, db_path=db_path)
    if isinstance(cached, dict) and cached.get("current_dvol_pct") is not None:
        return cached

    end_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    start_ms = end_ms - max(7, int(days)) * 86_400_000
    getter = get_transport if get_transport is not None else _default_get
    try:
        raw = getter(
            f"{_DERIBIT_PUBLIC}/get_volatility_index_data",
            {
                "currency": ccy,
                "start_timestamp": start_ms,
                "end_timestamp": end_ms,
                "resolution": 86400,
            },
            None,
            timeout,
        )
    except Exception:
        return None

    rows_raw = (raw.get("result") or {}).get("data") if isinstance(raw, dict) else None
    if not isinstance(rows_raw, list) or not rows_raw:
        return None

    history_by_ts: Dict[int, float] = {}
    for item in rows_raw:
        if isinstance(item, (list, tuple)) and len(item) >= 5:
            ts = int(_safe_float(item[0], default=-1.0))
            close_pct = _safe_float(item[4], default=-1.0)
            if ts > 0 and close_pct > 0.0:
                history_by_ts[ts] = close_pct
    if not history_by_ts:
        return None
    history: List[Dict[str, float]] = [
        {"ts_ms": float(ts), "close_pct": history_by_ts[ts]}
        for ts in sorted(history_by_ts.keys())
    ]

    closes = [r["close_pct"] for r in history]
    cur = closes[-1]
    d7 = closes[-8] if len(closes) >= 8 else closes[0]
    d30 = closes[-31] if len(closes) >= 31 else closes[0]

    below_or_eq = sum(1 for v in closes if v <= cur)
    pct_rank = 100.0 * float(below_or_eq) / float(len(closes))

    tail_90 = closes[-90:]
    zscore_90: Optional[float] = None
    if len(tail_90) >= 10:
        mean_90 = sum(tail_90) / float(len(tail_90))
        var_90 = sum((x - mean_90) ** 2 for x in tail_90) / float(len(tail_90) - 1)
        sd_90 = math.sqrt(var_90) if var_90 > 0.0 else 0.0
        if sd_90 > 0.0:
            zscore_90 = (cur - mean_90) / sd_90

    out: Dict[str, Any] = {
        "currency": ccy,
        "current_dvol_pct": cur,
        "current_dvol": cur / 100.0,
        "dvol_7d_ago_pct": d7,
        "dvol_30d_ago_pct": d30,
        "change_7d_pts": cur - d7,
        "change_30d_pts": cur - d30,
        "dvol_percentile_1y": pct_rank,
        "dvol_zscore_90d": zscore_90,
        "points": len(history),
        "history": history,
    }
    cache_put("deribit_dvol", cache_key, out, ttl_sec=ttl_sec, now_ts=now_sec, db_path=db_path)
    return out


def get_deribit_chain_snapshot(currency: str = "BTC") -> pd.DataFrame:
    """Delegate directly to `src.crypto.data_fetching.get_options_chain` (08:00 UTC + underlying_index)."""
    from src.crypto.data_fetching import get_options_chain

    return get_options_chain(currency)


def get_deribit_usdc_chain(coin: str, *, get_transport: Optional[GetTransport] = None, timeout: float = 15.0) -> pd.DataFrame:
    """Deribit's USDC-settled options for one coin (SOL), with the columns `build_deribit_surface` needs."""
    import datetime as _dt

    getter = get_transport if get_transport is not None else _default_get
    raw = getter(
        "https://www.deribit.com/api/v2/public/get_book_summary_by_currency", {"currency": "USDC", "kind": "option"}, None, timeout
    )
    rows: List[Dict[str, Any]] = []
    for item in (raw.get("result") or []) if isinstance(raw, dict) else []:
        parts = str(item.get("instrument_name") or "").split("-")
        iv, und = _safe_float(item.get("mark_iv"), default=0.0), _safe_float(item.get("underlying_price"), default=0.0)
        if len(parts) != 4 or parts[0] != f"{coin.upper()}_USDC" or parts[3] not in ("C", "P") or iv <= 0.0 or und <= 0.0:
            continue
        try:
            exp = _dt.datetime.strptime(parts[1], "%d%b%y").replace(hour=8, tzinfo=_dt.timezone.utc)
            strike = float(parts[2].replace("d", "."))
        except ValueError:
            continue
        rows.append({"instrument_name": "-".join(parts), "underlying_price": und, "strike": strike, "mark_iv": iv,
                     "open_interest": _safe_float(item.get("open_interest"), default=0.0),
                     "type": "call" if parts[3] == "C" else "put", "expiration_timestamp_ms": int(exp.timestamp() * 1000)})
    return pd.DataFrame(rows)


# ── 2. Kraken Futures Public Tickers ──────────────────────────────────────

def _kraken_symbol_to_coin(symbol: str, pair: str) -> str:
    sym = str(symbol or "").strip().upper()
    if pair and ":" in pair:
        base = pair.split(":", 1)[0].strip().upper()
    else:
        base = sym
        for pref in ("PF_", "PI_"):
            if base.startswith(pref):
                base = base[len(pref):]
        for suf in ("USD", "USDT", "EUR"):
            if base.endswith(suf) and len(base) > len(suf):
                base = base[: -len(suf)]
                break
    return "BTC" if base == "XBT" else base


def get_kraken_futures_tickers(
    *,
    ttl_sec: int = 60,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Dict[str, Dict[str, Any]]:
    """Fetch zero-key Kraken Futures perpetual tickers, keyed by canonical coin (`BTC`, `ETH`, ...).

    Prefers linear multi-collateral `PF_` contracts over inverse `PI_` contracts
    and normalizes Kraken `v3/tickers` absolute hourly funding rates to relative
    hourly decimal rates:
      - Linear `PF_` (1 contract = 1 base unit, USD-settled): `relative = raw_fr / ref_px`
      - Inverse `PI_` (1 contract = $1 USD, coin-settled): `relative = raw_fr * ref_px`
    Uses `relativeFundingRate` directly if present, and enforces Kraken's +-0.25%/hr cap.
    """
    now = int(now_ts if now_ts is not None else time.time())
    cached = cache_get("kraken_futures", "tickers_v2", ttl_override=ttl_sec, now_ts=now, db_path=db_path)
    if isinstance(cached, dict):
        return cached

    getter = get_transport if get_transport is not None else _default_get
    try:
        raw = getter(_KRAKEN_FUTURES_TICKERS, None, None, timeout)
    except Exception:
        return {}
    if not isinstance(raw, dict) or raw.get("result") != "success":
        return {}
    tickers = raw.get("tickers")
    if not isinstance(tickers, list):
        return {}

    def _clamp_kraken_hourly(rate: float) -> float:
        return max(-_KRAKEN_MAX_HOURLY_FUNDING, min(_KRAKEN_MAX_HOURLY_FUNDING, rate))

    out: Dict[str, Dict[str, Any]] = {}
    for t in tickers:
        if not isinstance(t, dict):
            continue
        if str(t.get("tag") or "").lower() != "perpetual" or bool(t.get("suspended", False)):
            continue
        symbol = str(t.get("symbol") or "").upper()
        if not (symbol.startswith("PF_") or symbol.startswith("PI_")):
            continue
        coin = _kraken_symbol_to_coin(symbol, str(t.get("pair") or ""))
        if not coin:
            continue

        is_linear = symbol.startswith("PF_")
        # Prefer linear PF_ over inverse PI_ for the same coin
        if coin in out and out[coin].get("contract_type") == "linear" and not is_linear:
            continue

        mark_px = _safe_float(t.get("markPrice"))
        index_px = _safe_float(t.get("indexPrice"), default=mark_px)
        ref_px = index_px if index_px > 0.0 else mark_px
        raw_fr = _safe_float(t.get("fundingRate"))
        raw_pred = _safe_float(t.get("fundingRatePrediction"), default=raw_fr)
        oi_raw = _safe_float(t.get("openInterest"))

        rel_fr_direct = t.get("relativeFundingRate")
        rel_pred_direct = t.get("relativeFundingRatePrediction")
        if rel_fr_direct is not None and rel_fr_direct != "":
            fr_hourly = _clamp_kraken_hourly(_safe_float(rel_fr_direct))
            pred_hourly = _clamp_kraken_hourly(
                _safe_float(rel_pred_direct, default=fr_hourly)
                if rel_pred_direct is not None
                else fr_hourly
            )
        elif is_linear:
            # PF_ linear contracts report absolute USD per 1 base-coin contract per hour
            fr_hourly = _clamp_kraken_hourly(raw_fr / ref_px) if ref_px > 0.0 else 0.0
            pred_hourly = _clamp_kraken_hourly(raw_pred / ref_px) if ref_px > 0.0 else 0.0
        else:
            # PI_ inverse contracts report absolute base-coin per $1 contract per hour
            fr_hourly = _clamp_kraken_hourly(raw_fr * ref_px) if ref_px > 0.0 else 0.0
            pred_hourly = _clamp_kraken_hourly(raw_pred * ref_px) if ref_px > 0.0 else 0.0

        if is_linear:
            oi_base = oi_raw
            oi_usd = oi_raw * mark_px if mark_px > 0.0 else 0.0
        else:
            oi_usd = oi_raw
            oi_base = (oi_raw / mark_px) if mark_px > 0.0 else 0.0

        out[coin] = {
            "coin": coin,
            "symbol": symbol,
            "contract_type": "linear" if is_linear else "inverse",
            "mark_px": mark_px,
            "index_px": index_px,
            "bid_px": _safe_float(t.get("bid")),
            "ask_px": _safe_float(t.get("ask")),
            "vol_24h_usd": _safe_float(t.get("volumeQuote")),
            "oi_base": oi_base,
            "oi_usd": oi_usd,
            "raw_funding_rate": raw_fr,
            "funding_rate_hourly": fr_hourly,
            "funding_rate_8h": fr_hourly * 8.0,
            "predicted_funding_hourly": pred_hourly,
        }

    if out:
        cache_put("kraken_futures", "tickers_v2", out, ttl_sec=ttl_sec, now_ts=now, db_path=db_path)
    return out


# ── 3. DefiLlama Stablecoin Liquidity (Reused) ────────────────────────────

def get_stablecoin_liquidity(
    *,
    flow_fetcher: Optional[Callable[[], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Reuse `src.crypto.data_fetching.get_aggregated_stablecoin_flow` with regime label."""
    if flow_fetcher is None:
        from src.crypto.data_fetching import get_aggregated_stablecoin_flow

        raw = get_aggregated_stablecoin_flow()
    else:
        raw = flow_fetcher()

    raw = raw if isinstance(raw, dict) else {}
    combined_z = raw.get("combined_z")
    combined_pct_7d = raw.get("combined_pct_7d")
    raw_snap = raw.get("snapshot")
    snapshot: Dict[str, Any] = raw_snap if isinstance(raw_snap, dict) else {}

    if combined_z is None:
        regime = "UNKNOWN"
    elif float(combined_z) >= 0.5:
        regime = "EXPANDING"
    elif float(combined_z) <= -0.5:
        regime = "CONTRACTING"
    else:
        regime = "NEUTRAL"

    return {
        "combined_z": float(combined_z) if combined_z is not None else None,
        "combined_pct_7d": float(combined_pct_7d) if combined_pct_7d is not None else None,
        "usdt_circulating_usd": _safe_float((snapshot.get("USDT") or {}).get("circulating")),
        "usdc_circulating_usd": _safe_float((snapshot.get("USDC") or {}).get("circulating")),
        "regime": regime,
        "raw": raw,
    }


# ── 4. Alternative.me Fear & Greed Index ──────────────────────────────────

def get_fear_and_greed(
    *,
    limit: int = 30,
    ttl_sec: int = 3600,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Optional[Dict[str, Any]]:
    """Fetch cached Alternative.me Crypto Fear & Greed Index (0-100)."""
    lim = max(1, int(limit))
    now = int(now_ts if now_ts is not None else time.time())
    cache_key = f"fng_{lim}"
    cached = cache_get("fear_greed", cache_key, ttl_override=ttl_sec, now_ts=now, db_path=db_path)
    if isinstance(cached, dict) and "value" in cached:
        return cached

    getter = get_transport if get_transport is not None else _default_get
    try:
        raw = getter(_ALTERNATIVE_FNG, {"limit": lim, "format": "json"}, None, timeout)
    except Exception:
        return None
    items = raw.get("data") if isinstance(raw, dict) else None
    if not isinstance(items, list) or not items:
        return None

    history: List[Dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        val = int(_safe_float(item.get("value"), default=-1.0))
        ts = int(_safe_float(item.get("timestamp"), default=0.0))
        if 0 <= val <= 100 and ts > 0:
            history.append(
                {
                    "timestamp": ts,
                    "value": val,
                    "classification": str(item.get("value_classification") or ""),
                }
            )
    if not history:
        return None
    history.sort(key=lambda r: r["timestamp"], reverse=True)
    latest = history[0]
    vals = [int(h["value"]) for h in history]
    val_7d_ago = vals[min(7, len(vals) - 1)]

    out: Dict[str, Any] = {
        "value": latest["value"],
        "classification": latest["classification"],
        "timestamp": latest["timestamp"],
        "delta_7d": latest["value"] - val_7d_ago,
        "mean_window": sum(vals) / float(len(vals)),
        "history": history,
    }
    cache_put("fear_greed", cache_key, out, ttl_sec=ttl_sec, now_ts=now, db_path=db_path)
    return out


# ── 5. Historical OI: Native HL -> Optional Coinalyze -> Zero-Key Bybit Proxy

class OIDownloadError(RuntimeError):
    """An open-interest download stopped before the last page."""


def fetch_bybit_oi_history(
    coin: str,
    *,
    interval: str = "4h",
    days: int = 30,
    end_ms: Optional[int] = None,
    max_pages: int = 10,
    db_path: Optional[str] = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
    strict: bool = False,
) -> pd.DataFrame:
    """Zero-key Bybit v5 linear perp historical Open Interest proxy (cursor-paginated).

    A failed page ends the download quietly, or raises `OIDownloadError` (storing nothing) when `strict`.
    A symbol Bybit does not list (retCode 10001) is an empty history, not a failure.
    """
    c = canonical_coin_key(coin)
    if c in _BYBIT_IMPOSTERS:
        return pd.DataFrame(columns=["ts_ms", "oi_base", "oi_usd"])
    bybit_sym = _to_bybit_linear_symbol(c)
    bybit_iv = _BYBIT_INTERVAL_MAP.get(str(interval).lower(), "4h")
    end_t = int(end_ms if end_ms is not None else time.time() * 1000)
    start_t = end_t - max(1, int(days)) * 86_400_000
    getter = get_transport if get_transport is not None else _default_get

    dedup: Dict[int, Dict[str, Any]] = {}
    cursor: Optional[str] = None
    for _ in range(max(1, int(max_pages))):
        params: Dict[str, Any] = {
            "category": "linear",
            "symbol": bybit_sym,
            "intervalTime": bybit_iv,
            "startTime": start_t,
            "endTime": end_t,
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        try:
            raw = getter(_BYBIT_OI_URL, params, None, timeout)
        except Exception as exc:
            if strict:
                raise OIDownloadError(f"Bybit open interest for {bybit_sym}: {exc}") from exc
            break
        if not isinstance(raw, dict) or raw.get("retCode") != 0:
            if strict and not (isinstance(raw, dict) and raw.get("retCode") == 10001):
                detail = raw.get("retMsg") if isinstance(raw, dict) else "unreadable reply"
                raise OIDownloadError(f"Bybit open interest for {bybit_sym}: {detail}")
            break
        raw_result = raw.get("result")
        result: Dict[str, Any] = raw_result if isinstance(raw_result, dict) else {}
        raw_items = result.get("list")
        items: List[Any] = raw_items if isinstance(raw_items, list) else []
        if not items:
            break
        for it in items:
            if not isinstance(it, dict):
                continue
            ts = int(_safe_float(it.get("timestamp"), default=-1.0))
            oi = _safe_float(it.get("openInterest"), default=-1.0)
            if start_t <= ts <= end_t and oi >= 0.0:
                dedup[ts] = {
                    "venue": "bybit",
                    "coin": c,
                    "ts_ms": ts,
                    "oi_base": oi,
                    "oi_usd": 0.0,
                }
        next_cursor = str(result.get("nextPageCursor") or "").strip()
        if not next_cursor or next_cursor == cursor:
            break
        cursor = next_cursor

    rows = [dedup[k] for k in sorted(dedup.keys())]
    if not rows:
        return pd.DataFrame(columns=["ts_ms", "oi_base", "oi_usd"])
    if db_path is not None:
        insert_oi_snapshots(rows, venue="bybit", db_path=db_path)
    df = pd.DataFrame(rows)[["ts_ms", "oi_base", "oi_usd"]]
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def fetch_coinalyze_oi_history(
    coin: str,
    *,
    interval: str = "4h",
    days: int = 30,
    end_ms: Optional[int] = None,
    api_key: Optional[str] = None,
    convert_to_usd: bool = True,
    db_path: Optional[str] = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Optional[pd.DataFrame]:
    """Optional keyed Coinalyze aggregated perpetual OI history (`COINALYZE_API_KEY`)."""
    key = (api_key if api_key is not None else os.environ.get("COINALYZE_API_KEY", "")).strip()
    if not key:
        return None
    c = canonical_coin_key(coin)
    cz_iv = _COINALYZE_INTERVAL_MAP.get(str(interval).lower(), "4hour")
    end_sec = int((end_ms if end_ms is not None else time.time() * 1000) // 1000)
    start_sec = end_sec - max(1, int(days)) * 86_400
    sym = _to_coinalyze_symbol(c)
    getter = get_transport if get_transport is not None else _default_get

    try:
        raw = getter(
            f"{_COINALYZE_BASE}/open-interest-history",
            {
                "symbols": sym,
                "interval": cz_iv,
                "from": start_sec,
                "to": end_sec,
                "convert_to_usd": "true" if convert_to_usd else "false",
            },
            {"api_key": key},
            timeout,
        )
    except Exception:
        return None

    if not isinstance(raw, list) or not raw or not isinstance(raw[0], dict):
        return None
    hist = raw[0].get("history")
    if not isinstance(hist, list) or not hist:
        return None

    rows: List[Dict[str, Any]] = []
    for h in hist:
        if not isinstance(h, dict):
            continue
        t_sec = int(_safe_float(h.get("t"), default=-1.0))
        close_val = _safe_float(h.get("c"), default=-1.0)
        if t_sec > 0 and close_val >= 0.0:
            rows.append(
                {
                    "venue": "coinalyze",
                    "coin": c,
                    "ts_ms": t_sec * 1000,
                    "oi_base": 0.0 if convert_to_usd else close_val,
                    "oi_usd": close_val if convert_to_usd else 0.0,
                }
            )
    if not rows:
        return None
    rows.sort(key=lambda r: r["ts_ms"])
    if db_path is not None:
        insert_oi_snapshots(rows, venue="coinalyze", db_path=db_path)
    df = pd.DataFrame(rows)[["ts_ms", "oi_base", "oi_usd"]]
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def fetch_coinalyze_liquidation_history(
    coin: str,
    *,
    interval: str = "4h",
    days: int = 14,
    end_ms: Optional[int] = None,
    api_key: Optional[str] = None,
    convert_to_usd: bool = True,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Optional[pd.DataFrame]:
    """Optional keyed Coinalyze long/short liquidation cascade history (`COINALYZE_API_KEY`)."""
    key = (api_key if api_key is not None else os.environ.get("COINALYZE_API_KEY", "")).strip()
    if not key:
        return None
    c = canonical_coin_key(coin)
    cz_iv = _COINALYZE_INTERVAL_MAP.get(str(interval).lower(), "4hour")
    end_sec = int((end_ms if end_ms is not None else time.time() * 1000) // 1000)
    start_sec = end_sec - max(1, int(days)) * 86_400
    getter = get_transport if get_transport is not None else _default_get

    try:
        raw = getter(
            f"{_COINALYZE_BASE}/liquidation-history",
            {
                "symbols": _to_coinalyze_symbol(c),
                "interval": cz_iv,
                "from": start_sec,
                "to": end_sec,
                "convert_to_usd": "true" if convert_to_usd else "false",
            },
            {"api_key": key},
            timeout,
        )
    except Exception:
        return None
    if not isinstance(raw, list) or not raw or not isinstance(raw[0], dict):
        return None
    hist = raw[0].get("history")
    if not isinstance(hist, list) or not hist:
        return None

    rows: List[Dict[str, Any]] = []
    for h in hist:
        if not isinstance(h, dict):
            continue
        t_sec = int(_safe_float(h.get("t"), default=-1.0))
        if t_sec <= 0:
            continue
        long_liqs = _safe_float(h.get("l"))
        short_liqs = _safe_float(h.get("s"))
        rows.append(
            {
                "ts_ms": t_sec * 1000,
                "long_liqs": long_liqs,
                "short_liqs": short_liqs,
                "total_liqs": long_liqs + short_liqs,
            }
        )
    if not rows:
        return None
    rows.sort(key=lambda r: r["ts_ms"])
    df = pd.DataFrame(rows)
    df["timestamp"] = pd.to_datetime(df["ts_ms"], unit="ms", utc=True)
    return df.set_index("timestamp")


def get_historical_oi(
    coin: str,
    *,
    interval: str = "4h",
    days: int = 30,
    min_native_points: int = 24,
    min_native_span_hours: float = 24.0,
    end_ms: Optional[int] = None,
    coinalyze_api_key: Optional[str] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
) -> Dict[str, Any]:
    """Tiered historical OI resolver: Native HL DB -> Optional Coinalyze -> Zero-key Bybit proxy.

    Tags every response with `source` and `is_proxy` so callers never mistake a
    cross-venue OI proxy for native Hyperliquid OI.
    """
    c = canonical_coin_key(coin)
    end_t = int(end_ms if end_ms is not None else time.time() * 1000)
    start_t = end_t - max(1, int(days)) * 86_400_000

    native_df = load_oi_snapshots(c, venue="hyperliquid", start_ms=start_t, end_ms=end_t, db_path=db_path)
    native_span_h = (
        (float(native_df["ts_ms"].max()) - float(native_df["ts_ms"].min())) / 3_600_000.0
        if len(native_df) >= 2
        else 0.0
    )
    # Point count alone is not history: 24 scans in one hour say nothing about a 4h-24h change
    if len(native_df) >= int(min_native_points) and native_span_h >= float(min_native_span_hours):
        return {
            "coin": c,
            "source": "hyperliquid",
            "is_proxy": False,
            "points": len(native_df),
            "df": native_df,
        }

    cz_df = fetch_coinalyze_oi_history(
        c,
        interval=interval,
        days=days,
        end_ms=end_t,
        api_key=coinalyze_api_key,
        db_path=db_path,
        get_transport=get_transport,
    )
    if cz_df is not None and not cz_df.empty:
        return {
            "coin": c,
            "source": "coinalyze",
            "is_proxy": True,
            "points": len(cz_df),
            "df": cz_df,
        }

    bybit_df = fetch_bybit_oi_history(
        c,
        interval=interval,
        days=days,
        end_ms=end_t,
        db_path=db_path,
        get_transport=get_transport,
    )
    if not bybit_df.empty:
        return {
            "coin": c,
            "source": "bybit_proxy",
            "is_proxy": True,
            "points": len(bybit_df),
            "df": bybit_df,
        }

    # Fall back to whatever partial native HL snapshots exist
    return {
        "coin": c,
        "source": "hyperliquid_partial" if not native_df.empty else "unavailable",
        "is_proxy": False,
        "points": len(native_df),
        "df": native_df,
    }


# ── 6. Optional Keyed CoinGecko & Helius Read-Only Feeds ──────────────────

def fetch_coingecko_market_caps(
    symbols: Sequence[str],
    *,
    api_key: Optional[str] = None,
    ttl_sec: int = 3600,
    now_ts: Optional[int] = None,
    db_path: str = DEFAULT_MARKET_DB_PATH,
    get_transport: Optional[GetTransport] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Optional CoinGecko market-cap / FDV snapshot (`COINGECKO_API_KEY`)."""
    key = (api_key if api_key is not None else os.environ.get("COINGECKO_API_KEY", "")).strip()
    if not key:
        return {"available": False, "reason": "COINGECKO_API_KEY not configured", "coins": {}}

    wanted = {str(s).strip().upper() for s in symbols if str(s).strip()}
    now = int(now_ts if now_ts is not None else time.time())
    cached = cache_get("coingecko", "top250_markets", ttl_override=ttl_sec, now_ts=now, db_path=db_path)
    if not isinstance(cached, dict):
        getter = get_transport if get_transport is not None else _default_get
        try:
            raw = getter(
                _COINGECKO_MARKETS,
                {"vs_currency": "usd", "order": "market_cap_desc", "per_page": 250, "page": 1},
                {"x-cg-demo-api-key": key},
                timeout,
            )
        except Exception as exc:
            return {"available": False, "reason": str(exc), "coins": {}}
        if not isinstance(raw, list):
            return {"available": False, "reason": "Unexpected CoinGecko payload", "coins": {}}
        cached = {}
        for row in raw:
            if not isinstance(row, dict):
                continue
            sym = str(row.get("symbol") or "").strip().upper()
            if not sym or sym in cached:
                continue
            cached[sym] = {
                "symbol": sym,
                "id": str(row.get("id") or ""),
                "market_cap_usd": _safe_float(row.get("market_cap")),
                "fdv_usd": _safe_float(row.get("fully_diluted_valuation")),
                "market_cap_rank": int(_safe_float(row.get("market_cap_rank"), default=0.0)),
                "price_usd": _safe_float(row.get("current_price")),
            }
        cache_put("coingecko", "top250_markets", cached, ttl_sec=ttl_sec, now_ts=now, db_path=db_path)

    filtered = {k: v for k, v in cached.items() if (not wanted or k in wanted)}
    return {"available": True, "coins": filtered}


def fetch_helius_solana_balances(
    solana_address: str,
    *,
    api_key: Optional[str] = None,
    post_transport: Optional[PostTransport] = None,
    timeout: float = 15.0,
) -> Dict[str, Any]:
    """Optional read-only Phantom Solana SOL + SPL balances via Helius RPC (`HELIUS_API_KEY`).

    Validates `solana_address` as a 32-byte public key first; never accepts private keys.
    """
    pubkey = validate_solana_address(solana_address)
    key = (api_key if api_key is not None else os.environ.get("HELIUS_API_KEY", "")).strip()
    if not key:
        return {
            "available": False,
            "address": pubkey,
            "reason": "HELIUS_API_KEY not configured",
            "sol_balance": None,
            "spl_tokens": [],
        }

    poster = post_transport if post_transport is not None else _default_post
    rpc_url = f"{_HELIUS_RPC_BASE}?api-key={key}"
    try:
        bal_resp = poster(
            rpc_url,
            {"jsonrpc": "2.0", "id": 1, "method": "getBalance", "params": [pubkey]},
            None,
            timeout,
        )
        lamports = _safe_float(((bal_resp or {}).get("result") or {}).get("value"))
        sol_balance = lamports / 1e9

        tok_resp = poster(
            rpc_url,
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "getTokenAccountsByOwner",
                "params": [
                    pubkey,
                    {"programId": "TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA"},
                    {"encoding": "jsonParsed"},
                ],
            },
            None,
            timeout,
        )
    except Exception as exc:
        return {
            "available": False,
            "address": pubkey,
            "reason": str(exc),
            "sol_balance": None,
            "spl_tokens": [],
        }

    spl_tokens: List[Dict[str, Any]] = []
    accounts = ((tok_resp or {}).get("result") or {}).get("value") or []
    for acct in accounts:
        info = (((acct or {}).get("account") or {}).get("data") or {}).get("parsed", {}).get("info") or {}
        tok_amt = info.get("tokenAmount") or {}
        ui_amt = _safe_float(tok_amt.get("uiAmount"))
        if ui_amt <= 0.0:
            continue
        spl_tokens.append(
            {
                "mint": str(info.get("mint") or ""),
                "amount": ui_amt,
                "decimals": int(_safe_float(tok_amt.get("decimals"), default=0.0)),
            }
        )

    return {
        "available": True,
        "address": pubkey,
        "sol_balance": sol_balance,
        "spl_tokens": spl_tokens,
    }
