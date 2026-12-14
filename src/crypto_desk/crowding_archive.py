"""Nightly zero-key crypto crowding, microstructure, Deribit surface, ETF flow & tail-plumbing archive.

Stores append-only daily UTC snapshots for BTC, ETH and SOL in `data/crypto_crowding_archive.db`.
Every feed is zero-key, independently try/except-wrapped, and accepts injectable HTTP transports
for deterministic offline tests. Missing feeds stay NULL (never interpolated or treated as zero).
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import re
import sqlite3
import sys
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path

DEFAULT_DB = "data/crypto_crowding_archive.db"
COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL")
OTHER_VENUES = 2     # Kraken Futures and Bybit
TIMEOUT_S = 12

HL_INFO_URL = "https://api.hyperliquid.xyz/info"
KRAKEN_TICKERS_URL = "https://futures.kraken.com/derivatives/api/v3/tickers"
BYBIT_TICKERS_URL = "https://api.bybit.com/v5/market/tickers?category=linear"
DERIBIT_BOOK_URL = "https://www.deribit.com/api/v2/public/get_book_summary_by_currency?currency={coin}&kind=option"
DERIBIT_DVOL_URL = (
    "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    "?currency={coin}&start_timestamp={start_ms}&end_timestamp={end_ms}&resolution=3600"
)
COINBASE_SPOT_URL = "https://api.exchange.coinbase.com/products/{coin}-USD/ticker"
BINANCE_SPOT_URL = "https://api.binance.com/api/v3/ticker/price?symbol={coin}USDT"
DEFILLAMA_STABLES_URL = "https://stablecoins.llama.fi/stablecoins?includePrices=true"
MEMPOOL_FEES_URL = "https://mempool.space/api/v1/fees/recommended"
FARSIDE_BTC_URL = "https://farside.co.uk/btc/"
FARSIDE_ETH_URL = "https://farside.co.uk/eth/"
STOOQ_DAILY_URL = "https://stooq.com/q/d/l/?s={ticker}&i=d"
YAHOO_CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{symbol}?range=6mo&interval=1d"
CBOE_VIX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv"
EQUITY_MACRO_SYMBOLS: Tuple[str, ...] = ("QQQ", "SPY", "VIX")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS crypto_daily_snapshot (
    snap_date TEXT NOT NULL,
    coin TEXT NOT NULL,
    spot_px REAL,
    hl_funding_hr REAL,
    hl_funding_ann REAL,
    hl_pred_funding_hr REAL,
    hl_oi_usd REAL,
    hl_day_vol_usd REAL,
    hl_oi_vol_ratio REAL,
    hl_mark_oracle_bps REAL,
    cross_venue_funding_spread_ann REAL,
    hl_bid_20_usd REAL,
    hl_ask_20_usd REAL,
    hl_depth_20_usd REAL,
    hl_imb_20 REAL,
    deribit_dvol REAL,
    deribit_iv_7d REAL,
    deribit_iv_30d REAL,
    deribit_term_slope REAL,
    deribit_rr_25d REAL,
    days_to_deribit_expiry INTEGER,
    deribit_quarterly_soon INTEGER,
    etf_net_flow_usd_m REAL,
    coinbase_premium_bps REAL,
    stablecoin_max_depeg_bps REAL,
    worst_stablecoin TEXT,
    chain_fee_metric REAL,
    chain_congestion_flag INTEGER,
    raw_json TEXT,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (snap_date, coin)
);
CREATE INDEX IF NOT EXISTS idx_crypto_snap_coin_date
    ON crypto_daily_snapshot (coin, snap_date DESC);

CREATE TABLE IF NOT EXISTS etf_daily_flow (
    flow_date TEXT NOT NULL,
    coin TEXT NOT NULL,
    net_flow_usd_m REAL NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (flow_date, coin)
);
CREATE INDEX IF NOT EXISTS idx_etf_flow_coin_date
    ON etf_daily_flow (coin, flow_date DESC);

CREATE TABLE IF NOT EXISTS equity_macro_daily (
    trade_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    close REAL NOT NULL,
    fetched_at TEXT NOT NULL,
    PRIMARY KEY (trade_date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_eq_macro_sym_date
    ON equity_macro_daily (symbol, trade_date DESC);
"""

GetJson = Callable[[str], Any]
PostJson = Callable[[str, Mapping[str, Any]], Any]
GetText = Callable[[str], str]


def ensure_db(db_path: Optional[str] = None) -> str:
    path = Path(db_path or repo_path(DEFAULT_DB))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as con, con:
        con.executescript(_SCHEMA)
    return str(path)


def _ok(v: Any) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))


def _default_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "options-crypto-desk/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _default_get_json(url: str) -> Any:
    return json.loads(_default_get_text(url))


def _default_post_json(url: str, payload: Mapping[str, Any]) -> Any:
    body = json.dumps(dict(payload)).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json", "User-Agent": "options-crypto-desk/1.0"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return json.loads(resp.read().decode("utf-8", errors="replace"))


def next_deribit_monthly_expiry(asof: dt.date) -> Tuple[dt.date, bool]:
    """Next Deribit monthly expiry (last Friday of the month, 08:00 UTC) and whether it is quarterly."""
    y, m = asof.year, asof.month
    for _ in range(3):
        next_m = dt.date(y + (m // 12), (m % 12) + 1, 1)
        last_day = next_m - dt.timedelta(days=1)
        offset = (last_day.weekday() - 4) % 7
        last_fri = last_day - dt.timedelta(days=offset)
        if last_fri >= asof:
            return last_fri, (last_fri.month in (3, 6, 9, 12))
        y, m = next_m.year, next_m.month
    return asof, False


def parse_hl_l2_depth(book: Mapping[str, Any], band_pct: float = 0.02) -> Dict[str, Optional[float]]:
    """Compute ±`band_pct` USD bid/ask depth and imbalance from a Hyperliquid `l2Book` response."""
    levels = book.get("levels")
    if not isinstance(levels, list) or len(levels) < 2:
        return {"bid_usd": None, "ask_usd": None, "depth_usd": None, "imb": None}
    bids, asks = levels[0], levels[1]
    if not bids or not asks:
        return {"bid_usd": None, "ask_usd": None, "depth_usd": None, "imb": None}
    try:
        best_bid = float(bids[0]["px"])
        best_ask = float(asks[0]["px"])
    except (KeyError, TypeError, ValueError):
        return {"bid_usd": None, "ask_usd": None, "depth_usd": None, "imb": None}
    mid = 0.5 * (best_bid + best_ask)
    if mid <= 0:
        return {"bid_usd": None, "ask_usd": None, "depth_usd": None, "imb": None}
    lo, hi = mid * (1.0 - band_pct), mid * (1.0 + band_pct)
    bid_usd = sum(
        float(lv["px"]) * float(lv["sz"]) for lv in bids
        if float(lv["px"]) >= lo
    )
    ask_usd = sum(
        float(lv["px"]) * float(lv["sz"]) for lv in asks
        if float(lv["px"]) <= hi
    )
    total = bid_usd + ask_usd
    imb = (bid_usd - ask_usd) / total if total > 0 else 0.0
    return {
        "bid_usd": round(bid_usd, 2),
        "ask_usd": round(ask_usd, 2),
        "depth_usd": round(total, 2),
        "imb": round(imb, 4),
    }


_DERIBIT_INSTR_RE = re.compile(r"^[A-Z]+-(\d{1,2}[A-Z]{3}\d{2})-(\d+(?:\.\d+)?)-([CP])$")


def parse_deribit_surface(
    summaries: Sequence[Mapping[str, Any]],
    asof: dt.date,
) -> Dict[str, Optional[float]]:
    """Extract 7d/30d ATM mark IV, term slope, and approximate 25d put-call skew from Deribit summaries."""
    by_dte: Dict[int, List[Tuple[float, float, float, str]]] = {}
    for row in summaries:
        name = str(row.get("instrument_name") or "")
        m = _DERIBIT_INSTR_RE.match(name)
        if not m:
            continue
        exp_s, k_s, cp = m.group(1), m.group(2), m.group(3)
        try:
            exp = dt.datetime.strptime(exp_s, "%d%b%y").date()
            strike = float(k_s)
            iv = float(row.get("mark_iv") or 0)
            und = float(row.get("underlying_price") or 0)
        except (ValueError, TypeError):
            continue
        dte = (exp - asof).days
        if dte < 2 or iv <= 0 or und <= 0:
            continue
        iv_dec = iv / 100.0 if iv > 3.0 else iv
        by_dte.setdefault(dte, []).append((strike, iv_dec, und, cp))

    if not by_dte:
        return {"iv_7d": None, "iv_30d": None, "term_slope": None, "rr_25d": None}

    def _atm_iv_for_bucket(lo_d: int, hi_d: int, target: int) -> Tuple[Optional[int], Optional[float]]:
        cands = [d for d in by_dte if lo_d <= d <= hi_d]
        if not cands:
            return None, None
        best_d = min(cands, key=lambda d: (abs(d - target), d))
        pts = by_dte[best_d]
        und = float(np.median([p[2] for p in pts]))
        nearest_k = min({p[0] for p in pts}, key=lambda k: abs(k - und))
        ivs = [p[1] for p in pts if p[0] == nearest_k]
        return best_d, (round(float(np.mean(ivs)), 5) if ivs else None)

    _, iv_7d = _atm_iv_for_bucket(3, 14, 7)
    d30, iv_30d = _atm_iv_for_bucket(15, 50, 30)
    term_slope = round(iv_7d - iv_30d, 5) if (iv_7d is not None and iv_30d is not None) else None

    # Approximate 25-delta risk reversal (~10% OTM call IV minus ~10% OTM put IV at ~30d expiry).
    rr_25d: Optional[float] = None
    if d30 is not None and iv_30d is not None:
        pts = by_dte[d30]
        und = float(np.median([p[2] for p in pts]))
        sig_t = iv_30d * math.sqrt(d30 / 365.0)
        target_call_k = und * math.exp(0.674 * sig_t)
        target_put_k = und * math.exp(-0.674 * sig_t)
        calls = [p for p in pts if p[3] == "C" and p[0] >= und]
        puts = [p for p in pts if p[3] == "P" and p[0] <= und]
        if calls and puts:
            c25 = min(calls, key=lambda p: abs(p[0] - target_call_k))
            p25 = min(puts, key=lambda p: abs(p[0] - target_put_k))
            rr_25d = round(c25[1] - p25[1], 5)

    return {"iv_7d": iv_7d, "iv_30d": iv_30d, "term_slope": term_slope, "rr_25d": rr_25d}


def parse_stablecoin_depeg(payload: Mapping[str, Any]) -> Tuple[Optional[float], Optional[str]]:
    """Max absolute peg deviation in bps across USDT, USDC, USDe from DefiLlama `/stablecoins`."""
    assets = payload.get("peggedAssets")
    if not isinstance(assets, list):
        return None, None
    watched = {"USDT", "USDC", "USDE"}
    worst_bps: Optional[float] = None
    worst_sym: Optional[str] = None
    for item in assets:
        sym = str(item.get("symbol") or "").upper()
        if sym not in watched:
            continue
        px = item.get("price")
        if _ok(px) and float(px) > 0:
            bps = abs(float(px) - 1.0) * 10_000.0
            if worst_bps is None or bps > worst_bps:
                worst_bps = round(bps, 2)
                worst_sym = sym
    return worst_bps, worst_sym


def _parse_iso_date(raw: str) -> Optional[str]:
    s = raw.strip()
    for fmt in ("%Y-%m-%d", "%d %b %Y", "%m/%d/%Y"):
        try:
            return dt.datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    return None


def parse_farside_recent_totals(html: str, limit: int = 15) -> List[Tuple[str, float]]:
    """Extract up to `limit` most recent `(YYYY-MM-DD, net_flow_usd_m)` rows from a Farside ETF table (newest first)."""
    if not html or limit <= 0:
        return []
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", html, flags=re.IGNORECASE | re.DOTALL)
    out: List[Tuple[str, float]] = []
    seen: set[str] = set()
    for row in reversed(rows):
        cells = [re.sub(r"<[^>]+>", "", c).strip() for c in re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", row, flags=re.I | re.S)]
        if len(cells) < 3:
            continue
        first = cells[0]
        if not re.match(r"^(\d{1,2}\s+[A-Za-z]{3}\s+\d{4}|\d{4}-\d{2}-\d{2})$", first):
            continue
        iso = _parse_iso_date(first)
        if iso is None or iso in seen:
            continue
        total_raw = cells[-1].replace(",", "").strip()
        if total_raw in ("", "-"):
            continue
        if total_raw == "0.0":
            seen.add(iso)
            out.append((iso, 0.0))
        else:
            neg = total_raw.startswith("(") and total_raw.endswith(")")
            cleaned = total_raw.strip("()")
            try:
                val = float(cleaned)
            except ValueError:
                continue
            if not math.isfinite(val):
                continue
            seen.add(iso)
            out.append((iso, round(-val if neg else val, 2)))
        if len(out) >= limit:
            break
    out.sort(key=lambda r: r[0], reverse=True)
    return out


def parse_farside_latest_total(html: str) -> Optional[float]:
    """Extract the most recent daily total net flow ($M) from a Farside ETF flow table."""
    recent = parse_farside_recent_totals(html, limit=1)
    return recent[0][1] if recent else None


def parse_stooq_daily_csv(raw: str, limit: int = 120) -> List[Tuple[str, float]]:
    """Parse Stooq daily CSV (`Date,Open,High,Low,Close,...`) into newest-first `(YYYY-MM-DD, close)` rows."""
    if not raw or "Close" not in raw:
        return []
    by_date: Dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(raw)):
        d_raw = row.get("Date") or row.get("DATE") or ""
        c_raw = row.get("Close") or row.get("CLOSE") or ""
        iso = _parse_iso_date(str(d_raw))
        if iso is None or not str(c_raw).strip():
            continue
        try:
            val = float(c_raw)
        except ValueError:
            continue
        if math.isfinite(val) and val > 0.0:
            by_date[iso] = round(val, 4)
    ordered = sorted(by_date.items(), key=lambda kv: kv[0], reverse=True)
    return ordered[: max(0, int(limit))]


def parse_cboe_vix_csv(raw: str, limit: int = 120) -> List[Tuple[str, float]]:
    """Parse CBOE VIX history CSV (`DATE,OPEN,HIGH,LOW,CLOSE`) into newest-first `(YYYY-MM-DD, close)` rows."""
    if not raw or "CLOSE" not in raw.upper():
        return []
    by_date: Dict[str, float] = {}
    for row in csv.DictReader(io.StringIO(raw)):
        d_raw = row.get("DATE") or row.get("Date") or row.get("date") or ""
        c_raw = row.get("CLOSE") or row.get("Close") or row.get("close") or ""
        iso = _parse_iso_date(str(d_raw))
        if iso is None or str(c_raw).strip() in ("", "."):
            continue
        try:
            val = float(c_raw)
        except ValueError:
            continue
        if math.isfinite(val) and val > 0.0:
            by_date[iso] = round(val, 4)
    ordered = sorted(by_date.items(), key=lambda kv: kv[0], reverse=True)
    return ordered[: max(0, int(limit))]


def parse_yahoo_chart_closes(payload: Mapping[str, Any], limit: int = 120) -> List[Tuple[str, float]]:
    """Parse Yahoo Finance v8 chart JSON into newest-first `(YYYY-MM-DD, close)` rows."""
    results = ((payload.get("chart") or {}).get("result") or []) if isinstance(payload, Mapping) else []
    if not isinstance(results, list) or not results or not isinstance(results[0], Mapping):
        return []
    r0 = results[0]
    ts_list = r0.get("timestamp")
    quote_list = ((r0.get("indicators") or {}).get("quote") or [])
    if not isinstance(ts_list, list) or not isinstance(quote_list, list) or not quote_list:
        return []
    closes = quote_list[0].get("close") if isinstance(quote_list[0], Mapping) else None
    if not isinstance(closes, list):
        return []
    by_date: Dict[str, float] = {}
    for ts, px in zip(ts_list, closes):
        if not _ok(ts) or not _ok(px) or float(px) <= 0.0:
            continue
        iso = dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).date().isoformat()
        by_date[iso] = round(float(px), 4)
    ordered = sorted(by_date.items(), key=lambda kv: kv[0], reverse=True)
    return ordered[: max(0, int(limit))]


def _fetch_equity_macro_closes(
    asof: dt.date,
    get_text: GetText,
    get_json: GetJson,
    limit: int = 120,
) -> Dict[str, List[Tuple[str, float]]]:
    """Best-effort zero-key daily closes for QQQ, SPY and VIX strictly up to `asof`."""
    cutoff = asof.isoformat()
    out: Dict[str, List[Tuple[str, float]]] = {}
    for sym, stooq_ticker in (("QQQ", "qqq.us"), ("SPY", "spy.us")):
        rows: List[Tuple[str, float]] = []
        try:
            rows = parse_stooq_daily_csv(get_text(STOOQ_DAILY_URL.format(ticker=stooq_ticker)), limit=limit)
        except Exception:  # noqa: BLE001
            rows = []
        if not rows:
            try:
                payload = get_json(YAHOO_CHART_URL.format(symbol=sym))
                if isinstance(payload, Mapping):
                    rows = parse_yahoo_chart_closes(payload, limit=limit)
            except Exception:  # noqa: BLE001
                rows = []
        filtered = [(d, px) for d, px in rows if d <= cutoff]
        if filtered:
            out[sym] = filtered
    try:
        vix_rows = parse_cboe_vix_csv(get_text(CBOE_VIX_URL), limit=limit)
        filtered_vix = [(d, px) for d, px in vix_rows if d <= cutoff]
        if filtered_vix:
            out["VIX"] = filtered_vix
    except Exception:  # noqa: BLE001
        pass
    return out


def _fetch_hl_state(post_json: PostJson) -> Tuple[Dict[str, Dict[str, Any]], Dict[str, float]]:
    ctxs_by_coin: Dict[str, Dict[str, Any]] = {}
    pred_by_coin: Dict[str, float] = {}
    try:
        resp = post_json(HL_INFO_URL, {"type": "metaAndAssetCtxs"})
        if isinstance(resp, list) and len(resp) >= 2:
            universe = resp[0].get("universe", [])
            ctxs = resp[1]
            for meta, ctx in zip(universe, ctxs):
                name = str(meta.get("name") or "").upper()
                if name in COINS:
                    ctxs_by_coin[name] = ctx
    except Exception:  # noqa: BLE001
        pass
    try:
        preds = post_json(HL_INFO_URL, {"type": "predictedFundings"})
        if isinstance(preds, list):
            for entry in preds:
                if not isinstance(entry, list) or len(entry) < 2:
                    continue
                coin = str(entry[0]).upper()
                if coin not in COINS or not isinstance(entry[1], list):
                    continue
                for venue_item in entry[1]:
                    if isinstance(venue_item, list) and len(venue_item) >= 2 and str(venue_item[0]) == "HlPerp":
                        rate = (venue_item[1] or {}).get("fundingRate")
                        if rate is not None:
                            pred_by_coin[coin] = float(rate)
    except Exception:  # noqa: BLE001
        pass
    return ctxs_by_coin, pred_by_coin


def _fetch_cross_venue_funding_ann(get_json: GetJson) -> Dict[str, List[float]]:
    """Annualized perp funding rates from Kraken Futures & Bybit public endpoints."""
    rates: Dict[str, List[float]] = {c: [] for c in COINS}
    try:
        kr = get_json(KRAKEN_TICKERS_URL)
        kr_map = {"PF_XBTUSD": "BTC", "PF_ETHUSD": "ETH", "PF_SOLUSD": "SOL"}
        for tk in kr.get("tickers", []) if isinstance(kr, Mapping) else []:
            coin = kr_map.get(str(tk.get("symbol") or "").upper())
            if coin and _ok(tk.get("fundingRate")):
                rates[coin].append(float(tk["fundingRate"]) * 24.0 * 365.0)
    except Exception:  # noqa: BLE001
        pass
    try:
        bb = get_json(BYBIT_TICKERS_URL)
        bb_map = {"BTCUSDT": "BTC", "ETHUSDT": "ETH", "SOLUSDT": "SOL"}
        for tk in ((bb.get("result") or {}).get("list") or []) if isinstance(bb, Mapping) else []:
            coin = bb_map.get(str(tk.get("symbol") or "").upper())
            if coin and tk.get("fundingRate") not in (None, ""):
                # Bybit funding is 8-hourly (3x/day).
                rates[coin].append(float(tk["fundingRate"]) * 3.0 * 365.0)
    except Exception:  # noqa: BLE001
        pass
    return rates


def record(
    snap_date: Optional[str] = None,
    *,
    db_path: Optional[str] = None,
    coins: Sequence[str] = COINS,
    get_json: Optional[GetJson] = None,
    post_json: Optional[PostJson] = None,
    get_text: Optional[GetText] = None,
) -> Dict[str, Any]:
    """Capture one daily UTC crowding/microstructure/surface snapshot for BTC, ETH and SOL."""
    day = snap_date or dt.datetime.now(dt.timezone.utc).date().isoformat()
    asof = dt.date.fromisoformat(day)
    out_db = ensure_db(db_path)
    gjson = get_json or _default_get_json
    pjson = post_json or _default_post_json
    gtext = get_text or _default_get_text

    hl_ctxs, hl_preds = _fetch_hl_state(pjson)
    cross_ann = _fetch_cross_venue_funding_ann(gjson)
    next_exp, is_qtr = next_deribit_monthly_expiry(asof)
    days_to_exp = (next_exp - asof).days
    qtr_soon = int(is_qtr and days_to_exp <= 7)

    # Shared macro-crypto plumbing (stablecoins + BTC mempool).
    depeg_bps: Optional[float] = None
    worst_stable: Optional[str] = None
    try:
        st_payload = gjson(DEFILLAMA_STABLES_URL)
        if isinstance(st_payload, Mapping):
            depeg_bps, worst_stable = parse_stablecoin_depeg(st_payload)
    except Exception:  # noqa: BLE001
        pass

    btc_fee_satvb: Optional[float] = None
    try:
        mp = gjson(MEMPOOL_FEES_URL)
        if isinstance(mp, Mapping) and _ok(mp.get("fastestFee")):
            btc_fee_satvb = float(mp["fastestFee"])
    except Exception:  # noqa: BLE001
        pass

    etf_flows: Dict[str, Optional[float]] = {}
    etf_history_rows: List[Tuple[str, str, float, str]] = []
    fetched_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    for etf_coin, url in (("BTC", FARSIDE_BTC_URL), ("ETH", FARSIDE_ETH_URL)):
        if etf_coin in [c.upper() for c in coins]:
            try:
                recent = [r for r in parse_farside_recent_totals(gtext(url), limit=20) if r[0] <= day]
                etf_flows[etf_coin] = recent[0][1] if recent else None
                for flow_date, val in recent:
                    etf_history_rows.append((flow_date, etf_coin, val, fetched_at))
            except Exception:  # noqa: BLE001
                etf_flows[etf_coin] = None

    eq_macro = _fetch_equity_macro_closes(asof, gtext, gjson, limit=120)
    eq_rows_to_write: List[Tuple[str, str, float, str]] = [
        (trade_date, sym, close_px, fetched_at)
        for sym, series in eq_macro.items()
        for trade_date, close_px in series
    ]

    written = 0
    rows_to_write: List[Tuple[Any, ...]] = []

    for raw_coin in coins:
        coin = raw_coin.upper()
        ctx = hl_ctxs.get(coin, {})
        mark_px = float(ctx["markPx"]) if ctx.get("markPx") not in (None, "") else None
        oracle_px = float(ctx["oraclePx"]) if ctx.get("oraclePx") not in (None, "") else None
        spot_px = oracle_px or mark_px
        hl_fund_hr = float(ctx["funding"]) if ctx.get("funding") not in (None, "") else None
        hl_fund_ann = round(hl_fund_hr * 24.0 * 365.0, 5) if hl_fund_hr is not None else None
        hl_pred_hr = hl_preds.get(coin)
        oi_base = float(ctx["openInterest"]) if ctx.get("openInterest") not in (None, "") else None
        hl_oi_usd = round(oi_base * spot_px, 2) if (oi_base is not None and spot_px) else None
        hl_day_vol = float(ctx["dayNtlVlm"]) if ctx.get("dayNtlVlm") not in (None, "") else None
        hl_oi_vol = round(hl_oi_usd / hl_day_vol, 4) if (hl_oi_usd and hl_day_vol and hl_day_vol > 0) else None
        mark_oracle_bps = (
            round(((mark_px - oracle_px) / oracle_px) * 10_000.0, 2)
            if (mark_px and oracle_px and oracle_px > 0) else None
        )

        # Cross-venue funding spread (Hyperliquid minus median of other venues, annualized). Blank unless every venue
        # answered: the median of fewer is a different measure (Bybit refuses US servers).
        other_rates = cross_ann.get(coin, [])
        cv_spread = (
            round(hl_fund_ann - float(np.median(other_rates)), 5)
            if (hl_fund_ann is not None and len(other_rates) == OTHER_VENUES) else None
        )

        # Hyperliquid ±2% L2 orderbook depth.
        depth: Dict[str, Optional[float]] = {"bid_usd": None, "ask_usd": None, "depth_usd": None, "imb": None}
        try:
            book = pjson(HL_INFO_URL, {"type": "l2Book", "coin": coin})
            if isinstance(book, Mapping):
                depth = parse_hl_l2_depth(book, band_pct=0.02)
        except Exception:  # noqa: BLE001
            pass

        # Deribit options surface (BTC & ETH natively; SOL if listed).
        dvol: Optional[float] = None
        surf: Dict[str, Optional[float]] = {"iv_7d": None, "iv_30d": None, "term_slope": None, "rr_25d": None}
        if coin in ("BTC", "ETH"):
            try:
                end_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
                start_ms = end_ms - 6 * 3600 * 1000
                dv = gjson(DERIBIT_DVOL_URL.format(coin=coin, start_ms=start_ms, end_ms=end_ms))
                pts = ((dv.get("result") or {}).get("data") or []) if isinstance(dv, Mapping) else []
                if pts and len(pts[-1]) >= 5:
                    dvol = round(float(pts[-1][4]), 2)
            except Exception:  # noqa: BLE001
                pass
            try:
                bk = gjson(DERIBIT_BOOK_URL.format(coin=coin))
                res = bk.get("result") if isinstance(bk, Mapping) else None
                if isinstance(res, list):
                    surf = parse_deribit_surface(res, asof)
            except Exception:  # noqa: BLE001
                pass

        # Coinbase spot premium vs. Binance spot.
        cb_prem_bps: Optional[float] = None
        try:
            cb = gjson(COINBASE_SPOT_URL.format(coin=coin))
            bn = gjson(BINANCE_SPOT_URL.format(coin=coin))
            cb_px = float(cb["price"]) if isinstance(cb, Mapping) and cb.get("price") else None
            bn_px = float(bn["price"]) if isinstance(bn, Mapping) and bn.get("price") else None
            if cb_px and bn_px and bn_px > 0:
                cb_prem_bps = round(((cb_px - bn_px) / bn_px) * 10_000.0, 2)
        except Exception:  # noqa: BLE001
            pass

        chain_fee = btc_fee_satvb if coin == "BTC" else None
        congestion_flag = int(chain_fee is not None and chain_fee >= 50.0) if coin == "BTC" else None

        rows_to_write.append((
            day, coin, spot_px, hl_fund_hr, hl_fund_ann, hl_pred_hr,
            hl_oi_usd, hl_day_vol, hl_oi_vol, mark_oracle_bps, cv_spread,
            depth["bid_usd"], depth["ask_usd"], depth["depth_usd"], depth["imb"],
            dvol, surf["iv_7d"], surf["iv_30d"], surf["term_slope"], surf["rr_25d"],
            days_to_exp, qtr_soon, etf_flows.get(coin), cb_prem_bps,
            depeg_bps, worst_stable, chain_fee, congestion_flag,
            json.dumps({"other_funding_ann": other_rates}, sort_keys=True),
            fetched_at,
        ))
        written += 1

    with closing(sqlite3.connect(out_db)) as con, con:
        con.executemany(
            "INSERT OR REPLACE INTO crypto_daily_snapshot VALUES ("
            + ",".join(["?"] * 30) + ")",
            rows_to_write,
        )
        if etf_history_rows:
            con.executemany(
                "INSERT OR REPLACE INTO etf_daily_flow VALUES (?,?,?,?)",
                etf_history_rows,
            )
        if eq_rows_to_write:
            con.executemany(
                "INSERT OR REPLACE INTO equity_macro_daily VALUES (?,?,?,?)",
                eq_rows_to_write,
            )

    return {
        "snap_date": day,
        "coins_written": written,
        "depeg_bps": depeg_bps,
        "etf_rows_written": len(etf_history_rows),
        "equity_rows_written": len(eq_rows_to_write),
    }


def load_coin_history(
    coin: str,
    *,
    db_path: Optional[str] = None,
    limit: int = 90,
) -> List[Dict[str, Any]]:
    path = Path(db_path or repo_path(DEFAULT_DB))
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            cur = con.execute(
                "SELECT * FROM crypto_daily_snapshot WHERE coin = ? ORDER BY snap_date DESC LIMIT ?",
                (coin.upper(), int(limit)),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        except sqlite3.Error:
            return []


def load_etf_flow_history(
    coin: str,
    *,
    db_path: Optional[str] = None,
    limit: int = 30,
) -> List[Dict[str, Any]]:
    """Load newest-first daily US spot ETF net flows (`flow_date`, `coin`, `net_flow_usd_m`)."""
    path = Path(db_path or repo_path(DEFAULT_DB))
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            cur = con.execute(
                "SELECT flow_date, coin, net_flow_usd_m, fetched_at FROM etf_daily_flow "
                "WHERE coin = ? ORDER BY flow_date DESC LIMIT ?",
                (coin.upper(), int(limit)),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        except sqlite3.Error:
            return []


def load_equity_macro_history(
    symbol: str,
    *,
    db_path: Optional[str] = None,
    limit: int = 120,
) -> List[Dict[str, Any]]:
    """Load newest-first daily equity/VIX closes (`trade_date`, `symbol`, `close`) from the crypto archive."""
    path = Path(db_path or repo_path(DEFAULT_DB))
    if not path.is_file():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            cur = con.execute(
                "SELECT trade_date, symbol, close, fetched_at FROM equity_macro_daily "
                "WHERE symbol = ? ORDER BY trade_date DESC LIMIT ?",
                (symbol.upper(), int(limit)),
            )
            cols = [d[0] for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
        except sqlite3.Error:
            return []


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    snap = args[0] if args else None
    print(json.dumps(record(snap_date=snap), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
