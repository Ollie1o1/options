"""Nightly equity vol-structure, credit-stress, macro-uncertainty & chain-structure archive.

Replaces overwrite-only single-day snapshots with an append-only SQLite store
(`data/vol_context_archive.db`) so point-in-time market stress and chain microstructure
history accrue cleanly for Odds warnings now (UNCHECKED / CONTEXT) and future studies:

1. `market_vol_daily`:
   - CBOE volatility structure: VIX9D, VIX, VIX3M, VIX6M, VVIX, SKEW
   - FRED credit & rates: HY OAS (BAMLH0A0HYM2), IG OAS (BAMLC0A0CM), DGS10, DGS2, DFF
   - Kalshi / Polymarket macro event uncertainty (normalized Shannon entropy & max prob
     for active FOMC/CPI brackets, strict two-sided spread <= 0.05 guard)
2. `symbol_chain_structure` (derived completely offline from `data/chain_archive.db`):
   - Front (~14-45d) vs. back (~60-150d) ATM IV term slope (unexplained event-vol detector)
   - Put-call parity implied stock borrow fee (real-time hard-to-borrow proxy)
   - Net dealer GEX & gamma-flip level
   - 25-delta put skew & butterfly wings
"""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import math
import sqlite3
import urllib.request
from contextlib import closing
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.odds.pop_forward import ARCHIVE_DB
from src.paths import repo_path

DEFAULT_DB = "data/vol_context_archive.db"
CBOE_IDX_URL = "https://cdn.cboe.com/api/global/us_indices/daily_prices/{name}_History.csv"
FRED_CSV_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"
TIMEOUT_S = 12
MAX_PRED_SPREAD = 0.05

_SCHEMA = """
CREATE TABLE IF NOT EXISTS market_vol_daily (
    snap_date TEXT PRIMARY KEY,
    vix9d REAL,
    vix REAL,
    vix3m REAL,
    vix6m REAL,
    vvix REAL,
    skew REAL,
    vix_term_ratio REAL,
    hy_oas REAL,
    ig_oas REAL,
    dgs10 REAL,
    dgs2 REAL,
    dff REAL,
    fomc_entropy REAL,
    fomc_max_prob REAL,
    cpi_entropy REAL,
    cpi_max_prob REAL,
    kalshi_json TEXT,
    fetched_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS symbol_chain_structure (
    snap_date TEXT NOT NULL,
    symbol TEXT NOT NULL,
    spot REAL,
    front_iv REAL,
    back_iv REAL,
    iv_term_ratio REAL,
    implied_borrow_ann REAL,
    net_gex_usd REAL,
    gex_flip_price REAL,
    put_25d_skew REAL,
    wings_bf REAL,
    PRIMARY KEY (snap_date, symbol)
);
CREATE INDEX IF NOT EXISTS idx_sym_chain_sym_date ON symbol_chain_structure (symbol, snap_date DESC);
"""

TextFetcher = Callable[[str], str]


def ensure_db(db_path: Optional[str] = None) -> str:
    path = Path(db_path or repo_path(DEFAULT_DB))
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(str(path))) as con, con:
        con.executescript(_SCHEMA)
    return str(path)


def _ok(v: Any) -> bool:
    return v is not None and isinstance(v, (int, float)) and math.isfinite(float(v))


def _default_get_text(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "options-desk/1.0"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _latest_cboe_close(name: str, get_text: TextFetcher) -> Optional[float]:
    try:
        raw = get_text(CBOE_IDX_URL.format(name=name))
        rows = list(csv.DictReader(io.StringIO(raw)))
        for row in reversed(rows):
            for key in ("CLOSE", "Close", "close", name, name.upper()):
                val = row.get(key)
                if isinstance(val, str) and val not in ("", "."):
                    num = float(val)
                    if math.isfinite(num) and num > 0:
                        return num
    except Exception:  # noqa: BLE001 - best-effort feed
        return None
    return None


def _latest_fred_value(series: str, get_text: TextFetcher) -> Optional[float]:
    try:
        raw = get_text(FRED_CSV_URL.format(series=series))
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        for ln in reversed(lines[1:]):
            parts = ln.split(",")
            if len(parts) >= 2 and parts[1] not in ("", "."):
                num = float(parts[1])
                if math.isfinite(num):
                    return num
    except Exception:  # noqa: BLE001
        return None
    return None


def event_uncertainty_metrics(probs: Sequence[float]) -> Tuple[Optional[float], Optional[float]]:
    """Normalized Shannon entropy in [0, 1] and max outcome probability for mutually exclusive brackets.

    0.0 = fully priced-in consensus; 1.0 = uniform maximum uncertainty.
    """
    clean = [float(p) for p in probs if _ok(p) and 0.0 < float(p) < 1.0]
    if len(clean) < 2:
        return None, (max(clean) if clean else None)
    total = sum(clean)
    if total <= 0:
        return None, None
    normed = [p / total for p in clean]
    ent = -sum(p * math.log2(p) for p in normed if p > 0) / math.log2(len(normed))
    return round(float(ent), 4), round(float(max(normed)), 4)


def _fetch_kalshi_uncertainty() -> Dict[str, Any]:
    """Read active FOMC & CPI brackets from Kalshi with strict two-sided spread guard."""
    out: Dict[str, Any] = {
        "fomc_entropy": None,
        "fomc_max_prob": None,
        "cpi_entropy": None,
        "cpi_max_prob": None,
        "brackets": {},
    }
    try:
        from src.predmarkets import kalshi as _kalshi

        for key, series in (("fomc", "KXFEDDECISION"), ("cpi", "KXCPI")):
            quotes = _kalshi.fetch_series(series)
            # Group by event prefix (e.g. KXFEDDECISION-26DEC) and pick the nearest event with >= 2 clean brackets.
            by_ev: Dict[str, List[float]] = {}
            for q in quotes:
                mid = q.mid(max_spread=MAX_PRED_SPREAD)
                if mid is not None and 0.0 < mid < 1.0:
                    parts = str(q.ticker).split("-")
                    ev_key = "-".join(parts[:2]) if len(parts) >= 2 else str(q.close_time or q.ticker)[:10]
                    by_ev.setdefault(ev_key, []).append(float(mid))
            best_ev = next((ev for ev in sorted(by_ev) if len(by_ev[ev]) >= 2), None)
            if best_ev:
                ent, mx = event_uncertainty_metrics(by_ev[best_ev])
                out[f"{key}_entropy"] = ent
                out[f"{key}_max_prob"] = mx
                out["brackets"][key] = {"event": best_ev, "probs": [round(p, 4) for p in by_ev[best_ev]]}
    except Exception:  # noqa: BLE001 - network or API unavailable
        pass
    return out


def extract_symbol_chain_structure(
    rows: Sequence[Mapping[str, Any]],
    snap_date: str,
    *,
    rfr: float = 0.045,
) -> Optional[Dict[str, Any]]:
    """Pure offline extraction of IV term slope, put-call parity implied borrow, GEX & skew."""
    if not rows:
        return None
    origin = dt.date.fromisoformat(snap_date)
    spot_vals = [float(r["spot"]) for r in rows if _ok(r.get("spot")) and float(r["spot"]) > 0]
    if not spot_vals:
        return None
    spot = float(np.median(spot_vals))

    by_exp: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        exp = str(r.get("expiration") or "")[:10]
        if len(exp) == 10:
            by_exp.setdefault(exp, []).append(r)

    def _atm_iv(exp_rows: Sequence[Mapping[str, Any]]) -> Optional[float]:
        good = [
            r for r in exp_rows
            if _ok(r.get("strike")) and _ok(r.get("iv")) and float(r["iv"]) > 0
            and _ok(r.get("bid")) and float(r["bid"]) > 0
        ]
        if not good:
            return None
        nearest_k = min({float(r["strike"]) for r in good}, key=lambda k: abs(k - spot))
        ivs = [float(r["iv"]) for r in good if float(r["strike"]) == nearest_k]
        return float(np.mean(ivs)) if ivs else None

    front_exps = sorted(
        e for e in by_exp if 14 <= (dt.date.fromisoformat(e) - origin).days <= 45
    )
    back_exps = sorted(
        e for e in by_exp if 60 <= (dt.date.fromisoformat(e) - origin).days <= 150
    )
    front_iv = _atm_iv(by_exp[front_exps[0]]) if front_exps else None
    back_iv = _atm_iv(by_exp[back_exps[0]]) if back_exps else None
    iv_term_ratio = round(front_iv / back_iv, 4) if (front_iv and back_iv and back_iv > 0) else None

    # Put-call parity implied carry/borrow rate on nearest 25-90d ATM call/put pair.
    borrow_exps = sorted(
        e for e in by_exp if 25 <= (dt.date.fromisoformat(e) - origin).days <= 90
    )
    implied_borrow_ann: Optional[float] = None
    for exp in borrow_exps:
        dte = (dt.date.fromisoformat(exp) - origin).days
        t = dte / 365.0
        calls: Dict[float, float] = {}
        puts: Dict[float, float] = {}
        for r in by_exp[exp]:
            if not (_ok(r.get("strike")) and _ok(r.get("bid")) and _ok(r.get("ask"))):
                continue
            bid, ask = float(r["bid"]), float(r["ask"])
            if bid <= 0 or ask < bid:
                continue
            mid = 0.5 * (bid + ask)
            k = float(r["strike"])
            kind = str(r.get("type") or "").lower()
            if kind == "call":
                calls[k] = mid
            elif kind == "put":
                puts[k] = mid
        common = sorted(set(calls) & set(puts))
        if not common:
            continue
        k = min(common, key=lambda s: abs(s - spot))
        if abs(k - spot) / spot > 0.05:
            continue
        fwd_impl = k + (calls[k] - puts[k]) * math.exp(rfr * t)
        if fwd_impl > 0 and t > 0:
            # Includes dividend yield + stock borrow rate; caller compares with dividend yield.
            q_impl = rfr - math.log(fwd_impl / spot) / t
            if math.isfinite(q_impl) and -0.5 < q_impl < 3.0:
                implied_borrow_ann = round(q_impl, 5)
                break

    # Net dealer GEX & flip strike across all expiries up to 90d.
    gex_by_strike: Dict[float, float] = {}
    for exp, exp_rows in by_exp.items():
        dte = (dt.date.fromisoformat(exp) - origin).days
        if not (0 < dte <= 90):
            continue
        for r in exp_rows:
            if not (_ok(r.get("gamma")) and _ok(r.get("open_interest")) and _ok(r.get("strike"))):
                continue
            gamma = float(r["gamma"])
            oi = float(r["open_interest"])
            if gamma <= 0 or oi <= 0:
                continue
            sign = 1.0 if str(r.get("type") or "").lower() == "call" else -1.0
            k = float(r["strike"])
            gex_by_strike[k] = gex_by_strike.get(k, 0.0) + sign * gamma * oi * 100.0 * spot * spot * 0.01

    net_gex_usd = round(sum(gex_by_strike.values()), 2) if gex_by_strike else None
    gex_flip_price: Optional[float] = None
    if gex_by_strike:
        cum = 0.0
        prev_k: Optional[float] = None
        prev_cum: Optional[float] = None
        for k in sorted(gex_by_strike):
            cum += gex_by_strike[k]
            if prev_cum is not None and prev_k is not None and prev_cum * cum <= 0 and prev_cum != cum:
                gex_flip_price = round(0.5 * (prev_k + k), 2)
                break
            prev_k, prev_cum = k, cum

    # 25-delta put skew & butterfly wings from nearest front expiry.
    put_25d_skew: Optional[float] = None
    wings_bf: Optional[float] = None
    if front_exps and front_iv:
        f_rows = by_exp[front_exps[0]]
        puts_d = [
            r for r in f_rows
            if str(r.get("type") or "").lower() == "put"
            and _ok(r.get("delta")) and _ok(r.get("iv")) and float(r["iv"]) > 0
            and _ok(r.get("bid")) and float(r["bid"]) > 0
        ]
        calls_d = [
            r for r in f_rows
            if str(r.get("type") or "").lower() == "call"
            and _ok(r.get("delta")) and _ok(r.get("iv")) and float(r["iv"]) > 0
            and _ok(r.get("bid")) and float(r["bid"]) > 0
        ]
        p25 = min(puts_d, key=lambda r: abs(float(r["delta"]) + 0.25)) if puts_d else None
        c25 = min(calls_d, key=lambda r: abs(float(r["delta"]) - 0.25)) if calls_d else None
        if p25 and abs(float(p25["delta"]) + 0.25) <= 0.12:
            put_25d_skew = round(float(p25["iv"]) - front_iv, 5)
            if c25 and abs(float(c25["delta"]) - 0.25) <= 0.12:
                wings_bf = round(0.5 * (float(p25["iv"]) + float(c25["iv"])) - front_iv, 5)

    return {
        "spot": round(spot, 4),
        "front_iv": round(front_iv, 5) if front_iv is not None else None,
        "back_iv": round(back_iv, 5) if back_iv is not None else None,
        "iv_term_ratio": iv_term_ratio,
        "implied_borrow_ann": implied_borrow_ann,
        "net_gex_usd": net_gex_usd,
        "gex_flip_price": gex_flip_price,
        "put_25d_skew": put_25d_skew,
        "wings_bf": wings_bf,
    }


def record(
    snap_date: Optional[str] = None,
    *,
    db_path: Optional[str] = None,
    archive_db: Optional[str] = None,
    get_text: Optional[TextFetcher] = None,
    kalshi_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    fetch_market: bool = True,
) -> Dict[str, Any]:
    """Persist today's market vol/credit/uncertainty snapshot and per-symbol chain structure."""
    day = snap_date or dt.date.today().isoformat()
    out_db = ensure_db(db_path)
    getter = get_text or _default_get_text

    vix9d = vix = vix3m = vix6m = vvix = skew = None
    hy_oas = ig_oas = dgs10 = dgs2 = dff = None
    kalshi_info: Dict[str, Any] = {
        "fomc_entropy": None, "fomc_max_prob": None,
        "cpi_entropy": None, "cpi_max_prob": None, "brackets": {},
    }
    if fetch_market:
        vix9d = _latest_cboe_close("VIX9D", getter)
        vix = _latest_cboe_close("VIX", getter)
        vix3m = _latest_cboe_close("VIX3M", getter)
        vix6m = _latest_cboe_close("VIX6M", getter)
        vvix = _latest_cboe_close("VVIX", getter)
        skew = _latest_cboe_close("SKEW", getter)
        hy_oas = _latest_fred_value("BAMLH0A0HYM2", getter)
        ig_oas = _latest_fred_value("BAMLC0A0CM", getter)
        dgs10 = _latest_fred_value("DGS10", getter)
        dgs2 = _latest_fred_value("DGS2", getter)
        dff = _latest_fred_value("DFF", getter)
        kalshi_info = (kalshi_fn or _fetch_kalshi_uncertainty)()

    vix_term_ratio = round(vix9d / vix3m, 4) if (vix9d and vix3m and vix3m > 0) else None
    rfr = (dff / 100.0) if (dff is not None and dff >= 0) else 0.045
    fetched_at = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")

    # Derive per-symbol chain structure offline from data/chain_archive.db.
    chain_rows_written = 0
    chain_summary_rows: List[Tuple[Any, ...]] = []
    adb = Path(archive_db or repo_path(ARCHIVE_DB))
    if adb.is_file():
        with closing(sqlite3.connect(adb.resolve().as_uri() + "?mode=ro", uri=True)) as ccon:
            target_snap_row = ccon.execute(
                "SELECT MAX(snap_date) FROM chain_snapshots WHERE snap_date <= ?", (day,)
            ).fetchone()
            target_snap = str(target_snap_row[0]) if (target_snap_row and target_snap_row[0]) else None
            if target_snap:
                syms = [
                    str(r[0]) for r in ccon.execute(
                        "SELECT DISTINCT symbol FROM chain_snapshots WHERE snap_date = ?", (target_snap,)
                    ).fetchall()
                ]
                for sym in syms:
                    cur = ccon.execute(
                        "SELECT type, strike, expiration, bid, ask, iv, delta, gamma, open_interest, spot "
                        "FROM chain_snapshots WHERE symbol = ? AND snap_date = ?",
                        (sym, target_snap),
                    )
                    cols = [d[0] for d in cur.description]
                    s_rows = [dict(zip(cols, r)) for r in cur.fetchall()]
                    parsed = extract_symbol_chain_structure(s_rows, target_snap, rfr=rfr)
                    if parsed:
                        chain_summary_rows.append((
                            target_snap, sym.upper(), parsed["spot"], parsed["front_iv"], parsed["back_iv"],
                            parsed["iv_term_ratio"], parsed["implied_borrow_ann"], parsed["net_gex_usd"],
                            parsed["gex_flip_price"], parsed["put_25d_skew"], parsed["wings_bf"],
                        ))

    market_fields_present = sum(
        v is not None for v in (
            vix9d, vix, vix3m, vix6m, vvix, skew, hy_oas, ig_oas, dgs10, dgs2, dff,
            kalshi_info.get("fomc_entropy"), kalshi_info.get("fomc_max_prob"),
            kalshi_info.get("cpi_entropy"), kalshi_info.get("cpi_max_prob"),
        )
    )
    with closing(sqlite3.connect(out_db)) as con, con:
        if market_fields_present > 0:
            con.execute(
                "INSERT OR REPLACE INTO market_vol_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    day, vix9d, vix, vix3m, vix6m, vvix, skew, vix_term_ratio,
                    hy_oas, ig_oas, dgs10, dgs2, dff,
                    kalshi_info.get("fomc_entropy"), kalshi_info.get("fomc_max_prob"),
                    kalshi_info.get("cpi_entropy"), kalshi_info.get("cpi_max_prob"),
                    json.dumps(kalshi_info.get("brackets") or {}, sort_keys=True),
                    fetched_at,
                ),
            )
        if chain_summary_rows:
            con.executemany(
                "INSERT OR REPLACE INTO symbol_chain_structure VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                chain_summary_rows,
            )
            chain_rows_written = len(chain_summary_rows)

    return {
        "snap_date": day,
        "market_fields_present": sum(
            v is not None for v in (vix9d, vix, vix3m, vvix, skew, hy_oas, ig_oas, dff)
        ),
        "symbols_archived": chain_rows_written,
    }


def latest_market_context(db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = Path(db_path or repo_path(DEFAULT_DB))
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            cur = con.execute("SELECT * FROM market_vol_daily ORDER BY snap_date DESC LIMIT 1")
            row = cur.fetchone()
            if not row:
                return None
            return dict(zip([d[0] for d in cur.description], row))
        except sqlite3.Error:
            return None


def latest_symbol_chain_structure(symbol: str, db_path: Optional[str] = None) -> Optional[Dict[str, Any]]:
    path = Path(db_path or repo_path(DEFAULT_DB))
    if not path.is_file():
        return None
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        try:
            cur = con.execute(
                "SELECT * FROM symbol_chain_structure WHERE symbol = ? ORDER BY snap_date DESC LIMIT 1",
                (symbol.upper(),),
            )
            row = cur.fetchone()
            if not row:
                return None
            return dict(zip([d[0] for d in cur.description], row))
        except sqlite3.Error:
            return None
