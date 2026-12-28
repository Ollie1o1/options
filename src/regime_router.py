"""Unified Cross-Asset Macro × Vol × Trend Regime Router & Post-Catalyst Drift Scanner.

100% offline-safe and deterministic: reads local caches (`macro_plumbing.json`,
`vol_context_archive.db`, `macro_rates_cache.json`, `fred_cache.json`, `equity_ohlcv.db`,
`crypto_market.db`, `news_archive.db`, `edgar_202.json`) and never invents missing quotes.

Evidence label: CONTEXT / UNCHECKED (`configs/probability_labels.json`: `cross_asset_regime_router`).
Never overrides hard risk gates or promotes unproven ideas past PAPER ONLY.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.data_quality import session_of
from src.paths import repo_path

SECTOR_WATCHLIST: Tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU",
    "GLD", "TLT", "HYG", "IEF", "RSP", "EEM", "FXI", "IBIT",
)
DRIFT_UNIVERSE: Tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU",
    "GLD", "TLT", "EEM", "FXI", "IBIT", "NVDA", "AAPL", "MSFT", "AMZN", "META",
    "GOOGL", "AMD", "AVGO", "LLY", "TSLA", "JPM", "XOM", "CVX", "UNH", "COIN", "MSTR",
)


def _finite(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _load_equity_series(
    symbols: Sequence[str],
    ohlcv_db: str = "data/equity_ohlcv.db",
    limit_days: int = 260,
) -> Dict[str, Tuple[List[str], np.ndarray]]:
    path = Path(repo_path(ohlcv_db))
    if not path.is_file():
        return {}
    out: Dict[str, Tuple[List[str], np.ndarray]] = {}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)) as con:
            for sym in sorted({s.upper().strip() for s in symbols if s}):
                rows = con.execute(
                    "SELECT date, close FROM ohlcv WHERE ticker = ? AND close IS NOT NULL "
                    "ORDER BY date DESC LIMIT ?",
                    (sym, int(limit_days)),
                ).fetchall()
                if len(rows) < 25:
                    continue
                rows.reverse()
                ds = [str(r[0])[:10] for r in rows]
                cs = np.asarray([float(r[1]) for r in rows], dtype=float)
                if np.all(np.isfinite(cs)) and cs[-1] > 0.0:
                    out[sym] = (ds, cs)
    except sqlite3.Error:
        return {}
    return out


def _ret(cs: np.ndarray, lookback: int) -> Optional[float]:
    if len(cs) <= lookback or cs[-1 - lookback] <= 0.0:
        return None
    v = float(cs[-1] / cs[-1 - lookback] - 1.0)
    return v if math.isfinite(v) else None


def _sma(cs: np.ndarray, window: int) -> Optional[float]:
    if len(cs) < window:
        return None
    v = float(np.mean(cs[-window:]))
    return v if math.isfinite(v) and v > 0.0 else None


def _rv_ann(cs: np.ndarray, window: int = 20) -> Optional[float]:
    if len(cs) < window + 1:
        return None
    lr = np.diff(np.log(cs[-(window + 1):]))
    if len(lr) < 5:
        return None
    sd = float(np.std(lr, ddof=1) * math.sqrt(252.0))
    return sd if math.isfinite(sd) else None


def _load_macro_inputs(
    *,
    plumbing_path: str = "data/macro_plumbing.json",
    vol_db: str = "data/vol_context_archive.db",
    rates_path: str = "data/macro_rates_cache.json",
    fred_path: str = "data/fred_cache.json",
) -> Dict[str, Any]:
    """Gather VIX term structure, Fed net liquidity, rates/credit, CFTC COT & policy Polymarket odds."""
    out: Dict[str, Any] = {
        "vix": None,
        "vix9d": None,
        "vix3m": None,
        "vix6m": None,
        "vvix": None,
        "vix_term_ratio": None,
        "vix_term_label": "UNKNOWN",
        "vix_as_of": None,
        "hy_oas": None,
        "t10y2y": None,
        "dgs10": None,
        "dgs2": None,
        "fed_net_liquidity_b": None,
        "fed_liq_chg_4w_b": None,
        "fed_liq_chg_13w_b": None,
        "polymarket_macro": [],
        "cot_signals": [],
        "fomc_entropy": None,
        "fomc_max_prob": None,
        "updated_at": None,
    }

    # 1. Macro plumbing cache (VIX 4-pt curve, Fed liquidity, Polymarket, CFTC COT)
    try:
        from src.alpha.macro_plumbing import load_macro_plumbing

        plumb = load_macro_plumbing(cache_path=plumbing_path)
        curve = plumb.vix_curve or {}
        for k in ("vix9d", "vix", "vix3m", "vix6m"):
            v = _finite(curve.get(k))
            if v is not None:
                out[k] = round(v, 2)
        if out["vix"] is not None:
            out["vix_as_of"] = plumb.vix_curve_as_of or None
        if plumb.vix_term_label and plumb.vix_term_label != "UNKNOWN":
            out["vix_term_label"] = str(plumb.vix_term_label)
        out["fed_net_liquidity_b"] = _finite(plumb.fed_net_liquidity_b)
        out["fed_liq_chg_4w_b"] = _finite(plumb.fed_liq_chg_4w_b)
        out["fed_liq_chg_13w_b"] = _finite(plumb.fed_liq_chg_13w_b)
        out["polymarket_macro"] = list(plumb.polymarket_macro or [])
        out["cot_signals"] = list(plumb.cot_signals or [])
        if plumb.updated_at:
            out["updated_at"] = str(plumb.updated_at)[:10]
    except Exception:
        pass

    # 2. Vol context archive (latest CBOE curve, HY OAS, DGS10/2, Kalshi FOMC uncertainty)
    try:
        vpath = Path(repo_path(vol_db))
        if vpath.is_file():
            from src.odds.vol_context_archive import latest_market_context

            mkt = latest_market_context(db_path=str(vpath))
            if isinstance(mkt, dict):
                if out["vix"] is None and _finite(mkt.get("vix")) is not None:
                    out["vix_as_of"] = session_of(mkt.get("snap_date")) or None
                for k in ("vix9d", "vix", "vix3m", "vix6m", "vvix", "hy_oas", "dgs10", "dgs2", "fomc_entropy", "fomc_max_prob"):
                    if out.get(k) is None and _finite(mkt.get(k)) is not None:
                        out[k] = round(float(mkt[k]), 3)
                if out.get("updated_at") is None and mkt.get("snap_date"):
                    out["updated_at"] = str(mkt["snap_date"])[:10]
    except Exception:
        pass

    # 3. Macro rates cache & FRED cache fallbacks
    rpath = Path(repo_path(rates_path))
    if rpath.is_file():
        try:
            rd = json.loads(rpath.read_text(encoding="utf-8"))
            if isinstance(rd, dict):
                for k in ("dgs10", "dgs2", "t10y2y"):
                    if out.get(k) is None and _finite(rd.get(k)) is not None:
                        out[k] = round(float(rd[k]), 3)
                if out.get("vix") is None and _finite(rd.get("vixcls")) is not None:
                    out["vix"] = round(float(rd["vixcls"]), 2)
                    when = rd.get("as_of") or {}
                    out["vix_as_of"] = session_of(when.get("VIXCLS") or when.get("VIX")) or None
        except (OSError, ValueError):
            pass

    fpath = Path(repo_path(fred_path))
    if fpath.is_file():
        try:
            fd = json.loads(fpath.read_text(encoding="utf-8"))
            series_map = fd.get("series") if isinstance(fd, dict) and isinstance(fd.get("series"), dict) else fd
            if isinstance(series_map, dict):
                def _fred_last(sid: str) -> Optional[float]:
                    entry = series_map.get(sid)
                    if isinstance(entry, dict):
                        v = _finite(entry.get("latest") if entry.get("latest") is not None else entry.get("value"))
                        if v is not None:
                            return v
                        pts = entry.get("observations") or entry.get("values") or []
                        if isinstance(pts, list) and pts:
                            last = pts[-1]
                            if isinstance(last, (list, tuple)) and len(last) >= 2:
                                return _finite(last[1])
                            if isinstance(last, dict):
                                return _finite(last.get("value"))
                    elif isinstance(entry, list) and entry:
                        last = entry[-1]
                        if isinstance(last, (list, tuple)) and len(last) >= 2:
                            return _finite(last[1])
                    return None

                if out["hy_oas"] is None:
                    out["hy_oas"] = _fred_last("BAMLH0A0HYM2")
                if out["t10y2y"] is None:
                    out["t10y2y"] = _fred_last("T10Y2Y")
                if out["vix"] is None:
                    out["vix"] = _fred_last("VIXCLS")
        except (OSError, ValueError):
            pass

    if out["t10y2y"] is None and out["dgs10"] is not None and out["dgs2"] is not None:
        out["t10y2y"] = round(float(out["dgs10"]) - float(out["dgs2"]), 3)

    if out["vix"] is not None and out["vix3m"] is not None and float(out["vix3m"]) > 0.0:
        ratio = float(out["vix"]) / float(out["vix3m"])
        out["vix_term_ratio"] = round(ratio, 3)
        out["vix_term_label"] = "BACKWARDATION" if ratio > 1.0 else "CONTANGO"
    elif out["vix9d"] is not None and out["vix3m"] is not None and float(out["vix3m"]) > 0.0:
        ratio = float(out["vix9d"]) / float(out["vix3m"])
        out["vix_term_ratio"] = round(ratio, 3)
        out["vix_term_label"] = "BACKWARDATION" if ratio > 1.05 else "CONTANGO"

    return out


def _load_crypto_state(
    *,
    crypto_market_db: str = "data/crypto_market.db",
) -> Dict[str, Any]:
    """Read BTC/ETH tested trend lean (`coin_call.rule_lean`) + latest funding crowding from local DB."""
    state: Dict[str, Any] = {
        "available": False,
        "btc_lean": "unavailable",
        "eth_lean": "unavailable",
        "btc_close": None,
        "btc_ret_28d": None,
        "btc_above_sma100": None,
        "btc_funding_apr": None,
        "eth_funding_apr": None,
        "crowding_state": "UNAVAILABLE",
        "crowding_note": "No local crypto perp history loaded.",
        "etf_execution_note": (
            "Not covered by the test: the BTC/ETH trend rule was tested on coin prices, with stops checked every day "
            "including weekends. Spot ETFs (IBIT, FBTC, ETHX) trade only in market hours. A paper-only ETF version is "
            "being recorded."
        ),
    }
    db_path = Path(repo_path(crypto_market_db))
    if not db_path.is_file():
        return state

    try:
        from src.crypto_desk.coin_call import lean as coin_call_lean
        from src.crypto_desk.db import load_funding_history, load_perp_candles
        from src.crypto_desk.scanners import drop_incomplete_bars

        now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
        for coin in ("BTC", "ETH"):
            df = load_perp_candles(coin, "1d", limit=140, db_path=str(db_path))
            if df is None or df.empty:
                continue
            done = drop_incomplete_bars(df, now_ms)
            if done.empty or len(done) < 100:
                continue
            closes = [float(x) for x in done["close"].tolist() if math.isfinite(float(x)) and float(x) > 0]
            if len(closes) < 100:
                continue
            got = coin_call_lean(closes)
            state["available"] = True
            state[f"{coin.lower()}_lean"] = str(got.side or "no_lean")
            if coin == "BTC":
                state["btc_close"] = round(closes[-1], 2)
                state["btc_ret_28d"] = round(float(got.ret28), 4) if got.ret28 is not None else None
                state["btc_above_sma100"] = bool(got.sma100 is not None and closes[-1] > got.sma100)

            fdf = load_funding_history(coin, start_ms=now_ms - 14 * 86_400_000, db_path=str(db_path))
            if fdf is not None and not fdf.empty and "funding_rate" in fdf.columns:
                rates = [float(x) for x in fdf["funding_rate"].tail(8).tolist() if math.isfinite(float(x))]
                if rates:
                    # Hyperliquid hourly funding -> annualized simple APR %
                    apr_pct = (sum(rates) / len(rates)) * 24.0 * 365.0 * 100.0
                    state[f"{coin.lower()}_funding_apr"] = round(apr_pct, 1)

        btc_f = _finite(state.get("btc_funding_apr"))
        btc_lean = str(state.get("btc_lean") or "unavailable")
        if btc_f is not None:
            if btc_lean == "long" and btc_f <= 2.0:
                state["crowding_state"] = "FLUSHED_ENTRY_WINDOW"
                state["crowding_note"] = (
                    f"BTC uptrend intact with flat/negative funding ({btc_f:+.1f}% APR) — "
                    "leverage is flushed; favorable asymmetric spot/low-lev long timing."
                )
            elif btc_f >= 35.0:
                state["crowding_state"] = "CROWDED_TRIM_WARNING"
                state["crowding_note"] = (
                    f"BTC funding is crowded ({btc_f:+.1f}% APR) — avoid chasing new leveraged longs; "
                    "tighten trails or take partial profit."
                )
            elif btc_f <= -20.0 and btc_lean != "long":
                state["crowding_state"] = "SHORT_CROWDED_BOUNCE_RISK"
                state["crowding_note"] = (
                    f"BTC funding deeply negative ({btc_f:+.1f}% APR) in weak tape — "
                    "high short-squeeze wick risk; avoid pressing shorts."
                )
            else:
                state["crowding_state"] = "NEUTRAL"
                state["crowding_note"] = f"BTC funding is balanced ({btc_f:+.1f}% a year, average of the last 8 stored hours)."
    except Exception:
        pass
    return state


def scan_post_catalyst_drift(
    *,
    ohlcv_map: Optional[Mapping[str, Tuple[List[str], np.ndarray]]] = None,
    ohlcv_db: str = "data/equity_ohlcv.db",
    vol_db: str = "data/vol_context_archive.db",
    news_db: str = "data/news_archive.db",
    edgar_cache: str = "data/odds_cache/edgar_202.json",
    today: Optional[dt.date] = None,
    limit: int = 6,
) -> List[Dict[str, Any]]:
    """Scan for Post-Catalyst Drift setups (2-8 sessions after catalyst, IV cooled, directional trend active)."""
    series = dict(ohlcv_map) if ohlcv_map is not None else _load_equity_series(DRIFT_UNIVERSE, ohlcv_db=ohlcv_db)
    if not series:
        return []
    ref_day = today
    if ref_day is None and "SPY" in series and series["SPY"][0]:
        try:
            ref_day = dt.date.fromisoformat(series["SPY"][0][-1])
        except ValueError:
            ref_day = dt.date.today()
    ref_day = ref_day or dt.date.today()

    # Recent macro event in last 2..8 days?
    recent_macro_events: List[Dict[str, Any]] = []
    try:
        from src.odds.macro_calendar import events_in_window

        evs = events_in_window(ref_day - dt.timedelta(days=8), ref_day - dt.timedelta(days=1), asset_class="equity")
        recent_macro_events = [ev.to_dict() for ev in evs if ev.category == "macro"]
    except Exception:
        recent_macro_events = []

    # Recent SEC 8-K earnings acceptance dates (2..10 days ago)
    recent_earnings: Dict[str, str] = {}
    epath = Path(repo_path(edgar_cache))
    if epath.is_file():
        try:
            raw_ed = json.loads(epath.read_text(encoding="utf-8"))
            if isinstance(raw_ed, dict):
                for tk, times in raw_ed.items():
                    if not isinstance(times, list):
                        continue
                    for ts in times:
                        ds = str(ts)[:10]
                        if len(ds) != 10:
                            continue
                        try:
                            d_ev = dt.date.fromisoformat(ds)
                        except ValueError:
                            continue
                        age = (ref_day - d_ev).days
                        if 2 <= age <= 10:
                            recent_earnings[str(tk).upper()] = ds
                            break
        except (OSError, ValueError):
            pass

    # Recent news spikes in last 7 days (from archived headline counts)
    recent_news_spikes: Dict[str, Tuple[str, int]] = {}
    npath = Path(repo_path(news_db))
    if npath.is_file():
        try:
            with closing(sqlite3.connect(npath.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                cut_lo = (ref_day - dt.timedelta(days=8)).isoformat()
                cut_hi = (ref_day - dt.timedelta(days=1)).isoformat()
                rows = con.execute(
                    "SELECT upper(symbol), substr(COALESCE(published, archived_at), 1, 10) AS day, COUNT(*) AS cnt "
                    "FROM news_archive WHERE substr(COALESCE(published, archived_at), 1, 10) BETWEEN ? AND ? "
                    "GROUP BY upper(symbol), day HAVING cnt >= 5 ORDER BY cnt DESC",
                    (cut_lo, cut_hi),
                ).fetchall()
                for sym, day_s, cnt in rows:
                    s_u = str(sym)
                    if s_u not in recent_news_spikes:
                        recent_news_spikes[s_u] = (str(day_s), int(cnt))
        except sqlite3.Error:
            pass

    # Latest IV term slope per symbol from vol_context_archive.db (to confirm IV is NOT inverted/elevated)
    iv_slope_by_sym: Dict[str, float] = {}
    vpath = Path(repo_path(vol_db))
    if vpath.is_file():
        try:
            with closing(sqlite3.connect(vpath.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                rows = con.execute(
                    "SELECT upper(symbol), iv_term_ratio FROM symbol_chain_structure "
                    "WHERE iv_term_ratio IS NOT NULL ORDER BY snap_date DESC"
                ).fetchall()
                for sym, ratio in rows:
                    su = str(sym)
                    if su not in iv_slope_by_sym and _finite(ratio) is not None:
                        iv_slope_by_sym[su] = float(ratio)
        except sqlite3.Error:
            pass

    spy_ret5 = _ret(series["SPY"][1], 5) if "SPY" in series else 0.0
    spy_ret20 = _ret(series["SPY"][1], 20) if "SPY" in series else 0.0

    candidates: List[Dict[str, Any]] = []
    for sym, (dates, cs) in series.items():
        if len(cs) < 55:
            continue
        r5 = _ret(cs, 5)
        r20 = _ret(cs, 20)
        sma50 = _sma(cs, 50)
        sma200 = _sma(cs, 200)
        rv20 = _rv_ann(cs, 20)
        if r5 is None or r20 is None or sma50 is None:
            continue

        iv_slope = iv_slope_by_sym.get(sym)
        if iv_slope is not None and iv_slope > 1.12:
            # Event vol still inverted/spiked — do not label as cooled post-catalyst drift
            continue

        # Identify recent catalyst anchor
        catalyst_kind = ""
        catalyst_date = ""
        if sym in recent_earnings:
            catalyst_kind = "POST_EARNINGS_DRIFT"
            catalyst_date = recent_earnings[sym]
        elif sym in recent_news_spikes:
            catalyst_kind = "POST_NEWS_DRIFT"
            catalyst_date = recent_news_spikes[sym][0]
        elif recent_macro_events and sym in SECTOR_WATCHLIST:
            catalyst_kind = f"POST_{recent_macro_events[-1]['kind']}_ROTATION"
            catalyst_date = str(recent_macro_events[-1]["date"])
        else:
            # Structural shock-bar follow-through: single-day >= 2.2 sigma impulse 2-7 sessions ago now drifting cleanly
            lrs = np.diff(np.log(cs[-40:]))
            if len(lrs) >= 25:
                sd_base = float(np.std(lrs[:-7], ddof=1))
                if sd_base > 1e-6:
                    shock_slice = lrs[-7:-1]
                    max_idx = int(np.argmax(np.abs(shock_slice)))
                    z_shock = abs(float(shock_slice[max_idx])) / sd_base
                    if z_shock >= 2.2:
                        catalyst_kind = "POST_IMPULSE_DRIFT"
                        catalyst_date = dates[-(7 - max_idx)]

        if not catalyst_kind:
            continue

        last_px = float(cs[-1])
        rel5 = r5 - (spy_ret5 or 0.0)
        rel20 = r20 - (spy_ret20 or 0.0)

        direction: Optional[str] = None
        if r5 >= 0.025 and r20 > 0.0 and last_px > sma50 and (sma200 is None or last_px > sma200):
            direction = "bull"
        elif r5 <= -0.025 and r20 < 0.0 and last_px < sma50 and rel5 <= -0.015:
            direction = "bear"

        if direction is None:
            continue

        strength = abs(r5) * 100.0 + abs(rel20) * 40.0 + (2.0 if catalyst_kind == "POST_EARNINGS_DRIFT" else 0.0)
        candidates.append({
            "symbol": sym,
            "direction": direction,
            "catalyst_kind": catalyst_kind,
            "catalyst_date": catalyst_date,
            "last_close": round(last_px, 2),
            "as_of": dates[-1],
            "ret_5d_pct": round(r5 * 100.0, 2),
            "ret_20d_pct": round(r20 * 100.0, 2),
            "rel_spy_5d_pct": round(rel5 * 100.0, 2),
            "rv20_pct": round(rv20 * 100.0, 1) if rv20 is not None else None,
            "iv_term_ratio": round(iv_slope, 3) if iv_slope is not None else None,
            "score": round(strength, 2),
            "summary": (
                f"{sym} {direction.upper()} drift ({r5 * 100:+.1f}% 5d, {rel5 * 100:+.1f}% vs SPY) after "
                f"{catalyst_kind.replace('_', ' ').lower()} ({catalyst_date}); "
                + (f"IV term slope cooled ({iv_slope:.2f}x)." if iv_slope is not None else "post-event trend intact.")
            ),
        })

    candidates.sort(key=lambda x: -float(x["score"]))
    return candidates[:limit]


def classify_regime_posture(
    macro: Mapping[str, Any],
    equity_state: Mapping[str, Any],
    crypto_state: Mapping[str, Any],
    policy_shocks: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Deterministically route (Vol × Liquidity/Credit × Equity Trend × Crypto Trend) to an actionable posture."""
    vix = _finite(macro.get("vix"))
    vix_ratio = _finite(macro.get("vix_term_ratio"))
    vix_label = str(macro.get("vix_term_label") or "UNKNOWN").upper()
    hy_oas = _finite(macro.get("hy_oas"))
    liq_4w = _finite(macro.get("fed_liq_chg_4w_b"))
    liq_13w = _finite(macro.get("fed_liq_chg_13w_b"))

    spy_above_200 = equity_state.get("spy_above_200")
    spy_above_50 = equity_state.get("spy_above_50")
    spy_ret_20d = _finite(equity_state.get("spy_ret_20d"))
    btc_lean = str(crypto_state.get("btc_lean") or "unavailable")
    crowding = str(crypto_state.get("crowding_state") or "UNAVAILABLE")

    backwardation = vix_label == "BACKWARDATION" or (vix_ratio is not None and vix_ratio > 1.0)
    high_vol = vix is not None and vix >= 28.0
    elevated_vol = vix is not None and 19.0 <= vix < 28.0
    credit_stress = hy_oas is not None and hy_oas >= 4.75
    credit_widening = hy_oas is not None and hy_oas >= 4.0
    liq_drain = (liq_4w is not None and liq_4w <= -120.0) or (liq_13w is not None and liq_13w <= -200.0)
    big_policy_shock = any(abs(float(p.get("shift_24h_pts") or 0.0)) >= 10.0 for p in policy_shocks)

    reasons: List[str] = []
    if backwardation or high_vol or credit_stress:
        posture = "EVENT_SHOCK_BACKWARDATION"
        headline = "Event shock / vol inversion — protect capital, skip naked long options & leveraged perps."
        if backwardation:
            reasons.append(f"VIX curve inverted ({vix_ratio:.2f}x)" if vix_ratio else "VIX curve in backwardation")
        if high_vol and vix is not None:
            reasons.append(f"VIX elevated at {vix:.1f}")
        if credit_stress and hy_oas is not None:
            reasons.append(f"HY credit spreads stressed ({hy_oas:.2f}%)")
        options_playbook = {
            "bias": "DEFENSIVE / DEFINED-RISK ONLY",
            "do": [
                "Hold cash/defensive ETFs (SGOV, GLD, XLP) and let binary event IV crush before buying direction.",
                "Taxable options only: sell panic via defined-risk ETF bull put spreads ONLY if IV/GARCH >= 1.35x and trend intact.",
                "If expressing directional conviction, use 60-90+ DTE debit verticals to neutralize IV crush.",
            ],
            "avoid": [
                "Naked long calls/puts into elevated front-month IV.",
                "0-30 DTE options and market orders outside 12:00 / 15:45 ET.",
            ],
            "size_multiplier": 0.5,
        }
        crypto_playbook = {
            "bias": "STAND DOWN / SPOT ONLY",
            "do": [
                "No leveraged perps — wick liquidations spike during macro vol shocks.",
                "Wait for a funding/OI flush before staging spot BTC/ETH on paper. Spot ETFs (IBIT/ETHX) are not covered by the test.",
            ],
            "avoid": [
                "Chasing political-headline spikes on Hyperliquid leverage.",
                "Forcing crypto shorts (historically negative/zero EV in ledger).",
            ],
            "size_multiplier": 0.25,
        }
    elif spy_above_200 is False or (liq_drain and credit_widening and spy_ret_20d is not None and spy_ret_20d <= -0.03):
        posture = "MACRO_HEADWIND_DEFENSIVE"
        headline = "Macro headwind / broken equity trend — rotate defensively, keep crypto in cash until trend restores."
        if spy_above_200 is False:
            reasons.append("SPY below 200-day SMA")
        if liq_drain:
            reasons.append("Fed net liquidity contracting")
        if credit_widening and hy_oas is not None:
            reasons.append(f"HY OAS widened to {hy_oas:.2f}%")
        options_playbook = {
            "bias": "DEFENSIVE ROTATION",
            "do": [
                "Follow VM_OUTLOOK_TOP3 vol-managed core sleeve; hold defensive leaders (GLD, TLT, XLP, XLV, SGOV).",
                "Taxable bearish theses: 60-90 DTE put debit verticals on laggard ETFs (never short in TFSA).",
            ],
            "avoid": [
                "Buying dip-calls below SPY 200d SMA or selling credit puts into deteriorating credit.",
            ],
            "size_multiplier": 0.5,
        }
        crypto_playbook = {
            "bias": "CASH / WAIT FOR TREND",
            "do": [
                "Keep crypto in cash while BTC is below 100d SMA / negative 28d return.",
                "Watch Polymarket/Kalshi vs Deribit gaps for paper observation only.",
            ],
            "avoid": [
                "Blindly shorting crypto bear-market rallies (ledger showed shorts lost money).",
            ],
            "size_multiplier": 0.0 if btc_lean != "long" else 0.5,
        }
    elif spy_above_200 is True and (elevated_vol or big_policy_shock):
        posture = "TREND_ELEVATED_VOL"
        headline = "Uptrend intact with elevated vol/policy repricing — favor 60-90d spreads & O1 limit fills."
        if elevated_vol and vix is not None:
            term_note = " in contango" if vix_label == "CONTANGO" else ""
            reasons.append(f"VIX moderately elevated ({vix:.1f}){term_note}")
        if big_policy_shock:
            reasons.append("Active >=10pt 24h prediction-market policy repricing")
        options_playbook = {
            "bias": "SELECTIVE BULL / SPREADS",
            "do": [
                "TFSA: core sleeve + uptrend pullbacks (`equity_pullback`) with stops outside calibrated noise floor.",
                "Taxable: SPY O1 60-120 DTE bull put spreads (limit k <= 0.35 at 12:00/15:45 ET) when IV/GARCH >= 1.15x.",
                "Directional theses: use 60-90 DTE debit verticals to cap IV exposure.",
            ],
            "avoid": [
                "Paying peak front-month IV ahead of FOMC/CPI/tariff deadlines.",
            ],
            "size_multiplier": 0.75,
        }
        crypto_playbook = {
            "bias": "LONG-ONLY SPOT ON FLUSHES" if btc_lean == "long" else "WAIT FOR BTC ALIGNMENT",
            "do": [
                "Express a BTC/ETH long lean in spot, on paper, rather than high-funding perps. Spot ETFs (IBIT/ETHX) are not covered by the test.",
                "Enter on funding/OI flushes; trim if funding exceeds +35% APR.",
            ],
            "avoid": [
                "Adding leverage when perp funding is crowded or ahead of binary policy prints.",
            ],
            "size_multiplier": 0.75 if btc_lean == "long" else 0.25,
        }
    elif spy_above_200 is True and spy_above_50 is True and not credit_widening:
        posture = "RISK_ON_QUIET"
        headline = "Quiet risk-on contango — full core + pullbacks; buy cheap convexity, skip cheap credit spreads."
        if vix is not None:
            reasons.append(f"VIX calm at {vix:.1f} ({vix_label.lower()})")
        reasons.append("SPY above 50d and 200d SMAs")
        if liq_4w is not None and liq_4w > 0:
            reasons.append(f"Fed net liquidity expanding ({liq_4w:+.0f}B 4w)")
        options_playbook = {
            "bias": "CONSTRUCTIVE LONG / CONVEXITY",
            "do": [
                "Run full validated TFSA core (`VM_OUTLOOK_TOP3`) + `equity_pullback` shares.",
                "Taxable directional theses: 60-90+ DTE debit verticals or 0.60-delta calls when IV/GARCH <= 1.05x.",
                "SPY O1 bull put ONLY when `market_vs_model >= 1.15x` and limit fills at k <= 0.35.",
            ],
            "avoid": [
                "Selling short-vol credit spreads when options are cheap (`IV/GARCH < 1.15x`).",
                "Short-DTE lottery calls.",
            ],
            "size_multiplier": 1.0,
        }
        crypto_playbook = {
            "bias": "ACTIVE LONG-ONLY TREND" if btc_lean == "long" else "SELECTIVE / WAIT FOR BTC TREND",
            "do": [
                "Follow the tested BTC/ETH long lean on paper when 28d > 0 & > 100d SMA. Spot ETFs (IBIT/ETHX) are not covered by the test.",
                "Use funding flushes inside the uptrend for cleaner entries; scan Kalshi/Polymarket vs Deribit gaps.",
            ],
            "avoid": [
                "Counter-trend perp fades or shorting strong BTC trends.",
            ],
            "size_multiplier": 1.0 if (btc_lean == "long" and crowding != "CROWDED_TRIM_WARNING") else 0.5,
        }
    else:
        posture = "MIXED_NEUTRAL"
        headline = "Mixed cross-asset signals — stay selective, wait for post-catalyst drift or clean pullbacks."
        if spy_above_200 is True and spy_above_50 is False:
            reasons.append("SPY above 200d SMA but below 50d SMA (choppy pullback)")
        elif spy_above_200 is None:
            reasons.append("Limited local equity/macro cache — refresh nightly caches")
        options_playbook = {
            "bias": "SELECTIVE / HALF SIZE",
            "do": [
                "Keep core sleeve running; wait for post-catalyst drift or clean pullback setups instead of forcing trades.",
                "Use half size on discretionary ideas until trend and vol align.",
            ],
            "avoid": [
                "Overtrading chop or tightening stops into normal weekly noise.",
            ],
            "size_multiplier": 0.6,
        }
        crypto_playbook = {
            "bias": "PATIENT / LONG ONLY ON CONFIRMATION",
            "do": [
                "Wait for clear BTC 28d + 100d alignment and healthy funding before committing risk.",
            ],
            "avoid": [
                "Forcing intraday perp trades in rangebound chop.",
            ],
            "size_multiplier": 0.5 if btc_lean == "long" else 0.25,
        }

    return {
        "posture": posture,
        "headline": headline,
        "reasons": reasons,
        "options_playbook": options_playbook,
        "crypto_playbook": crypto_playbook,
    }


def build_cross_asset_regime(
    *,
    ohlcv_db: str = "data/equity_ohlcv.db",
    crypto_market_db: str = "data/crypto_market.db",
    plumbing_path: str = "data/macro_plumbing.json",
    vol_db: str = "data/vol_context_archive.db",
    rates_path: str = "data/macro_rates_cache.json",
    fred_path: str = "data/fred_cache.json",
    news_db: str = "data/news_archive.db",
    edgar_cache: str = "data/odds_cache/edgar_202.json",
    macro_override: Optional[Mapping[str, Any]] = None,
    ohlcv_override: Optional[Mapping[str, Tuple[List[str], np.ndarray]]] = None,
    crypto_override: Optional[Mapping[str, Any]] = None,
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Assemble the complete Cross-Asset Regime Router + Post-Catalyst Drift payload (100% offline)."""
    macro = dict(macro_override) if macro_override is not None else _load_macro_inputs(
        plumbing_path=plumbing_path, vol_db=vol_db, rates_path=rates_path, fred_path=fred_path,
    )
    series = dict(ohlcv_override) if ohlcv_override is not None else _load_equity_series(
        DRIFT_UNIVERSE, ohlcv_db=ohlcv_db,
    )
    crypto_state = dict(crypto_override) if crypto_override is not None else _load_crypto_state(
        crypto_market_db=crypto_market_db,
    )

    equity_state: Dict[str, Any] = {
        "spy_close": None,
        "spy_as_of": None,
        "spy_ret_5d": None,
        "spy_ret_20d": None,
        "spy_above_50": None,
        "spy_above_200": None,
        "breadth_rsp_spy_20d": None,
        "credit_hyg_ief_20d": None,
        "leaders_20d": [],
        "laggards_20d": [],
    }
    if "SPY" in series:
        ds, cs = series["SPY"]
        s50, s200 = _sma(cs, 50), _sma(cs, 200)
        r5, r20 = _ret(cs, 5), _ret(cs, 20)
        equity_state["spy_close"] = round(float(cs[-1]), 2)
        equity_state["spy_as_of"] = ds[-1]
        equity_state["spy_ret_5d"] = round(r5, 4) if r5 is not None else None
        equity_state["spy_ret_20d"] = round(r20, 4) if r20 is not None else None
        equity_state["spy_above_50"] = bool(s50 is not None and float(cs[-1]) > s50) if s50 is not None else None
        equity_state["spy_above_200"] = bool(s200 is not None and float(cs[-1]) > s200) if s200 is not None else None
        if "RSP" in series:
            r_rsp = _ret(series["RSP"][1], 20)
            if r_rsp is not None and r20 is not None:
                equity_state["breadth_rsp_spy_20d"] = round(r_rsp - r20, 4)
    if "HYG" in series and "IEF" in series:
        r_hyg, r_ief = _ret(series["HYG"][1], 20), _ret(series["IEF"][1], 20)
        if r_hyg is not None and r_ief is not None:
            equity_state["credit_hyg_ief_20d"] = round(r_hyg - r_ief, 4)

    sector_perf: List[Dict[str, Any]] = []
    for sym in ("XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU", "SMH", "GLD", "TLT", "EEM", "FXI", "IBIT"):
        if sym in series:
            r20 = _ret(series[sym][1], 20)
            r5 = _ret(series[sym][1], 5)
            if r20 is not None:
                sector_perf.append({
                    "symbol": sym,
                    "ret_20d_pct": round(r20 * 100.0, 2),
                    "ret_5d_pct": round((r5 or 0.0) * 100.0, 2),
                    "close": round(float(series[sym][1][-1]), 2),
                })
    sector_perf.sort(key=lambda x: -float(x["ret_20d_pct"]))
    equity_state["leaders_20d"] = sector_perf[:4]
    equity_state["laggards_20d"] = list(reversed(sector_perf[-4:])) if len(sector_perf) >= 4 else []

    policy_markets = list(macro.get("polymarket_macro") or [])
    policy_shocks = [p for p in policy_markets if abs(float(p.get("shift_24h_pts") or 0.0)) >= 8.0]

    routed = classify_regime_posture(macro, equity_state, crypto_state, policy_shocks)
    drift = scan_post_catalyst_drift(
        ohlcv_map=series,
        ohlcv_db=ohlcv_db,
        vol_db=vol_db,
        news_db=news_db,
        edgar_cache=edgar_cache,
        today=today,
    )

    as_of = equity_state.get("spy_as_of") or macro.get("updated_at") or (today or dt.date.today()).isoformat()
    return {
        "as_of": as_of,
        "label": "CONTEXT · UNCHECKED",
        "posture": routed["posture"],
        "headline": routed["headline"],
        "reasons": routed["reasons"],
        "options_playbook": routed["options_playbook"],
        "crypto_playbook": routed["crypto_playbook"],
        "macro": {
            "vix": macro.get("vix"),
            "vix9d": macro.get("vix9d"),
            "vix3m": macro.get("vix3m"),
            "vix6m": macro.get("vix6m"),
            "vix_term_ratio": macro.get("vix_term_ratio"),
            "vix_term_label": macro.get("vix_term_label"),
            "vix_as_of": macro.get("vix_as_of"),
            "hy_oas": macro.get("hy_oas"),
            "t10y2y": macro.get("t10y2y"),
            "fed_net_liquidity_b": macro.get("fed_net_liquidity_b"),
            "fed_liq_chg_4w_b": macro.get("fed_liq_chg_4w_b"),
            "fed_liq_chg_13w_b": macro.get("fed_liq_chg_13w_b"),
            "fomc_entropy": macro.get("fomc_entropy"),
            "fomc_max_prob": macro.get("fomc_max_prob"),
            "cot_signals": macro.get("cot_signals") or [],
        },
        "equity": equity_state,
        "crypto": crypto_state,
        "policy_markets": policy_markets,
        "policy_shocks": policy_shocks,
        "post_catalyst_drift": drift,
    }


__all__ = [
    "DRIFT_UNIVERSE",
    "SECTOR_WATCHLIST",
    "build_cross_asset_regime",
    "classify_regime_posture",
    "scan_post_catalyst_drift",
]
