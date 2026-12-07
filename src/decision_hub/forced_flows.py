"""Forced-Flow Convergence & Crypto Token Cliff Unlock Scanner (`src/decision_hub/forced_flows.py`).

100% offline-safe against existing local archives:
  1. Equity / Options Forced Flows:
     - SEC EDGAR corporate forced flows (`data/edgar_events.db`: Form 10 Spinoffs, Schedule 13D Activist Stakes, Guidance 8-Ks)
     - OCC Daily Options UOA (`data/occ_oi.db`: CALL_OI_SURGE, PUT_OI_SURGE, HIGH_VOL_OI)
     - FINRA RegSHO / ATS Dark-Pool flow (`data/finra_flow.db`: LOW_SHORT_VOL_ACCUM, DARK_BLOCK_ACTIVE, HIGH_SHORT_VOL)
     - Chain vol structure (`data/vol_context_archive.db`: front IV & term slope)
  2. Crypto Supply & Unlock Catalysts:
     - DefiLlama token unlock schedule zip (`data/unlock_schedules/defillama_*.zip`): flags major
       upcoming cliff unlocks (`PRE_UNLOCK_OVERHANG`: +1..+14d) and post-unlock relief windows
       (`POST_UNLOCK_RELIEF`: -5..0d), paired with local `data/crypto_market.db` spot & perp funding.

Evidence label: UNCHECKED / WATCHLIST (never overrides PICK_TRUST.md C1/C2).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import zipfile
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.paths import repo_path

UNLOCK_COIN_FILES: Dict[str, str] = {
    "APT": "aptos.json",
    "ARB": "arbitrum-foundation.json",
    "AVAX": "avalanche.json",
    "TIA": "celestia.json",
    "ENA": "ethena.json",
    "NEAR": "near-protocol.json",
    "ONDO": "ondo-finance.json",
    "OP": "optimism-foundation.json",
    "SEI": "sei.json",
    "SOL": "solana.json",
    "SUI": "sui-foundation.json",
    "UNI": "uniswap.json",
    "AAVE": "aave.json",
}


def _finite(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def scan_equity_forced_flows(
    *,
    edgar_db: str = "data/edgar_events.db",
    finra_db: str = "data/finra_flow.db",
    occ_db: str = "data/occ_oi.db",
    ohlcv_db: str = "data/equity_ohlcv.db",
    vol_db: str = "data/vol_context_archive.db",
    today: Optional[dt.date] = None,
    limit: int = 8,
) -> List[Dict[str, Any]]:
    """Aggregate SEC EDGAR 13D/Spinoffs + OCC UOA + FINRA Dark-Pool / RegSHO into ranked convergence signals."""
    ref = today or dt.date.today()
    by_sym: Dict[str, Dict[str, Any]] = {}

    def _slot(sym: str) -> Dict[str, Any]:
        s = sym.upper().strip()
        if s not in by_sym:
            by_sym[s] = {
                "symbol": s,
                "signals": [],
                "bull_votes": 0,
                "bear_votes": 0,
                "score": 0.0,
                "edgar": None,
                "occ": None,
                "finra": None,
                "last_close": None,
                "front_iv": None,
                "iv_term_ratio": None,
            }
        return by_sym[s]

    # 1. SEC EDGAR Spinoffs, Activist 13D, Guidance 8-K (last 35 days)
    ep = Path(repo_path(edgar_db))
    if ep.is_file():
        try:
            cutoff = (ref - dt.timedelta(days=35)).isoformat()
            with closing(sqlite3.connect(ep.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                rows = con.execute(
                    "SELECT event_type, ticker, filed_date, summary, metric_value "
                    "FROM edgar_events WHERE filed_date >= ? ORDER BY filed_date DESC LIMIT 120",
                    (cutoff,),
                ).fetchall()
            for etype, tk, fdate, summ, mval in rows:
                sym = str(tk or "").upper().strip()
                if not sym or len(sym) > 6:
                    continue
                et = str(etype or "").upper()
                if et not in ("SPINOFF_FORM10", "ACTIVIST_13D", "GUIDANCE_8K", "NET_BUYBACK_QUALITY"):
                    continue
                sl = _slot(sym)
                if sl["edgar"] is not None:
                    continue
                sl["edgar"] = {
                    "event_type": et,
                    "filed_date": str(fdate)[:10],
                    "summary": str(summ or "")[:120],
                    "metric_value": _finite(mval),
                }
                wt = 3.2 if et in ("ACTIVIST_13D", "SPINOFF_FORM10") else 1.8
                sl["score"] += wt
                sl["bull_votes"] += 1
                sl["signals"].append(f"EDGAR {et.replace('_', ' ')} ({str(fdate)[:10]})")
        except sqlite3.Error:
            pass

    # 2. OCC Unusual Options Activity (CALL_OI_SURGE / PUT_OI_SURGE / HIGH_VOL_OI)
    op = Path(repo_path(occ_db))
    if op.is_file():
        try:
            from src.occ_archive import scan_occ_uoa

            for sig in scan_occ_uoa(db_path=str(op), limit=30):
                lbl = str(sig.signal_label or "").upper()
                if lbl == "NEUTRAL":
                    continue
                sl = _slot(sig.symbol)
                sl["occ"] = sig.to_dict()
                sl["score"] += 2.6 if "SURGE" in lbl else 1.8
                if lbl == "CALL_OI_SURGE" or (lbl == "HIGH_VOL_OI" and (sig.call_share_pct or 50.0) >= 58.0):
                    sl["bull_votes"] += 1
                elif lbl == "PUT_OI_SURGE" or (lbl == "HIGH_VOL_OI" and (sig.call_share_pct or 50.0) <= 42.0):
                    sl["bear_votes"] += 1
                sl["signals"].append(
                    f"OCC {lbl.replace('_', ' ')} (vol/OI {sig.vol_to_oi:.2f}x)"
                    if sig.vol_to_oi is not None else f"OCC {lbl.replace('_', ' ')}"
                )
        except Exception:
            pass

    # 3. FINRA RegSHO Short-Vol & ATS Dark-Pool Blocks
    fp = Path(repo_path(finra_db))
    if fp.is_file():
        try:
            from src.finra_flow import scan_finra_flow_signals

            for fsig in scan_finra_flow_signals(db_path=str(fp), limit=35):
                lbl = str(fsig.signal_label or "").upper()
                if lbl == "NEUTRAL":
                    continue
                sl = _slot(fsig.symbol)
                sl["finra"] = fsig.to_dict()
                sl["score"] += 2.2
                if lbl in ("LOW_SHORT_VOL_ACCUM", "DARK_BLOCK_ACTIVE"):
                    sl["bull_votes"] += 1
                elif lbl == "HIGH_SHORT_VOL":
                    sl["bear_votes"] += 1
                sl["signals"].append(f"FINRA {lbl.replace('_', ' ')} ({fsig.short_ratio * 100:.0f}% short vol)")
        except Exception:
            pass

    if not by_sym:
        return []

    # Enrich with local OHLCV price & vol context (prefer liquid tickers in equity_ohlcv.db)
    ohlcv_p = Path(repo_path(ohlcv_db))
    vol_p = Path(repo_path(vol_db))
    eq_closes: Dict[str, Tuple[float, str, Optional[float]]] = {}
    if ohlcv_p.is_file():
        try:
            with closing(sqlite3.connect(ohlcv_p.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                for sym in list(by_sym.keys()):
                    rows = con.execute(
                        "SELECT date, close FROM ohlcv WHERE ticker = ? AND close IS NOT NULL ORDER BY date DESC LIMIT 21",
                        (sym,),
                    ).fetchall()
                    if rows:
                        last_c = float(rows[0][1])
                        r20 = ((last_c / float(rows[-1][1])) - 1.0) * 100.0 if len(rows) >= 15 and float(rows[-1][1]) > 0 else None
                        eq_closes[sym] = (round(last_c, 2), str(rows[0][0])[:10], round(r20, 2) if r20 is not None else None)
        except sqlite3.Error:
            pass

    vol_map: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if vol_p.is_file():
        try:
            with closing(sqlite3.connect(vol_p.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                for sym in list(by_sym.keys()):
                    row = con.execute(
                        "SELECT front_iv, iv_term_ratio FROM symbol_chain_structure "
                        "WHERE upper(symbol) = ? ORDER BY snap_date DESC LIMIT 1",
                        (sym,),
                    ).fetchone()
                    if row:
                        vol_map[sym] = (_finite(row[0]), _finite(row[1]))
        except sqlite3.Error:
            pass

    ranked: List[Dict[str, Any]] = []
    for sym, sl in by_sym.items():
        n_sources = sum(1 for k in ("edgar", "occ", "finra") if sl[k] is not None)
        # Multi-source convergence gets a major priority bonus!
        score = float(sl["score"]) + (3.5 if n_sources >= 2 else 0.0) + (2.0 if n_sources >= 3 else 0.0)
        if sym in eq_closes:
            sl["last_close"], sl["as_of"], sl["ret_20d_pct"] = eq_closes[sym]
            score += 1.5  # Tracked liquid ticker in local OHLCV
        else:
            sl["as_of"] = None
            sl["ret_20d_pct"] = None
        if sym in vol_map:
            sl["front_iv"], sl["iv_term_ratio"] = vol_map[sym]
            score += 0.8

        direction = "bear" if sl["bear_votes"] > sl["bull_votes"] else "bull"
        sl["convergence_count"] = n_sources
        sl["direction"] = direction
        sl["score"] = round(score, 2)
        sl["summary"] = f"{sym} ({direction.upper()}, {n_sources} flow source{'s' if n_sources != 1 else ''}): " + " · ".join(sl["signals"])
        ranked.append(sl)

    ranked.sort(key=lambda x: (-int(x["convergence_count"]), -float(x["score"]), str(x["symbol"])))
    return ranked[:limit]


def scan_crypto_unlock_catalysts(
    *,
    unlock_dir: str = "data/unlock_schedules",
    crypto_market_db: str = "data/crypto_market.db",
    today: Optional[dt.date] = None,
    window_past_days: int = 5,
    window_future_days: int = 14,
    limit: int = 6,
) -> List[Dict[str, Any]]:
    """Scan local DefiLlama token unlock zip for major upcoming cliff overhangs and post-unlock relief windows."""
    ref = today or dt.date.today()
    u_dir = Path(repo_path(unlock_dir))
    if not u_dir.is_dir():
        return []
    zips = sorted(u_dir.glob("defillama_*.zip"), reverse=True)
    if not zips:
        return []
    zip_path = zips[0]

    # Load optional crypto spot & funding from crypto_market.db
    spot_by_coin: Dict[str, float] = {}
    fund_by_coin: Dict[str, float] = {}
    cdb = Path(repo_path(crypto_market_db))
    if cdb.is_file():
        try:
            from src.crypto_desk.db import load_funding_history, load_perp_candles

            now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
            for coin in UNLOCK_COIN_FILES:
                df = load_perp_candles(coin, "1d", limit=3, db_path=str(cdb))
                if df is not None and not df.empty:
                    px = _finite(df["close"].iloc[-1])
                    if px and px > 0:
                        spot_by_coin[coin] = px
                fdf = load_funding_history(coin, start_ms=now_ms - 14 * 86_400_000, db_path=str(cdb))
                if fdf is not None and not fdf.empty and "funding_rate" in fdf.columns:
                    rates = [float(x) for x in fdf["funding_rate"].tail(8).tolist() if math.isfinite(float(x))]
                    if rates:
                        fund_by_coin[coin] = round((sum(rates) / len(rates)) * 24.0 * 365.0 * 100.0, 1)
        except Exception:
            pass

    events_out: List[Dict[str, Any]] = []
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = set(zf.namelist())
            for coin, fname in UNLOCK_COIN_FILES.items():
                if fname not in names:
                    continue
                try:
                    raw = json.loads(zf.read(fname).decode("utf-8", errors="replace"))
                except (ValueError, KeyError):
                    continue
                meta = raw.get("metadata") if isinstance(raw, Mapping) else None
                evs = meta.get("events") if isinstance(meta, Mapping) else None
                if not isinstance(evs, list):
                    continue

                # Group cliff events by date for this coin so multiple buckets on the same day aggregate cleanly
                by_day: Dict[str, Tuple[float, List[str]]] = {}
                for e in evs:
                    if not isinstance(e, Mapping):
                        continue
                    utype = str(e.get("unlockType") or "").lower()
                    if utype != "cliff":
                        continue
                    ts = _finite(e.get("timestamp"))
                    if ts is None or ts <= 0:
                        continue
                    ev_date = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).date()
                    delta_d = (ev_date - ref).days
                    if not (-window_past_days <= delta_d <= window_future_days):
                        continue
                    toks = e.get("noOfTokens")
                    amt = 0.0
                    if isinstance(toks, list) and toks:
                        amt = sum(float(x) for x in toks if _finite(x) is not None and float(x) > 0)
                    else:
                        tok_f = _finite(toks)
                        if tok_f is not None:
                            amt = tok_f
                    if amt <= 0:
                        continue
                    ds = ev_date.isoformat()
                    cat = str(e.get("category") or "unlock").strip()
                    prev_amt, prev_cats = by_day.get(ds, (0.0, []))
                    by_day[ds] = (prev_amt + amt, [*prev_cats, cat])

                # Skip daily recurring emission schedules that DefiLlama tags as 'cliff' (>= 4 days in window)
                if len(by_day) >= 4:
                    continue

                # Keep the single most material / nearest discrete cliff event per coin
                best_day = min(by_day.keys(), key=lambda d: (abs((dt.date.fromisoformat(d) - ref).days), -by_day[d][0])) if by_day else None
                for ds in ([best_day] if best_day else []):
                    tot_tokens, cats = by_day[ds]
                    ev_date = dt.date.fromisoformat(ds)
                    delta_d = (ev_date - ref).days
                    px = spot_by_coin.get(coin)
                    usd_val = round(tot_tokens * px, 0) if px is not None else None
                    # Skip tiny daily dust cliffs (< $1M when spot known)
                    if usd_val is not None and usd_val < 1_000_000.0:
                        continue
                    f_apr = fund_by_coin.get(coin)
                    if delta_d > 0:
                        phase = "PRE_UNLOCK_OVERHANG"
                        direction = "bear"
                        note = (
                            f"{coin} has a cliff unlock in {delta_d}d ({ds}, {tot_tokens:,.0f} tokens"
                            + (f" ≈ ${usd_val / 1e6:.1f}M" if usd_val is not None else "")
                            + ") — pre-unlock hedging overhang; avoid chasing leveraged longs before the date."
                        )
                    else:
                        phase = "POST_UNLOCK_RELIEF"
                        direction = "bull"
                        note = (
                            f"{coin} passed its cliff unlock {abs(delta_d)}d ago ({ds}, {tot_tokens:,.0f} tokens"
                            + (f" ≈ ${usd_val / 1e6:.1f}M" if usd_val is not None else "")
                            + ") — overhang cleared; watch for post-unlock relief drift"
                            + (f" (funding {f_apr:+.1f}% APR)." if f_apr is not None else ".")
                        )
                    events_out.append({
                        "coin": coin,
                        "unlock_date": ds,
                        "days_away": delta_d,
                        "phase": phase,
                        "direction": direction,
                        "tokens": round(tot_tokens, 2),
                        "est_usd": usd_val,
                        "spot_px": round(px, 4) if px is not None else None,
                        "funding_apr": f_apr,
                        "categories": sorted(set(cats)),
                        "source": zip_path.name,
                        "summary": note,
                    })
    except (zipfile.BadZipFile, OSError):
        return []

    events_out.sort(key=lambda x: (-(float(x["est_usd"] or 0.0)), abs(int(x["days_away"]))))
    return events_out[:limit]


__all__ = [
    "UNLOCK_COIN_FILES",
    "scan_crypto_unlock_catalysts",
    "scan_equity_forced_flows",
]
