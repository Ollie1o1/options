"""Broad Market Stock & ETF Screener (`src/topdown/broad_screener.py`).

Scans ALL liquid tickers in `data/equity_ohlcv.db` (375..835+ US & Canadian stocks/ETFs)
in <0.5s with zero network I/O and zero opaque magic scores. Every metric is purely
descriptive (12-1m momentum, distance vs 200d SMA, distance from 52w high, RSI(2), RV20,
dollar volume, sector Outlook posture, archived-options availability, and flow hotlist tags).
"""
from __future__ import annotations

import datetime as dt
import os
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from src.both_sides import discover_signs
from src.equity_playbooks.indicators import (
    mom_12_1_series,
    sma,
    trailing_median_dollar_vol,
    trailing_rv,
    wilder_rsi,
)
from src.equity_playbooks.universe import (
    CORE_ETFS,
    build_dynamic_hotlist,
    build_expanded_universe,
)
from src.paths import repo_path
from src.radar.scanners import (
    LIQUID_ETF_UNIVERSE,
    _load_recent_post_earnings_crashes,
    _load_upcoming_earnings_map,
    get_sector_etf,
)

_ALL_KNOWN_ETFS = frozenset(LIQUID_ETF_UNIVERSE) | frozenset(CORE_ETFS)


def _archived_chain_symbols(chain_db: str = "data/chain_archive.db") -> set[str]:
    full = repo_path(chain_db)
    if not os.path.exists(full):
        return set()
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "chain_snapshots" not in tables:
                return set()
            return {
                str(r[0]).upper()
                for r in con.execute("SELECT DISTINCT symbol FROM chain_snapshots").fetchall()
                if r and r[0]
            }
        finally:
            con.close()
    except Exception:
        return set()


def _occ_symbol_count(occ_db: str = "data/occ_oi.db") -> int:
    full = repo_path(occ_db)
    if not os.path.exists(full):
        return 0
    try:
        con = sqlite3.connect(f"file:{full}?mode=ro", uri=True)
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "occ_daily_oi" not in tables:
                return 0
            row = con.execute("SELECT COUNT(DISTINCT symbol) FROM occ_daily_oi").fetchone()
            return int(row[0] or 0) if row else 0
        finally:
            con.close()
    except Exception:
        return 0


def get_universe_coverage_stats(
    *,
    ohlcv_count: Optional[int] = None,
    ohlcv_tickers: Optional[Iterable[str]] = None,
    ohlcv_db: str = "data/equity_ohlcv.db",
    chain_db: str = "data/chain_archive.db",
    occ_db: str = "data/occ_oi.db",
) -> Dict[str, Any]:
    """Return live counts of symbols covered across OHLCV, Options Archive, OCC & Dynamic Hotlist.

    With `ohlcv_tickers`, only those on the target list count, so the coverage can never pass the target ("819 / 817").
    """
    from src.alpha.options_for_shares import CORE_CHAIN_UNIVERSE, EXPANDED_CHAIN_UNIVERSE

    target = {str(s).upper() for s in build_expanded_universe()}
    if ohlcv_tickers is not None:
        ohlcv_count = len(target & {str(s).upper() for s in ohlcv_tickers})
    if ohlcv_count is None:
        full_o = repo_path(ohlcv_db)
        ohlcv_count = 0
        if os.path.exists(full_o):
            try:
                con = sqlite3.connect(f"file:{full_o}?mode=ro", uri=True)
                try:
                    from src.equity_playbooks.backtest import OHLCV_TICKERS_CTE

                    row = con.execute(OHLCV_TICKERS_CTE + "SELECT COUNT(*) FROM t WHERE tk IS NOT NULL").fetchone()
                    ohlcv_count = int(row[0] or 0) if row else 0
                finally:
                    con.close()
            except Exception:
                pass

    archived_syms = _archived_chain_symbols(chain_db)
    hotlist = build_dynamic_hotlist(limit=40, occ_db=occ_db)
    expanded_target = len(target)

    return {
        "ohlcv_count": int(ohlcv_count),
        "expanded_target_count": expanded_target,
        "can_expand_more": int(ohlcv_count) < max(0, expanded_target - 25),
        "archived_chains_count": len(archived_syms),
        "core_options_count": len(CORE_CHAIN_UNIVERSE),
        "broad_options_count": len(EXPANDED_CHAIN_UNIVERSE),
        "occ_symbols_count": _occ_symbol_count(occ_db),
        "hotlist_count": len(hotlist),
        "hotlist_tickers": hotlist,
    }


def build_broad_stock_screen(
    ohlcv: Dict[str, Tuple[List[str], np.ndarray, np.ndarray]],
    *,
    posture_map: Optional[Dict[str, str]] = None,
    chain_db: str = "data/chain_archive.db",
    min_price: float = 5.0,
    min_dv20_m: float = 10.0,
    limit: int = 600,
) -> List[Dict[str, Any]]:
    """Screen EVERY liquid stock & ETF in `ohlcv` with descriptive trend, momentum, dip & vol fields."""
    postures = posture_map or {}
    archived_syms = _archived_chain_symbols(chain_db)
    hotlist_set = set(build_dynamic_hotlist(limit=50))
    earnings_map: Dict[str, int] = {}
    crash_flags: Dict[str, str] = {}
    try:
        earnings_map = {k: int(v) for k, v in (_load_upcoming_earnings_map() or {}).items()}
    except Exception:
        pass
    try:
        crash_flags = dict(_load_recent_post_earnings_crashes(ohlcv) or {})
    except Exception:
        pass

    spy_last_d: Optional[dt.date] = None
    if "SPY" in ohlcv and ohlcv["SPY"][0]:
        try:
            spy_last_d = dt.date.fromisoformat(str(ohlcv["SPY"][0][-1])[:10])
        except ValueError:
            spy_last_d = None

    rows: List[Dict[str, Any]] = []
    for sym, (ds, cs, vs) in ohlcv.items():
        if len(cs) < 60:
            continue
        if spy_last_d is not None and ds:
            try:
                if (spy_last_d - dt.date.fromisoformat(str(ds[-1])[:10])).days > 10:
                    continue
            except ValueError:
                pass

        spot = float(cs[-1])
        if not np.isfinite(spot) or spot < min_price:
            continue

        dv20_raw = float(trailing_median_dollar_vol(cs, vs, 20)[-1]) if len(vs) >= 20 else 0.0
        dv20_m = (dv20_raw / 1e6) if np.isfinite(dv20_raw) else 0.0
        is_etf = sym in _ALL_KNOWN_ETFS or sym.endswith(".TO")
        if not is_etf and dv20_m < min_dv20_m:
            continue

        ret1 = float(cs[-1] / cs[-2] - 1.0) * 100.0 if len(cs) >= 2 and cs[-2] > 0 else 0.0
        ret5 = float(cs[-1] / cs[-6] - 1.0) * 100.0 if len(cs) >= 6 and cs[-6] > 0 else 0.0
        ret3 = float(cs[-1] / cs[-4] - 1.0) if len(cs) >= 4 and cs[-4] > 0 else 0.0

        s200 = float(sma(cs, 200)[-1]) if len(cs) >= 200 else float("nan")
        dist200 = ((spot / s200) - 1.0) * 100.0 if (np.isfinite(s200) and s200 > 0) else None
        mom12_1_raw = float(mom_12_1_series(cs)[-1]) if len(cs) >= 253 else float("nan")
        mom12_1 = round(mom12_1_raw * 100.0, 1) if np.isfinite(mom12_1_raw) else None
        rsi2_raw = float(wilder_rsi(cs, 2)[-1]) if len(cs) >= 10 else float("nan")
        rsi2 = round(rsi2_raw, 1) if np.isfinite(rsi2_raw) else None
        rv20_raw = float(trailing_rv(cs, 20)[-1]) if len(cs) >= 25 else float("nan")
        rv20_pct = round(rv20_raw * 100.0, 1) if np.isfinite(rv20_raw) else None

        hi52 = float(np.max(cs[-252:])) if len(cs) >= 20 else spot
        lo52 = float(np.min(cs[-252:])) if len(cs) >= 20 else spot
        dist_hi52 = round(((spot / hi52) - 1.0) * 100.0, 1) if hi52 > 0 else None
        pos_52w_pct = (
            round(max(0.0, min(100.0, ((spot - lo52) / (hi52 - lo52)) * 100.0)), 1)
            if hi52 > lo52
            else (100.0 if hi52 > 0 else None)
        )
        spark_21d = [round(float(x), 2) for x in cs[-21:] if np.isfinite(x)]

        sec = sym if is_etf and sym in postures else get_sector_etf(sym)
        posture = str(postures.get(sec, "NEUTRAL")) if sec else "NEUTRAL"
        has_opt = sym in archived_syms
        in_hot = sym in hotlist_set

        tags: List[str] = []
        flags: List[str] = []
        if is_etf:
            tags.append("ETF")
        if posture == "FAVOR":
            tags.append("FAVOR_SEC")
        elif posture == "AVOID":
            flags.append("AVOID_SEC")
        if dist200 is not None and dist200 > 0:
            if mom12_1 is not None and mom12_1 > 0 and rsi2 is not None and rsi2 < 10.0 and ret3 <= -0.03 and dv20_m >= 50.0 and not is_etf:
                tags.append("PULLBACK")
            elif mom12_1 is not None and mom12_1 > 5.0 and rsi2 is not None and rsi2 < 20.0 and ret3 <= -0.015 and dv20_m >= 50.0 and not is_etf:
                tags.append("NEAR_PULLBACK")
            if mom12_1 is not None and mom12_1 >= 20.0:
                tags.append("LEADER")
            if dist_hi52 is not None and dist_hi52 >= -5.0:
                tags.append("NEAR_52W_HIGH")
        elif dist200 is not None and dist200 < 0:
            flags.append("BELOW_200D")
        if rsi2 is not None and rsi2 <= 15.0:
            tags.append("OVERSOLD")
        if has_opt:
            tags.append("OPTIONS")
        if in_hot:
            tags.append("HOT_FLOW")

        if sym in earnings_map and earnings_map[sym] <= 7:
            flags.append(f"EARN:{earnings_map[sym]}d")
        if sym in crash_flags:
            flags.append(crash_flags[sym])

        rows.append(
            {
                "ticker": sym,
                "asset_class": "etf" if is_etf else "stock",
                "spot": round(spot, 2),
                "chg_1d_pct": round(ret1, 2),
                "chg_5d_pct": round(ret5, 2),
                "mom_12_1_pct": mom12_1,
                "dist_sma200_pct": round(dist200, 1) if dist200 is not None else None,
                "dist_52w_high_pct": dist_hi52,
                "pos_52w_pct": pos_52w_pct,
                "spark_21d": spark_21d,
                "rsi_2": rsi2,
                "rv20_pct": rv20_pct,
                "dv20_m": round(dv20_m, 1),
                "sector_etf": sec or "—",
                "sector_posture": posture,
                "in_chain_archive": has_opt,
                "in_hotlist": in_hot,
                "tfsa_ok": True,
                "tags": tags,
                "flags": flags,
            }
        )

    # Sort deterministically: active pullback / hot-flow first, then FAVOR sector leaders by 12-1m momentum
    def _rank_key(r: Dict[str, Any]) -> Tuple[int, int, float, float, str]:
        t = r["tags"]
        tier = 0 if "PULLBACK" in t else (1 if "HOT_FLOW" in t else (2 if "FAVOR_SEC" in t and "LEADER" in t else 3))
        above = 0 if "BELOW_200D" not in r["flags"] else 1
        mom = -(r["mom_12_1_pct"] if r["mom_12_1_pct"] is not None else -999.0)
        dv = -(r["dv20_m"] or 0.0)
        return (tier, above, mom, dv, str(r["ticker"]))

    rows.sort(key=_rank_key)
    rows = rows[: max(1, int(limit))]
    for r in rows:
        r["signs"] = discover_signs(r)
    return rows


__all__ = ["build_broad_stock_screen", "get_universe_coverage_stats"]
