"""Intraday Spot-vs-Perp Basis & Funding-Acceleration Trap Radar for high-leverage perp trades.

Pure, zero-I/O analysis combining feeds the desk already caches:
  1. Funding acceleration: current Hyperliquid annualized funding APR vs trailing 24h mean APR.
  2. Cross-venue funding dislocation: Hyperliquid predicted APR vs Binance & Bybit predicted APR.
  3. Spot-vs-perp basis: perp mark vs unit-scaled matched spot price (or oracle premium when spot is absent).
  4. Stalled-price crowding trap: surging funding + rising coin-denominated `oi_base` while 12h price
     stalls (or sits right under/over a resting `structural_shelf` book wall).

Honesty rule: purely descriptive microstructure flags (`unchecked` context), never a directional forecast.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

from src.crypto_desk.pricing import HOURS_PER_YEAR

FUNDING_SURGE_LONG_APR = 0.35        # +35% APR current funding
FUNDING_SURGE_SHORT_APR = -0.25      # -25% APR current funding
FUNDING_ACCEL_DELTA_APR = 0.20       # +/-20% APR jump vs trailing 24h mean
VENUE_SPREAD_APR = 0.20              # +/-20% APR HL dislocation vs Binance/Bybit
BASIS_STRETCH_BPS = 12.0             # +/-12 bps perp premium/discount vs spot (or oracle)
OI_BUILD_PCT = 0.015                 # +1.5% increase in coin-denominated OI over 4h-12h
STALL_MOVE_FRAC = 0.012              # < 1.2% net 12h move while crowding builds
WALL_PROXIMITY_FRAC = 0.015          # within 1.5% of a structural book shelf


def _finite(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _trailing_funding_apr(funding_df: Optional[pd.DataFrame], *, now_ms: int, hours: int = 24) -> Optional[float]:
    if funding_df is None or funding_df.empty or "funding_rate" not in funding_df.columns:
        return None
    df = funding_df
    if "time_ms" in df.columns:
        ts = pd.to_numeric(df["time_ms"], errors="coerce")
        df = df[(ts >= now_ms - hours * 3_600_000) & (ts <= now_ms)]
    rates = pd.to_numeric(df["funding_rate"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(rates) < 4:
        return None
    return float(np.mean(rates)) * HOURS_PER_YEAR


def _recent_price_move(candles_1h: Optional[pd.DataFrame], *, now_ms: int, hours: int = 12) -> Optional[float]:
    if candles_1h is None or candles_1h.empty or "close" not in candles_1h.columns:
        return None
    if "open_time_ms" in candles_1h.columns:
        ts = pd.to_numeric(candles_1h["open_time_ms"], errors="coerce")
        d = candles_1h[ts + 3_600_000 <= now_ms].sort_values("open_time_ms")
    else:
        d = candles_1h
    cl = pd.to_numeric(d["close"], errors="coerce").dropna().to_numpy(dtype=float)
    if len(cl) < hours + 1 or cl[-hours - 1] <= 0:
        return None
    return float(cl[-1] / cl[-hours - 1] - 1.0)


def _oi_change_recent(oi_df: Optional[pd.DataFrame], *, now_ms: int, hours: int = 12) -> Optional[float]:
    if oi_df is None or oi_df.empty or "ts_ms" not in oi_df.columns or "oi_base" not in oi_df.columns:
        return None
    ts = pd.to_numeric(oi_df["ts_ms"], errors="coerce").to_numpy(dtype=float)
    oi = pd.to_numeric(oi_df["oi_base"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(ts) & np.isfinite(oi) & (oi > 0.0) & (ts <= now_ms)
    ts, oi = ts[ok], oi[ok]
    if len(ts) < 2:
        return None
    latest_ts, latest_oi = ts[-1], oi[-1]
    if now_ms - latest_ts > 2 * 3_600_000:
        return None
    target_ts = latest_ts - hours * 3_600_000
    older = np.flatnonzero((ts >= target_ts - 2 * 3_600_000) & (ts <= latest_ts - 3 * 3_600_000))
    if not len(older):
        return None
    # Pick snapshot closest to `target_ts`
    idx = int(older[int(np.argmin(np.abs(ts[older] - target_ts)))])
    base = float(oi[idx])
    return float((latest_oi - base) / base) if base > 0 else None


def _nearby_structural_wall(walls: Sequence[Mapping[str, Any]], *, price: float, side: str) -> Optional[Dict[str, Any]]:
    want = "ask" if side == "long" else "bid"
    cands = []
    for w in walls:
        if str(w.get("side") or "") != want or str(w.get("classification") or "") != "structural_shelf":
            continue
        px = _finite(w.get("px"))
        if px and px > 0:
            dist = (px - price) / price if want == "ask" else (price - px) / price
            if 0.0 <= dist <= WALL_PROXIMITY_FRAC:
                cands.append((dist, dict(w)))
    if not cands:
        return None
    cands.sort(key=lambda x: x[0])
    return cands[0][1]


def analyze_micro_flow(
    coin: str,
    *,
    mark_px: float,
    oracle_px: Optional[float],
    funding_hourly: float,
    now_ms: int,
    funding_df: Optional[pd.DataFrame] = None,
    predicted_fundings: Optional[Mapping[str, Any]] = None,
    spot_px: Optional[float] = None,
    candles_1h: Optional[pd.DataFrame] = None,
    oi_df: Optional[pd.DataFrame] = None,
    walls: Sequence[Mapping[str, Any]] = (),
) -> Dict[str, Any]:
    """Evaluate intraday funding velocity, cross-venue funding spread, spot basis, and crowding traps. Pure."""
    cur_apr = float(funding_hourly) * HOURS_PER_YEAR
    avg_24h_apr = _trailing_funding_apr(funding_df, now_ms=now_ms, hours=24)
    delta_apr = (cur_apr - avg_24h_apr) if avg_24h_apr is not None else None

    # Cross-venue predicted funding comparison (Hyperliquid vs Binance / Bybit)
    hl_pred_apr: Optional[float] = None
    peer_aprs: Dict[str, float] = {}
    if isinstance(predicted_fundings, Mapping):
        for venue, quote in predicted_fundings.items():
            apr = _finite(getattr(quote, "apr_simple", None) if not isinstance(quote, Mapping) else quote.get("apr_simple"))
            if apr is None:
                continue
            v_low = str(venue).lower()
            if "hl" in v_low or "hyper" in v_low:
                hl_pred_apr = apr
            elif "bin" in v_low or "bybit" in v_low:
                peer_aprs[str(venue)] = apr
    ref_hl_apr = hl_pred_apr if hl_pred_apr is not None else cur_apr
    peer_med_apr = float(np.median(list(peer_aprs.values()))) if peer_aprs else None
    venue_spread_apr = (ref_hl_apr - peer_med_apr) if peer_med_apr is not None else None

    # Perp-vs-spot basis (bps); fallback to mark-vs-oracle premium if no matched spot
    basis_bps: Optional[float] = None
    basis_source = "unavailable"
    if spot_px is not None and math.isfinite(spot_px) and spot_px > 0 and mark_px > 0:
        basis_bps = (mark_px / spot_px - 1.0) * 10_000.0
        basis_source = "hl_spot"
    elif oracle_px is not None and math.isfinite(oracle_px) and oracle_px > 0 and mark_px > 0:
        basis_bps = (mark_px / oracle_px - 1.0) * 10_000.0
        basis_source = "oracle"

    move_12h = _recent_price_move(candles_1h, now_ms=now_ms, hours=12)
    oi_12h = _oi_change_recent(oi_df, now_ms=now_ms, hours=12)

    flags: List[Dict[str, str]] = []
    lines: List[str] = []

    long_surge = cur_apr >= FUNDING_SURGE_LONG_APR and (delta_apr is None or delta_apr >= FUNDING_ACCEL_DELTA_APR)
    short_surge = cur_apr <= FUNDING_SURGE_SHORT_APR and (delta_apr is None or delta_apr <= -FUNDING_ACCEL_DELTA_APR)
    if long_surge:
        d_txt = f" ({delta_apr * 100:+.0f}% vs 24h avg)" if delta_apr is not None else ""
        flags.append({"code": "FUNDING_SURGE_LONG", "severity": "warning",
                      "text": f"Long funding surging at {cur_apr * 100:+.0f}% APR{d_txt}"})
    elif short_surge:
        d_txt = f" ({delta_apr * 100:+.0f}% vs 24h avg)" if delta_apr is not None else ""
        flags.append({"code": "FUNDING_SURGE_SHORT", "severity": "warning",
                      "text": f"Short funding surging at {cur_apr * 100:+.0f}% APR{d_txt}"})

    if venue_spread_apr is not None and abs(venue_spread_apr) >= VENUE_SPREAD_APR:
        who = "longs crowded on HL" if venue_spread_apr > 0 else "shorts crowded on HL"
        flags.append({"code": "HL_VENUE_DISLOCATION", "severity": "warning",
                      "text": f"HL funding {venue_spread_apr * 100:+.0f}% APR vs Binance/Bybit ({who})"})

    if basis_bps is not None and abs(basis_bps) >= BASIS_STRETCH_BPS:
        kind = "perp chasing above" if basis_bps > 0 else "perp lagging below"
        src_lbl = "HL spot" if basis_source == "hl_spot" else "spot oracle"
        flags.append({"code": "BASIS_STRETCH", "severity": "info",
                      "text": f"{basis_bps:+.1f} bps basis ({kind} {src_lbl})"})

    # Crowding trap: funding surging + OI climbing while price stalls (or hits a resting shelf wall)
    stalled = move_12h is not None and abs(move_12h) <= STALL_MOVE_FRAC
    oi_building = oi_12h is not None and oi_12h >= OI_BUILD_PCT
    if long_surge and (oi_building or stalled):
        wall = _nearby_structural_wall(walls, price=mark_px, side="long")
        if oi_building and stalled and oi_12h is not None and move_12h is not None:
            flags.append({"code": "CROWDED_LONG_TRAP", "severity": "warning",
                          "text": f"Late-long trap risk: funding {cur_apr * 100:+.0f}% APR + OI {oi_12h * 100:+.1f}% while 12h price stalled ({move_12h * 100:+.1f}%)"})
        elif wall is not None:
            flags.append({"code": "LONG_INTO_SHELF", "severity": "warning",
                          "text": f"Crowded longs pushing into a structural ask shelf near ${float(wall['px']):,.0f}"})
    elif short_surge and (oi_building or stalled):
        wall = _nearby_structural_wall(walls, price=mark_px, side="short")
        if oi_building and stalled and oi_12h is not None and move_12h is not None:
            flags.append({"code": "CROWDED_SHORT_TRAP", "severity": "warning",
                          "text": f"Late-short trap risk: funding {cur_apr * 100:+.0f}% APR + OI {oi_12h * 100:+.1f}% while 12h price stalled ({move_12h * 100:+.1f}%)"})
        elif wall is not None:
            flags.append({"code": "SHORT_INTO_SHELF", "severity": "warning",
                          "text": f"Crowded shorts pushing into a structural bid shelf near ${float(wall['px']):,.0f}"})

    if flags:
        lines = [f["text"] + "." for f in flags]
    else:
        b_txt = f", basis {basis_bps:+.1f} bps" if basis_bps is not None else ""
        sp_txt = f", HL vs CEX {venue_spread_apr * 100:+.0f}% APR" if venue_spread_apr is not None else ""
        lines = [f"Intraday perp flow calm: HL funding {cur_apr * 100:+.0f}% APR{sp_txt}{b_txt}; no acute leverage trap flagged."]

    return {
        "coin": coin,
        "asof_ms": int(now_ms),
        "funding_apr": cur_apr,
        "funding_24h_avg_apr": avg_24h_apr,
        "funding_accel_apr": delta_apr,
        "hl_predicted_apr": hl_pred_apr,
        "peer_median_apr": peer_med_apr,
        "venue_spread_apr": venue_spread_apr,
        "basis_bps": basis_bps,
        "basis_source": basis_source,
        "move_12h": move_12h,
        "oi_12h_change": oi_12h,
        "flags": flags,
        "lines": lines,
        "status": "warning" if any(f["severity"] == "warning" for f in flags) else "calm",
    }


__all__ = ["analyze_micro_flow"]
