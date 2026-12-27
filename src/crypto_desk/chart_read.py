"""Personalized, timeframe-aware Chart Read & Tactical Playbook for the Crypto Desk.

Synthesizes the exact OHLCV bars visible on a chosen timeframe (`5m`, `15m`, `1h`, `1d`) together
with the overlaid line stack (measured DRAW magnets, BREAKS stop-traps, Hyperliquid liquidations,
Deribit GEX, book walls, trapped pain zones, session volatility, micro-flow traps, sweeps, and
pullback plans) and personalizes risk, leverage, fee drag, and heat against the user's own
`CryptoProfile` and live paper `BookState`.

Discipline:
- Pure and deterministic: zero network calls, zero I/O, NaN-safe.
- Never forecasts direction: every read is a structural map + execution hygiene brief.
- Every factor carries its empirical evidence tag from `report_cards.py` (`VALIDATED`, `LEAD`,
  `NO DIFFERENCE`, `FAILED`, `UNCHECKED`, `UNREAD '27`, `STRUCTURAL`).
- Never summarizes forward study returns before their locked read dates (2027-06-01).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk.pricing import FeeSchedule, max_safe_leverage

INTERVAL_META: Dict[str, Dict[str, Any]] = {
    "5m": {
        "label": "5M",
        "word": "5-minute",
        "arena": "scalp / micro-execution",
        "lookback": 48,        # 4 hours
        "reach_atr_mult": 6.0,
        "min_reach_frac": 0.012,
        "stop_atr_mult": 1.6,
        "noise_horizon_h": 4,
        "recent_bars": 6,      # 30m
        "recent_label": "30m",
    },
    "15m": {
        "label": "15M",
        "word": "15-minute",
        "arena": "intraday execution",
        "lookback": 48,        # 12 hours
        "reach_atr_mult": 6.0,
        "min_reach_frac": 0.022,
        "stop_atr_mult": 1.6,
        "noise_horizon_h": 4,
        "recent_bars": 6,      # 90m
        "recent_label": "90m",
    },
    "1h": {
        "label": "1H",
        "word": "hourly",
        "arena": "multi-session swing",
        "lookback": 48,        # 2 days
        "reach_atr_mult": 5.0,
        "min_reach_frac": 0.045,
        "stop_atr_mult": 1.5,
        "noise_horizon_h": 24,
        "recent_bars": 6,      # 6h
        "recent_label": "6h",
    },
    "1d": {
        "label": "1D",
        "word": "daily",
        "arena": "position / multi-day",
        "lookback": 30,        # ~1 month
        "reach_atr_mult": 2.5,
        "min_reach_frac": 0.08,
        "stop_atr_mult": 1.25,
        "noise_horizon_h": 48,
        "recent_bars": 5,      # 5d
        "recent_label": "5d",
    },
}

UNPROVEN_RISK_CAP_PCT: float = 0.50


def _ok(x: Any) -> bool:
    try:
        v = float(x)
        return math.isfinite(v)
    except (TypeError, ValueError):
        return False


def _f(x: Any, default: Optional[float] = None) -> Optional[float]:
    try:
        v = float(x)
        return v if math.isfinite(v) else default
    except (TypeError, ValueError):
        return default


def _px(x: float) -> str:
    ax = abs(x)
    if ax >= 1000:
        return f"${x:,.0f}"
    if ax >= 10:
        return f"${x:,.2f}"
    if ax >= 1:
        return f"${x:,.3f}"
    return f"${x:.4g}"


def _money(x: float) -> str:
    ax = abs(x)
    sign = "-" if x < 0 else ""
    if ax >= 1e9:
        return f"{sign}${ax / 1e9:,.2f}B"
    if ax >= 1e6:
        return f"{sign}${ax / 1e6:,.1f}M"
    if ax >= 1e4:
        return f"{sign}${ax / 1e3:,.0f}k"
    return f"{sign}${ax:,.0f}"


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _spct(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%"


def _extract_ohlc(bars: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalize DataFrame or list-of-dicts bar payloads into float arrays (o, h, l, c)."""
    empty = np.array([], dtype=float)
    if bars is None:
        return empty, empty, empty, empty
    if isinstance(bars, pd.DataFrame):
        if bars.empty:
            return empty, empty, empty, empty
        o = pd.to_numeric(bars["open"], errors="coerce").to_numpy(dtype=float)
        h = pd.to_numeric(bars["high"], errors="coerce").to_numpy(dtype=float)
        low = pd.to_numeric(bars["low"], errors="coerce").to_numpy(dtype=float)
        c = pd.to_numeric(bars["close"], errors="coerce").to_numpy(dtype=float)
        mask = np.isfinite(o) & np.isfinite(h) & np.isfinite(low) & np.isfinite(c) & (c > 0)
        return o[mask], h[mask], low[mask], c[mask]
    if isinstance(bars, Sequence):
        os_, hs_, ls_, cs_ = [], [], [], []
        for b in bars:
            if not isinstance(b, Mapping):
                continue
            ov = _f(b.get("o", b.get("open")))
            hv = _f(b.get("h", b.get("high")))
            lv = _f(b.get("l", b.get("low")))
            cv = _f(b.get("c", b.get("close")))
            if ov is not None and hv is not None and lv is not None and cv is not None and cv > 0:
                os_.append(ov)
                hs_.append(hv)
                ls_.append(lv)
                cs_.append(cv)
        if not cs_:
            return empty, empty, empty, empty
        return np.asarray(os_, float), np.asarray(hs_, float), np.asarray(ls_, float), np.asarray(cs_, float)
    return empty, empty, empty, empty


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    if len(arr) == 0:
        return arr.copy()
    alpha = 2.0 / (span + 1.0)
    out = np.empty_like(arr, dtype=float)
    out[0] = arr[0]
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1.0 - alpha) * out[i - 1]
    return out


def _analyze_bars(bars: Any, interval: str, live_price: float) -> Dict[str, Any]:
    """Compute timeframe-native microstructure diagnostics strictly from visible OHLC bars."""
    meta = INTERVAL_META.get(interval, INTERVAL_META["1d"])
    o, h, low, c = _extract_ohlc(bars)
    n = len(c)
    if n < 5:
        return {
            "available": False,
            "n_bars": n,
            "structure": "unknown",
            "structure_label": "Waiting for bars",
            "vol_state": "normal",
            "vol_ratio": None,
            "bar_atr": None,
            "bar_atr_pct": None,
            "range_pos": None,
            "range_hi": None,
            "range_lo": None,
            "range_span_pct": None,
            "ema20": None,
            "ema50": None,
            "stretch_atr": None,
            "ema20_slope_atr": None,
            "ret_recent": None,
            "wick_bias": "balanced",
        }

    # True range series
    prev_c = np.r_[c[0], c[:-1]]
    tr = np.maximum(h - low, np.maximum(np.abs(h - prev_c), np.abs(low - prev_c)))
    atr_win = min(14, n)
    bar_atr = float(np.mean(tr[-atr_win:]))
    ref_px = live_price if live_price > 0 else float(c[-1])
    bar_atr_pct = bar_atr / ref_px if ref_px > 0 else 0.0

    # Volatility regime (recent 8 bars vs 48-bar baseline)
    vol_ratio: Optional[float] = None
    vol_state = "normal"
    if n >= 20:
        base_n = min(48, n)
        base_tr = float(np.mean(tr[-base_n:]))
        rec_tr = float(np.mean(tr[-min(8, n):]))
        if base_tr > 0:
            vol_ratio = rec_tr / base_tr
            if vol_ratio <= 0.72:
                vol_state = "compression"
            elif vol_ratio >= 1.40:
                vol_state = "expansion"

    # Rolling Donchian range position
    lb = min(int(meta["lookback"]), n)
    r_hi = float(np.max(h[-lb:]))
    r_lo = float(np.min(low[-lb:]))
    r_span = r_hi - r_lo
    range_pos = (ref_px - r_lo) / r_span if r_span > 0 else 0.5
    range_pos = max(0.0, min(1.0, range_pos))
    range_span_pct = r_span / ref_px if ref_px > 0 else 0.0

    # EMA20 / EMA50 slope & stretch
    e20 = _ema(c, 20)
    ema20 = float(e20[-1])
    ema50 = float(_ema(c, 50)[-1]) if n >= 30 else None
    stretch_atr = (ref_px - ema20) / bar_atr if bar_atr > 0 else 0.0
    slope_lb = min(5, n - 1)
    ema20_slope_atr = (e20[-1] - e20[-1 - slope_lb]) / bar_atr if (bar_atr > 0 and slope_lb > 0) else 0.0

    # Recent momentum
    rb = min(int(meta["recent_bars"]), n - 1)
    ret_recent = (ref_px / float(c[-1 - rb]) - 1.0) if (rb > 0 and c[-1 - rb] > 0) else 0.0

    # Wick asymmetry over the last 4 completed/active bars
    w_n = min(4, n)
    upper_w = h[-w_n:] - np.maximum(o[-w_n:], c[-w_n:])
    lower_w = np.minimum(o[-w_n:], c[-w_n:]) - low[-w_n:]
    spans = np.maximum(h[-w_n:] - low[-w_n:], 1e-12)
    up_ratio = float(np.mean(upper_w / spans))
    dn_ratio = float(np.mean(lower_w / spans))
    wick_bias = "balanced"
    if up_ratio >= 0.36 and up_ratio > dn_ratio * 1.45:
        wick_bias = "upper_rejection"
    elif dn_ratio >= 0.36 and dn_ratio > up_ratio * 1.45:
        wick_bias = "lower_absorption"

    # Swing / fractal structure over recent half vs prior half
    half = max(4, lb // 2)
    first_hi = float(np.max(h[-lb:-half])) if lb > half else r_hi
    second_hi = float(np.max(h[-half:]))
    first_lo = float(np.min(low[-lb:-half])) if lb > half else r_lo
    second_lo = float(np.min(low[-half:]))

    hh = second_hi > first_hi + 0.15 * bar_atr
    hl = second_lo > first_lo + 0.15 * bar_atr
    lh = second_hi < first_hi - 0.15 * bar_atr
    ll = second_lo < first_lo - 0.15 * bar_atr

    if vol_state == "compression" or (lh and hl and range_span_pct > 0):
        structure = "coil"
        structure_label = "Compression / Coil"
    elif range_pos >= 0.88 and (ema20_slope_atr > 0.25 or vol_state == "expansion"):
        structure = "breakout_up"
        structure_label = "Pressing Range Highs"
    elif range_pos <= 0.12 and (ema20_slope_atr < -0.25 or vol_state == "expansion"):
        structure = "breakdown"
        structure_label = "Pressing Range Lows"
    elif (hh and hl) or (ema20_slope_atr >= 0.45 and ref_px > ema20):
        structure = "uptrend"
        structure_label = "Uptrend (HH/HL)"
    elif (lh and ll) or (ema20_slope_atr <= -0.45 and ref_px < ema20):
        structure = "downtrend"
        structure_label = "Downtrend (LH/LL)"
    else:
        structure = "range"
        structure_label = "Range-Bound Chop"

    return {
        "available": True,
        "n_bars": n,
        "structure": structure,
        "structure_label": structure_label,
        "vol_state": vol_state,
        "vol_ratio": round(vol_ratio, 2) if vol_ratio is not None else None,
        "bar_atr": bar_atr,
        "bar_atr_pct": bar_atr_pct,
        "range_pos": round(range_pos, 3),
        "range_hi": r_hi,
        "range_lo": r_lo,
        "range_span_pct": range_span_pct,
        "ema20": ema20,
        "ema50": ema50,
        "stretch_atr": round(stretch_atr, 2),
        "ema20_slope_atr": round(ema20_slope_atr, 2),
        "ret_recent": ret_recent,
        "wick_bias": wick_bias,
        "upper_wick_share": round(up_ratio, 2),
        "lower_wick_share": round(dn_ratio, 2),
    }


def _collect_nearby_lines(
    screen: Mapping[str, Any],
    price: float,
    reach: float,
    bar_atr: float,
) -> Dict[str, Any]:
    """Gather and rank every overlaid chart line within the timeframe's actionable reach."""
    above_draws: List[Dict[str, Any]] = []
    below_draws: List[Dict[str, Any]] = []
    above_breaks: List[Dict[str, Any]] = []
    below_breaks: List[Dict[str, Any]] = []
    above_other: List[Dict[str, Any]] = []
    below_other: List[Dict[str, Any]] = []

    def dist_entry(px_val: float, base: Dict[str, Any]) -> Dict[str, Any]:
        df = (px_val - price) / price
        return {
            **base,
            "price": px_val,
            "dist_frac": df,
            "abs_dist": abs(px_val - price),
            "dist_bar_atr": abs(px_val - price) / bar_atr if bar_atr > 0 else 0.0,
        }

    # 1. Intraday measured DRAW levels (equal_1h, round)
    for x in screen.get("intraday_levels") or []:
        p = _f(x.get("price"))
        if p is None or p <= 0 or abs(p - price) > reach:
            continue
        item = dist_entry(p, {
            "kind": str(x.get("kind") or "intraday"),
            "label": str(x.get("label") or "Intraday DRAW"),
            "card_key": str(x.get("card_key") or ""),
            "grade": str(x.get("grade") or "LEAD"),
            "finding": str(x.get("finding") or "DRAW"),
            "p_touch": _f(x.get("p_touch")),
        })
        (above_draws if p > price else below_draws).append(item)

    # 2. Daily key levels (PDH/PDL BREAKS + other swings)
    for x in screen.get("levels") or []:
        p = _f(x.get("price"))
        if p is None or p <= 0 or abs(p - price) > reach:
            continue
        finding = str(x.get("finding") or "")
        item = dist_entry(p, {
            "kind": "daily_level",
            "label": str(x.get("label") or "Key level"),
            "tags": list(x.get("tags") or []),
            "card_key": str(x.get("card_key") or ""),
            "grade": str(x.get("grade") or "NO DIFFERENCE"),
            "finding": finding,
            "p_touch": _f(x.get("p_touch")),
        })
        if finding == "BREAKS":
            (above_breaks if p > price else below_breaks).append(item)
        else:
            (above_other if p > price else below_other).append(item)

    for lst in (above_draws, below_draws, above_breaks, below_breaks, above_other, below_other):
        lst.sort(key=lambda r: r["abs_dist"])

    # 3. Hyperliquid liquidation clusters within reach
    liq_above: List[Dict[str, Any]] = []
    liq_below: List[Dict[str, Any]] = []
    liq_map = (screen.get("liq") or {}).get("map") if isinstance(screen.get("liq"), Mapping) else None
    if isinstance(liq_map, Mapping):
        for c in liq_map.get("clusters") or []:
            p = _f(c.get("px"))
            u = _f(c.get("value_usd"), 0.0) or 0.0
            if p is None or p <= 0 or abs(p - price) > reach or u <= 0:
                continue
            item = dist_entry(p, {
                "kind": "hl_liq",
                "side": str(c.get("side") or ""),
                "usd": u,
                "label": f"HL {c.get('side')} liqs ({_money(u)})",
                "card_key": "line:hl_liq",
                "p_touch": _f(c.get("p_touch")),
            })
            (liq_above if p > price else liq_below).append(item)
    liq_above.sort(key=lambda r: -r["usd"])
    liq_below.sort(key=lambda r: -r["usd"])
    short_liq_usd = sum(x["usd"] for x in liq_above)
    long_liq_usd = sum(x["usd"] for x in liq_below)

    # 4. Book walls & trapped pain zones within reach
    walls_above: List[Dict[str, Any]] = []
    walls_below: List[Dict[str, Any]] = []
    for w in screen.get("walls") or []:
        p = _f(w.get("px"))
        u = _f(w.get("usd"), 0.0) or 0.0
        if p is None or p <= 0 or abs(p - price) > reach or u <= 0:
            continue
        item = dist_entry(p, {
            "kind": "wall",
            "side": str(w.get("side") or ""),
            "usd": u,
            "classification": str(w.get("classification") or ""),
            "label": f"{'Ask' if w.get('side') == 'ask' else 'Bid'} wall ({_money(u)})",
        })
        (walls_above if p > price else walls_below).append(item)
    walls_above.sort(key=lambda r: -r["usd"])
    walls_below.sort(key=lambda r: -r["usd"])

    pain_above: List[Dict[str, Any]] = []
    pain_below: List[Dict[str, Any]] = []
    pos = screen.get("positioning")
    if isinstance(pos, Mapping):
        for z in pos.get("pain_zones") or []:
            p = _f(z.get("px"))
            u = _f(z.get("value_usd"), 0.0) or 0.0
            if p is None or p <= 0 or abs(p - price) > reach or u <= 0:
                continue
            item = dist_entry(p, {
                "kind": "pain",
                "side": str(z.get("side") or ""),
                "usd": u,
                "label": f"Trapped {z.get('side')}s ({_money(u)})",
            })
            (pain_above if p > price else pain_below).append(item)
    pain_above.sort(key=lambda r: -r["usd"])
    pain_below.sort(key=lambda r: -r["usd"])

    return {
        "above_draws": above_draws,
        "below_draws": below_draws,
        "above_breaks": above_breaks,
        "below_breaks": below_breaks,
        "above_other": above_other,
        "below_other": below_other,
        "liq_above": liq_above,
        "liq_below": liq_below,
        "short_liq_usd": short_liq_usd,
        "long_liq_usd": long_liq_usd,
        "walls_above": walls_above,
        "walls_below": walls_below,
        "pain_above": pain_above,
        "pain_below": pain_below,
    }


def _personalize(
    coin: str,
    interval: str,
    price: float,
    bar_diag: Mapping[str, Any],
    screen: Mapping[str, Any],
    *,
    profile: Any = None,
    book_state: Any = None,
    max_leverage: int = 20,
    margin_table: Any = None,
) -> Dict[str, Any]:
    """Compute exact risk dollars, noise-safe stop floor, safe leverage, fee drag, and open-book constraints."""
    meta = INTERVAL_META.get(interval, INTERVAL_META["1d"])

    def _get(obj: Any, key: str, default: Any) -> Any:
        if obj is None:
            return default
        if isinstance(obj, Mapping):
            v = obj.get(key, default)
            return default if v is None else v
        v = getattr(obj, key, default)
        return default if v is None else v

    bankroll = float(_get(profile, "bankroll_usd", 10_000.0))
    equity = float(_get(book_state, "equity_usd", bankroll))
    equity = max(100.0, equity)
    base_risk_pct = float(_get(profile, "risk_per_trade_pct", 1.0))
    max_heat_pct = float(_get(profile, "max_portfolio_heat_pct", 10.0))
    daily_loss_limit_pct = float(_get(profile, "daily_loss_limit_pct", 6.0))
    lev_cap = _f(_get(profile, "max_leverage_cap", 10.0), 10.0)
    liq_buffer = float(_get(profile, "liq_safety_buffer", 3.0))
    order_mode = str(_get(profile, "default_order_mode", "maker_alo") or "maker_alo")

    open_risk = float(_get(book_state, "open_risk_usd", 0.0))
    daily_pnl = float(_get(book_state, "daily_pnl_usd", 0.0))
    exposures = _get(book_state, "exposures", ()) or ()
    coin_exposures: List[Dict[str, Any]] = []
    for ex in exposures:
        ex_coin = str(_get(ex, "coin", "")).upper()
        if ex_coin == coin.upper():
            coin_exposures.append({
                "side": str(_get(ex, "side", "")),
                "notional_usd": float(_get(ex, "notional_usd", 0.0)),
                "risk_usd": float(_get(ex, "risk_usd", 0.0)),
            })

    max_heat_usd = equity * (max_heat_pct / 100.0)
    remaining_heat_usd = max(0.0, max_heat_usd - open_risk)
    daily_loss_usd = equity * (daily_loss_limit_pct / 100.0)
    daily_headroom_usd = daily_loss_usd + daily_pnl  # negative daily_pnl shrinks headroom

    # Check if a LEAD setup is currently active (daily long pullback in_zone/waiting)
    pl = screen.get("plan")
    lead_setup_active = bool(
        isinstance(pl, Mapping)
        and pl.get("tier") == "LEAD"
        and pl.get("state") in ("in_zone", "waiting")
        and interval == "1d"
    )
    eff_risk_pct = base_risk_pct if lead_setup_active else min(base_risk_pct, UNPROVEN_RISK_CAP_PCT)
    risk_capped = eff_risk_pct < base_risk_pct - 1e-6
    risk_usd = min(equity * (eff_risk_pct / 100.0), remaining_heat_usd)
    heat_tight = remaining_heat_usd < equity * (eff_risk_pct / 100.0) * 0.99

    # Noise-safe stop floor for this timeframe
    daily_atr_frac = _f(screen.get("atr_frac"), 0.03) or 0.03
    bar_atr_pct = _f(bar_diag.get("bar_atr_pct"))
    if bar_atr_pct is None or bar_atr_pct <= 0:
        scale_map = {"5m": 0.14, "15m": 0.22, "1h": 0.42, "1d": 1.0}
        bar_atr_pct = daily_atr_frac * scale_map.get(interval, 1.0)
    stop_floor_frac = max(0.0035, bar_atr_pct * float(meta["stop_atr_mult"]))

    # Cross-check with 4h/24h session noise floor (padded 1.25x because session odds ran too narrow)
    io = screen.get("intraday_odds")
    noise_ref_frac: Optional[float] = None
    if isinstance(io, Mapping) and isinstance(io.get("horizons"), list):
        target_h = int(meta["noise_horizon_h"])
        h_row = next((h for h in io["horizons"] if h.get("hours") == target_h), None) or (
            io["horizons"][0] if io["horizons"] else None
        )
        if isinstance(h_row, Mapping):
            s_dn = _f(h_row.get("stop_20pct_dn"))
            s_up = _f(h_row.get("stop_20pct_up"))
            vals = [v for v in (s_dn, s_up) if v is not None and v > 0]
            if vals:
                # 1.25x safety pad because crypto-session-odds-calibration failed too-narrow check
                noise_ref_frac = (sum(vals) / len(vals)) * 1.25

    if interval in ("1h", "1d") and noise_ref_frac is not None:
        stop_floor_frac = max(stop_floor_frac, min(noise_ref_frac, daily_atr_frac * 2.0))
    stop_floor_frac = min(stop_floor_frac, 0.20)

    notional_usd = risk_usd / stop_floor_frac if (stop_floor_frac > 0 and risk_usd > 0) else 0.0
    safe_lev: Optional[float] = None
    try:
        safe_lev = max_safe_leverage(
            stop_floor_frac,
            "long",
            liq_buffer=liq_buffer,
            notional_usd=max(notional_usd, 1.0),
            margin_table=margin_table,
            max_leverage=int(max_leverage),
            user_leverage_cap=lev_cap,
        )
        if safe_lev is not None and safe_lev < 1.0:
            safe_lev = None
    except (ValueError, ZeroDivisionError):
        safe_lev = None

    # Round-trip fee drag vs 1R stop distance
    try:
        fees = FeeSchedule.for_profile(profile) if profile is not None and hasattr(profile, "hl_fee_tier") else FeeSchedule()
    except Exception:  # noqa: BLE001
        fees = FeeSchedule()
    maker_rt = float(fees.perp_round_trip("maker_alo"))
    taker_rt = float(fees.perp_round_trip("taker"))
    active_rt = maker_rt if order_mode == "maker_alo" else taker_rt
    maker_drag_r = maker_rt / stop_floor_frac if stop_floor_frac > 0 else 0.0
    taker_drag_r = taker_rt / stop_floor_frac if stop_floor_frac > 0 else 0.0
    active_drag_r = active_rt / stop_floor_frac if stop_floor_frac > 0 else 0.0

    return {
        "equity_usd": round(equity, 2),
        "base_risk_pct": round(base_risk_pct, 2),
        "eff_risk_pct": round(eff_risk_pct, 2),
        "risk_capped": risk_capped,
        "risk_usd": round(risk_usd, 2),
        "remaining_heat_usd": round(remaining_heat_usd, 2),
        "max_heat_usd": round(max_heat_usd, 2),
        "heat_tight": heat_tight,
        "daily_headroom_usd": round(daily_headroom_usd, 2),
        "daily_limit_hit": daily_headroom_usd <= 0,
        "stop_floor_frac": round(stop_floor_frac, 5),
        "stop_floor_usd": round(price * stop_floor_frac, 4),
        "notional_usd": round(notional_usd, 2),
        "safe_leverage": round(safe_lev, 1) if safe_lev is not None else None,
        "liq_buffer": liq_buffer,
        "order_mode": order_mode,
        "maker_drag_r": round(maker_drag_r, 3),
        "taker_drag_r": round(taker_drag_r, 3),
        "active_drag_r": round(active_drag_r, 3),
        "coin_exposures": coin_exposures,
        "lead_setup_active": lead_setup_active,
    }


def _build_quick_setups(
    price: float,
    bar_atr: float,
    lines: Mapping[str, Any],
    pers: Mapping[str, Any],
) -> List[Dict[str, Any]]:
    """Build 1-click long & short structural plan drafts anchored to chart lines (paper test only)."""
    stop_floor = float(pers["stop_floor_frac"]) * price
    pad = max(0.30 * bar_atr, 0.0012 * price)
    out: List[Dict[str, Any]] = []

    for side in ("long", "short"):
        is_long = side == "long"
        # Candidate stop: default noise floor, pushed past nearby BREAKS trap if a BREAKS line sits inside/near it
        stop_px = price - stop_floor if is_long else price + stop_floor
        stop_key = ""
        stop_note = f"{_pct(float(pers['stop_floor_frac']), 1)} noise buffer"
        breaks = lines["below_breaks"] if is_long else lines["above_breaks"]
        for b in breaks:
            bp = float(b["price"])
            if is_long and stop_px <= bp <= price and abs(bp - stop_px) <= max(stop_floor * 0.65, bar_atr * 1.2):
                stop_px = bp - pad
                stop_key = str(b.get("card_key") or "line:day_hl")
                stop_note = f"cleared past {b['label']} (BREAKS)"
                break
            if (not is_long) and price <= bp <= stop_px and abs(bp - stop_px) <= max(stop_floor * 0.65, bar_atr * 1.2):
                stop_px = bp + pad
                stop_key = str(b.get("card_key") or "line:day_hl")
                stop_note = f"cleared past {b['label']} (BREAKS)"
                break

        stop_dist = abs(price - stop_px)
        if stop_dist <= 0:
            continue

        # Candidate target: prefer nearest measured DRAW magnet giving 1.4R..5.5R; else fallback to 2.0R
        draws = lines["above_draws"] if is_long else lines["below_draws"]
        chosen_t: Optional[Dict[str, Any]] = None
        for d in draws:
            r_mult = abs(float(d["price"]) - price) / stop_dist
            if 1.35 <= r_mult <= 6.0:
                chosen_t = d
                break

        if chosen_t is not None:
            tgt_px = float(chosen_t["price"])
            tgt_key = str(chosen_t.get("card_key") or "")
            tgt_note = f"{chosen_t['label']} (DRAW)"
        else:
            # Check HL liq cluster in 1.5R..5R if no DRAW magnet
            liqs = lines["liq_above"] if is_long else lines["liq_below"]
            liq_pick = next(
                (q for q in liqs if 1.4 <= abs(float(q["price"]) - price) / stop_dist <= 5.5),
                None,
            )
            if liq_pick is not None:
                tgt_px = float(liq_pick["price"])
                tgt_key = "line:hl_liq"
                tgt_note = f"{liq_pick['label']} (unread '27)"
            else:
                tgt_px = price + 2.0 * stop_dist if is_long else price - 2.0 * stop_dist
                tgt_key = ""
                tgt_note = "2.0R geometry ref"

        r_mult = abs(tgt_px - price) / stop_dist
        out.append({
            "side": side,
            "entry": round(price, 6),
            "stop": round(stop_px, 6),
            "target": round(tgt_px, 6),
            "r_multiple": round(r_mult, 2),
            "stop_frac": round(stop_dist / price, 5),
            "stop_key": stop_key,
            "target_key": tgt_key,
            "stop_note": stop_note,
            "target_note": tgt_note,
        })
    return out


def build_chart_read(
    coin: str,
    interval: str,
    bars: Any,
    screen: Mapping[str, Any],
    *,
    profile: Any = None,
    book_state: Any = None,
    max_leverage: int = 20,
    margin_table: Any = None,
    timeframe_strip: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a unique, personalized, evidence-graded Chart Read & Course of Action for one timeframe."""
    iv = interval if interval in INTERVAL_META else "1d"
    meta = INTERVAL_META[iv]
    sym = str(coin or screen.get("coin") or "").upper()
    price = float(_f(screen.get("price"), 0.0) or 0.0)
    daily_atr = float(_f(screen.get("atr"), price * 0.03) or (price * 0.03))
    if price <= 0:
        return {
            "coin": sym,
            "interval": iv,
            "interval_label": meta["label"],
            "stance": "UNAVAILABLE",
            "stance_tone": "muted",
            "headline": f"No live price available to read {sym} on the {meta['word']} chart.",
            "what_you_see": [],
            "course_of_action": {},
            "factors": [],
            "quick_setups": [],
            "timeframe_strip": timeframe_strip or [],
            "disclaimer": "Structural map & execution brief only — never a direction forecast.",
        }

    diag = _analyze_bars(bars, iv, price)
    bar_atr = float(diag["bar_atr"]) if diag["bar_atr"] else (
        daily_atr * {"5m": 0.14, "15m": 0.22, "1h": 0.42, "1d": 1.0}[iv]
    )
    reach = max(bar_atr * float(meta["reach_atr_mult"]), price * float(meta["min_reach_frac"]))
    lines = _collect_nearby_lines(screen, price, reach, bar_atr)
    pers = _personalize(
        sym, iv, price, diag, screen,
        profile=profile, book_state=book_state,
        max_leverage=max_leverage, margin_table=margin_table,
    )

    factors: List[Dict[str, Any]] = []

    def add_factor(
        name: str,
        metric: str,
        signal: str,
        weight: int,
        evidence: str,
        why: str,
        layer: Optional[str] = None,
    ) -> None:
        factors.append({
            "name": name,
            "metric": metric,
            "signal": signal,
            "weight": max(1, min(3, int(weight))),
            "evidence": evidence,
            "why": why,
            "layer": layer,
        })

    # ── Factor 1: Timeframe-native Price & Volatility Structure ──
    struct = diag["structure"]
    r_pos = diag["range_pos"]
    v_state = diag["vol_state"]
    v_ratio = diag["vol_ratio"]
    stretch = diag["stretch_atr"]
    if diag["available"]:
        pos_pct = int(round((r_pos or 0.5) * 100))
        vol_txt = f" · {v_ratio:.2f}x vol" if v_ratio is not None else ""
        ret_txt = f" · {meta['recent_label']} {_spct(diag['ret_recent'] or 0.0, 2)}"
        f_sig = (
            "bullish" if struct in ("uptrend", "breakout_up")
            else "bearish" if struct in ("downtrend", "breakdown")
            else "expansion" if v_state == "expansion"
            else "pinning" if struct == "coil"
            else "neutral"
        )
        if struct == "coil":
            why_s = (
                f"{meta['label']} bars are compressed ({v_ratio:.2f}x normal range) at {pos_pct}% of the "
                f"{_px(diag['range_lo'])}–{_px(diag['range_hi'])} box; breakout energy is building, so tight stops "
                "inside the coil get whipsawed before resolution."
                if v_ratio is not None else
                f"{meta['label']} highs and lows are converging inside {_px(diag['range_lo'])}–{_px(diag['range_hi'])}; "
                "wait for range expansion rather than trading the dead middle."
            )
        elif stretch is not None and abs(stretch) >= 1.8:
            side_w = "above" if stretch > 0 else "below"
            why_s = (
                f"Price is stretched {stretch:+.1f} {meta['label']} ATRs {side_w} its 20-bar mean ({_px(diag['ema20'])}); "
                "chasing here compresses reward-to-risk and raises snapback risk."
            )
            f_sig = "caution"
        elif struct in ("uptrend", "breakout_up"):
            why_s = (
                f"{meta['label']} structure shows higher lows toward the top ({pos_pct}%) of its recent "
                f"{_px(diag['range_lo'])}–{_px(diag['range_hi'])} range ({_pct(diag['bar_atr_pct'], 2)} per bar)."
            )
        elif struct in ("downtrend", "breakdown"):
            why_s = (
                f"{meta['label']} structure shows lower highs pressing the bottom ({pos_pct}%) of its recent "
                f"{_px(diag['range_lo'])}–{_px(diag['range_hi'])} range ({_pct(diag['bar_atr_pct'], 2)} per bar)."
            )
        else:
            why_s = (
                f"{meta['label']} price is rotating at {pos_pct}% of its recent {_px(diag['range_lo'])}–"
                f"{_px(diag['range_hi'])} range ({_pct(diag['range_span_pct'], 1)} wide) with no clean directional impulse."
            )
        add_factor(
            f"{meta['label']} Structure & Vol",
            f"{diag['structure_label']} · {pos_pct}% range{vol_txt}{ret_txt}",
            f_sig,
            3,
            "STRUCTURAL",
            why_s,
        )

    # ── Factor 2: Higher-Timeframe Lean & MTF Alignment ──
    lean = screen.get("lean") or {}
    lean_side = lean.get("side")
    ret28 = _f(lean.get("ret28"))
    mtf_aligned: Optional[bool] = None
    if lean_side in ("long", "short"):
        if struct in ("uptrend", "breakout_up"):
            mtf_aligned = (lean_side == "long")
        elif struct in ("downtrend", "breakdown"):
            mtf_aligned = (lean_side == "short")
        align_txt = (
            "aligned with higher-TF trend" if mtf_aligned is True
            else f"counter-trend to 1D {lean_side} lean" if mtf_aligned is False
            else f"1D backdrop leans {lean_side}"
        )
        add_factor(
            "Higher-TF Regime (1D Lean)",
            f"1D {lean_side.upper()}" + (f" ({_spct(ret28, 1)} 28d)" if ret28 is not None else ""),
            "bullish" if lean_side == "long" else "bearish",
            2 if iv != "1d" else 3,
            "STRUCTURAL",
            f"28-day return and 100-day average agree {lean_side}; current {meta['label']} action is {align_txt}.",
        )
    else:
        add_factor(
            "Higher-TF Regime (1D Lean)",
            "No 1D Lean (28d vs 100d split)",
            "neutral",
            1,
            "STRUCTURAL",
            "Daily 28d return and 100d average disagree — no multi-week tailwind, so treat breakouts as quicker mean-reversions.",
        )

    # ── Factor 3: Measured DRAW Magnets (LEAD · DRAW) ──
    near_draw_up = lines["above_draws"][0] if lines["above_draws"] else None
    near_draw_dn = lines["below_draws"][0] if lines["below_draws"] else None
    if near_draw_up or near_draw_dn:
        parts = []
        if near_draw_up:
            parts.append(f"↑ {_px(near_draw_up['price'])} ({_spct(near_draw_up['dist_frac'], 2)})")
        if near_draw_dn:
            parts.append(f"↓ {_px(near_draw_dn['price'])} ({_spct(near_draw_dn['dist_frac'], 2)})")
        closer_side = None
        if near_draw_up and near_draw_dn:
            closer_side = "bullish" if near_draw_up["abs_dist"] < near_draw_dn["abs_dist"] else "bearish"
        elif near_draw_up:
            closer_side = "bullish"
        else:
            closer_side = "bearish"
        add_factor(
            "Measured DRAW Magnets",
            " · ".join(parts),
            closer_side or "neutral",
            3,
            "LEAD · DRAW",
            "Equal 1h highs/lows (+6.5pp) and round numbers (+4.2pp) were reached significantly more often within 24h in the 2022–23 holdout; use them as realistic target anchors, not stops.",
            layer="levels",
        )

    # ── Factor 4: Measured Stop-Trap Proximity (PDH/PDL · BREAKS) ──
    all_breaks = sorted(lines["above_breaks"] + lines["below_breaks"], key=lambda x: x["abs_dist"])
    imminent_break = all_breaks[0] if all_breaks and all_breaks[0]["dist_bar_atr"] <= 2.5 else None
    if all_breaks:
        b0 = all_breaks[0]
        where_w = "above" if b0["price"] > price else "below"
        add_factor(
            "PDH/PDL Stop-Trap Risk",
            f"{b0['label']} {_px(b0['price'])} ({_spct(b0['dist_frac'], 2)})",
            "caution",
            3 if imminent_break else 2,
            "LEAD · BREAKS",
            f"Sitting {b0['dist_bar_atr']:.1f} {meta['label']} ATRs {where_w}: once touched, yesterday's H/L broke by 0.25 ATR +5.7pp more often than random prices in holdout — do not park stops tight behind it.",
            layer="levels",
        )

    # ── Factor 5: Hyperliquid Liquidation Asymmetry ──
    s_liq = float(lines["short_liq_usd"])
    l_liq = float(lines["long_liq_usd"])
    liq_skew_side: Optional[str] = None
    if s_liq > 0 or l_liq > 0:
        if s_liq > l_liq * 1.6 and s_liq > 0:
            liq_skew_side = "above"
            sig_l = "bullish"
            why_l = (
                f"{_money(s_liq)} in short liquidations overhead (top cluster {_px(lines['liq_above'][0]['price'])}) "
                f"vs {_money(l_liq)} longs below within {meta['label']} reach — forced-cover fuel leans higher if price probes up."
            )
        elif l_liq > s_liq * 1.6 and l_liq > 0:
            liq_skew_side = "below"
            sig_l = "bearish"
            why_l = (
                f"{_money(l_liq)} in long liquidations below (top cluster {_px(lines['liq_below'][0]['price'])}) "
                f"vs {_money(s_liq)} shorts above within {meta['label']} reach — downside wick-cascade fuel is heavier."
            )
        else:
            sig_l = "neutral"
            why_l = (
                f"Visible HL liquidations are two-sided ({_money(s_liq)} shorts above vs {_money(l_liq)} longs below); "
                "CEX books are invisible and forward magnet study reads 2027-06-01."
            )
        add_factor(
            "HL Liquidation Map",
            f"↑ {_money(s_liq)} S · ↓ {_money(l_liq)} L",
            sig_l,
            2,
            "UNREAD '27",
            why_l,
            layer="liqs",
        )

    # ── Factor 6: Deribit GEX Regime ──
    gex = screen.get("gex")
    gex_regime = str(gex.get("regime") or "") if isinstance(gex, Mapping) else ""
    if isinstance(gex, Mapping) and gex_regime:
        net_g = _f(gex.get("net_gex_1pct_usd"), 0.0) or 0.0
        exp_info = gex.get("next_expiry") or {}
        pin_px = _f(exp_info.get("top_pin_strike"))
        flip_px = _f(gex.get("gamma_flip"))
        cw = (gex.get("call_wall") or {}).get("px")
        pw = (gex.get("put_wall") or {}).get("px")
        if gex_regime == "pinning":
            pin_bit = f" toward {_px(pin_px)}" if pin_px else ""
            add_factor(
                "Deribit Dealer GEX",
                f"+GEX Pinning ({'+' if net_g >= 0 else ''}{_money(net_g)}/1%)",
                "pinning",
                2,
                "UNCHECKED",
                f"Estimated positive dealer gamma dampens volatility{pin_bit} — breakouts stall more easily; scale targets near walls ({_px(pw) if pw else 'n/a'} / {_px(cw) if cw else 'n/a'}) and avoid paying wide chase entries.",
                layer="gex",
            )
        elif gex_regime == "accelerating":
            flip_bit = f" (flip {_px(flip_px)})" if flip_px else ""
            add_factor(
                "Deribit Dealer GEX",
                f"-GEX Accelerating ({_money(net_g)}/1%)",
                "caution",
                2,
                "UNCHECKED",
                f"Estimated negative dealer gamma{flip_bit} can amplify directional runs — do not fade strong {meta['label']} impulses blindly and keep wider stops.",
                layer="gex",
            )

    # ── Factor 7: Session Vol Clock & Noise Floor ──
    io = screen.get("intraday_odds")
    sess_mult: Optional[float] = None
    sess_name = ""
    if isinstance(io, Mapping):
        sess_name = str(io.get("current_session") or "").split(" (")[0]
        sess_mult = _f(io.get("next_4h_mult"))
        if sess_mult is not None:
            is_hot = sess_mult >= 1.18
            is_quiet = sess_mult <= 0.88
            add_factor(
                "Session Volatility Clock",
                f"{sess_name or 'UTC'} · {sess_mult:.2f}x next 4h",
                "caution" if is_hot else "pinning" if is_quiet else "neutral",
                2 if (is_hot or is_quiet) else 1,
                "FAILED",
                (
                    f"Active {sess_name} window runs {sess_mult:.2f}x typical 4h volatility — AND session odds failed calibration by running too narrow, so pad stops ≥1.25x."
                    if is_hot else
                    f"{sess_name} liquidity window runs quieter ({sess_mult:.2f}x) — fakeouts are common; wait for volume confirmation, and still pad stops since session odds run narrow."
                    if is_quiet else
                    f"The next 4 hours usually move about as much as any other ({sess_mult:.2f}x). Still pad stops: session odds run narrow."
                ),
                layer="range24h",
            )

    # ── Factor 8: Intraday Micro-Flow Traps (Funding / Basis) ──
    mf = screen.get("micro_flow")
    mf_warns: List[Mapping[str, Any]] = []
    if isinstance(mf, Mapping):
        flags = mf.get("flags") or []
        mf_warns = [fl for fl in flags if isinstance(fl, Mapping) and fl.get("severity") == "warning"]
        if mf_warns:
            f0 = mf_warns[0]
            add_factor(
                "Perp/Spot Flow Trap",
                str(f0.get("label") or f"{len(mf_warns)} trap flag(s)"),
                "caution",
                3,
                "UNCHECKED",
                str(f0.get("detail") or "Funding acceleration or basis stretch flags crowded late leverage — high squeeze/flush risk."),
            )

    # ── Factor 9: Active Sweep Warning (FAILED rule) or Daily Pullback (LEAD) ──
    sweeps = screen.get("sweeps") or []
    if sweeps:
        sw0 = sweeps[0]
        add_factor(
            f"Live {sw0.get('interval', '15m')} Sweep Flag",
            f"{str(sw0.get('side', '')).upper()} sweep of {sw0.get('level_label', 'level')}",
            "caution",
            2,
            "FAILED",
            "The mechanical 15m sweep-and-reclaim rule lost -0.28R/trade in discovery and -0.30R in holdout — treat this wick as context only, never size above 0.5% paper cap.",
            layer="sweeps",
        )

    pl = screen.get("plan")
    if isinstance(pl, Mapping) and pl.get("state") in ("in_zone", "waiting") and pl.get("tier") == "LEAD":
        add_factor(
            "Daily Pullback Plan",
            f"{str(pl.get('side', '')).upper()} {str(pl.get('state', '')).replace('_', ' ')} @ {_px(float(pl['entry']))}",
            "bullish" if pl.get("side") == "long" else "bearish",
            3 if iv == "1d" else 2,
            "LEAD",
            f"Narrow 2023–24 lead (+0.24R/trade, wide ~21% stop): entry {_px(float(pl['entry']))}, stop {_px(float(pl['stop']))}, target {_px(float(pl['target']))} ({float(pl.get('r_multiple') or 0):.1f}R).",
        )

    # ── Factor 10: Trapped Cohorts / HLP Divergence ──
    pos = screen.get("positioning")
    if isinstance(pos, Mapping) and pos.get("divergence") and pos.get("divergence") != "balanced":
        div = str(pos.get("divergence"))
        div_label = {
            "whales_long_active_short": "Whales Long · Active Short",
            "whales_short_active_long": "Whales Short · Active Long",
            "aligned_long": "Whales + Active Long",
            "aligned_short": "Whales + Active Short",
        }.get(div, div.replace("_", " "))
        div_sig = "bullish" if "whales_long" in div or div == "aligned_long" else "bearish"
        pain_note = ""
        if lines["pain_above"]:
            pain_note = f" {_money(lines['pain_above'][0]['usd'])} underwater longs overhead near {_px(lines['pain_above'][0]['price'])} may sell into bounces."
        elif lines["pain_below"]:
            pain_note = f" {_money(lines['pain_below'][0]['usd'])} underwater shorts below near {_px(lines['pain_below'][0]['price'])} may bid to cover."
        add_factor(
            "HL Cohort Positioning",
            div_label,
            div_sig,
            1,
            "UNCHECKED",
            f"Sampled Hyperliquid cohorts show {div_label.lower()}.{pain_note}",
            layer="pain",
        )

    # ── Factor 11: Fee-to-Stop Drag (Pro Quant Execution Check!) ──
    if pers["taker_drag_r"] >= 0.08:
        add_factor(
            f"{meta['label']} Fee-to-Stop Drag",
            f"Taker {pers['taker_drag_r'] * 100:.0f}% of 1R · Maker {pers['maker_drag_r'] * 100:.0f}% of 1R",
            "caution" if pers["active_drag_r"] >= 0.10 else "neutral",
            2 if iv in ("5m", "15m") else 1,
            "STRUCTURAL",
            f"On a {_pct(pers['stop_floor_frac'], 2)} {meta['label']} stop, crossing the spread burns {pers['taker_drag_r'] * 100:.0f}% of 1R in fees alone — prefer resting post-only orders (maker_alo) or widen to a higher timeframe.",
        )

    # Sort factors: highest weight first, then evidence rigor
    ev_rank = {"VALIDATED": 0, "LEAD · DRAW": 1, "LEAD · BREAKS": 1, "LEAD": 1, "FAILED": 2, "STRUCTURAL": 3, "UNREAD '27": 4, "UNCHECKED": 5}
    factors.sort(key=lambda f: (-f["weight"], ev_rank.get(f["evidence"], 6)))

    # ── Synthesize Unique Stance, Headline, What You See & Course of Action ──
    if pers["daily_limit_hit"]:
        stance = "STAND DOWN · DAILY LOSS LIMIT"
        stance_tone = "bad"
    elif pers["remaining_heat_usd"] <= 0:
        stance = "BOOK FULL · HEAT CAP REACHED"
        stance_tone = "bad"
    elif mf_warns and imminent_break:
        stance = "DEFENSIVE · TRAP + BREAK ZONE"
        stance_tone = "warn"
    elif mf_warns:
        stance = "CAUTION · CROWDED FLOW TRAP"
        stance_tone = "warn"
    elif struct == "coil":
        stance = f"BREAKOUT WATCH · {meta['label']} COIL"
        stance_tone = "info"
    elif stretch is not None and abs(stretch) >= 1.8:
        stance = "EXTENDED · DO NOT CHASE"
        stance_tone = "warn"
    elif gex_regime == "pinning" and (struct == "range" or (r_pos is not None and 0.25 <= r_pos <= 0.75)):
        stance = "MEAN-REVERT · +GEX PINNING"
        stance_tone = "good"
    elif imminent_break:
        stance = "STOP-TRAP PROXIMITY · WAIT FOR CLEAN BREAK"
        stance_tone = "warn"
    elif struct in ("uptrend", "breakout_up") and lean_side == "long":
        stance = f"TREND-ALIGNED LONG CONTEXT ({meta['label']})"
        stance_tone = "long"
    elif struct in ("downtrend", "breakdown") and lean_side == "short":
        stance = f"TREND-ALIGNED SHORT CONTEXT ({meta['label']})"
        stance_tone = "short"
    elif struct in ("uptrend", "breakout_up") and lean_side == "short":
        stance = f"COUNTER-TREND {meta['label']} BOUNCE (1D SHORT)"
        stance_tone = "warn"
    elif struct in ("downtrend", "breakdown") and lean_side == "long":
        stance = f"PULLBACK INSIDE 1D LONG ({meta['label']})"
        stance_tone = "long"
    else:
        stance = f"WAIT / SELECTIVE · {meta['label']} RANGE"
        stance_tone = "info"

    # Build crisp unique headline tailored to THIS coin, THIS interval, THIS exact setup
    pos_pct = int(round((r_pos or 0.5) * 100))
    head_parts: List[str] = []
    if diag["available"]:
        head_parts.append(f"{sym} on {meta['label']} is in {diag['structure_label'].lower()} at {_px(price)} ({pos_pct}% of its {_px(diag['range_lo'])}–{_px(diag['range_hi'])} range)")
    else:
        head_parts.append(f"{sym} at {_px(price)} on {meta['label']}")

    if imminent_break:
        head_parts.append(f"pressing right against {imminent_break['label']} ({_px(imminent_break['price'])}, BREAKS stop-trap)")
    elif near_draw_up and (not near_draw_dn or near_draw_up["abs_dist"] <= near_draw_dn["abs_dist"]):
        head_parts.append(f"with a measured DRAW magnet {_spct(near_draw_up['dist_frac'], 2)} above at {_px(near_draw_up['price'])} ({near_draw_up['label']})")
    elif near_draw_dn:
        head_parts.append(f"with a measured DRAW magnet {_spct(near_draw_dn['dist_frac'], 2)} below at {_px(near_draw_dn['price'])} ({near_draw_dn['label']})")
    elif gex_regime == "pinning":
        head_parts.append("under +GEX dealer pinning that dampens breakouts")
    elif gex_regime == "accelerating":
        head_parts.append("under -GEX accelerating gamma that widens swings")

    headline = ", ".join(head_parts) + "."

    # Build "What You're Seeing" bullets (concrete, numerical, zero boilerplate)
    what_you_see: List[str] = []
    if diag["available"]:
        wick_note = (
            " Recent bars show upper-wick rejection (supply overhead)." if diag["wick_bias"] == "upper_rejection"
            else " Recent bars show lower-wick absorption (bids stepping in)." if diag["wick_bias"] == "lower_absorption"
            else ""
        )
        what_you_see.append(
            f"{meta['label']} tape: {diag['structure_label']} with bar ATR {_px(bar_atr)} ({_pct(diag['bar_atr_pct'], 2)}), "
            f"{meta['recent_label']} move {_spct(diag['ret_recent'] or 0.0, 2)}, and {stretch:+.1f} ATR vs EMA-20 ({_px(diag['ema20'])}).{wick_note}"
        )
    # Line-stack summary overhead vs below
    up_bits: List[str] = []
    if near_draw_up:
        up_bits.append(f"{near_draw_up['label']} {_px(near_draw_up['price'])} [DRAW]")
    if lines["above_breaks"]:
        b = lines["above_breaks"][0]
        up_bits.append(f"{b['label']} {_px(b['price'])} [BREAKS]")
    if lines["liq_above"]:
        q = lines["liq_above"][0]
        up_bits.append(f"{_money(q['usd'])} short liqs @ {_px(q['price'])}")
    dn_bits: List[str] = []
    if near_draw_dn:
        dn_bits.append(f"{near_draw_dn['label']} {_px(near_draw_dn['price'])} [DRAW]")
    if lines["below_breaks"]:
        b = lines["below_breaks"][0]
        dn_bits.append(f"{b['label']} {_px(b['price'])} [BREAKS]")
    if lines["liq_below"]:
        q = lines["liq_below"][0]
        dn_bits.append(f"{_money(q['usd'])} long liqs @ {_px(q['price'])}")
    what_you_see.append(
        f"Overhead map: {', '.join(up_bits) if up_bits else 'open air within ' + meta['label'] + ' reach'}. "
        f"Below map: {', '.join(dn_bits) if dn_bits else 'no major tested line within reach'}."
    )
    # Regime & positioning blend
    reg_bits: List[str] = []
    if gex_regime:
        reg_bits.append(f"Deribit {'+GEX pinning' if gex_regime == 'pinning' else '-GEX accelerating' if gex_regime == 'accelerating' else 'neutral GEX'}")
    if sess_mult is not None:
        reg_bits.append(f"{sess_name} session {sess_mult:.2f}x vol")
    if mf_warns:
        reg_bits.append(f"{len(mf_warns)} micro-flow trap flag(s)")
    elif isinstance(mf, Mapping):
        f_apr = _f(mf.get("funding_apr"))
        if f_apr is not None:
            reg_bits.append(f"funding {_spct(f_apr, 0)}/yr calm")
    if reg_bits:
        what_you_see.append("Market regime: " + " · ".join(reg_bits) + ".")

    # Existing open position callout (hyper-personalized!)
    if pers["coin_exposures"]:
        ex0 = pers["coin_exposures"][0]
        what_you_see.append(
            f"Your active book: open {sym} {ex0['side'].upper()} ({_money(ex0['notional_usd'])} notional, {_money(ex0['risk_usd'])} risk) — manage existing exposure before adding."
        )

    # Build Best Course of Action
    if pers["daily_limit_hit"]:
        primary_action = "Stand down for the rest of the session: your daily paper loss limit has been hit."
    elif pers["remaining_heat_usd"] <= 0:
        primary_action = "Do not open new risk: your portfolio heat cap is fully utilized. Manage or trim open positions first."
    elif pers["coin_exposures"]:
        ex0 = pers["coin_exposures"][0]
        primary_action = (
            f"Manage your existing {sym} {ex0['side']} rather than stacking size: "
            + (f"watch {imminent_break['label']} ({_px(imminent_break['price'])}) for break acceleration, " if imminent_break else "")
            + f"and scale into measured DRAW levels ({_px(near_draw_up['price']) if ex0['side'] == 'long' and near_draw_up else _px(near_draw_dn['price']) if ex0['side'] == 'short' and near_draw_dn else 'range extreme'})."
        )
    elif struct == "coil":
        primary_action = (
            f"Wait for a confirmed {meta['label']} candle close outside {_px(diag['range_lo'])}–{_px(diag['range_hi'])} before committing; "
            "avoid placing stops inside the coil where compression wicks sweep both sides."
        )
    elif mf_warns:
        primary_action = (
            f"Stay defensive on {meta['label']}: crowded perp flow ({mf_warns[0].get('label', 'trap')}) raises sudden flush/squeeze risk. "
            "Either wait for funding/basis to normalize or size down strictly at 0.5% paper cap with resting post-only orders."
        )
    elif stretch is not None and abs(stretch) >= 1.8:
        side_txt = "rally" if stretch > 0 else "selloff"
        primary_action = (
            f"Do not chase this extended {meta['label']} {side_txt} ({stretch:+.1f} ATR from EMA-20). "
            f"Wait for a pullback toward {_px(diag['ema20'])} or test a mean-reversion/continuation plan in the Trade Card first."
        )
    elif gex_regime == "pinning" and struct == "range":
        primary_action = (
            f"Favor patience at range extremes ({_px(diag['range_lo'])} / {_px(diag['range_hi'])}) rather than mid-range breakouts: "
            "+GEX pinning tends to pull excursions back inside the box."
        )
    elif struct in ("downtrend", "breakdown") and lean_side == "long":
        primary_action = (
            f"{meta['label']} is pulling back inside a 1D long lean — let selling exhaust near "
            f"{_px(near_draw_dn['price']) if near_draw_dn else _px(diag['range_lo'])} (look for lower-wick absorption) instead of catching a falling knife, and check break-even odds in the Trade Card."
        )
    elif struct in ("uptrend", "breakout_up") and lean_side == "long":
        primary_action = (
            f"Structure aligns with the 1D long lean; prefer pullbacks toward {_px(diag['ema20'])} with stops below "
            f"{_px(price - pers['stop_floor_usd'])} rather than buying directly into overhead resistance."
        )
    elif struct in ("downtrend", "breakdown") and lean_side == "short":
        primary_action = (
            f"Structure aligns with the 1D short lean; prefer bounces toward {_px(diag['ema20'])} rather than shorting the bottom tick, "
            "and keep paper risk capped at 0.5% (short pullback rule failed its 2023–24 check)."
        )
    else:
        primary_action = (
            f"No forced trade in the middle of the {meta['label']} range ({pos_pct}%). "
            f"Let price interact with {_px(near_draw_up['price']) if near_draw_up else _px(diag['range_hi'])} above or "
            f"{_px(near_draw_dn['price']) if near_draw_dn else _px(diag['range_lo'])} below, then check geometry & break-even odds in the Trade Card."
        )

    # Stop hygiene
    if imminent_break:
        stop_hygiene = (
            f"Do NOT park stops just behind {imminent_break['label']} ({_px(imminent_break['price'])}) — "
            f"PDH/PDL breaks +5.7pp more often once touched. Keep minimum stop ≥ {_pct(pers['stop_floor_frac'], 2)} "
            f"({_px(pers['stop_floor_usd'])}) beyond it."
        )
    else:
        stop_hygiene = (
            f"Minimum {meta['label']} noise-safe stop is ~{_pct(pers['stop_floor_frac'], 2)} ({_px(pers['stop_floor_usd'])}); "
            "tighter stops sit inside routine candle wicks and burn fee R."
        )
    if pers["taker_drag_r"] >= 0.10:
        stop_hygiene += f" Use resting post-only orders (taker fees eat {pers['taker_drag_r'] * 100:.0f}% of 1R here)."

    # Target focus
    tgt_parts: List[str] = []
    if near_draw_up:
        tgt_parts.append(f"Longs: scale into {near_draw_up['label']} at {_px(near_draw_up['price'])} ({_spct(near_draw_up['dist_frac'], 2)}, LEAD DRAW)")
    if near_draw_dn:
        tgt_parts.append(f"Shorts: scale into {near_draw_dn['label']} at {_px(near_draw_dn['price'])} ({_spct(near_draw_dn['dist_frac'], 2)}, LEAD DRAW)")
    if not tgt_parts:
        if lines["liq_above"] or lines["liq_below"]:
            if lines["liq_above"]:
                tgt_parts.append(f"Upside pocket: {_money(lines['liq_above'][0]['usd'])} short liqs @ {_px(lines['liq_above'][0]['price'])} (unread '27)")
            if lines["liq_below"]:
                tgt_parts.append(f"Downside pocket: {_money(lines['liq_below'][0]['usd'])} long liqs @ {_px(lines['liq_below'][0]['price'])} (unread '27)")
        else:
            tgt_parts.append(f"No DRAW magnet inside {meta['label']} reach — aim for ≥1.8R–2.0R so break-even stays below 40%.")
    target_focus = " · ".join(tgt_parts)

    # Invalidation
    if diag["available"]:
        invalidation = (
            f"A clean {meta['label']} close above {_px(diag['range_hi'])} or below {_px(diag['range_lo'])} "
            "breaks the current box and invalidates range/coil assumptions."
        )
    else:
        invalidation = "Re-evaluate once live candles load for this interval."

    quick_setups = _build_quick_setups(price, bar_atr, lines, pers)

    return {
        "coin": sym,
        "interval": iv,
        "interval_label": meta["label"],
        "arena": meta["arena"],
        "stance": stance,
        "stance_tone": stance_tone,
        "headline": headline,
        "what_you_see": what_you_see,
        "course_of_action": {
            "primary": primary_action,
            "stop_hygiene": stop_hygiene,
            "target_focus": target_focus,
            "invalidation": invalidation,
        },
        "personal": pers,
        "bar_diag": diag,
        "factors": factors[:10],
        "quick_setups": quick_setups,
        "timeframe_strip": timeframe_strip or [],
        "disclaimer": "Structural map & execution brief from visible chart + your profile — never a direction forecast.",
    }


def _strip_entry(interval: str, bars: Any, live_price: float) -> Dict[str, Any]:
    meta = INTERVAL_META[interval]
    d = _analyze_bars(bars, interval, live_price)
    if not d["available"]:
        return {
            "iv": interval,
            "label": meta["label"],
            "tag": "Click to load",
            "tone": "muted",
            "detail": f"Load {meta['word']} candles",
        }
    struct = d["structure"]
    tone = (
        "long" if struct in ("uptrend", "breakout_up")
        else "short" if struct in ("downtrend", "breakdown")
        else "warn" if d["vol_state"] == "expansion"
        else "info" if struct == "coil"
        else "muted"
    )
    short_tag = {
        "uptrend": "Uptrend",
        "downtrend": "Downtrend",
        "breakout_up": "Range Hi",
        "breakdown": "Range Lo",
        "coil": "Vol Coil",
        "range": "Range Chop",
    }.get(struct, "Active")
    pos_pct = int(round((d["range_pos"] or 0.5) * 100))
    return {
        "iv": interval,
        "label": meta["label"],
        "tag": short_tag,
        "tone": tone,
        "detail": f"{pos_pct}% range · ATR {_pct(d['bar_atr_pct'] or 0.0, 2)}",
    }


def build_screen_chart_reads(
    screen: Mapping[str, Any],
    *,
    daily_bars: Any = None,
    hourly_bars: Any = None,
    m15_bars: Any = None,
    m5_bars: Any = None,
    profile: Any = None,
    book_state: Any = None,
    max_leverage: int = 20,
    margin_table: Any = None,
) -> Tuple[Dict[str, Dict[str, Any]], List[Dict[str, Any]]]:
    """Build timeframe-specific Chart Reads (`1d`, `1h`, `15m`, and `5m` if supplied) plus MTF strip."""
    coin = str(screen.get("coin") or "")
    price = float(_f(screen.get("price"), 0.0) or 0.0)
    bar_map = {"1d": daily_bars, "1h": hourly_bars, "15m": m15_bars, "5m": m5_bars}
    strip = [_strip_entry(iv, bar_map[iv], price) for iv in ("5m", "15m", "1h", "1d")]
    reads: Dict[str, Dict[str, Any]] = {}
    for iv in ("1d", "1h", "15m", "5m"):
        if iv == "5m" and m5_bars is None:
            continue
        reads[iv] = build_chart_read(
            coin, iv, bar_map[iv], screen,
            profile=profile, book_state=book_state,
            max_leverage=max_leverage, margin_table=margin_table,
            timeframe_strip=strip,
        )
    return reads, strip


def build_coin_dialog_read(
    detail: Mapping[str, Any],
    *,
    profile: Any = None,
    book_state: Any = None,
) -> Dict[str, Any]:
    """Compact Chart Read for the Coin Detail modal (`coinPanel` daily candle chart)."""
    coin = str(detail.get("coin") or "").upper()
    price = float(_f(detail.get("mark_px"), 0.0) or 0.0)
    candles = detail.get("candles") or []
    atr14 = _f(detail.get("atr14"))
    atr_pct = _f(detail.get("atr_pct"))
    rv20 = _f(detail.get("rv20"))
    f_apr = _f(detail.get("funding_apr"))
    f7 = _f(detail.get("funding_7d_avg_apr"))
    spread_bps = _f(detail.get("spread_bps"))

    diag = _analyze_bars(candles, "1d", price)
    fake_screen = {
        "coin": coin,
        "price": price,
        "atr": atr14 or (price * 0.03),
        "atr_frac": atr_pct or 0.03,
        "levels": [],
        "intraday_levels": [],
        "lean": {},
        "liq": {},
        "walls": [],
        "sweeps": [],
    }
    pers = _personalize(
        coin, "1d", price, diag, fake_screen,
        profile=profile, book_state=book_state,
        max_leverage=int(_f(detail.get("max_leverage"), 20) or 20),
    )

    factors: List[Dict[str, Any]] = []
    if diag["available"]:
        pos_pct = int(round((diag["range_pos"] or 0.5) * 100))
        factors.append({
            "name": "Daily Trend & Range",
            "metric": f"{diag['structure_label']} · {pos_pct}% of 30d box",
            "signal": "bullish" if diag["structure"] in ("uptrend", "breakout_up") else "bearish" if diag["structure"] in ("downtrend", "breakdown") else "neutral",
            "weight": 3,
            "evidence": "STRUCTURAL",
            "why": f"Daily ATR is {_pct(diag['bar_atr_pct'] or 0.0, 1)} ({_px(diag['bar_atr'] or 0.0)}); price sits {diag['stretch_atr']:+.1f} ATR vs EMA-20 ({_px(diag['ema20'])}).",
        })
    if f_apr is not None:
        crowded = abs(f_apr) >= 0.35
        factors.append({
            "name": "Funding Carry Pressure",
            "metric": f"{_spct(f_apr, 0)}/yr" + (f" (7d avg {_spct(f7, 0)})" if f7 is not None else ""),
            "signal": "caution" if crowded else "neutral",
            "weight": 3 if crowded else 1,
            "evidence": "STRUCTURAL",
            "why": (
                f"Elevated funding ({'longs paying shorts' if f_apr > 0 else 'shorts paying longs'}) signals crowded positioning and steep carry bleed on multi-day holds."
                if crowded else
                "Funding is moderate — no acute carry distortion on the daily tape."
            ),
        })
    if spread_bps is not None or (detail.get("slippage") or []):
        slip10 = next((s for s in (detail.get("slippage") or []) if _f(s.get("notional")) == 10_000), None)
        thin = bool(slip10 and not slip10.get("fully_filled")) or (spread_bps is not None and spread_bps > 12)
        factors.append({
            "name": "Order Book Depth",
            "metric": f"Spread {spread_bps:.1f} bps" if spread_bps is not None else "Depth checked",
            "signal": "caution" if thin else "bullish",
            "weight": 2 if thin else 1,
            "evidence": "STRUCTURAL",
            "why": (
                "Thin book or wide spread — avoid market orders; use resting limit ladders and smaller clip sizes."
                if thin else
                "Liquid top-of-book depth supports clean execution."
            ),
        })
    if rv20 is not None:
        factors.append({
            "name": "20d Realized Vol",
            "metric": f"{_pct(rv20, 0)} ann.",
            "signal": "caution" if rv20 >= 0.90 else "neutral",
            "weight": 2 if rv20 >= 0.90 else 1,
            "evidence": "STRUCTURAL",
            "why": f"Annualized 20d vol of {_pct(rv20, 0)} sets your noise-safe daily stop floor near {_pct(pers['stop_floor_frac'], 1)}.",
        })

    stance = (
        "CROWDED FUNDING · CAUTION" if (f_apr is not None and abs(f_apr) >= 0.35)
        else "VOL COMPRESSION · WATCH" if diag["vol_state"] == "compression"
        else f"DAILY {diag['structure_label'].upper()}" if diag["available"]
        else "DAILY SNAPSHOT"
    )
    tone = (
        "warn" if (f_apr is not None and abs(f_apr) >= 0.35)
        else "long" if diag["structure"] in ("uptrend", "breakout_up")
        else "short" if diag["structure"] in ("downtrend", "breakdown")
        else "info"
    )
    headline = (
        f"{coin} trades at {_px(price)} in a {diag['structure_label'].lower()} (daily ATR {_pct(diag['bar_atr_pct'] or 0.0, 1)}) "
        f"— your profile supports up to {pers['safe_leverage']:.1f}x safe lev on a {_pct(pers['stop_floor_frac'], 1)} stop."
        if (diag["available"] and pers["safe_leverage"] is not None) else
        f"{coin} daily chart snapshot at {_px(price)} — open the Levels screen for full DRAW/BREAKS and liquidation lines."
    )
    return {
        "coin": coin,
        "interval": "1d",
        "interval_label": "1D",
        "stance": stance,
        "stance_tone": tone,
        "headline": headline,
        "what_you_see": [
            f"30d range {_px(diag['range_lo'])}–{_px(diag['range_hi'])} (now {int(round((diag['range_pos'] or 0.5)*100))}%), EMA-20 at {_px(diag['ema20'])}."
            if diag["available"] else f"Live mark {_px(price)}.",
            f"Funding {_spct(f_apr, 0)}/yr · 20d RV {_pct(rv20, 0)}." if (f_apr is not None and rv20 is not None) else "Check Levels tab for full liquidity & GEX context.",
        ],
        "course_of_action": {
            "primary": f"Open {coin} in the Levels screen to map exact DRAW targets and PDH/PDL stop-traps before staging; keep unproven risk ≤ {_money(pers['risk_usd'])} ({pers['eff_risk_pct']:.2g}%).",
            "stop_hygiene": f"Daily noise-safe stop floor ~{_pct(pers['stop_floor_frac'], 1)} ({_px(pers['stop_floor_usd'])}); max safe leverage {pers['safe_leverage']:.1f}x." if pers["safe_leverage"] else f"Daily stop floor ~{_pct(pers['stop_floor_frac'], 1)} — keep leverage ≤1x.",
            "target_focus": "Anchor targets to measured equal 1h H/L or round-number DRAW levels on the Levels screen.",
            "invalidation": f"Daily close outside {_px(diag['range_lo'])}–{_px(diag['range_hi'])} shifts the 30-day box." if diag["available"] else "",
        },
        "personal": pers,
        "factors": factors,
        "quick_setups": [],
        "timeframe_strip": [],
        "disclaimer": "Daily structural snapshot + profile sizing — never a direction forecast.",
    }


def build_odds_cone_read(odds_result: Mapping[str, Any], *, profile: Any = None) -> Dict[str, Any]:
    """Build a crisp Cone Read for the Odds fan chart (`oddsOut`)."""
    coin = str(odds_result.get("coin") or "").upper()
    days = int(_f(odds_result.get("horizon_days"), 7) or 7)
    price = float(_f(odds_result.get("price"), 0.0) or 0.0)
    rng = odds_result.get("range") or {}
    bands = rng.get("bands") or {}
    trade = odds_result.get("trade")
    ev_info = odds_result.get("evidence") or {}
    flags = odds_result.get("context_flags") or []
    regime = odds_result.get("regime") or {}
    b50 = bands.get("50") or bands.get(50) or [None, None]
    b80 = bands.get("80") or bands.get(80) or [None, None]
    b95 = bands.get("95") or bands.get(95) or [None, None]
    lo50, hi50 = _f(b50[0]), _f(b50[1])
    lo80, hi80 = _f(b80[0]), _f(b80[1])
    lo95, hi95 = _f(b95[0]), _f(b95[1])
    ev_grade = "VALIDATED" if (coin in ("BTC", "ETH") and days == 7) else "UNCHECKED"

    factors: List[Dict[str, Any]] = []
    if lo80 and hi80 and price > 0:
        w80_dn = (lo80 - price) / price
        w80_up = (hi80 - price) / price
        factors.append({
            "name": f"{days}d Volatility Envelope (80%)",
            "metric": f"{_px(lo80)} to {_px(hi80)} ({_spct(w80_dn, 1)} / {_spct(w80_up, 1)})",
            "signal": "info",
            "weight": 3,
            "evidence": ev_grade,
            "why": "4 out of 5 paths finish inside this cone — any stop placed well inside this band faces routine noise-hit risk.",
        })
    if lo50 and hi50:
        factors.append({
            "name": f"{days}d Inner Coin-Flip Band (50%)",
            "metric": f"{_px(lo50)} to {_px(hi50)}",
            "signal": "neutral",
            "weight": 2,
            "evidence": ev_grade,
            "why": "Half of all paths stay inside this inner band; targets well outside the 80% edge require a catalyst or strong trend.",
        })
    vol_d = _f(regime.get("vol_daily"))
    vol_u = _f(regime.get("vol_daily_usual"))
    if vol_d is not None and vol_u is not None and vol_u > 0:
        v_ratio = vol_d / vol_u
        factors.append({
            "name": "Daily Volatility Regime",
            "metric": f"{_pct(vol_d, 1)}/day vs {_pct(vol_u, 1)} usual ({v_ratio:.2f}x)",
            "signal": "caution" if v_ratio >= 1.3 else "pinning" if v_ratio <= 0.78 else "neutral",
            "weight": 2 if (v_ratio >= 1.3 or v_ratio <= 0.78) else 1,
            "evidence": ev_grade,
            "why": (
                "Current realized daily moves are running hot vs four-year norms — expect wider wicks and lower safe leverage."
                if v_ratio >= 1.3 else
                "Current realized daily vol is calmer than usual — compressed cones can expand abruptly on news."
                if v_ratio <= 0.78 else
                "Volatility sits close to its four-year baseline."
            ),
        })
    p_stop_val: Optional[float] = None
    p_liq_val: Optional[float] = None
    liq_before = False
    if isinstance(trade, Mapping):
        p_stop_val = _f(trade.get("p_stop_touched"))
        p_liq_val = _f(trade.get("p_liq"))
        p_win = _f(trade.get("p_win_first"))
        fair_wr = _f(trade.get("fair_win_rate"))
        liq_before = bool(trade.get("liq_before_stop"))
        if p_stop_val is not None:
            factors.append({
                "name": "Trade Stop-Hit Risk",
                "metric": f"{_pct(p_stop_val, 0)} in {days}d",
                "signal": "caution" if p_stop_val >= 0.40 else "bullish" if p_stop_val <= 0.22 else "neutral",
                "weight": 3,
                "evidence": ev_grade,
                "why": (
                    "Your stop sits deep inside routine volatility noise — widen stop distance and shrink notional to keep risk constant."
                    if p_stop_val >= 0.40 else
                    "Stop sits outside ordinary noise for this horizon."
                ),
            })
        if liq_before or (p_liq_val is not None and p_liq_val >= 0.05):
            factors.append({
                "name": "Liquidation Touch Risk",
                "metric": ("LIQ BEFORE STOP · " if liq_before else "") + f"{_pct(p_liq_val or 0.0, 1)} in {days}d",
                "signal": "caution",
                "weight": 3,
                "evidence": ev_grade,
                "why": "Liquidation is dangerously reachable inside this hold window — cut leverage so liquidation sits ≥3 stop distances away.",
            })
        if p_win is not None:
            be_txt = f" vs {_pct(fair_wr, 0)} fair BE" if fair_wr is not None else ""
            factors.append({
                "name": "Target-First Odds (No Edge)",
                "metric": f"{_pct(p_win, 0)}{be_txt}",
                "signal": "bullish" if p_win >= 0.45 else "neutral",
                "weight": 2,
                "evidence": ev_grade,
                "why": "Zero-drift baseline odds of hitting target before stop; any real trade needs an edge above the fee-adjusted break-even rate.",
            })
    for fl in flags[:2]:
        if isinstance(fl, Mapping):
            factors.append({
                "name": str(fl.get("label") or fl.get("kind") or "Context Flag"),
                "metric": str(fl.get("severity") or "note").upper(),
                "signal": "caution" if fl.get("severity") == "warning" else "neutral",
                "weight": 2 if fl.get("severity") == "warning" else 1,
                "evidence": "UNCHECKED",
                "why": str(fl.get("text") or fl.get("detail") or ""),
            })

    if liq_before or (p_liq_val is not None and p_liq_val >= 0.05):
        stance, tone = "LEVERAGE TOO HIGH · LIQ INSIDE CONE", "bad"
        primary = "Cut leverage immediately: your liquidation sits inside the reachable volatility cone for this hold window."
    elif p_stop_val is not None and p_stop_val >= 0.40:
        stance, tone = "STOP INSIDE NOISE · WIDEN OR SHORTEN HOLD", "warn"
        primary = f"A {days}-day hold gives your stop a {_pct(p_stop_val, 0)} noise-touch chance — either widen the stop (and reduce notional) or shorten your hold."
    else:
        stance, tone = f"{days}D MOVE-SIZE ENVELOPE ({ev_grade})", "info"
        primary = (
            f"Use the 80% edges ({_px(lo80)} / {_px(hi80)}) to stress-test stops and targets; "
            "pair this move-size cone with the Levels screen to anchor exact structural prices."
            if (lo80 and hi80) else
            "Enter a side, leverage, stop, and target above to test whether your trade survives ordinary volatility."
        )

    headline = (
        f"{coin} {days}-day cone spans {_px(lo80)}–{_px(hi80)} (80% band) and {_px(lo95)}–{_px(hi95)} (95% tail) around {_px(price)}."
        if (lo80 and hi80 and lo95 and hi95) else
        f"{coin} {days}-day move-size distribution around {_px(price)}."
    )
    return {
        "coin": coin,
        "interval": f"{days}d",
        "interval_label": f"{days}D CONE",
        "stance": stance,
        "stance_tone": tone,
        "headline": headline,
        "what_you_see": [
            f"50% inner range: {_px(lo50)}–{_px(hi50)} · 80% normal range: {_px(lo80)}–{_px(hi80)}." if (lo50 and hi50 and lo80 and hi80) else "Move-size fan computed from historical volatility paths.",
            str(ev_info.get("label") or f"Calibration status: {ev_grade} (move size only, never direction)."),
        ],
        "course_of_action": {
            "primary": primary,
            "stop_hygiene": "Keep liquidation far outside the 95% cone and keep stops outside high-probability noise.",
            "target_focus": f"Realistic {days}d targets typically sit inside the 80% envelope ({_px(lo80)}–{_px(hi80)})." if (lo80 and hi80) else "",
            "invalidation": "Re-run after any major volatility regime shift or macro event.",
        },
        "personal": {},
        "factors": factors,
        "quick_setups": [],
        "timeframe_strip": [],
        "disclaimer": "Calibrated move-size envelope only — never forecasts direction.",
    }
