"""Deribit Dealer Gamma Exposure (GEX), strike walls, and expiry pin map for BTC, ETH, and SOL.

Pure, zero-I/O analysis built on the live Deribit option chain already fetched by the desk.

Honesty rule:
  - Unsigned strike gamma concentration (`gross_gex_1pct_usd`), total open interest, max pain, and
    expiry timing are exact readings of Deribit's public chain.
  - Signed dealer GEX (`net_gex_1pct_usd`, `gamma_flip`, `pinning`/`accelerating` regime) relies on
    the standard crypto dealer positioning assumption (dealers net long calls from overwriting, net
    short puts from protective buying) because Deribit does not publish customer-vs-dealer sign.
    Every summary states this assumption plainly. Never forecasts direction; unchecked context.
"""
from __future__ import annotations

import datetime as dt
import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DAY_MS = 86_400_000
HOURS_PER_YEAR = 8760.0
MIN_T_YEARS = 1.0 / HOURS_PER_YEAR
MAX_DTE_DEFAULT = 45.0
REGIME_NET_RATIO = 0.15
TOP_STRIKES_LIMIT = 6
_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)


def _bs_gamma(spot: float, strike: float, t_years: float, sigma: float) -> float:
    """Black-Scholes gamma (r=0 forward-settled option); 0 when degenerate."""
    if not (spot > 0.0 and strike > 0.0 and t_years > 0.0 and sigma > 0.01):
        return 0.0
    st = sigma * math.sqrt(t_years)
    if st <= 1e-9:
        return 0.0
    d1 = (math.log(spot / strike) + 0.5 * sigma * sigma * t_years) / st
    if abs(d1) > 12.0:
        return 0.0
    return _INV_SQRT_2PI * math.exp(-0.5 * d1 * d1) / (spot * st)


def _normalize_iv(raw: float) -> float:
    """Handle both decimal IV (`0.55` from BTC/ETH chain) and percent IV (`55.0` from USDC chain)."""
    if not math.isfinite(raw) or raw <= 0.0:
        return 0.0
    return raw / 100.0 if raw > 3.0 else raw


def _expiry_ms(row: Mapping[str, Any], now_ms: int) -> Optional[int]:
    raw_ms = row.get("expiration_timestamp_ms")
    if raw_ms is not None and math.isfinite(float(raw_ms)):
        val = int(float(raw_ms))
        if val > 0:
            return val
    dte = row.get("dte")
    if dte is not None and math.isfinite(float(dte)) and float(dte) > 0:
        return int(now_ms + float(dte) * DAY_MS)
    exp = row.get("expiration")
    if exp is not None:
        try:
            ts = pd.Timestamp(exp)
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            if ts.hour == 0 and ts.minute == 0:
                ts = ts + pd.Timedelta(hours=8)  # Deribit expires 08:00 UTC
            return int(ts.timestamp() * 1000)
        except Exception:  # noqa: BLE001
            return None
    return None


def _max_pain(contracts: Sequence[Tuple[float, str, float]]) -> Optional[float]:
    """Strike minimizing aggregate intrinsic payout `sum(OI * intrinsic)` across listed strikes."""
    strikes = sorted({k for k, _, _ in contracts})
    if not strikes:
        return None
    best_k = strikes[0]
    best_val = math.inf
    for test_s in strikes:
        payout = 0.0
        for k, kind, oi in contracts:
            if kind == "call":
                if test_s > k:
                    payout += oi * (test_s - k)
            else:
                if k > test_s:
                    payout += oi * (k - test_s)
        if payout < best_val:
            best_val = payout
            best_k = test_s
    return float(best_k)


def _gamma_flip(
    contracts: Sequence[Tuple[float, str, float, float, float]],
    spot: float,
) -> Optional[float]:
    """Spot level nearest `spot` in `[0.75*S, 1.25*S]` where estimated net dealer GEX crosses zero."""
    if not contracts or spot <= 0.0:
        return None
    grid = np.linspace(spot * 0.75, spot * 1.25, 41)

    def _net_at(s_val: float) -> float:
        tot = 0.0
        for k, kind, t_yr, sigma, oi in contracts:
            g = _bs_gamma(s_val, k, t_yr, sigma) * oi * (s_val * s_val) * 0.01
            tot += g if kind == "call" else -g
        return tot

    vals = [_net_at(float(s)) for s in grid]
    crossings: List[float] = []
    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if v0 == 0.0:
            crossings.append(float(grid[i]))
        elif (v0 < 0.0 < v1) or (v1 < 0.0 < v0):
            frac = abs(v0) / (abs(v0) + abs(v1))
            crossings.append(float(grid[i] + frac * (grid[i + 1] - grid[i])))
    if not crossings:
        return None
    return min(crossings, key=lambda x: abs(x - spot))


def analyze_gex(
    chain: Optional[pd.DataFrame],
    *,
    coin: str,
    spot_px: float,
    now_ms: int,
    atr: Optional[float] = None,
    max_dte: float = MAX_DTE_DEFAULT,
) -> Optional[Dict[str, Any]]:
    """Compute Deribit strike gamma map, estimated dealer GEX regime, and nearest expiry pin. Pure."""
    if chain is None or chain.empty or not (math.isfinite(spot_px) and spot_px > 0.0):
        return None
    need = ("strike", "type", "mark_iv", "open_interest")
    if any(col not in chain.columns for col in need):
        return None

    parsed: List[Tuple[float, str, float, float, float, int]] = []  # (K, type, t_yr, iv, oi, exp_ms)
    for row in chain.to_dict("records"):
        try:
            k = float(row["strike"])
            oi = float(row["open_interest"] or 0.0)
            iv = _normalize_iv(float(row["mark_iv"] or 0.0))
        except (TypeError, ValueError):
            continue
        kind = str(row.get("type") or "").strip().lower()
        if kind not in ("call", "put") or not (math.isfinite(k) and k > 0.0 and oi > 0.0 and iv > 0.01):
            continue
        exp_ms = _expiry_ms(row, now_ms)
        if exp_ms is None or exp_ms <= now_ms:
            continue
        dte_days = (exp_ms - now_ms) / DAY_MS
        if dte_days > max_dte:
            continue
        t_yr = max(dte_days / 365.0, MIN_T_YEARS)
        parsed.append((k, kind, t_yr, iv, oi, exp_ms))

    if not parsed:
        return None

    by_strike: Dict[float, Dict[str, float]] = {}
    by_expiry: Dict[int, List[Tuple[float, str, float, float]]] = {}
    call_gex_total = put_gex_total = total_oi = 0.0

    for k, kind, t_yr, iv, oi, exp_ms in parsed:
        gex_1pct = oi * _bs_gamma(spot_px, k, t_yr, iv) * (spot_px * spot_px) * 0.01
        total_oi += oi
        if kind == "call":
            call_gex_total += gex_1pct
        else:
            put_gex_total += gex_1pct
        bucket = by_strike.setdefault(k, {"call_gex": 0.0, "put_gex": 0.0, "call_oi": 0.0, "put_oi": 0.0})
        bucket[f"{kind}_gex"] += gex_1pct
        bucket[f"{kind}_oi"] += oi
        by_expiry.setdefault(exp_ms, []).append((k, kind, oi, gex_1pct))

    gross_total = call_gex_total + put_gex_total
    if gross_total <= 0.0:
        return None
    net_total = call_gex_total - put_gex_total
    net_ratio = net_total / gross_total
    regime = "pinning" if net_ratio >= REGIME_NET_RATIO else "accelerating" if net_ratio <= -REGIME_NET_RATIO else "neutral"

    strike_rows: List[Dict[str, Any]] = []
    for k, d in sorted(by_strike.items()):
        gross = d["call_gex"] + d["put_gex"]
        net = d["call_gex"] - d["put_gex"]
        strike_rows.append({
            "px": k,
            "call_gex_1pct_usd": d["call_gex"],
            "put_gex_1pct_usd": d["put_gex"],
            "gross_gex_1pct_usd": gross,
            "net_gex_1pct_usd": net,
            "call_oi": d["call_oi"],
            "put_oi": d["put_oi"],
            "dist_frac": (k - spot_px) / spot_px,
            "dist_atr": (abs(k - spot_px) / atr) if (atr and atr > 0) else None,
        })

    above_calls = [r for r in strike_rows if r["px"] >= spot_px * 0.99 and r["call_gex_1pct_usd"] > 0]
    below_puts = [r for r in strike_rows if r["px"] <= spot_px * 1.01 and r["put_gex_1pct_usd"] > 0]
    call_wall = max(above_calls, key=lambda r: r["call_gex_1pct_usd"]) if above_calls else None
    put_wall = max(below_puts, key=lambda r: r["put_gex_1pct_usd"]) if below_puts else None

    flip = _gamma_flip([(k, kind, t_yr, iv, oi) for k, kind, t_yr, iv, oi, _ in parsed], spot_px)

    # Nearest meaningful expiry (and check if it's a Friday 08:00 UTC weekly/monthly expiry)
    exp_items = sorted(by_expiry.items(), key=lambda kv: kv[0])
    chosen_exp_ms, chosen_rows = exp_items[0]
    # Prefer the nearest expiry holding >= 5% of total OI (skips tiny 0DTE dust when a big Friday sits 24h away)
    for ems, erows in exp_items:
        if sum(r[2] for r in erows) / total_oi >= 0.05:
            chosen_exp_ms, chosen_rows = ems, erows
            break
    exp_dt = dt.datetime.fromtimestamp(chosen_exp_ms / 1000.0, tz=dt.timezone.utc)
    hours_to_exp = max(0.0, (chosen_exp_ms - now_ms) / 3_600_000.0)
    exp_oi = sum(r[2] for r in chosen_rows)
    exp_by_k: Dict[float, float] = {}
    for k, _, _, g1 in chosen_rows:
        exp_by_k[k] = exp_by_k.get(k, 0.0) + g1
    top_pin_k = max(exp_by_k.items(), key=lambda kv: kv[1])[0] if exp_by_k else None
    exp_oi_share = (exp_oi / total_oi) if total_oi > 0 else 0.0
    mp_px = _max_pain([(k, kind, oi) for k, kind, oi, _ in chosen_rows])
    next_expiry: Dict[str, Any] = {
        "expiration_ms": chosen_exp_ms,
        "expiration_iso": exp_dt.strftime("%Y-%m-%d %H:%M UTC"),
        "hours_to_expiry": hours_to_exp,
        "is_friday_expiry": exp_dt.weekday() == 4,
        "pin_window": hours_to_exp <= 72.0,
        "expiry_oi_share": exp_oi_share,
        "max_pain_px": mp_px,
        "top_pin_strike": top_pin_k,
        "pin_gex_1pct_usd": exp_by_k.get(top_pin_k, 0.0) if top_pin_k is not None else 0.0,
    }

    reach = (6.0 * atr / spot_px) if (atr and atr > 0) else 0.25
    in_reach = [r for r in strike_rows if abs(r["dist_frac"]) <= max(reach, 0.15)]
    top_strikes = sorted(in_reach or strike_rows, key=lambda r: -r["gross_gex_1pct_usd"])[:TOP_STRIKES_LIMIT]
    top_strikes.sort(key=lambda r: -r["px"])

    def _m(v: float) -> str:
        av, sign = abs(v), "-" if v < 0 else ""
        return f"{sign}${av / 1e6:,.1f}M" if av >= 1e6 else f"{sign}${av / 1e3:,.0f}k"

    def _p(v: float) -> str:
        return f"${v:,.0f}" if v >= 1000 else f"${v:,.2f}"

    reg_desc = {
        "pinning": "positive (pinning bias: dealer hedging tends to dampen breaks and favor mean-reversion)",
        "accelerating": "negative (accelerating bias: dealer hedging can amplify breaks and wicks)",
        "neutral": "balanced (no strong net dealer gamma tilt)",
    }[regime]
    lines = [
        f"Deribit GEX ({coin}, <= {int(max_dte)}d, estimated dealer sign): net {_m(net_total)} per 1% move "
        f"(gross {_m(gross_total)}) — {reg_desc}.",
    ]
    wall_parts: List[str] = []
    if call_wall:
        wall_parts.append(f"call wall {_p(call_wall['px'])} ({call_wall['dist_frac'] * 100:+.1f}%, {_m(call_wall['call_gex_1pct_usd'])}/1%)")
    if put_wall:
        wall_parts.append(f"put wall {_p(put_wall['px'])} ({put_wall['dist_frac'] * 100:+.1f}%, {_m(put_wall['put_gex_1pct_usd'])}/1%)")
    if flip is not None:
        wall_parts.append(f"gamma flip {_p(flip)} ({(flip / spot_px - 1.0) * 100:+.1f}%)")
    if wall_parts:
        lines.append("Deribit walls: " + "; ".join(wall_parts) + ".")
    pin_str = f"top pin {_p(top_pin_k)}" if top_pin_k is not None else "no dominant pin"
    mp_str = f", max pain {_p(next_expiry['max_pain_px'])}" if next_expiry["max_pain_px"] is not None else ""
    lines.append(
        f"Next major expiry {next_expiry['expiration_iso']} ({hours_to_exp:.0f}h, "
        f"{next_expiry['expiry_oi_share'] * 100:.0f}% of <= {int(max_dte)}d OI): {pin_str}{mp_str}."
    )

    return {
        "coin": coin,
        "spot_px": spot_px,
        "max_dte": max_dte,
        "contracts": len(parsed),
        "regime": regime,
        "net_gex_1pct_usd": net_total,
        "gross_gex_1pct_usd": gross_total,
        "call_gex_1pct_usd": call_gex_total,
        "put_gex_1pct_usd": put_gex_total,
        "net_ratio": net_ratio,
        "call_wall": call_wall,
        "put_wall": put_wall,
        "gamma_flip": flip,
        "next_expiry": next_expiry,
        "top_strikes": top_strikes,
        "lines": lines,
        "assumption_note": "Strike OI & gross gamma are exact Deribit chain readings; net dealer sign assumes dealers are net long calls and short puts (unchecked).",
    }


__all__ = ["MAX_DTE_DEFAULT", "analyze_gex"]
