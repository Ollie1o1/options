"""Intraday Sweep & Reclaim (liquidity raid) detector for tight-stop leveraged setups.

Pure, zero-I/O analysis. Detects when a completed 15m or 1h bar wicks through an unswept daily key level
or Hyperliquid liquidation cluster and closes back inside it within 1-3 bars, then builds a tight-stop
paper plan sized with exact Hyperliquid tiered liquidation safety (`liq_buffer = 3.0`).

Honesty rule: the rule FAILED its registered 2020-23 test (docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md: -0.28R a
trade after costs, -0.30R on the holdout), so every setup carries that tier from `report_cards`, caps risk at 0.5% of
bankroll, never forecasts direction, and surfaces counter-trend cautions plainly. Context only; paper only.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from src.crypto_desk import levels as lv
from src.crypto_desk.pricing import isolated_liquidation_price, max_safe_leverage

INTERVAL_MS: Dict[str, int] = {"15m": 900_000, "1h": 3_600_000}
LOOKBACK_BARS: Dict[str, int] = {"15m": 16, "1h": 12}     # 4h on 15m, 12h on 1h
MIN_BARS: int = 20
ATR_BARS: int = 14
VOL_BARS: int = 20
MAX_RECLAIM_BARS: int = 3
MAX_AGE_BARS: int = 6
MIN_PIERCE_INTRA_ATR: float = 0.08
MAX_PIERCE_DAILY_ATR: float = 2.0
STOP_BUFFER_INTRA_ATR: float = 0.15
MIN_STOP_FRAC: float = 0.0015
MAX_STOP_FRAC: float = 0.08
MIN_TARGET_R: float = 2.0
MAX_TARGET_R: float = 6.0
DEFAULT_TARGET_R: float = 2.5
VOL_SPIKE_RATIO: float = 1.5
OI_FLUSH_PCT: float = -0.005                              # -0.5% drop in coin-denominated OI base
UNPROVEN_RISK_PCT: float = 0.5


def _tier() -> str:
    from src.crypto_desk import report_cards as rc

    return str(rc.lookup("setup:sweep_reclaim")["grade"])


@dataclass(frozen=True)
class RefLevel:
    """A resting liquidity pool entering the intraday window (key daily level or HL liquidation cluster)."""
    price: float
    side: str               # "low" (bullish sweep target below price) or "high" (bearish sweep target above)
    label: str
    kind: str               # "level" or "liq_cluster"
    priority: int = 10
    value_usd: Optional[float] = None


def reference_levels(
    daily_bars: lv.Bars,
    *,
    asof_day: int,
    daily_atr: float,
    clusters: Sequence[Mapping[str, Any]] = (),
    max_daily_atr: float = 4.0,
) -> List[RefLevel]:
    """Unswept daily highs/lows as of start of `asof_day` (before today's wicks) plus HL liquidation clusters."""
    from src.crypto_desk.levels_screen import _labels

    b = daily_bars.upto(asof_day)
    out: List[RefLevel] = []
    if len(b) >= 2 and daily_atr > 0:
        ref_px = float(b.close[-1])
        raw = lv.find_levels(b, asof_day=asof_day)
        for z in lv.zones(raw, price=ref_px, atr=daily_atr):
            if z.dist_atr > max_daily_atr:
                continue
            prio = 40 if ("equal_highs" in z.tags or "equal_lows" in z.tags) else (
                30 if any(t in z.tags for t in ("pmh", "pml", "pwh", "pwl")) else 20
            )
            out.append(RefLevel(
                price=z.price,
                side="high" if z.above else "low",
                label=_labels(z.tags),
                kind="level",
                priority=prio,
            ))
    for c in clusters:
        px = float(c.get("px") or 0.0)
        if px <= 0.0:
            continue
        side = "low" if str(c.get("side") or "") == "long" else "high"
        val = float(c.get("value_usd") or 0.0)
        who = "HL long liq cluster" if side == "low" else "HL short liq cluster"
        out.append(RefLevel(price=px, side=side, label=who, kind="liq_cluster", priority=35, value_usd=val))
    return out


def _clean_intraday(df: Optional[pd.DataFrame], *, interval: str, now_ms: int) -> Optional[pd.DataFrame]:
    if df is None or df.empty or interval not in INTERVAL_MS:
        return None
    bar_ms = INTERVAL_MS[interval]
    cols = ["open_time_ms", "open", "high", "low", "close", "volume"]
    if any(c not in df.columns for c in cols):
        return None
    d = df[cols].apply(pd.to_numeric, errors="coerce")
    ok = (
        np.isfinite(d.to_numpy(dtype=float)).all(axis=1)
        & (d["close"].to_numpy(dtype=float) > 0.0)
        & (d["open"].to_numpy(dtype=float) > 0.0)
        & (d["open_time_ms"].to_numpy(dtype=np.int64) + bar_ms <= int(now_ms))
    )
    d = d[ok].drop_duplicates("open_time_ms", keep="last").sort_values("open_time_ms").reset_index(drop=True)
    return d if len(d) >= MIN_BARS else None


def _intra_atr(d: pd.DataFrame, n: int = ATR_BARS) -> Optional[float]:
    if len(d) < n + 1:
        return None
    h = d["high"].to_numpy(dtype=float)[-n:]
    lo = d["low"].to_numpy(dtype=float)[-n:]
    c = d["close"].to_numpy(dtype=float)[-n - 1:-1]
    tr = np.maximum(h - lo, np.maximum(np.abs(h - c), np.abs(lo - c)))
    val = float(np.mean(tr))
    return val if math.isfinite(val) and val > 0.0 else None


def _oi_delta_base(oi_df: Optional[pd.DataFrame], start_ms: int, end_ms: int) -> Optional[float]:
    """Fractional change in coin-denominated `oi_base` across `[start_ms, end_ms]`, or None if snapshots are sparse."""
    if oi_df is None or oi_df.empty or "ts_ms" not in oi_df.columns or "oi_base" not in oi_df.columns:
        return None
    ts = pd.to_numeric(oi_df["ts_ms"], errors="coerce").to_numpy(dtype=float)
    oi = pd.to_numeric(oi_df["oi_base"], errors="coerce").to_numpy(dtype=float)
    ok = np.isfinite(ts) & np.isfinite(oi) & (oi > 0.0)
    ts, oi = ts[ok], oi[ok]
    if len(ts) < 2:
        return None
    pre_mask = (ts >= start_ms - 2 * 3_600_000) & (ts <= start_ms + 900_000)
    post_mask = (ts >= start_ms + 900_000) & (ts <= end_ms + 1_800_000)
    if not pre_mask.any() or not post_mask.any():
        return None
    pre_oi = float(oi[np.flatnonzero(pre_mask)[-1]])
    post_oi = float(oi[np.flatnonzero(post_mask)[-1]])
    return (post_oi - pre_oi) / pre_oi if pre_oi > 0 else None


def _pick_target(
    side: str,
    entry: float,
    stop_dist: float,
    refs: Sequence[RefLevel],
) -> Tuple[float, str]:
    """Nearest opposing unswept level or liq cluster offering 2R..6R, else 2.5R default."""
    up = side == "long"
    cands: List[Tuple[float, str]] = []
    for ref in refs:
        if up and ref.side == "high" and ref.price > entry:
            r = (ref.price - entry) / stop_dist
            if MIN_TARGET_R <= r <= MAX_TARGET_R:
                cands.append((ref.price, ref.label))
        elif (not up) and ref.side == "low" and ref.price < entry:
            r = (entry - ref.price) / stop_dist
            if MIN_TARGET_R <= r <= MAX_TARGET_R:
                cands.append((ref.price, ref.label))
    if cands:
        cands.sort(key=lambda x: abs(x[0] - entry))
        return cands[0]
    default_px = entry + DEFAULT_TARGET_R * stop_dist if up else max(entry * 0.05, entry - DEFAULT_TARGET_R * stop_dist)
    return default_px, f"{DEFAULT_TARGET_R:.1f}R default"


def _wall_near_stop(walls: Sequence[Mapping[str, Any]], *, side: str, level_px: float, intra_atr: float) -> bool:
    want = "bid" if side == "long" else "ask"
    for w in walls:
        if str(w.get("side") or "") != want or str(w.get("classification") or "") != "structural_shelf":
            continue
        px = float(w.get("px") or 0.0)
        if px > 0 and abs(px - level_px) <= max(1.5 * intra_atr, level_px * 0.01):
            return True
    return False


def detect_sweeps(
    coin: str,
    candles: Optional[pd.DataFrame],
    refs: Sequence[RefLevel],
    *,
    interval: str,
    price: float,
    now_ms: int,
    daily_atr: float,
    clusters: Sequence[Mapping[str, Any]] = (),
    oi_df: Optional[pd.DataFrame] = None,
    walls: Sequence[Mapping[str, Any]] = (),
    lean_side: Optional[str] = None,
    equity_usd: float = 10_000.0,
    risk_pct: float = 1.0,
    max_leverage: int = 20,
    leverage_cap: Optional[float] = None,
    margin_table: Any = None,
) -> List[Dict[str, Any]]:
    """Detect fresh intraday Sweep & Reclaim setups on completed `15m` or `1h` bars. Pure."""
    if not (math.isfinite(price) and price > 0.0 and daily_atr > 0.0) or not refs:
        return []
    d = _clean_intraday(candles, interval=interval, now_ms=now_ms)
    if d is None:
        return []
    iatr = _intra_atr(d)
    if iatr is None:
        return []

    bar_ms = INTERVAL_MS[interval]
    ts = d["open_time_ms"].to_numpy(dtype=np.int64)
    op = d["open"].to_numpy(dtype=float)
    hi = d["high"].to_numpy(dtype=float)
    lo = d["low"].to_numpy(dtype=float)
    cl = d["close"].to_numpy(dtype=float)
    vo = d["volume"].to_numpy(dtype=float)
    n = len(d)
    lookback = min(n - 2, LOOKBACK_BARS[interval])
    first_i = max(1, n - lookback)
    min_pierce = MIN_PIERCE_INTRA_ATR * iatr
    max_pierce = MAX_PIERCE_DAILY_ATR * daily_atr

    found: Dict[str, Dict[str, Any]] = {}
    for ref in sorted(refs, key=lambda x: -x.priority):
        trade_side = "long" if ref.side == "low" else "short"
        up = trade_side == "long"
        L = ref.price

        # Find the first raid of `L` in the lookback window (resting stops are only fresh on the first pierce)
        best_match: Optional[Tuple[int, int, float]] = None
        for i in range(first_i, n):
            pierce = (L - lo[i]) if up else (hi[i] - L)
            if pierce < min_pierce:
                continue
            # First pierce of `L` in the window: validate approach, depth, reclaim, freshness, and intact hold
            if pierce > max_pierce:
                break
            if (max(op[i], cl[i - 1]) < L) if up else (min(op[i], cl[i - 1]) > L):
                break
            reclaim_j: Optional[int] = None
            for j in range(i, min(n, i + MAX_RECLAIM_BARS + 1)):
                if (cl[j] > L) if up else (cl[j] < L):
                    reclaim_j = j
                    break
            if reclaim_j is None or (n - 1 - reclaim_j) > MAX_AGE_BARS:
                break
            extreme = float(np.min(lo[i:reclaim_j + 1])) if up else float(np.max(hi[i:reclaim_j + 1]))
            # Ensure the reclaim stayed intact through the latest closed bar and live price
            if reclaim_j + 1 < n:
                after = cl[reclaim_j + 1:]
                if (np.min(after) < extreme) if up else (np.max(after) > extreme):
                    break
            if (price <= extreme) if up else (price >= extreme):
                break
            mid_fail = L - 0.5 * (L - extreme) if up else L + 0.5 * (extreme - L)
            if (price < mid_fail) if up else (price > mid_fail):
                break
            best_match = (i, reclaim_j, extreme)
            break

        if best_match is None:
            continue
        i, j, extreme = best_match

        stop = (extreme - STOP_BUFFER_INTRA_ATR * iatr) if up else (extreme + STOP_BUFFER_INTRA_ATR * iatr)
        if stop <= 0.0:
            continue
        stop_dist = abs(price - stop)
        stop_frac = stop_dist / price
        if not (MIN_STOP_FRAC <= stop_frac <= MAX_STOP_FRAC):
            continue

        # Trailing median volume prior to the sweep bar
        v_start = max(0, i - VOL_BARS)
        v_base = float(np.median(vo[v_start:i])) if i > v_start else 0.0
        sweep_vol = float(np.max(vo[i:j + 1]))
        vol_ratio = (sweep_vol / v_base) if v_base > 0.0 else None
        vol_spike = bool(vol_ratio is not None and vol_ratio >= VOL_SPIKE_RATIO)

        oi_chg = _oi_delta_base(oi_df, int(ts[i]), int(ts[j]) + bar_ms)
        oi_flushed = bool(oi_chg is not None and oi_chg <= OI_FLUSH_PCT)

        liq_hit = ref.kind == "liq_cluster"
        if not liq_hit:
            want_cside = "long" if up else "short"
            for c in clusters:
                if str(c.get("side") or "") != want_cside:
                    continue
                cpx = float(c.get("px") or 0.0)
                if cpx > 0 and ((extreme - 0.25 * daily_atr <= cpx <= L + 0.15 * daily_atr) if up
                                else (L - 0.15 * daily_atr <= cpx <= extreme + 0.25 * daily_atr)):
                    liq_hit = True
                    break

        lean_rel = "none" if lean_side is None else ("with" if lean_side == trade_side else "against")
        wall_ok = _wall_near_stop(walls, side=trade_side, level_px=L, intra_atr=iatr)
        target, target_basis = _pick_target(trade_side, price, stop_dist, refs)
        r_mult = abs(target - price) / stop_dist
        risk = min(float(risk_pct), UNPROVEN_RISK_PCT)
        notional = equity_usd * risk / 100.0 / stop_frac
        need_lev = notional / equity_usd if equity_usd > 0 else None

        safe: Optional[float] = None
        liq_px: Optional[float] = None
        try:
            safe = max_safe_leverage(
                stop_frac, trade_side, liq_buffer=3.0, notional_usd=max(notional, 1.0),
                margin_table=margin_table, max_leverage=int(max_leverage), user_leverage_cap=leverage_cap,
            )
            if safe and safe >= 1.0:
                liq_px = isolated_liquidation_price(
                    price, trade_side, safe, notional_usd=max(notional, 1.0),
                    margin_table=margin_table, max_leverage=int(max_leverage),
                ).liq_px
        except (ValueError, ZeroDivisionError):
            safe = None

        confirmations: List[str] = [f"reclaimed in {j - i + 1} bar{'s' if j > i else ''}"]
        cautions: List[str] = []
        score = ref.priority
        if vol_spike and vol_ratio is not None:
            confirmations.append(f"volume {vol_ratio:.1f}x median")
            score += 15
        if oi_flushed and oi_chg is not None:
            confirmations.append(f"OI flushed {oi_chg * 100:+.1f}%")
            score += 20
        elif oi_chg is not None and oi_chg > 0.005:
            cautions.append(f"OI rose {oi_chg * 100:+.1f}% during wick (new positioning, not just flush)")
        if liq_hit:
            confirmations.append("overlaps HL liquidation cluster")
            score += 20
        if wall_ok:
            confirmations.append("structural book shelf nearby")
            score += 10
        if lean_rel == "with":
            confirmations.append(f"aligned with daily {lean_side} lean")
            score += 15
        elif lean_rel == "against":
            cautions.append(f"counter-trend against daily {lean_side} lean")
        if (price > L + 0.75 * iatr) if up else (price < L - 0.75 * iatr):
            cautions.append("price already moved away from reclaimed level; limit re-test is tighter")

        age_bars = n - 1 - j
        setup: Dict[str, Any] = {
            "coin": coin,
            "interval": interval,
            "side": trade_side,
            "tier": _tier(),
            "level_px": L,
            "level_label": ref.label,
            "level_kind": ref.kind,
            "sweep_extreme": extreme,
            "pierce_frac": abs(L - extreme) / L,
            "sweep_time_ms": int(ts[i]),
            "reclaim_time_ms": int(ts[j]) + bar_ms,
            "bars_to_reclaim": int(j - i + 1),
            "age_bars": int(age_bars),
            "entry": price,
            "retest_entry": L,
            "stop": stop,
            "target": target,
            "target_basis": target_basis,
            "stop_frac": stop_frac,
            "target_frac": abs(target - price) / price,
            "r_multiple": r_mult,
            "fair_win_rate": 1.0 / (1.0 + r_mult) if r_mult > 0 else None,
            "risk_pct": risk,
            "notional_usd": notional,
            "account_leverage": need_lev,
            "max_safe_leverage": safe,
            "liq_px_at_max": liq_px,
            "sizable": bool(safe and need_lev is not None and need_lev <= safe),
            "vol_ratio": vol_ratio,
            "vol_spike": vol_spike,
            "oi_change_pct": oi_chg,
            "oi_flushed": oi_flushed,
            "liq_cluster_hit": liq_hit,
            "wall_support": wall_ok,
            "lean_rel": lean_rel,
            "confirmations": confirmations,
            "cautions": cautions,
            "score": score,
        }
        prev = found.get(trade_side)
        if prev is None or (setup["score"], -setup["age_bars"]) > (prev["score"], -prev["age_bars"]):
            found[trade_side] = setup

    return sorted(found.values(), key=lambda x: (-x["score"], x["age_bars"]))


__all__ = [
    "INTERVAL_MS", "LOOKBACK_BARS", "RefLevel", "detect_sweeps", "reference_levels",
]
