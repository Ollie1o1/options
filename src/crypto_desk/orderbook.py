"""Pure zero-I/O Hyperliquid L2 Order Book Liquidity, Order-Count (`n`) Spoof & Wall Analyzer.

Strictly honest execution-intelligence module:
  - Computes multi-band USD depth, imbalance, and resting order counts (`n`) at ±0.5%, ±2%, ±5%.
  - Classifies major resting liquidity walls using order concentration (`n` and `usd / n`):
      * Structural Shelf (`n >= 10` distinct orders): organic multi-participant liquidity.
      * Mixed Cluster (`4 <= n <= 9`): moderate participation.
      * Concentrated / Spoofable Wall (`n <= 3`): single whale / easily pulled order.
  - Tracks wall persistence across recent archived `l2_depth_snapshots`.
  - Checks user trade levels (Entry, Stop, Target, Liquidation) against the book for concrete
    execution hazards (stop sweep in front of shelf, target stall behind wall, stop air-pocket,
    and reliance on concentrated/spoofable walls) plus exact Maker ALO placement suggestions.

NEVER feeds directional probability boosts into Monte Carlo, Empirical, or Deribit models.
"""
from __future__ import annotations

import math
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.crypto_desk.hyperliquid import L2BookSnapshot

DEPTH_BANDS: Tuple[Tuple[str, float], ...] = (
    ("0.5%", 0.005),
    ("2%", 0.02),
    ("5%", 0.05),
)

STRUCTURAL_MIN_ORDERS: int = 10
CONCENTRATED_MAX_ORDERS: int = 3
WALL_PERSISTENCE_TOL_FRAC: float = 0.004  # ±0.40% price tolerance matching across snapshots
WALL_PERSISTENCE_WINDOW_MS: int = 4 * 3_600_000  # 4 hours lookback
WALL_SELF_GAP_MS: int = 5_000


def _fmt_px(px: float) -> str:
    if px >= 1000.0:
        return f"${px:,.2f}"
    if px >= 1.0:
        return f"${px:,.4g}"
    return f"${px:.6g}"


def _fmt_usd(val: float) -> str:
    av = abs(val)
    if av >= 1_000_000.0:
        return f"${val / 1_000_000.0:,.2f}M"
    if av >= 1_000.0:
        return f"${val / 1_000.0:,.1f}k"
    return f"${val:,.0f}"


def choose_macro_sig_figs(mid_px: float) -> int:
    """Pick adaptive Hyperliquid `nSigFigs` targeting ~±2% to ±10% macro depth over 20 levels.

    Hyperliquid's 20-level L2 book ticks by `10^(floor(log10(px)) - (nSigFigs - 1))`:
      - Leading mantissa `1.0..2.4`: `nSigFigs=3` steps ~0.4%–1.0%/lvl (20 lvls ≈ 8%–20% span).
      - Leading mantissa `2.5..9.9`: `nSigFigs=3` steps ~0.1%–0.4%/lvl (20 lvls ≈ 2%–8% span).
    So `nSigFigs=3` consistently covers the ±2%..±10% macro window across all price magnitudes.
    """
    if not math.isfinite(mid_px) or mid_px <= 0.0:
        return 3
    return 3


def classify_wall(usd: float, order_count: Optional[int]) -> Tuple[str, Optional[float], bool]:
    """Classify a resting price level as structural shelf vs concentrated/spoofable wall."""
    if order_count is None or order_count <= 0:
        return "unknown_n", None, False
    n = int(order_count)
    avg_usd = float(usd) / float(n)
    if n >= STRUCTURAL_MIN_ORDERS:
        return "structural_shelf", avg_usd, False
    if n <= CONCENTRATED_MAX_ORDERS:
        return "concentrated_spoofable", avg_usd, True
    return "mixed_cluster", avg_usd, False


def _extract_levels(
    book: Optional[L2BookSnapshot], side: str
) -> Tuple[List[Tuple[float, float, Optional[int]]], bool]:
    """Return `([(px, sz, n_or_none), ...], has_counts)` for `'bid'` or `'ask'`."""
    if book is None:
        return [], False
    raw_lvls = book.bids if side == "bid" else book.asks
    raw_cnts = book.bid_counts if side == "bid" else book.ask_counts
    has_cnts = len(raw_cnts) == len(raw_lvls) and any(int(x) > 0 for x in raw_cnts)
    out: List[Tuple[float, float, Optional[int]]] = []
    for idx, (px, sz) in enumerate(raw_lvls):
        if px > 0.0 and sz > 0.0 and math.isfinite(px) and math.isfinite(sz):
            n_val: Optional[int] = int(raw_cnts[idx]) if has_cnts else None
            out.append((float(px), float(sz), n_val))
    return out, has_cnts


def _side_span_frac(levels: Sequence[Tuple[float, float, Optional[int]]], mid_px: float, side: str) -> float:
    if not levels or mid_px <= 0.0:
        return 0.0
    far_px = levels[-1][0]
    return max(0.0, (mid_px - far_px) / mid_px) if side == "bid" else max(0.0, (far_px - mid_px) / mid_px)


def _compute_band(
    bids: Sequence[Tuple[float, float, Optional[int]]],
    asks: Sequence[Tuple[float, float, Optional[int]]],
    *,
    mid_px: float,
    band_frac: float,
    label: str,
    has_counts: bool,
    source: str,
) -> Dict[str, Any]:
    lo = mid_px * (1.0 - band_frac)
    hi = mid_px * (1.0 + band_frac)

    b_usd = 0.0
    b_n = 0
    for px, sz, n in bids:
        if px >= lo - 1e-12:
            b_usd += px * sz
            if n is not None:
                b_n += n

    a_usd = 0.0
    a_n = 0
    for px, sz, n in asks:
        if px <= hi + 1e-12:
            a_usd += px * sz
            if n is not None:
                a_n += n

    total = b_usd + a_usd
    imb: Optional[float] = (b_usd - a_usd) / total if total > 0.0 else None
    cov_bid = _side_span_frac(bids, mid_px, "bid") >= 0.80 * band_frac
    cov_ask = _side_span_frac(asks, mid_px, "ask") >= 0.80 * band_frac

    return {
        "label": f"±{label}",
        "band_pct": band_frac,
        "bid_usd": b_usd,
        "ask_usd": a_usd,
        "total_usd": total,
        "imbalance": imb,
        "bid_orders_n": b_n if has_counts else None,
        "ask_orders_n": a_n if has_counts else None,
        "covered_bid": cov_bid,
        "covered_ask": cov_ask,
        "covered": cov_bid and cov_ask,
        "source": source,
    }


def _detect_walls(
    levels: Sequence[Tuple[float, float, Optional[int]]],
    *,
    side: str,
    mid_px: float,
    max_walls: int = 5,
) -> List[Dict[str, Any]]:
    if not levels or mid_px <= 0.0:
        return []
    notionals = [px * sz for px, sz, _ in levels]
    side_total = sum(notionals)
    if side_total <= 0.0:
        return []
    med = float(median(notionals)) if len(notionals) >= 3 else (side_total / len(notionals))
    # Significant shelf/wall: clearly stands out above normal resting depth
    min_wall_usd = max(2.0 * med, 0.10 * side_total)

    walls: List[Dict[str, Any]] = []
    for px, sz, n in levels:
        usd = px * sz
        if usd < min_wall_usd:
            continue
        cls, avg_usd, spoof = classify_wall(usd, n)
        dist_pct = (px - mid_px) / mid_px
        walls.append({
            "side": side,
            "px": px,
            "sz": sz,
            "usd": usd,
            "share_of_side": usd / side_total,
            "dist_pct": dist_pct,
            "n": n,
            "avg_order_usd": avg_usd,
            "classification": cls,
            "spoof_risk": spoof,
            "persistence_hits": 0,
            "persistence_total": 0,
            "persistence_status": "no_history",
        })

    walls.sort(key=lambda w: float(w["usd"]), reverse=True)
    return walls[:max_walls]


def _annotate_wall_persistence(
    walls: List[Dict[str, Any]],
    recent_snapshots: Sequence[Mapping[str, Any]],
    *,
    asof_ms: int,
) -> None:
    if not walls or not recent_snapshots:
        return
    priors = [
        s
        for s in recent_snapshots
        if isinstance(s, Mapping)
        and int(s.get("ts_ms") or 0) < asof_ms - WALL_SELF_GAP_MS
        and int(s.get("ts_ms") or 0) >= asof_ms - WALL_PERSISTENCE_WINDOW_MS
    ][:10]
    n_prior = len(priors)
    for w in walls:
        w["persistence_total"] = n_prior
        if n_prior < 2:
            w["persistence_status"] = "no_history"
            w["persistence_hits"] = 0
            continue
        hits = 0
        w_side = str(w["side"])
        w_px = float(w["px"])
        for snap in priors:
            snap_walls = snap.get("top_walls") or []
            matched = any(
                isinstance(sw, Mapping)
                and str(sw.get("side") or "") == w_side
                and float(sw.get("px") or 0.0) > 0.0
                and abs(float(sw["px"]) - w_px) / w_px <= WALL_PERSISTENCE_TOL_FRAC
                for sw in snap_walls
            )
            if matched:
                hits += 1
        w["persistence_hits"] = hits
        if hits >= 2 or (hits / n_prior >= 0.50):
            w["persistence_status"] = "persistent"
        else:
            w["persistence_status"] = "new_or_flashing"


def _trade_plan_hazards(
    *,
    side: Optional[str],
    entry_px: float,
    stop_px: Optional[float],
    target_px: Optional[float],
    liq_px: Optional[float],
    notional_usd: Optional[float],
    bid_walls: Sequence[Mapping[str, Any]],
    ask_walls: Sequence[Mapping[str, Any]],
    macro_bids: Sequence[Tuple[float, float, Optional[int]]],
    macro_asks: Sequence[Tuple[float, float, Optional[int]]],
    best_bid: Optional[float],
    best_ask: Optional[float],
) -> Tuple[List[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Check user trade levels against resting walls and liquidity air-pockets."""
    s_norm = str(side or "").strip().lower()
    if s_norm not in ("long", "short") or entry_px <= 0.0:
        return [], None

    is_long = s_norm == "long"
    hazards: List[Dict[str, Any]] = []
    prot_walls = bid_walls if is_long else ask_walls
    opp_walls = ask_walls if is_long else bid_walls
    exit_levels = macro_bids if is_long else macro_asks

    # 1. Stop sits just in front of a major structural shelf (sweep risk)
    if stop_px is not None and stop_px > 0.0:
        sweep_cands = [
            w
            for w in prot_walls
            if w["classification"] == "structural_shelf"
            and (
                (is_long and 0.0 < (stop_px - float(w["px"])) / stop_px <= 0.015)
                or (not is_long and 0.0 < (float(w["px"]) - stop_px) / stop_px <= 0.015)
            )
        ]
        if sweep_cands:
            w = max(sweep_cands, key=lambda x: float(x["usd"]))
            hazards.append({
                "code": "STOP_SWEEP_RISK",
                "severity": "warn",
                "price_ref": float(w["px"]),
                "title": "Stop sits in front of structural shelf (sweep risk)",
                "detail": (
                    f"Stop {_fmt_px(stop_px)} sits just ahead of a structural shelf at {_fmt_px(float(w['px']))} "
                    f"({_fmt_usd(float(w['usd']))}, n={w['n']} orders). Price often wicks into major shelves; "
                    "consider tucking stop slightly past the shelf or sizing smaller."
                ),
            })

        # 2. Concentrated / spoofable wall near entry-to-stop zone
        spoof_cands = [
            w
            for w in prot_walls
            if w.get("spoof_risk")
            and (
                (is_long and stop_px * 0.99 <= float(w["px"]) <= entry_px)
                or (not is_long and entry_px <= float(w["px"]) <= stop_px * 1.01)
            )
        ]
        if spoof_cands:
            w = max(spoof_cands, key=lambda x: float(x["usd"]))
            hazards.append({
                "code": "SPOOF_WALL_RELIANCE",
                "severity": "warn",
                "price_ref": float(w["px"]),
                "title": f"Concentrated / spoofable wall (n={w['n']})",
                "detail": (
                    f"Resting wall at {_fmt_px(float(w['px']))} ({_fmt_usd(float(w['usd']))}) is concentrated in "
                    f"only n={w['n']} order(s) (avg {_fmt_usd(float(w['avg_order_usd'] or w['usd']))}/order). "
                    "Do not blindly lean stops on a single whale order that can be pulled."
                ),
            })

        # 3. Thin liquidity air-pocket around stop price (elevated stop-market slippage risk)
        if exit_levels:
            far_px = exit_levels[-1][0]
            stop_covered = (is_long and stop_px >= far_px * 0.995) or (not is_long and stop_px <= far_px * 1.005)
            if stop_covered:
                band_lo = stop_px * 0.995
                band_hi = stop_px * 1.005
                stop_band_usd = sum(px * sz for px, sz, _ in exit_levels if band_lo <= px <= band_hi)
                # Compute median depth across comparable 1%-wide bins across the exit side
                # Group exit_levels into 1% bins from entry to far_px
                bins: Dict[int, float] = {}
                for px, sz, _ in exit_levels:
                    b_idx = int(abs(px - entry_px) / max(entry_px * 0.01, 1e-12))
                    bins[b_idx] = bins.get(b_idx, 0.0) + px * sz
                bin_vals = [v for v in bins.values() if v > 0.0]
                med_bin = float(median(bin_vals)) if len(bin_vals) >= 3 else 0.0
                ntl = float(notional_usd or 0.0)
                is_thin_vs_size = ntl > 0.0 and stop_band_usd < 3.0 * ntl
                is_thin_vs_book = med_bin > 0.0 and stop_band_usd < 0.25 * med_bin
                if is_thin_vs_size or is_thin_vs_book:
                    hazards.append({
                        "code": "STOP_AIR_POCKET",
                        "severity": "high" if (ntl > 0.0 and stop_band_usd < ntl) else "warn",
                        "price_ref": float(stop_px),
                        "title": "Thin liquidity air-pocket around stop",
                        "detail": (
                            f"Only {_fmt_usd(stop_band_usd)} rests within ±0.5% of stop {_fmt_px(stop_px)}"
                            + (f" (vs {_fmt_usd(ntl)} trade notional)." if ntl > 0.0 else ".")
                            + " Elevated stop-market slippage risk if triggered."
                        ),
                    })

        # Extra check: liquidation inside air-pocket or ahead of structural shelf
        if liq_px is not None and liq_px > 0.0:
            between_stop_liq = [
                w
                for w in prot_walls
                if w["classification"] == "concentrated_spoofable"
                and (
                    (is_long and liq_px <= float(w["px"]) <= stop_px)
                    or (not is_long and stop_px <= float(w["px"]) <= liq_px)
                )
            ]
            if between_stop_liq and not any(h["code"] == "SPOOF_WALL_RELIANCE" for h in hazards):
                w = max(between_stop_liq, key=lambda x: float(x["usd"]))
                hazards.append({
                    "code": "SPOOF_WALL_RELIANCE",
                    "severity": "warn",
                    "price_ref": float(w["px"]),
                    "title": f"Concentrated wall between stop and liq (n={w['n']})",
                    "detail": (
                        f"Wall at {_fmt_px(float(w['px']))} ({_fmt_usd(float(w['usd']))}, n={w['n']}) "
                        "may vanish during volatility — do not count on it to cushion liquidation."
                    ),
                })

    # 4. Target sits directly behind a major structural opposing wall (stall risk)
    if target_px is not None and target_px > 0.0:
        move_span = abs(target_px - entry_px)
        stall_cands = [
            w
            for w in opp_walls
            if w["classification"] in ("structural_shelf", "mixed_cluster")
            and (
                (is_long and entry_px + 0.25 * move_span <= float(w["px"]) <= target_px)
                or (not is_long and target_px <= float(w["px"]) <= entry_px - 0.25 * move_span)
            )
        ]
        if stall_cands:
            # Prefer nearest structural shelf blocking the target
            struct_first = [w for w in stall_cands if w["classification"] == "structural_shelf"]
            pool = struct_first if struct_first else stall_cands
            w = max(pool, key=lambda x: float(x["usd"]))
            n_txt = f", n={w['n']} orders" if w.get("n") else ""
            hazards.append({
                "code": "TARGET_WALL_STALL",
                "severity": "warn",
                "price_ref": float(w["px"]),
                "title": "Target sits behind opposing wall (stall risk)",
                "detail": (
                    f"Target {_fmt_px(target_px)} sits behind a resting {'structural shelf' if w['classification'] == 'structural_shelf' else 'wall'} "
                    f"at {_fmt_px(float(w['px']))} ({_fmt_usd(float(w['usd']))}{n_txt}). "
                    f"Consider taking profit slightly ahead of {_fmt_px(float(w['px']))}."
                ),
            })

    # 5. Exact Maker ALO Entry Suggestion relative to nearest structural shelf (never lean on spoofable walls)
    near_structural = [
        w
        for w in prot_walls
        if w["classification"] == "structural_shelf"
        and (
            (is_long and entry_px * 0.975 <= float(w["px"]) <= entry_px)
            or (not is_long and entry_px <= float(w["px"]) <= entry_px * 1.025)
        )
    ]
    maker_alo: Optional[Dict[str, Any]] = None
    if near_structural:
        # Closest structural shelf to entry
        shelf = min(near_structural, key=lambda w: abs(float(w["px"]) - entry_px))
        s_px = float(shelf["px"])
        raw_px = s_px * 1.0005 if is_long else s_px * 0.9995
        if is_long and best_bid is not None and best_bid > 0.0:
            alo_px = min(best_bid, raw_px)
        elif not is_long and best_ask is not None and best_ask > 0.0:
            alo_px = max(best_ask, raw_px)
        else:
            alo_px = raw_px
        maker_alo = {
            "suggested_px": float(alo_px),
            "anchor_shelf_px": s_px,
            "anchor_shelf_usd": float(shelf["usd"]),
            "anchor_shelf_n": shelf["n"],
            "basis": "structural_shelf",
            "note": (
                f"Post Maker ALO {'BUY' if is_long else 'SELL'} limit at {_fmt_px(alo_px)} — "
                f"just ahead of structural shelf at {_fmt_px(s_px)} ({_fmt_usd(float(shelf['usd']))}, n={shelf['n']})."
            ),
        }
    else:
        touch = best_bid if is_long else best_ask
        if touch is not None and touch > 0.0:
            maker_alo = {
                "suggested_px": float(touch),
                "anchor_shelf_px": None,
                "anchor_shelf_usd": None,
                "anchor_shelf_n": None,
                "basis": "top_of_book",
                "note": (
                    f"Post Maker ALO {'BUY' if is_long else 'SELL'} limit at top-of-book {_fmt_px(touch)} "
                    "(no structural shelf within 2.5% of entry)."
                ),
            }

    return hazards, maker_alo


def analyze_order_book(
    fine_book: Optional[L2BookSnapshot],
    macro_book: Optional[L2BookSnapshot] = None,
    *,
    side: Optional[str] = None,
    entry_px: Optional[float] = None,
    stop_px: Optional[float] = None,
    target_px: Optional[float] = None,
    liq_px: Optional[float] = None,
    notional_usd: Optional[float] = None,
    recent_snapshots: Sequence[Mapping[str, Any]] = (),
    asof_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Run full multi-band L2 depth, order-count (`n`) spoof detection, and wall/air-pocket analysis."""
    if fine_book is None and macro_book is None:
        return {
            "available": False,
            "reason": "Live L2 order book unavailable.",
            "bands": [],
            "bid_walls": [],
            "ask_walls": [],
            "hazards": [],
            "maker_alo_suggestion": None,
            "depth_profile": [],
        }

    primary_touch = fine_book if (fine_book is not None and fine_book.mid_px) else macro_book
    assert primary_touch is not None
    mid_px = primary_touch.mid_px
    if mid_px is None or mid_px <= 0.0:
        return {
            "available": False,
            "reason": "Order book is one-sided or empty.",
            "bands": [],
            "bid_walls": [],
            "ask_walls": [],
            "hazards": [],
            "maker_alo_suggestion": None,
            "depth_profile": [],
        }

    coin = primary_touch.coin
    stamp_ms = int(asof_ms if asof_ms is not None else (primary_touch.time_ms or 0))

    fine_bids, fine_b_cnt = _extract_levels(fine_book, "bid")
    fine_asks, fine_a_cnt = _extract_levels(fine_book, "ask")
    fine_has_n = fine_b_cnt or fine_a_cnt

    macro_bids, macro_b_cnt = _extract_levels(macro_book, "bid")
    macro_asks, macro_a_cnt = _extract_levels(macro_book, "ask")
    macro_has_n = macro_b_cnt or macro_a_cnt

    # True top-of-book spread comes only from the fine book (never an aggregated macro tick)
    spread_bps: Optional[float] = None
    best_bid = fine_book.best_bid if fine_book is not None else None
    best_ask = fine_book.best_ask if fine_book is not None else None
    if best_bid is not None and best_ask is not None and best_ask >= best_bid and mid_px > 0.0:
        spread_bps = (best_ask - best_bid) / mid_px * 10_000.0

    fine_span_bid = _side_span_frac(fine_bids, mid_px, "bid")
    fine_span_ask = _side_span_frac(fine_asks, mid_px, "ask")
    macro_span_bid = _side_span_frac(macro_bids, mid_px, "bid")
    macro_span_ask = _side_span_frac(macro_asks, mid_px, "ask")

    use_macro_for_walls = bool(
        macro_bids and macro_asks and (
            not (fine_bids and fine_asks)
            or max(macro_span_bid, macro_span_ask) > max(fine_span_bid, fine_span_ask) * 1.15
        )
    )
    wall_bids = macro_bids if use_macro_for_walls else fine_bids
    wall_asks = macro_asks if use_macro_for_walls else fine_asks
    wall_has_n = macro_has_n if use_macro_for_walls else fine_has_n

    # Multi-band USD depth & imbalance without double-counting
    bands: List[Dict[str, Any]] = []
    for label, b_frac in DEPTH_BANDS:
        fine_covers = bool(fine_bids and fine_asks) and min(fine_span_bid, fine_span_ask) >= 0.85 * b_frac
        if fine_covers or not (macro_bids and macro_asks):
            bands.append(
                _compute_band(
                    fine_bids, fine_asks, mid_px=mid_px, band_frac=b_frac,
                    label=label, has_counts=fine_has_n, source="fine",
                )
            )
        else:
            bands.append(
                _compute_band(
                    macro_bids, macro_asks, mid_px=mid_px, band_frac=b_frac,
                    label=label, has_counts=macro_has_n, source="macro",
                )
            )

    bid_walls = _detect_walls(wall_bids, side="bid", mid_px=mid_px, max_walls=5)
    ask_walls = _detect_walls(wall_asks, side="ask", mid_px=mid_px, max_walls=5)
    _annotate_wall_persistence(bid_walls, recent_snapshots, asof_ms=stamp_ms)
    _annotate_wall_persistence(ask_walls, recent_snapshots, asof_ms=stamp_ms)

    # Top-level concentration/spoof summary on near-spot walls (within ±3%)
    near_walls = [w for w in (*bid_walls, *ask_walls) if abs(float(w["dist_pct"])) <= 0.03]
    spoof_walls_count = sum(1 for w in near_walls if w.get("spoof_risk"))
    structural_walls_count = sum(1 for w in near_walls if w["classification"] == "structural_shelf")

    hazards, maker_alo = _trade_plan_hazards(
        side=side,
        entry_px=float(entry_px if entry_px is not None and entry_px > 0.0 else mid_px),
        stop_px=stop_px,
        target_px=target_px,
        liq_px=liq_px,
        notional_usd=notional_usd,
        bid_walls=bid_walls,
        ask_walls=ask_walls,
        macro_bids=wall_bids,
        macro_asks=wall_asks,
        best_bid=best_bid,
        best_ask=best_ask,
    )

    # Compact depth profile within ±10% of mid for SVG rail overlay
    depth_profile: List[Dict[str, Any]] = []
    for side_lbl, lvls in (("bid", wall_bids), ("ask", wall_asks)):
        for px, sz, n in lvls:
            dist = (px - mid_px) / mid_px
            if abs(dist) <= 0.105:
                usd = px * sz
                cls, avg_usd, spoof = classify_wall(usd, n)
                depth_profile.append({
                    "px": px,
                    "side": side_lbl,
                    "usd": usd,
                    "n": n,
                    "avg_order_usd": avg_usd,
                    "classification": cls,
                    "spoof_risk": spoof,
                    "dist_pct": dist,
                })
    depth_profile.sort(key=lambda r: float(r["px"]))

    return {
        "available": True,
        "coin": coin,
        "asof_ms": stamp_ms,
        "mid_px": float(mid_px),
        "best_bid": float(best_bid) if best_bid is not None else None,
        "best_ask": float(best_ask) if best_ask is not None else None,
        "spread_bps": spread_bps,
        "has_order_counts": bool(fine_has_n or macro_has_n),
        "wall_resolution": "macro" if use_macro_for_walls else "fine",
        "coverage_pct": {
            "bid": max(fine_span_bid, macro_span_bid),
            "ask": max(fine_span_ask, macro_span_ask),
        },
        "bands": bands,
        "bid_walls": bid_walls,
        "ask_walls": ask_walls,
        "summary": {
            "structural_walls_near": structural_walls_count,
            "spoofable_walls_near": spoof_walls_count,
            "hazard_count": len(hazards),
            "has_order_counts": wall_has_n,
        },
        "hazards": hazards,
        "maker_alo_suggestion": maker_alo,
        "depth_profile": depth_profile,
        "honest_note": (
            "Order-book depth and order counts (n) diagnose execution quality, sweep/stall walls, and spoof risk only. "
            "Book imbalance NEVER alters Monte Carlo, Empirical, or Deribit win probabilities."
        ),
    }


def l2_depth_snapshot_row(
    analysis: Mapping[str, Any], *, ts_ms: Optional[int] = None
) -> Optional[Dict[str, Any]]:
    """Build a compact row for `data/crypto_market.db::l2_depth_snapshots` from `analyze_order_book`."""
    if not analysis.get("available"):
        return None
    coin = str(analysis.get("coin") or "").strip()
    if not coin:
        return None
    stamp = int(ts_ms if ts_ms is not None else (analysis.get("asof_ms") or 0))
    by_pct = {round(float(b["band_pct"]), 4): b for b in (analysis.get("bands") or [])}
    b05 = by_pct.get(0.005, {})
    b20 = by_pct.get(0.02, {})
    b50 = by_pct.get(0.05, {})

    top_walls = [
        {
            "side": w["side"],
            "px": w["px"],
            "usd": round(float(w["usd"]), 2),
            "n": w["n"],
            "classification": w["classification"],
        }
        for w in (*(analysis.get("bid_walls") or [])[:3], *(analysis.get("ask_walls") or [])[:3])
    ]
    return {
        "coin": coin,
        "ts_ms": stamp,
        "mid_px": analysis.get("mid_px"),
        "spread_bps": analysis.get("spread_bps"),
        "bid_05_usd": b05.get("bid_usd"),
        "ask_05_usd": b05.get("ask_usd"),
        "imb_05": b05.get("imbalance"),
        "n_bid_05": b05.get("bid_orders_n"),
        "n_ask_05": b05.get("ask_orders_n"),
        "bid_20_usd": b20.get("bid_usd"),
        "ask_20_usd": b20.get("ask_usd"),
        "imb_20": b20.get("imbalance"),
        "n_bid_20": b20.get("bid_orders_n"),
        "n_ask_20": b20.get("ask_orders_n"),
        "bid_50_usd": b50.get("bid_usd"),
        "ask_50_usd": b50.get("ask_usd"),
        "imb_50": b50.get("imbalance"),
        "n_bid_50": b50.get("bid_orders_n"),
        "n_ask_50": b50.get("ask_orders_n"),
        "top_walls": top_walls,
    }


__all__ = [
    "CONCENTRATED_MAX_ORDERS",
    "DEPTH_BANDS",
    "STRUCTURAL_MIN_ORDERS",
    "analyze_order_book",
    "choose_macro_sig_figs",
    "classify_wall",
    "l2_depth_snapshot_row",
]
