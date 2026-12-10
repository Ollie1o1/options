"""The Levels screen: key highs and lows, Hyperliquid's liquidation clusters, book walls and the pullback plan.

Everything is drawn on one price ladder next to the registered Odds model's chance of each price being touched within
a week. Nothing here forecasts direction or changes a lean, a size or a ranking: the levels come from `levels.py`
(tested in docs/PREREG_CRYPTO_LEVELS_20261208.md), the clusters from `liq_map.py` (a forward study, unread until
2027-06-01), and the touch chances from `odds_model.py` (checked for BTC and ETH at 7 days).

Pure: the caller supplies bars, the live price, the model's paths, the map and the walls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.crypto_desk import levels as lv
from src.crypto_desk import odds_model as om
from src.crypto_desk import report_cards as rc

HORIZON = 7
SHOW_ATR = lv.DRAW_MAX_ATR
UNPROVEN_RISK_PCT = 0.5
LEDGER_ID = "crypto-levels"
RESULT_DOC = "docs/RESULT_CRYPTO_LEVELS_20261208.md"
FORWARD_DOC = "docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md"

# The registered readings (docs/RESULT_CRYPTO_LEVELS_20261208.md). They decide wording and the pullback plan's tier.
EVIDENCE: Dict[str, Any] = {
    "h1": "NO DIFFERENCE", "h1_mean": 0.0017,
    "h1b": "NO DIFFERENCE", "h1b_mean": -0.019,
    "h2": {"long": "LEAD", "short": "FAILED"},
}


class ScreenError(ValueError):
    """Not enough history to place levels."""


def _pct(x: float, d: int = 1) -> str:
    return f"{x * 100:.{d}f}%"


def _spct(x: float, d: int = 1) -> str:
    return f"{x * 100:+.{d}f}%"


def _money(x: float) -> str:
    ax = abs(x)
    if ax >= 1e9:
        return f"${x / 1e9:,.2f}B"
    if ax >= 1e6:
        return f"${x / 1e6:,.1f}M"
    if ax >= 1e4:
        return f"${x / 1e3:,.0f}k"
    return f"${x:,.0f}"


def _px(x: float) -> str:
    if x >= 1000:
        return f"${x:,.0f}"
    if x >= 1:
        return f"${x:,.2f}"
    return f"${x:.4g}"


def _labels(tags: Sequence[str]) -> str:
    order = ["equal_highs", "equal_lows", "pmh", "pml", "pwh", "pwl", "pdh", "pdl", "swing_high", "swing_low"]
    names = [lv.KIND_TEXT[t] for t in order if t in tags]
    return " + ".join(names) or "level"


_GRADE_ORDER = {"VALIDATED": 0, "LEAD": 0, "NO DIFFERENCE": 1, "FAILED": 2}


def sweep_tier() -> str:
    """The 15m sweep-and-reclaim rule's measured grade (FAILED, docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md)."""
    return str(rc.lookup("setup:sweep_reclaim")["grade"])


def grade_rank(grade: Optional[str]) -> int:
    """Measured edges first, then measured no-difference, then failed, then untested."""
    return _GRADE_ORDER.get(str(grade), 3)


def line_card_key(tags: Sequence[str]) -> str:
    """The report card for a daily zone: previous day / week tags have intraday cards; the rest the daily study."""
    keys = []
    if any(t in ("pdh", "pdl") for t in tags):
        keys.append("line:day_hl")
    if any(t in ("pwh", "pwl") for t in tags):
        keys.append("line:week_hl")
    keys.append("line:daily_key")
    return min(keys, key=lambda k: (grade_rank(rc.lookup(k)["grade"]), keys.index(k)))


def _touch(paths: Optional[om.Paths], px: float, price: float) -> Optional[float]:
    if paths is None or not (px > 0 and price > 0):
        return None
    return om.prob_touch(paths, math.log(px / price), days=HORIZON)


def _lean(bars: lv.Bars, asof_day: int) -> Tuple[Optional[str], Optional[float], Optional[float]]:
    """The coin call's lean on the last 100 completed days, which must all be present."""
    from src.crypto_desk.coin_call import lean

    need = np.arange(asof_day - 100, asof_day)
    if len(bars) < 100 or not np.array_equal(bars.day[-100:], need):
        return None, None, None
    got = lean(bars.close[-100:])
    return got.side, got.ret28, got.vs_sma100


def h1_sentence() -> str:
    r, m = EVIDENCE["h1"], EVIDENCE.get("h1_mean")
    if r == "DRAW" and m is not None:
        return (f"In the 2023-24 check, unswept highs and lows were touched {m * 100:.0f} points more often than "
                "volatility alone says.")
    if r == "REPEL" and m is not None:
        return (f"In the 2023-24 check, unswept highs and lows were touched {abs(m) * 100:.0f} points less often than "
                "volatility alone says.")
    if r == "PENDING":
        return "Whether key highs and lows draw price is being checked (2023-24 data)."
    return ("In the 2023-24 check, unswept highs and lows were not touched more often than volatility alone says: "
            "read them as where stops sit, not where price must go.")


def h1b_sentence() -> str:
    r = EVIDENCE["h1b"]
    if r == "HOLDS":
        return "When touched, they turned price back more often than other prices (2023-24 check)."
    if r == "BREAKS":
        return "When touched, they gave way more often than other prices (2023-24 check)."
    if r == "PENDING":
        return ""
    return "When touched, they did not turn price back more often than other prices did (2023-24 check)."


def tier(side: str) -> str:
    return str(EVIDENCE["h2"].get(side, "PENDING"))


def tier_text(side: str) -> str:
    t = tier(side)
    if t == "LEAD":
        return (f"The {side} pullback rule passed its 2023-24 check narrowly (lead, not proven), almost all of it in the "
                "late-2023 rally and with stops about 21% wide; a flat or falling market may give nothing.")
    if t == "SPECULATIVE":
        return f"The {side} pullback rule earned in 2023-24 but not clearly enough to separate it from luck."
    if t in ("FAILED", "INSUFFICIENT"):
        return f"The {side} pullback rule failed its 2023-24 check, so this plan has no tested edge."
    return f"The {side} pullback rule is being checked; treat the plan as untested."


def pullback_plan(leg: lv.Leg, *, price: float, paths: Optional[om.Paths], seed: int, equity_usd: float,
                  risk_pct: float, max_leverage: int, leverage_cap: Optional[float],
                  margin_table: Any = None) -> Dict[str, Any]:
    """The registered pullback order as a plan: entry, stop, target, odds if filled now, size and safe leverage."""
    from src.crypto_desk.pricing import isolated_liquidation_price, max_safe_leverage

    state = lv.pullback_state(leg, price=price)
    entry = price if state == "in_zone" else leg.entry
    up = leg.side == "long"
    stop_frac = abs(entry - leg.stop) / entry
    reward = abs(leg.target - entry)
    r_mult = reward / abs(entry - leg.stop) if entry != leg.stop else None
    risk = float(risk_pct) if tier(leg.side) == "LEAD" else min(float(risk_pct), UNPROVEN_RISK_PCT)
    notional = equity_usd * risk / 100.0 / stop_frac if stop_frac > 0 else 0.0
    need_lev = notional / equity_usd if equity_usd > 0 else None
    safe = None
    liq_px = None
    try:
        safe = max_safe_leverage(stop_frac, leg.side, liq_buffer=3.0, notional_usd=max(notional, 1.0),
                                 margin_table=margin_table, max_leverage=int(max_leverage),
                                 user_leverage_cap=leverage_cap)
        if safe and safe >= 1.0:
            liq_px = isolated_liquidation_price(entry, leg.side, safe, notional_usd=max(notional, 1.0),
                                                margin_table=margin_table, max_leverage=int(max_leverage)).liq_px
    except (ValueError, ZeroDivisionError):
        safe = None
    first: Dict[str, Optional[float]] = {"target": None, "stop": None, "neither": None}
    if paths is not None and entry > 0:
        if up:
            p_up, p_dn, p_no = om.first_touch(paths, math.log(leg.target / entry), math.log(leg.stop / entry),
                                              seed=seed, days=HORIZON)
            first = {"target": p_up, "stop": p_dn, "neither": p_no}
        else:
            p_up, p_dn, p_no = om.first_touch(paths, math.log(leg.stop / entry), math.log(leg.target / entry),
                                              seed=seed, days=HORIZON)
            first = {"target": p_dn, "stop": p_up, "neither": p_no}
    return {
        "side": leg.side, "state": state, "retrace": lv.retrace_fraction(leg, price=price),
        "origin": leg.origin, "extreme": leg.extreme, "height_atr": leg.height_atr,
        "entry": entry, "limit": leg.entry, "stop": leg.stop, "target": leg.target,
        "stop_frac": stop_frac, "target_frac": reward / entry, "r_multiple": r_mult,
        "fair_win_rate": 1.0 / (1.0 + r_mult) if r_mult else None,
        "p_target_first": first["target"], "p_stop_first": first["stop"], "p_neither": first["neither"],
        "risk_pct": risk, "risk_capped": risk < float(risk_pct), "notional_usd": notional,
        "account_leverage": need_lev, "max_safe_leverage": safe, "liq_px_at_max": liq_px,
        "sizable": bool(safe and need_lev is not None and need_lev <= safe),
        "tier": tier(leg.side), "tier_text": tier_text(leg.side),
    }


STATE_TEXT = {
    "extended": "price is past the leg's extreme, so the leg is still forming",
    "waiting": "waiting for a pullback to it",
    "in_zone": "price is in the pullback zone now",
    "broken": "price has broken the leg's start, so the leg has failed",
}


def build_screen(
    coin: str, bars: lv.Bars, *, price: float, now_ms: int, live_high: Optional[float] = None,
    live_low: Optional[float] = None, paths: Optional[om.Paths] = None, odds_evidence: Optional[Mapping[str, Any]] = None,
    liq: Optional[Mapping[str, Any]] = None, walls: Sequence[Mapping[str, Any]] = (), equity_usd: float = 10_000.0,
    risk_pct: float = 1.0, max_leverage: int = 20, leverage_cap: Optional[float] = None,
    margin_table: Any = None, candles_1h: Optional[Any] = None, candles_15m: Optional[Any] = None,
    oi_snapshots: Optional[Any] = None, deribit_chain: Optional[Any] = None,
    funding_df: Optional[Any] = None, predicted_fundings: Optional[Mapping[str, Any]] = None,
    spot_px: Optional[float] = None, oracle_px: Optional[float] = None, funding_hourly: Optional[float] = None,
) -> Dict[str, Any]:
    """The whole screen as data plus plain sentences. `liq` is {"status": ..., "map": build_map(...) or None, ...}."""
    from src.crypto_desk import deribit_gex as dg
    from src.crypto_desk import intraday_levels as il
    from src.crypto_desk import intraday_odds as io
    from src.crypto_desk import micro_flow as mf
    from src.crypto_desk import sweeps as sw
    from src.crypto_desk.db import canonical_coin_key

    coin = canonical_coin_key(coin) or str(coin).strip().upper()
    if not (math.isfinite(price) and price > 0):
        raise ScreenError("No usable price.")
    asof_day = int(now_ms) // lv.DAY_MS
    b = bars.upto(asof_day)
    a = lv.atr(b)
    if a is None or len(b) < 30:
        raise ScreenError(f"{coin} needs at least 30 completed days to place levels.")
    hi = max(price, live_high) if live_high is not None else price
    lo = min(price, live_low) if live_low is not None else price
    zs = [z for z in lv.zones(lv.find_levels(b, asof_day=asof_day, live_high=hi, live_low=lo), price=price, atr=a)
          if z.dist_atr <= SHOW_ATR]
    levels = [{
        "price": z.price, "above": z.above, "tags": list(z.tags), "label": _labels(z.tags), "members": z.members,
        "dist_atr": z.dist_atr, "dist_frac": (z.price - price) / price, "draw": z.dist_atr >= lv.DRAW_MIN_ATR,
        "p_touch": _touch(paths, z.price, price),
        "card_key": line_card_key(z.tags),
    } for z in zs]
    for x in levels:
        card = rc.lookup(str(x["card_key"]))
        x["grade"], x["finding"] = card["grade"], card["finding"]

    intraday_levels_out: List[Dict[str, Any]] = []
    if candles_15m is not None and len(candles_15m) > 0:
        for ln in il.intraday_lines(candles_15m, asof_ms=now_ms, daily_atr=a):
            if ln.kind not in ("equal_1h", "round"):
                continue
            dist_atr = abs(ln.px - price) / a
            if dist_atr > SHOW_ATR:
                continue
            ck = f"line:{ln.kind}"
            card = rc.lookup(ck)
            intraday_levels_out.append({
                "price": ln.px, "above": ln.px > price, "kind": ln.kind, "label": ln.label,
                "dist_atr": dist_atr, "dist_frac": (ln.px - price) / price, "draw": True,
                "p_touch": _touch(paths, ln.px, price), "card_key": ck,
                "grade": card["grade"], "finding": card["finding"],
            })

    side, ret28, vs_sma = _lean(b, asof_day)
    seed = om.seed_for(coin, asof_day * lv.DAY_MS) + 7
    leg = lv.find_leg(b, side, atr_=a, asof_day=asof_day) if side else None
    plan = pullback_plan(leg, price=price, paths=paths, seed=seed, equity_usd=equity_usd, risk_pct=risk_pct,
                         max_leverage=max_leverage, leverage_cap=leverage_cap,
                         margin_table=margin_table) if leg else None

    liq_out: Dict[str, Any] = dict(liq or {"status": "off"})
    m = liq_out.get("map")
    clusters_out: List[Dict[str, Any]] = []
    if isinstance(m, Mapping):
        mm = dict(m)
        clusters_out = [dict(c, p_touch=_touch(paths, float(c["px"]), price)) for c in m.get("clusters") or []]
        mm["clusters"] = clusters_out
        liq_out["map"] = mm
    pos_raw = liq_out.get("positioning")
    positioning: Optional[Dict[str, Any]] = None
    if isinstance(pos_raw, Mapping):
        pp = dict(pos_raw)
        pp["pain_zones"] = [dict(z, p_touch=_touch(paths, float(z["px"]), price))
                            for z in pos_raw.get("pain_zones") or []]
        positioning = pp
        liq_out["positioning"] = pp

    wall_rows = []
    for w in walls:
        px = float(w.get("px") or 0.0)
        if px > 0 and abs(px - price) / a <= SHOW_ATR:
            wall_rows.append({"px": px, "side": str(w.get("side") or ""), "usd": float(w.get("usd") or 0.0),
                              "classification": str(w.get("classification") or ""),
                              "dist_frac": (px - price) / price, "p_touch": _touch(paths, px, price)})

    intraday: Optional[Dict[str, Any]] = None
    io_paths: Optional[io.IntradayPaths] = None
    if candles_1h is not None:
        io_res = io.build_intraday_odds(
            coin, candles_1h, price=price, now_ms=now_ms, max_leverage=max_leverage, margin_table=margin_table,
        )
        if io_res is not None:
            io_paths = io_res.pop("_paths", None)
            intraday = io_res

    sweep_rows: List[Dict[str, Any]] = []
    if candles_15m is not None or candles_1h is not None:
        refs = sw.reference_levels(b, asof_day=asof_day, daily_atr=a, clusters=clusters_out)
        for interval, cdf in (("15m", candles_15m), ("1h", candles_1h)):
            if cdf is not None:
                sweep_rows += sw.detect_sweeps(
                    coin, cdf, refs, interval=interval, price=price, now_ms=now_ms, daily_atr=a,
                    clusters=clusters_out, oi_df=oi_snapshots, walls=wall_rows, lean_side=side,
                    equity_usd=equity_usd, risk_pct=risk_pct, max_leverage=max_leverage,
                    leverage_cap=leverage_cap, margin_table=margin_table,
                )
        sweep_rows.sort(key=lambda x: (-x["score"], x["age_bars"]))
        if io_paths is not None and sweep_rows:
            sweep_rows = io.attach_sweep_stop_odds(sweep_rows, io_paths, price)

    gex = dg.analyze_gex(deribit_chain, coin=coin, spot_px=price, now_ms=now_ms, atr=a) if deribit_chain is not None else None
    micro: Optional[Dict[str, Any]] = None
    if funding_hourly is not None:
        micro = mf.analyze_micro_flow(
            coin, mark_px=price, oracle_px=oracle_px, funding_hourly=funding_hourly, now_ms=now_ms,
            funding_df=funding_df, predicted_fundings=predicted_fundings, spot_px=spot_px,
            candles_1h=candles_1h, oi_df=oi_snapshots, walls=wall_rows,
        )

    out: Dict[str, Any] = {
        "coin": coin, "price": price, "asof_ms": int(now_ms), "atr": a, "atr_frac": a / price,
        "horizon_days": HORIZON, "levels": levels, "intraday_levels": intraday_levels_out,
        "lean": {"side": side, "ret28": ret28, "vs_sma100": vs_sma},
        "plan": plan, "liq": liq_out, "positioning": positioning, "sweeps": sweep_rows,
        "gex": gex, "intraday_odds": intraday, "micro_flow": micro, "walls": wall_rows,
        "odds": dict(odds_evidence) if odds_evidence else {"label": "unavailable"},
        "cards": {name: {k: rc.lookup(key).get(k) for k in ("grade", "label", "sentence", "study")}
                  for name, key in (("sweep_reclaim", "setup:sweep_reclaim"), ("cascade", "setup:cascade"),
                                    ("session_odds", "session_odds"), ("est_liq", "line:est_liq"),
                                    ("hl_liq", "line:hl_liq"))}
        | {"all": [{"key": k, **{f: rc.lookup(k).get(f) for f in ("grade", "finding", "label", "sentence")}}
                   for k in rc.CARDS if k != "session_odds"]},
        "evidence": {"h1": EVIDENCE["h1"], "h1b": EVIDENCE["h1b"], "h2": dict(EVIDENCE["h2"]),
                     "h1_text": h1_sentence(), "h1b_text": h1b_sentence(), "result_doc": RESULT_DOC,
                     "forward_doc": FORWARD_DOC},
    }
    out["lines"] = plain_lines(out)
    return out


def _nearest(levels: Sequence[Mapping[str, Any]], above: bool) -> Optional[Mapping[str, Any]]:
    side = [x for x in levels if x["above"] == above and x["draw"]]
    return min(side, key=lambda x: x["dist_atr"]) if side else None


def _odds_clause(p: Optional[float]) -> str:
    return f"; touched within a week in {_pct(p, 0)} of the model's paths" if p is not None else ""


def _short_odds(p: Optional[float]) -> str:
    return f", {_pct(p, 0)} this week" if p is not None else ""


def _times(x: Optional[float]) -> str:
    v = float(x or 0.0)
    return f"{v:.2f}x" if v < 0.1 else f"{v:.1f}x"


def plain_lines(o: Mapping[str, Any]) -> List[str]:
    """What the screen means, in sentences, built only from the payload."""
    coin, price, a = o["coin"], float(o["price"]), float(o["atr"])
    lines = [f"{coin} {_px(price)}. A typical day's range (ATR) is {_px(a)}, {_pct(a / price)} of the price."]
    for above, word in ((True, "above"), (False, "below")):
        z = _nearest(o["levels"], above)
        if z:
            lines.append(f"Nearest key {'high' if above else 'low'} {word}: {z['label']} at {_px(z['price'])} "
                         f"({_spct(z['dist_frac'])}, {z['dist_atr']:.1f} ATR){_odds_clause(z['p_touch'])}.")
        else:
            lines.append(f"No unswept key {'high' if above else 'low'} within 6 ATR {word}.")
    liq = o["liq"]
    m = liq.get("map") if isinstance(liq, Mapping) else None
    if isinstance(m, Mapping):
        cov = m.get("coverage")
        head = (f"Hyperliquid liquidations (the sampled accounts hold {_pct(cov, 0)} of its open interest)"
                if cov is not None else "Hyperliquid liquidations")
        parts = []
        for side, word, where in (("short", "shorts", "above"), ("long", "longs", "below")):
            cs = [c for c in m.get("clusters") or [] if c["side"] == side]
            if cs:
                near = min(cs, key=lambda c: abs(c["dist_frac"]))
                big = max(cs, key=lambda c: c["value_usd"])
                text = (f"nearest {where}, {_money(near['value_usd'])} of {word} near {_px(near['px'])} "
                        f"({_spct(near['dist_frac'])}{_short_odds(near.get('p_touch'))})")
                if big is not near:
                    text += (f", the largest {_money(big['value_usd'])} near {_px(big['px'])} "
                             f"({_spct(big['dist_frac'])}{_short_odds(big.get('p_touch'))})")
                parts.append(text)
        if parts:
            lines.append(head + ": " + "; ".join(parts) + ".")
        else:
            floor = m.get("cluster_floor_usd")
            lines.append(head + f": no cluster of at least {_money(floor or 0)} within 6 ATR.")
        lines.append("Only Hyperliquid positions are visible; Binance and Bybit liquidations are not.")
    elif liq.get("status") == "reading":
        done, total = (liq.get("progress") or [0, 0])[:2]
        lines.append(f"Reading Hyperliquid accounts for the liquidation map ({done} of {total}).")
    walls = sorted(o.get("walls") or [], key=lambda w: -w["usd"])
    if walls:
        w = walls[0]
        kind = {"structural_shelf": "many orders", "concentrated_spoofable": "one to three orders, easy to pull",
                "mixed_cluster": "a few orders"}.get(w["classification"], "orders")
        lines.append(f"Largest resting {'bid' if w['side'] == 'bid' else 'ask'} wall in reach: {_money(w['usd'])} at "
                     f"{_px(w['px'])} ({_spct(w['dist_frac'])}, {kind}).")
    lean = o["lean"]
    plan = o.get("plan")
    if lean["side"] is None:
        lines.append("No lean: the 28-day return and the 100-day average disagree, so there is no pullback plan.")
    elif plan is None:
        lines.append(f"Lean {lean['side']}, but there is no fresh leg of at least 3 ATR in the last 10 days to "
                     "pull back into.")
    else:
        leg_word = "up-leg" if plan["side"] == "long" else "down-leg"
        lines.append(f"Lean {plan['side']} (28-day return {_spct(lean['ret28'] or 0.0)}). The latest {leg_word} ran "
                     f"{_px(plan['origin'])} to {_px(plan['extreme'])} ({plan['height_atr']:.1f} ATR); its midpoint "
                     f"{_px(plan['limit'])} — {STATE_TEXT[plan['state']]}.")
        if plan["state"] in ("waiting", "in_zone"):
            odds = ""
            if plan["p_target_first"] is not None:
                lead = ("At today's volatility if filled at entry, within the 7-day hold"
                        if plan["state"] == "waiting" else "Within the 7-day hold")
                odds = (f" {lead} the target comes first in {_pct(plan['p_target_first'], 0)} of the "
                        f"model's paths, the stop in {_pct(plan['p_stop_first'], 0)}, neither in "
                        f"{_pct(plan['p_neither'] or 0, 0)} (then it exits at the 7th day's close); between stop and "
                        f"target alone, breaking even needs {_pct(plan['fair_win_rate'] or 0, 0)}.")
            lines.append(f"Plan {'now' if plan['state'] == 'in_zone' else 'if filled'} at {_px(plan['entry'])}: stop "
                         f"{_px(plan['stop'])} ({_pct(plan['stop_frac'])} away), target {_px(plan['target'])} "
                         f"({(plan['r_multiple'] or 0):.1f}R).{odds}")
            size = (f"At {plan['risk_pct']:.2g}% risk the position is {_money(plan['notional_usd'])} "
                    f"({_times(plan['account_leverage'])} your bankroll)")
            if plan["max_safe_leverage"]:
                size += (f"; leverage up to {plan['max_safe_leverage']:.1f}x keeps liquidation 3 stop-distances away"
                         + ("." if plan["sizable"] else ", which is not enough for this size: risk less."))
            else:
                size += "; no leverage keeps liquidation 3 stop-distances away from this stop."
            if plan["risk_capped"]:
                size += f" Risk is capped at {UNPROVEN_RISK_PCT}% because the rule has no tested edge."
            lines.append(size)
        lines.append(plan["tier_text"])
    pos = o.get("positioning")
    if isinstance(pos, Mapping):
        cohorts = pos.get("cohorts") or {}
        whale = cohorts.get("whale") or {}
        active = cohorts.get("active") or {}
        div_label = {
            "whales_long_active_short": "Whales lean long while high-volume accounts lean short",
            "whales_short_active_long": "Whales lean short while high-volume accounts lean long",
            "aligned_long": "Both whales and high-volume accounts lean long",
            "aligned_short": "Both whales and high-volume accounts lean short",
        }.get(str(pos.get("divergence") or ""))
        if div_label:
            w_net, a_net = float(whale.get("net_usd") or 0.0), float(active.get("net_usd") or 0.0)
            lines.append(
                f"Hyperliquid cohorts (unchecked): {div_label} "
                f"(whales net {'long' if w_net >= 0 else 'short'} {_money(abs(w_net))}, "
                f"active net {'long' if a_net >= 0 else 'short'} {_money(abs(a_net))})."
            )
        hlp = pos.get("hlp")
        if isinstance(hlp, Mapping) and hlp.get("side") in ("long", "short"):
            lines.append(
                f"HLP protocol vault holds net {hlp['side']} {_money(abs(float(hlp['net_usd'])))} in {coin}"
                + (f" ({_pct(hlp['oi_share'], 1)} of HL OI)" if hlp.get("oi_share") is not None else "") + "."
            )
    sweeps = o.get("sweeps") or []
    if sweeps:
        s0 = sweeps[0]
        safe_txt = f", safe leverage up to {s0['max_safe_leverage']:.1f}x" if s0.get("max_safe_leverage") else ""
        lines.append(
            f"Intraday sweep & reclaim ({s0['interval']}, {s0.get('tier') or sweep_tier()}): {s0['side']} reclaim of {s0['level_label']} "
            f"at {_px(s0['level_px'])} after wick to {_px(s0['sweep_extreme'])}; tight stop {_px(s0['stop'])} "
            f"({_pct(s0['stop_frac'])} away), target {_px(s0['target'])} ({s0['r_multiple']:.1f}R){safe_txt}."
        )
    gex = o.get("gex")
    if isinstance(gex, Mapping) and gex.get("lines"):
        lines.append(str(gex["lines"][0]))
    io_odds = o.get("intraday_odds")
    if isinstance(io_odds, Mapping) and io_odds.get("lines"):
        lines.append(str(io_odds["lines"][0]))
    micro = o.get("micro_flow")
    if isinstance(micro, Mapping) and micro.get("flags"):
        lines.append("Intraday flow flag (unchecked): " + "; ".join(f["text"] for f in micro["flags"][:2]) + ".")
    ev = o["evidence"]
    lines.append(ev["h1_text"] + (" " + ev["h1b_text"] if ev["h1b_text"] else ""))
    lines.append("Direction is never forecast here, and the liquidation clusters are unchecked until 2027-06-01. "
                 "Paper only.")
    return lines


def snapshot_payload(screen: Mapping[str, Any], paths: Optional[om.Paths]) -> Optional[Dict[str, Any]]:
    """The forward study's row (docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md); None until the map is ready."""
    liq = screen.get("liq") or {}
    m = liq.get("map") if isinstance(liq, Mapping) else None
    if not isinstance(m, Mapping):
        return None
    price, a = float(screen["price"]), float(screen["atr"])
    zs = [lv.Zone(x["price"], x["above"], tuple(x["tags"]), x["members"], x["dist_atr"], abs(x["dist_frac"]))
          for x in screen["levels"]]
    controls = lv.control_grid(price=price, atr=a, zones_=zs)
    return {
        "coin": screen["coin"], "ts_ms": screen["asof_ms"], "price": price, "atr": a,
        "oi_usd": m.get("oi_usd"), "coverage": m.get("coverage"), "accounts": liq.get("accounts"),
        "accounts_read": liq.get("accounts_read"), "sweep_ms": liq.get("sweep_ms"),
        "clusters": [{"px": c["px"], "side": c["side"], "value_usd": c["value_usd"], "p": c.get("p_touch")}
                     for c in m.get("clusters") or []],
        "draws": [{"px": x["price"], "tags": x["tags"], "p": x["p_touch"]} for x in screen["levels"] if x["draw"]],
        "controls": [{"px": px, "p": _touch(paths, px, price)} for px in controls],
        "walls": [{"px": w["px"], "side": w["side"], "usd": w["usd"], "classification": w["classification"],
                   "p": w["p_touch"]} for w in screen.get("walls") or []],
        "plan": ({k: plan[k] for k in ("side", "state", "limit", "stop", "target", "p_target_first", "p_stop_first")}
                 if isinstance(plan := screen.get("plan"), Mapping) else None),
    }


__all__ = ["EVIDENCE", "ScreenError", "build_screen", "plain_lines", "pullback_plan", "snapshot_payload"]
