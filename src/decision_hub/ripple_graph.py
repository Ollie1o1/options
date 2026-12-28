"""Second-Order Supply-Chain & Cross-Asset Ripple Graph (`src/decision_hub/ripple_graph.py`).

When a political, macro, or sector headline hits, the 1st-order asset often gaps immediately and
its option IV spikes past 1.35x GARCH. This module maps each theme/anchor to 1st- and 2nd-order
cross-asset proxies and ranks them by `(cheapest IV/RV20 × non-inverted term structure × trend
alignment × institutional flow)` so you see the **cheapest unpriced expression** of the thesis.

100% offline-safe against local databases. Evidence label: CONTEXT / UNCHECKED.
"""
from __future__ import annotations

import math
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.paths import repo_path

# Each node: (symbol, asset_class, tier, relation_when_theme_intensifies, rationale)
# relation: "tailwind" means bullish when the risk/event intensifies; "headwind" means bearish.
RippleNode = Tuple[str, str, str, str, str]

RIPPLE_GRAPH: Dict[str, Tuple[RippleNode, ...]] = {
    "trade_tariffs": (
        ("FXI", "equity", "1st_order", "headwind", "Direct China large-cap tariff exposure"),
        ("EEM", "equity", "1st_order", "headwind", "Broad emerging-market trade sensitivity"),
        ("SMH", "equity", "1st_order", "headwind", "Semiconductor export-control & supply-chain exposure"),
        ("XLI", "equity", "2nd_order", "headwind", "US multinational industrial input-cost & retaliation lag"),
        ("AAPL", "equity", "2nd_order", "headwind", "China manufacturing & consumer revenue exposure"),
        ("GLD", "equity", "2nd_order", "tailwind", "Trade-war safe-haven & sovereign reserve hedge"),
        ("XLP", "equity", "2nd_order", "tailwind", "Domestic defensive staples shelter during tariff shocks"),
        ("IWM", "equity", "2nd_order", "tailwind", "Domestic US small-cap tariff insulation vs multinationals"),
    ),
    "fed_rates": (
        ("TLT", "equity", "1st_order", "tailwind", "Direct long-duration Treasury sensitivity to rate cuts"),
        ("QQQ", "equity", "1st_order", "tailwind", "Long-duration growth multiples expand on falling yields"),
        ("XLU", "equity", "2nd_order", "tailwind", "Bond-proxy utilities re-rate with lower yields"),
        ("IWM", "equity", "2nd_order", "tailwind", "Floating-rate small-cap refinancing relief"),
        ("GLD", "equity", "2nd_order", "tailwind", "Lower real yields reduce gold carry cost"),
        ("XLF", "equity", "2nd_order", "headwind", "Net interest margins compress on rapid rate cuts"),
        ("BTC", "crypto", "2nd_order", "tailwind", "Global liquidity expansion & lower real rates"),
        ("IBIT", "equity", "2nd_order", "tailwind", "Spot Bitcoin ETF, a proxy for dovish liquidity; not covered by the trend test"),
    ),
    "inflation": (
        ("TLT", "equity", "1st_order", "headwind", "Hot inflation directly sells off long-end Treasuries"),
        ("XLE", "equity", "1st_order", "tailwind", "Commodity/energy producers pass through price pressure"),
        ("GLD", "equity", "2nd_order", "tailwind", "Hard-asset inflation hedge"),
        ("XLP", "equity", "2nd_order", "tailwind", "Pricing-power staples outperform margin-squeezed cyclicals"),
        ("QQQ", "equity", "2nd_order", "headwind", "Higher discount rates pressure long-duration tech"),
        ("XLU", "equity", "2nd_order", "headwind", "Yield-sensitive utilities lag rising rates"),
    ),
    "crypto_policy": (
        ("BTC", "crypto", "1st_order", "tailwind", "Flagship regulated institutional crypto benchmark"),
        ("ETH", "crypto", "1st_order", "tailwind", "Smart-contract & staking ETF regulatory beneficiary"),
        ("SOL", "crypto", "1st_order", "tailwind", "High-beta alt-L1 ETF & regulatory catalyst"),
        ("IBIT", "equity", "2nd_order", "tailwind", "Spot Bitcoin ETF without perp funding; not covered by the trend test"),
        ("COIN", "equity", "2nd_order", "tailwind", "Regulated US exchange & ETF custodian revenue leverage"),
        ("MSTR", "equity", "2nd_order", "tailwind", "High-beta corporate BTC treasury equity proxy"),
    ),
    "geopolitics": (
        ("GLD", "equity", "1st_order", "tailwind", "Primary geopolitical crisis safe haven"),
        ("XLE", "equity", "1st_order", "tailwind", "Supply-corridor & energy disruption premium"),
        ("XLP", "equity", "2nd_order", "tailwind", "Low-beta defensive equity rotation"),
        ("EEM", "equity", "2nd_order", "headwind", "Capital flight from emerging markets in geopolitical stress"),
        ("TLT", "equity", "2nd_order", "tailwind", "Flight-to-safety Treasury bid (unless oil spikes inflation)"),
    ),
    "energy": (
        ("XLE", "equity", "1st_order", "tailwind", "Broad US energy sector benchmark"),
        ("XOM", "equity", "2nd_order", "tailwind", "Integrated oil major with tight liquid option chains"),
        ("CVX", "equity", "2nd_order", "tailwind", "Integrated upstream cash-flow sensitivity"),
        ("XLI", "equity", "2nd_order", "headwind", "Higher fuel & freight input costs squeeze industrials"),
        ("TLT", "equity", "2nd_order", "headwind", "Crude rally re-ignites headline CPI expectations"),
    ),
    "fiscal_policy": (
        ("GLD", "equity", "1st_order", "tailwind", "Fiscal standoff / debt-ceiling hard-asset hedge"),
        ("XLP", "equity", "2nd_order", "tailwind", "Defensive cash-flow shelter during government shutdowns"),
        ("XLV", "equity", "2nd_order", "tailwind", "Non-cyclical healthcare defensiveness"),
        ("TLT", "equity", "2nd_order", "headwind", "Treasury supply & deficit concerns weigh on long end"),
        ("IWM", "equity", "2nd_order", "headwind", "Domestic growth slowdown risk during fiscal gridlock"),
    ),
    "earnings_tech": (
        ("SMH", "equity", "1st_order", "tailwind", "Direct semiconductor & AI capex basket"),
        ("NVDA", "equity", "1st_order", "tailwind", "AI compute bellwether"),
        ("AVGO", "equity", "2nd_order", "tailwind", "2nd-order custom AI ASIC & networking beneficiary"),
        ("AMD", "equity", "2nd_order", "tailwind", "2nd-order GPU & server CPU catch-up proxy"),
        ("MSFT", "equity", "2nd_order", "tailwind", "Hyperscaler cloud AI monetization (lower IV than semis)"),
        ("QQQ", "equity", "2nd_order", "tailwind", "Lower-vol diversified Nasdaq expression with tight spreads"),
        ("XLU", "equity", "2nd_order", "tailwind", "2nd-order AI data-center power demand beneficiary"),
    ),
    "recession_growth": (
        ("TLT", "equity", "1st_order", "tailwind", "Growth scare drives flight into long Treasuries"),
        ("XLP", "equity", "2nd_order", "tailwind", "Recession-resistant consumer staples"),
        ("XLV", "equity", "2nd_order", "tailwind", "Defensive healthcare earnings stability"),
        ("GLD", "equity", "2nd_order", "tailwind", "Anticipated Fed easing response supports gold"),
        ("IWM", "equity", "2nd_order", "headwind", "Economically sensitive small caps lead downturns"),
        ("XLF", "equity", "2nd_order", "headwind", "Credit-loss & loan-growth slowdown pressure banks"),
    ),
}

# Symbol-specific supply-chain / sympathy ripple links for custom single-ticker prompts
SYMBOL_RIPPLES: Dict[str, Tuple[RippleNode, ...]] = {
    "NVDA": (
        ("SMH", "equity", "2nd_order", "tailwind", "Diversified semi ETF — avoids single-name gap/earnings IV"),
        ("AVGO", "equity", "2nd_order", "tailwind", "AI networking & custom silicon sympathy"),
        ("AMD", "equity", "2nd_order", "tailwind", "AI accelerator peer catch-up"),
        ("MSFT", "equity", "2nd_order", "tailwind", "Hyperscaler AI demand confirmation with lower vol"),
        ("XLU", "equity", "2nd_order", "tailwind", "Data-center power grid demand ripple"),
    ),
    "BTC": (
        ("IBIT", "equity", "2nd_order", "tailwind", "Spot Bitcoin ETF without perp funding; not covered by the trend test"),
        ("ETH", "crypto", "2nd_order", "tailwind", "High-beta L1 lag when BTC breaks out"),
        ("COIN", "equity", "2nd_order", "tailwind", "Spot volume & custody equity beta"),
        ("MSTR", "equity", "2nd_order", "tailwind", "Leveraged equity BTC proxy (high vol — size down)"),
    ),
    "SPY": (
        ("QQQ", "equity", "2nd_order", "tailwind", "Higher-beta growth index expression"),
        ("IWM", "equity", "2nd_order", "tailwind", "Breadth / domestic cyclical rotation expression"),
        ("TLT", "equity", "2nd_order", "headwind", "Cross-asset rate/equity offset check"),
    ),
}


def _finite(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def rank_unpriced_ripples(
    *,
    theme: str,
    primary_symbol: str,
    primary_direction: str,
    ohlcv_db: str = "data/equity_ohlcv.db",
    vol_db: str = "data/vol_context_archive.db",
    crypto_market_db: str = "data/crypto_market.db",
    forced_flow_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Rank 1st- and 2nd-order ripple assets to surface the cheapest unpriced expression of a catalyst."""
    p_sym = primary_symbol.upper().strip()
    p_dir = "bear" if str(primary_direction).lower() == "bear" else "bull"

    nodes: List[RippleNode] = []
    seen: set[str] = {p_sym}
    for src_nodes in (SYMBOL_RIPPLES.get(p_sym, ()), RIPPLE_GRAPH.get(theme, ())):
        for nd in src_nodes:
            if nd[0] not in seen:
                seen.add(nd[0])
                nodes.append(nd)
    if not nodes:
        return []

    # Determine whether the primary thesis aligns with theme intensification or theme easing
    theme_nodes = RIPPLE_GRAPH.get(theme, ())
    primary_rel = next((n[3] for n in theme_nodes if n[0] == p_sym), None)
    # If primary is a "headwind" asset and user is BEAR (or tailwind + BULL), theme is intensifying (+1); else easing (-1)
    if primary_rel == "headwind":
        intensifying = p_dir == "bear"
    elif primary_rel == "tailwind":
        intensifying = p_dir == "bull"
    else:
        intensifying = p_dir == "bull"

    eq_p = Path(repo_path(ohlcv_db))
    vol_p = Path(repo_path(vol_db))
    cr_p = Path(repo_path(crypto_market_db))

    eq_stats: Dict[str, Dict[str, Any]] = {}
    if eq_p.is_file():
        try:
            with closing(sqlite3.connect(eq_p.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                for sym, ac, *_ in nodes:
                    if ac != "equity":
                        continue
                    rows = con.execute(
                        "SELECT date, close FROM ohlcv WHERE ticker = ? AND close IS NOT NULL ORDER BY date DESC LIMIT 60",
                        (sym,),
                    ).fetchall()
                    if len(rows) < 22:
                        continue
                    rows.reverse()
                    cs = np.asarray([float(r[1]) for r in rows], dtype=float)
                    r5 = float(cs[-1] / cs[-6] - 1.0)
                    r20 = float(cs[-1] / cs[-21] - 1.0)
                    lr = np.diff(np.log(cs[-21:]))
                    rv20 = float(np.std(lr, ddof=1) * math.sqrt(252.0))
                    sma50 = float(np.mean(cs[-50:])) if len(cs) >= 50 else None
                    eq_stats[sym] = {
                        "close": round(float(cs[-1]), 2),
                        "ret_5d_pct": round(r5 * 100.0, 2),
                        "ret_20d_pct": round(r20 * 100.0, 2),
                        "rv20": round(rv20, 4),
                        "above_sma50": bool(sma50 is not None and cs[-1] > sma50) if sma50 is not None else None,
                    }
        except sqlite3.Error:
            pass

    vol_stats: Dict[str, Tuple[Optional[float], Optional[float]]] = {}
    if vol_p.is_file():
        try:
            with closing(sqlite3.connect(vol_p.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                for sym, ac, *_ in nodes:
                    if ac != "equity":
                        continue
                    row = con.execute(
                        "SELECT front_iv, iv_term_ratio FROM symbol_chain_structure "
                        "WHERE upper(symbol) = ? ORDER BY snap_date DESC LIMIT 1",
                        (sym,),
                    ).fetchone()
                    if row:
                        vol_stats[sym] = (_finite(row[0]), _finite(row[1]))
        except sqlite3.Error:
            pass

    cr_stats: Dict[str, Dict[str, Any]] = {}
    if cr_p.is_file():
        try:
            from src.crypto_desk.db import load_perp_candles

            for sym, ac, *_ in nodes:
                if ac != "crypto":
                    continue
                df = load_perp_candles(sym, "1d", limit=30, db_path=str(cr_p))
                if df is not None and len(df) >= 21:
                    cs = df["close"].to_numpy(dtype=float)
                    cr_stats[sym] = {
                        "close": round(float(cs[-1]), 4),
                        "ret_5d_pct": round(float(cs[-1] / cs[-6] - 1.0) * 100.0, 2),
                        "ret_20d_pct": round(float(cs[-1] / cs[-21] - 1.0) * 100.0, 2),
                        "rv20": round(float(np.std(np.diff(np.log(cs[-21:])), ddof=1) * math.sqrt(365.0)), 4),
                    }
        except Exception:
            pass

    out: List[Dict[str, Any]] = []
    for sym, ac, tier, relation, rationale in nodes:
        # Direction for this ripple asset given the primary catalyst direction
        ripple_dir = (
            ("bull" if relation == "tailwind" else "bear")
            if intensifying
            else ("bear" if relation == "tailwind" else "bull")
        )
        st = eq_stats.get(sym) if ac == "equity" else cr_stats.get(sym)
        if st is None:
            continue
        front_iv, iv_slope = vol_stats.get(sym, (None, None))
        rv_val = _finite(st.get("rv20"))
        iv_vs_rv = round(front_iv / rv_val, 2) if (front_iv is not None and rv_val is not None and rv_val > 0.02) else None

        # Score: reward unpriced (low IV/RV, non-inverted, hasn't already moved 10% in 5d, aligned trend, flow support)
        score = 50.0
        if tier == "2nd_order":
            score += 8.0
        if iv_vs_rv is not None:
            if iv_vs_rv <= 1.0:
                score += 18.0
            elif iv_vs_rv <= 1.2:
                score += 8.0
            elif iv_vs_rv >= 1.4:
                score -= 15.0
        if iv_slope is not None and iv_slope >= 1.12:
            score -= 12.0  # Already inverted for an event
        r5 = float(st["ret_5d_pct"])
        if (ripple_dir == "bull" and -2.0 <= r5 <= 4.0) or (ripple_dir == "bear" and -4.0 <= r5 <= 2.0):
            score += 10.0  # Has not already blown out — still unpriced!
        elif (ripple_dir == "bull" and r5 > 8.0) or (ripple_dir == "bear" and r5 < -8.0):
            score -= 8.0  # Extended move already chased

        above_50 = st.get("above_sma50")
        if (ripple_dir == "bull" and above_50 is True) or (ripple_dir == "bear" and above_50 is False):
            score += 7.0

        flow_note = ""
        if forced_flow_map and sym in forced_flow_map:
            ff = forced_flow_map[sym]
            if str(ff.get("direction") or "") == ripple_dir:
                score += 12.0
                flow_note = str((ff.get("signals") or [""])[0])

        unpriced_label = (
            "CHEAP VOL / UNPRICED"
            if (iv_vs_rv is not None and iv_vs_rv <= 1.0 and (iv_slope is None or iv_slope < 1.12))
            else ("IV ELEVATED" if (iv_vs_rv is not None and iv_vs_rv >= 1.35) else "LAGGER / CLEAN")
        )
        out.append({
            "symbol": sym,
            "asset_class": ac,
            "direction": ripple_dir,
            "tier": tier,
            "close": st["close"],
            "ret_5d_pct": st["ret_5d_pct"],
            "ret_20d_pct": st["ret_20d_pct"],
            "iv_vs_rv": iv_vs_rv,
            "iv_term_ratio": round(iv_slope, 2) if iv_slope is not None else None,
            "unpriced_label": unpriced_label,
            "flow_note": flow_note,
            "rationale": rationale if intensifying else f"The reverse of: {rationale[:1].lower()}{rationale[1:]}",
            "score": round(score, 1),
        })

    out.sort(key=lambda x: -float(x["score"]))
    return out[:limit]


__all__ = [
    "RIPPLE_GRAPH",
    "SYMBOL_RIPPLES",
    "rank_unpriced_ripples",
]
