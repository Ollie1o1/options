"""Crypto Odds crowding, orderbook depth, Deribit surface, macro & tail-plumbing context.

Reads strictly from local `data/crypto_crowding_archive.db` and `data/calendars/macro_releases.json`
so `opt crypto odds` and Tab 7 Odds never stall on network fetches and degrade gracefully when
no snapshot exists yet. All new crowding/microstructure flags are labelled UNCHECKED or CONTEXT
until the forward study reads on 2027-06-01.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional

import pandas as pd

from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import crowding_forward as cf
from src.crypto_desk import intermarket as im
from src.odds import macro_calendar as mc

DEPEG_WARN_BPS = 25.0
DERIBIT_BACKWARDATION_THRESHOLD = 0.03   # 7d IV exceeds 30d IV by >= 3 vol pts
DERIBIT_PUT_SKEW_THRESHOLD = -0.05       # 25d call IV minus put IV <= -5 vol pts
ETF_FLOW_SHOCK_USD_M = 500.0
COINBASE_PREM_ALERT_BPS = 15.0


def build_crypto_odds_context(
    coin: str,
    *,
    asof: dt.date,
    horizon_days: int,
    archive_db: Optional[str] = None,
    calendar_path: Optional[str] = None,
    side: Optional[str] = None,
    btc_daily: Optional[pd.DataFrame] = None,
    asof_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Assemble non-directional crowding, surface, macro & tail-risk warnings for Crypto Odds."""
    c = coin.upper()
    end_date = asof + dt.timedelta(days=int(horizon_days))
    flags: List[Dict[str, Any]] = []
    lines: List[str] = []

    # 1. Macro calendar (display-only; logged forward for crypto) & Deribit monthly/quarterly expiry
    events = mc.events_in_window(asof, end_date, asset_class="crypto", calendar_path=calendar_path)
    macro_ev = [e for e in events if e.category == "macro"]
    struct_ev = [e for e in events if e.category == "structure"]
    if macro_ev:
        desc = ", ".join(f"{e.kind} on {e.date}" for e in macro_ev)
        txt = f"Macro calendar: this window spans {desc} (display-only; crypto macro effect is tracked forward) [UNCHECKED]."
        flags.append({"id": "crypto_macro_event", "severity": "info", "events": [e.to_dict() for e in macro_ev], "text": txt})
        lines.append(txt)
    if struct_ev:
        desc = ", ".join(f"{e.label} ({e.date})" for e in struct_ev)
        txt = f"Options expiry: {desc} falls inside this window [CONTEXT]."
        flags.append({"id": "deribit_expiry", "severity": "info", "events": [e.to_dict() for e in struct_ev], "text": txt})
        lines.append(txt)

    # 2. Local crowding/microstructure snapshot (if archived)
    hist = ca.load_coin_history(c, db_path=archive_db, limit=90)
    latest = hist[0] if hist else None
    prior = hist[1:] if len(hist) > 1 else []
    crowd: Optional[Dict[str, Any]] = None

    if latest is not None:
        crowd = cf.classify_crowding(latest, prior)
        if crowd["crowded"]:
            why = ", ".join(crowd["reasons"]) or "elevated funding/OI"
            txt = (
                f"Warning: Hyperliquid crowding elevated ({why}) — moves in either direction may exceed "
                "normal GARCH ranges (forward check reads 2027-06-01) [UNCHECKED]."
            )
            flags.append({"id": "crypto_crowding", "severity": "warning", "data": crowd, "text": txt})
            lines.append(txt)

        if crowd["thin_book"]:
            depth = latest.get("hl_depth_20_usd")
            depth_txt = f" (${float(depth):,.0f})" if depth else ""
            txt = (
                f"Warning: Hyperliquid ±2% orderbook depth{depth_txt} is in its bottom 20% — "
                "stop and liquidation wicks are more likely [UNCHECKED]."
            )
            flags.append({"id": "thin_book", "severity": "warning", "depth_20_usd": depth, "text": txt})
            lines.append(txt)

        slope = latest.get("deribit_term_slope")
        if slope is not None and float(slope) >= DERIBIT_BACKWARDATION_THRESHOLD:
            txt = (
                f"Warning: Deribit IV curve is inverted (7d IV is +{float(slope) * 100:.1f} vol pts over 30d) — "
                "options market prices acute near-term turbulence [UNCHECKED]."
            )
            flags.append({"id": "deribit_backwardation", "severity": "warning", "term_slope": float(slope), "text": txt})
            lines.append(txt)

        rr25 = latest.get("deribit_rr_25d")
        if rr25 is not None and float(rr25) <= DERIBIT_PUT_SKEW_THRESHOLD:
            txt = (
                f"Deribit skew: 25d puts trade {abs(float(rr25)) * 100:.1f} vol pts over calls "
                "(elevated downside crash pricing) [CONTEXT]."
            )
            flags.append({"id": "deribit_put_skew", "severity": "info", "rr_25d": float(rr25), "text": txt})
            lines.append(txt)

        etf_flow = latest.get("etf_net_flow_usd_m")
        if etf_flow is not None and abs(float(etf_flow)) >= ETF_FLOW_SHOCK_USD_M:
            side = "inflow" if float(etf_flow) > 0 else "outflow"
            txt = f"Spot ETF flow shock: latest US {c} ETF net {side} was ${abs(float(etf_flow)):,.0f}M [CONTEXT]."
            flags.append({"id": "etf_flow_shock", "severity": "info", "etf_net_flow_usd_m": float(etf_flow), "text": txt})
            lines.append(txt)

        cb_prem = latest.get("coinbase_premium_bps")
        if cb_prem is not None and abs(float(cb_prem)) >= COINBASE_PREM_ALERT_BPS:
            side = "premium" if float(cb_prem) > 0 else "discount"
            txt = f"Spot basis: Coinbase trades at a {abs(float(cb_prem)):.0f} bps {side} to Binance [CONTEXT]."
            flags.append({"id": "coinbase_basis", "severity": "info", "coinbase_premium_bps": float(cb_prem), "text": txt})
            lines.append(txt)

        depeg = latest.get("stablecoin_max_depeg_bps")
        if depeg is not None and float(depeg) >= DEPEG_WARN_BPS:
            sym = latest.get("worst_stablecoin") or "stablecoin"
            txt = (
                f"Warning: {sym} peg deviation is {float(depeg):.0f} bps — "
                "systemic crypto liquidity / tail-risk alert [CONTEXT]."
            )
            flags.append({"id": "stablecoin_depeg", "severity": "warning", "depeg_bps": float(depeg), "symbol": sym, "text": txt})
            lines.append(txt)

        if latest.get("chain_congestion_flag"):
            fee = latest.get("chain_fee_metric")
            txt = (
                f"Warning: {c} network fees elevated ({fee:g} sat/vB) — "
                "execution and wick slippage risk heightened [CONTEXT]."
                if fee is not None else f"Warning: {c} network congestion elevated [CONTEXT]."
            )
            flags.append({"id": "chain_congestion", "severity": "warning", "fee": fee, "text": txt})
            lines.append(txt)

    # 3. Cross-asset US equities regime & multi-day institutional spot-vs-perp flow context
    intermarket = im.load_intermarket_snapshot(
        c,
        asof_date=asof,
        asof_ms=asof_ms,
        btc_daily=btc_daily,
        archive_db=archive_db,
    )
    eq = intermarket["equities"]
    if eq.get("available"):
        if eq.get("stressed"):
            txt = (
                f"Warning: US equities stress ({eq['summary']}) — "
                "cross-asset risk-off spillover can widen crypto wicks [CONTEXT]."
            )
            flags.append({
                "id": "equities_stress",
                "severity": "warning",
                "vix_level": eq.get("vix_level"),
                "qqq_ret_5d": eq.get("qqq_ret_5d"),
                "text": txt,
            })
            lines.append(txt)
        if side:
            eq_chk = im.check_equity_conflict(side, eq)
            if eq_chk is not None and eq_chk["status"] == "conflict":
                flags.append({
                    "id": "equities_conflict",
                    "severity": "warning",
                    "regime": eq_chk["regime"],
                    "benchmark": eq_chk["benchmark"],
                    "corr_30d": eq_chk["corr_30d"],
                    "text": eq_chk["text"],
                })
                lines.append(eq_chk["text"])

    flow = intermarket["spot_flow"]
    if flow.get("available") and flow.get("regime") in (
        "spot_absorbing", "spot_distributing", "spot_inflows", "spot_outflows",
    ):
        flow_chk = im.check_spot_flow_alignment(side, flow) if side else None
        if flow_chk is not None:
            sev = flow_chk["severity"]
            txt = flow_chk["text"]
        else:
            regime_lbl = {
                "spot_absorbing": "Spot absorbing perp selling",
                "spot_distributing": "Spot distributing into perp longs",
                "spot_inflows": "Persistent spot inflows",
                "spot_outflows": "Persistent spot outflows",
            }[str(flow["regime"])]
            sev = "info"
            txt = f"Institutional spot flow: {regime_lbl} ({flow['summary']}) [CONTEXT]."
        flags.append({
            "id": "spot_perp_flow",
            "severity": sev,
            "regime": flow["regime"],
            "etf_5d_sum_usd_m": flow.get("etf_5d_sum_usd_m"),
            "cb_prem_5d_avg_bps": flow.get("cb_prem_5d_avg_bps"),
            "text": txt,
        })
        lines.append(txt)

    return {
        "asof": asof.isoformat(),
        "snapshot_date": latest["snap_date"] if latest else None,
        "crowding": crowd,
        "intermarket": intermarket,
        "flags": flags,
        "lines": lines,
        "macro_events": [e.to_dict() for e in macro_ev],
        "structure_events": [e.to_dict() for e in struct_ev],
    }
