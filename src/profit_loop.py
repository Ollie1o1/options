"""High-signal Profit Loop summary strip shared by `/desk` and `/decide`.

HARD ZERO-LEAK INVARIANT:
  - Never queries or surfaces returns, PnL, win rates, or outcomes of any LOCKED forward study.
  - Reports ONLY portfolio execution state (TFSA core, FX/WHT posture, Sleeve Guard), O1 real fill
    counts + H4 liquidity window, forward-study week counts, and server/unlock readiness.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

from src.crypto_desk.pricing import HL_PERP_TIER0_MAKER, HL_PERP_TIER0_TAKER

ET = ZoneInfo("America/New_York")


def build_profit_loop(
    *,
    rebalance: Optional[Dict[str, Any]] = None,
    sleeve_guard: Optional[Dict[str, Any]] = None,
    now_utc: Optional[dt.datetime] = None,
    estimates_db: str = "data/estimates_archive.db",
    server_log_dir: str = "logs/server",
) -> Dict[str, Any]:
    """Assemble the 4-card Profit Loop summary dict (strictly counts/status only)."""
    from src.profile import load_profile
    from src.radar.live_options import options_execution_window_guidance
    from src.server_check import build_server_check
    from src.tfsa_tax import SLEEVE_ANNUAL_TURNOVER, estimate_wealthsimple_fx_economics

    now = now_utc or dt.datetime.now(dt.timezone.utc)
    now_et = now.astimezone(ET) if now.tzinfo else now.replace(tzinfo=dt.timezone.utc).astimezone(ET)
    prof = load_profile()
    sc = build_server_check(
        today=now_et.date(),
        estimates_db=estimates_db,
        server_log_dir=server_log_dir,
    )
    win = options_execution_window_guidance(now_et=now_et)
    h4_open = str(win.get("window") or "") == "OPTIMAL_OPRA_WINDOW"

    # 1. Core TFSA Sleeve
    # Decide passes nothing, so it reads the same state the desk does. A state that could not be read is "not
    # checked", never "on target".
    if rebalance is None:
        try:
            from src.core_sleeve import core_sleeve_state

            rebalance = core_sleeve_state(prof)
        except Exception:
            rebalance = {}
    reb = rebalance or {}
    fx = reb.get("fx_economics") or estimate_wealthsimple_fx_economics(
        account_usd=prof.tfsa_usd,
        rebalance_turnover_usd=float(reb.get("turnover_usd") or 0.0),
        annual_turnover_usd=prof.tfsa_usd * SLEEVE_ANNUAL_TURNOVER,
        ws_usd_account=prof.ws_usd_account,
        ws_usd_monthly_fee_usd=prof.ws_usd_monthly_fee_usd,
    )
    sg = sleeve_guard or reb.get("sleeve_guard") or {}
    sg_state = str(sg.get("state") or "NOT CHECKED").upper()
    checked = "due" in reb
    due_flag = bool(reb.get("due"))
    ex_div_n = len(reb.get("ex_div_warnings") or [])
    fx_tag = str(fx.get("mode") or ("Wealthsimple USD ($10/mo)" if fx.get("ws_usd_account") else "CAD FX 1.5%/leg"))
    annual_sav = float(fx.get("annual_savings_usd") or 0.0)
    sav_note = f"saves about ${annual_sav:,.0f} a year" if annual_sav >= 0 else f"pays for itself above ${float(fx.get('breakeven_monthly_turnover_usd') or 667):,.0f} of trades a month"
    tfsa_status = "WARN" if (sg_state in ("REVIEW", "PAUSE") or due_flag) else ("OK" if checked else "INFO")
    tfsa_card = {
        "id": "tfsa_core",
        "title": "Core sleeve in the TFSA",
        "headline": f"${prof.tfsa_usd:,.0f}, " + ("trades are due" if due_flag else ("on target" if checked else "not checked")),
        "subline": (
            f"Stop rule: {sg_state.lower() if sg_state != 'OK' else 'OK'}. {fx_tag}, {sav_note}."
            + (f" {ex_div_n} dividend tax note{'s' if ex_div_n != 1 else ''}." if ex_div_n else "")
            + " A 30% mix of other assets passed its test and is optional."
        ),
        "status": tfsa_status,
        "sleeve_guard_state": sg_state,
        "rebalance_due": due_flag,
        "ws_usd_account": bool(fx.get("ws_usd_account")),
    }

    # 2. O1 SPY Limit-Fill & Paper Clock (counts only)
    clocks = sc.get("paper_clocks") or {}
    o1_fills = clocks.get("o1_real_fills") or {}
    o1_paper = clocks.get("o1_paper") or {}
    fills_n = int(o1_fills.get("filled") or 0)
    fills_target = int(o1_fills.get("needed") or 20)
    o1_closed = int(o1_paper.get("closed") or 0)
    o1_need = int(o1_paper.get("needed_closed") or 8)
    o1_status = "OK" if h4_open else "INFO"
    o1_card = {
        "id": "o1_spy",
        "title": "SPY put spreads (O1), on paper",
        "headline": f"{fills_n} of {fills_target} real fills logged",
        "subline": (
            f"{o1_closed} of {o1_need} paper weeks closed. Limit orders only, k at most 0.35. "
            + ("Option spreads are at their tightest now." if h4_open else "Option spreads are tightest 11:30 to 13:30 and 15:15 to 15:50 New York time.")
        ),
        "status": o1_status,
        "real_fills": fills_n,
        "real_fills_target": fills_target,
        "h4_open": h4_open,
        "o1_paper_closed_weeks": o1_closed,
    }

    # 3. Crypto Trend Paper Clock (counts only)
    tr_paper = clocks.get("crypto_trend_paper") or {}
    tr_weeks = int(tr_paper.get("weeks") or 0)
    tr_need = int(tr_paper.get("needed_weeks") or 12)
    crypto_card = {
        "id": "crypto_trend",
        "title": "Crypto trend (BTC and ETH), on paper",
        "headline": f"{tr_weeks} of {tr_need} paper weeks",
        "subline": f"Long only. A resting order costs {HL_PERP_TIER0_MAKER:.3%} each way, crossing the spread {HL_PERP_TIER0_TAKER:.3%}.",
        "status": "OK" if tr_weeks >= tr_need else "INFO",
        "completed_weeks": tr_weeks,
        "target_weeks": tr_need,
    }

    # 4. Next Unlock & Always-On Server Readiness
    est = sc.get("estimates_jan15") or {}
    snaps = int(est.get("spaced_count") or 0)
    snaps_req = int(est.get("needed") or 4)
    srv = sc.get("server") or {}
    srv_deployed = bool(srv.get("deployed"))
    if snaps >= snaps_req:
        est_note = f"All {snaps_req} estimate snapshots are stored."
    else:
        spaced_dates = est.get("spaced_dates") or []
        next_elig = ""
        if spaced_dates:
            try:
                next_elig = (dt.date.fromisoformat(str(spaced_dates[-1])) + dt.timedelta(days=21)).isoformat()
            except ValueError:
                next_elig = ""
        est_note = (
            f"{snaps} of {snaps_req} estimate snapshots stored"
            + (f"; the next one counts from {next_elig}." if next_elig else ".")
        )
    srv_status = "OK" if (srv_deployed and snaps >= snaps_req) else "WARN"
    unlock_card = {
        "id": "next_unlock_server",
        "title": "Next study result",
        "headline": "Earnings drift and revisions, 2027-01-15",
        "subline": f"{est_note} " + ("The server records it." if srv_deployed else "Recording runs on this computer; there is no server yet."),
        "status": srv_status,
        "next_unlock_date": "2027-01-15",
        "estimates_spaced_snapshots": snaps,
        "estimates_required_snapshots": snaps_req,
        "server_deployed": srv_deployed,
    }

    return {
        "as_of_utc": now.isoformat(timespec="seconds"),
        "cards": [tfsa_card, o1_card, crypto_card, unlock_card],
    }
