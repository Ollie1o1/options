"""H4-Window SPY O1 Limit-Fill Coach (`src/o1_fill_coach.py`).

Unblocks `o1-fill-k` (20 real limit fills at k <= 0.35, docs/PREREG_O1_FILL_K_20261125.md)
and maximizes net O1 profit by coaching fills strictly during the validated peak-liquidity
H4 OPRA windows (11:30-13:30 and 15:15-15:50 ET, docs/RESULT_H4_INTRADAY_OPTIONS_EXEC_20261127.md):
  - Shows exact SPY 60-120 DTE 5%-wide bull put combo bid/ask/mid + k=0.00 / 0.20 / 0.35 ladder.
  - Emits a ready-to-paste `opt desk log-fill ... --legs ...` command so 15-min post-fill markout
    can be fetched automatically.
  - Surfaces pending 15m+ post-fill markouts so adverse-selection tracking stays complete.

Zero-leak safe: reports fill counts and concession progress strictly per PREREG_O1_FILL_K.
"""
from __future__ import annotations

import datetime as dt
from typing import Any, Dict, List, Optional
from zoneinfo import ZoneInfo

from src.fill_experiment import DEFAULT_FILLS_DB, list_pending_markouts, o1_fill_verdict, o1_progress_line
from src.radar.live_options import options_execution_window_guidance
from src.radar.playbooks import load_playbooks
from src.radar.scanners import load_local_ohlcv_safe, scan_archived_etf_wide_spreads

ET = ZoneInfo("America/New_York")


def _occ_symbol(ticker: str, expiration: str, opt_type: str, strike: float) -> str:
    """Build standard 21-char OCC contract code (e.g. SPY270319P00650000)."""
    d = dt.date.fromisoformat(str(expiration)[:10])
    cp = "C" if str(opt_type).upper().startswith("C") else "P"
    k_int = int(round(float(strike) * 1000))
    return f"{ticker.upper()}{d.strftime('%y%m%d')}{cp}{k_int:08d}"


def _next_h4_window_label(now_et: dt.datetime) -> str:
    """Plain-English next validated H4 OPRA liquidity window (11:30-13:30 or 15:15-15:50 ET)."""
    wd = now_et.weekday()
    mins = now_et.hour * 60 + now_et.minute
    if wd < 5:
        if 11 * 60 + 30 <= mins <= 13 * 60 + 30:
            return "OPEN NOW (midday H4: 11:30–13:30 ET)"
        if 15 * 60 + 15 <= mins <= 15 * 60 + 50:
            return "OPEN NOW (close H4: 15:15–15:50 ET)"
        if mins < 11 * 60 + 30:
            return "Today 11:30–13:30 ET (midday H4)"
        if mins < 15 * 60 + 15:
            return "Today 15:15–15:50 ET (close H4)"
    return "Next trading day 11:30–13:30 ET (midday H4)"


def build_o1_fill_coach_ticket(
    *,
    now: Optional[dt.datetime] = None,
    live: bool = False,
    ohlcv_db: str = "data/equity_ohlcv.db",
    chain_db: str = "data/chain_archive.db",
    fills_db: str = DEFAULT_FILLS_DB,
    playbooks_path: str = "configs/playbooks.json",
) -> Dict[str, Any]:
    """Assemble an H4-window O1 execution ticket, limit ladder, and pending markout checklist."""
    cur_utc = now or dt.datetime.now(dt.timezone.utc)
    if cur_utc.tzinfo is None:
        cur_et = cur_utc.replace(tzinfo=ET)
    else:
        cur_et = cur_utc.astimezone(ET)

    win = options_execution_window_guidance(now_et=cur_et)
    window_code = str(win.get("window") or "AFTER_HOURS")
    window_open = window_code == "OPTIMAL_OPRA_WINDOW"

    verdict = o1_fill_verdict(db_path=fills_db)
    pending_mo = list_pending_markouts(db_path=fills_db, now=cur_et.astimezone(dt.timezone.utc), min_age_minutes=15)
    o1_pending = [r for r in pending_mo if str(r.get("structure") or "").upper().startswith("O1")]

    candidate: Optional[Dict[str, Any]] = None
    source = "chain_archive"
    try:
        reg = load_playbooks(playbooks_path)
        ohlcv = load_local_ohlcv_safe(ohlcv_db, symbols=["SPY"])
        opps: List[Any] = []
        if live:
            from src.radar.live_options import scan_live_etf_wide_spreads

            live_opps, _live_warns = scan_live_etf_wide_spreads(symbols=("SPY",))
            opps = list(live_opps)
            source = "live"
        if not opps:
            opps = scan_archived_etf_wide_spreads(
                reg,
                ohlcv,
                symbols=("SPY",),
                chain_db=chain_db,
            )
            source = "chain_archive"
        if opps:
            o = opps[0]
            ex = dict(o.extra or {})
            mid = float(ex.get("credit_mid") or 0.0)
            cross = float(ex.get("credit_cross") or 0.0)
            half_spr = max(0.0, mid - cross)
            combo_bid = round(max(0.01, cross), 2)
            combo_ask = round(max(combo_bid, mid + half_spr), 2)
            k00 = round(mid, 2)
            k20 = round(max(combo_bid, mid - 0.20 * half_spr), 2)
            k35 = round(float(ex.get("walk_away_limit") or max(combo_bid, mid - 0.35 * half_spr)), 2)
            short_k = float(ex.get("short_strike") or 0.0)
            long_k = float(ex.get("long_strike") or 0.0)
            exp = str(ex.get("expiration") or "")[:10]
            legs_arg = (
                f"{_occ_symbol('SPY', exp, 'P', short_k)}:-1,{_occ_symbol('SPY', exp, 'P', long_k)}:1"
                if (exp and short_k > 0 and long_k > 0)
                else ""
            )
            struct_label = f"O1 Bull Put {int(round(short_k))}/{int(round(long_k))}"
            log_cmd = (
                f'opt desk log-fill --ticker SPY --structure "{struct_label}" --side SELL '
                f"--bid {combo_bid:.2f} --ask {combo_ask:.2f} --limit {k20:.2f}"
                + (f' --legs "{legs_arg}"' if legs_arg else "")
            )
            candidate = {
                "ticker": "SPY",
                "structure": struct_label,
                "expiration": exp,
                "dte": int(ex.get("dte") or 0),
                "spot": float(o.spot),
                "snap_date": str(ex.get("snap_date") or o.as_of or ""),
                "source": source,
                "short_strike": short_k,
                "long_strike": long_k,
                "short_delta": ex.get("short_delta"),
                "combo_bid": combo_bid,
                "combo_ask": combo_ask,
                "combo_mid": round(mid, 2),
                "half_spread": round(half_spr, 3),
                "friction_pct": round(float(o.friction_value) * 100.0, 1),
                "max_risk_usd": float(ex.get("max_risk_usd") or 0.0),
                "ladder": {
                    "k00_mid": k00,
                    "k20_target": k20,
                    "k35_walk_away": k35,
                },
                "legs": legs_arg,
                "log_fill_cmd": log_cmd,
                "risk_flags": list(o.risk_flags or ()),
            }
    except Exception:
        candidate = None

    filled_n = int(verdict.get("filled") or 0)
    needed_n = int(verdict.get("needed") or 20)
    remaining_n = max(0, needed_n - filled_n)
    should_alert = bool((window_open and candidate is not None and remaining_n > 0) or bool(o1_pending))

    return {
        "as_of_et": cur_et.strftime("%Y-%m-%d %H:%M ET"),
        "window": window_code,
        "window_open": window_open,
        "window_note": str(win.get("note") or ""),
        "next_window_et": _next_h4_window_label(cur_et),
        "fills_progress": {
            "filled": filled_n,
            "attempts": int(verdict.get("attempts") or 0),
            "needed": needed_n,
            "remaining": remaining_n,
            "verdict": str(verdict.get("verdict") or "COLLECTING"),
            "progress_line": o1_progress_line(verdict),
            "pending_markouts": len(o1_pending),
        },
        "candidate": candidate,
        "pending_markout_rows": [
            {
                "fill_id": r.get("fill_id"),
                "ticker": r.get("ticker"),
                "structure": r.get("structure"),
                "ts": r.get("ts"),
                "limit_posted": r.get("limit_posted"),
                "legs": r.get("legs"),
            }
            for r in o1_pending[:5]
        ],
        "should_alert": should_alert,
    }


def build_o1_coach_embed(ticket: Dict[str, Any]) -> Dict[str, Any]:
    """Build a compact Discord embed for the H4-window O1 Fill Coach."""
    prog = ticket.get("fills_progress") or {}
    cand = ticket.get("candidate")
    pending = ticket.get("pending_markout_rows") or []
    win_open = bool(ticket.get("window_open"))
    color = 0x5EC98D if win_open else 0x82AAD2
    if pending:
        color = 0xD6A452

    fields: List[Dict[str, Any]] = [
        {
            "name": "O1 20-Fill Sprint (k ≤ 0.35)",
            "value": (
                f"`{prog.get('progress_line', 'COLLECTING')}`\n"
                f"Remaining to unlock: **{prog.get('remaining', 20)}** · "
                f"Pending 15m markouts: **{len(pending)}**"
            ),
            "inline": False,
        },
        {
            "name": "H4 OPRA Liquidity Window",
            "value": f"**{ticket.get('next_window_et', '')}**\n_{ticket.get('window_note', '')}_",
            "inline": False,
        },
    ]

    if cand:
        lad = cand.get("ladder") or {}
        fields.append(
            {
                "name": f"SPY O1 Candidate ({cand['structure']} · exp {cand['expiration']}, {cand['dte']} DTE)",
                "value": (
                    f"Spot `${cand['spot']:.2f}` ({cand['source']} {cand['snap_date']}) · "
                    f"Combo `${cand['combo_bid']:.2f}` / `${cand['combo_ask']:.2f}` (Mid `${cand['combo_mid']:.2f}` · Fric `{cand['friction_pct']:.1f}%`)\n"
                    f"**Limit Ladder:** Step 1 `k=0.00` **${lad['k00_mid']:.2f}** → Step 2 `k=0.20` **${lad['k20_target']:.2f}** → "
                    f"Hard Abort `k=0.35` **${lad['k35_walk_away']:.2f}** · Max Risk `${cand['max_risk_usd']:,.0f}` [TAXABLE_ONLY]\n"
                    f"Log fill: `{cand['log_fill_cmd']}`"
                ),
                "inline": False,
            }
        )
    else:
        fields.append(
            {
                "name": "SPY O1 Candidate",
                "value": "No eligible 60–120 DTE 5%-wide SPY bull put found in local/live chain right now.",
                "inline": False,
            }
        )

    if pending:
        lines = [
            f"• Fill #{r.get('fill_id')} `{r.get('structure')}` ({str(r.get('ts') or '')[:16]}) — record 15m post-fill markout"
            for r in pending[:4]
        ]
        fields.append(
            {
                "name": f"Pending 15m Markouts ({len(pending)})",
                "value": "\n".join(lines),
                "inline": False,
            }
        )

    status_tag = "H4 WINDOW OPEN" if win_open else "PREVIEW"
    return {
        "title": f"O1 Fill Coach · {status_tag} · {ticket.get('as_of_et', '')}",
        "color": color,
        "description": (
            "Submit combo SELL LIMIT orders during H4 peak-liquidity windows only; never cross the full spread (`k=1.0` loses edge)."
        ),
        "fields": fields,
        "footer": {"text": "Options Desk · PREREG_O1_FILL_K_20261125 · Real fills measured honestly"},
    }
