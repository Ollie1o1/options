"""Execution Edge Coach: H4 OPRA Timing Guard, Options Realized Limit-k Audit & Crypto Maker Fill Audit.

Read-only analytics across:
  1. Live H4 OPRA intraday options timing window (`09:30-10:15 ET` wide open spreads vs
     `11:30-13:30` / `15:15-15:50 ET` optimal windows, backed by `RESULT_H4_INTRADAY_OPTIONS_EXEC_20261127.md`).
  2. Realized limit concession `k = (mid - fill) / half_spread` (SELL) or `(fill - mid) / half_spread` (BUY)
     from `data/fills.db::real_fills` vs the `0.35` O1 hurdle (`PREREG_O1_FILL_K_20261125.md`).
  3. Crypto maker ALO fill-rate vs missed-fill / taker drag audit from `data/crypto_paper.db`
     (`book='desk'` ONLY — NEVER reads locked `shadow` or `coin_calls` books) plus `plan_journal`.
  4. The O1 20-fill sprint: filled O1 orders, attempts and fills still waiting for a post-fill markout. Counts
     only — the O1 study shows no k or markout before its 20th fill.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple
from zoneinfo import ZoneInfo

from src.fill_experiment import (
    DEFAULT_FILLS_DB,
    O1_MIN_FILLS,
    PENDING_MARKOUT_MIN_AGE_MINUTES,
    compute_concession_pct,
    compute_markout,
    is_o1_structure,
    list_pending_markouts,
)
from src.paths import repo_path
from src.radar.live_options import options_execution_window_guidance

O1_HURDLE_K: float = 0.35
_ET = ZoneInfo("America/New_York")


def _ro_connect(db_path: str) -> Optional[sqlite3.Connection]:
    p = Path(db_path)
    if not p.is_file():
        return None
    try:
        con = sqlite3.connect(p.resolve().as_uri() + "?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        return con
    except sqlite3.Error:
        return None


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _median(vals: Sequence[float]) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    return float(s[mid]) if (n % 2 == 1) else float(0.5 * (s[mid - 1] + s[mid]))


def _quantile(vals: Sequence[float], q: float) -> Optional[float]:
    if not vals:
        return None
    s = sorted(vals)
    idx = max(0.0, min(float(len(s) - 1), q * (len(s) - 1)))
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return float(s[lo])
    frac = idx - lo
    return float(s[lo] * (1.0 - frac) + s[hi] * frac)


def _et_bucket_for_mins(weekday: int, mins: int) -> str:
    if weekday >= 5 or mins < 9 * 60 + 30 or mins >= 16 * 60:
        return "After-Hours"
    if mins < 10 * 60 + 15:
        return "09:30-10:15 ET (Wide Open)"
    if mins < 11 * 60 + 30:
        return "10:15-11:30 ET (Settling)"
    if mins <= 13 * 60 + 30:
        return "11:30-13:30 ET (12:00 Optimal)"
    if mins < 15 * 60 + 15:
        return "13:30-15:15 ET (Mid-PM)"
    return "15:15-16:00 ET (15:45 Optimal)"


def build_h4_option_timing_banner(now_et: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """Return live H4 OPRA execution timing banner for option staging modals."""
    t = now_et
    if t is None:
        t = dt.datetime.now(_ET)
    elif t.tzinfo is None:
        t = t.replace(tzinfo=_ET)
    else:
        t = t.astimezone(_ET)

    base = options_execution_window_guidance(t)
    mins = t.hour * 60 + t.minute
    wd = t.weekday()
    et_str = t.strftime("%H:%M ET")

    if wd >= 5 or mins < 9 * 60 + 30 or mins >= 16 * 60:
        severity = "info"
        should_warn = True
        headline = f"Market Closed ({et_str}) — Indicative Quotes Only"
        detail = "Queue limit orders for 11:30–13:30 ET (12:00 optimal) or 15:15–15:50 ET (15:45 optimal) per H4 OPRA study."
        spread_hint = "Indicative only; live OPRA spreads open wide at 09:30 ET."
        next_opt = "Next session 11:30–13:30 ET (12:00 optimal)"
    elif mins < 10 * 60 + 15:
        severity = "danger"
        should_warn = True
        headline = f"H4 OPEN-SPREAD WARNING ({et_str}): 09:30–10:15 ET Wide Spreads"
        detail = (
            "H4 OPRA study measured 09:30–10:15 ET spreads 2.2x–4.0x wider than midday/close. "
            "Delay non-urgent limit entries until 12:00 ET (11:30–13:30) or 15:45 ET (15:15–15:50)."
        )
        spread_hint = "2.2x–4.0x wider than 12:00 / 15:45 ET"
        next_opt = "11:30–13:30 ET (12:00 optimal)"
    elif mins < 10 * 60 + 45:
        severity = "warn"
        should_warn = True
        headline = f"Early-Session Taper ({et_str}) — Spreads Still Tightening"
        detail = "Spreads are narrowing from the 09:30–10:15 open blowout; best depth arrives at 11:30–13:30 ET (12:00 optimal)."
        spread_hint = "1.3x–2.0x wider than midday optimal"
        next_opt = "11:30–13:30 ET (12:00 optimal)"
    elif 13 * 60 + 55 <= mins <= 14 * 60 + 15:
        severity = "warn"
        should_warn = True
        headline = f"14:00 ET Macro Check ({et_str}) — Verify FOMC / Minutes"
        detail = "Check macro calendar before routing option spreads during 13:55–14:15 ET to avoid event spread blowouts."
        spread_hint = "Event blowout risk if FOMC day"
        next_opt = "15:15–15:50 ET (15:45 optimal)"
    elif (11 * 60 + 30 <= mins <= 13 * 60 + 30) or (15 * 60 + 15 <= mins <= 15 * 60 + 50):
        severity = "optimal"
        should_warn = False
        slot = "12:00 ET Midday" if mins <= 13 * 60 + 30 else "15:45 ET Close"
        headline = f"H4 OPTIMAL WINDOW ({et_str}) — {slot} Peak OPRA Depth"
        detail = "Peak institutional OPRA liquidity and tightest spreads. Work limit ladder inside k <= 0.35."
        spread_hint = "1.0x baseline (tightest spreads)"
        next_opt = "Active now"
    else:
        severity = "info"
        should_warn = False
        headline = f"Standard RTH Window ({et_str}) — Use Limit Ladder (k <= 0.35)"
        detail = "Normal intraday spreads; peak OPRA depth occurs at 11:30–13:30 ET (12:00) and 15:15–15:50 ET (15:45)."
        spread_hint = "1.1x–1.3x baseline"
        next_opt = "11:30–13:30 ET" if mins < 11 * 60 + 30 else "15:15–15:50 ET (15:45 optimal)"

    return {
        "window": str(base.get("window") or "STANDARD"),
        "flag": base.get("flag"),
        "severity": severity,
        "should_warn": should_warn,
        "et_time": et_str,
        "et_bucket": _et_bucket_for_mins(wd, mins),
        "headline": headline,
        "detail": detail,
        "spread_hint": spread_hint,
        "next_optimal_window": next_opt,
    }


def build_options_k_audit(
    *,
    fills_db: str = DEFAULT_FILLS_DB,
    o1_hurdle_k: float = O1_HURDLE_K,
    recent_limit: int = 12,
) -> Dict[str, Any]:
    """Audit realized limit concession `k` vs the `0.35` O1 hurdle from `data/fills.db::real_fills`."""
    full_path = fills_db if Path(fills_db).is_absolute() else repo_path(fills_db)
    con = _ro_connect(full_path)
    if con is None:
        return {
            "available": False,
            "hurdle_k": o1_hurdle_k,
            "n_attempts": 0,
            "n_filled": 0,
            "fill_rate": None,
            "mean_realized_k": None,
            "median_realized_k": None,
            "p75_realized_k": None,
            "pct_within_hurdle": None,
            "mean_markout": None,
            "status": "COLLECTING",
            "coaching_note": "No real option fill attempts logged yet. Log limit fills via 'Log Fill' to calibrate k vs 0.35.",
            "by_window_et": [],
            "by_broker": [],
            "recent": [],
        }

    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "real_fills" not in tables:
            rows: List[Dict[str, Any]] = []
        else:
            rows = [dict(r) for r in con.execute("SELECT * FROM real_fills ORDER BY fill_id DESC").fetchall()]
    except sqlite3.Error:
        rows = []
    finally:
        con.close()

    if not rows:
        return {
            "available": True,
            "hurdle_k": o1_hurdle_k,
            "n_attempts": 0,
            "n_filled": 0,
            "fill_rate": None,
            "mean_realized_k": None,
            "median_realized_k": None,
            "p75_realized_k": None,
            "pct_within_hurdle": None,
            "mean_markout": None,
            "status": "COLLECTING",
            "coaching_note": "0 fill attempts logged. Start logging limit attempts to verify realized k <= 0.35.",
            "by_window_et": [],
            "by_broker": [],
            "recent": [],
        }

    filled_ks: List[float] = []
    posted_ks: List[float] = []
    markouts: List[float] = []
    by_win: Dict[str, Dict[str, Any]] = {}
    by_broker: Dict[str, Dict[str, Any]] = {}
    recent_out: List[Dict[str, Any]] = []

    for r in rows:
        side = str(r.get("side") or "SELL").upper()
        bid = _safe_float(r.get("bid")) or 0.0
        ask = _safe_float(r.get("ask")) or 0.0
        lim = _safe_float(r.get("limit_posted")) or 0.0
        fpx = _safe_float(r.get("fill_price"))
        is_filled = bool(r.get("filled"))

        try:
            k_post = compute_concession_pct(side, bid, ask, lim)
        except ValueError:
            k_post = _safe_float(r.get("concession_pct")) or 0.0
        posted_ks.append(k_post)

        k_real: Optional[float] = None
        if is_filled:
            ref_px = fpx if (fpx is not None and fpx > 0) else lim
            try:
                k_real = compute_concession_pct(side, bid, ask, ref_px)
            except ValueError:
                k_real = k_post
            filled_ks.append(k_real)

        mk_after = _safe_float(r.get("mark_after_mid"))
        mk_val: Optional[float] = None
        if mk_after is not None and is_filled:
            ref_px = fpx if (fpx is not None and fpx > 0) else lim
            try:
                mk_val = compute_markout(side, ref_px, mk_after)
                markouts.append(mk_val)
            except ValueError:
                pass

        # Map ts_utc -> ET window bucket
        ts_raw = str(r.get("ts_utc") or "")
        et_bkt = "Unknown"
        try:
            t_utc = dt.datetime.fromisoformat(ts_raw.replace("Z", "+00:00"))
            t_et = t_utc.astimezone(_ET)
            et_bkt = _et_bucket_for_mins(t_et.weekday(), t_et.hour * 60 + t_et.minute)
        except ValueError:
            pass

        w_rec = by_win.setdefault(et_bkt, {"window": et_bkt, "attempts": 0, "filled": 0, "ks": []})
        w_rec["attempts"] += 1
        if is_filled:
            w_rec["filled"] += 1
            if k_real is not None:
                w_rec["ks"].append(k_real)

        brk = str(r.get("broker") or "unknown").lower()
        b_rec = by_broker.setdefault(brk, {"broker": brk, "attempts": 0, "filled": 0, "ks": []})
        b_rec["attempts"] += 1
        if is_filled:
            b_rec["filled"] += 1
            if k_real is not None:
                b_rec["ks"].append(k_real)

        if len(recent_out) < recent_limit:
            recent_out.append({
                "fill_id": int(r.get("fill_id") or 0),
                "ts_utc": ts_raw,
                "et_window": et_bkt,
                "broker": brk,
                "ticker": str(r.get("ticker") or ""),
                "structure": str(r.get("structure") or ""),
                "side": side,
                "bid": round(bid, 3),
                "ask": round(ask, 3),
                "limit_posted": round(lim, 3),
                "fill_price": round(fpx, 3) if fpx is not None else None,
                "filled": is_filled,
                "posted_k": round(k_post, 3),
                "realized_k": round(k_real, 3) if k_real is not None else None,
                "within_hurdle": (k_real <= o1_hurdle_k) if k_real is not None else None,
                "markout": round(mk_val, 3) if mk_val is not None else None,
            })

    n_att = len(rows)
    n_fil = len(filled_ks)
    fill_rate = n_fil / n_att if n_att > 0 else None
    mean_k = sum(filled_ks) / n_fil if n_fil > 0 else None
    med_k = _median(filled_ks)
    p75_k = _quantile(filled_ks, 0.75)
    pct_ok = (sum(1 for k in filled_ks if k <= o1_hurdle_k) / n_fil) if n_fil > 0 else None
    mean_mk = (sum(markouts) / len(markouts)) if markouts else None

    if n_fil < 5:
        status = "COLLECTING"
        note = (
            f"Only {n_fil} filled attempt(s) logged (need >=5 for execution read; O1 study needs 20). "
            + (f"Current median realized k={med_k:.2f} vs {o1_hurdle_k:.2f} hurdle." if med_k is not None else "")
        ).strip()
    elif med_k is not None and med_k <= o1_hurdle_k and (mean_k is None or mean_k <= o1_hurdle_k + 0.05):
        status = "BEAT_HURDLE"
        note = f"Execution edge positive: median realized k={med_k:.2f} (mean {mean_k:.2f}) clears the <= {o1_hurdle_k:.2f} O1 hurdle."
    elif med_k is not None and med_k <= o1_hurdle_k + 0.15:
        status = "AT_HURDLE"
        note = f"Borderline concession: median realized k={med_k:.2f} sits near the {o1_hurdle_k:.2f} hurdle. Shift entries toward 12:00 / 15:45 ET."
    else:
        status = "OVER_HURDLE"
        note = f"Slippage drag above O1 hurdle: median realized k={med_k:.2f} > {o1_hurdle_k:.2f}. Stop chasing fills and wait for peak OPRA windows."

    win_summary = [
        {
            "window": w["window"],
            "attempts": w["attempts"],
            "filled": w["filled"],
            "fill_rate": round(w["filled"] / w["attempts"], 3) if w["attempts"] > 0 else None,
            "median_k": round(_median(w["ks"]) or 0.0, 3) if w["ks"] else None,
            "mean_k": round(sum(w["ks"]) / len(w["ks"]), 3) if w["ks"] else None,
        }
        for w in sorted(by_win.values(), key=lambda x: x["window"])
    ]
    brk_summary = [
        {
            "broker": b["broker"],
            "attempts": b["attempts"],
            "filled": b["filled"],
            "fill_rate": round(b["filled"] / b["attempts"], 3) if b["attempts"] > 0 else None,
            "median_k": round(_median(b["ks"]) or 0.0, 3) if b["ks"] else None,
        }
        for b in sorted(by_broker.values(), key=lambda x: -x["attempts"])
    ]

    return {
        "available": True,
        "hurdle_k": o1_hurdle_k,
        "n_attempts": n_att,
        "n_filled": n_fil,
        "fill_rate": round(fill_rate, 3) if fill_rate is not None else None,
        "mean_realized_k": round(mean_k, 3) if mean_k is not None else None,
        "median_realized_k": round(med_k, 3) if med_k is not None else None,
        "p75_realized_k": round(p75_k, 3) if p75_k is not None else None,
        "pct_within_hurdle": round(pct_ok, 3) if pct_ok is not None else None,
        "mean_markout": round(mean_mk, 4) if mean_mk is not None else None,
        "status": status,
        "coaching_note": note,
        "by_window_et": win_summary,
        "by_broker": brk_summary,
        "recent": recent_out,
    }


def build_crypto_maker_audit(
    *,
    crypto_paper_db: str = "data/crypto_paper.db",
) -> Dict[str, Any]:
    """Audit crypto maker ALO fill-rate vs missed fills & taker fee drag (`book='desk'` ONLY)."""
    full_path = crypto_paper_db if Path(crypto_paper_db).is_absolute() else repo_path(crypto_paper_db)
    con = _ro_connect(full_path)
    if con is None:
        return {
            "available": False,
            "maker_orders_total": 0,
            "maker_orders_filled": 0,
            "maker_orders_missed": 0,
            "maker_orders_resting": 0,
            "maker_fill_rate": None,
            "desk_positions_maker": 0,
            "desk_positions_taker": 0,
            "maker_share": None,
            "estimated_fee_saved_usd": 0.0,
            "plan_total_resolved": 0,
            "plan_unfilled_count": 0,
            "plan_fill_rate": None,
            "plan_median_ttf_min": None,
            "status": "COLLECTING",
            "coaching_note": "No crypto desk orders logged yet. Stage paper trades with Maker ALO to track fill-rate vs missed fills.",
        }

    maker_total = 0
    maker_filled = 0
    maker_missed = 0
    maker_resting = 0
    pos_maker = 0
    pos_taker = 0
    est_fee_saved = 0.0
    plan_resolved = 0
    plan_unfilled = 0
    plan_ttfs: List[float] = []

    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "positions" in tables:
            p_rows = con.execute(
                """
                SELECT id, order_mode, status, qty, entry_px, maker_fee, taker_fee
                FROM positions
                WHERE LOWER(book) = 'desk'
                """
            ).fetchall()
            desk_ids: set[int] = set()
            for r in p_rows:
                desk_ids.add(int(r["id"]))
                mode = str(r["order_mode"] or "maker_alo").lower()
                st = str(r["status"] or "").lower()
                qty = _safe_float(r["qty"]) or 0.0
                epx = _safe_float(r["entry_px"]) or 0.0
                mf = _safe_float(r["maker_fee"]) or 0.00015
                tf = _safe_float(r["taker_fee"]) or 0.00045
                if mode == "taker":
                    pos_taker += 1
                else:
                    pos_maker += 1
                    if st in ("open", "closed") and qty > 0 and epx > 0:
                        est_fee_saved += max(0.0, (tf - mf) * qty * epx)

            if "orders" in tables and desk_ids:
                o_rows = con.execute(
                    """
                    SELECT o.position_id, o.status, p.order_mode
                    FROM orders o
                    JOIN positions p ON p.id = o.position_id
                    WHERE LOWER(p.book) = 'desk'
                    """
                ).fetchall()
                for o in o_rows:
                    if str(o["order_mode"] or "maker_alo").lower() == "taker":
                        continue
                    maker_total += 1
                    ost = str(o["status"] or "").lower()
                    if ost == "filled":
                        maker_filled += 1
                    elif ost in ("expired", "cancelled", "canceled", "unfilled"):
                        maker_missed += 1
                    else:
                        maker_resting += 1

        if "plan_journal" in tables:
            cols = {r[1] for r in con.execute("PRAGMA table_info(plan_journal)")}
            has_ttf = "time_to_fill_min" in cols
            sel = "status, time_to_fill_min" if has_ttf else "status"
            j_rows = con.execute(f"SELECT {sel} FROM plan_journal WHERE status != 'open'").fetchall()
            for j in j_rows:
                st = str(j["status"] or "").lower()
                if st in ("target", "stop", "time", "unfilled"):
                    plan_resolved += 1
                    if st == "unfilled":
                        plan_unfilled += 1
                    elif has_ttf:
                        ttf = _safe_float(j["time_to_fill_min"])
                        if ttf is not None and ttf >= 0:
                            plan_ttfs.append(ttf)
    except sqlite3.Error:
        pass
    finally:
        con.close()

    decided_orders = maker_filled + maker_missed
    maker_fill_rate = (maker_filled / decided_orders) if decided_orders > 0 else None
    total_pos = pos_maker + pos_taker
    maker_share = (pos_maker / total_pos) if total_pos > 0 else None
    plan_fill_rate = ((plan_resolved - plan_unfilled) / plan_resolved) if plan_resolved > 0 else None
    med_ttf = _median(plan_ttfs)

    if decided_orders == 0 and plan_resolved == 0 and total_pos == 0:
        status = "COLLECTING"
        note = "No resolved crypto desk orders or paper plans yet."
    elif maker_fill_rate is not None and maker_fill_rate < 0.45 and decided_orders >= 4:
        status = "HIGH_MISS_RATE"
        note = (
            f"Maker ALO fill rate is {maker_fill_rate * 100:.0f}% ({maker_missed} missed of {decided_orders} decided). "
            "Your resting limits may be too far below/above active levels — loosen entry by 1–2 ticks or split ladder."
        )
    elif maker_share is not None and maker_share < 0.50 and total_pos >= 4:
        status = "TAKER_HEAVY"
        note = (
            f"Only {maker_share * 100:.0f}% of desk entries used Maker ALO ({pos_taker} taker). "
            "Prefer resting ALO entries on non-urgent setups to save ~3 bps/side."
        )
    else:
        status = "HEALTHY"
        parts: List[str] = []
        if maker_fill_rate is not None:
            parts.append(f"Maker ALO fill rate {maker_fill_rate * 100:.0f}% ({maker_filled}/{decided_orders})")
        if plan_fill_rate is not None:
            parts.append(f"Plan fill rate {plan_fill_rate * 100:.0f}% ({plan_resolved - plan_unfilled}/{plan_resolved})")
        if est_fee_saved > 0:
            parts.append(f"est. ${est_fee_saved:.2f} entry fees saved vs taker")
        note = " · ".join(parts) if parts else "Maker ALO execution discipline on track."

    return {
        "available": True,
        "maker_orders_total": maker_total,
        "maker_orders_filled": maker_filled,
        "maker_orders_missed": maker_missed,
        "maker_orders_resting": maker_resting,
        "maker_fill_rate": round(maker_fill_rate, 3) if maker_fill_rate is not None else None,
        "desk_positions_maker": pos_maker,
        "desk_positions_taker": pos_taker,
        "maker_share": round(maker_share, 3) if maker_share is not None else None,
        "estimated_fee_saved_usd": round(est_fee_saved, 2),
        "plan_total_resolved": plan_resolved,
        "plan_unfilled_count": plan_unfilled,
        "plan_fill_rate": round(plan_fill_rate, 3) if plan_fill_rate is not None else None,
        "plan_median_ttf_min": round(med_ttf, 1) if med_ttf is not None else None,
        "status": status,
        "coaching_note": note,
    }


def _fills_path(fills_db: str) -> str:
    return fills_db if Path(fills_db).is_absolute() else repo_path(fills_db)


def build_o1_sprint(
    *,
    fills_db: str = DEFAULT_FILLS_DB,
    now: Optional[dt.datetime] = None,
    min_age_minutes: float = PENDING_MARKOUT_MIN_AGE_MINUTES,
) -> Dict[str, Any]:
    """Progress toward the 20 filled O1 orders the O1 read needs, and the fills waiting for a markout. Counts only."""
    path = _fills_path(fills_db)
    attempts = filled = 0
    con = _ro_connect(path)
    if con is not None:
        try:
            for structure, was_filled in con.execute("SELECT structure, filled FROM real_fills"):
                if is_o1_structure(structure):
                    attempts += 1
                    filled += int(bool(was_filled))
        except sqlite3.Error:
            pass
        finally:
            con.close()
    pending = list_pending_markouts(path, min_age_minutes=min_age_minutes, now=now) if os.path.exists(path) else []
    return {
        "target": O1_MIN_FILLS,
        "filled": filled,
        "attempts": attempts,
        "remaining": max(0, O1_MIN_FILLS - filled),
        "pct": round(min(100.0, 100.0 * filled / O1_MIN_FILLS), 1),
        "pending_markouts": len(pending),
        "pending": pending[:10],
        "min_age_minutes": float(min_age_minutes),
        "counts_only": filled < O1_MIN_FILLS,
        "note": (f"Counts only until {O1_MIN_FILLS} filled O1 orders (docs/PREREG_O1_FILL_K_20261125.md). "
                 f"Mark each fill's combo mid {int(min_age_minutes)}+ minutes after it filled."),
    }


ChainFetcher = Callable[[str], Sequence[Mapping[str, Any]]]


def _two_sided_mid(quote: Mapping[str, Any]) -> Optional[float]:
    try:
        bid, ask = float(quote.get("bid")), float(quote.get("ask"))   # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not (math.isfinite(bid) and math.isfinite(ask)) or bid <= 0 or ask <= 0 or ask < bid:
        return None
    return 0.5 * (bid + ask)


def live_markout_mid(fill: Mapping[str, Any], *, fetch_chain: Optional[ChainFetcher] = None) -> Dict[str, Any]:
    """The combo mid of a fill's saved legs from a live chain, or why there is none.

    Each leg is `{"contract": OCC symbol, "ratio": +n|-n}`: positive for legs the combo order trades in its own
    direction, negative for the others, so the result is in the order's own price terms (a credit spread sold reads
    as the credit). Every leg needs a two-sided quote; a missing or one-sided leg makes the mid unavailable — it is
    never filled in from another quote or an earlier one.
    """
    try:
        legs = fill.get("legs") if isinstance(fill.get("legs"), list) else json.loads(fill.get("legs_json") or "[]")
    except ValueError:
        legs = []
    if not legs:
        return {"available": False, "mid": None, "reason": "no legs saved with this fill: enter the mid manually"}
    if fetch_chain is None:
        from src.chain_archive import fetch_yfinance_chain

        fetch_chain = fetch_yfinance_chain
    try:
        quotes = {str(q.get("contract") or ""): q for q in fetch_chain(str(fill.get("ticker") or "").upper())}
    except Exception as exc:
        return {"available": False, "mid": None, "reason": f"live chain unavailable ({type(exc).__name__}): enter the mid manually"}
    total = 0.0
    for leg in legs:
        contract = str(leg.get("contract") or "")
        quote = quotes.get(contract)
        if quote is None:
            return {"available": False, "mid": None, "reason": f"{contract} not quoted in the live chain: enter the mid manually"}
        mid = _two_sided_mid(quote)
        if mid is None:
            return {"available": False, "mid": None, "reason": f"{contract} quote is one-sided: enter the mid manually"}
        total += float(leg.get("ratio") or 0) * mid
    return {"available": True, "mid": round(total, 4), "reason": "live two-sided quotes on every leg"}


def auto_chart_read_stance(ticker: str, *, ohlcv_db: str = "data/equity_ohlcv.db") -> Tuple[str, str]:
    """The 3M Chart Read stance for a ticker from local daily bars, or blanks when there is none."""
    try:
        from src.options_chart_read import build_equity_chart_read
        from src.web_terminal import desk_price_history

        ph = desk_price_history(str(ticker).upper(), repo_path(ohlcv_db), days=252)
        if not ph or not ph.get("dates") or not ph.get("close"):
            return "", ""
        read = build_equity_chart_read(str(ticker).upper(), ph, {}, window_key="3M", window_days=63)
        return str(read.get("stance") or "")[:80], str(read.get("interval_label") or "3M")[:16]
    except Exception:
        return "", ""


def timing_bucket_for(ts_utc: Optional[str] = None) -> str:
    """The H4 ET execution bucket of a fill time (now when not given)."""
    if ts_utc:
        try:
            at = dt.datetime.fromisoformat(str(ts_utc).strip().replace("Z", "+00:00"))
        except ValueError:
            at = dt.datetime.now(dt.timezone.utc)
        at = (at if at.tzinfo else at.replace(tzinfo=dt.timezone.utc)).astimezone(_ET)
    else:
        at = dt.datetime.now(_ET)
    return _et_bucket_for_mins(at.weekday(), at.hour * 60 + at.minute)


def build_execution_coach(
    *,
    fills_db: str = DEFAULT_FILLS_DB,
    crypto_paper_db: str = "data/crypto_paper.db",
    now_et: Optional[dt.datetime] = None,
) -> Dict[str, Any]:
    """Combined Execution Edge Coach payload for `/desk` and `/crypto`."""
    return {
        "h4_timing": build_h4_option_timing_banner(now_et=now_et),
        "options_k": build_options_k_audit(fills_db=fills_db),
        "crypto_maker": build_crypto_maker_audit(crypto_paper_db=crypto_paper_db),
        "o1_sprint": build_o1_sprint(fills_db=fills_db),
    }


__all__ = [
    "O1_HURDLE_K",
    "auto_chart_read_stance",
    "build_o1_sprint",
    "live_markout_mid",
    "timing_bucket_for",
    "build_crypto_maker_audit",
    "build_execution_coach",
    "build_h4_option_timing_banner",
    "build_options_k_audit",
]
