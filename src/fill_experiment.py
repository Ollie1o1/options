"""Real-fill execution harness for measuring empirical limit-order fill rates & concession `k`.

Writes to `data/fills.db::real_fills` so real brokerage fills (Wealthsimple / IBKR)
can replace the placeholder `DEFAULT_LIMIT_K = 0.35` in `src/execution_truth.py`.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sqlite3
from typing import Any, Dict, List, Mapping, Optional, Sequence

DEFAULT_FILLS_DB = "data/fills.db"

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS real_fills (
    fill_id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts_utc TEXT NOT NULL,
    broker TEXT NOT NULL,
    ticker TEXT NOT NULL,
    structure TEXT NOT NULL,
    legs_json TEXT NOT NULL,
    side TEXT NOT NULL,
    bid REAL NOT NULL,
    ask REAL NOT NULL,
    mid REAL NOT NULL,
    limit_posted REAL NOT NULL,
    concession_pct REAL NOT NULL,
    filled INTEGER NOT NULL,
    fill_price REAL,
    wait_seconds INTEGER,
    notes TEXT DEFAULT '',
    mark_after_mid REAL,
    mark_after_minutes REAL,
    thesis_note TEXT DEFAULT '',
    setup_tag TEXT DEFAULT '',
    chart_read_stance TEXT DEFAULT '',
    chart_read_interval TEXT DEFAULT '',
    timing_bucket TEXT DEFAULT ''
);
"""

_MIGRATION_COLS = (
    ("mark_after_mid", "REAL"),
    ("mark_after_minutes", "REAL"),
    ("thesis_note", "TEXT DEFAULT ''"),
    ("setup_tag", "TEXT DEFAULT ''"),
    ("chart_read_stance", "TEXT DEFAULT ''"),
    ("chart_read_interval", "TEXT DEFAULT ''"),
    ("timing_bucket", "TEXT DEFAULT ''"),
)


def init_fills_db(db_path: str = DEFAULT_FILLS_DB) -> None:
    parent = os.path.dirname(db_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    con = sqlite3.connect(db_path)
    try:
        con.executescript(_SCHEMA_SQL)
        existing = {str(r[1]) for r in con.execute("PRAGMA table_info(real_fills)").fetchall()}
        for col, ctype in _MIGRATION_COLS:
            if col not in existing:
                con.execute(f"ALTER TABLE real_fills ADD COLUMN {col} {ctype}")
        con.commit()
    finally:
        con.close()


def compute_markout(side: str, ref_price: float, mark_after_mid: float) -> float:
    """Signed post-event markout in dollars/spread: positive = favorable move, negative = adverse selection."""
    s = str(side).upper()
    if s == "BUY":
        return float(mark_after_mid) - float(ref_price)
    if s == "SELL":
        return float(ref_price) - float(mark_after_mid)
    raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")


def compute_concession_pct(side: str, bid: float, ask: float, limit_posted: float) -> float:
    """Signed fraction of half-spread conceded toward the touch.

    0.0 = posted at exact mid; 1.0 = crossed full touch (ask on BUY, bid on SELL);
    negative = posted passively inside mid toward the resting side.
    """
    mid = 0.5 * (float(bid) + float(ask))
    half = 0.5 * (float(ask) - float(bid))
    if half <= 1e-12:
        return 0.0
    s = str(side).upper()
    if s == "BUY":
        return float((float(limit_posted) - mid) / half)
    if s == "SELL":
        return float((mid - float(limit_posted)) / half)
    raise ValueError(f"side must be 'BUY' or 'SELL', got {side!r}")


def log_real_fill(
    *,
    broker: str,
    ticker: str,
    structure: str,
    side: str,
    bid: float,
    ask: float,
    limit_posted: float,
    filled: bool,
    legs: Optional[Any] = None,
    fill_price: Optional[float] = None,
    wait_seconds: Optional[int] = None,
    notes: str = "",
    thesis_note: str = "",
    setup_tag: str = "",
    chart_read_stance: str = "",
    chart_read_interval: str = "",
    timing_bucket: str = "",
    ts_utc: Optional[str] = None,
    mark_after_mid: Optional[float] = None,
    mark_after_minutes: Optional[float] = None,
    db_path: str = DEFAULT_FILLS_DB,
) -> int:
    """Insert one limit-order attempt (filled or cancelled) into `real_fills`."""
    init_fills_db(db_path)
    bid_f, ask_f, lim_f = float(bid), float(ask), float(limit_posted)
    if ask_f < bid_f:
        raise ValueError(f"ask ({ask_f}) < bid ({bid_f})")
    mid_f = 0.5 * (bid_f + ask_f)
    concession = compute_concession_pct(side, bid_f, ask_f, lim_f)
    ts = ts_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    legs_json = json.dumps(legs if legs is not None else [])
    mark_f = float(mark_after_mid) if mark_after_mid is not None else None
    mins_f = float(mark_after_minutes) if mark_after_minutes is not None else None
    if mark_f is not None and not math.isfinite(mark_f):
        raise ValueError("mark_after_mid must be finite")
    if mins_f is not None and (not math.isfinite(mins_f) or mins_f < 0.0):
        raise ValueError("mark_after_minutes must be non-negative")
    thesis_s = str(thesis_note or "").strip()[:280]
    tag_s = str(setup_tag or "").strip().upper()[:48]
    stance_s = str(chart_read_stance or "").strip()[:80]
    iv_s = str(chart_read_interval or "").strip()[:16]
    bucket_s = str(timing_bucket or "").strip()[:40]
    con = sqlite3.connect(db_path)
    try:
        cur = con.execute(
            """
            INSERT INTO real_fills (
                ts_utc, broker, ticker, structure, legs_json, side,
                bid, ask, mid, limit_posted, concession_pct,
                filled, fill_price, wait_seconds, notes,
                mark_after_mid, mark_after_minutes,
                thesis_note, setup_tag, chart_read_stance, chart_read_interval, timing_bucket
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts,
                str(broker).lower(),
                str(ticker).upper(),
                str(structure),
                legs_json,
                str(side).upper(),
                bid_f,
                ask_f,
                mid_f,
                lim_f,
                concession,
                1 if filled else 0,
                float(fill_price) if fill_price is not None else None,
                int(wait_seconds) if wait_seconds is not None else None,
                str(notes or ""),
                mark_f,
                mins_f,
                thesis_s,
                tag_s,
                stance_s,
                iv_s,
                bucket_s,
            ),
        )
        con.commit()
        return int(cur.lastrowid or 0)
    finally:
        con.close()


def log_fill_markout(
    fill_id: int,
    *,
    mark_after_mid: float,
    mark_after_minutes: Optional[float] = 5.0,
    db_path: str = DEFAULT_FILLS_DB,
) -> Dict[str, Any]:
    """Attach a subsequent combo mid to a previously logged attempt (filled or unfilled) to measure adverse selection."""
    mark_f = float(mark_after_mid)
    if not math.isfinite(mark_f):
        raise ValueError("mark_after_mid must be finite")
    mins_f = float(mark_after_minutes) if mark_after_minutes is not None else None
    if mins_f is not None and (not math.isfinite(mins_f) or mins_f < 0.0):
        raise ValueError("mark_after_minutes must be non-negative")
    if not os.path.exists(db_path):
        raise ValueError(f"Fill attempt #{fill_id} not found (database does not exist).")
    init_fills_db(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT * FROM real_fills WHERE fill_id = ?", (int(fill_id),)).fetchone()
        if row is None:
            raise ValueError(f"Fill attempt #{fill_id} not found.")
        con.execute(
            "UPDATE real_fills SET mark_after_mid = ?, mark_after_minutes = ? WHERE fill_id = ?",
            (mark_f, mins_f, int(fill_id)),
        )
        con.commit()
        updated = con.execute("SELECT * FROM real_fills WHERE fill_id = ?", (int(fill_id),)).fetchone()
        assert updated is not None
        return dict(updated)
    finally:
        con.close()


PENDING_MARKOUT_MIN_AGE_MINUTES = 15.0


def _parse_fill_ts(raw: Any) -> Optional[dt.datetime]:
    try:
        parsed = dt.datetime.fromisoformat(str(raw).strip().replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=dt.timezone.utc)


def _now_utc(now: Optional[dt.datetime]) -> dt.datetime:
    moment = now or dt.datetime.now(dt.timezone.utc)
    return moment if moment.tzinfo else moment.replace(tzinfo=dt.timezone.utc)


def list_pending_markouts(
    db_path: str = DEFAULT_FILLS_DB,
    *,
    min_age_minutes: float = PENDING_MARKOUT_MIN_AGE_MINUTES,
    now: Optional[dt.datetime] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """Filled attempts with no post-fill mid yet, at least `min_age_minutes` old, oldest first.

    What to look up and when: never a markout or k value (the O1 study is counts-only before 20 fills).
    """
    if not os.path.exists(db_path):
        return []
    init_fills_db(db_path)
    moment = _now_utc(now)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute(
            "SELECT fill_id, ts_utc, broker, ticker, structure, side, legs_json FROM real_fills "
            "WHERE filled = 1 AND mark_after_mid IS NULL ORDER BY ts_utc, fill_id").fetchall()]
    finally:
        con.close()
    out: List[Dict[str, Any]] = []
    for r in rows:
        at = _parse_fill_ts(r["ts_utc"])
        if at is None:
            continue
        age = (moment - at).total_seconds() / 60.0
        if age < float(min_age_minutes):
            continue
        try:
            legs = json.loads(r.get("legs_json") or "[]")
        except ValueError:
            legs = []
        out.append({"fill_id": int(r["fill_id"]), "ts_utc": r["ts_utc"], "broker": r["broker"], "ticker": r["ticker"],
                    "structure": r["structure"], "side": r["side"], "age_minutes": round(age, 1),
                    "has_legs": bool(legs)})
        if len(out) >= int(limit):
            break
    return out


def update_fill_markout(
    fill_id: int,
    mark_after_mid: float,
    mark_after_minutes: Optional[float] = None,
    *,
    db_path: str = DEFAULT_FILLS_DB,
    now: Optional[dt.datetime] = None,
    overwrite: bool = False,
) -> Dict[str, Any]:
    """Save the combo mid seen after a fill. Minutes default to the time since the fill was logged.

    A saved markout is never replaced unless `overwrite`: the first reading is the measurement. Returns what was
    saved apart from the mid itself, so no screen shows a markout value before the O1 read.
    """
    mark_f = float(mark_after_mid)
    if not math.isfinite(mark_f) or mark_f < 0.0:
        raise ValueError("mark_after_mid must be a finite, non-negative combo mid")
    if not os.path.exists(db_path):
        raise ValueError(f"Fill attempt #{fill_id} not found (database does not exist).")
    init_fills_db(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        row = con.execute("SELECT ts_utc, mark_after_mid FROM real_fills WHERE fill_id = ?", (int(fill_id),)).fetchone()
    finally:
        con.close()
    if row is None:
        raise ValueError(f"Fill attempt #{fill_id} not found.")
    if row["mark_after_mid"] is not None and not overwrite:
        raise ValueError(f"Fill attempt #{fill_id} already has a markout; pass overwrite to replace it.")
    if mark_after_minutes is None:
        at = _parse_fill_ts(row["ts_utc"])
        if at is None:
            raise ValueError(f"Fill attempt #{fill_id} has no readable time; give the minutes since the fill.")
        mark_after_minutes = max(0.0, round((_now_utc(now) - at).total_seconds() / 60.0, 1))
    saved = log_fill_markout(int(fill_id), mark_after_mid=mark_f, mark_after_minutes=mark_after_minutes, db_path=db_path)
    return {"ok": True, "fill_id": int(fill_id), "mark_after_minutes": saved["mark_after_minutes"]}


def list_real_fills(db_path: str = DEFAULT_FILLS_DB, limit: int = 50) -> List[Dict[str, Any]]:
    if not os.path.exists(db_path):
        return []
    init_fills_db(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = con.execute(
            "SELECT * FROM real_fills ORDER BY fill_id DESC LIMIT ?",
            (int(limit),),
        ).fetchall()
        return [dict(r) for r in rows]
    finally:
        con.close()


def fill_rate_summary(db_path: str = DEFAULT_FILLS_DB) -> Dict[str, Any]:
    """Compute empirical fill rate & realized concession `k` grouped by (broker, structure)."""
    if not os.path.exists(db_path):
        return {"total_attempts": 0, "total_filled": 0, "overall_fill_rate": None, "groups": []}
    init_fills_db(db_path)
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    try:
        rows = [dict(r) for r in con.execute("SELECT * FROM real_fills").fetchall()]
    finally:
        con.close()

    if not rows:
        return {"total_attempts": 0, "total_filled": 0, "overall_fill_rate": None, "groups": []}

    grouped: Dict[tuple, List[Dict[str, Any]]] = {}
    for r in rows:
        grouped.setdefault((r["broker"], r["structure"]), []).append(r)

    groups: List[Dict[str, Any]] = []
    for (broker, structure), items in sorted(grouped.items()):
        n = len(items)
        filled_items = [x for x in items if x["filled"]]
        n_fill = len(filled_items)
        realized_ks: List[float] = []
        for x in filled_items:
            px = x["fill_price"] if x["fill_price"] is not None else x["limit_posted"]
            realized_ks.append(compute_concession_pct(x["side"], x["bid"], x["ask"], px))
        avg_wait = [x["wait_seconds"] for x in filled_items if x["wait_seconds"] is not None]
        groups.append(
            {
                "broker": broker,
                "structure": structure,
                "attempts": n,
                "filled": n_fill,
                "fill_rate": round(n_fill / n, 4),
                "mean_posted_k": round(sum(x["concession_pct"] for x in items) / n, 4),
                "mean_realized_k": round(sum(realized_ks) / len(realized_ks), 4) if realized_ks else None,
                "median_wait_s": sorted(avg_wait)[len(avg_wait) // 2] if avg_wait else None,
            }
        )

    tot_fill = sum(1 for r in rows if r["filled"])
    return {
        "total_attempts": len(rows),
        "total_filled": tot_fill,
        "overall_fill_rate": round(tot_fill / len(rows), 4),
        "groups": groups,
    }


# ── Test O1 execution verdict (docs/PREREG_O1_FILL_K_20261125.md) ────────────

O1_TARGET_K = 0.35
O1_MIN_FILLS = 20
O1_CAP_FILLS = 40
O1_PREFIX = "O1"


def is_o1_structure(structure: Any) -> bool:
    """A fill belongs to the Test O1 sample iff its structure starts with 'O1'."""
    return str(structure or "").strip().upper().startswith(O1_PREFIX)


def o1_markout_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Diagnostic post-fill & unfilled adverse-selection summary for O1 attempts (never alters the frozen k verdict).

    For filled orders, `effective_k = -markout(side, fill_price, mark_after_mid) / half_spread` equals
    realized posting concession `k` plus any adverse drift against you after filling.
    For unfilled orders, `missed_markout = markout(side, posting_mid, mark_after_mid)` measures whether the market
    systematically ran away in your favor on orders that failed to fill.
    """
    f_mo: List[float] = []
    f_eff_k: List[float] = []
    f_adv_k: List[float] = []
    u_mo: List[float] = []
    u_missed_k: List[float] = []
    for r in rows:
        if not is_o1_structure(r.get("structure")):
            continue
        ma = r.get("mark_after_mid")
        if ma is None:
            continue
        try:
            ma_f = float(ma)
            bid_f, ask_f = float(r["bid"]), float(r["ask"])
        except (TypeError, ValueError, KeyError):
            continue
        if not (math.isfinite(ma_f) and math.isfinite(bid_f) and math.isfinite(ask_f)):
            continue
        half = 0.5 * (ask_f - bid_f)
        mid = 0.5 * (bid_f + ask_f)
        side = str(r["side"])
        if r.get("filled"):
            px = float(r["fill_price"] if r.get("fill_price") is not None else r["limit_posted"])
            mo = compute_markout(side, px, ma_f)
            f_mo.append(mo)
            if half > 1e-12:
                eff_k = -mo / half
                post_k = compute_concession_pct(side, bid_f, ask_f, px)
                f_eff_k.append(eff_k)
                f_adv_k.append(eff_k - post_k)
        else:
            mo = compute_markout(side, mid, ma_f)
            u_mo.append(mo)
            if half > 1e-12:
                u_missed_k.append(mo / half)

    mean_f_eff = (sum(f_eff_k) / len(f_eff_k)) if f_eff_k else None
    mean_f_adv = (sum(f_adv_k) / len(f_adv_k)) if f_adv_k else None
    mean_u_miss = (sum(u_missed_k) / len(u_missed_k)) if u_missed_k else None
    return {
        "filled_n": len(f_mo),
        "filled_mean_markout": round(sum(f_mo) / len(f_mo), 4) if f_mo else None,
        "filled_mean_effective_k": round(mean_f_eff, 4) if mean_f_eff is not None else None,
        "adverse_selection_k": round(mean_f_adv, 4) if mean_f_adv is not None else None,
        "unfilled_n": len(u_mo),
        "unfilled_mean_markout": round(sum(u_mo) / len(u_mo), 4) if u_mo else None,
        "unfilled_mean_missed_k": round(mean_u_miss, 4) if mean_u_miss is not None else None,
        "adverse_selection_flag": bool(len(f_eff_k) >= 5 and mean_f_eff is not None and mean_f_eff > O1_TARGET_K),
    }


def o1_fill_verdict(db_path: str = DEFAULT_FILLS_DB) -> Dict[str, Any]:
    """Preregistered O1 verdict: is the mean realized concession k <= 0.35?

    COLLECTING (< 20 filled) · PASS (one-sided 95% upper bound <= 0.35) ·
    FAIL (lower bound > 0.35) · INCONCLUSIVE (otherwise; cap 40, then re-run
    the estimator at the measured k). Never raises on a missing DB.
    """
    import math as _m

    rows: List[Dict[str, Any]] = []
    if os.path.exists(db_path):
        init_fills_db(db_path)
        con = sqlite3.connect(db_path)
        con.row_factory = sqlite3.Row
        try:
            rows = [dict(r) for r in con.execute("SELECT * FROM real_fills ORDER BY fill_id").fetchall()]
        finally:
            con.close()
    o1 = [r for r in rows if is_o1_structure(r.get("structure"))]
    filled = [r for r in o1 if r.get("filled")]
    ks: List[float] = []
    for r in filled:
        px = r["fill_price"] if r.get("fill_price") is not None else r["limit_posted"]
        ks.append(compute_concession_pct(r["side"], r["bid"], r["ask"], px))
    n = len(ks)
    out: Dict[str, Any] = {
        "attempts": len(o1),
        "filled": n,
        "needed": O1_MIN_FILLS,
        "target_k": O1_TARGET_K,
        "fill_rate": (n / len(o1)) if o1 else None,
        "mean_k": None,
        "median_k": None,
        "k_lo": None,
        "k_hi": None,
        "ks": [round(k, 4) for k in ks],
        "fill_rate_flag": bool(o1) and n < 0.5 * len(o1),
        "markout": o1_markout_summary(o1),
        "prereg": "docs/PREREG_O1_FILL_K_20261125.md",
    }
    if n:
        mean = sum(ks) / n
        srt = sorted(ks)
        med = srt[n // 2] if n % 2 else 0.5 * (srt[n // 2 - 1] + srt[n // 2])
        out["mean_k"], out["median_k"] = round(mean, 4), round(med, 4)
        if n >= 2:
            from scipy.stats import t as _t

            sd = _m.sqrt(sum((k - mean) ** 2 for k in ks) / (n - 1))
            half = float(_t.ppf(0.95, n - 1)) * sd / _m.sqrt(n)
            out["k_lo"], out["k_hi"] = round(mean - half, 4), round(mean + half, 4)
    if n < O1_MIN_FILLS:
        out["verdict"] = "COLLECTING"
        out["reason"] = f"{n}/{O1_MIN_FILLS} filled O1 orders — no verdict before {O1_MIN_FILLS}"
    elif out["k_hi"] is not None and out["k_hi"] <= O1_TARGET_K:
        out["verdict"] = "PASS"
        out["reason"] = f"mean k {out['mean_k']:.2f}, 95% upper bound {out['k_hi']:.2f} <= {O1_TARGET_K}"
    elif out["k_lo"] is not None and out["k_lo"] > O1_TARGET_K:
        out["verdict"] = "FAIL"
        out["reason"] = (f"mean k {out['mean_k']:.2f}, 95% lower bound {out['k_lo']:.2f} > {O1_TARGET_K}"
                         " — re-run the O1 estimator at the measured k before any further O1 entry")
    else:
        out["verdict"] = "INCONCLUSIVE"
        out["reason"] = (f"mean k {out['mean_k']:.2f}, bounds [{out['k_lo']:.2f}, {out['k_hi']:.2f}] straddle "
                         f"{O1_TARGET_K}" + (" — at the 40-fill cap: re-run the O1 estimator at the measured k"
                                            if n >= O1_CAP_FILLS else " — keep collecting (cap 40)"))
    return out


def o1_progress_line(v: Dict[str, Any]) -> str:
    """One line for the LAB tab / web sidebar / CLI."""
    k_mean = "—" if v.get("mean_k") is None else f"{v['mean_k']:.2f}"
    k_med = "—" if v.get("median_k") is None else f"{v['median_k']:.2f}"
    att = int(v.get("attempts") or 0)
    rate = "" if v.get("fill_rate") is None else f" · fill rate {v['fill_rate']:.0%}"
    flag = " · ⚠ under half of attempts filled" if v.get("fill_rate_flag") else ""
    return (
        f"TEST O1 FILLS {v['filled']}/{v['needed']} ({att} att) · med k {k_med} / mean k {k_mean} "
        f"(target ≤ {v['target_k']:.2f}){rate} · {v['verdict']}{flag}"
    )
