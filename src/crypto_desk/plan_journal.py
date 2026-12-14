"""Paper plan journal: trade cards the user logged, resolved later from candles, and how well their odds held up.

A plan is logged with the card's numbers at that moment. It resolves from completed candles that open after the log:

- **Fill.** An entry within 0.05% of the price at log time fills at once; otherwise the plan waits for a candle whose
  range includes the entry, and expires `unfilled` if none comes within the hold.
- **Exit.** From the fill on, the stop is checked before the target in each candle (a candle reaching both counts as
  a stop: the order inside it is unknown, so the conservative answer is taken). An open beyond a level exits at the
  open. On the fill candle only the stop can trigger. With neither hit, the plan exits at the close of the last candle
  before the hold ends (`time`).
- **R** = side x (exit - entry) / |entry - stop|, before fees (the card's `cost_r` is shown next to it).

These are the user's own paper plans, not a locked study: their results are shown as soon as they resolve.
"""
from __future__ import annotations

import json
import math
import sqlite3
from contextlib import contextmanager
from statistics import median
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.paths import repo_path

DEFAULT_DB = "data/crypto_paper.db"
IMMEDIATE_FILL = 0.0005
MAX_HOLD_HOURS = 168.0
CALIBRATION_MIN = 20

SETUP_TAGS: Tuple[str, ...] = (
    "PULLBACK",
    "SWEEP_RECLAIM",
    "BREAKOUT",
    "LIQ_MAGNET",
    "LEVEL_FADE",
    "MEAN_REVERT",
    "RANGE_PLAY",
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS plan_journal (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_ms INTEGER NOT NULL,
    coin TEXT NOT NULL,
    side TEXT NOT NULL,
    entry REAL NOT NULL,
    stop REAL NOT NULL,
    target REAL NOT NULL,
    hold_hours REAL NOT NULL,
    price_at_log REAL NOT NULL,
    p_target_geometry REAL,
    p_target_no_lean REAL,
    p_stop_no_lean REAL,
    break_even REAL,
    cost_r REAL,
    expected_r REAL,
    measured_grade TEXT,
    measured_key TEXT,
    risk_usd REAL,
    card_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'open',
    fill_ms INTEGER,
    resolved_ms INTEGER,
    exit_px REAL,
    r_multiple REAL,
    mae_r REAL,
    mfe_r REAL,
    time_to_fill_min REAL,
    hold_min REAL,
    edge_efficiency REAL,
    thesis_note TEXT,
    setup_tag TEXT,
    chart_read_stance TEXT,
    chart_read_interval TEXT
);
"""

_MIGRATION_COLS: Tuple[Tuple[str, str], ...] = (
    ("mae_r", "REAL"),
    ("mfe_r", "REAL"),
    ("time_to_fill_min", "REAL"),
    ("hold_min", "REAL"),
    ("edge_efficiency", "REAL"),
    ("thesis_note", "TEXT"),
    ("setup_tag", "TEXT"),
    ("chart_read_stance", "TEXT"),
    ("chart_read_interval", "TEXT"),
)


@contextmanager
def _connect(db_path: Optional[str]) -> Iterator[sqlite3.Connection]:
    conn = sqlite3.connect(str(repo_path(db_path or DEFAULT_DB)))
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        existing = {str(r[1]) for r in conn.execute("PRAGMA table_info(plan_journal)").fetchall()}
        for col, col_type in _MIGRATION_COLS:
            if col not in existing:
                conn.execute(f"ALTER TABLE plan_journal ADD COLUMN {col} {col_type}")
        yield conn
        conn.commit()
    finally:
        conn.close()


def _clean_text(x: Any, *, max_len: int, upper: bool = False) -> Optional[str]:
    if x is None:
        return None
    s = str(x).strip()
    if not s:
        return None
    if upper:
        s = s.upper()
    return s[:max_len]


def _num(x: Any, name: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a number.") from exc
    if not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a positive number.")
    return v


def _opt(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def log_plan(
    card: Mapping[str, Any],
    *,
    db_path: Optional[str] = None,
    now_ms: int,
    thesis_note: Optional[str] = None,
    setup_tag: Optional[str] = None,
    chart_read_stance: Optional[str] = None,
    chart_read_interval: Optional[str] = None,
) -> int:
    """Store a trade card as an open paper plan with optional pre-trade thesis lock metadata."""
    inp = card.get("inputs") if isinstance(card, Mapping) else None
    if not isinstance(inp, Mapping):
        raise ValueError("A plan needs the card's inputs.")
    side = str(inp.get("side") or "").lower()
    if side not in ("long", "short"):
        raise ValueError("side must be long or short.")
    entry, stop, target = _num(inp.get("entry"), "entry"), _num(inp.get("stop"), "stop"), _num(inp.get("target"), "target")
    hold = _num(inp.get("hold_hours"), "hold_hours")
    if hold > MAX_HOLD_HOURS:
        raise ValueError("hold_hours must be at most 168.")
    sign = 1 if side == "long" else -1
    if sign * (stop - entry) >= 0 or sign * (target - entry) <= 0:
        raise ValueError("The stop and target must sit on opposite sides of the entry for this side.")
    coin = str(inp.get("coin") or "").strip()
    if not coin:
        raise ValueError("A plan needs a coin.")
    g = card.get("geometry") or {}
    nl = card.get("no_lean") or {}
    be = card.get("break_even") or {}
    m = card.get("measured") or {}
    size = card.get("size") or {}
    prov = card.get("provenance") or {}
    price = _opt(prov.get("coin_price")) or entry
    thesis_val = _clean_text(thesis_note if thesis_note is not None else card.get("thesis_note"), max_len=280)
    tag_val = _clean_text(setup_tag if setup_tag is not None else card.get("setup_tag"), max_len=48, upper=True)
    stance_val = _clean_text(
        chart_read_stance if chart_read_stance is not None else card.get("chart_read_stance"), max_len=80
    )
    iv_val = _clean_text(
        chart_read_interval if chart_read_interval is not None else card.get("chart_read_interval"), max_len=16
    )
    with _connect(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO plan_journal (logged_ms, coin, side, entry, stop, target, hold_hours, price_at_log, "
            "p_target_geometry, p_target_no_lean, p_stop_no_lean, break_even, cost_r, expected_r, measured_grade, "
            "measured_key, risk_usd, card_json, thesis_note, setup_tag, chart_read_stance, chart_read_interval) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (int(now_ms), coin, side, entry, stop, target, hold, price, _opt(g.get("p_target_no_lean")),
             _opt(nl.get("p_target")) if nl.get("available", True) else None,
             _opt(nl.get("p_stop")) if nl.get("available", True) else None,
             _opt(be.get("win_share")), _opt(be.get("cost_r")), _opt(nl.get("expected_r")),
             str(m.get("grade") or "UNTESTED"), m.get("key"), _opt(size.get("risk_usd")),
             json.dumps(card, default=float), thesis_val, tag_val, stance_val, iv_val),
        )
        return int(cur.lastrowid or 0)


def list_plans(*, db_path: Optional[str] = None, limit: int = 200, status: Optional[Sequence[str]] = None
               ) -> List[Dict[str, Any]]:
    with _connect(db_path) as conn:
        if status:
            q = f"SELECT * FROM plan_journal WHERE status IN ({','.join('?' * len(status))}) ORDER BY id DESC LIMIT ?"
            rows = conn.execute(q, (*status, int(limit))).fetchall()
        else:
            rows = conn.execute("SELECT * FROM plan_journal ORDER BY id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def resolve_one(plan: Mapping[str, Any], candles: Optional[pd.DataFrame], *, now_ms: int, interval_ms: int
                ) -> Optional[Dict[str, Any]]:
    """The plan's outcome & MAE/MFE path forensics once candles decide it; None while still open."""
    side = 1 if plan["side"] == "long" else -1
    entry, stop, target = float(plan["entry"]), float(plan["stop"]), float(plan["target"])
    logged = int(plan["logged_ms"])
    hold_ms = int(float(plan["hold_hours"]) * 3_600_000)
    d = pd.DataFrame() if candles is None else candles
    if not d.empty:
        d = d[(d["open_time_ms"] >= logged) & (d["open_time_ms"] + interval_ms <= now_ms)]
        d = d.sort_values("open_time_ms").reset_index(drop=True)
    t = d["open_time_ms"].to_numpy() if not d.empty else []
    op = d["open"].to_numpy(dtype=float) if not d.empty else []
    hi = d["high"].to_numpy(dtype=float) if not d.empty else []
    lo = d["low"].to_numpy(dtype=float) if not d.empty else []
    cl = d["close"].to_numpy(dtype=float) if not d.empty else []
    risk = abs(entry - stop)

    def done(
        status: str,
        exit_px: Optional[float],
        when: int,
        fill_ms: Optional[int],
        mae_val: Optional[float],
        mfe_val: Optional[float],
    ) -> Dict[str, Any]:
        r = None if exit_px is None else side * (exit_px - entry) / risk
        if fill_ms is None:
            ttf_min: Optional[float] = None
            hold_min: Optional[float] = None
            mae_out: Optional[float] = None
            mfe_out: Optional[float] = None
            eff: Optional[float] = None
        else:
            ttf_min = max(0.0, (fill_ms - logged) / 60_000.0)
            hold_min = max(0.0, (when - fill_ms) / 60_000.0)
            mae_out = mae_val
            mfe_out = mfe_val
            eff = (r / mfe_out) if (r is not None and mfe_out is not None and mfe_out > 1e-9) else None
        return {
            "id": plan.get("id"),
            "status": status,
            "exit_px": exit_px,
            "r_multiple": r,
            "resolved_ms": when,
            "fill_ms": fill_ms,
            "mae_r": mae_out,
            "mfe_r": mfe_out,
            "time_to_fill_min": ttf_min,
            "hold_min": hold_min,
            "edge_efficiency": eff,
        }

    start = 0
    price_at_log = float(plan.get("price_at_log") or entry)
    if abs(entry / price_at_log - 1.0) <= IMMEDIATE_FILL:
        fill_ms, fill_i = logged, None
    else:
        hits = [i for i in range(len(t)) if lo[i] <= entry <= hi[i] and t[i] < logged + hold_ms]
        if not hits:
            if logged + hold_ms <= now_ms:
                return done("unfilled", None, now_ms, None, None, None)
            return None
        fill_i = hits[0]
        fill_ms, start = int(t[fill_i]), fill_i
    deadline = fill_ms + hold_ms
    last_i: Optional[int] = None
    mae_r = 0.0
    mfe_r = 0.0
    for i in range(start, len(t)):
        if t[i] >= deadline:
            break
        last_i = i
        stop_open = op[i] <= stop if side > 0 else op[i] >= stop
        stop_hit = lo[i] <= stop if side > 0 else hi[i] >= stop
        if stop_hit or (stop_open and i != fill_i):
            px = float(op[i]) if stop_open and i != fill_i else stop
            mae_r = min(mae_r, side * (px - entry) / risk)
            return done("stop", px, int(t[i] + interval_ms), fill_ms, mae_r, mfe_r)
        if i == fill_i:
            adv_px = float(lo[i]) if side > 0 else float(hi[i])
            mae_r = min(mae_r, side * (adv_px - entry) / risk)
            # Only credit close on the limit-fill bar so pre-fill wicks never inflate MFE.
            mfe_r = max(mfe_r, side * (float(cl[i]) - entry) / risk)
            continue
        tgt_open = op[i] >= target if side > 0 else op[i] <= target
        tgt_hit = hi[i] >= target if side > 0 else lo[i] <= target
        if tgt_hit or tgt_open:
            px = float(op[i]) if tgt_open else target
            if not tgt_open:
                adv_px = float(lo[i]) if side > 0 else float(hi[i])
                mae_r = min(mae_r, side * (adv_px - entry) / risk)
            mfe_r = max(mfe_r, side * (px - entry) / risk)
            return done("target", px, int(t[i] + interval_ms), fill_ms, mae_r, mfe_r)
        adv_px = float(lo[i]) if side > 0 else float(hi[i])
        fav_px = float(hi[i]) if side > 0 else float(lo[i])
        mae_r = min(mae_r, side * (adv_px - entry) / risk)
        mfe_r = max(mfe_r, side * (fav_px - entry) / risk)
    if deadline <= now_ms and last_i is not None and t[last_i] + interval_ms >= deadline - interval_ms:
        px = float(cl[last_i])
        mae_r = min(mae_r, side * (px - entry) / risk)
        mfe_r = max(mfe_r, side * (px - entry) / risk)
        return done("time", px, int(t[last_i] + interval_ms), fill_ms, mae_r, mfe_r)
    return None


def save_resolutions(updates: Sequence[Mapping[str, Any]], *, db_path: Optional[str] = None) -> int:
    with _connect(db_path) as conn:
        for u in updates:
            conn.execute(
                "UPDATE plan_journal SET status=?, exit_px=?, r_multiple=?, resolved_ms=?, fill_ms=?, "
                "mae_r=?, mfe_r=?, time_to_fill_min=?, hold_min=?, edge_efficiency=? "
                "WHERE id=? AND status='open'",
                (
                    u["status"],
                    u["exit_px"],
                    u["r_multiple"],
                    u["resolved_ms"],
                    u["fill_ms"],
                    u.get("mae_r"),
                    u.get("mfe_r"),
                    u.get("time_to_fill_min"),
                    u.get("hold_min"),
                    u.get("edge_efficiency"),
                    u["id"],
                ),
            )
    return len(updates)


def _med(xs: Sequence[float]) -> Optional[float]:
    return float(median(xs)) if xs else None


def _avg(xs: Sequence[float]) -> Optional[float]:
    return float(sum(xs) / len(xs)) if xs else None


def forensics_summary(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Aggregate MAE/MFE path forensics, timing, edge efficiency, and pre-trade tag splits."""
    resolved = [r for r in rows if r.get("status") in ("target", "stop", "time")]
    open_cnt = sum(1 for r in rows if r.get("status") == "open")
    unfilled_cnt = sum(1 for r in rows if r.get("status") == "unfilled")
    targets_cnt = sum(1 for r in resolved if r.get("status") == "target")
    stops_cnt = sum(1 for r in resolved if r.get("status") == "stop")
    time_cnt = sum(1 for r in resolved if r.get("status") == "time")

    maes: List[float] = []
    mfes: List[float] = []
    effs: List[float] = []
    holds: List[float] = []
    ttfs: List[float] = []
    win_maes: List[float] = []
    loss_mfes: List[float] = []
    rs: List[float] = []

    by_tag: Dict[str, List[Mapping[str, Any]]] = {}
    by_stance: Dict[str, List[Mapping[str, Any]]] = {}

    for r in rows:
        tag = _clean_text(r.get("setup_tag"), max_len=48, upper=True)
        if tag:
            by_tag.setdefault(tag, []).append(r)
        stance = _clean_text(r.get("chart_read_stance"), max_len=80)
        if stance:
            by_stance.setdefault(stance, []).append(r)

    for r in resolved:
        rv = _opt(r.get("r_multiple"))
        ma = _opt(r.get("mae_r"))
        mf = _opt(r.get("mfe_r"))
        ef = _opt(r.get("edge_efficiency"))
        hm = _opt(r.get("hold_min"))
        tf = _opt(r.get("time_to_fill_min"))
        if rv is not None:
            rs.append(rv)
        if ma is not None:
            maes.append(ma)
            if rv is not None and rv > 0:
                win_maes.append(ma)
        if mf is not None:
            mfes.append(mf)
            if rv is not None and rv <= 0:
                loss_mfes.append(mf)
        if ef is not None:
            effs.append(ef)
        if hm is not None:
            holds.append(hm)
        if tf is not None:
            ttfs.append(tf)

    def _group_rows(groups: Mapping[str, List[Mapping[str, Any]]], key_name: str) -> List[Dict[str, Any]]:
        out_g: List[Dict[str, Any]] = []
        for label, items in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
            res_items = [x for x in items if x.get("status") in ("target", "stop", "time")]
            g_rs = [v for v in (_opt(x.get("r_multiple")) for x in res_items) if v is not None]
            g_maes = [v for v in (_opt(x.get("mae_r")) for x in res_items) if v is not None]
            g_mfes = [v for v in (_opt(x.get("mfe_r")) for x in res_items) if v is not None]
            wins = sum(1 for v in g_rs if v > 0)
            out_g.append({
                key_name: label,
                "total": len(items),
                "resolved": len(res_items),
                "wins": wins,
                "win_rate": (wins / len(g_rs)) if g_rs else None,
                "mean_r": _avg(g_rs),
                "median_mae_r": _med(g_maes),
                "median_mfe_r": _med(g_mfes),
            })
        return out_g

    return {
        "total": len(rows),
        "open": open_cnt,
        "resolved": len(resolved),
        "unfilled": unfilled_cnt,
        "targets": targets_cnt,
        "stops": stops_cnt,
        "time_exits": time_cnt,
        "n_with_path": min(len(maes), len(mfes)),
        "mean_r": _avg(rs),
        "median_mae_r": _med(maes),
        "mean_mae_r": _avg(maes),
        "median_mfe_r": _med(mfes),
        "mean_mfe_r": _avg(mfes),
        "median_edge_efficiency": _med(effs),
        "mean_edge_efficiency": _avg(effs),
        "median_hold_min": _med(holds),
        "median_time_to_fill_min": _med(ttfs),
        "winners_median_mae_r": _med(win_maes),
        "losers_median_mfe_r": _med(loss_mfes),
        "by_setup_tag": _group_rows(by_tag, "setup_tag"),
        "by_stance": _group_rows(by_stance, "stance"),
    }


def calibration(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    """Predicted (no-lean, decided trades) against what happened, once at least 20 plans have resolved."""
    resolved = [r for r in rows if r.get("status") in ("target", "stop", "time")]
    decided = [r for r in resolved if r.get("status") in ("target", "stop")
               and _opt(r.get("p_target_no_lean")) is not None and _opt(r.get("p_stop_no_lean")) is not None
               and (float(r["p_target_no_lean"]) + float(r["p_stop_no_lean"])) > 0]
    out: Dict[str, Any] = {"resolved": len(resolved), "decided": len(decided), "ready": len(resolved) >= CALIBRATION_MIN,
                           "min": CALIBRATION_MIN, "buckets": []}
    if not out["ready"]:
        return out
    rs = [float(r["r_multiple"]) for r in resolved if _opt(r.get("r_multiple")) is not None]
    exp = [float(r["expected_r"]) for r in resolved if _opt(r.get("expected_r")) is not None]
    out["mean_r"] = sum(rs) / len(rs) if rs else None
    out["mean_expected_r_no_edge"] = sum(exp) / len(exp) if exp else None
    buckets: Dict[int, List[Mapping[str, Any]]] = {}
    for r in decided:
        p = float(r["p_target_no_lean"]) / (float(r["p_target_no_lean"]) + float(r["p_stop_no_lean"]))
        buckets.setdefault(min(9, int(p * 10)), []).append({"p": p, "won": r["status"] == "target"})
    for b in sorted(buckets):
        items = buckets[b]
        out["buckets"].append({"bucket": f"{b * 10}-{b * 10 + 10}%", "n": len(items),
                               "predicted": sum(x["p"] for x in items) / len(items),
                               "happened": sum(1 for x in items if x["won"]) / len(items)})
    return out
