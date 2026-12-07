"""Ring-fenced Personal Decision & Process Calibration Journal (`data/decision_journal.db`).

Tracks discretionary and system-sourced buys across both equities/options and crypto without
touching locked forward-study books (`paper_trades.db`, `crypto_paper.db`).

Separates:
  - Process Score (0–100%): did you follow your own pre-buy gate, limit order, stop, and clock exit?
  - Edge Breakdown: performance by Source (System Tier vs My Idea), Conviction (1/2/3), Thesis Tag, Vehicle.
  - Brier Score Calibration: compares your stated win probability vs market-implied odds vs actual outcome.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

from src.paths import repo_path

DEFAULT_JOURNAL_DB_PATH: str = "data/decision_journal.db"

VALID_ASSETS: frozenset[str] = frozenset({"equity", "crypto"})
VALID_DIRECTIONS: frozenset[str] = frozenset({"bull", "bear"})
VALID_SOURCES: Tuple[str, ...] = ("tier1_proven", "tier2_confluence", "my_idea")
VALID_THESIS_TAGS: Tuple[str, ...] = (
    "trend", "pullback", "catalyst", "carry", "skew_vol", "mean_reversion", "hedge", "value", "other",
)
VALID_VEHICLES: Tuple[str, ...] = (
    "shares", "long_option", "long_option_90d", "debit_vertical", "bull_put_spread", "credit_spread",
    "spot_1x", "hl_perp", "deribit_option", "other",
)


def normalize_journal_vehicle(vehicle: str) -> str:
    """Map static or dynamic ranked option vehicle IDs to canonical journal vehicle categories."""
    veh = str(vehicle or "other").strip().lower()
    if veh in VALID_VEHICLES:
        return veh
    if veh.startswith("rank_long_"):
        return "long_option"
    if veh.startswith("rank_debit_"):
        return "debit_vertical"
    if veh.startswith("rank_credit_"):
        return "credit_spread"
    return "other"
CALIBRATION_MIN_N: int = 15
PROOF_SPRINT_TARGET_TRADES: int = 30
PROOF_SPRINT_TARGET_PROCESS_PCT: float = 80.0
TILT_PROCESS_MIN_PCT: float = 60.0
TILT_DRAWDOWN_7D_R: float = -3.0
NEAR_STOP_WARN_PCT: float = 0.015
EARNINGS_ALERT_DAYS: int = 5

_SCHEMA = """
CREATE TABLE IF NOT EXISTS decisions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_ms INTEGER NOT NULL,
    closed_ms INTEGER,
    status TEXT NOT NULL DEFAULT 'open',
    mode TEXT NOT NULL DEFAULT 'paper',
    asset_class TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    vehicle TEXT NOT NULL,
    source TEXT NOT NULL,
    thesis_tag TEXT NOT NULL,
    conviction INTEGER NOT NULL,
    thesis TEXT NOT NULL,
    entry_px REAL NOT NULL,
    stop_px REAL,
    target_px REAL,
    exit_date TEXT,
    max_risk_usd REAL NOT NULL,
    gate_verdict TEXT,
    gate_pass_count INTEGER NOT NULL DEFAULT 0,
    user_win_prob REAL,
    market_win_prob REAL,
    exit_px REAL,
    pnl_usd REAL,
    r_multiple REAL,
    used_limit INTEGER,
    honored_stop INTEGER,
    honored_time INTEGER,
    chased_fomo INTEGER,
    process_score_pct REAL,
    lesson TEXT
);
CREATE INDEX IF NOT EXISTS idx_decisions_status ON decisions(status);
CREATE INDEX IF NOT EXISTS idx_decisions_asset ON decisions(asset_class, symbol);
"""


_ODDS_MIGRATION_COLS: Tuple[Tuple[str, str], ...] = (
    ("odds_p_stop", "REAL"),
    ("odds_p_target_first", "REAL"),
    ("odds_bad_week_pct", "REAL"),
    ("odds_book_marginal_usd", "REAL"),
    ("odds_market_vs_model", "REAL"),
)


def _resolve(db_path: str) -> str:
    p = Path(db_path)
    return str(p) if p.is_absolute() else str(repo_path(db_path))


@contextlib.contextmanager
def _connect(db_path: str = DEFAULT_JOURNAL_DB_PATH) -> Iterator[sqlite3.Connection]:
    full = _resolve(db_path)
    parent = os.path.dirname(full)
    if parent:
        os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(full, timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.executescript(_SCHEMA)
        existing = {str(r[1]) for r in conn.execute("PRAGMA table_info(decisions)").fetchall()}
        for col, ctype in _ODDS_MIGRATION_COLS:
            if col not in existing:
                conn.execute(f"ALTER TABLE decisions ADD COLUMN {col} {ctype}")
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_journal(db_path: str = DEFAULT_JOURNAL_DB_PATH) -> str:
    with _connect(db_path):
        pass
    return _resolve(db_path)


def compute_process_score(
    *,
    gate_pass_count: int,
    used_limit: bool,
    honored_stop: bool,
    honored_time: bool,
    chased_fomo: bool,
) -> float:
    """Grade execution discipline from 0 to 100 independently of whether the trade won or lost."""
    entry_pts = max(0.0, min(4.0, float(gate_pass_count))) / 4.0 * 40.0
    exec_pts = (20.0 if used_limit else 0.0) + (20.0 if honored_stop else 0.0) + (20.0 if honored_time else 0.0)
    penalty = 25.0 if chased_fomo else 0.0
    return max(0.0, min(100.0, entry_pts + exec_pts - penalty))


def _row_to_dict(row: sqlite3.Row) -> Dict[str, Any]:
    return {k: row[k] for k in row.keys()}


def log_decision(
    *,
    asset_class: str,
    symbol: str,
    direction: str,
    vehicle: str,
    source: str,
    thesis_tag: str,
    conviction: int,
    thesis: str,
    entry_px: float,
    max_risk_usd: float,
    stop_px: Optional[float] = None,
    target_px: Optional[float] = None,
    exit_date: Optional[str] = None,
    mode: str = "paper",
    gate_verdict: str = "",
    gate_pass_count: int = 0,
    user_win_prob: Optional[float] = None,
    market_win_prob: Optional[float] = None,
    odds_p_stop: Optional[float] = None,
    odds_p_target_first: Optional[float] = None,
    odds_bad_week_pct: Optional[float] = None,
    odds_book_marginal_usd: Optional[float] = None,
    odds_market_vs_model: Optional[float] = None,
    now_ms: Optional[int] = None,
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
) -> Dict[str, Any]:
    """Commit a pre-buy decision into the personal Decision Journal."""
    ac = str(asset_class or "").strip().lower()
    if ac not in VALID_ASSETS:
        raise ValueError("asset_class must be 'equity' or 'crypto'.")
    sym = str(symbol or "").strip().upper()
    if not sym or len(sym) > 20:
        raise ValueError("Enter a valid symbol.")
    d_raw = str(direction or "").strip().lower()
    d = "bull" if d_raw in ("bull", "long", "up", "buy") else "bear" if d_raw in ("bear", "short", "down", "sell") else ""
    if d not in VALID_DIRECTIONS:
        raise ValueError("direction must be bull/long or bear/short.")
    veh = normalize_journal_vehicle(vehicle)
    src = str(source or "my_idea").strip().lower()
    if src not in VALID_SOURCES:
        raise ValueError(f"source must be one of {', '.join(VALID_SOURCES)}.")
    tag = str(thesis_tag or "other").strip().lower()
    if tag not in VALID_THESIS_TAGS:
        tag = "other"
    conv = int(conviction)
    if conv not in (1, 2, 3):
        raise ValueError("conviction must be 1, 2, or 3.")
    th = str(thesis or "").strip()
    if len(th) < 3:
        raise ValueError("Write at least one short sentence stating your thesis.")
    if len(th) > 500:
        th = th[:500]
    epx = float(entry_px)
    risk = float(max_risk_usd)
    if not (math.isfinite(epx) and epx > 0.0):
        raise ValueError("entry_px must be a positive number.")
    if not (math.isfinite(risk) and risk > 0.0):
        raise ValueError("max_risk_usd must be a positive number.")

    m_norm = "live" if str(mode or "paper").strip().lower() == "live" else "paper"
    u_prob: Optional[float] = None
    if user_win_prob is not None:
        up = float(user_win_prob)
        if not (math.isfinite(up) and 0.0 <= up <= 1.0):
            raise ValueError("user_win_prob must be between 0 and 1.")
        u_prob = up
    m_prob: Optional[float] = None
    if market_win_prob is not None:
        mp = float(market_win_prob)
        if math.isfinite(mp) and 0.0 <= mp <= 1.0:
            m_prob = mp

    def _opt_finite(v: Optional[float]) -> Optional[float]:
        if v is None:
            return None
        fv = float(v)
        return fv if math.isfinite(fv) else None

    ts = int(now_ms if now_ms is not None else time.time() * 1000)
    g_cnt = max(0, min(4, int(gate_pass_count)))

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO decisions (
                created_ms, status, mode, asset_class, symbol, direction, vehicle, source,
                thesis_tag, conviction, thesis, entry_px, stop_px, target_px, exit_date,
                max_risk_usd, gate_verdict, gate_pass_count, user_win_prob, market_win_prob,
                odds_p_stop, odds_p_target_first, odds_bad_week_pct, odds_book_marginal_usd,
                odds_market_vs_model
            ) VALUES (?, 'open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts, m_norm, ac, sym, d, veh, src, tag, conv, th, epx,
                float(stop_px) if stop_px is not None else None,
                float(target_px) if target_px is not None else None,
                str(exit_date) if exit_date else None,
                risk, str(gate_verdict or ""), g_cnt, u_prob, m_prob,
                _opt_finite(odds_p_stop),
                _opt_finite(odds_p_target_first),
                _opt_finite(odds_bad_week_pct),
                _opt_finite(odds_book_marginal_usd),
                _opt_finite(odds_market_vs_model),
            ),
        )
        new_id = int(cur.lastrowid or 0)
        row = conn.execute("SELECT * FROM decisions WHERE id = ?", (new_id,)).fetchone()
        assert row is not None
        return _row_to_dict(row)


def close_decision(
    decision_id: int,
    *,
    pnl_usd: float,
    exit_px: Optional[float] = None,
    used_limit: bool = True,
    honored_stop: bool = True,
    honored_time: bool = True,
    chased_fomo: bool = False,
    lesson: str = "",
    now_ms: Optional[int] = None,
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
) -> Dict[str, Any]:
    """Close an open journal entry, recording both realized R and independent Process Score."""
    pnl = float(pnl_usd)
    if not math.isfinite(pnl):
        raise ValueError("pnl_usd must be a finite number.")
    ts = int(now_ms if now_ms is not None else time.time() * 1000)

    with _connect(db_path) as conn:
        row = conn.execute("SELECT * FROM decisions WHERE id = ?", (int(decision_id),)).fetchone()
        if row is None:
            raise ValueError(f"Decision #{decision_id} not found.")
        if row["status"] != "open":
            raise ValueError(f"Decision #{decision_id} is already closed.")

        risk = max(1e-6, float(row["max_risk_usd"]))
        r_mult = pnl / risk
        p_score = compute_process_score(
            gate_pass_count=int(row["gate_pass_count"] or 0),
            used_limit=bool(used_limit),
            honored_stop=bool(honored_stop),
            honored_time=bool(honored_time),
            chased_fomo=bool(chased_fomo),
        )
        conn.execute(
            """
            UPDATE decisions
               SET status = 'closed',
                   closed_ms = ?,
                   exit_px = ?,
                   pnl_usd = ?,
                   r_multiple = ?,
                   used_limit = ?,
                   honored_stop = ?,
                   honored_time = ?,
                   chased_fomo = ?,
                   process_score_pct = ?,
                   lesson = ?
             WHERE id = ?
            """,
            (
                ts,
                float(exit_px) if exit_px is not None else None,
                pnl,
                r_mult,
                int(bool(used_limit)),
                int(bool(honored_stop)),
                int(bool(honored_time)),
                int(bool(chased_fomo)),
                p_score,
                str(lesson or "").strip()[:400],
                int(decision_id),
            ),
        )
        updated = conn.execute("SELECT * FROM decisions WHERE id = ?", (int(decision_id),)).fetchone()
        assert updated is not None
        return _row_to_dict(updated)


def list_decisions(
    *,
    status: Optional[str] = None,
    limit: int = 200,
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
) -> List[Dict[str, Any]]:
    with _connect(db_path) as conn:
        if status in ("open", "closed"):
            rows = conn.execute(
                "SELECT * FROM decisions WHERE status = ? ORDER BY created_ms DESC LIMIT ?",
                (status, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM decisions ORDER BY created_ms DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        return [_row_to_dict(r) for r in rows]


def _group_stats(rows: Sequence[Mapping[str, Any]]) -> Dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {
            "n": 0, "win_rate": None, "avg_r": None, "profit_factor": None,
            "total_pnl_usd": 0.0, "avg_process_pct": None,
        }
    pnls = [float(r["pnl_usd"] or 0.0) for r in rows]
    rs = [float(r["r_multiple"] or 0.0) for r in rows]
    procs = [float(r["process_score_pct"]) for r in rows if r.get("process_score_pct") is not None]
    wins = sum(1 for p in pnls if p > 0.0)
    gross_win = sum(p for p in pnls if p > 0.0)
    gross_loss = abs(sum(p for p in pnls if p < 0.0))
    pf: Optional[float] = (gross_win / gross_loss) if gross_loss > 0.0 else (None if gross_win == 0.0 else 99.0)
    return {
        "n": n,
        "win_rate": wins / n,
        "avg_r": sum(rs) / n,
        "profit_factor": pf,
        "total_pnl_usd": sum(pnls),
        "avg_process_pct": (sum(procs) / len(procs)) if procs else None,
    }


def _breakdown(rows: Sequence[Mapping[str, Any]], key: str) -> List[Dict[str, Any]]:
    buckets: Dict[str, List[Mapping[str, Any]]] = {}
    for r in rows:
        k = str(r.get(key) if r.get(key) is not None else "unknown")
        buckets.setdefault(k, []).append(r)
    out = [{"key": k, **_group_stats(grp)} for k, grp in buckets.items()]
    out.sort(key=lambda x: (-int(x["n"]), str(x["key"])))
    return out


def compute_tilt_status(
    closed_rows: Optional[Sequence[Mapping[str, Any]]] = None,
    *,
    now_ms: Optional[int] = None,
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
) -> Dict[str, Any]:
    """Deterministic Tilt / Cooldown Circuit Breaker on recent discipline & 7-day realized drawdown.

    Triggers when EITHER:
      1. The last 2 closed trades both scored `< 60%` Process Score, OR
      2. Rolling 7-day realized drawdown reaches or exceeds `-3.0R`.
    Never hides data; explains clearly why and lets paper practice continue unrestricted.
    """
    rows = list(closed_rows) if closed_rows is not None else list_decisions(status="closed", limit=200, db_path=db_path)
    ts_now = int(now_ms if now_ms is not None else time.time() * 1000)

    def _close_ts(r: Mapping[str, Any]) -> int:
        return int(r.get("closed_ms") or r.get("created_ms") or 0)

    ordered = sorted(rows, key=_close_ts, reverse=True)
    last_two_procs: List[float] = [
        float(r["process_score_pct"])
        for r in ordered[:2]
        if r.get("process_score_pct") is not None and math.isfinite(float(r["process_score_pct"]))
    ]

    seven_days_ms = 7 * 86_400_000
    recent_7d = [r for r in ordered if _close_ts(r) >= ts_now - seven_days_ms]
    rolling_7d_r = sum(float(r.get("r_multiple") or 0.0) for r in recent_7d)

    reasons: List[str] = []
    if len(last_two_procs) >= 2 and all(p < TILT_PROCESS_MIN_PCT for p in last_two_procs):
        reasons.append(
            f"Last 2 closed trades scored {last_two_procs[0]:.0f}% and {last_two_procs[1]:.0f}% Process "
            f"(below {TILT_PROCESS_MIN_PCT:.0f}% threshold)."
        )
    if recent_7d and rolling_7d_r <= TILT_DRAWDOWN_7D_R:
        reasons.append(
            f"Rolling 7-day realized drawdown is {rolling_7d_r:+.2f}R across {len(recent_7d)} trade(s) "
            f"(breaches {TILT_DRAWDOWN_7D_R:+.1f}R cooldown limit)."
        )

    triggered = len(reasons) > 0
    severity = "cooldown" if len(reasons) >= 2 else ("warn" if len(reasons) == 1 else "none")
    return {
        "triggered": triggered,
        "severity": severity,
        "trigger_count": len(reasons),
        "reasons": reasons,
        "last_two_process_scores": last_two_procs,
        "rolling_7d_r": rolling_7d_r,
        "rolling_7d_count": len(recent_7d),
        "note": (
            "Cooldown active: pause live sizing and review discipline; paper practice remains unrestricted."
            if triggered
            else "No tilt or drawdown cooldown active."
        ),
    }


def _best_bucket(buckets: Sequence[Mapping[str, Any]]) -> Optional[Dict[str, Any]]:
    eligible = [b for b in buckets if b.get("avg_r") is not None and int(b.get("n") or 0) >= 3]
    provisional = False
    if not eligible:
        eligible = [b for b in buckets if b.get("avg_r") is not None and int(b.get("n") or 0) >= 1]
        provisional = True
    if not eligible:
        return None
    best = max(eligible, key=lambda b: (float(b["avg_r"]), int(b["n"])))
    return {
        "key": str(best["key"]),
        "n": int(best["n"]),
        "avg_r": float(best["avg_r"]),
        "win_rate": best.get("win_rate"),
        "avg_process_pct": best.get("avg_process_pct"),
        "provisional": provisional,
    }


def compute_proof_sprint(
    closed_rows: Sequence[Mapping[str, Any]],
    *,
    by_source: Sequence[Mapping[str, Any]],
    by_vehicle: Sequence[Mapping[str, Any]],
    target_trades: int = PROOF_SPRINT_TARGET_TRADES,
    target_process_pct: float = PROOF_SPRINT_TARGET_PROCESS_PCT,
) -> Dict[str, Any]:
    """30-Trade Proof Sprint readiness benchmark before scaling discretionary real-money size."""
    n_closed = len(closed_rows)
    n_paper = sum(1 for r in closed_rows if str(r.get("mode") or "paper").lower() == "paper")
    n_live = n_closed - n_paper
    procs = [float(r["process_score_pct"]) for r in closed_rows if r.get("process_score_pct") is not None]
    avg_proc: Optional[float] = (sum(procs) / len(procs)) if procs else None
    net_r = sum(float(r.get("r_multiple") or 0.0) for r in closed_rows)
    avg_r: Optional[float] = (net_r / n_closed) if n_closed > 0 else None

    trades_ready = n_closed >= target_trades
    process_ready = avg_proc is not None and avg_proc >= target_process_pct
    positive_r_ready = n_closed > 0 and net_r > 0.0
    ready_to_scale = trades_ready and process_ready and positive_r_ready

    if ready_to_scale:
        status = "READY_TO_SCALE"
        summary = (
            f"Proof Sprint passed ({n_closed}/{target_trades} closed, {avg_proc:.0f}% process, "
            f"{net_r:+.2f}R net). Disciplined baseline earned."
        )
    elif n_closed >= 3 and not process_ready:
        status = "PROCESS_REPAIR"
        summary = (
            f"{n_closed}/{target_trades} trades closed; average Process Score "
            f"({avg_proc:.0f}% vs {target_process_pct:.0f}% target) needs repair before scaling size."
            if avg_proc is not None
            else f"{n_closed}/{target_trades} trades closed."
        )
    else:
        status = "IN_PROGRESS"
        summary = (
            f"{n_closed}/{target_trades} closed trades logged toward your Proof Sprint benchmark "
            f"(target: >= {target_process_pct:.0f}% Process Score and positive net R)."
        )

    return {
        "target_trades": int(target_trades),
        "closed_trades": n_closed,
        "paper_closed_trades": n_paper,
        "live_closed_trades": n_live,
        "remaining_trades": max(0, int(target_trades) - n_closed),
        "progress_pct": min(100.0, (n_closed / max(1, int(target_trades))) * 100.0),
        "target_process_pct": float(target_process_pct),
        "avg_process_pct": avg_proc,
        "net_realized_r": net_r,
        "avg_r": avg_r,
        "trades_ready": trades_ready,
        "process_ready": process_ready,
        "positive_r_ready": positive_r_ready,
        "ready_to_scale": ready_to_scale,
        "status": status,
        "best_source": _best_bucket(by_source),
        "best_vehicle": _best_bucket(by_vehicle),
        "summary": summary,
    }


def mark_open_decisions(
    open_rows: Sequence[Mapping[str, Any]],
    *,
    equity_marks: Optional[Mapping[str, Tuple[float, Optional[str]]]] = None,
    crypto_marks: Optional[Mapping[str, Tuple[float, Optional[str], str]]] = None,
    earnings_days_by_symbol: Optional[Mapping[str, Optional[int]]] = None,
    crypto_macro_posture: Optional[str] = None,
    today: Optional[dt.date] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Auto-mark open journal positions against latest prices and emit deterministic Action Required alerts."""
    eq_map = dict(equity_marks) if equity_marks else {}
    cr_map = dict(crypto_marks) if crypto_marks else {}
    earn_map = dict(earnings_days_by_symbol) if earnings_days_by_symbol else {}
    ref_day = today or dt.date.today()

    marked: List[Dict[str, Any]] = []
    all_alerts: List[Dict[str, Any]] = []

    for orig in open_rows:
        row = dict(orig)
        did = int(row.get("id") or 0)
        ac = str(row.get("asset_class") or "").lower()
        sym = str(row.get("symbol") or "").upper()
        direction = str(row.get("direction") or "bull").lower()
        sign = 1.0 if direction == "bull" else -1.0
        entry_px = float(row.get("entry_px") or 0.0)
        stop_px = float(row["stop_px"]) if row.get("stop_px") not in (None, "") else None
        target_px = float(row["target_px"]) if row.get("target_px") not in (None, "") else None
        max_risk = float(row.get("max_risk_usd") or 0.0)
        veh = str(row.get("vehicle") or "other").lower()
        exit_date_s = str(row.get("exit_date") or "")[:10]

        mark_px: Optional[float] = None
        mark_as_of: Optional[str] = None
        mark_source = "unavailable"
        if ac == "equity" and sym in eq_map:
            px_v, d_v = eq_map[sym]
            if math.isfinite(px_v) and px_v > 0.0:
                mark_px, mark_as_of, mark_source = float(px_v), d_v, "equity_ohlcv"
        elif ac == "crypto" and sym in cr_map:
            px_v, d_v, src_v = cr_map[sym]
            if math.isfinite(px_v) and px_v > 0.0:
                mark_px, mark_as_of, mark_source = float(px_v), d_v, str(src_v)

        live_r: Optional[float] = None
        unrealized_usd: Optional[float] = None
        move_pct: Optional[float] = None
        dist_stop: Optional[float] = None
        dist_tgt: Optional[float] = None
        mark_basis = "unavailable"

        if mark_px is not None and entry_px > 0.0:
            move_pct = sign * (mark_px / entry_px - 1.0)
            if stop_px is not None and stop_px > 0.0 and abs(entry_px - stop_px) > 1e-12:
                dist_stop = sign * (mark_px - stop_px) / mark_px
                raw_r = sign * (mark_px - entry_px) / abs(entry_px - stop_px)
                is_opt = veh in ("long_option_90d", "debit_vertical", "credit_spread", "deribit_option")
                if is_opt:
                    # Honest underlying-R proxy capped at defined option loss (-1.0R)
                    live_r = max(-1.0, raw_r)
                    mark_basis = "underlying_r_proxy"
                else:
                    live_r = raw_r
                    mark_basis = "r_multiple_from_stop"
                if max_risk > 0.0:
                    unrealized_usd = live_r * max_risk
            else:
                mark_basis = "price_move_only"
            if target_px is not None and target_px > 0.0:
                dist_tgt = sign * (target_px - mark_px) / mark_px

        days_to_exit: Optional[int] = None
        if len(exit_date_s) == 10:
            try:
                days_to_exit = int((dt.date.fromisoformat(exit_date_s) - ref_day).days)
            except ValueError:
                days_to_exit = None

        earn_days = earn_map.get(sym) if ac == "equity" else None
        pos_alerts: List[Dict[str, Any]] = []

        def _add_alert(code: str, severity: str, label: str, detail: str) -> None:
            al = {
                "decision_id": did,
                "symbol": sym,
                "asset_class": ac,
                "direction": direction,
                "code": code,
                "severity": severity,
                "label": label,
                "detail": detail,
            }
            pos_alerts.append(al)
            all_alerts.append(al)

        if dist_stop is not None and dist_stop <= 0.0:
            _add_alert(
                "STOP_HIT",
                "CRITICAL",
                "STOP HIT",
                f"{sym} mark {mark_px:.4g} crossed invalidation stop {stop_px:.4g}." if (mark_px and stop_px) else f"{sym} hit stop.",
            )
        elif dist_stop is not None and dist_stop <= NEAR_STOP_WARN_PCT:
            _add_alert(
                "NEAR_STOP",
                "WARN",
                f"NEAR STOP ({dist_stop * 100:.1f}%)",
                f"{sym} sits only {dist_stop * 100:.2f}% away from stop {stop_px:.4g}." if stop_px else f"{sym} near stop.",
            )

        if days_to_exit is not None and days_to_exit <= 0:
            _add_alert(
                "TIME_EXIT_DUE",
                "CRITICAL" if days_to_exit < 0 else "WARN",
                "TIME EXIT DUE",
                f"{sym} exit clock ({exit_date_s}) is {'overdue by ' + str(abs(days_to_exit)) + 'd' if days_to_exit < 0 else 'due today'}.",
            )

        if (dist_tgt is not None and dist_tgt <= 0.0) or (live_r is not None and live_r >= 2.0):
            r_str = f"{live_r:+.2f}R" if live_r is not None else "target reached"
            _add_alert(
                "TARGET_HIT",
                "INFO",
                "TARGET HIT (+2R TRAIL CHECK)",
                f"{sym} reached profit target / trail check ({r_str}). Consider locking gains or trailing stop.",
            )

        if ac == "equity" and earn_days is not None and 0 <= int(earn_days) < EARNINGS_ALERT_DAYS:
            _add_alert(
                "EARNINGS_SOON",
                "CRITICAL",
                f"EARNINGS < 5D ({int(earn_days)}d)",
                f"{sym} reports earnings in {int(earn_days)} day(s) — binary gap & IV-crush risk.",
            )

        if ac == "crypto" and str(crypto_macro_posture or "").upper() == "HEDGED_ONLY":
            _add_alert(
                "MACRO_HEDGED_ONLY",
                "WARN",
                "MACRO FLIPPED HEDGED_ONLY",
                f"Crypto macro throttle flipped to HEDGED_ONLY while {sym} {direction} is open.",
            )

        row["mark_px"] = mark_px
        row["mark_as_of"] = mark_as_of
        row["mark_source"] = mark_source
        row["mark_basis"] = mark_basis
        row["move_pct"] = move_pct
        row["live_r"] = live_r
        row["unrealized_usd"] = unrealized_usd
        row["dist_to_stop_pct"] = dist_stop
        row["dist_to_target_pct"] = dist_tgt
        row["days_to_exit"] = days_to_exit
        row["earnings_days"] = earn_days
        row["alerts"] = pos_alerts
        marked.append(row)

    sev_rank = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    all_alerts.sort(key=lambda a: (sev_rank.get(str(a["severity"]), 3), str(a["symbol"]), int(a["decision_id"])))
    return marked, all_alerts


def compute_scorecard(
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
    *,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute full Personal Process & Edge Scorecard, Brier calibration, Tilt breaker & Proof Sprint."""
    open_rows = list_decisions(status="open", limit=200, db_path=db_path)
    closed = list_decisions(status="closed", limit=1000, db_path=db_path)

    overall = _group_stats(closed)
    winners = [r for r in closed if float(r.get("pnl_usd") or 0.0) > 0.0]
    losers = [r for r in closed if float(r.get("pnl_usd") or 0.0) <= 0.0]
    win_proc = _group_stats(winners)["avg_process_pct"]
    loss_proc = _group_stats(losers)["avg_process_pct"]
    good_proc_losses = sum(
        1 for r in losers if r.get("process_score_pct") is not None and float(r["process_score_pct"]) >= 75.0
    )

    # Brier Score probability calibration
    cal_rows = [r for r in closed if r.get("user_win_prob") is not None]
    n_cal = len(cal_rows)
    user_brier: Optional[float] = None
    market_brier: Optional[float] = None
    if n_cal > 0:
        user_brier = sum(
            (float(r["user_win_prob"]) - (1.0 if float(r["pnl_usd"] or 0.0) > 0.0 else 0.0)) ** 2
            for r in cal_rows
        ) / n_cal
        both = [r for r in cal_rows if r.get("market_win_prob") is not None]
        if both:
            market_brier = sum(
                (float(r["market_win_prob"]) - (1.0 if float(r["pnl_usd"] or 0.0) > 0.0 else 0.0)) ** 2
                for r in both
            ) / len(both)

    by_source = _breakdown(closed, "source")
    by_vehicle = _breakdown(closed, "vehicle")
    tilt = compute_tilt_status(closed, now_ms=now_ms, db_path=db_path)
    sprint = compute_proof_sprint(closed, by_source=by_source, by_vehicle=by_vehicle)

    return {
        "open_count": len(open_rows),
        "closed_count": len(closed),
        "overall": overall,
        "process": {
            "avg_all_pct": overall["avg_process_pct"],
            "avg_winners_pct": win_proc,
            "avg_losers_pct": loss_proc,
            "disciplined_losses": good_proc_losses,
        },
        "calibration": {
            "n_calibrated": n_cal,
            "min_n": CALIBRATION_MIN_N,
            "ready": n_cal >= CALIBRATION_MIN_N,
            "user_brier": user_brier,
            "market_brier": market_brier,
            "baseline_coinflip_brier": 0.25,
            "note": (
                f"Lower Brier score is better (0.25 = blind 50/50). Need {CALIBRATION_MIN_N} closed "
                "predictions before drawing conclusions."
            ),
        },
        "tilt_status": tilt,
        "proof_sprint": sprint,
        "by_source": by_source,
        "by_conviction": _breakdown(closed, "conviction"),
        "by_thesis_tag": _breakdown(closed, "thesis_tag"),
        "by_vehicle": by_vehicle,
        "by_asset_class": _breakdown(closed, "asset_class"),
    }


__all__ = [
    "CALIBRATION_MIN_N",
    "DEFAULT_JOURNAL_DB_PATH",
    "EARNINGS_ALERT_DAYS",
    "NEAR_STOP_WARN_PCT",
    "PROOF_SPRINT_TARGET_PROCESS_PCT",
    "PROOF_SPRINT_TARGET_TRADES",
    "TILT_DRAWDOWN_7D_R",
    "TILT_PROCESS_MIN_PCT",
    "VALID_ASSETS",
    "VALID_DIRECTIONS",
    "VALID_SOURCES",
    "VALID_THESIS_TAGS",
    "VALID_VEHICLES",
    "close_decision",
    "compute_process_score",
    "compute_proof_sprint",
    "compute_scorecard",
    "compute_tilt_status",
    "init_journal",
    "list_decisions",
    "log_decision",
    "mark_open_decisions",
]
