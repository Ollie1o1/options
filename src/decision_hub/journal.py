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
    "trend", "pullback", "catalyst", "policy_macro", "post_catalyst_drift",
    "carry", "skew_vol", "mean_reversion", "hedge", "value", "other",
)
VALID_THESIS_TYPES: Tuple[str, ...] = (
    "policy_macro", "vol_mispricing", "post_catalyst_drift", "crypto_crowding",
    "trend_pullback", "earnings_catalyst", "custom",
)
OPTION_JOURNAL_VEHICLES: frozenset[str] = frozenset({
    "long_option", "long_option_90d", "debit_vertical", "bull_put_spread", "credit_spread", "deribit_option",
})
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

_THESIS_MIGRATION_COLS: Tuple[Tuple[str, str], ...] = (
    ("thesis_type", "TEXT"),
    ("invalidation_note", "TEXT"),
    ("counter_thesis", "TEXT"),
    ("regime_at_entry", "TEXT"),
    ("catalyst_trigger", "TEXT"),
    ("underlying_exit_px", "REAL"),
    ("thesis_right", "INTEGER"),
    ("vehicle_grade", "TEXT"),
    ("auto_exit", "INTEGER"),       # 1: `paper_exits.close_due` closes it at its stop or exit date; NULL on older rows
)

# What a rule can price after entry: no option, because the journal does not store the contract.
AUTO_EXIT_VEHICLES: frozenset[str] = frozenset({"shares", "spot_1x", "hl_perp"})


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
        for col, ctype in (*_ODDS_MIGRATION_COLS, *_THESIS_MIGRATION_COLS):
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


def grade_thesis_vs_vehicle(
    *,
    direction: str,
    entry_px: float,
    underlying_exit_px: Optional[float],
    pnl_usd: float,
    r_multiple: float,
) -> Tuple[Optional[int], str]:
    """Separate directional thesis accuracy from option/crypto vehicle execution.

    Returns ``(thesis_right, vehicle_grade)`` where ``thesis_right`` is 1 (moved in thesis
    direction >= 0.25%), 0 (moved against >= 0.25%), or None (flat/ungraded).
    """
    if underlying_exit_px is None or not math.isfinite(underlying_exit_px) or underlying_exit_px <= 0.0:
        return None, "UNGRADED"
    if not math.isfinite(entry_px) or entry_px <= 0.0:
        return None, "UNGRADED"
    sign = 1.0 if str(direction or "bull").strip().lower() in ("bull", "long") else -1.0
    move = sign * (float(underlying_exit_px) / float(entry_px) - 1.0)
    if move >= 0.0025:
        thesis_right: Optional[int] = 1
    elif move <= -0.0025:
        thesis_right = 0
    else:
        thesis_right = None

    if thesis_right == 1:
        return 1, ("CAPTURED_EDGE" if pnl_usd > 0.0 else "VEHICLE_LEAK")
    if thesis_right == 0:
        return 0, ("PROTECTED_DOWNSIDE" if r_multiple >= -1.05 else "RISK_OVERSHOOT")
    return None, ("VOL_CARRY_WIN" if pnl_usd > 0.0 else "THETA_DRAG")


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
    thesis_type: Optional[str] = None,
    invalidation_note: Optional[str] = None,
    counter_thesis: Optional[str] = None,
    regime_at_entry: Optional[str] = None,
    catalyst_trigger: Optional[str] = None,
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

    t_type_raw = str(thesis_type or "").strip().lower()
    t_type: Optional[str] = t_type_raw if t_type_raw in VALID_THESIS_TYPES else (
        "policy_macro" if tag == "policy_macro" else (
            "post_catalyst_drift" if tag == "post_catalyst_drift" else (
                "vol_mispricing" if tag == "skew_vol" else (
                    "trend_pullback" if tag in ("trend", "pullback") else (
                        "earnings_catalyst" if tag == "catalyst" else (
                            "crypto_crowding" if (ac == "crypto" and tag == "carry") else ("custom" if t_type_raw else None)
                        )
                    )
                )
            )
        )
    )
    inv_txt = str(invalidation_note or "").strip()[:300] or None
    cnt_txt = str(counter_thesis or "").strip()[:300] or None
    reg_txt = str(regime_at_entry or "").strip()[:60] or None
    cat_txt = str(catalyst_trigger or "").strip()[:160] or None
    stop_ok = stop_px is not None and float(stop_px) > 0 and (float(stop_px) < epx if d == "bull" else float(stop_px) > epx)
    auto = 1 if (m_norm == "paper" and veh in AUTO_EXIT_VEHICLES and stop_ok) else None

    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO decisions (
                created_ms, status, mode, asset_class, symbol, direction, vehicle, source,
                thesis_tag, conviction, thesis, entry_px, stop_px, target_px, exit_date,
                max_risk_usd, gate_verdict, gate_pass_count, user_win_prob, market_win_prob,
                odds_p_stop, odds_p_target_first, odds_bad_week_pct, odds_book_marginal_usd,
                odds_market_vs_model, thesis_type, invalidation_note, counter_thesis,
                regime_at_entry, catalyst_trigger, auto_exit
            ) VALUES (?, 'open', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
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
                t_type, inv_txt, cnt_txt, reg_txt, cat_txt, auto,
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
    underlying_exit_px: Optional[float] = None,
    used_limit: bool = True,
    honored_stop: bool = True,
    honored_time: bool = True,
    chased_fomo: bool = False,
    lesson: str = "",
    now_ms: Optional[int] = None,
    db_path: str = DEFAULT_JOURNAL_DB_PATH,
) -> Dict[str, Any]:
    """Close an open journal entry, recording realized R, Process Score, and Thesis-vs-Vehicle grade."""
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
        epx = float(row["entry_px"] or 0.0)
        veh = str(row["vehicle"] or "other").lower()
        u_exit: Optional[float] = None
        if underlying_exit_px is not None:
            fv = float(underlying_exit_px)
            if math.isfinite(fv) and fv > 0.0:
                u_exit = fv
        elif exit_px is not None:
            fv = float(exit_px)
            if math.isfinite(fv) and fv > 0.0:
                if veh not in OPTION_JOURNAL_VEHICLES:
                    u_exit = fv
                elif epx > 0.0 and (0.4 * epx <= fv <= 2.5 * epx):
                    # Option close passed the underlying spot mark directly (e.g. "Close at Mark")
                    u_exit = fv
        thesis_right, veh_grade = grade_thesis_vs_vehicle(
            direction=str(row["direction"] or "bull"),
            entry_px=epx,
            underlying_exit_px=u_exit,
            pnl_usd=pnl,
            r_multiple=r_mult,
        )
        conn.execute(
            """
            UPDATE decisions
               SET status = 'closed',
                   closed_ms = ?,
                   exit_px = ?,
                   underlying_exit_px = ?,
                   thesis_right = ?,
                   vehicle_grade = ?,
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
                u_exit,
                thesis_right,
                veh_grade,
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


def crypto_marks_from_desk(desk: Any, symbols: Sequence[str]) -> Dict[str, Tuple[float, Optional[str], str]]:
    """Latest price per coin: the desk's last scan, else its newest stored daily close. Coins with neither are left out."""
    from src.crypto_desk.db import load_perp_candles

    marks: Dict[str, Tuple[float, Optional[str], str]] = {}
    snap = desk.last if desk is not None else None
    if snap is not None:
        snap_iso = dt.datetime.fromtimestamp(snap.asof_ms / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%MZ")
        for sym in symbols:
            asset = snap.assets.get(sym)
            if asset is not None and asset.mark_px > 0.0:
                marks[sym] = (float(asset.mark_px), snap_iso, "crypto_live")
    if desk is None:
        return marks
    for sym in symbols:
        if sym in marks:
            continue
        try:
            df = load_perp_candles(sym, "1d", limit=2, db_path=desk.market_db)
            if df.empty:
                continue
            last_c, last_t = float(df["close"].iloc[-1]), int(df["open_time_ms"].iloc[-1])
            if math.isfinite(last_c) and last_c > 0.0:
                iso = dt.datetime.fromtimestamp(last_t / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d")
                marks[sym] = (last_c, iso, "crypto_cached")
        except Exception:
            continue
    return marks


def crypto_position_alerts(desk: Any, *, db_path: str = DEFAULT_JOURNAL_DB_PATH,
                           today: Optional[dt.date] = None) -> List[Dict[str, Any]]:
    """Stop, target and exit-date alerts for the open crypto rows of the decision journal, as `/decide` shows them."""
    rows = [r for r in list_decisions(status="open", db_path=db_path) if str(r.get("asset_class") or "").lower() == "crypto"]
    if not rows:
        return []
    marks = crypto_marks_from_desk(desk, sorted({str(r["symbol"]).upper() for r in rows}))
    return mark_open_decisions(rows, crypto_marks=marks, today=today or dt.datetime.now(dt.timezone.utc).date())[1]


def mark_open_decisions(
    open_rows: Sequence[Mapping[str, Any]],
    *,
    equity_marks: Optional[Mapping[str, Tuple[float, Optional[str]]]] = None,
    crypto_marks: Optional[Mapping[str, Tuple[float, Optional[str], str]]] = None,
    earnings_days_by_symbol: Optional[Mapping[str, Optional[int]]] = None,
    crypto_macro_posture: Optional[str] = None,
    current_regime_posture: Optional[str] = None,
    policy_markets: Optional[Sequence[Mapping[str, Any]]] = None,
    crypto_funding_by_coin: Optional[Mapping[str, float]] = None,
    symbol_iv_ratio_by_ticker: Optional[Mapping[str, float]] = None,
    today: Optional[dt.date] = None,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Auto-mark open journal positions against latest prices and emit Action Required + Thesis Health alerts."""
    eq_map = dict(equity_marks) if equity_marks else {}
    cr_map = dict(crypto_marks) if crypto_marks else {}
    earn_map = dict(earnings_days_by_symbol) if earnings_days_by_symbol else {}
    fund_map = {str(k).upper(): float(v) for k, v in (crypto_funding_by_coin or {}).items() if v is not None}
    iv_map = {str(k).upper(): float(v) for k, v in (symbol_iv_ratio_by_ticker or {}).items() if v is not None}
    pm_list = list(policy_markets or ())
    cur_reg = str(current_regime_posture or "").upper().strip()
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
                if veh in OPTION_JOURNAL_VEHICLES:
                    # The row holds the share price, not the option's, so the trade has no P&L here. Scaling the share
                    # move by the money at risk showed a put spread up $1,045 that can never earn more than its $480.
                    mark_basis = "option_not_priced"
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
                "title": label,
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

        # ── Active Post-Entry Thesis Health & Invalidation Monitor ──────────
        entry_reg = str(row.get("regime_at_entry") or "").upper().strip()
        if (
            cur_reg in ("EVENT_SHOCK_BACKWARDATION", "MACRO_HEADWIND_DEFENSIVE")
            and entry_reg in ("RISK_ON_QUIET", "TREND_ELEVATED_VOL")
            and direction == "bull"
        ):
            _add_alert(
                "REGIME_FLIP",
                "CRITICAL" if cur_reg == "EVENT_SHOCK_BACKWARDATION" else "WARN",
                f"REGIME FLIPPED ({cur_reg.replace('_', ' ')})",
                f"{sym} bull entered in {entry_reg.replace('_', ' ')} but cross-asset regime flipped to "
                f"{cur_reg.replace('_', ' ')} — tighten stop or trim size before stop gets gapped.",
            )

        t_type = str(row.get("thesis_type") or "").lower().strip()
        cat_trig = str(row.get("catalyst_trigger") or "").lower()
        thesis_txt = str(row.get("thesis") or "").lower()
        if pm_list and (t_type == "policy_macro" or "policy" in cat_trig or "tariff" in thesis_txt or "fed" in thesis_txt):
            for pm in pm_list:
                raw_sh = pm.get("shift_24h_pts")
                if raw_sh is None:
                    continue
                try:
                    sh = float(raw_sh)
                except (TypeError, ValueError):
                    continue
                if abs(sh) < 10.0:
                    continue
                q_low = str(pm.get("question") or "").lower()
                pm_theme = str(pm.get("theme") or "").lower()
                matched = (
                    (pm_theme and pm_theme.replace("_", " ") in (cat_trig + " " + thesis_txt))
                    or ("tariff" in q_low and ("tariff" in cat_trig or "tariff" in thesis_txt or sym in ("FXI", "EEM", "SMH", "XLI")))
                    or ("fed" in q_low and ("fed" in cat_trig or "rate" in thesis_txt or sym in ("TLT", "QQQ", "SPY")))
                    or ("crypto" in q_low or "sec" in q_low or "bitcoin" in q_low) and ac == "crypto"
                )
                if matched:
                    _add_alert(
                        "CATALYST_ODDS_REVERSED",
                        "WARN",
                        f"POLICY ODDS MOVED ({sh:+.0f}pt)",
                        f"Linked Polymarket contract \"{str(pm.get('question') or '')[:70]}\" shifted {sh:+.1f} pts in 24h "
                        "— verify whether original thesis catalyst still holds.",
                    )
                    break

        if ac == "crypto" and direction == "bull" and sym in fund_map:
            f_apr = fund_map[sym]
            if f_apr >= 35.0 and live_r is not None and live_r >= 1.2:
                _add_alert(
                    "CROWDING_TAKE_PROFIT",
                    "WARN",
                    f"CROWDED FUNDING ({f_apr:+.0f}% APR)",
                    f"{sym} long is up {live_r:+.2f}R while perp funding spiked to {f_apr:+.1f}% APR — "
                    "crowd is chasing; scale out 50% or tighten trail stop.",
                )

        if veh in OPTION_JOURNAL_VEHICLES:
            if days_to_exit is not None and 1 <= days_to_exit <= 5:
                _add_alert(
                    "OPTION_21DTE_ROLL",
                    "WARN",
                    f"ROLL / EXIT CHECK ({days_to_exit}d)",
                    f"{sym} {veh.replace('_', ' ')} has {days_to_exit}d left to exit clock — roll or close before gamma/theta accelerates.",
                )
            entry_mvm = row.get("odds_market_vs_model")
            if (
                veh in ("long_option", "long_option_90d", "debit_vertical", "deribit_option")
                and entry_mvm is not None
                and float(entry_mvm) >= 1.25
                and sym in iv_map
                and iv_map[sym] <= float(entry_mvm) * 0.75
            ):
                _add_alert(
                    "VOL_CRUSH_CHECK",
                    "WARN",
                    f"IV CRUSH ({iv_map[sym]:.2f}x vs {float(entry_mvm):.2f}x)",
                    f"{sym} implied/realized vol compressed from {float(entry_mvm):.2f}x at entry to {iv_map[sym]:.2f}x — "
                    "verify directional follow-through vs IV drag.",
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
    by_thesis_type = _breakdown(
        [r for r in closed if r.get("thesis_type")],
        "thesis_type",
    )

    # Two-layer Thesis Accuracy vs Vehicle Execution scorecard
    grade_counts: Dict[str, int] = {}
    graded_rows: List[Mapping[str, Any]] = []
    dir_rows: List[Mapping[str, Any]] = []
    right_rows: List[Mapping[str, Any]] = []
    leak_rows: List[Mapping[str, Any]] = []
    for r in closed:
        vg = str(r.get("vehicle_grade") or "UNGRADED")
        if vg == "UNGRADED" and r.get("underlying_exit_px") is not None:
            tr_c, vg = grade_thesis_vs_vehicle(
                direction=str(r.get("direction") or "bull"),
                entry_px=float(r.get("entry_px") or 0.0),
                underlying_exit_px=float(r["underlying_exit_px"]),
                pnl_usd=float(r.get("pnl_usd") or 0.0),
                r_multiple=float(r.get("r_multiple") or 0.0),
            )
        else:
            tr_c = r.get("thesis_right")
        if vg and vg != "UNGRADED":
            grade_counts[vg] = grade_counts.get(vg, 0) + 1
            graded_rows.append(r)
        if tr_c in (0, 1):
            dir_rows.append(r)
            if tr_c == 1:
                right_rows.append(r)
                if float(r.get("pnl_usd") or 0.0) <= 0.0:
                    leak_rows.append(r)

    n_graded = len(graded_rows)
    n_dir = len(dir_rows)
    n_right = len(right_rows)
    thesis_hit_rate: Optional[float] = (n_right / n_dir) if n_dir > 0 else None
    capture_rate_when_right: Optional[float] = (
        sum(1 for r in right_rows if float(r.get("pnl_usd") or 0.0) > 0.0) / n_right
        if n_right > 0 else None
    )
    vehicle_leak_usd = round(sum(float(r.get("pnl_usd") or 0.0) for r in leak_rows), 2)
    risk_overshoot_count = int(grade_counts.get("RISK_OVERSHOOT", 0))

    if n_graded == 0:
        tv_diag = (
            "Record underlying exit prices on closed trades to separate whether profit leaks come "
            "from directional thesis accuracy or from option/crypto vehicle drag (IV crush, DTE, stops, funding)."
        )
    elif len(leak_rows) > 0:
        tv_diag = (
            f"Direction hit {thesis_hit_rate * 100:.0f}% ({n_right}/{n_dir}), but {len(leak_rows)} right-direction "
            f"trade(s) leaked ${abs(vehicle_leak_usd):,.0f} to vehicle drag (IV crush / DTE / stop-in-noise / funding). "
            "Switch directional plays to 60-90d debit verticals or spot with noise-safe stops."
            if thesis_hit_rate is not None else
            f"{len(leak_rows)} right-direction trade(s) leaked ${abs(vehicle_leak_usd):,.0f} to vehicle drag."
        )
    elif risk_overshoot_count > 0:
        tv_diag = (
            f"{risk_overshoot_count} losing trade(s) exceeded planned 1R risk — tighten stop-limit collars "
            "and use defined-risk spreads before binary catalysts."
        )
    elif thesis_hit_rate is not None and thesis_hit_rate < 0.45 and n_dir >= 5:
        tv_diag = (
            f"Vehicle execution is clean ({(capture_rate_when_right or 0.0) * 100:.0f}% capture when right), "
            f"but thesis direction hit only {thesis_hit_rate * 100:.0f}% ({n_right}/{n_dir}) — tighten entry triggers."
        )
    else:
        tv_diag = (
            f"Clean alignment across {n_graded} graded trade(s): direction hit "
            f"{(thesis_hit_rate * 100):.0f}% ({n_right}/{n_dir}) with "
            f"{(capture_rate_when_right * 100):.0f}% vehicle capture when right."
            if (thesis_hit_rate is not None and capture_rate_when_right is not None)
            else f"{n_graded} graded trade(s) recorded."
        )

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
        "thesis_vs_vehicle": {
            "n_graded": n_graded,
            "n_directional": n_dir,
            "n_right": n_right,
            "thesis_hit_rate": thesis_hit_rate,
            "capture_rate_when_right": capture_rate_when_right,
            "vehicle_leak_count": len(leak_rows),
            "vehicle_leak_usd": vehicle_leak_usd,
            "risk_overshoot_count": risk_overshoot_count,
            "grade_counts": grade_counts,
            "by_thesis_type": by_thesis_type,
            "diagnostic": tv_diag,
        },
        "tilt_status": tilt,
        "proof_sprint": sprint,
        "by_source": by_source,
        "by_conviction": _breakdown(closed, "conviction"),
        "by_thesis_tag": _breakdown(closed, "thesis_tag"),
        "by_thesis_type": by_thesis_type,
        "by_vehicle": by_vehicle,
        "by_asset_class": _breakdown(closed, "asset_class"),
    }


__all__ = [
    "CALIBRATION_MIN_N",
    "DEFAULT_JOURNAL_DB_PATH",
    "EARNINGS_ALERT_DAYS",
    "NEAR_STOP_WARN_PCT",
    "OPTION_JOURNAL_VEHICLES",
    "PROOF_SPRINT_TARGET_PROCESS_PCT",
    "PROOF_SPRINT_TARGET_TRADES",
    "TILT_DRAWDOWN_7D_R",
    "TILT_PROCESS_MIN_PCT",
    "VALID_ASSETS",
    "VALID_DIRECTIONS",
    "VALID_SOURCES",
    "VALID_THESIS_TAGS",
    "VALID_THESIS_TYPES",
    "VALID_VEHICLES",
    "close_decision",
    "compute_process_score",
    "compute_proof_sprint",
    "compute_scorecard",
    "compute_tilt_status",
    "crypto_marks_from_desk",
    "crypto_position_alerts",
    "grade_thesis_vs_vehicle",
    "init_journal",
    "list_decisions",
    "log_decision",
    "mark_open_decisions",
]
