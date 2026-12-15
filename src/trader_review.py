"""Weekly Automated Quant Review & Behavioral Tilt Guard across Options/Equities and Crypto Desks.

Read-only analytics (`?mode=ro` on all SQLite DBs; NEVER reads locked forward-study books such as
`shadow`, `coin_calls`, `pick_log.db`, `lens_forward.db`, etc.):
  1. Process vs Outcome 2x2 Matrix (Deserved Win, Disciplined Loss, Lucky Win, Self-Inflicted Loss)
  2. Post-Loss Tilt Detector (trades/plans opened within 4 hours of a closed loss)
  3. Chart Read Adherence vs Override P&L (using Phase 1 `chart_read_stance`)
  4. `BREAKS` Stop-Trap Violation Count (plans & replay reps placed on BREAKS levels)
  5. `BROKE_RULES` Dollar Cost across picks, options, crypto paper, and decision journal
  6. Soft Cooldown Guard (`>= 2` consecutive losses OR `> 50%` daily loss limit utilization)
     surfaced as an optional confirmation banner on `/desk` and `/crypto` staging modals.
  7. Mastery Flywheel: weekly and cumulative counts toward the personal calibration milestones (20 filled O1
     orders, 50 blind replay reps, the share of desk plans/picks carrying a thesis). Counts only.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.crypto_desk.profile import DEFAULT_CRYPTO_PROFILE_PATH, load_crypto_profile
from src.fill_experiment import DEFAULT_FILLS_DB, O1_MIN_FILLS, is_o1_structure
from src.own_picks import OWN_PICKS_DB
from src.paths import repo_path
from src.profile import DEFAULT_PROFILE_PATH, load_profile

TILT_WINDOW_MS: int = 4 * 3_600 * 1_000          # 4 hours after a closed loss
COOLDOWN_CONSEC_LOSSES: int = 2
COOLDOWN_DAILY_LOSS_UTIL_PCT: float = 50.0

_BAD_PROCESS_TAGS: frozenset[str] = frozenset({
    "BROKE_RULES", "BAD_FILL", "LATE_ENTRY", "OVERSIZED", "EXITED_EARLY", "FOMO",
})
_BROKE_RULES_TAGS: frozenset[str] = frozenset({
    "BROKE_RULES", "OVERSIZED", "LATE_ENTRY",
})
_BULL_STANCE_TOKENS: Tuple[str, ...] = ("BULL", "LONG", "UPTREND", "BUY", "FAVOR", "ACCUMULAT", "PULLBACK")
_BEAR_STANCE_TOKENS: Tuple[str, ...] = ("BEAR", "SHORT", "DOWNTREND", "SELL", "AVOID", "DISTRIBUT")
_STAND_ASIDE_TOKENS: Tuple[str, ...] = ("CHOP", "STAND ASIDE", "PASS", "WAIT", "NO TRADE", "NEUTRAL", "AVOID")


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


def _resolve(path: str) -> str:
    p = Path(path)
    return str(p) if p.is_absolute() else repo_path(path)


def _safe_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_ts_ms(raw: Any, *, end_of_day: bool = False) -> Optional[int]:
    """Parse integer epoch ms/sec or ISO date/datetime string into UTC epoch ms."""
    if raw is None or raw == "":
        return None
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        f = float(raw)
        if not math.isfinite(f) or f <= 0:
            return None
        return int(f if f > 1e11 else f * 1000.0)
    s = str(raw).strip()
    if not s:
        return None
    try:
        if len(s) == 10 and s[4] == "-" and s[7] == "-":
            d = dt.date.fromisoformat(s)
            t = dt.time(20, 0) if end_of_day else dt.time(14, 30)
            return int(dt.datetime.combine(d, t, tzinfo=dt.timezone.utc).timestamp() * 1000)
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return int(parsed.timestamp() * 1000)
    except ValueError:
        return None


def classify_chart_read_adherence(direction: str, stance: str) -> str:
    """Classify a trade as `'adhered'`, `'overridden'`, or `'untagged'` against `chart_read_stance`."""
    st = str(stance or "").strip().upper()
    if not st:
        return "untagged"
    d = str(direction or "").strip().upper()
    is_bull = d in ("LONG", "BULL", "BUY", "CALL", "BULL_PUT")
    is_bear = d in ("SHORT", "BEAR", "SELL", "PUT", "BEAR_CALL")

    if any(tok in st for tok in _STAND_ASIDE_TOKENS):
        return "overridden"
    has_bull = any(tok in st for tok in _BULL_STANCE_TOKENS)
    has_bear = any(tok in st for tok in _BEAR_STANCE_TOKENS)
    if is_bull:
        if has_bear and not has_bull:
            return "overridden"
        if has_bull:
            return "adhered"
    if is_bear:
        if has_bull and not has_bear:
            return "overridden"
        if has_bear:
            return "adhered"
    return "adhered"


def _infer_option_direction(strategy_name: str, opt_type: str) -> str:
    s = str(strategy_name or "").lower()
    ot = str(opt_type or "").lower()
    if "bull" in s or "covered call" in s or "short put" in s:
        return "LONG"
    if "bear" in s or "short call" in s:
        return "SHORT"
    if "put" in s or ot.startswith("p"):
        return "SHORT"
    return "LONG"


def _load_closed_records(
    *,
    own_picks_db: str,
    paper_trades_db: str,
    crypto_paper_db: str,
    decision_journal_db: str,
) -> List[Dict[str, Any]]:
    """Load normalized closed trade/plan records across both desks (strictly read-only)."""
    records: List[Dict[str, Any]] = []

    # 1. Equity Picks (`data/own_picks.db`)
    con = _ro_connect(_resolve(own_picks_db))
    if con is not None:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "picks" in tables:
                cols = {r[1] for r in con.execute("PRAGMA table_info(picks)")}
                rows = con.execute("SELECT * FROM picks WHERE UPPER(status)='CLOSED'").fetchall()
                for row in rows:
                    r = dict(row)
                    epx = _safe_float(r.get("entry_price")) or 0.0
                    xpx = _safe_float(r.get("exit_price"))
                    sh = _safe_float(r.get("shares")) or 1.0
                    side = "SHORT" if str(r.get("side") or "").upper() == "SHORT" else "LONG"
                    sgn = -1.0 if side == "SHORT" else 1.0
                    if epx <= 0 or xpx is None:
                        continue
                    pnl = sgn * (xpx - epx) * sh
                    stop_px = _safe_float(r.get("stop_price"))
                    risk_u = abs(epx - stop_px) * sh if (stop_px and abs(epx - stop_px) > 1e-6) else epx * sh * 0.07
                    r_mult = (pnl / risk_u) if risk_u > 0 else None
                    tag = str(r.get("close_tag") or "").upper().strip() if "close_tag" in cols else ""
                    stance = str(r.get("chart_read_stance") or "").strip() if "chart_read_stance" in cols else ""
                    open_ms = _parse_ts_ms(r.get("date"), end_of_day=False)
                    close_ms = _parse_ts_ms(r.get("exit_date") or r.get("date"), end_of_day=True)
                    records.append({
                        "source": "own_picks",
                        "desk": "equity",
                        "symbol": str(r.get("ticker") or "").upper(),
                        "direction": side,
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "pnl_usd": pnl,
                        "r_multiple": r_mult,
                        "close_tag": tag,
                        "broke_rules": tag in _BROKE_RULES_TAGS,
                        "good_process": tag not in _BAD_PROCESS_TAGS,
                        "chart_read_stance": stance,
                        "breaks_stop_trap": False,
                        "exact_time": False,
                    })
        except sqlite3.Error:
            pass
        finally:
            con.close()

    # 2. Options Book (`paper_trades.db`)
    con = _ro_connect(_resolve(paper_trades_db))
    if con is not None:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "trades" in tables:
                cols = {r[1] for r in con.execute("PRAGMA table_info(trades)")}
                rows = con.execute("SELECT * FROM trades WHERE UPPER(status)='CLOSED'").fetchall()
                for row in rows:
                    r = dict(row)
                    pnl_opt = _safe_float(r.get("pnl_usd"))
                    if pnl_opt is None:
                        epx_o = _safe_float(r.get("entry_price"))
                        xpx_o = _safe_float(r.get("exit_price"))
                        qty = _safe_float(r.get("quantity")) or 1.0
                        if epx_o is not None and xpx_o is not None:
                            strat_l = str(r.get("strategy_name") or "").lower()
                            is_cr = any(w in strat_l for w in ("credit", "bull put", "bear call", "short", "covered"))
                            pnl_opt = (epx_o - xpx_o) * 100.0 * qty if is_cr else (xpx_o - epx_o) * 100.0 * qty
                    if pnl_opt is None:
                        continue
                    risk_opt = _safe_float(r.get("max_loss_usd")) or _safe_float(r.get("capital_at_risk"))
                    r_mult = (pnl_opt / risk_opt) if (risk_opt and risk_opt > 0) else None
                    tag = str(r.get("close_tag") or r.get("exit_reason") or "").upper().strip()
                    stance = str(r.get("chart_read_stance") or "").strip() if "chart_read_stance" in cols else ""
                    open_ms = _parse_ts_ms(r.get("date"), end_of_day=False)
                    close_ms = _parse_ts_ms(r.get("exit_date") or r.get("date"), end_of_day=True)
                    direction = _infer_option_direction(
                        str(r.get("strategy_name") or ""),
                        str(r.get("opt_type") or r.get("type") or ""),
                    )
                    records.append({
                        "source": "paper_trades",
                        "desk": "options",
                        "symbol": str(r.get("ticker") or "").upper(),
                        "direction": direction,
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "pnl_usd": pnl_opt,
                        "r_multiple": r_mult,
                        "close_tag": tag,
                        "broke_rules": tag in _BROKE_RULES_TAGS,
                        "good_process": tag not in _BAD_PROCESS_TAGS,
                        "chart_read_stance": stance,
                        "breaks_stop_trap": False,
                        "exact_time": False,
                    })
        except sqlite3.Error:
            pass
        finally:
            con.close()

    # 3. Crypto Paper Book (`data/crypto_paper.db::positions`, `book='desk'` ONLY) + `plan_journal`
    con = _ro_connect(_resolve(crypto_paper_db))
    if con is not None:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "positions" in tables:
                rows = con.execute(
                    "SELECT * FROM positions WHERE LOWER(book)='desk' AND LOWER(status)='closed'"
                ).fetchall()
                for row in rows:
                    r = dict(row)
                    cpnl = _safe_float(r.get("realized_pnl_usd"))
                    if cpnl is None:
                        continue
                    r_mult = _safe_float(r.get("r_multiple"))
                    tag = str(r.get("close_tag") or "").upper().strip()
                    overrode = bool(str(r.get("override_reason") or "").strip())
                    broke = (tag in _BROKE_RULES_TAGS) or overrode
                    good_p = (tag not in _BAD_PROCESS_TAGS) and not overrode
                    open_ms = _parse_ts_ms(r.get("opened_ms") or r.get("created_ms"))
                    close_ms = _parse_ts_ms(r.get("closed_ms"))
                    records.append({
                        "source": "crypto_paper",
                        "desk": "crypto",
                        "symbol": str(r.get("coin") or "").upper(),
                        "direction": "SHORT" if str(r.get("side") or "").lower() == "short" else "LONG",
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "pnl_usd": cpnl,
                        "r_multiple": r_mult,
                        "close_tag": tag or ("GATE_OVERRIDE" if overrode else ""),
                        "broke_rules": broke,
                        "good_process": good_p,
                        "chart_read_stance": "",
                        "breaks_stop_trap": False,
                        "exact_time": True,
                    })
            if "plan_journal" in tables:
                cols = {r[1] for r in con.execute("PRAGMA table_info(plan_journal)")}
                rows = con.execute(
                    "SELECT * FROM plan_journal WHERE status IN ('target','stop','time')"
                ).fetchall()
                for row in rows:
                    r = dict(row)
                    r_mult = _safe_float(r.get("r_multiple"))
                    if r_mult is None:
                        continue
                    risk_u = _safe_float(r.get("risk_usd")) or 0.0
                    pnl = r_mult * risk_u if risk_u > 0 else 0.0
                    stance = str(r.get("chart_read_stance") or "").strip() if "chart_read_stance" in cols else ""
                    breaks_trap = False
                    try:
                        cj = json.loads(str(r.get("card_json") or "{}"))
                        m = cj.get("measured") or {}
                        if str(m.get("finding") or "").upper() == "BREAKS":
                            breaks_trap = True
                    except Exception:
                        pass
                    if not breaks_trap:
                        mk = str(r.get("measured_key") or "").lower()
                        if mk in ("line:pdh", "line:pdl", "line:day_hl", "line:prev_day_hl"):
                            breaks_trap = True
                    open_ms = _parse_ts_ms(r.get("fill_ms") or r.get("logged_ms"))
                    close_ms = _parse_ts_ms(r.get("resolved_ms"))
                    records.append({
                        "source": "crypto_plan_journal",
                        "desk": "crypto",
                        "symbol": str(r.get("coin") or "").upper(),
                        "direction": "SHORT" if str(r.get("side") or "").lower() == "short" else "LONG",
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "pnl_usd": pnl,
                        "r_multiple": r_mult,
                        "close_tag": "BREAKS_TRAP" if breaks_trap else str(r.get("status") or "").upper(),
                        "broke_rules": breaks_trap,
                        "good_process": not breaks_trap,
                        "chart_read_stance": stance,
                        "breaks_stop_trap": breaks_trap,
                        "exact_time": True,
                    })
        except sqlite3.Error:
            pass
        finally:
            con.close()

    # 4. Decision Hub Journal (`data/decision_journal.db`)
    con = _ro_connect(_resolve(decision_journal_db))
    if con is not None:
        try:
            tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "decisions" in tables:
                rows = con.execute("SELECT * FROM decisions WHERE LOWER(status)='closed'").fetchall()
                for row in rows:
                    r = dict(row)
                    dpnl = _safe_float(r.get("pnl_usd"))
                    if dpnl is None:
                        continue
                    r_mult = _safe_float(r.get("r_multiple"))
                    pscore = _safe_float(r.get("process_score_pct"))
                    chased = bool(r.get("chased_fomo"))
                    hon_stop = r.get("honored_stop")
                    broke = chased or (hon_stop is not None and int(hon_stop) == 0) or (pscore is not None and pscore < 60.0)
                    good_p = (not broke) and (pscore is None or pscore >= 65.0)
                    open_ms = _parse_ts_ms(r.get("created_ms"))
                    close_ms = _parse_ts_ms(r.get("closed_ms"))
                    direction = "SHORT" if str(r.get("direction") or "").lower() in ("bear", "short") else "LONG"
                    records.append({
                        "source": "decision_journal",
                        "desk": str(r.get("asset_class") or "equity").lower(),
                        "symbol": str(r.get("symbol") or "").upper(),
                        "direction": direction,
                        "open_ms": open_ms,
                        "close_ms": close_ms,
                        "pnl_usd": dpnl,
                        "r_multiple": r_mult,
                        "close_tag": "BROKE_RULES" if broke else "GOOD_PROCESS",
                        "broke_rules": broke,
                        "good_process": good_p,
                        "chart_read_stance": str(r.get("regime_at_entry") or "").strip(),
                        "breaks_stop_trap": False,
                        "exact_time": True,
                    })
        except sqlite3.Error:
            pass
        finally:
            con.close()

    return records


def _count_replay_breaks_traps(crypto_replay_db: str, *, since_ms: Optional[int]) -> int:
    """Count `BREAKS` stop-trap violations from `data/crypto_replay.db` within window."""
    con = _ro_connect(_resolve(crypto_replay_db))
    if con is None:
        return 0
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        if "crypto_replay_reps" not in tables:
            return 0
        cols = {str(r[1]) for r in con.execute("PRAGMA table_info(crypto_replay_reps)")}
        # Reps are stamped in `ts_ms` (src/crypto_desk/replay_gym.py); `created_ms` is kept for older files.
        ts_col = "ts_ms" if "ts_ms" in cols else "created_ms"
        if since_ms is not None:
            row = con.execute(
                f"SELECT COUNT(*) FROM crypto_replay_reps WHERE breaks_stop_trap = 1 AND {ts_col} >= ?",
                (int(since_ms),),
            ).fetchone()
        else:
            row = con.execute(
                "SELECT COUNT(*) FROM crypto_replay_reps WHERE breaks_stop_trap = 1"
            ).fetchone()
        return int(row[0] or 0) if row else 0
    except sqlite3.Error:
        return 0
    finally:
        con.close()


REPLAY_REPS_TARGET: int = 50
OPTIONS_REPLAY_DB: str = "data/options_replay.db"


def _rows(db_path: str, table: str, columns: Sequence[str]) -> List[Dict[str, Any]]:
    """The named columns of a table, read-only; missing files, tables or columns read as nothing / None."""
    con = _ro_connect(_resolve(db_path))
    if con is None:
        return []
    try:
        if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone():
            return []
        have = {str(r[1]) for r in con.execute(f"PRAGMA table_info({table})")}
        picked = [c for c in columns if c in have]
        if not picked:
            return []
        return [{c: r[c] for c in picked} for r in con.execute(f"SELECT {', '.join(picked)} FROM {table}")]
    except sqlite3.Error:
        return []
    finally:
        con.close()


def _pct(part: int, whole: int) -> Optional[float]:
    return round(100.0 * part / whole, 1) if whole else None


def build_mastery_flywheel(
    *,
    fills_db: str = DEFAULT_FILLS_DB,
    crypto_replay_db: str = "data/crypto_replay.db",
    options_replay_db: str = OPTIONS_REPLAY_DB,
    own_picks_db: str = OWN_PICKS_DB,
    crypto_paper_db: str = "data/crypto_paper.db",
    days: int = 7,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Weekly and cumulative counts toward the personal calibration milestones. Counts only, no outcomes.

    - O1 real fills: filled O1 attempts in `real_fills` (the O1 read needs 20).
    - Blind replay reps: `/crypto` Tab 9 reps plus `/desk` Options Hub replay reps (milestone 50).
    - Thesis tags: own picks and crypto plans that carry a thesis note or a setup tag.
    """
    now = int(now_ms if now_ms is not None else dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    since = now - max(1, int(days)) * 86_400_000

    def in_week(ms: Optional[int]) -> bool:
        return ms is not None and since <= ms <= now

    o1 = [r for r in _rows(fills_db, "real_fills", ("ts_utc", "structure", "filled"))
          if r.get("filled") and is_o1_structure(r.get("structure"))]
    o1_week = sum(in_week(_parse_ts_ms(r.get("ts_utc"))) for r in o1)

    crypto_reps = [_parse_ts_ms(r.get("ts_ms")) for r in _rows(crypto_replay_db, "crypto_replay_reps", ("ts_ms",))]
    options_reps = [_parse_ts_ms(r.get("ts_ms")) for r in _rows(options_replay_db, "options_replay_reps", ("ts_ms",))]
    reps_total = len(crypto_reps) + len(options_reps)
    reps_week = sum(in_week(ms) for ms in crypto_reps + options_reps)

    def tagged(row: Mapping[str, Any]) -> bool:
        return bool(str(row.get("thesis_note") or "").strip() or str(row.get("setup_tag") or "").strip())

    plans = [(_parse_ts_ms(r.get("date")), tagged(r))
             for r in _rows(own_picks_db, "picks", ("date", "thesis_note", "setup_tag"))]
    plans += [(_parse_ts_ms(r.get("logged_ms")), tagged(r))
              for r in _rows(crypto_paper_db, "plan_journal", ("logged_ms", "thesis_note", "setup_tag"))]
    week_plans = [t for ms, t in plans if in_week(ms)]
    tagged_total = sum(t for _, t in plans)
    return {
        "window_days": int(days),
        "o1_fills": {"week": o1_week, "total": len(o1), "target": O1_MIN_FILLS,
                     "pct": round(min(100.0, 100.0 * len(o1) / O1_MIN_FILLS), 1)},
        "replay_reps": {"week": reps_week, "total": reps_total, "target": REPLAY_REPS_TARGET,
                        "pct": round(min(100.0, 100.0 * reps_total / REPLAY_REPS_TARGET), 1),
                        "crypto_total": len(crypto_reps), "options_total": len(options_reps)},
        "thesis_tags": {"week_tagged": sum(week_plans), "week_total": len(week_plans),
                        "week_pct": _pct(sum(week_plans), len(week_plans)),
                        "tagged": tagged_total, "total": len(plans), "pct": _pct(tagged_total, len(plans))},
    }


def _is_win(rec: Mapping[str, Any]) -> bool:
    pnl = _safe_float(rec.get("pnl_usd"))
    rm = _safe_float(rec.get("r_multiple"))
    if pnl is not None and abs(pnl) > 1e-9:
        return pnl > 0.0
    if rm is not None:
        return rm > 0.0
    return False


def _is_loss(rec: Mapping[str, Any]) -> bool:
    pnl = _safe_float(rec.get("pnl_usd"))
    rm = _safe_float(rec.get("r_multiple"))
    if pnl is not None and abs(pnl) > 1e-9:
        return pnl < 0.0
    if rm is not None:
        return rm < 0.0
    return False


def _cell_stats(items: Sequence[Mapping[str, Any]], total_n: int) -> Dict[str, Any]:
    n = len(items)
    pnl = sum(float(x.get("pnl_usd") or 0.0) for x in items)
    rs = [float(x["r_multiple"]) for x in items if x.get("r_multiple") is not None]
    wins = sum(1 for x in items if _is_win(x))
    return {
        "count": n,
        "pct": round((n / total_n) * 100.0, 1) if total_n > 0 else 0.0,
        "win_rate": round(wins / n, 3) if n > 0 else None,
        "total_pnl_usd": round(pnl, 2),
        "avg_r": round(sum(rs) / len(rs), 3) if rs else None,
    }


def compute_tilt_cooldown(
    *,
    own_picks_db: str = OWN_PICKS_DB,
    paper_trades_db: str = "paper_trades.db",
    crypto_paper_db: str = "data/crypto_paper.db",
    decision_journal_db: str = "data/decision_journal.db",
    profile_path: str = DEFAULT_PROFILE_PATH,
    crypto_profile_path: str = DEFAULT_CRYPTO_PROFILE_PATH,
    now_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """Compute live behavioral soft-cooldown state (>=2 consecutive losses OR >50% daily loss util)."""
    now = int(now_ms if now_ms is not None else dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    today_start_ms = int(
        dt.datetime.fromtimestamp(now / 1000.0, tz=dt.timezone.utc)
        .replace(hour=0, minute=0, second=0, microsecond=0)
        .timestamp()
        * 1000
    )

    records = _load_closed_records(
        own_picks_db=own_picks_db,
        paper_trades_db=paper_trades_db,
        crypto_paper_db=crypto_paper_db,
        decision_journal_db=decision_journal_db,
    )
    # Exclude plan_journal from consecutive loss / daily dollar loss trigger (keep real/paper executions + journal)
    exec_recs = [r for r in records if r["source"] != "crypto_plan_journal" and r.get("close_ms") is not None]
    exec_recs.sort(key=lambda r: int(r["close_ms"]))

    # 1. Trailing consecutive losses (most recent closed executions within last 7 days)
    recent_cut = now - 7 * 86_400_000
    recent = [r for r in exec_recs if int(r["close_ms"]) >= recent_cut]
    consec_losses = 0
    for r in reversed(recent):
        if _is_loss(r):
            consec_losses += 1
        elif _is_win(r):
            break

    # 2. Today's realized loss vs combined daily loss budget
    prof = load_profile(profile_path)
    c_prof = load_crypto_profile(crypto_profile_path)
    eq_daily_limit = max(50.0, float(prof.risk_budget_usd) * 2.0)
    cr_daily_limit = max(50.0, float(c_prof.bankroll_usd) * (float(c_prof.daily_loss_limit_pct) / 100.0))
    daily_limit_usd = eq_daily_limit + cr_daily_limit

    today_recs = [r for r in exec_recs if int(r["close_ms"]) >= today_start_ms]
    today_net_pnl = sum(float(r.get("pnl_usd") or 0.0) for r in today_recs)
    today_loss_usd = max(0.0, -today_net_pnl)
    daily_util_pct = (today_loss_usd / daily_limit_usd) * 100.0 if daily_limit_usd > 0 else 0.0

    reasons: List[str] = []
    if consec_losses >= COOLDOWN_CONSEC_LOSSES:
        reasons.append(f"{consec_losses} consecutive losses in the last 7 days (threshold: {COOLDOWN_CONSEC_LOSSES}).")
    if daily_util_pct > COOLDOWN_DAILY_LOSS_UTIL_PCT:
        reasons.append(
            f"Daily loss utilization is {daily_util_pct:.0f}% (${today_loss_usd:.0f} / ${daily_limit_usd:.0f} budget; threshold: >50%)."
        )

    triggered = bool(reasons)
    if consec_losses >= 3 or daily_util_pct >= 80.0:
        severity = "high_tilt"
    elif triggered:
        severity = "soft_cooldown"
    else:
        severity = "none"

    prompt = (
        "Soft Cooldown Guard: step away for 10 minutes, check whether this setup is A+ or revenge trading, "
        "and tick the confirmation box only if it still passes your written rules."
        if triggered
        else "No tilt trigger active (0-1 recent losses, daily loss budget healthy)."
    )

    return {
        "triggered": triggered,
        "severity": severity,
        "consecutive_losses": consec_losses,
        "threshold_consec_losses": COOLDOWN_CONSEC_LOSSES,
        "daily_loss_usd": round(today_loss_usd, 2),
        "daily_loss_limit_usd": round(daily_limit_usd, 2),
        "daily_loss_util_pct": round(daily_util_pct, 1),
        "threshold_daily_util_pct": COOLDOWN_DAILY_LOSS_UTIL_PCT,
        "reasons": reasons,
        "prompt": prompt,
    }


def build_weekly_review(
    *,
    days: int = 7,
    own_picks_db: str = OWN_PICKS_DB,
    paper_trades_db: str = "paper_trades.db",
    crypto_paper_db: str = "data/crypto_paper.db",
    crypto_replay_db: str = "data/crypto_replay.db",
    decision_journal_db: str = "data/decision_journal.db",
    profile_path: str = DEFAULT_PROFILE_PATH,
    crypto_profile_path: str = DEFAULT_CRYPTO_PROFILE_PATH,
    now_ms: Optional[int] = None,
    fills_db: str = DEFAULT_FILLS_DB,
    options_replay_db: str = OPTIONS_REPLAY_DB,
) -> Dict[str, Any]:
    """Build the Automated Weekly Quant Review & Behavioral Tilt Guard report across both desks."""
    now = int(now_ms if now_ms is not None else dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    since_ms = (now - int(days) * 86_400_000) if days > 0 else None

    all_recs = _load_closed_records(
        own_picks_db=own_picks_db,
        paper_trades_db=paper_trades_db,
        crypto_paper_db=crypto_paper_db,
        decision_journal_db=decision_journal_db,
    )
    recs = (
        [r for r in all_recs if r.get("close_ms") is not None and int(r["close_ms"]) >= since_ms]
        if since_ms is not None
        else list(all_recs)
    )
    total_n = len(recs)

    # 1. Process vs Outcome 2x2 Matrix
    deserved_wins = [r for r in recs if r["good_process"] and _is_win(r)]
    disciplined_losses = [r for r in recs if r["good_process"] and not _is_win(r)]
    lucky_wins = [r for r in recs if (not r["good_process"]) and _is_win(r)]
    self_inflicted = [r for r in recs if (not r["good_process"]) and not _is_win(r)]
    matrix_2x2 = {
        "deserved_win": _cell_stats(deserved_wins, total_n),
        "disciplined_loss": _cell_stats(disciplined_losses, total_n),
        "lucky_win": _cell_stats(lucky_wins, total_n),
        "self_inflicted_loss": _cell_stats(self_inflicted, total_n),
        "good_process_rate": round(((len(deserved_wins) + len(disciplined_losses)) / total_n) * 100.0, 1) if total_n > 0 else None,
    }

    # 2. Post-Loss Tilt Detector (entries opened within 4 hours after any prior closed loss)
    timed = [r for r in recs if r.get("open_ms") is not None and r.get("close_ms") is not None]
    loss_closes = sorted(int(r["close_ms"]) for r in all_recs if r.get("close_ms") is not None and _is_loss(r))
    tilt_items: List[Dict[str, Any]] = []
    calm_items: List[Dict[str, Any]] = []
    tilt_examples: List[Dict[str, Any]] = []
    for r in timed:
        op = int(r["open_ms"])
        # Only detect sub-4h tilt reliably on timestamped entries (or same-day entries with explicit ms)
        if not r.get("exact_time"):
            calm_items.append(r)
            continue
        prior_losses = [c for c in loss_closes if 0 < (op - c) <= TILT_WINDOW_MS]
        if prior_losses:
            gap_min = round((op - prior_losses[-1]) / 60_000.0, 1)
            tilt_items.append(r)
            if len(tilt_examples) < 6:
                tilt_examples.append({
                    "symbol": r["symbol"],
                    "desk": r["desk"],
                    "direction": r["direction"],
                    "gap_min": gap_min,
                    "pnl_usd": round(float(r["pnl_usd"]), 2),
                    "r_multiple": round(float(r["r_multiple"]), 2) if r.get("r_multiple") is not None else None,
                })
        else:
            calm_items.append(r)

    tilt_detector: Dict[str, Any] = {
        "window_hours": 4,
        "tilt_entries": _cell_stats(tilt_items, len(timed)),
        "calm_entries": _cell_stats(calm_items, len(timed)),
        "examples": tilt_examples,
    }

    # 3. Chart Read Adherence vs Override P&L
    adhered: List[Dict[str, Any]] = []
    overridden: List[Dict[str, Any]] = []
    untagged_n = 0
    for r in recs:
        cls = classify_chart_read_adherence(r["direction"], r.get("chart_read_stance") or "")
        if cls == "adhered":
            adhered.append(r)
        elif cls == "overridden":
            overridden.append(r)
        else:
            untagged_n += 1
    adh_st = _cell_stats(adhered, len(adhered) + len(overridden))
    ovr_st = _cell_stats(overridden, len(adhered) + len(overridden))
    chart_read_audit = {
        "adhered": adh_st,
        "overridden": ovr_st,
        "untagged_count": untagged_n,
        "adherence_pnl_edge_usd": round(adh_st["total_pnl_usd"] - ovr_st["total_pnl_usd"], 2),
    }

    # 4. BREAKS Stop-Trap Violation Count
    plan_breaks = [r for r in recs if r.get("breaks_stop_trap")]
    replay_breaks_n = _count_replay_breaks_traps(crypto_replay_db, since_ms=since_ms)
    plan_breaks_rs = [float(r["r_multiple"]) for r in plan_breaks if r.get("r_multiple") is not None]
    breaks_audit: Dict[str, Any] = {
        "plan_violations": len(plan_breaks),
        "replay_violations": replay_breaks_n,
        "total_violations": len(plan_breaks) + replay_breaks_n,
        "plan_pnl_usd": round(sum(float(r.get("pnl_usd") or 0.0) for r in plan_breaks), 2),
        "plan_avg_r": round(sum(plan_breaks_rs) / len(plan_breaks_rs), 3) if plan_breaks_rs else None,
    }

    # 5. BROKE_RULES Dollar Cost
    br_items = [r for r in recs if r.get("broke_rules")]
    br_pnl = sum(float(r.get("pnl_usd") or 0.0) for r in br_items)
    br_cost = max(0.0, -br_pnl)
    br_rs = [float(r["r_multiple"]) for r in br_items if r.get("r_multiple") is not None]
    broke_rules_audit: Dict[str, Any] = {
        "count": len(br_items),
        "net_pnl_usd": round(br_pnl, 2),
        "dollar_cost_usd": round(br_cost, 2),
        "avg_r": round(sum(br_rs) / len(br_rs), 3) if br_rs else None,
        "pct_of_trades": round((len(br_items) / total_n) * 100.0, 1) if total_n > 0 else 0.0,
    }

    # 6. Live Behavioral Tilt Cooldown Guard
    tilt_guard = compute_tilt_cooldown(
        own_picks_db=own_picks_db,
        paper_trades_db=paper_trades_db,
        crypto_paper_db=crypto_paper_db,
        decision_journal_db=decision_journal_db,
        profile_path=profile_path,
        crypto_profile_path=crypto_profile_path,
        now_ms=now,
    )

    # Actionable weekly coaching takeaways
    takeaways: List[str] = []
    if broke_rules_audit["dollar_cost_usd"] > 0:
        takeaways.append(
            f"Rule breaks cost ${broke_rules_audit['dollar_cost_usd']:,.0f} across {broke_rules_audit['count']} trade(s) — eliminating BROKE_RULES is the highest-EV lever."
        )
    if tilt_detector["tilt_entries"]["count"] > 0:
        takeaways.append(
            f"Detected {tilt_detector['tilt_entries']['count']} post-loss entry(s) within 4h of a loss (P&L ${tilt_detector['tilt_entries']['total_pnl_usd']:+,.0f})."
        )
    if breaks_audit["total_violations"] > 0:
        takeaways.append(
            f"{breaks_audit['total_violations']} stop(s) sat on BREAKS levels (yesterday's high/low) — move stops beyond break-prone boundaries."
        )
    if ovr_st["count"] > 0 and adh_st["count"] > 0:
        takeaways.append(
            f"Chart Read adherence P&L ${adh_st['total_pnl_usd']:+,.0f} (n={adh_st['count']}) vs override ${ovr_st['total_pnl_usd']:+,.0f} (n={ovr_st['count']})."
        )
    if not takeaways:
        takeaways.append(
            "Clean behavioral tape in this window — keep logging Pre-Trade Thesis Locks & post-mortem tags to build sample power."
            if total_n > 0
            else "No closed trades or plans in this window yet. Switch to 30d or All-Time, or close trades with post-mortem tags."
        )

    total_pnl = sum(float(r.get("pnl_usd") or 0.0) for r in recs)
    by_desk: Dict[str, int] = {}
    for r in recs:
        dk = str(r.get("desk") or "other")
        by_desk[dk] = by_desk.get(dk, 0) + 1

    return {
        "window_days": int(days),
        "window_label": f"Last {days}d" if days > 0 else "All Time",
        "asof_utc": dt.datetime.fromtimestamp(now / 1000.0, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "total_closed": total_n,
        "total_pnl_usd": round(total_pnl, 2),
        "by_desk": by_desk,
        "matrix_2x2": matrix_2x2,
        "post_loss_tilt": tilt_detector,
        "chart_read_adherence": chart_read_audit,
        "breaks_stop_traps": breaks_audit,
        "broke_rules": broke_rules_audit,
        "tilt_guard": tilt_guard,
        "takeaways": takeaways,
        "mastery_flywheel": build_mastery_flywheel(
            fills_db=fills_db, crypto_replay_db=crypto_replay_db, options_replay_db=options_replay_db,
            own_picks_db=own_picks_db, crypto_paper_db=crypto_paper_db, days=days if days > 0 else 7, now_ms=now,
        ),
    }


__all__ = [
    "COOLDOWN_CONSEC_LOSSES",
    "COOLDOWN_DAILY_LOSS_UTIL_PCT",
    "TILT_WINDOW_MS",
    "build_mastery_flywheel",
    "build_weekly_review",
    "classify_chart_read_adherence",
    "compute_tilt_cooldown",
]
