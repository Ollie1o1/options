"""Catalyst Thesis Engine & Course-of-Action Planner (`src/decision_hub/thesis_engine.py`).

Bridges real-money political/macro catalysts (Polymarket/Kalshi shifts), options-vs-Odds
volatility dislocations, Post-Catalyst Drift, unusual news volume, and Crypto crowding/RND gaps
into structured, account-aware 5-part Thesis Cards with 1-click handoff to `/decide` Evaluate.

Trust & honesty invariants (`docs/PICK_TRUST.md`):
  - Every generated thesis is explicitly labelled `UNTESTED · PAPER ONLY` (never overrides C1/C2).
  - Never fabricates missing prices, option IVs, or prediction-market midpoints.
  - Deterministic-first (100% offline-safe & instant); optional AI synthesis (`use_ai=True`) only
    polishes narrative framing on top of verified numbers and degrades cleanly on failure.
  - Auto-logs point-in-time thesis snapshots to ring-fenced `data/thesis_forward_log.db`.
"""
from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from src.alpha.macro_plumbing import classify_policy_theme, mentions_any, unusable_policy_contract
from src.alpha.policy_feed import DEFAULT_POLICY_CACHE, load_policy_feed
from src.decision_hub.forced_flows import scan_crypto_unlock_catalysts, scan_equity_forced_flows
from src.decision_hub.ripple_graph import rank_unpriced_ripples
from src.paths import repo_path
from src.regime_router import build_cross_asset_regime

DEFAULT_THESIS_LOG_DB: str = "data/thesis_forward_log.db"

KNOWN_CRYPTO_COINS: frozenset[str] = frozenset({
    "BTC", "ETH", "SOL", "XRP", "DOGE", "HYPE", "AVAX", "LINK", "SUI", "ADA", "AAVE", "ARB", "OP", "LTC", "BNB",
})

# Direct + 2nd-order cross-asset transmission map for political, macro, and regulatory themes.
TRANSMISSION_MAP: Dict[str, Dict[str, Any]] = {
    "trade_tariffs": {
        "label": "Trade & Tariffs",
        "thesis_type": "policy_macro",
        "beneficiaries": ["GLD", "XLP", "XLU", "IWM"],
        "pressured": ["FXI", "EEM", "SMH", "XLI", "QQQ"],
        "default_symbol": "SMH",
        "default_direction": "bear",
        "horizon_days": 21,
        "crypto_impact": "Short-term risk-off liquidity drag if equities gap down; medium-term USD/sovereign hedge if tariffs stall growth.",
    },
    "fed_rates": {
        "label": "Fed & Interest Rates",
        "thesis_type": "policy_macro",
        "beneficiaries": ["TLT", "QQQ", "GLD", "IBIT"],
        "pressured": ["XLF", "XLE"],
        "default_symbol": "TLT",
        "default_direction": "bull",
        "horizon_days": 21,
        "crypto_impact": "Dovish rate-cut repricing is historically the cleanest macro tailwind for BTC/ETH; hawkish surprises compress leverage.",
    },
    "inflation": {
        "label": "Inflation & CPI/PCE",
        "thesis_type": "policy_macro",
        "beneficiaries": ["XLE", "GLD", "XLP"],
        "pressured": ["TLT", "QQQ", "XLU"],
        "default_symbol": "TLT",
        "default_direction": "bear",
        "horizon_days": 21,
        "crypto_impact": "Hot inflation initially hits BTC via higher real yields (risk-off); cooling prints ease financial conditions.",
    },
    "crypto_policy": {
        "label": "Crypto & SEC/ETF Policy",
        "thesis_type": "policy_macro",
        "beneficiaries": ["BTC", "ETH", "IBIT", "COIN"],
        "pressured": [],
        "default_symbol": "BTC",
        "default_direction": "bull",
        "horizon_days": 14,
        "crypto_impact": "Direct regulatory/ETF catalysts often reprice on Polymarket/Kalshi before Deribit skew or spot ETF flows catch up.",
    },
    "geopolitics": {
        "label": "Geopolitics & Sanctions",
        "thesis_type": "policy_macro",
        "beneficiaries": ["GLD", "XLE", "XLP"],
        "pressured": ["EEM", "FXI", "QQQ"],
        "default_symbol": "GLD",
        "default_direction": "bull",
        "horizon_days": 21,
        "crypto_impact": "Escalation headlines trigger instant perp wick liquidations; wait for vol/funding flush before staging spot longs.",
    },
    "energy": {
        "label": "Energy & OPEC Supply",
        "thesis_type": "policy_macro",
        "beneficiaries": ["XLE", "CVX", "XOM"],
        "pressured": ["XLI", "EEM", "TLT"],
        "default_symbol": "XLE",
        "default_direction": "bull",
        "horizon_days": 21,
        "crypto_impact": "Oil spikes re-ignite inflation fears and lift yields, creating a secondary headwind for leveraged crypto.",
    },
    "fiscal_policy": {
        "label": "Fiscal / Shutdown / Tax Policy",
        "thesis_type": "policy_macro",
        "beneficiaries": ["GLD", "XLP", "XLV"],
        "pressured": ["IWM", "XLI", "TLT"],
        "default_symbol": "GLD",
        "default_direction": "bull",
        "horizon_days": 21,
        "crypto_impact": "Shutdown / debt-ceiling standoffs create short-term TGA liquidity turbulence followed by relief rallies once resolved.",
    },
    "earnings_tech": {
        "label": "Semis & Big Tech Catalysts",
        "thesis_type": "earnings_catalyst",
        "beneficiaries": ["SMH", "QQQ", "NVDA", "MSFT"],
        "pressured": ["XLU", "XLP"],
        "default_symbol": "SMH",
        "default_direction": "bull",
        "horizon_days": 21,
        "crypto_impact": "AI/tech risk appetite correlates strongly with high-beta crypto liquidity over 2-4 week horizons.",
    },
    "recession_growth": {
        "label": "Growth & Recession Risk",
        "thesis_type": "policy_macro",
        "beneficiaries": ["TLT", "GLD", "XLP", "XLV"],
        "pressured": ["IWM", "XLF", "XLI", "SPY"],
        "default_symbol": "TLT",
        "default_direction": "bull",
        "horizon_days": 30,
        "crypto_impact": "Rising recession odds hurt crypto first via risk-off deleveraging; watch Fed liquidity response before re-entering.",
    },
    "macro_other": {
        "label": "Cross-Asset Macro Catalyst",
        "thesis_type": "policy_macro",
        "beneficiaries": ["SPY", "GLD"],
        "pressured": ["TLT"],
        "default_symbol": "SPY",
        "default_direction": "bull",
        "horizon_days": 14,
        "crypto_impact": "Check BTC 100d trend and funding crowding before adding directional crypto risk.",
    },
}

_BEARISH_CLUES = (
    "delay", "delays", "pause", "pauses", "hike", "hiking", "hawkish", "hot", "hotter", "tariff", "tariffs",
    "ban", "banned", "reject", "rejects", "denied", "escalation", "escalates", "war", "recession", "shutdown",
    "miss", "misses", "downgrade", "crash", "selloff", "sanction", "sanctions", "bear", "short",
    "put", "falls", "fell", "drop", "drops", "dropped", "tighten", "tightening", "crackdown",
)
_BULLISH_CLUES = (
    "cut", "cuts", "dovish", "cool", "cools", "cooling", "approve", "approves", "approved", "approval",
    "deal", "truce", "ceasefire", "stimulus", "ease", "easing", "beat", "beats", "upgrade", "rally", "rallies",
    "bull", "long", "call", "breakout", "inflow", "inflows", "reserve", "deregulation",
)

_THESIS_LOG_SCHEMA = """
CREATE TABLE IF NOT EXISTS thesis_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    logged_utc TEXT NOT NULL,
    utc_date TEXT NOT NULL,
    thesis_id TEXT NOT NULL,
    trigger_type TEXT NOT NULL,
    thesis_type TEXT NOT NULL,
    asset_class TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    ref_px REAL,
    regime_posture TEXT,
    market_vs_model REAL,
    priced_in_stance TEXT,
    horizon_days INTEGER,
    suggested_stop_pct REAL,
    title TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    UNIQUE(utc_date, trigger_type, symbol, direction)
);
CREATE INDEX IF NOT EXISTS idx_thesis_log_date ON thesis_log(utc_date DESC);
CREATE INDEX IF NOT EXISTS idx_thesis_log_sym ON thesis_log(symbol, utc_date DESC);
"""


def _finite(v: Any) -> Optional[float]:
    if v is None:
        return None
    try:
        fv = float(v)
        return fv if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _stable_id(prefix: str, *parts: str) -> str:
    raw = "|".join([prefix, *(str(p).upper().strip() for p in parts)])
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:10]
    return f"{prefix.lower()}_{digest}"


# ── Point-in-Time Thesis Forward Log ────────────────────────────────────────


@contextlib.contextmanager
def _connect_thesis_log(db_path: str = DEFAULT_THESIS_LOG_DB) -> Iterator[sqlite3.Connection]:
    p = Path(db_path)
    full = p if p.is_absolute() else Path(repo_path(db_path))
    full.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(full), timeout=15.0)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode=WAL;")
        con.executescript(_THESIS_LOG_SCHEMA)
        if "void_reason" not in {r[1] for r in con.execute("PRAGMA table_info(thesis_log)")}:
            con.execute("ALTER TABLE thesis_log ADD COLUMN void_reason TEXT")
        yield con
        con.commit()
    finally:
        con.close()


_RATE_CUT = re.compile(r"\b(?:cuts?|cutting|decreases?|lowers?|eases?|easing)\b", re.I)
_RATE_HIKE = re.compile(r"\b(?:hikes?|hiking|increases?|raises?|raising)\b", re.I)
_CALM = re.compile(r"\b(?:cease-?fires?|truce|peace)\b", re.I)
POLICY_IDEA_MAX_DAYS = 120       # a contract that ends later is no reason for a trade held about three weeks


def policy_question_side(question: str, theme: str) -> Optional[str]:
    """Which way the theme's own symbol goes if the contract comes true; None where its words do not say.

    Every Fed contract was read as a rate cut, so "Will the Fed increase interest rates?" at 90% was a reason to buy bonds.
    """
    default = str(TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])["default_direction"])
    if theme == "fed_rates":
        cut, hike = bool(_RATE_CUT.search(question)), bool(_RATE_HIKE.search(question))
        if cut == hike:
            return None              # "no change", a person's job, or both words at once
        return default if cut else _other_side(default)
    if theme == "geopolitics" and _CALM.search(question):
        return None                  # a ceasefire holding is no reason to buy gold
    return default


def _other_side(direction: str) -> str:
    return "bear" if direction == "bull" else "bull"


def _transmission_for(theme: str, symbol: str, direction: str) -> Dict[str, Any]:
    """The theme's helped and hurt lists, swapped when the idea runs against the theme's usual side."""
    trans = dict(TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"]))
    if symbol == trans["default_symbol"] and direction == _other_side(str(trans["default_direction"])) and trans.get("pressured"):
        trans["beneficiaries"], trans["pressured"] = list(trans["pressured"]), list(trans["beneficiaries"])
    return trans


def thesis_void_reason(row: Mapping[str, Any]) -> Optional[str]:
    """Why a logged thesis is not a real one and must not be graded, from the row's own text alone.

    Until 2026-12-24 themes were matched on parts of words, so "Warriors vs. Bucks" was logged as a geopolitics trade in
    gold, and a bet on Bitcoin's price level as a crypto policy event. The rule reads the contract's wording and never
    a price or an outcome; it was written before the first row's horizon ended (2027-01-03). So was the second part
    (2026-12-28): a Fed contract logged on the opposite side of what it asks is not the idea the contract stands for.
    """
    if str(row.get("trigger_type") or "") not in ("POLICY_ODDS_SHOCK", "ACTIVE_POLICY_EVENT"):
        return None
    quoted = re.search(r'prices \\?"(.+?)\\?" at ', str(row.get("summary_json") or ""))
    question = quoted.group(1) if quoted else str(row.get("title") or "").partition(": ")[2]
    why = unusable_policy_contract(question)
    side = policy_question_side(question, "fed_rates") if classify_policy_theme(question) == "fed_rates" else None
    if why is None and side is not None and str(row.get("trigger_type")) == "ACTIVE_POLICY_EVENT" and row.get("direction") == _other_side(side):
        return "logged on the opposite side of what the contract asks"
    return why


def void_unusable_theses(con: sqlite3.Connection) -> int:
    """Flag logged rows that `thesis_void_reason` rejects. Rows are kept, never deleted or changed otherwise."""
    rows = con.execute("SELECT id, trigger_type, direction, title, summary_json FROM thesis_log WHERE void_reason IS NULL "
                       "AND trigger_type IN ('POLICY_ODDS_SHOCK', 'ACTIVE_POLICY_EVENT')").fetchall()
    bad = [(why, int(r["id"])) for r in rows if (why := thesis_void_reason(dict(r)))]
    con.executemany("UPDATE thesis_log SET void_reason = ? WHERE id = ?", bad)
    return len(bad)


def record_thesis_forward(
    cards: Sequence[Mapping[str, Any]],
    *,
    regime_posture: str = "",
    db_path: str = DEFAULT_THESIS_LOG_DB,
    now_utc: Optional[dt.datetime] = None,
) -> int:
    """Idempotently archive generated thesis cards (point-in-time) for future validation."""
    if not cards:
        return 0
    stamp = now_utc or dt.datetime.now(dt.timezone.utc)
    iso_ts = stamp.strftime("%Y-%m-%dT%H:%M:%SZ")
    utc_date = stamp.date().isoformat()
    inserted = 0
    with _connect_thesis_log(db_path) as con:
        for c in cards:
            sym = str(c.get("primary_symbol") or "").upper().strip()
            if not sym:
                continue
            trig = str(c.get("trigger_type") or "CUSTOM_THESIS").upper().strip()
            direction = str(c.get("direction") or "bull").lower().strip()
            raw_pi = c.get("priced_in_check")
            pi: Mapping[str, Any] = raw_pi if isinstance(raw_pi, Mapping) else {}
            raw_coa = c.get("course_of_action")
            coa: Mapping[str, Any] = raw_coa if isinstance(raw_coa, Mapping) else {}
            cur = con.execute(
                """
                INSERT OR IGNORE INTO thesis_log (
                    logged_utc, utc_date, thesis_id, trigger_type, thesis_type, asset_class,
                    symbol, direction, ref_px, regime_posture, market_vs_model, priced_in_stance,
                    horizon_days, suggested_stop_pct, title, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    iso_ts,
                    utc_date,
                    str(c.get("thesis_id") or _stable_id(trig, sym, direction)),
                    trig,
                    str(c.get("thesis_type") or "policy_macro"),
                    str(c.get("asset_class") or "equity"),
                    sym,
                    direction,
                    _finite(c.get("ref_px")),
                    str(regime_posture or c.get("regime_posture") or ""),
                    _finite(pi.get("market_vs_model")),
                    str(pi.get("vol_stance") or "UNAVAILABLE"),
                    int(c.get("horizon_days") or 14),
                    _finite(coa.get("suggested_stop_pct")),
                    str(c.get("title") or "")[:200],
                    json.dumps(
                        {
                            "what_changed": c.get("what_changed"),
                            "priced_in_note": pi.get("note"),
                            "recommended_vehicle_id": coa.get("recommended_vehicle_id"),
                            "kill_criteria": c.get("kill_criteria"),
                        },
                        default=str,
                    ),
                ),
            )
            if cur.rowcount and cur.rowcount > 0:
                inserted += 1
        void_unusable_theses(con)
    return inserted


def thesis_forward_log_stats(db_path: str = DEFAULT_THESIS_LOG_DB) -> Dict[str, Any]:
    """Counts only (never leaks forward returns before a registered study read)."""
    p = Path(db_path)
    full = p if p.is_absolute() else Path(repo_path(db_path))
    if not full.is_file():
        return {"total_logged": 0, "unique_days": 0, "last_utc_date": None}
    try:
        with closing(sqlite3.connect(full.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)) as con:
            row = con.execute(
                "SELECT COUNT(*), COUNT(DISTINCT utc_date), MAX(utc_date) FROM thesis_log"
            ).fetchone()
            if row:
                return {
                    "total_logged": int(row[0] or 0),
                    "unique_days": int(row[1] or 0),
                    "last_utc_date": str(row[2]) if row[2] else None,
                }
    except sqlite3.Error:
        pass
    return {"total_logged": 0, "unique_days": 0, "last_utc_date": None}


def _lookup_close_on_or_after(
    symbol: str,
    asset_class: str,
    target_date: dt.date,
    *,
    ohlcv_db: str = "data/equity_ohlcv.db",
    crypto_market_db: str = "data/crypto_market.db",
    max_slip_days: int = 7,
) -> Optional[Tuple[float, str]]:
    """Find the first real completed close on or after `target_date` within `max_slip_days` (never fabricated)."""
    sym = symbol.upper().strip()
    lo_s = target_date.isoformat()
    hi_s = (target_date + dt.timedelta(days=max_slip_days)).isoformat()
    if asset_class == "crypto":
        cp = Path(repo_path(crypto_market_db))
        if not cp.is_file():
            return None
        try:
            lo_ms = int(dt.datetime.combine(target_date, dt.time.min, tzinfo=dt.timezone.utc).timestamp() * 1000)
            hi_ms = int(dt.datetime.combine(target_date + dt.timedelta(days=max_slip_days + 1), dt.time.min, tzinfo=dt.timezone.utc).timestamp() * 1000)
            with closing(sqlite3.connect(cp.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
                from src.crypto_desk.db import candles_of

                where, names = candles_of(con, sym)
                row = con.execute(
                    f"SELECT open_time_ms, close FROM perp_candles WHERE {where} AND interval = '1d' "
                    "AND open_time_ms >= ? AND open_time_ms <= ? ORDER BY open_time_ms ASC, rowid LIMIT 1",
                    (*names, lo_ms, hi_ms),
                ).fetchone()
                if row and _finite(row[1]) is not None and float(row[1]) > 0:
                    d_iso = dt.datetime.fromtimestamp(int(row[0]) / 1000.0, tz=dt.timezone.utc).date().isoformat()
                    return float(row[1]), d_iso
        except sqlite3.Error:
            return None
        return None

    ep = Path(repo_path(ohlcv_db))
    if not ep.is_file():
        return None
    try:
        with closing(sqlite3.connect(ep.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
            row = con.execute(
                "SELECT date, close FROM ohlcv WHERE ticker = ? AND date >= ? AND date <= ? "
                "AND close IS NOT NULL ORDER BY date ASC LIMIT 1",
                (sym, lo_s, hi_s),
            ).fetchone()
            if row and _finite(row[1]) is not None and float(row[1]) > 0:
                return float(row[1]), str(row[0])[:10]
    except sqlite3.Error:
        return None
    return None


def grade_thesis_forward_log(
    *,
    db_path: str = DEFAULT_THESIS_LOG_DB,
    ohlcv_db: str = "data/equity_ohlcv.db",
    crypto_market_db: str = "data/crypto_market.db",
    today: Optional[dt.date] = None,
) -> Dict[str, Any]:
    """Self-grading Thesis Accountability Auditor over matured rows in `thesis_forward_log.db`.

    Strictly ring-fenced from locked research studies (`pick_log.db`, `paper_trades.db`, `crypto_paper.db`).
    Only grades rows where `utc_date + horizon_days <= ref_date` against real historical closes.
    """
    ref = today or dt.date.today()
    p = Path(db_path)
    full = p if p.is_absolute() else Path(repo_path(db_path))
    empty: Dict[str, Any] = {
        "as_of": ref.isoformat(),
        "total_logged": 0,
        "matured_count": 0,
        "graded_count": 0,
        "voided_count": 0,
        "pending_count": 0,
        "earliest_maturity_date": None,
        "overall_hit_rate": None,
        "overall_avg_ret_pct": None,
        "by_trigger": [],
        "by_regime": [],
        "diagnostic": "No forward-logged theses recorded yet. Every radar scan & custom plan auto-logs here.",
    }
    if not full.is_file():
        return empty

    rows: List[Mapping[str, Any]] = []
    try:
        with closing(sqlite3.connect(full.resolve().as_uri() + "?mode=ro", uri=True, timeout=5.0)) as con:
            con.row_factory = sqlite3.Row
            rows = [dict(r) for r in con.execute("SELECT * FROM thesis_log ORDER BY utc_date DESC").fetchall()]
    except sqlite3.Error:
        return empty

    voided = [r for r in rows if r.get("void_reason") or thesis_void_reason(r)]
    if voided:
        gone = {int(r["id"]) for r in voided}
        rows = [r for r in rows if int(r["id"]) not in gone]
        empty["voided_count"] = len(voided)
    if not rows:
        return empty

    matured = 0
    pending = 0
    pending_dates: List[str] = []
    graded: List[Dict[str, Any]] = []

    for r in rows:
        try:
            origin = dt.date.fromisoformat(str(r["utc_date"])[:10])
        except ValueError:
            continue
        h_days = max(1, int(r.get("horizon_days") or 14))
        mat_date = origin + dt.timedelta(days=h_days)
        if mat_date > ref:
            pending += 1
            pending_dates.append(mat_date.isoformat())
            continue
        matured += 1
        ref_px = _finite(r.get("ref_px"))
        if ref_px is None or ref_px <= 0:
            continue
        hit = _lookup_close_on_or_after(
            str(r["symbol"]),
            str(r["asset_class"]),
            mat_date,
            ohlcv_db=ohlcv_db,
            crypto_market_db=crypto_market_db,
        )
        if hit is None:
            continue
        end_px, end_d = hit
        raw_ret = (end_px / ref_px) - 1.0
        direction = str(r.get("direction") or "bull").lower()
        if direction == "neutral_vol":
            # For vol-harvest credit spreads, staying above -5% underlying drop is a favorable outcome proxy
            signed_ret = raw_ret
            won = raw_ret >= -0.05
        else:
            sign = -1.0 if direction == "bear" else 1.0
            signed_ret = sign * raw_ret
            won = signed_ret > 0.0
        graded.append({
            "trigger_type": str(r.get("trigger_type") or "OTHER"),
            "regime_posture": str(r.get("regime_posture") or "UNKNOWN"),
            "symbol": str(r["symbol"]),
            "direction": direction,
            "signed_ret_pct": round(signed_ret * 100.0, 2),
            "won": bool(won),
            "end_date": end_d,
        })

    def _agg(key: str) -> List[Dict[str, Any]]:
        buckets: Dict[str, List[Dict[str, Any]]] = {}
        for g in graded:
            buckets.setdefault(str(g[key]), []).append(g)
        res: List[Dict[str, Any]] = []
        for k, grp in buckets.items():
            n = len(grp)
            w = sum(1 for x in grp if x["won"])
            avg_r = sum(float(x["signed_ret_pct"]) for x in grp) / n
            verdict = (
                "KEEP (LEADING)" if (n >= 5 and w / n >= 0.55 and avg_r > 0.5)
                else ("REVIEW / PRUNE" if (n >= 5 and (w / n < 0.42 or avg_r < -0.5)) else "COLLECTING")
            )
            res.append({
                "key": k,
                "n": n,
                "hit_rate": round(w / n, 4),
                "avg_ret_pct": round(avg_r, 2),
                "verdict": verdict,
            })
        res.sort(key=lambda x: (-int(x["n"]), -float(x["avg_ret_pct"])))
        return res

    by_trig = _agg("trigger_type")
    by_reg = _agg("regime_posture")
    n_g = len(graded)
    hit_rate = round(sum(1 for g in graded if g["won"]) / n_g, 4) if n_g > 0 else None
    avg_ret = round(sum(float(g["signed_ret_pct"]) for g in graded) / n_g, 2) if n_g > 0 else None
    earliest = min(pending_dates) if pending_dates else None

    if n_g == 0:
        diag = (
            f"{len(rows)} thesis snapshot(s) logged ({pending} pending maturity; earliest read {earliest or 'soon'}). "
            "No outcomes are fabricated early — hit rates populate automatically once horizons elapse."
        )
    else:
        best = by_trig[0] if by_trig else None
        prune = [b["key"] for b in by_trig if b["verdict"] == "REVIEW / PRUNE"]
        prune_txt = f" Triggers to review/prune: {', '.join(prune)}." if prune else ""
        best_txt = f" Top trigger: {best['key']} ({best['hit_rate'] * 100:.0f}% hit, {best['avg_ret_pct']:+.1f}% avg, n={best['n']})." if best else ""
        diag = f"Graded {n_g} matured thesis snapshot(s): {(hit_rate or 0) * 100:.0f}% directional hit rate ({(avg_ret or 0):+.2f}% avg move).{best_txt}{prune_txt}"

    return {
        "as_of": ref.isoformat(),
        "total_logged": len(rows),
        "matured_count": matured,
        "graded_count": n_g,
        "voided_count": len(voided),
        "pending_count": pending,
        "earliest_maturity_date": earliest,
        "overall_hit_rate": hit_rate,
        "overall_avg_ret_pct": avg_ret,
        "by_trigger": by_trig,
        "by_regime": by_reg,
        "diagnostic": diag,
    }


def build_if_then_tree(
    *,
    event_name: str,
    event_date: Optional[str],
    days_away: Optional[int],
    theme: str,
    primary_symbol: str,
    ripples: Sequence[Mapping[str, Any]] = (),
    regime_posture: str = "MIXED_NEUTRAL",
) -> Dict[str, Any]:
    """Pre-commit a calm 3-branch conditional If-Then playbook before a binary macro/policy/crypto catalyst."""
    sym = primary_symbol.upper().strip()
    trans = TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])
    bene = list(trans.get("beneficiaries") or [sym])
    pres = list(trans.get("pressured") or [sym])
    cheapest_ripple = next((str(r["symbol"]) for r in ripples if r.get("symbol")), bene[0] if bene else sym)
    defensive_etf = next((b for b in bene if b in ("GLD", "TLT", "XLP", "XLV")), "GLD")

    is_crypto_ev = sym in KNOWN_CRYPTO_COINS or theme == "crypto_policy"
    tfsa_relief_action = (
        "No tested TFSA trade: spot crypto ETFs (IBIT/ETHX) are not covered by the BTC/ETH trend test."
        if is_crypto_ev else f"Stage {cheapest_ripple} shares with stop outside calibrated 1-in-5 noise floor."
    )
    opt_neg_sym = "IBIT/COIN" if is_crypto_ev else (pres[0] if pres else sym)
    opt_pos_sym = "IBIT/COIN" if is_crypto_ev else cheapest_ripple
    pre_rule = (
        "Do NOT buy naked 0-30 DTE options or high-leverage perps ahead of the print — front IV & wick risk peak into the event. "
        "Decide your branch thresholds now and execute calmly after the release."
    )
    return {
        "event_name": event_name[:100],
        "event_date": event_date,
        "days_away": days_away,
        "theme": theme,
        "primary_symbol": sym,
        "regime_posture": regime_posture,
        "pre_event_rule": pre_rule,
        "branches": [
            {
                "id": "shock_negative",
                "label": "Branch A — Shock / Negative Surprise",
                "trigger": f"Adverse surprise hits ({sym} gaps down or VIX9D/VIX spikes > 1.05 / odds shock >= +10 pts).",
                "tfsa_action": f"Do NOT catch the day-1 falling knife. Hold cash (SGOV) or rotate defensively into {defensive_etf}/XLP.",
                "taxable_options_action": f"Skip naked puts into peak IV; use 60-90 DTE put debit vertical on {opt_neg_sym} or wait 24-48h for panic IV >= 1.35x.",
                "crypto_action": "Stand down from leveraged perps (wick liquidation trap); move to cash until BTC 100d trend & funding stabilize.",
            },
            {
                "id": "consensus_iv_crush",
                "label": "Branch B — In-Line / IV Crush",
                "trigger": "Outcome matches consensus; front-month IV collapses within 1-2 sessions.",
                "tfsa_action": f"Wait 1-2 sessions for Post-Catalyst Drift confirmation in leading sectors ({', '.join(bene[:2])}).",
                "taxable_options_action": "Resume SPY O1 60-120 DTE bull put spread ONLY if IV/GARCH >= 1.15x (limit k <= 0.35 at 12:00/15:45 ET).",
                "crypto_action": "Stick to the tested BTC/ETH slow-trend long, on paper, if 28d > 0 & > 100d SMA. Spot ETFs (IBIT/ETHX) are not covered by the test.",
            },
            {
                "id": "relief_positive",
                "label": "Branch C — Relief / Bullish Surprise",
                "trigger": f"Favorable surprise breaks {sym} higher on expanding breadth while vol compresses.",
                "tfsa_action": tfsa_relief_action,
                "taxable_options_action": f"Use 60-90 DTE call debit vertical on {opt_pos_sym} (or 0.60-delta call if IV/GARCH <= 1.0x)."
                                          + (" Not covered by the trend test." if is_crypto_ev else ""),
                "crypto_action": "Enter BTC/ETH spot on a funding flush, on paper (IBIT/ETHX are not covered by the test); avoid adding leverage if perp funding > +35% APR.",
            },
        ],
    }


def build_upcoming_event_playbooks(
    *,
    regime: Mapping[str, Any],
    policy_docs: Sequence[Mapping[str, Any]] = (),
    crypto_unlocks: Sequence[Mapping[str, Any]] = (),
    today: Optional[dt.date] = None,
    limit: int = 3,
) -> List[Dict[str, Any]]:
    """Build 3-branch conditional If-Then playbooks for the next upcoming macro, policy, and unlock catalysts."""
    ref = today or dt.date.today()
    posture = str(regime.get("posture") or "MIXED_NEUTRAL")
    trees: List[Dict[str, Any]] = []
    seen_names: set[str] = set()

    # 1. Next high-impact macro prints (FOMC, CPI, NFP, PCE within 14 days)
    try:
        from src.odds.macro_calendar import events_in_window

        evs = events_in_window(ref, ref + dt.timedelta(days=14), asset_class="equity")
        for ev in evs:
            if ev.category != "macro":
                continue
            kind = str(ev.kind).upper()
            if kind in seen_names:
                continue
            seen_names.add(kind)
            d_obj = dt.date.fromisoformat(str(ev.date)[:10])
            theme = "fed_rates" if kind == "FOMC" else ("inflation" if kind in ("CPI", "PCE") else "recession_growth")
            sym = "TLT" if theme in ("fed_rates", "inflation") else "SPY"
            trees.append(build_if_then_tree(
                event_name=f"{kind} Release ({ev.date})",
                event_date=str(ev.date)[:10],
                days_away=(d_obj - ref).days,
                theme=theme,
                primary_symbol=sym,
                regime_posture=posture,
            ))
            if len(trees) >= 2:
                break
    except Exception:
        pass

    # 2. Next official Federal Register regulatory/policy deadline within 45 days
    for doc in policy_docs:
        if len(trees) >= limit:
            break
        d_away = doc.get("days_to_milestone")
        if d_away is not None and 0 <= int(d_away) <= 45:
            theme = str(doc.get("theme") or "fiscal_policy")
            trans = TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])
            trees.append(build_if_then_tree(
                event_name=f"{doc.get('agency', 'Policy')}: {str(doc.get('title') or '')[:55]}",
                event_date=str(doc.get("effective_on") or doc.get("comments_close_on") or doc.get("publication_date") or ""),
                days_away=int(d_away),
                theme=theme,
                primary_symbol=str(trans["default_symbol"]),
                regime_posture=posture,
            ))
            break

    # 3. Next major upcoming crypto cliff unlock
    for ul in crypto_unlocks:
        if len(trees) >= limit:
            break
        if ul.get("phase") == "PRE_UNLOCK_OVERHANG":
            coin = str(ul["coin"])
            trees.append(build_if_then_tree(
                event_name=f"{coin} Token Cliff Unlock ({ul.get('unlock_date')})",
                event_date=str(ul.get("unlock_date") or ""),
                days_away=int(ul.get("days_away") or 0),
                theme="crypto_policy",
                primary_symbol=coin,
                regime_posture=posture,
            ))
            break

    return trees[:limit]


# ── Priced-In Assessment & Course-of-Action Synthesizer ───────────────────────


def _load_symbol_chain_vol(symbol: str, *, vol_db: str = "data/vol_context_archive.db") -> Dict[str, Any]:
    path = Path(repo_path(vol_db))
    if not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
            row = con.execute(
                "SELECT snap_date, spot, front_iv, back_iv, iv_term_ratio, put_25d_skew, net_gex_usd "
                "FROM symbol_chain_structure WHERE upper(symbol) = ? ORDER BY snap_date DESC LIMIT 1",
                (symbol.upper(),),
            ).fetchone()
            if row:
                return {
                    "snap_date": str(row[0]),
                    "spot": _finite(row[1]),
                    "front_iv": _finite(row[2]),
                    "back_iv": _finite(row[3]),
                    "iv_term_ratio": _finite(row[4]),
                    "put_25d_skew": _finite(row[5]),
                    "net_gex_usd": _finite(row[6]),
                }
    except sqlite3.Error:
        pass
    return {}


def _load_latest_ohlcv_snapshot(symbol: str, *, ohlcv_db: str = "data/equity_ohlcv.db") -> Dict[str, Any]:
    path = Path(repo_path(ohlcv_db))
    if not path.is_file():
        return {}
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, timeout=3.0)) as con:
            rows = con.execute(
                "SELECT date, close FROM ohlcv WHERE ticker = ? AND close IS NOT NULL ORDER BY date DESC LIMIT 220",
                (symbol.upper(),),
            ).fetchall()
            if not rows:
                return {}
            rows.reverse()
            cs = np.asarray([float(r[1]) for r in rows], dtype=float)
            last_px = float(cs[-1])
            ret_5d = float(cs[-1] / cs[-6] - 1.0) if len(cs) >= 6 else None
            ret_20d = float(cs[-1] / cs[-21] - 1.0) if len(cs) >= 21 else None
            sma50 = float(np.mean(cs[-50:])) if len(cs) >= 50 else None
            sma200 = float(np.mean(cs[-200:])) if len(cs) >= 200 else None
            rv20 = None
            if len(cs) >= 21:
                lr = np.diff(np.log(cs[-21:]))
                rv20 = float(np.std(lr, ddof=1) * math.sqrt(252.0))
            return {
                "as_of": str(rows[-1][0])[:10],
                "close": round(last_px, 4),
                "ret_5d_pct": round(ret_5d * 100.0, 2) if ret_5d is not None else None,
                "ret_20d_pct": round(ret_20d * 100.0, 2) if ret_20d is not None else None,
                "above_sma50": bool(sma50 is not None and last_px > sma50) if sma50 is not None else None,
                "above_sma200": bool(sma200 is not None and last_px > sma200) if sma200 is not None else None,
                "rv20": round(rv20, 4) if rv20 is not None else None,
            }
    except sqlite3.Error:
        return {}


def _priced_in_assessment(
    symbol: str,
    asset_class: str,
    direction: str,
    horizon_days: int,
    *,
    ohlcv_db: str = "data/equity_ohlcv.db",
    vol_db: str = "data/vol_context_archive.db",
    crypto_market_db: str = "data/crypto_market.db",
    crypto_state: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Compare live options IV / Deribit / funding against calibrated GARCH Odds (`src/odds/`)."""
    sym = symbol.upper().strip()
    out: Dict[str, Any] = {
        "ref_px": None,
        "as_of": None,
        "ret_20d_pct": None,
        "model_ann_vol": None,
        "front_iv": None,
        "iv_term_ratio": None,
        "market_vs_model": None,
        "noise_stop_pct": 0.05 if asset_class == "equity" else 0.08,
        "bad_week_pct": None,
        "range_80": None,
        "funding_apr": None,
        "vol_stance": "UNAVAILABLE",
        "is_already_priced_in": False,
        "note": "No archived option chain or vol surface loaded for this symbol; verify live quotes in Evaluate.",
    }

    if asset_class == "crypto":
        cr = dict(crypto_state or {})
        out["funding_apr"] = _finite(cr.get(f"{sym.lower()}_funding_apr"))
        db_path = Path(repo_path(crypto_market_db))
        if db_path.is_file():
            try:
                from src.crypto_desk.db import load_perp_candles
                from src.crypto_desk.odds import build_odds as build_crypto_odds
                from src.crypto_desk.scanners import drop_incomplete_bars

                df = load_perp_candles(sym, "1d", limit=365, db_path=str(db_path))
                now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
                done = drop_incomplete_bars(df, now_ms) if df is not None and not df.empty else None
                if done is not None and len(done) >= 40:
                    px = float(done["close"].iloc[-1])
                    out["ref_px"] = round(px, 4)
                    if len(done) >= 21:
                        out["ret_20d_pct"] = round((px / float(done["close"].iloc[-21]) - 1.0) * 100.0, 2)
                    co = build_crypto_odds(
                        sym, done, price=px, now_ms=now_ms,
                        horizon_days=max(1, min(30, int(horizon_days))),
                        side="long" if direction == "bull" else "short",
                        n_paths=3_000,
                    )
                    side_k = "long" if direction == "bull" else "short"
                    ns = _finite((co.get("noise_stop") or {}).get(side_k))
                    bw = _finite((co.get("bad_week") or {}).get(side_k))
                    if ns is not None:
                        out["noise_stop_pct"] = round(ns, 4)
                    if bw is not None:
                        out["bad_week_pct"] = round(bw, 4)
                    if isinstance(co.get("range"), Mapping) and co["range"].get("80"):
                        out["range_80"] = list(co["range"]["80"])
                    reg = co.get("regime") or {}
                    vd = _finite(reg.get("vol_daily"))
                    if vd is not None:
                        out["model_ann_vol"] = round(vd * math.sqrt(365.0), 4)
            except Exception:
                pass

        f_apr = out["funding_apr"]
        if f_apr is not None:
            if direction == "bull" and f_apr >= 35.0:
                out["vol_stance"] = "CROWDED_PRICED_IN"
                out["is_already_priced_in"] = True
                out["note"] = (
                    f"{sym} funding is already crowded ({f_apr:+.1f}% APR) — bullish momentum is heavily priced in. "
                    "Avoid chasing leveraged perps; wait for a funding flush or use spot/defined-risk Deribit spreads."
                )
            elif direction == "bull" and f_apr <= 2.0:
                out["vol_stance"] = "FLUSHED_ATTRACTIVE"
                out["is_already_priced_in"] = False
                out["note"] = (
                    f"{sym} perp funding is flat/negative ({f_apr:+.1f}% APR) with 1-in-5 noise floor at "
                    f"{out['noise_stop_pct'] * 100:.1f}% — crowd is NOT overpaying for longs."
                )
            elif direction == "bear" and f_apr <= -20.0:
                out["vol_stance"] = "CROWDED_PRICED_IN"
                out["is_already_priced_in"] = True
                out["note"] = (
                    f"{sym} shorts are already crowded ({f_apr:+.1f}% APR) — high squeeze risk; "
                    "and ledger tests show crypto shorts lack edge. Stand down or go to cash."
                )
            else:
                out["vol_stance"] = "FAIR_PRICED"
                out["note"] = (
                    f"{sym} funding balanced ({f_apr:+.1f}% APR); calibrated 1-in-5 stop noise floor is "
                    f"{out['noise_stop_pct'] * 100:.1f}%."
                )
        else:
            out["note"] = (
                f"Calibrated {sym} 1-in-5 noise stop floor is {out['noise_stop_pct'] * 100:.1f}%. "
                "Open Evaluate or Crypto Desk for live funding & Deribit skew."
            )
        return out

    # Equity / ETF assessment
    snap = _load_latest_ohlcv_snapshot(sym, ohlcv_db=ohlcv_db)
    out["ref_px"] = snap.get("close")
    out["as_of"] = snap.get("as_of")
    out["ret_20d_pct"] = snap.get("ret_20d_pct")

    # Calibrated Equity Odds (offline-safe: avoid SEC/FRED network calls)
    prev_offline = os.environ.get("OPTIONS_ODDS_OFFLINE")
    os.environ["OPTIONS_ODDS_OFFLINE"] = "1"
    try:
        from src.odds.service import stock_odds

        ho = stock_odds(sym, horizon_days=max(5, min(60, int(horizon_days))), ohlcv_db=ohlcv_db, n_paths=3_000)
        side_k = "long" if direction == "bull" else "short"
        ns = _finite((ho.get("noise_stop") or {}).get(side_k))
        bw = _finite((ho.get("bad_week") or {}).get(side_k))
        if ns is not None:
            out["noise_stop_pct"] = round(ns, 4)
        if bw is not None:
            out["bad_week_pct"] = round(bw, 4)
        if isinstance(ho.get("range"), Mapping) and ho["range"].get("80"):
            out["range_80"] = list(ho["range"]["80"])
        reg = ho.get("regime") or {}
        vd = _finite(reg.get("vol_daily"))
        if vd is not None:
            out["model_ann_vol"] = round(vd * math.sqrt(252.0), 4)
        if out["ref_px"] is None and _finite(ho.get("price")) is not None:
            out["ref_px"] = round(float(ho["price"]), 4)
    except Exception:
        if snap.get("rv20") is not None:
            out["model_ann_vol"] = snap["rv20"]
    finally:
        if prev_offline is None:
            os.environ.pop("OPTIONS_ODDS_OFFLINE", None)
        else:
            os.environ["OPTIONS_ODDS_OFFLINE"] = prev_offline

    ch = _load_symbol_chain_vol(sym, vol_db=vol_db)
    front_iv = _finite(ch.get("front_iv"))
    iv_slope = _finite(ch.get("iv_term_ratio"))
    out["front_iv"] = round(front_iv, 4) if front_iv is not None else None
    out["iv_term_ratio"] = round(iv_slope, 3) if iv_slope is not None else None

    model_vol = _finite(out.get("model_ann_vol")) or _finite(snap.get("rv20"))
    if front_iv is not None and model_vol is not None and model_vol > 0.02:
        mvm = round(front_iv / model_vol, 3)
        out["market_vs_model"] = mvm
        if mvm >= 1.35:
            out["vol_stance"] = "OVERPRICED_PANIC"
            out["is_already_priced_in"] = True
            slope_txt = f" (term slope {iv_slope:.2f}x inverted)" if (iv_slope and iv_slope >= 1.12) else ""
            out["note"] = (
                f"Options already price {mvm:.2f}x calibrated GARCH vol{slope_txt} — move is largely priced in. "
                "Skip naked long options; use 60-90d debit verticals or harvest elevated IV with defined-risk credit spreads (taxable)."
            )
        elif iv_slope is not None and iv_slope >= 1.15:
            out["vol_stance"] = "INVERTED_EVENT_VOL"
            out["is_already_priced_in"] = True
            out["note"] = (
                f"Front-month IV is inverted ({iv_slope:.2f}x back IV; {mvm:.2f}x GARCH) — imminent binary event vol is priced in front expiry. "
                "Avoid short-DTE options; use 60-90d debit verticals to sidestep front-month IV crush."
            )
        elif mvm <= 0.98:
            out["vol_stance"] = "CHEAP_CONVEXITY"
            out["is_already_priced_in"] = False
            out["note"] = (
                f"Options price only {mvm:.2f}x calibrated GARCH vol — event risk is NOT richly priced. "
                "Long convexity (60-90d debit verticals or 0.60-delta calls/puts) is favorably priced; do NOT sell cheap credit spreads."
            )
        else:
            out["vol_stance"] = "FAIR_PRICED"
            out["is_already_priced_in"] = False
            out["note"] = (
                f"Options price {mvm:.2f}x calibrated GARCH vol (normal range; 1-in-5 noise stop floor "
                f"{out['noise_stop_pct'] * 100:.1f}%)."
            )
    else:
        out["note"] = (
            f"Calibrated 1-in-5 noise stop floor is {out['noise_stop_pct'] * 100:.1f}%. "
            "Run Evaluate (with live CBOE or archived chain) to compare option IV vs GARCH."
        )
    return out


def _build_course_of_action(
    *,
    symbol: str,
    asset_class: str,
    direction: str,
    horizon_days: int,
    regime: Mapping[str, Any],
    priced_in: Mapping[str, Any],
    transmission: Mapping[str, Any],
    account_type: str = "tfsa",
) -> Dict[str, Any]:
    """Produce account-aware TFSA, Taxable Options, and Crypto action plans with noise-safe stops."""
    sym = symbol.upper().strip()
    posture = str(regime.get("posture") or "MIXED_NEUTRAL")
    vol_stance = str(priced_in.get("vol_stance") or "UNAVAILABLE")
    mvm = _finite(priced_in.get("market_vs_model"))
    noise_stop = _finite(priced_in.get("noise_stop_pct")) or (0.08 if asset_class == "crypto" else 0.05)
    # Keep suggested stop strictly outside the 1-in-5 noise floor so we never recommend a stop-in-noise trap.
    suggested_stop = round(min(0.45, max(0.035, noise_stop * 1.12)), 4)
    suggested_target = round(min(0.65, max(suggested_stop * 1.6, 0.08)), 4)

    bene = list(transmission.get("beneficiaries") or [])
    safe_etf = next((b for b in bene if b in ("GLD", "TLT", "XLP", "XLV", "XLE", "IBIT")), "SGOV")

    if asset_class == "crypto":
        btc_lean = str((regime.get("crypto") or {}).get("btc_lean") or "unavailable")
        if direction == "bear":
            tfsa_action = (
                f"TFSA cannot short crypto. Reduce spot crypto ETF exposure (IBIT/ETHX) to cash (SGOV) or {safe_etf}."
            )
            taxable_action = (
                "Avoid buying short-DTE crypto-proxy puts into elevated vol; if hedging, use 60-90 DTE debit put vertical on IBIT/COIN."
            )
            crypto_action = (
                "Stand down / hold cash instead of shorting perps (research ledger proved BTC/ETH shorts lost money). "
                "Wait for flushing + trend reclaim before re-entering longs."
            )
            rec_veh = "spot_1x"
        else:
            tfsa_action = (
                f"No tested TFSA trade for {sym}: spot ETFs (IBIT/FBTC for BTC, ETHX for ETH) fit the account but are not "
                "covered by the trend test, which used coin prices with stops checked every day including weekends."
            )
            taxable_action = (
                "No tested options trade: a call spread on IBIT or COIN is not covered by the trend test."
            )
            if posture == "EVENT_SHOCK_BACKWARDATION" or vol_stance == "CROWDED_PRICED_IN":
                crypto_action = (
                    f"Do NOT chase leveraged {sym} perps right now ({posture.lower().replace('_', ' ')} / crowded funding). "
                    "Use 1x spot on pullback or wait for a funding flush."
                )
                rec_veh = "spot_1x"
            else:
                crypto_action = (
                    f"Spot 1x or low-leverage (<=2x, stop >= {suggested_stop * 100:.1f}% outside noise floor) "
                    + (f"aligned with BTC lean ({btc_lean})." if btc_lean != "unavailable" else "via Maker ALO limit order.")
                )
                rec_veh = "spot_1x"
        exec_timing = "24/7 crypto: use post-only Maker ALO limits; avoid entering within 2h of FOMC/CPI prints."
    else:
        if direction == "bear":
            tfsa_action = (
                f"TFSA blocks shorting & option spreads. Express defensively by rotating into {safe_etf} / cash (SGOV) "
                f"and avoiding new {sym} longs until trend reclaims."
            )
            if vol_stance == "CHEAP_CONVEXITY":
                taxable_action = (
                    f"Taxable account: 60-90 DTE {sym} put debit vertical (or 0.60-delta put) while IV is cheap ({mvm:.2f}x GARCH)."
                    if mvm is not None else f"Taxable account: 60-90 DTE {sym} put debit vertical."
                )
                rec_veh = "debit_vertical"
            else:
                taxable_action = (
                    f"Taxable account: 60-90 DTE {sym} put debit vertical (caps IV crush; avoid naked short-DTE puts)."
                )
                rec_veh = "debit_vertical"
        elif direction == "neutral_vol":
            tfsa_action = (
                f"TFSA cannot sell option spreads. Hold core sleeve or wait for post-panic pullback in {sym} shares."
            )
            taxable_action = (
                f"Taxable account: harvest overpriced panic on {sym} via 60-120 DTE defined-risk bull put spread "
                f"(ONLY if IV/GARCH >= 1.15x, currently {mvm:.2f}x; limit fill at k <= 0.35)."
                if mvm is not None else
                f"Taxable account: 60-120 DTE defined-risk bull put spread on {sym} ONLY if IV/GARCH >= 1.15x."
            )
            rec_veh = "bull_put_spread"
        else:
            tfsa_action = (
                f"TFSA shares: stage {sym} shares with stop >= {suggested_stop * 100:.1f}% (outside calibrated 1-in-5 noise floor) "
                f"using limit orders."
            )
            if vol_stance == "OVERPRICED_PANIC" or posture == "EVENT_SHOCK_BACKWARDATION":
                taxable_action = (
                    f"Taxable options: IV is elevated — skip naked calls; use a 60-90 DTE {sym} call debit vertical "
                    f"or defined-risk bull put spread (when IV/GARCH >= 1.15x)."
                )
                rec_veh = "debit_vertical" if account_type == "taxable" else "shares"
            elif vol_stance == "CHEAP_CONVEXITY":
                taxable_action = (
                    f"Taxable options: IV is cheap vs calibrated Odds ({mvm:.2f}x) — 60-90 DTE call debit vertical or 0.60-delta long call."
                    if mvm is not None else f"Taxable options: 60-90 DTE call debit vertical or 0.60-delta long call on {sym}."
                )
                rec_veh = "long_option_90d" if account_type == "taxable" else "shares"
            else:
                taxable_action = (
                    f"Taxable options: 60-90 DTE {sym} call debit vertical (cuts bad-week drawdown vs 30d calls); "
                    "add SPY O1 bull put only when IV/GARCH >= 1.15x."
                )
                rec_veh = "debit_vertical" if account_type == "taxable" else "shares"
        crypto_action = str(transmission.get("crypto_impact") or "Monitor BTC 100d trend and funding before adding crypto risk.")
        exec_timing = "Options & ETFs: place limit orders at 12:00 ET or 15:45 ET (validated tightest spreads); avoid 09:30-10:00 ET."

    return {
        "tfsa_action": tfsa_action,
        "taxable_options_action": taxable_action,
        "crypto_action": crypto_action,
        "recommended_vehicle_id": rec_veh,
        "suggested_stop_pct": suggested_stop,
        "suggested_target_pct": suggested_target,
        "execution_timing": exec_timing,
    }


def _enrich_card_with_ai(card: Dict[str, Any], regime: Mapping[str, Any]) -> Dict[str, Any]:
    """Opt-in AI narrative polish via existing AIScorer.safe_chat_complete. Never invents prices or alters gates."""
    try:
        from src.ai_scorer import AIScorer

        scorer = AIScorer()
        system = (
            "You are a quantitative risk strategist polishing an UNTESTED PAPER-ONLY trade thesis card. "
            "You MUST stick strictly to the provided numbers (never invent prices, probabilities, or claim proven edge). "
            "Return ONLY valid JSON: "
            '{"title": "concise <=90 char title", "what_changed": "1-2 factual sentences", '
            '"steelman_for": ["bullet 1", "bullet 2"], "devil_advocate_against": ["bullet 1", "bullet 2"], '
            '"kill_criteria": "one concrete invalidation sentence"}'
        )
        user = json.dumps(
            {
                "regime_posture": regime.get("posture"),
                "symbol": card.get("primary_symbol"),
                "asset_class": card.get("asset_class"),
                "direction": card.get("direction"),
                "ref_px": card.get("ref_px"),
                "trigger_type": card.get("trigger_type"),
                "what_changed": card.get("what_changed"),
                "priced_in_check": card.get("priced_in_check"),
                "course_of_action": card.get("course_of_action"),
                "transmission": card.get("transmission"),
            },
            default=str,
        )
        raw = scorer.safe_chat_complete(system=system, user=user, max_tokens=500)
        if raw:
            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                parsed = json.loads(m.group())
                if isinstance(parsed, dict) and str(parsed.get("title") or "").strip():
                    card["title"] = str(parsed["title"]).strip()[:110]
                    if str(parsed.get("what_changed") or "").strip():
                        card["what_changed"] = str(parsed["what_changed"]).strip()[:320]
                    if isinstance(parsed.get("steelman_for"), list) and parsed["steelman_for"]:
                        card["steelman_for"] = [str(x).strip()[:200] for x in parsed["steelman_for"][:3] if str(x).strip()]
                    if isinstance(parsed.get("devil_advocate_against"), list) and parsed["devil_advocate_against"]:
                        card["devil_advocate_against"] = [str(x).strip()[:200] for x in parsed["devil_advocate_against"][:3] if str(x).strip()]
                    if str(parsed.get("kill_criteria") or "").strip():
                        card["kill_criteria"] = str(parsed["kill_criteria"]).strip()[:240]
                    card["narrative_source"] = "ai"
    except Exception:
        pass
    return card


def _make_card(
    *,
    trigger_type: str,
    theme: str,
    title: str,
    what_changed: str,
    primary_symbol: str,
    asset_class: str,
    direction: str,
    horizon_days: int,
    regime: Mapping[str, Any],
    ohlcv_db: str,
    vol_db: str,
    crypto_market_db: str,
    forced_flow_map: Optional[Mapping[str, Mapping[str, Any]]] = None,
    include_if_then: bool = False,
    event_date: Optional[str] = None,
    days_away: Optional[int] = None,
    steelman_extra: Sequence[str] = (),
    devil_extra: Sequence[str] = (),
    kill_extra: str = "",
    account_type: str = "tfsa",
    use_ai: bool = False,
) -> Dict[str, Any]:
    trans = _transmission_for(theme, primary_symbol, direction)
    priced_in = _priced_in_assessment(
        primary_symbol,
        asset_class,
        direction,
        horizon_days,
        ohlcv_db=ohlcv_db,
        vol_db=vol_db,
        crypto_market_db=crypto_market_db,
        crypto_state=regime.get("crypto"),
    )
    coa = _build_course_of_action(
        symbol=primary_symbol,
        asset_class=asset_class,
        direction=direction,
        horizon_days=horizon_days,
        regime=regime,
        priced_in=priced_in,
        transmission=trans,
        account_type=account_type,
    )

    eval_dir = "bull" if direction == "neutral_vol" else direction
    eval_acct = "taxable" if (direction == "neutral_vol" or direction == "bear") and asset_class == "equity" else account_type
    ref_px = _finite(priced_in.get("ref_px"))
    stop_pct = float(coa["suggested_stop_pct"])
    tgt_pct = float(coa["suggested_target_pct"])
    stop_px_est = (
        round(ref_px * (1.0 - stop_pct if eval_dir == "bull" else 1.0 + stop_pct), 4)
        if ref_px is not None else None
    )

    steelman = [
        *[s for s in steelman_extra if s],
        f"Regime alignment: {regime.get('posture', 'MIXED_NEUTRAL').replace('_', ' ').title()} ({regime.get('headline', '')}).",
        f"Stop set at {stop_pct * 100:.1f}% (outside calibrated 1-in-5 noise floor of {priced_in['noise_stop_pct'] * 100:.1f}%).",
    ][:3]

    devil = [
        *[d for d in devil_extra if d],
        (
            f"Priced-in risk: {priced_in['note']}"
            if priced_in.get("is_already_priced_in")
            else "Untested discretionary catalyst thesis — no historical pass in configs/research_ledger.json (PAPER ONLY)."
        ),
        (
            f"1-in-20 bad week on {primary_symbol} is -{priced_in['bad_week_pct'] * 100:.1f}% — size strictly to pre-committed risk budget."
            if _finite(priced_in.get("bad_week_pct")) is not None
            else "Binary policy headlines can gap past stops overnight; use defined-risk spreads or smaller share size."
        ),
    ][:3]

    kill_bits = []
    if stop_px_est is not None:
        kill_bits.append(f"Price invalidation: {primary_symbol} closes past ${stop_px_est:,.2f} ({stop_pct * 100:.1f}% stop)")
    else:
        kill_bits.append(f"Price invalidation: {stop_pct * 100:.1f}% adverse move")
    if kill_extra:
        kill_bits.append(kill_extra)
    kill_bits.append(f"Time exit: {horizon_days}d max hold if thesis has not materialized")

    thesis_type = str(trans.get("thesis_type") or "policy_macro")
    if trigger_type == "VOL_DISLOCATION":
        thesis_type = "vol_mispricing"
    elif trigger_type == "POST_CATALYST_DRIFT":
        thesis_type = "post_catalyst_drift"
    elif trigger_type in ("CRYPTO_CROWDING_TIMING", "PREDMARKET_RND_GAP", "CRYPTO_UNLOCK_EVENT"):
        thesis_type = "crypto_crowding"
    elif trigger_type == "FORCED_FLOW_CONVERGENCE":
        thesis_type = "earnings_catalyst"
    elif trigger_type == "FEDERAL_REGISTER_POLICY":
        thesis_type = "policy_macro"

    ripples = rank_unpriced_ripples(
        theme=theme,
        primary_symbol=primary_symbol,
        primary_direction=eval_dir,
        ohlcv_db=ohlcv_db,
        vol_db=vol_db,
        crypto_market_db=crypto_market_db,
        forced_flow_map=forced_flow_map,
        limit=3,
    )
    if_then = (
        build_if_then_tree(
            event_name=title[:90],
            event_date=event_date,
            days_away=days_away,
            theme=theme,
            primary_symbol=primary_symbol,
            ripples=ripples,
            regime_posture=str(regime.get("posture") or "MIXED_NEUTRAL"),
        )
        if include_if_then
        else None
    )

    card: Dict[str, Any] = {
        "thesis_id": _stable_id(trigger_type, primary_symbol, eval_dir),
        "trigger_type": trigger_type,
        "thesis_type": thesis_type,
        "theme": theme,
        "theme_label": str(trans.get("label") or theme.replace("_", " ").title()),
        "evidence_badge": "UNTESTED · PAPER ONLY",
        "narrative_source": "deterministic",
        "title": title[:110],
        "what_changed": what_changed[:340],
        "primary_symbol": primary_symbol.upper(),
        "asset_class": asset_class,
        "direction": direction,
        "ref_px": ref_px,
        "horizon_days": int(horizon_days),
        "regime_posture": str(regime.get("posture") or "MIXED_NEUTRAL"),
        "transmission": {
            "beneficiaries": list(trans.get("beneficiaries") or []),
            "pressured": list(trans.get("pressured") or []),
            "crypto_impact": str(trans.get("crypto_impact") or ""),
        },
        "ripple_opportunities": ripples,
        "if_then_playbook": if_then,
        "priced_in_check": priced_in,
        "course_of_action": coa,
        "steelman_for": steelman,
        "devil_advocate_against": devil,
        "kill_criteria": " · ".join(kill_bits),
        "evaluate_params": {
            "symbol": primary_symbol.upper(),
            "asset_class": asset_class,
            "direction": eval_dir,
            "horizon_days": int(horizon_days),
            "stop_pct": stop_pct,
            "target_pct": tgt_pct,
            "account_type": eval_acct,
            "vehicle_id": coa["recommended_vehicle_id"] if asset_class == "equity" else None,
            "source": "my_idea",
            "signal_id": None,
            "thesis_type": thesis_type,
            "catalyst_trigger": f"{trigger_type}: {title[:90]}",
            "invalidation_note": " · ".join(kill_bits),
            "counter_thesis": devil[0] if devil else "",
            "regime_at_entry": str(regime.get("posture") or ""),
        },
    }
    if use_ai:
        card = _enrich_card_with_ai(card, regime)
    return card


def _scan_vol_dislocations(
    *,
    ohlcv_db: str = "data/equity_ohlcv.db",
    vol_db: str = "data/vol_context_archive.db",
    symbols: Sequence[str] = ("SPY", "QQQ", "SMH", "XLE", "TLT", "GLD", "XLF", "IWM", "FXI", "EEM", "IBIT"),
) -> List[Dict[str, Any]]:
    """Find archived ETF option chains where front IV diverges sharply from calibrated GARCH / RV20."""
    out: List[Dict[str, Any]] = []
    for sym in symbols:
        ch = _load_symbol_chain_vol(sym, vol_db=vol_db)
        front_iv = _finite(ch.get("front_iv"))
        if front_iv is None:
            continue
        snap = _load_latest_ohlcv_snapshot(sym, ohlcv_db=ohlcv_db)
        rv20 = _finite(snap.get("rv20"))
        if rv20 is None or rv20 <= 0.03:
            continue
        mvm = round(front_iv / rv20, 3)
        iv_slope = _finite(ch.get("iv_term_ratio"))
        if mvm >= 1.35:
            out.append({
                "symbol": sym,
                "kind": "OVERPRICED_PANIC",
                "market_vs_model": mvm,
                "front_iv": front_iv,
                "rv20": rv20,
                "iv_term_ratio": iv_slope,
                "snap_date": ch.get("snap_date"),
                "above_sma200": snap.get("above_sma200"),
            })
        elif mvm <= 0.95 and (iv_slope is None or iv_slope < 1.12):
            out.append({
                "symbol": sym,
                "kind": "CHEAP_CONVEXITY",
                "market_vs_model": mvm,
                "front_iv": front_iv,
                "rv20": rv20,
                "iv_term_ratio": iv_slope,
                "snap_date": ch.get("snap_date"),
                "above_sma200": snap.get("above_sma200"),
            })
    out.sort(key=lambda x: -abs(float(x["market_vs_model"]) - 1.15))
    return out[:3]


def _scan_recent_news_spikes(
    *,
    news_db: str = "data/news_archive.db",
    today: Optional[dt.date] = None,
    symbols: Sequence[str] = ("SPY", "QQQ", "NVDA", "AAPL", "MSFT", "TSLA", "META", "AMD", "SMH", "XLE", "TLT", "GLD"),
) -> List[Dict[str, Any]]:
    path = Path(repo_path(news_db))
    if not path.is_file():
        return []
    ref_day = today or dt.date.today()
    out: List[Dict[str, Any]] = []
    try:
        from src.odds.news_volume_forward import daily_headline_counts, news_volume_state

        for sym in symbols:
            counts = daily_headline_counts(sym, db_path=str(path))
            if not counts:
                continue
            st = news_volume_state(counts, ref_day)
            if st.get("flagged"):
                out.append({"symbol": sym, **st})
    except Exception:
        return []
    out.sort(key=lambda x: -float(x.get("ratio") or 0.0))
    return out[:2]


def build_catalyst_theses(
    *,
    ohlcv_db: str = "data/equity_ohlcv.db",
    crypto_market_db: str = "data/crypto_market.db",
    plumbing_path: str = "data/macro_plumbing.json",
    vol_db: str = "data/vol_context_archive.db",
    rates_path: str = "data/macro_rates_cache.json",
    fred_path: str = "data/fred_cache.json",
    news_db: str = "data/news_archive.db",
    edgar_cache: str = "data/odds_cache/edgar_202.json",
    edgar_db: str = "data/edgar_events.db",
    finra_db: str = "data/finra_flow.db",
    occ_db: str = "data/occ_oi.db",
    unlock_dir: str = "data/unlock_schedules",
    policy_cache: str = DEFAULT_POLICY_CACHE,
    thesis_log_db: str = DEFAULT_THESIS_LOG_DB,
    regime_override: Optional[Mapping[str, Any]] = None,
    pred_bridge_divergences: Optional[Sequence[Mapping[str, Any]]] = None,
    account_type: str = "tfsa",
    use_ai: bool = False,
    log_forward: bool = True,
    today: Optional[dt.date] = None,
    limit: int = 8,
) -> Dict[str, Any]:
    """Generate the live Cross-Asset Regime + Catalyst Thesis Radar bundle (100% offline-safe)."""
    regime = dict(regime_override) if regime_override is not None else build_cross_asset_regime(
        ohlcv_db=ohlcv_db,
        crypto_market_db=crypto_market_db,
        plumbing_path=plumbing_path,
        vol_db=vol_db,
        rates_path=rates_path,
        fred_path=fred_path,
        news_db=news_db,
        edgar_cache=edgar_cache,
        today=today,
    )

    # Phase 2 intelligence streams (100% offline-safe local reads)
    policy_snap = load_policy_feed(cache_path=policy_cache)
    policy_docs = list(policy_snap.documents or [])
    eq_forced = scan_equity_forced_flows(
        edgar_db=edgar_db, finra_db=finra_db, occ_db=occ_db,
        ohlcv_db=ohlcv_db, vol_db=vol_db, today=today, limit=8,
    )
    forced_flow_map: Dict[str, Dict[str, Any]] = {str(x["symbol"]): x for x in eq_forced}
    crypto_unlocks = scan_crypto_unlock_catalysts(
        unlock_dir=unlock_dir, crypto_market_db=crypto_market_db, today=today, limit=6,
    )

    cards: List[Dict[str, Any]] = []
    seen_sym_dir: set[Tuple[str, str]] = set()

    def _push(card: Dict[str, Any]) -> None:
        key = (str(card["primary_symbol"]), str(card["direction"]))
        if key in seen_sym_dir or len(cards) >= limit:
            return
        seen_sym_dir.add(key)
        cards.append(card)

    # 1. Policy / Political Prediction-Market Shocks (real money crossing <= 5pt two-sided books)
    # A contract that maps to no market theme says nothing about which way anything moves, so it makes no card.
    policy_shocks, policy_markets = (
        [m for m in regime.get(key) or [] if _policy_contract_usable(m, today)] for key in ("policy_shocks", "policy_markets"))
    pm_sources = policy_shocks[:2] if policy_shocks else [
        m for m in policy_markets
        if float(m.get("volume_24h") or 0) >= 25_000 and 10.0 <= float(m.get("prob_pct") or 0.0) <= 90.0
        # one Fed meeting has a contract per outcome; only the likeliest says what is expected
        and (str(m.get("theme")) != "fed_rates" or float(m.get("prob_pct") or 0.0) >= 50.0)
    ][:2]
    for pm in pm_sources:
        q = str(pm.get("question") or "").strip()
        theme = str(pm.get("theme") or classify_policy_theme(q))
        trans = TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])
        prob = _finite(pm.get("prob_pct"))
        shift = _finite(pm.get("shift_24h_pts"))
        is_shock = shift is not None and abs(shift) >= 8.0
        trig = "POLICY_ODDS_SHOCK" if is_shock else "ACTIVE_POLICY_EVENT"
        sym = str(trans["default_symbol"])
        asset_cls = "crypto" if sym in KNOWN_CRYPTO_COINS else "equity"
        side = policy_question_side(q, theme) or str(trans["default_direction"])
        # If the odds dropped sharply, the case runs the other way
        direction = _other_side(side) if (shift is not None and shift <= -8.0) else side
        trans = _transmission_for(theme, sym, direction)
        shift_txt = f" ({shift:+.1f} pts in 24h)" if shift is not None else ""
        prob_txt = f"{prob:.0f}%" if prob is not None else "n/a"
        _push(_make_card(
            trigger_type=trig,
            theme=theme,
            title=f"{trans['label']}: {q if len(q) <= 84 else q[:83].rsplit(' ', 1)[0] + '…'}",
            what_changed=(
                f"Polymarket liquid book ({pm.get('spread_pts', '?')}pt spread, ${float(pm.get('volume_24h') or 0):,.0f} 24h vol) "
                f"prices \"{q}\" at {prob_txt}{shift_txt}."
            ),
            primary_symbol=sym,
            asset_class=asset_cls,
            direction=direction,
            horizon_days=int(trans.get("horizon_days") or 21),
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            forced_flow_map=forced_flow_map,
            include_if_then=True,
            event_date=pm.get("end_date"),
            steelman_extra=[
                f"Real-money prediction market signal ({prob_txt}{shift_txt}) filters out raw headline clickbait.",
                f"2nd-order transmission maps to {', '.join(trans.get('beneficiaries') or []) or sym}.",
            ],
            devil_extra=[
                "Options and ETFs may already have repriced this odds move — check IV/GARCH ratio and unpriced ripples before buying premium.",
            ],
            kill_extra="Prediction-market odds reverse >10 pts against thesis",
            account_type=account_type,
            use_ai=use_ai,
        ))

    # 1b. Official US Federal Register Regulatory / Executive Order Catalysts (exact effective dates!)
    for doc in policy_docs[:1]:
        theme = str(doc.get("theme") or "fiscal_policy")
        trans = TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])
        sym = str(trans["default_symbol"])
        asset_cls = "crypto" if sym in KNOWN_CRYPTO_COINS else "equity"
        d_away = doc.get("days_to_milestone")
        # Size option horizon to span past statutory effective/comment deadline (min 21d, max 90d)
        h_span = min(90, max(21, int(d_away) + 14)) if (d_away is not None and int(d_away) > 0) else int(trans.get("horizon_days") or 30)
        ms_txt = f" ({doc.get('milestone_label')})" if doc.get("milestone_label") else ""
        _push(_make_card(
            trigger_type="FEDERAL_REGISTER_POLICY",
            theme=theme,
            title=f"{doc.get('agency', 'Policy')}: {str(doc.get('title') or '')[:62]}",
            what_changed=(
                f"Official US Federal Register {doc.get('doc_type', 'Notice')} published {doc.get('publication_date')}{ms_txt}: "
                f"{str(doc.get('title') or '')[:140]}."
            ),
            primary_symbol=sym,
            asset_class=asset_cls,
            direction=str(trans["default_direction"]),
            horizon_days=h_span,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            forced_flow_map=forced_flow_map,
            include_if_then=True,
            event_date=doc.get("effective_on") or doc.get("comments_close_on"),
            days_away=int(d_away) if d_away is not None else None,
            steelman_extra=[
                f"Primary-source statutory filing ({doc.get('document_number')}) with exact deadline — zero clickbait noise.",
                f"Horizon sized to {h_span}d so option expiry spans past the milestone date.",
            ],
            devil_extra=[
                "Agency rulemaking often faces legal stays or delayed enforcement; verify unpriced ripple assets.",
            ],
            kill_extra="Rule delayed/rescinded or sector fails to react within 5 sessions",
            account_type=account_type,
            use_ai=use_ai,
        ))

    # 1c. Forced-Flow Institutional Convergence (EDGAR 13D/Spinoffs + OCC UOA + FINRA Dark Pool)
    for ff in eq_forced[:2]:
        if int(ff.get("convergence_count") or 0) < 2 and ff.get("edgar") is None:
            continue
        sym = str(ff["symbol"])
        direction = str(ff["direction"])
        n_src = int(ff["convergence_count"])
        _push(_make_card(
            trigger_type="FORCED_FLOW_CONVERGENCE",
            theme="earnings_tech" if sym in ("NVDA", "AMD", "SMH", "MSFT", "AAPL", "META", "AVGO") else "macro_other",
            title=f"{sym} {direction.upper()} Forced-Flow Convergence ({n_src} institutional source{'s' if n_src != 1 else ''})",
            what_changed=str(ff["summary"]),
            primary_symbol=sym,
            asset_class="equity",
            direction=direction,
            horizon_days=30 if ff.get("edgar") is not None else 14,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            forced_flow_map=forced_flow_map,
            steelman_extra=[
                f"Mechanical/institutional flow convergence across {n_src} independent dataset(s): {', '.join(ff.get('signals') or [])}.",
            ],
            devil_extra=[
                "Unusual options volume or dark-pool blocks can represent institutional hedging rather than outright directional bets.",
            ],
            account_type=account_type,
            use_ai=use_ai,
        ))

    # 1d. Crypto Token Cliff Unlocks (Pre-Unlock Overhang vs Post-Unlock Relief)
    for ul in crypto_unlocks[:1]:
        coin = str(ul["coin"])
        phase = str(ul["phase"])
        direction = str(ul["direction"])
        _push(_make_card(
            trigger_type="CRYPTO_UNLOCK_EVENT",
            theme="crypto_policy",
            title=f"{coin} {phase.replace('_', ' ').title()} ({ul['unlock_date']})",
            what_changed=str(ul["summary"]),
            primary_symbol=coin,
            asset_class="crypto",
            direction=direction,
            horizon_days=14,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            forced_flow_map=forced_flow_map,
            include_if_then=(phase == "PRE_UNLOCK_OVERHANG"),
            event_date=str(ul.get("unlock_date") or ""),
            days_away=int(ul.get("days_away") or 0),
            steelman_extra=[
                "Scheduled supply cliff creates mechanical hedging pressure pre-unlock and overhang removal post-unlock.",
            ],
            devil_extra=[
                "Market makers often pre-hedge unlocks weeks early; never force high-leverage perp shorts on altcoins.",
            ],
            kill_extra="Post-unlock spot fails to reclaim 48h range or BTC trend breaks",
            account_type=account_type,
            use_ai=use_ai,
        ))

    # 2. Vol Overreaction / Cheap Convexity Dislocations (calibrated Odds vs archived IV)
    for vd in _scan_vol_dislocations(ohlcv_db=ohlcv_db, vol_db=vol_db):
        sym = str(vd["symbol"])
        mvm = float(vd["market_vs_model"])
        if vd["kind"] == "OVERPRICED_PANIC" and vd.get("above_sma200") is not False:
            _push(_make_card(
                trigger_type="VOL_DISLOCATION",
                theme="macro_other",
                title=f"{sym} Vol Panic ({mvm:.2f}x RV20) — Harvest Fear vs Chasing",
                what_changed=(
                    f"{sym} front ATM IV ({vd['front_iv'] * 100:.1f}%) is pricing {mvm:.2f}x trailing realized vol "
                    f"({vd['rv20'] * 100:.1f}%) while long-term trend remains intact."
                ),
                primary_symbol=sym,
                asset_class="equity",
                direction="neutral_vol",
                horizon_days=45,
                regime=regime,
                ohlcv_db=ohlcv_db,
                vol_db=vol_db,
                crypto_market_db=crypto_market_db,
                steelman_extra=[
                    f"Elevated IV/realized ratio ({mvm:.2f}x >= 1.35x) pays credit-spread sellers for fear overpricing.",
                ],
                devil_extra=[
                    "IV can stay elevated or expand further if an unscheduled political/credit shock hits.",
                ],
                kill_extra="Close spread early at 50% max profit or 2x credit loss limit",
                account_type=account_type,
                use_ai=use_ai,
            ))
        elif vd["kind"] == "CHEAP_CONVEXITY":
            _push(_make_card(
                trigger_type="VOL_DISLOCATION",
                theme="macro_other",
                title=f"{sym} Cheap Convexity ({mvm:.2f}x RV20) — Options Underpricing Moves",
                what_changed=(
                    f"{sym} front ATM IV ({vd['front_iv'] * 100:.1f}%) sits at {mvm:.2f}x realized vol "
                    f"({vd['rv20'] * 100:.1f}%): options are cheap vs calibrated movement; do NOT sell credit spreads."
                ),
                primary_symbol=sym,
                asset_class="equity",
                direction="bull" if vd.get("above_sma200") is not False else "bear",
                horizon_days=60,
                regime=regime,
                ohlcv_db=ohlcv_db,
                vol_db=vol_db,
                crypto_market_db=crypto_market_db,
                steelman_extra=[
                    f"Low IV/realized ratio ({mvm:.2f}x <= 0.95x) favors 60-90d debit verticals / long convexity over short vol.",
                ],
                devil_extra=[
                    "Cheap vol alone does not pick direction — pair with trend or an upcoming scheduled catalyst.",
                ],
                account_type=account_type,
                use_ai=use_ai,
            ))

    # 3. Post-Catalyst Drift Setups (enter AFTER binary IV crush, ride multi-week institutional drift)
    for dr in list(regime.get("post_catalyst_drift") or [])[:2]:
        sym = str(dr["symbol"])
        direction = str(dr["direction"])
        _push(_make_card(
            trigger_type="POST_CATALYST_DRIFT",
            theme="earnings_tech" if dr["catalyst_kind"] == "POST_EARNINGS_DRIFT" else "macro_other",
            title=f"{sym} {direction.upper()} Post-Catalyst Drift ({dr['ret_5d_pct']:+.1f}% 5d)",
            what_changed=str(dr["summary"]),
            primary_symbol=sym,
            asset_class="equity",
            direction=direction,
            horizon_days=21,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            steelman_extra=[
                f"Post-event entry avoids binary IV crush; 5d relative strength vs SPY is {dr['rel_spy_5d_pct']:+.1f}%.",
                "Aligned with 20d/50d trend after catalyst resolution.",
            ],
            devil_extra=[
                "Post-event drift can mean-revert abruptly if broader VIX curve inverts.",
            ],
            account_type=account_type,
            use_ai=use_ai,
        ))

    # 4. Crypto Crowding × Trend Timing + Pred-Market vs Deribit RND Divergence
    cr = regime.get("crypto") or {}
    btc_lean = str(cr.get("btc_lean") or "unavailable")
    crowd = str(cr.get("crowding_state") or "UNAVAILABLE")
    if btc_lean == "long" and crowd in ("FLUSHED_ENTRY_WINDOW", "NEUTRAL", "CROWDED_TRIM_WARNING"):
        is_trim = crowd == "CROWDED_TRIM_WARNING"
        _push(_make_card(
            trigger_type="CRYPTO_CROWDING_TIMING",
            theme="crypto_policy",
            title=(
                "BTC Uptrend Crowded Funding — Trim Leverage / Hold Spot Only"
                if is_trim
                else "BTC Slow-Trend Long + Clean Funding Window (Spot / ETF)"
            ),
            what_changed=(
                f"BTC tested slow-trend rule (28d > 0 & > 100d SMA) is LONG. {cr.get('crowding_note', '')}"
            ),
            primary_symbol="BTC",
            asset_class="crypto",
            direction="bull",
            horizon_days=14,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            steelman_extra=[
                "BTC slow-trend long is the ONLY crypto directional rule at LEAD status in the research ledger (pre-2020).",
                "Spot ETFs (IBIT/FBTC) avoid perp funding and liquidation, but they are not covered by the test.",
            ],
            devil_extra=[
                "Pre-2020 LEAD evidence has not yet cleared the 2027-06-01 forward read; keep size disciplined.",
            ],
            kill_extra="Daily close falls below 100-day SMA or 28d return turns negative",
            account_type=account_type,
            use_ai=use_ai,
        ))

    for div in (pred_bridge_divergences or [])[:1]:
        coin = str(div.get("coin") or "BTC").upper()
        gap = _finite(div.get("divergence_pts"))
        if gap is not None and abs(gap) >= 6.0:
            direction = "bull" if gap > 0 else "bear"
            _push(_make_card(
                trigger_type="PREDMARKET_RND_GAP",
                theme="crypto_policy",
                title=f"{coin} Prediction-Market vs Deribit RND Gap ({gap:+.1f} pts)",
                what_changed=(
                    f"Prediction markets price {div.get('question', coin)} {abs(gap):.1f} pts "
                    f"{'higher' if gap > 0 else 'lower'} than Deribit option-implied density (Q vs P check)."
                ),
                primary_symbol=coin,
                asset_class="crypto",
                direction=direction,
                horizon_days=14,
                regime=regime,
                ohlcv_db=ohlcv_db,
                vol_db=vol_db,
                crypto_market_db=crypto_market_db,
                steelman_extra=[
                    "Two-sided tight books on both venues — structural repricing gap rather than chart noise.",
                ],
                devil_extra=[
                    "Deribit RND is risk-neutral (measure Q) while prediction markets are measure P; drift explains part of the gap.",
                ],
                account_type=account_type,
                use_ai=use_ai,
            ))

    # 5. Unusual News-Volume Spike (count-only, ignoring failed sentiment)
    for ns in _scan_recent_news_spikes(news_db=news_db, today=today):
        sym = str(ns["symbol"])
        ratio = _finite(ns.get("ratio")) or 3.0
        _push(_make_card(
            trigger_type="NEWS_VOLUME_SPIKE",
            theme="macro_other",
            title=f"{sym} News-Volume Spike ({ratio:.1f}x baseline) — Vol Expansion Watch",
            what_changed=(
                f"{sym} recorded {ns.get('count_24h', 0)} deduplicated headlines ({ratio:.1f}x 30-session median; "
                "headline count only, ignoring failed sentiment)."
            ),
            primary_symbol=sym,
            asset_class="equity",
            direction="bull",
            horizon_days=10,
            regime=regime,
            ohlcv_db=ohlcv_db,
            vol_db=vol_db,
            crypto_market_db=crypto_market_db,
            steelman_extra=[
                "Unusual headline volume flags active institutional attention — widen stops or wait for post-event drift.",
            ],
            devil_extra=[
                "Forward study `news-volume-odds-forward` is locked until 2027-06-01 (currently UNCHECKED).",
            ],
            account_type=account_type,
            use_ai=use_ai,
        ))

    logged_now = 0
    if log_forward and cards:
        try:
            logged_now = record_thesis_forward(
                cards,
                regime_posture=str(regime.get("posture") or ""),
                db_path=thesis_log_db,
            )
        except Exception:
            logged_now = 0

    upcoming_playbooks = build_upcoming_event_playbooks(
        regime=regime,
        policy_docs=policy_docs,
        crypto_unlocks=crypto_unlocks,
        today=today,
        limit=3,
    )
    forward_audit = grade_thesis_forward_log(
        db_path=thesis_log_db,
        ohlcv_db=ohlcv_db,
        crypto_market_db=crypto_market_db,
        today=today,
    )

    return {
        "as_of": regime.get("as_of"),
        "regime": regime,
        "theses": cards,
        "post_catalyst_drift": regime.get("post_catalyst_drift") or [],
        "policy_markets": regime.get("policy_markets") or [],
        "policy_documents": policy_docs[:5],
        "forced_flows": eq_forced,
        "crypto_unlocks": crypto_unlocks,
        "upcoming_event_playbooks": upcoming_playbooks,
        "forward_audit": forward_audit,
        "crypto_edge_notes": {
            "btc_lean": (regime.get("crypto") or {}).get("btc_lean"),
            "eth_lean": (regime.get("crypto") or {}).get("eth_lean"),
            "crowding_state": (regime.get("crypto") or {}).get("crowding_state"),
            "crowding_note": (regime.get("crypto") or {}).get("crowding_note"),
            "etf_execution_note": (regime.get("crypto") or {}).get("etf_execution_note"),
        },
        "forward_log": {
            **thesis_forward_log_stats(db_path=thesis_log_db),
            "logged_this_call": logged_now,
        },
        "honest_note": (
            "Catalyst Thesis Engine, Ripple Graph, Forced-Flow Convergence & Regime Router are UNCHECKED / PAPER ONLY overlays. "
            "Every idea still passes through Evaluate's 4-check Pre-Buy Gate, calibrated Odds brakes, "
            "and whole-book risk check — never overrides PICK_TRUST.md."
        ),
    }


def _policy_contract_usable(m: Mapping[str, Any], today: Optional[dt.date]) -> bool:
    q = str(m.get("question") or "")
    return (unusable_policy_contract(q, m.get("end_date"), on=today) is None
            and (theme := str(m.get("theme") or classify_policy_theme(q))) != "macro_other"
            and policy_question_side(q, theme) is not None and not _ends_too_late(m.get("end_date"), today))


def _ends_too_late(end_date: Any, today: Optional[dt.date]) -> bool:
    try:
        end = dt.date.fromisoformat(str(end_date)[:10])
    except ValueError:
        return False
    return (end - (today or dt.date.today())).days > POLICY_IDEA_MAX_DAYS


def _extract_symbol_from_prompt(prompt: str, known_equities: Sequence[str]) -> Tuple[Optional[str], Optional[str]]:
    """Detect explicit crypto or equity symbol mentions inside a natural-language catalyst prompt."""
    txt = str(prompt or "")
    alias_map: Tuple[Tuple[str, str, str], ...] = (
        ("bitcoin", "BTC", "crypto"),
        ("ethereum", "ETH", "crypto"),
        ("solana", "SOL", "crypto"),
        ("nvidia", "NVDA", "equity"),
        ("apple", "AAPL", "equity"),
        ("microsoft", "MSFT", "equity"),
        ("tesla", "TSLA", "equity"),
        ("china", "FXI", "equity"),
        ("semiconductor", "SMH", "equity"),
        ("chip", "SMH", "equity"),
        ("oil", "XLE", "equity"),
        ("opec", "XLE", "equity"),
        ("gold", "GLD", "equity"),
        ("treasury", "TLT", "equity"),
        ("bond", "TLT", "equity"),
    )
    for kw, sym, ac in alias_map:
        if mentions_any(txt, (kw,)):
            return sym, ac

    # Explicit uppercase ticker token like NVDA, SPY, BTC, SOL (ignoring common English words)
    stop_words = {
        "THE", "AND", "FOR", "FED", "CPI", "PCE", "GDP", "SEC", "ETF", "OPEC", "USD", "USA", "US",
        "ON", "IN", "TO", "OF", "AT", "BY", "IS", "ARE", "NEW", "BIG", "ALL", "NOW", "RATE", "CUT",
        "HIKE", "WAR", "TAX", "AI", "OR", "IF", "NOT", "WILL", "MAY", "CAN", "LOW", "HIGH",
    }
    eq_set = {s.upper() for s in known_equities}
    for tok in re.findall(r"\b([A-Z]{2,5})\b", txt):
        if tok in stop_words:
            continue
        if tok in KNOWN_CRYPTO_COINS:
            return tok, "crypto"
        if tok in eq_set:
            return tok, "equity"
    return None, None


def _infer_direction_from_prompt(prompt: str, theme: str, primary_symbol: str) -> str:
    low = str(prompt or "").lower()
    bull_hits = sum(1 for k in _BULLISH_CLUES if mentions_any(low, (k,)))
    bear_hits = sum(1 for k in _BEARISH_CLUES if mentions_any(low, (k,)))
    # Theme-specific inversion: "tariff" or "war" is bullish for safe-haven GLD/XLE but bearish for FXI/SMH/QQQ
    if primary_symbol in ("GLD", "XLE") and mentions_any(low, ("tariff", "war", "sanction", "escalation", "oil", "opec", "inflation", "shutdown")):
        return "bull"
    if primary_symbol == "TLT" and mentions_any(low, ("hot", "hotter", "inflation", "delay", "pause", "hike", "hiking", "hawkish")):
        return "bear"
    if primary_symbol == "TLT" and mentions_any(low, ("cut", "recession", "dovish", "cool")):
        return "bull"
    if bear_hits > bull_hits:
        return "bear"
    if bull_hits > bear_hits:
        return "bull"
    return str(TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])["default_direction"])


def plan_custom_thesis(
    prompt: str,
    *,
    symbol: Optional[str] = None,
    direction: Optional[str] = None,
    horizon_days: Optional[int] = None,
    account_type: str = "tfsa",
    use_ai: bool = False,
    ohlcv_db: str = "data/equity_ohlcv.db",
    crypto_market_db: str = "data/crypto_market.db",
    plumbing_path: str = "data/macro_plumbing.json",
    vol_db: str = "data/vol_context_archive.db",
    rates_path: str = "data/macro_rates_cache.json",
    fred_path: str = "data/fred_cache.json",
    thesis_log_db: str = DEFAULT_THESIS_LOG_DB,
    log_forward: bool = True,
) -> Dict[str, Any]:
    """Turn any user news/political/macro catalyst prompt into a structured 5-part Thesis & Action Plan."""
    clean_prompt = str(prompt or "").strip()
    if len(clean_prompt) < 3 and not str(symbol or "").strip():
        raise ValueError("Enter a news/political catalyst, theme, or ticker thesis to plan.")

    regime = build_cross_asset_regime(
        ohlcv_db=ohlcv_db,
        crypto_market_db=crypto_market_db,
        plumbing_path=plumbing_path,
        vol_db=vol_db,
        rates_path=rates_path,
        fred_path=fred_path,
    )
    theme = classify_policy_theme(clean_prompt)
    trans = TRANSMISSION_MAP.get(theme, TRANSMISSION_MAP["macro_other"])

    known_eq = (
        "SPY", "QQQ", "IWM", "SMH", "XLK", "XLF", "XLE", "XLV", "XLI", "XLP", "XLU",
        "GLD", "TLT", "HYG", "IEF", "EEM", "FXI", "IBIT", "NVDA", "AAPL", "MSFT",
        "AMZN", "META", "GOOGL", "AMD", "AVGO", "LLY", "TSLA", "JPM", "XOM", "CVX", "UNH", "COIN", "MSTR",
    )

    chosen_sym: str
    asset_cls: str
    if symbol and str(symbol).strip():
        chosen_sym = str(symbol).strip().upper()
        asset_cls = "crypto" if chosen_sym in KNOWN_CRYPTO_COINS else "equity"
    else:
        det_sym, det_ac = _extract_symbol_from_prompt(clean_prompt, known_eq)
        if det_sym and det_ac:
            chosen_sym, asset_cls = det_sym, det_ac
        else:
            chosen_sym = str(trans["default_symbol"])
            asset_cls = "crypto" if chosen_sym in KNOWN_CRYPTO_COINS else "equity"

    dir_norm = str(direction or "").strip().lower()
    if dir_norm in ("bull", "long", "up", "buy"):
        chosen_dir = "bull"
    elif dir_norm in ("bear", "short", "down", "sell"):
        chosen_dir = "bear"
    elif dir_norm == "neutral_vol":
        chosen_dir = "neutral_vol"
    else:
        chosen_dir = _infer_direction_from_prompt(clean_prompt, theme, chosen_sym)

    h_days = int(horizon_days) if horizon_days is not None and int(horizon_days) > 0 else int(trans.get("horizon_days") or 21)

    # Check if any active Polymarket contract matches the prompt theme
    matching_pm = [
        pm for pm in (regime.get("policy_markets") or [])
        if str(pm.get("theme") or "") == theme
    ][:2]
    pm_note = ""
    if matching_pm:
        bits = [
            f"{m['question']} ({m['prob_pct']:.0f}%"
            + (f", {m['shift_24h_pts']:+.1f}pt 24h" if _finite(m.get("shift_24h_pts")) is not None else "")
            + ")"
            for m in matching_pm
        ]
        pm_note = " Live Polymarket context: " + "; ".join(bits) + "."

    card = _make_card(
        trigger_type="CUSTOM_THESIS",
        theme=theme,
        title=f"{chosen_sym} {chosen_dir.upper()} — {clean_prompt[:64]}",
        what_changed=f"User catalyst thesis ({trans['label']}): \"{clean_prompt}\".{pm_note}",
        primary_symbol=chosen_sym,
        asset_class=asset_cls,
        direction=chosen_dir,
        horizon_days=h_days,
        regime=regime,
        ohlcv_db=ohlcv_db,
        vol_db=vol_db,
        crypto_market_db=crypto_market_db,
        include_if_then=True,
        steelman_extra=[
            f"Maps cleanly to {trans['label']} transmission (beneficiaries: {', '.join(trans.get('beneficiaries') or []) or 'n/a'}; pressured: {', '.join(trans.get('pressured') or []) or 'n/a'}).",
        ],
        devil_extra=[
            "Headline narratives feel convincing even when options/funding already priced the move — verify Priced-In check & Evaluate gate.",
        ],
        kill_extra="Catalyst narrative reverses or fails to follow through within 5 sessions",
        account_type=account_type,
        use_ai=use_ai,
    )

    if log_forward:
        try:
            record_thesis_forward(
                [card],
                regime_posture=str(regime.get("posture") or ""),
                db_path=thesis_log_db,
            )
        except Exception:
            pass

    return {
        "card": card,
        "regime": regime,
        "matching_policy_markets": matching_pm,
    }


__all__ = [
    "DEFAULT_THESIS_LOG_DB",
    "TRANSMISSION_MAP",
    "build_catalyst_theses",
    "build_if_then_tree",
    "build_upcoming_event_playbooks",
    "grade_thesis_forward_log",
    "plan_custom_thesis",
    "record_thesis_forward",
    "thesis_forward_log_stats",
]
