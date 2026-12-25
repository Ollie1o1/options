"""Which options need the smallest move to pay for themselves over 1 to 3 sessions.

One contract per share and side: the call or put, from the newest stored chain, whose round trip (buy at the ask, sell at
the bid, volatility unchanged) breaks even on the smallest move compared with how far that share usually goes in the same
time. It ranks cost only. A cheap contract is not a prediction, and nothing here says which way a price will go.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import sqlite3
from statistics import median
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.decision_hub.chain_loader import DEFAULT_CHAIN_DB, _normalize_full_chain, load_upcoming_earnings_days, option_commission_per_contract
from src.decision_hub.chain_ranker import long_vehicle_id
from src.decision_hub.cost_check import SESSIONS, STALE_DAYS, break_even_move
from src.decision_hub.scenarios import RISK_FREE_RATE, bs_option_price
from src.paths import repo_path

DTE_RANGE = (7, 60)
DELTA_RANGE = (0.30, 0.75)         # below, a cheap lottery ticket; above, mostly shares at an option's spread
MIN_OPEN_INTEREST = 50
USUAL_SESSIONS = 250               # sessions of history behind a share's usual move
MIN_HISTORY = 60
MODEL_GAP = 0.10                   # a quote further than this from its own volatility does not match the share price it came with


def _newest_chains(chain_db: str) -> Tuple[Optional[str], Dict[str, List[Dict[str, Any]]]]:
    full = repo_path(chain_db)
    if not os.path.exists(full):
        return None, {}
    con = sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=10.0)
    con.row_factory = sqlite3.Row
    try:
        # One index seek per symbol: asking for the newest day directly reads every stored row (3 s).
        last = {str(s): str(d)[:10] for s, d in con.execute(
            "WITH RECURSIVE s(sym) AS (SELECT MIN(symbol) FROM chain_snapshots UNION ALL "
            "SELECT (SELECT MIN(symbol) FROM chain_snapshots WHERE symbol > s.sym) FROM s WHERE s.sym IS NOT NULL) "
            "SELECT sym, (SELECT MAX(snap_date) FROM chain_snapshots WHERE symbol = s.sym) FROM s WHERE sym IS NOT NULL")}
        day = max(last.values(), default=None)
        out: Dict[str, List[Dict[str, Any]]] = {}
        for sym in (s for s, d in last.items() if d == day):
            out.setdefault(sym.upper(), []).extend(dict(r) for r in con.execute(
                "SELECT contract, type, strike, expiration, bid, ask, iv, delta, theta, open_interest, volume, spot, snapshot_ts, source "
                "FROM chain_snapshots WHERE symbol = ? AND snap_date = ?", (sym, day)))
        return day, out
    except sqlite3.Error:
        return None, {}
    finally:
        con.close()


def usual_moves(tickers: Sequence[str], sessions: int, ohlcv_db: str) -> Dict[str, float]:
    """The middle size of each share's own move over `sessions` sessions in the past year, up or down."""
    full, out = repo_path(ohlcv_db), {}
    if not os.path.exists(full):
        return {}
    con = sqlite3.connect(f"file:{full}?mode=ro", uri=True, timeout=10.0)
    try:
        for t in tickers:
            px = [float(r[0]) for r in con.execute(
                "SELECT close FROM ohlcv WHERE ticker = ? AND close > 0 ORDER BY date DESC LIMIT ?", (t, USUAL_SESSIONS + sessions))]
            if len(px) >= MIN_HISTORY + sessions:
                out[t] = median(abs(a / b - 1.0) for a, b in zip(px, px[sessions:]))
    except sqlite3.Error:
        return out
    finally:
        con.close()
    return out


def _best(contracts: Mapping[str, List[Dict[str, Any]]], *, spot: float, sign: float, days: int, usual: float, commission: float,
          budget_usd: Optional[float]) -> Optional[Dict[str, Any]]:
    """The contract with the smallest needed move; None when no quote qualifies."""
    best: Optional[Dict[str, Any]] = None
    for rows in contracts.values():
        for c in rows:
            cost, delta = float(c["ask"]) * 100.0 + commission, abs(float(c["delta"] or 0.0))
            if (not DTE_RANGE[0] <= c["dte"] <= DTE_RANGE[1] or c["iv"] is None or c["open_interest"] < MIN_OPEN_INTEREST
                    or not DELTA_RANGE[0] <= delta <= DELTA_RANGE[1] or (budget_usd is not None and cost > budget_usd)):
                continue
            model = bs_option_price(c["type"], spot, c["strike"], c["dte"] / 365.0, RISK_FREE_RATE, float(c["iv"]))
            if abs(float(c["mid"]) - model) > MODEL_GAP * float(c["mid"]):
                continue
            move, flat = break_even_move({**c, "opt_type": c["type"], "chain_spot": spot}, sign=sign, elapsed_days=days, commission=commission)
            if move is None or not math.isfinite(move):
                continue
            move = max(0.0, move)
            if best is None or move < best["move_frac"]:
                best = {"contract": c["contract"], "vehicle_id": long_vehicle_id(c["expiration"], c["strike"], c["type"]), "type": c["type"], "strike": c["strike"], "expiration": c["expiration"], "dte": c["dte"],
                        "bid": c["bid"], "ask": c["ask"], "delta": round(delta, 2), "open_interest": c["open_interest"],
                        "cost_usd": round(cost, 2), "spread_usd": round(2.0 * float(c["half_spread"]) * 100.0, 2), "flat_usd": round(flat, 2),
                        "move_frac": move, "usual_frac": usual, "ratio": move / usual, "price_needed": spot * (1.0 + sign * move)}
    return best


def build_cost_board(*, sessions: int = 2, budget_usd: Optional[float] = None, broker: str = "wealthsimple_usd",
                     chain_db: str = DEFAULT_CHAIN_DB, ohlcv_db: str = "data/equity_ohlcv.db", today: Optional[dt.date] = None) -> Dict[str, Any]:
    """Rows sorted by needed move over usual move, smallest first, and what was left out and why."""
    if sessions not in SESSIONS:
        raise ValueError("sessions must be 1, 2 or 3.")
    ref = today or dt.date.today()
    day, chains = _newest_chains(chain_db)
    if day is None or not chains:
        return {"available": False, "reason": "No option quotes are stored on this computer yet. Press Update options data to record some.", "rows": []}
    from src.odds.equity_model import sessions_between

    quoted = dt.date.fromisoformat(day)
    ahead = sessions_between(quoted, quoted + dt.timedelta(days=14))[:sessions]
    held_days = (ahead[-1] - quoted).days if len(ahead) == sessions else sessions
    usual = usual_moves(sorted(chains), sessions, ohlcv_db)
    rows: List[Dict[str, Any]] = []
    left: Dict[str, List[str]] = {"earnings": [], "history": [], "quotes": []}
    for t, raw in sorted(chains.items()):
        if not usual.get(t):
            left["history"].append(t)
            continue
        due = load_upcoming_earnings_days(t, chain_db=chain_db, today=quoted)
        if due is not None and due <= held_days + 1:
            left["earnings"].append(t)
            continue
        calls, puts, spot, stamp, _ = _normalize_full_chain(raw, ref_date=quoted, quote_source="archived_chain", snap_date=day)
        if not spot:
            left["quotes"].append(t)
            continue
        fee, found = option_commission_per_contract(broker, t), False
        for side, book, sign in (("call", calls, 1.0), ("put", puts, -1.0)):
            hit = _best(book, spot=spot, sign=sign, days=held_days, usual=usual[t], commission=fee, budget_usd=budget_usd)
            if hit is not None:
                found = True
                rows.append({"ticker": t, "side": side, "spot": spot, "quote_as_of": stamp, "earnings_in_days": due, **hit})
        if not found:
            left["quotes"].append(t)
    rows.sort(key=lambda r: (r["ratio"], r["ticker"]))
    return {"available": True, "sessions": sessions, "budget_usd": budget_usd, "quotes_as_of": day, "quotes_old": (ref - quoted).days > STALE_DAYS,
            "names": len(chains), "rows": rows, "left_out": left,
            "rule": {"dte": list(DTE_RANGE), "delta": list(DELTA_RANGE), "open_interest": MIN_OPEN_INTEREST, "usual_sessions": USUAL_SESSIONS}}


__all__ = ["build_cost_board", "usual_moves"]
