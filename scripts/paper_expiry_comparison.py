"""Run the fixed later-expiration comparison in docs/PREREG_LATER_EXPIRY_20261128.md."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np

from scripts.paper_call_comparison import (
    DAYS, EXCLUDED_FROM, EXCLUDED_TO, OPTION_FEE, SHARES_COST, SYMBOLS, WEEKLY_GRID, Quote,
    _pnl, _quotes, _select, _shares, _spots, _weekly_stats,
)
from src.paths import repo_path
from src.topdown.replay_examples import INTRADAY_DIR, OPRA_DB

PROTOCOL = "docs/PREREG_LATER_EXPIRY_20261128.md"
HOLDS = {"primary_7d": 7, "secondary_21d": 21}
LATER_TARGET, LATER_LOW, LATER_HIGH = 90, 70, 120
DELTA_TOLERANCE = 0.05
LARGE_LOSS = -0.25


def _excluded(day: dt.date) -> bool:
    return EXCLUDED_FROM <= day <= EXCLUDED_TO


def _later(quotes: list[Quote], day: dt.date, spot: float, target_delta: float) -> tuple[Quote | None, list[dict]]:
    nearby = [q for q in quotes if abs(q.strike / spot - 1) <= 0.04]
    if not nearby:
        return None, []
    target = day + dt.timedelta(days=LATER_TARGET)
    expiration = min({dt.date.fromisoformat(q.expiration) for q in nearby}, key=lambda exp: (abs(exp - target), exp))
    audit, matched = [], []
    for q in sorted((q for q in nearby if q.expiration == expiration.isoformat()), key=lambda q: q.strike):
        delta = q.delta(spot, day)
        gap = abs(delta - target_delta) if delta is not None else None
        reason = "Delta unavailable" if gap is None else "Outside delta tolerance" if gap > DELTA_TOLERANCE else "Eligible"
        audit.append({**asdict(q), "delta": delta, "eligibility": reason})
        if reason == "Eligible":
            matched.append((gap, abs(q.strike - spot), q.strike, q))
    return (min(matched, key=lambda row: row[:3])[-1] if matched else None), audit


def _arm(entry: Quote, exit_quote: Quote | None, delta: float | None, spot: float, later_spot: float | None) -> dict:
    arm: dict[str, Any] = {"entry": asdict(entry), "delta": delta, "status": "missing_exit_quote"}
    if exit_quote is None:
        return arm
    pnl, debit = _pnl(entry, exit_quote)
    stress, _ = _pnl(entry, exit_quote, 1.5)
    arm.update(status="marked", exit=asdict(exit_quote), pnl=pnl, stress_pnl=stress, debit=debit,
               ret=pnl / debit, stress_ret=stress / debit, spread_cost=100 * (entry.ask - entry.bid) / 2
               + 100 * (exit_quote.ask - exit_quote.bid) / 2, fees=2 * OPTION_FEE)
    if later_spot is not None and delta is not None:
        arm["delta_shares_pnl"] = _shares(spot, later_spot, 100 * delta)
    return arm


def _case(conn: sqlite3.Connection, symbol: str, day: dt.date, hold: int, spots: dict[dt.date, float]) -> dict:
    end = day + dt.timedelta(days=hold)
    case: dict[str, Any] = {"symbol": symbol, "entry_date": day.isoformat(), "exit_date": end.isoformat(),
                            "entry_spot": spots.get(day), "exit_spot": spots.get(end)}
    if _excluded(end):
        return {**case, "status": "excluded_exit"}
    if day not in spots:
        return {**case, "status": "missing_entry_spot"}
    spot = spots[day]
    near_quotes = _quotes(conn, symbol, day, (day + dt.timedelta(days=23)).isoformat(), (day + dt.timedelta(days=39)).isoformat())
    selected = _select(near_quotes, day, spot)
    if selected is None:
        return {**case, "status": "no_entry_candidate"}
    near, _, near_audit = selected
    near_delta = near.delta(spot, day)
    if near_delta is None:
        return {**case, "status": "missing_entry_delta", "earlier_candidates": near_audit}
    far_quotes = _quotes(conn, symbol, day, (day + dt.timedelta(days=LATER_LOW)).isoformat(),
                         (day + dt.timedelta(days=LATER_HIGH)).isoformat())
    far, far_audit = _later(far_quotes, day, spot, near_delta)
    case.update(earlier_candidates=near_audit, later_candidates=far_audit)
    if far is None:
        return {**case, "status": "no_later_match"}
    if dt.date.fromisoformat(near.expiration) <= end:
        return {**case, "status": "earlier_expires_before_exit"}
    marks = {q.contract: q for exp in {near.expiration, far.expiration} for q in _quotes(conn, symbol, end, exp, exp)}
    later_spot = spots.get(end)
    arms = {"earlier": _arm(near, marks.get(near.contract), near_delta, spot, later_spot),
            "later": _arm(far, marks.get(far.contract), far.delta(spot, day), spot, later_spot)}
    if later_spot is not None:
        case["shares_ret"] = _shares(spot, later_spot, 1 / (spot * (1 + SHARES_COST)))
    status = "matched"
    if later_spot is None:
        status = "missing_exit_spot"
    elif any(arm["status"] != "marked" for arm in arms.values()):
        status = "missing_exit_quote"
    return {**case, "status": status, **arms}


def _distribution(values: list[float]) -> dict:
    if not values:
        return {"n": 0, "mean": None, "median": None, "p10": None, "worst": None, "large_losses": 0}
    return {"n": len(values), "mean": mean(values), "median": median(values),
            "p10": float(np.quantile(values, 0.10)), "worst": min(values),
            "large_losses": sum(value <= LARGE_LOSS for value in values)}


def summarize(cases: list[dict], grid: tuple[dt.date, ...]) -> dict:
    paired: dict[str, list[dict]] = {}
    for case in cases:
        if case["status"] == "matched":
            paired.setdefault(case["entry_date"], []).append(case)
    rows = [row for group in paired.values() for row in group]
    weekly = [paired.get(day.isoformat(), []) for day in grid]

    def by_week(value) -> list[float | None]:
        return [mean(value(r) for r in group) if group else None for group in weekly]

    return {
        "planned": len(cases), "coverage": dict(Counter(case["status"] for case in cases)),
        "matched_cases": len(rows), "matched_weeks": len(paired),
        "later_minus_earlier": _weekly_stats(by_week(lambda r: r["later"]["ret"] - r["earlier"]["ret"])),
        "later_minus_earlier_wider_spread": _weekly_stats(by_week(lambda r: r["later"]["stress_ret"] - r["earlier"]["stress_ret"])),
        "earlier_minus_shares": _weekly_stats(by_week(lambda r: r["earlier"]["ret"] - r["shares_ret"])),
        "later_minus_shares": _weekly_stats(by_week(lambda r: r["later"]["ret"] - r["shares_ret"])),
        "returns": {
            "earlier": _distribution([r["earlier"]["ret"] for r in rows]),
            "later": _distribution([r["later"]["ret"] for r in rows]),
            "earlier_wider_spread": _distribution([r["earlier"]["stress_ret"] for r in rows]),
            "later_wider_spread": _distribution([r["later"]["stress_ret"] for r in rows]),
            "shares": _distribution([r["shares_ret"] for r in rows]),
        },
        "mean_starting_dollars": {arm: mean(r[arm]["debit"] for r in rows) if rows else None for arm in ("earlier", "later")},
        "dollars_per_contract": {arm: mean(r[arm]["pnl"] for r in rows) if rows else None for arm in ("earlier", "later")},
        "delta_shares_dollars": {arm: mean(r[arm].get("delta_shares_pnl", 0.0) for r in rows) if rows else None
                                 for arm in ("earlier", "later")},
        "mean_round_trip_spread_cost": {arm: mean(r[arm]["spread_cost"] for r in rows) if rows else None
                                        for arm in ("earlier", "later")},
    }


def evaluate(opra_db: str = OPRA_DB, intraday_dir: str = INTRADAY_DIR) -> dict:
    source = Path(repo_path(opra_db)).resolve().as_uri() + "?mode=ro"
    dates = set(DAYS) | {day + dt.timedelta(days=hold) for day in DAYS for hold in HOLDS.values()}
    results: dict[str, Any] = {"schema_version": 1, "protocol": PROTOCOL, "symbols": SYMBOLS, "clock_et": "15:45",
                               "costs": {"option_fee_per_side": OPTION_FEE, "shares_cost_per_side": SHARES_COST,
                                         "wider_spread_half_spread_factor": 1.5}, "holds": {}}
    with closing(sqlite3.connect(source, uri=True)) as conn:
        spots = {symbol: _spots(symbol, dates, intraday_dir) for symbol in SYMBOLS}
        for label, hold in HOLDS.items():
            cases = [_case(conn, symbol, day, hold, spots[symbol]) for symbol in SYMBOLS for day in DAYS]
            results["holds"][label] = {
                "hold_days": hold, "summary": summarize(cases, WEEKLY_GRID),
                "by_year": {year: summarize([c for c in cases if c["entry_date"].startswith(str(year))],
                                            tuple(day for day in WEEKLY_GRID if day.year == year)) for year in (2025, 2026)},
                "cases": cases,
            }
    return results


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
