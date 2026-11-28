"""Run the fixed historical call comparison in docs/PAPER_CALL_COMPARISON.md."""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np
import pandas as pd

from src.data_quality import implied_vol_from_price
from src.intraday.stats import block_bootstrap_means
from src.paths import repo_path
from src.topdown.replay_examples import INTRADAY_DIR, OPRA_DB
from src.utils import bs_delta

SYMBOLS = ("SPY", "QQQ", "IWM")
FIRST = dt.date(2025, 1, 8)
LAST = dt.date(2026, 9, 23)
EXCLUDED_FROM = dt.date(2026, 2, 1)
EXCLUDED_TO = dt.date(2026, 4, 30)
OPTION_FEE = 1.0
SHARES_COST = 0.0005
CLOCK = "15:45"
WEEK = dt.timedelta(days=7)
WEEKLY_GRID = tuple(FIRST + offset * WEEK for offset in range((LAST - FIRST).days // 7 + 1))
DAYS = tuple(day for day in WEEKLY_GRID if day + WEEK < EXCLUDED_FROM or day > EXCLUDED_TO)


@dataclass(frozen=True)
class Quote:
    contract: str
    expiration: str
    strike: float
    bid: float
    ask: float
    bid_size: float
    ask_size: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2

    @property
    def relative_width(self) -> float:
        return (self.ask - self.bid) / self.mid

    def delta(self, spot: float, day: dt.date) -> float | None:
        years = (dt.date.fromisoformat(self.expiration) - day).days / 365
        iv = implied_vol_from_price("call", spot, self.strike, years, 0.04, self.mid)
        return float(bs_delta("call", spot, self.strike, years, 0.04, iv)) if iv is not None else None


def _clock(day: dt.date) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {CLOCK}", tz="America/New_York")


def _spots(symbol: str, days: set[dt.date], intraday_dir: str) -> dict[dt.date, float]:
    by_month: dict[str, list[dt.date]] = {}
    for day in sorted(days):
        by_month.setdefault(day.strftime("%Y-%m"), []).append(day)
    prices = {}
    for month, group in by_month.items():
        file = Path(repo_path(intraday_dir), symbol, f"{month}.parquet")
        if not file.is_file():
            continue
        bars = pd.read_parquet(file, columns=["t", "c"])
        stamps = pd.to_datetime(bars["t"], utc=True, errors="coerce")
        for day in group:
            matches = bars.loc[stamps == _clock(day) - pd.Timedelta(minutes=1), "c"]
            if len(matches) == 1:
                price = float(matches.iloc[0])
                if math.isfinite(price) and price > 0:
                    prices[day] = price
    return prices


def _quotes(conn: sqlite3.Connection, symbol: str, day: dt.date, low: str, high: str) -> list[Quote]:
    rows = conn.execute(
        "SELECT contract,expiration,strike,bid,ask,bid_size,ask_size,ts_event FROM opra_chain "
        "WHERE symbol=? AND date=? AND clock_et=? AND expiration BETWEEN ? AND ? "
        "AND dataset='OPRA.PILLAR' AND schema='cbbo-1m' AND LOWER(type)='call' "
        "AND bid>0 AND ask>=bid AND bid_size>=1 AND ask_size>=1",
        (symbol, day.isoformat(), CLOCK, low, high),
    )
    stamp = _clock(day).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%S")
    return [
        Quote(*row[:-1]) for row in rows
        if all(math.isfinite(value) for value in row[2:7])
        and row[0] == f"{symbol}{dt.date.fromisoformat(row[1]):%y%m%d}C{round(row[2] * 1000):08d}"
        and row[-1].startswith(stamp) and pd.Timestamp(row[-1]) == _clock(day)
    ]


def _select(quotes: list[Quote], day: dt.date, spot: float) -> tuple[Quote, Quote, list[dict]] | None:
    nearby = [quote for quote in quotes if abs(quote.strike / spot - 1) <= 0.04]
    if not nearby:
        return None
    target = day + dt.timedelta(days=30)
    expiration = min({dt.date.fromisoformat(q.expiration) for q in nearby}, key=lambda exp: (abs(exp - target), exp))
    chain = [q for q in nearby if q.expiration == expiration.isoformat()]
    base = min(chain, key=lambda q: (abs(q.strike - spot), q.strike))
    base_delta = base.delta(spot, day)
    audit = []
    matched = []
    for q in sorted(chain, key=lambda q: q.strike):
        delta = q.delta(spot, day)
        gap = abs(delta - base_delta) if delta is not None and base_delta is not None else None
        reason = "Delta unavailable" if gap is None else "Outside delta tolerance" if gap > 0.06 else "Eligible"
        audit.append({**asdict(q), "delta": delta, "eligibility": reason})
        if reason == "Eligible":
            matched.append((q.relative_width, gap, q.strike, q))
    challenger = min(matched, key=lambda row: row[:3])[-1] if matched else base
    return base, challenger, audit


def _pnl(entry: Quote, exit: Quote, width_factor: float = 1.0) -> tuple[float, float]:
    buy = entry.mid + width_factor * (entry.ask - entry.mid)
    sell = max(0.0, exit.mid - width_factor * (exit.mid - exit.bid))
    return 100 * (sell - buy) - 2 * OPTION_FEE, 100 * buy + OPTION_FEE


def _shares(spot: float, later: float, quantity: float) -> float:
    return quantity * (later * (1 - SHARES_COST) - spot * (1 + SHARES_COST))


def _case(conn: sqlite3.Connection, symbol: str, day: dt.date, spots: dict[dt.date, float]) -> dict[str, Any]:
    end = day + WEEK
    case = {"symbol": symbol, "entry_date": day.isoformat(), "exit_date": end.isoformat(),
            "entry_spot": spots.get(day), "exit_spot": spots.get(end)}
    if day not in spots:
        return {**case, "status": "missing_entry_spot"}
    quotes = _quotes(conn, symbol, day, (day + dt.timedelta(days=23)).isoformat(), (day + dt.timedelta(days=39)).isoformat())
    selected = _select(quotes, day, spots[day])
    case["usable_entry_quotes"] = len(quotes)
    if selected is None:
        return {**case, "status": "no_entry_candidate"}
    base, challenger, candidates = selected
    case["entry_candidates"] = candidates
    marks = {q.contract: q for q in _quotes(conn, symbol, end, base.expiration, base.expiration)}
    arms = {}
    for label, entry in (("baseline", base), ("challenger", challenger)):
        exit_quote = marks.get(entry.contract)
        delta = entry.delta(spots[day], day)
        arm: dict[str, Any] = {"entry": asdict(entry), "delta": delta, "status": "missing_exit_quote"}
        arms[label] = arm
        if exit_quote is None:
            continue
        pnl, debit = _pnl(entry, exit_quote)
        stress, _ = _pnl(entry, exit_quote, 1.5)
        arm.update(status="marked", exit=asdict(exit_quote), pnl=pnl, debit=debit, stress_pnl=stress)
        if end in spots:
            arm["equal_dollar_shares_pnl"] = _shares(spots[day], spots[end], debit / (spots[day] * (1 + SHARES_COST)))
            if delta is not None:
                arm["delta_shares_pnl"] = _shares(spots[day], spots[end], 100 * delta)
    status = "matched"
    if arms["baseline"]["delta"] is None:
        status = "missing_entry_delta"
    elif end not in spots:
        status = "missing_exit_spot"
    elif any(arm["status"] != "marked" for arm in arms.values()):
        status = "missing_exit_quote"
    return {**case, "status": status, **arms}


def _weekly_stats(values: list[float | None]) -> dict:
    valid = [value for value in values if value is not None]
    if not valid:
        return {"weeks": 0, "mean": None, "ci95": None}
    numerator = block_bootstrap_means([value or 0.0 for value in values], block=4)
    denominator = block_bootstrap_means([float(value is not None) for value in values], block=4)
    ci = np.quantile(numerator[denominator > 0] / denominator[denominator > 0], [0.025, 0.975])
    return {"weeks": len(valid), "mean": mean(valid), "ci95": ci.tolist() if len(valid) >= 4 else None}


def summarize(cases: list[dict], days: tuple[dt.date, ...]) -> dict:
    paired: dict[str, list[dict]] = {}
    for case in cases:
        if case["status"] == "matched":
            paired.setdefault(case["entry_date"], []).append(case)
    rows = [row for group in paired.values() for row in group]
    weekly = [paired.get(day.isoformat(), []) for day in days]

    def difference(group: list[dict], field: str) -> float | None:
        return mean((r["challenger"][field] - r["baseline"][field]) / r["baseline"]["debit"] for r in group) if group else None

    def portfolio(label: str, field: str) -> dict:
        if not rows:
            return {"mean_dollars": None, "net_dollars": None, "max_drawdown": None}
        equity = 100_000 + np.cumsum([0.0, *(sum(r[label][field] for r in group) for group in weekly)])
        return {"mean_dollars": mean(r[label][field] for r in rows), "net_dollars": float(equity[-1] - equity[0]),
                "max_drawdown": float(np.min(equity / np.maximum.accumulate(equity) - 1))}

    return {
        "planned": len(cases), "coverage": dict(Counter(r["status"] for r in cases)),
        "both_marked_fraction": len(rows) / len(cases) if cases else None,
        "identical": sum(r["baseline"]["entry"]["contract"] == r["challenger"]["entry"]["contract"] for r in rows),
        "paired_crossed": _weekly_stats([difference(group, "pnl") for group in weekly]),
        "paired_spread_stress": _weekly_stats([difference(group, "stress_pnl") for group in weekly]),
        "books": {label: {field: portfolio(label, field) for field in (
            "pnl", "stress_pnl", "equal_dollar_shares_pnl", "delta_shares_pnl",
        )} for label in ("baseline", "challenger")},
    }


def evaluate(opra_db: str = OPRA_DB, intraday_dir: str = INTRADAY_DIR) -> dict:
    source = Path(repo_path(opra_db)).resolve().as_uri() + "?mode=ro"
    dates = set(DAYS) | {day + WEEK for day in DAYS}
    cases = []
    with closing(sqlite3.connect(source, uri=True)) as conn:
        for symbol in SYMBOLS:
            spots = _spots(symbol, dates, intraday_dir)
            cases.extend(_case(conn, symbol, day, spots) for day in DAYS)
    return {
        "schema_version": 1, "protocol": "docs/PAPER_CALL_COMPARISON.md", "symbols": SYMBOLS, "clock_et": CLOCK,
        "summary": summarize(cases, WEEKLY_GRID),
        "by_year": {year: summarize([case for case in cases if case["entry_date"].startswith(str(year))],
                                    tuple(day for day in WEEKLY_GRID if day.year == year)) for year in (2025, 2026)},
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
