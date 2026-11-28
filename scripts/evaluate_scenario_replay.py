"""Compare replay outcomes on fixed dates outside the February SPY lesson.

Run with python -m scripts.evaluate_scenario_replay and the local OPRA and Alpaca caches.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from statistics import mean

import pandas as pd

from src.paths import repo_path
from src.topdown.expiry_replay import ReplayMark, ReplayQuote, _connect, _number, mark_outcome
from src.topdown.replay_examples import INTRADAY_DIR, OPRA_DB
from src.topdown.scenario_review import PaperScenario, paper_outcome

ENTRY_DATES = tuple(dt.date(2026, 3, 4) + dt.timedelta(weeks=i) for i in range(8))
EXPIRY_WINDOWS = ((8, 13, 20), (21, 30, 40))
OPTION_FEE = 1.0
LARGE_LOSS = -0.25


def _clock(day: dt.date) -> pd.Timestamp:
    return pd.Timestamp(f"{day} 15:45", tz="America/New_York")


def _stock_prices() -> dict[dt.date, float]:
    dates = {*ENTRY_DATES, *(day + dt.timedelta(days=7) for day in ENTRY_DATES)}
    stocks = {}
    for month in sorted({day.strftime("%Y-%m") for day in dates}):
        file = Path(repo_path(INTRADAY_DIR), "SPY", f"{month}.parquet")
        if not file.exists():
            continue
        bars = pd.read_parquet(file, columns=["t", "c"])
        stamps = pd.to_datetime(bars["t"], utc=True, errors="coerce")
        for day in sorted(d for d in dates if d.strftime("%Y-%m") == month):
            matches = bars.loc[stamps == _clock(day) - pd.Timedelta(minutes=1), "c"]
            price = _number(matches.iloc[0]) if len(matches) == 1 else None
            if price and price > 0:
                stocks[day] = price
    return stocks


def _quotes(conn: sqlite3.Connection, day: dt.date, spot: float | None) -> list[ReplayQuote]:
    rows = conn.execute(
        "SELECT contract, expiration, strike, bid, ask, ts_event FROM opra_chain "
        "WHERE symbol='SPY' AND date=? AND clock_et='15:45' AND LOWER(type)='call' "
        "AND dataset='OPRA.PILLAR' AND schema='cbbo-1m' AND bid > 0 AND ask >= bid",
        (day.isoformat(),),
    )
    return [ReplayQuote(
        "SPY", day.isoformat(), contract, "call", expiry, (dt.date.fromisoformat(expiry) - day).days,
        strike, bid, ask, "OPRA consolidated quotes", stamp, None, spot,
    ) for contract, expiry, strike, bid, ask, stamp in rows if (
        pd.Timestamp(stamp) == _clock(day)
        and contract == f"SPY{dt.date.fromisoformat(expiry):%y%m%d}C{round(strike * 1000):08d}"
    )]


def _select(quotes: list[ReplayQuote], spot: float) -> tuple[ReplayQuote, ...]:
    strikes = sorted({q.strike for q in quotes}, key=lambda strike: (abs(strike - spot), strike))
    by_band = [{q.strike: [] for q in quotes} for _ in EXPIRY_WINDOWS]
    for by_strike, (low, _, high) in zip(by_band, EXPIRY_WINDOWS):
        for quote in quotes:
            if low <= quote.days_to_expiration <= high:
                by_strike[quote.strike].append(quote)
    for strike in strikes:
        if all(band[strike] for band in by_band):
            return tuple(min(band[strike], key=lambda q: (abs(q.days_to_expiration - target), q.expiration))
                         for band, (_, target, _) in zip(by_band, EXPIRY_WINDOWS))
    return ()


def evaluate(conn: sqlite3.Connection) -> dict:
    stocks = _stock_prices()
    cohort = {day: _select(_quotes(conn, day, stocks[day]), stocks[day]) if day in stocks else ()
              for day in ENTRY_DATES}
    missing = {"entry_cases": [], "option": [], "shares": []}
    matched: dict[str, list[tuple[float, float]]] = {k: [] for k in ("guided", "legacy", "shares", "cash")}
    matched_days = set()
    for day, quotes in cohort.items():
        if not quotes:
            missing["entry_cases"].append(day.isoformat())
            continue
        end = day + dt.timedelta(days=7)
        end_quotes = {q.contract: q for q in _quotes(conn, end, stocks.get(end))}
        marks = []
        for quote in quotes:
            later = end_quotes.get(quote.contract)
            marks.append(ReplayMark(
                end.isoformat(), quote.expiration, "Archived quote" if later else "No archived quote",
                stocks.get(end), later.bid if later else None, later.ask if later else None,
                later.stored_timestamp if later else None,
            ))
        scenario = PaperScenario(quotes, end.isoformat(), OPTION_FEE, 0.0)
        for quote, result in zip(quotes, paper_outcome(scenario, marks).results):
            key = f"{day} {quote.expiration}"
            if result.option is None:
                missing["option"].append(key)
            if result.shares_net is None:
                missing["shares"].append(key)
            if result.option is None or result.shares_net is None:
                continue
            matched_days.add(day)
            legacy = mark_outcome(quote, result.mark, OPTION_FEE)
            assert legacy is not None
            starting = scenario.starting_dollars(quote)
            for label, pnl in (("guided", result.option.net), ("legacy", legacy.net), ("shares", result.shares_net), ("cash", 0.0)):
                matched[label].append((pnl, pnl / starting))

    def summarize(rows: list[tuple[float, float]]) -> dict:
        return {
            "n": len(rows),
            "mean_usd": round(mean(pnl for pnl, _ in rows), 2) if rows else None,
            "mean_pct": round(100 * mean(rate for _, rate in rows), 2) if rows else None,
            "worst_pct": round(100 * min(rate for _, rate in rows), 2) if rows else None,
            "losses_at_least_25_pct": sum(rate <= LARGE_LOSS for _, rate in rows),
        }

    return {"first_quote_date": ENTRY_DATES[0].isoformat(), "last_quote_date": ENTRY_DATES[-1].isoformat(),
            "option_fee_per_side": OPTION_FEE, "large_loss_pct": abs(LARGE_LOSS) * 100,
            "planned_cases": len(cohort), "matched_cases": len(matched_days),
            "planned_contracts": 2 * len(cohort), "missing": missing,
            "matched": {label: summarize(rows) for label, rows in matched.items()}}


if __name__ == "__main__":
    with closing(_connect(OPRA_DB)) as archive:
        print(json.dumps(evaluate(archive), indent=2))
