"""Original inputs and exact-date paper outcomes for the guided review."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from src.paths import repo_path

from .expiry_replay import (
    ARCHIVE_DB, CONTRACT_MULTIPLIER, EQUITY_DB, MarkOutcome, ReplayMark, ReplayQuote,
    _date, _read_timeline, load_replay_timeline, mark_outcome, read_replay_quotes,
)

BOOK_DB = "data/scenario_replays.db"


@dataclass(frozen=True)
class PaperScenario:
    quotes: tuple[ReplayQuote, ...]
    comparison_day: str
    option_fee: float
    shares_fee_per_side: float
    example_marks: tuple[ReplayMark, ...] = ()

    @property
    def first(self) -> ReplayQuote:
        return self.quotes[0]

    def starting_dollars(self, quote: ReplayQuote) -> float:
        return round(quote.ask * CONTRACT_MULTIPLIER + self.option_fee, 2)


@dataclass(frozen=True)
class PaperResult:
    mark: ReplayMark
    option: MarkOutcome | None
    shares_net: float | None


@dataclass(frozen=True)
class PaperOutcome:
    entry_stock: float | None
    comparison_stock: float | None
    results: tuple[PaperResult, ...]

    @property
    def complete(self) -> bool:
        return all(result.option is not None and result.shares_net is not None for result in self.results)


@dataclass(frozen=True)
class SavedPaperScenario:
    id: str
    scenario: PaperScenario
    reviewed: bool


def shared_stock(prices: Sequence[float | None]) -> float | None:
    values = {price for price in prices if price is not None and math.isfinite(price) and price > 0}
    return next(iter(values)) if len(values) == 1 else None


def paper_outcome(scenario: PaperScenario, marks: Sequence[ReplayMark]) -> PaperOutcome:
    by_expiry = {mark.expiration: mark for mark in marks if mark.day == scenario.comparison_day}
    entry = shared_stock([quote.recorded_stock_price for quote in scenario.quotes])
    end = shared_stock([mark.stock_price for mark in by_expiry.values()])
    results = []
    for quote in scenario.quotes:
        mark = by_expiry.get(quote.expiration, ReplayMark(scenario.comparison_day, quote.expiration, "No archived quote"))
        starting = scenario.starting_dollars(quote)
        shares_net = None
        if entry is not None and end is not None and starting > scenario.shares_fee_per_side:
            shares = (starting - scenario.shares_fee_per_side) / entry
            shares_net = round(shares * end - scenario.shares_fee_per_side - starting, 2)
        results.append(PaperResult(mark, mark_outcome(quote, mark, scenario.option_fee), shares_net))
    return PaperOutcome(entry, end, tuple(results))


def load_paper_outcome(scenario: PaperScenario, *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB) -> PaperOutcome:
    if scenario.example_marks:
        marks = scenario.example_marks
    else:
        try:
            marks = tuple(load_replay_timeline(
                scenario.quotes, chain_db=chain_db, equity_db=equity_db, comparison_day=scenario.comparison_day,
            ))
        except sqlite3.Error:
            marks = tuple(ReplayMark(scenario.comparison_day, q.expiration, "Archive unavailable") for q in scenario.quotes)
    return paper_outcome(scenario, marks)


def _decode(payload: str) -> PaperScenario:
    data = json.loads(payload)
    if data["version"] != 1:
        raise ValueError("Unsupported paper scenario version.")
    quotes = read_replay_quotes(data["quotes"])
    day = data["comparison_day"]
    if _date(day) is None or not quotes[0].snapshot_date < day < quotes[0].expiration:
        raise ValueError("The comparison date must fall after the quote date and before the earliest expiration.")
    fees = (data["option_fee"], data["shares_fee_per_side"])
    if any(not isinstance(fee, (int, float)) or not 0 <= fee <= 100_000 for fee in fees):
        raise ValueError("Paper fees must be between $0 and $100,000.")
    example = data["example_marks"]
    if example:
        if len(example) != len(quotes) or any(mark.get("day") != day for mark in example):
            raise ValueError("Worked example marks must match the comparison date.")
        entries = [ReplayMark(q.snapshot_date, q.expiration, "Entry snapshot", q.recorded_stock_price, q.bid, q.ask)
                   for q in quotes]
        example = [mark for mark in _read_timeline([*(asdict(mark) for mark in entries), *example], quotes) if mark.day == day]
    return PaperScenario(quotes, day, *fees, example_marks=tuple(example))


def save_scenario(scenario: PaperScenario, *, db_path: str = BOOK_DB) -> str:
    payload = json.dumps({"version": 1, **asdict(scenario)}, sort_keys=True, allow_nan=False)
    _decode(payload)
    key = hashlib.sha256(payload.encode()).hexdigest()
    path = Path(repo_path(db_path))
    path.parent.mkdir(parents=True, exist_ok=True)
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS scenario_replays ("
            "id TEXT PRIMARY KEY, payload TEXT NOT NULL, saved_at TEXT NOT NULL, reviewed_at TEXT)"
        )
        conn.execute("INSERT OR IGNORE INTO scenario_replays VALUES (?, ?, ?, NULL)", (key, payload, now))
    return key


def saved_scenarios(*, db_path: str = BOOK_DB) -> list[SavedPaperScenario]:
    path = Path(repo_path(db_path))
    if not path.exists():
        return []
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        return [SavedPaperScenario(key, _decode(payload), reviewed is not None)
                for key, payload, reviewed in conn.execute(
                    "SELECT id, payload, reviewed_at FROM scenario_replays ORDER BY saved_at DESC"
                )]


def mark_reviewed(key: str, *, db_path: str = BOOK_DB) -> None:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    with closing(sqlite3.connect(repo_path(db_path))) as conn, conn:
        conn.execute("UPDATE scenario_replays SET reviewed_at = COALESCE(reviewed_at, ?) WHERE id = ?", (now, key))
