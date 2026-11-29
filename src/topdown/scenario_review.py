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

from src.breakout.refresh import completed_session as _completed_session
from src.data_quality import holiday_calendar_covers, is_trading_day
from src.paths import repo_path

from .expiry_replay import (
    ARCHIVE_DB, CONTRACT_MULTIPLIER, EQUITY_DB, MarkOutcome, ReplayMark, ReplayQuote,
    _date, _read_timeline, load_replay_timeline, mark_outcome, read_replay_quotes,
)

BOOK_DB = "data/scenario_replays.db"
ARCHIVES = ("daily", "opra")


@dataclass(frozen=True)
class PaperScenario:
    quotes: tuple[ReplayQuote, ...]
    comparison_day: str
    option_fee: float
    shares_fee_per_side: float
    example_marks: tuple[ReplayMark, ...] = ()
    expectation: str | None = None  # "shares", "option:<expiration>" or "unsure", saved before the reveal
    archive: str = "daily"  # "daily" evening archive or "opra" weekly historical quotes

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


@dataclass(frozen=True)
class TickerArchive:
    """What the local option archive can compare for one ticker."""
    symbol: str
    sessions: tuple[str, ...]  # archived quote dates, oldest first
    completed_session: str | None
    gaps: tuple[str, ...]  # exchange sessions since the first archived date with no capture

    @property
    def latest(self) -> str | None:
        return self.sessions[-1] if self.sessions else None

    @property
    def comparison_dates(self) -> tuple[str, ...]:
        """Archived dates that have at least one earlier archived quote date to start from."""
        return self.sessions[1:]

    @property
    def thin(self) -> bool:
        return len(self.sessions) < 2


def ticker_archive(symbol: str, *, chain_db: str = ARCHIVE_DB, now: dt.datetime | None = None) -> TickerArchive:
    """Archived quote dates and missing exchange sessions. An unavailable archive raises a SQLite error."""
    from .expiry_replay import replay_sessions

    symbol = symbol.strip().upper()
    sessions = tuple(sorted(replay_sessions(symbol, chain_db=chain_db)))
    completed = _completed_session(now)
    gaps: list[str] = []
    if sessions and completed:
        day = dt.date.fromisoformat(sessions[0])
        end = dt.date.fromisoformat(max(completed, sessions[-1]))
        while day <= end and holiday_calendar_covers(day.year):
            if is_trading_day(day) and day.isoformat() not in sessions:
                gaps.append(day.isoformat())
            day += dt.timedelta(days=1)
    return TickerArchive(symbol, sessions, completed, tuple(gaps))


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


def load_paper_outcome(scenario: PaperScenario, *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB,
                       opra_db: str | None = None) -> PaperOutcome:
    if scenario.archive == "opra":
        from .opra_replay import REPLAY_DB

        chain_db = opra_db or REPLAY_DB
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
    if data["version"] not in (1, 2):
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
    expectation = data.get("expectation") if data["version"] == 2 else None
    archive = data.get("archive", "daily") if data["version"] == 2 else "daily"
    if archive not in ARCHIVES:
        raise ValueError("Unknown paper scenario archive.")
    if expectation is not None and expectation not in expectation_choices(quotes):
        raise ValueError("The saved expectation does not match these contracts.")
    return PaperScenario(quotes, day, *fees, example_marks=tuple(example), expectation=expectation, archive=archive)


def expectation_choices(quotes: Sequence[ReplayQuote]) -> tuple[str, ...]:
    return ("shares", *(f"option:{q.expiration}" for q in quotes), "unsure")


def save_scenario(scenario: PaperScenario, *, db_path: str = BOOK_DB) -> str:
    payload = json.dumps({"version": 2, **asdict(scenario)}, sort_keys=True, allow_nan=False)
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


def returns(scenario: PaperScenario, outcome: PaperOutcome) -> dict[str, float | None]:
    """After-cost return on starting dollars for shares and each option, keyed like the expectation."""
    out: dict[str, float | None] = {}
    first = outcome.results[0] if outcome.results else None
    start = scenario.starting_dollars(scenario.first)
    out["shares"] = first.shares_net / start if first and first.shares_net is not None and start else None
    for quote, result in zip(scenario.quotes, outcome.results):
        start = scenario.starting_dollars(quote)
        out[f"option:{quote.expiration}"] = result.option.net / start if result.option and start else None
    return out


def best_choice(scenario: PaperScenario, outcome: PaperOutcome) -> str | None:
    """The best after-cost return, only when every choice has a result."""
    values = returns(scenario, outcome)
    if any(value is None for value in values.values()):
        return None
    return max(values, key=lambda key: values[key])  # type: ignore[arg-type,return-value]


def audit_record(scenario: PaperScenario, outcome: PaperOutcome | None) -> dict:
    """Exact inputs, quotes, timestamps and results for the Data and methods export."""
    record: dict = {
        "schema": "paper_scenario_audit/1",
        "inputs": {"version": 2, **asdict(scenario)},
        "model": {
            "option_entry": "recorded ask x 100 + option fee", "option_exit": "recorded bid x 100 - option fee",
            "contract_multiplier": CONTRACT_MULTIPLIER,
            "shares_benchmark": "same starting dollars as the earliest-expiring option, fractional shares at the "
                                "recorded share prices, share fee each way, no dividends, idle cash earns zero",
            "break_even_at_expiry": "strike + (ask x 100 + entry fee) / 100 for calls; strike - that for puts",
        },
        "outcome": None,
    }
    if outcome is not None:
        record["outcome"] = {
            "entry_stock": outcome.entry_stock, "comparison_stock": outcome.comparison_stock,
            "returns_on_starting_dollars": returns(scenario, outcome),
            "results": [{"mark": asdict(r.mark), "option": asdict(r.option) if r.option else None,
                         "shares_net": r.shares_net} for r in outcome.results],
        }
    return record


def _usd(value: float, *, signed: bool = False) -> str:
    sign = "−" if value < 0 else "+" if signed and value > 0 else ""
    return f"{sign}${abs(value):,.2f}"


def option_labels(scenario: PaperScenario) -> dict[str, str]:
    """Plain names in expiration order: earlier and later (with a middle one for three contracts)."""
    names = {2: ("Earlier-expiring", "Later-expiring"), 3: ("Earliest-expiring", "Middle", "Latest-expiring")}
    order = sorted(scenario.quotes, key=lambda q: q.expiration)
    prefixes = names.get(len(order), tuple(f"Option {i + 1}" for i in range(len(order))))
    return {f"option:{q.expiration}": f"{prefix} {q.option_type}" for prefix, q in zip(prefixes, order)}


def choice_label(scenario: PaperScenario, key: str) -> str:
    if key == "shares":
        return "Same dollars in shares"
    if key == "unsure":
        return "Not sure"
    return f"{option_labels(scenario)[key]} ({key.split(':', 1)[1]})"


def headline(scenario: PaperScenario, outcome: PaperOutcome) -> str:
    """One sentence about what happened between the quote date and the comparison date."""
    symbol, start, end = scenario.first.symbol, scenario.first.snapshot_date, scenario.comparison_day
    if outcome.entry_stock is not None and outcome.comparison_stock is not None:
        move = outcome.comparison_stock / outcome.entry_stock - 1
        verb = "rose" if move > 0 else "fell" if move < 0 else "was unchanged"
        text = (f"{symbol} {verb}{f' {abs(move):.2%}' if move else ''} from {_usd(outcome.entry_stock)} to "
                f"{_usd(outcome.comparison_stock)} between {start} and {end}")
    else:
        text = f"{symbol}'s recorded share price is unavailable for {start} to {end}"
    values = returns(scenario, outcome)
    missing = [choice_label(scenario, key).lower() for key, value in values.items() if value is None]
    best = best_choice(scenario, outcome)
    if best is not None:
        nets = {"shares": outcome.results[0].shares_net,
                **{f"option:{q.expiration}": r.option.net if r.option else None
                   for q, r in zip(scenario.quotes, outcome.results)}}
        return (f"{text}, and {choice_label(scenario, best).lower()} finished best after costs "
                f"({_usd(nets[best] or 0.0, signed=True)}, {values[best]:+.1%} of starting dollars).")
    noun = "has" if len(missing) == 1 else "have"
    return f"{text}; {', '.join(missing)} {noun} no usable result on {end}, so the comparison is incomplete."
