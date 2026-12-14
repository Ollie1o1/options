"""Read archived single-leg quotes for an educational expiry comparison."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import sqlite3
from contextlib import closing
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional, Sequence
from zoneinfo import ZoneInfo

from src.chain_archive import quote_tables
from src.paths import repo_path

ARCHIVE_DB = "data/chain_archive.db"
EQUITY_DB = "data/equity_ohlcv.db"
CONTRACT_MULTIPLIER = 100
_CONTRACT_ID = re.compile(r"([A-Z]{1,6})\s*(\d{6})([CP])(\d{8})")


@dataclass(frozen=True)
class ReplayQuote:
    symbol: str
    snapshot_date: str
    contract: str
    option_type: str
    expiration: str
    days_to_expiration: int
    strike: float
    bid: float
    ask: float
    source: Optional[str]
    stored_timestamp: Optional[str]
    last_trade_at: Optional[str]
    recorded_stock_price: Optional[float]
    quote_at: Optional[str] = None
    fetched_at: Optional[str] = None


@dataclass(frozen=True)
class ExpiryOutcome:
    max_loss: float
    break_even: Optional[float]
    bid_ask_gap: float
    pnl_at_ask: float
    pnl_at_midpoint: float


@dataclass(frozen=True)
class ReplayScenario:
    quotes: tuple[ReplayQuote, ...]
    expiration_price: float
    fee: float
    earnings: Optional[ArchivedEarnings] = None
    marks: Optional[tuple[ReplayMark, ...]] = None
    view_day: Optional[str] = None


@dataclass(frozen=True)
class ArchivedEarnings:
    day: str
    observed_at: str
    source: str


@dataclass(frozen=True)
class ArchiveDay:
    day: str
    market_session: bool
    rows: int
    expiries: int
    status: str


@dataclass(frozen=True)
class ArchiveHealth:
    completed_session: Optional[str]
    capture_status: str
    last_capture: Optional[str]
    usable_contracts: int
    contracts_with_later_quote: Optional[int]
    only_changed_provider: int


@dataclass(frozen=True)
class ReplayMark:
    day: str
    expiration: str
    status: str
    stock_price: Optional[float] = None
    bid: Optional[float] = None
    ask: Optional[float] = None
    snapshot_at: Optional[str] = None
    quote_at: Optional[str] = None


@dataclass(frozen=True)
class MarkOutcome:
    midpoint_change: float
    spread_cost: float
    fees: float
    net: float


def _connect(chain_db: str) -> sqlite3.Connection:
    return sqlite3.connect(Path(repo_path(chain_db)).resolve().as_uri() + "?mode=ro", uri=True)


def _number(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def _date(value: Any) -> Optional[dt.date]:
    try:
        day = dt.date.fromisoformat(value)
    except (TypeError, ValueError):
        return None
    return day if day.isoformat() == value else None


def archive_version(path: str) -> tuple[tuple[int, int], ...]:
    """Include SQLite WAL changes when invalidating a cached read."""
    resolved = repo_path(path)
    changes = []
    for filename in (resolved, resolved + "-wal"):
        try:
            stat = Path(filename).stat()
            changes.append((stat.st_mtime_ns, stat.st_size))
        except OSError:
            changes.append((0, 0))
    return tuple(changes)


def replay_sessions(symbol: str, *, chain_db: str = ARCHIVE_DB) -> list[str]:
    """Return up to sixty recorded sessions. An unavailable archive raises a SQLite error."""
    with closing(_connect(chain_db)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT snap_date FROM chain_snapshots WHERE symbol = ? ORDER BY snap_date DESC LIMIT 60",
            (symbol.upper().strip(),),
        ).fetchall()
    return [day for (day,) in rows if _date(day) is not None]


def load_replay_quotes(
    symbol: str, snapshot_date: str, option_type: str, *, chain_db: str = ARCHIVE_DB,
) -> list[ReplayQuote]:
    """Load two-sided, standard-looking contracts from the exact recorded session."""
    symbol = symbol.upper().strip()
    session = _date(snapshot_date)
    root = symbol.replace(".", "").replace("-", "")
    if session is None or option_type not in ("call", "put") or not re.fullmatch(r"[A-Z]{1,6}", root):
        return []

    with closing(_connect(chain_db)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chain_snapshots)")}
        provenance = ", ".join(
            f"q.{name}" if name in columns else "NULL" for name in ("source", "snapshot_ts", "last_trade_time", "spot")
        )
        times = "NULL, NULL"
        join = ""
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_quote_times'").fetchone():
            times = "t.quote_at, t.fetched_at"
            join = "LEFT JOIN archive_quote_times t ON q.contract=t.contract AND q.snap_date=t.snap_date "
        rows = conn.execute(
            f"SELECT q.contract, q.expiration, q.strike, q.bid, q.ask, {provenance}, {times} "
            f"FROM chain_snapshots q {join}WHERE q.symbol=? AND q.snap_date=? AND LOWER(q.type)=? "
            "ORDER BY q.expiration, q.strike, q.contract",
            (symbol, snapshot_date, option_type),
        ).fetchall()

    quotes: list[ReplayQuote] = []
    for contract, expires, strike_raw, bid_raw, ask_raw, source, stored_at, trade_at, spot_raw, quote_at, fetched_at in rows:
        expiry = _date(expires)
        identity = _CONTRACT_ID.fullmatch(str(contract))
        strike, bid, ask = _number(strike_raw), _number(bid_raw), _number(ask_raw)
        if expiry is None or expiry < session or identity is None or strike is None or strike <= 0:
            continue
        if bid is None or ask is None or not 0 < bid <= ask:
            continue
        expected = root, expiry.strftime("%y%m%d"), option_type[0].upper()
        if identity.groups()[:3] != expected or int(identity.group(4)) / 1000 != strike:
            continue
        spot = _number(spot_raw)
        quotes.append(ReplayQuote(
            symbol, snapshot_date, contract, option_type, expires, (expiry - session).days, strike, bid, ask,
            source or None, stored_at or None, trade_at or None, spot if spot is not None and spot > 0 else None,
            quote_at or None, fetched_at or None,
        ))
    return quotes


def expiry_outcome(quote: ReplayQuote, expiration_price: float, fee: float) -> ExpiryOutcome:
    """Cash-equivalent payoff of one hypothetical long contract, at its own expiration."""
    if not math.isfinite(expiration_price) or expiration_price < 0 or not math.isfinite(fee) or fee < 0:
        raise ValueError("The expiration price and fee must be finite and non-negative")
    is_call = quote.option_type == "call"
    intrinsic = max(0.0, expiration_price - quote.strike if is_call else quote.strike - expiration_price)
    cost_at_ask = quote.ask * CONTRACT_MULTIPLIER + fee
    cost_at_midpoint = (quote.bid + quote.ask) / 2 * CONTRACT_MULTIPLIER + fee
    break_even = quote.strike + (cost_at_ask / CONTRACT_MULTIPLIER) * (1 if is_call else -1)
    return ExpiryOutcome(
        max_loss=round(cost_at_ask, 2),
        break_even=round(break_even, 4) if break_even >= 0 else None,
        bid_ask_gap=round((quote.ask - quote.bid) * CONTRACT_MULTIPLIER, 2),
        pnl_at_ask=round(intrinsic * CONTRACT_MULTIPLIER - cost_at_ask, 2),
        pnl_at_midpoint=round(intrinsic * CONTRACT_MULTIPLIER - cost_at_midpoint, 2),
    )


def replay_record(
    quotes: Sequence[ReplayQuote], expiration_price: float, fee: float, *, earnings: Optional[ArchivedEarnings] = None,
    marks: Optional[Sequence[ReplayMark]] = None,
    view_day: Optional[str] = None,
) -> dict[str, Any]:
    """Freeze inputs and dollar results under a versioned comparison schema."""
    return {
        "schema_version": 2 if marks is not None else 1,
        **({"timeline": [asdict(mark) for mark in marks], "timeline_view_day": view_day} if marks is not None else {}),
        "model": "Single long option, cash-equivalent payoff at its own expiration",
        "entry_price_assumptions": ["archived ask", "archived midpoint (sensitivity)"],
        "contract_multiplier_assumed": CONTRACT_MULTIPLIER,
        "scenario_stock_price_usd": expiration_price,
        "simulated_entry_fee_usd_per_contract": fee,
        "archived_earnings": asdict(earnings) if earnings is not None else None,
        "comparisons": [
            {"quote": asdict(quote), "outcome_usd": asdict(expiry_outcome(quote, expiration_price, fee))}
            for quote in quotes
        ],
    }


def read_replay_record(payload: bytes) -> ReplayScenario:
    """Restore the original inputs and ignore uploaded outcome values."""
    if len(payload) > 512 * 1024:
        raise ValueError("Replay files must be 512 KB or smaller.")
    try:
        record = json.loads(payload)
    except (ValueError, RecursionError) as exc:
        raise ValueError("This file does not contain a readable replay.") from exc
    if not isinstance(record, dict) or type(record.get("schema_version")) is not int or record["schema_version"] not in (1, 2):
        raise ValueError("This replay version is unsupported.")
    comparisons = record.get("comparisons")
    if record.get("contract_multiplier_assumed") != CONTRACT_MULTIPLIER or not isinstance(comparisons, list) or len(comparisons) not in (2, 3):
        raise ValueError("Select a replay with two or three standard contracts.")

    try:
        quotes = read_replay_quotes([comparison["quote"] for comparison in comparisons])
    except (KeyError, TypeError) as exc:
        raise ValueError("The replay contains invalid contract inputs.") from exc
    price = _number(record.get("scenario_stock_price_usd"))
    fee = _number(record.get("simulated_entry_fee_usd_per_contract"))
    if price is None or fee is None or not 0 <= price <= 1_000_000 or not 0 <= fee <= 100_000:
        raise ValueError("The saved scenario price or fee is outside the supported range.")
    earnings = None
    if record.get("archived_earnings") is not None:
        try:
            earnings = ArchivedEarnings(**record["archived_earnings"])
        except TypeError as exc:
            raise ValueError("The replay contains an invalid earnings record.") from exc
        if not _valid_earnings(earnings, quotes[0].snapshot_date):
            raise ValueError("The earnings record does not match the replay session.")
    marks = _read_timeline(record.get("timeline"), quotes) if record["schema_version"] == 2 else None
    view_day = record.get("timeline_view_day") if marks is not None else None
    if view_day is not None and (view_day == quotes[0].snapshot_date or not any(mark.day == view_day for mark in marks or ())):
        raise ValueError("The saved comparison date is unavailable in this timeline.")
    return ReplayScenario(quotes, price, fee, earnings, marks, view_day)


def read_replay_quotes(values: Any) -> tuple[ReplayQuote, ...]:
    if not isinstance(values, list) or len(values) not in (2, 3):
        raise ValueError("Select two or three standard contracts.")
    quotes = []
    for value in values:
        try:
            quote = ReplayQuote(**value)
            root = quote.symbol.replace(".", "").replace("-", "")
            expiry, session = _date(quote.expiration), _date(quote.snapshot_date)
            identity = _CONTRACT_ID.fullmatch(quote.contract)
            if expiry is None or session is None or identity is None or quote.option_type not in ("call", "put"):
                raise ValueError
            if quote.days_to_expiration != (expiry - session).days or quote.days_to_expiration < 0:
                raise ValueError
            if identity.groups()[:3] != (root, expiry.strftime("%y%m%d"), quote.option_type[0].upper()):
                raise ValueError
            if not 0 < quote.strike == int(identity.group(4)) / 1000 or not 0 < quote.bid <= quote.ask <= 1_000_000:
                raise ValueError
            if quote.recorded_stock_price is not None and not 0 < quote.recorded_stock_price <= 1_000_000:
                raise ValueError
            for value in (quote.source, quote.stored_timestamp, quote.last_trade_at, quote.quote_at, quote.fetched_at):
                if value is not None and (not isinstance(value, str) or len(value) > 128 or not value.isprintable()):
                    raise ValueError
        except (KeyError, ValueError, TypeError, AttributeError) as exc:
            raise ValueError("The replay contains invalid contract inputs.") from exc
        quotes.append(quote)

    identity_keys = {(q.symbol, q.snapshot_date, q.option_type, q.strike, q.source) for q in quotes}
    if len(identity_keys) != 1 or len({q.expiration for q in quotes}) != len(quotes):
        raise ValueError("The contracts must use distinct expirations from one comparison.")
    return tuple(sorted(quotes, key=lambda q: q.expiration))


def _read_timeline(values: Any, quotes: Sequence[ReplayQuote]) -> tuple[ReplayMark, ...]:
    if not isinstance(values, list) or not len(quotes) <= len(values) <= 366 * len(quotes):
        raise ValueError("The saved timeline is missing or too large.")
    by_expiry = {quote.expiration: quote for quote in quotes}
    first, end = quotes[0].snapshot_date, min(by_expiry)
    priced = {"Entry snapshot", "Archived quote"}
    missing = {"No archived quote", "Provider unverified or changed", "No two-sided quote",
               "No snapshot in this example", "Stock split recorded"}
    unique: dict[tuple[str, str], ReplayMark] = {}
    for value in values:
        try:
            mark = ReplayMark(**value)
            quote = by_expiry[mark.expiration]
            if _date(mark.day) is None or mark.day < first or (mark.day != first and mark.day >= end):
                raise ValueError
            if mark.status in priced:
                if mark.bid is None or mark.ask is None or not 0 < mark.bid <= mark.ask <= 1_000_000:
                    raise ValueError
            elif mark.status not in missing or mark.bid is not None or mark.ask is not None:
                raise ValueError
            if mark.stock_price is not None and not 0 < mark.stock_price <= 1_000_000:
                raise ValueError
            if mark.day == first:
                if mark.status != "Entry snapshot" or (mark.stock_price, mark.bid, mark.ask) != (
                        quote.recorded_stock_price, quote.bid, quote.ask):
                    raise ValueError
            elif mark.status == "Entry snapshot":
                raise ValueError
            for stamp in (mark.snapshot_at, mark.quote_at):
                if stamp is not None and (not isinstance(stamp, str) or len(stamp) > 128 or not stamp.isprintable()):
                    raise ValueError
            key = (mark.day, mark.expiration)
            if key in unique:
                raise ValueError
            unique[key] = mark
        except (ValueError, TypeError, KeyError) as exc:
            raise ValueError("The saved timeline has an invalid quote or date.") from exc
    days = {day for day, _ in unique}
    if first not in days or len(unique) != len(days) * len(by_expiry):
        raise ValueError("The saved timeline is missing a contract row.")
    return tuple(unique[key] for key in sorted(unique))


def _valid_earnings(event: ArchivedEarnings, session: str) -> bool:
    try:
        observed = dt.datetime.fromisoformat(event.observed_at.replace("Z", "+00:00"))
    except (ValueError, TypeError, AttributeError):
        return False
    return (
        _date(event.day) is not None and event.day >= session and observed.tzinfo is not None
        and observed.astimezone(ZoneInfo("America/New_York")).date().isoformat() == session
        and isinstance(event.source, str) and 0 < len(event.source) <= 128 and event.source.isprintable()
    )


def load_archived_earnings(symbol: str, session: str, *, chain_db: str = ARCHIVE_DB) -> Optional[ArchivedEarnings]:
    with closing(_connect(chain_db)) as conn:
        if not conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_earnings'").fetchone():
            return None
        saved = conn.execute(
            "SELECT event_date,observed_at,source FROM archive_earnings WHERE symbol=? AND snap_date=?", (symbol, session),
        ).fetchone()
    if not saved:
        return None
    event = ArchivedEarnings(*saved)
    return event if _valid_earnings(event, session) else None


def archive_days(
    symbol: str, start: str, end: str, *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB,
) -> list[ArchiveDay]:
    """Join recorded capture attempts and a reference exchange-session calendar."""
    params = (symbol, start, end)
    with closing(_connect(chain_db)) as conn:
        observed = {day: (rows, exps) for day, rows, exps in conn.execute(
            "SELECT snap_date,COUNT(*),COUNT(DISTINCT expiration) FROM chain_snapshots "
            "WHERE symbol=? AND snap_date BETWEEN ? AND ? GROUP BY snap_date", params,
        )}
        attempts = {}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_attempts'").fetchone():
            attempts = dict(conn.execute(
                "SELECT snap_date,status FROM archive_attempts WHERE symbol=? AND snap_date BETWEEN ? AND ?", params,
            ))
    calendar = set()
    try:
        with closing(_connect(equity_db)) as conn:
            calendar = {day for day, in conn.execute(
                "SELECT date FROM ohlcv WHERE ticker='SPY' AND date BETWEEN ? AND ?", (start, end),
            )}
    except sqlite3.OperationalError:
        # Existing archives can be read without a local reference calendar.
        pass
    status_labels = {"no_rows": "No rows returned", "error": "Capture error", "feed_down": "Feed unavailable"}
    days = []
    for day in sorted(calendar | observed.keys() | attempts.keys()):
        rows, expiries = observed.get(day, (0, 0))
        status = "Captured" if rows else status_labels.get(attempts.get(day, ""), "No capture recorded")
        days.append(ArchiveDay(day, day in calendar, rows, expiries, status))
    return days


def load_archive_health(
    symbol: str, entry_session: Optional[str], completed_session: Optional[str], *, chain_db: str = ARCHIVE_DB,
) -> ArchiveHealth:
    """Check capture status independently of the stock-price cache's latest date."""
    symbol = symbol.strip().upper()
    with closing(_connect(chain_db)) as conn:
        last = conn.execute(
            "SELECT MAX(snap_date) FROM chain_snapshots WHERE symbol=?", (symbol,),
        ).fetchone()[0]
        capture_status = "Calendar unavailable"
        if completed_session is not None:
            captured = conn.execute(
                "SELECT 1 FROM chain_snapshots WHERE symbol=? AND snap_date=? LIMIT 1", (symbol, completed_session),
            ).fetchone()
            if captured:
                capture_status = "Captured"
            else:
                capture_status = "No attempt recorded"
                if conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_attempts'").fetchone():
                    attempt = conn.execute(
                        "SELECT status FROM archive_attempts WHERE symbol=? AND snap_date=?", (symbol, completed_session),
                    ).fetchone()
                    if attempt:
                        capture_status = {
                            "no_rows": "No quotes saved", "error": "Capture error", "feed_down": "Feed unavailable",
                            "archived": "Attempt recorded, quotes missing",
                        }.get(attempt[0], "Attempt recorded")

        if entry_session is None:
            return ArchiveHealth(completed_session, capture_status, last, 0, 0 if completed_session else None, 0)
        valid = {
            q.contract: q.source
            for kind in ("call", "put")
            for q in load_replay_quotes(symbol, entry_session, kind, chain_db=chain_db)
        }
        if entry_session == completed_session and capture_status == "Captured" and not valid:
            capture_status = "Captured, no usable quotes"
        if completed_session is None or entry_session > completed_session:
            return ArchiveHealth(completed_session, capture_status, last, len(valid), None, 0)
        if not valid or last is None or last <= entry_session or entry_session == completed_session:
            return ArchiveHealth(completed_session, capture_status, last, len(valid), 0, 0)
        columns = {col[1] for col in conn.execute("PRAGMA table_info(chain_snapshots)")}
        source = "later.source" if "source" in columns else "NULL"
        later_quotes = [row for table in quote_tables(conn) for row in conn.execute(
            f"SELECT DISTINCT entry.contract,{source} FROM chain_snapshots entry JOIN {table} later "
            "ON later.contract=entry.contract AND later.symbol=entry.symbol AND later.expiration=entry.expiration "
            "AND later.strike=entry.strike AND LOWER(later.type)=LOWER(entry.type) "
            "AND later.snap_date>entry.snap_date AND later.snap_date<entry.expiration AND later.snap_date<=? "
            "WHERE entry.symbol=? AND entry.snap_date=? AND later.bid>0 AND later.ask>=later.bid "
            "AND later.ask<1e308",
            (completed_session, symbol, entry_session),
        )]
        matched: set[str] = set()
        changed: set[str] = set()
        for contract, provider in later_quotes:
            if provider and valid.get(contract):
                (matched if provider == valid[contract] else changed).add(contract)
    return ArchiveHealth(completed_session, capture_status, last, len(valid), len(matched), len(changed - matched))


def load_replay_timeline(
    quotes: Sequence[ReplayQuote], *, chain_db: str = ARCHIVE_DB, equity_db: str = EQUITY_DB,
    comparison_day: Optional[str] = None,
) -> list[ReplayMark]:
    """Load exact identities on dates shared by every selected expiration."""
    first = quotes[0]
    end = (min(dt.date.fromisoformat(q.expiration) for q in quotes) - dt.timedelta(days=1)).isoformat()
    if comparison_day is not None:
        if _date(comparison_day) is None or not first.snapshot_date < comparison_day <= end:
            raise ValueError("The comparison date must fall after the quote date and before the earliest expiration.")
        end = comparison_day
        dates = [comparison_day]
    else:
        dates = [d.day for d in archive_days(first.symbol, first.snapshot_date, end, chain_db=chain_db, equity_db=equity_db)]
    split = None
    try:
        with closing(_connect(equity_db)) as conn:
            split = conn.execute("SELECT MIN(date) FROM ohlcv_evidence WHERE ticker=? AND date>? AND date<=? AND split>0 AND split!=1",
                                 (first.symbol, first.snapshot_date, end)).fetchone()[0]
    except sqlite3.OperationalError:
        pass  # Legacy local price stores can have no corporate-action table.
    with closing(_connect(chain_db)) as conn:
        columns = {row[1] for row in conn.execute("PRAGMA table_info(chain_snapshots)")}
        provenance = ", ".join(f"q.{name}" if name in columns else "NULL" for name in ("source", "spot", "snapshot_ts"))
        join, time = "", "NULL"
        if conn.execute("SELECT 1 FROM sqlite_master WHERE name='archive_quote_times'").fetchone():
            join, time = "LEFT JOIN archive_quote_times t ON q.contract=t.contract AND q.snap_date=t.snap_date ", "t.quote_at"
        placeholders = ",".join("?" for _ in quotes)
        rows = [row for table in quote_tables(conn) for row in conn.execute(
            f"SELECT q.snap_date,q.contract,q.bid,q.ask,{provenance},{time} FROM {table} q {join}"
            f"WHERE q.symbol=? AND q.snap_date BETWEEN ? AND ? AND q.contract IN ({placeholders})",
            (first.symbol, comparison_day or first.snapshot_date, end, *(q.contract for q in quotes)),
        )]
        found = {(day, contract): (bid, ask, provider, stock, stamp, quoted) for
                 day, contract, bid, ask, provider, stock, stamp, quoted in rows}

    marks = []
    for day in sorted(set(dates) | {first.snapshot_date}):
        for quote in quotes:
            if day == quote.snapshot_date:
                marks.append(ReplayMark(day, quote.expiration, "Entry snapshot", quote.recorded_stock_price, quote.bid,
                                        quote.ask, quote.stored_timestamp, quote.quote_at))
                continue
            if split is not None and day >= split:
                marks.append(ReplayMark(day, quote.expiration, "Stock split recorded"))
                continue
            values = found.get((day, quote.contract))
            if values is None:
                marks.append(ReplayMark(day, quote.expiration, "No archived quote"))
                continue
            bid, ask, provider, stock, stamp, quoted = values
            if quote.source is None or provider != quote.source:
                marks.append(ReplayMark(day, quote.expiration, "Provider unverified or changed"))
                continue
            bid, ask, stock = _number(bid), _number(ask), _number(stock)
            stock = stock if stock and stock > 0 else None
            if bid is None or ask is None or not 0 < bid <= ask:
                marks.append(ReplayMark(day, quote.expiration, "No two-sided quote", stock,
                                        snapshot_at=stamp or None, quote_at=quoted or None))
            else:
                marks.append(ReplayMark(day, quote.expiration, "Archived quote", stock, bid, ask, stamp or None, quoted or None))
    return marks


def mark_outcome(entry: ReplayQuote, exit_mark: ReplayMark, fee: float) -> Optional[MarkOutcome]:
    """Decompose a simulated ask-to-bid exit using the actually archived quote."""
    if exit_mark.bid is None or exit_mark.ask is None:
        return None
    entry_mid = (entry.ask + entry.bid) / 2
    exit_mid = (exit_mark.ask + exit_mark.bid) / 2
    dollars = CONTRACT_MULTIPLIER
    return MarkOutcome(
        round((exit_mid - entry_mid) * dollars, 2),
        round(((entry.ask - entry_mid) + (exit_mid - exit_mark.bid)) * dollars, 2),
        round(2 * fee, 2),
        round((exit_mark.bid - entry.ask) * dollars - 2 * fee, 2),
    )
