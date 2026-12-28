"""Audited refresh of the existing equity OHLCV cache, never an alternate archive.

Daily overlap requests detect adjustment revisions; a revision requires a full
re-fetch before any prices change. Legacy histories and histories not fully
checked in 30 days are re-fetched in full. Old values and provider observations
are retained. No ratio-based split guesses or fallback to option-chain spots.
"""
from __future__ import annotations

import hashlib
import json
import math
import sqlite3
import threading
import time
import zlib
from contextlib import closing
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from zoneinfo import ZoneInfo

from src.data_quality import holiday_calendar_covers, is_trading_day
from src.exchange_calendar import is_toronto, last_session, previous_session, sessions
from .data import DEFAULT_DB, _conn

SOURCE = "Yahoo Finance via yfinance"
ADJUSTMENT = "Adj Close; High/Low scaled by Adj Close / Close; provider split-adjusted volume"
OVERLAP_DAYS = 35
FULL_REFRESH_DAYS = 30
PRICE_TOLERANCE = 1e-6
GONE_AFTER_ANSWERS = 3    # days in a row the provider served almost none of a stored history before a ticker counts as gone
GAP_HOLD_SESSIONS = 5     # how long a skipped session holds back the bars after it (a halted stock really has none)
NOT_READY_AFTER = 8       # unfinished New York bars in a row, none finished, before the run stops asking for more
REQUEST_DEADLINE = 60.0   # seconds; a safeguard so one stuck provider call cannot hold the evening job
_SCHEMA = """
CREATE TABLE IF NOT EXISTS price_fetches (
 id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, requested_start TEXT,
 end_exclusive TEXT NOT NULL, fetched_at TEXT NOT NULL,
 source TEXT NOT NULL, adjustment TEXT NOT NULL, sha256 TEXT,
 payload BLOB, accepted INTEGER NOT NULL DEFAULT 0, error TEXT
);
CREATE INDEX IF NOT EXISTS idx_price_fetches ON price_fetches(ticker,id);
CREATE TABLE IF NOT EXISTS price_state (
 ticker TEXT PRIMARY KEY, source TEXT NOT NULL, adjustment TEXT NOT NULL,
 last_success TEXT NOT NULL, last_full TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS ohlcv_evidence (
 ticker TEXT, date TEXT, fetch_id INTEGER NOT NULL, first_seen TEXT NOT NULL,
 source_close REAL, dividend REAL, split REAL, PRIMARY KEY(ticker,date)
);
CREATE TABLE IF NOT EXISTS ohlcv_revisions (
 id INTEGER PRIMARY KEY, ticker TEXT NOT NULL, date TEXT NOT NULL,
 fetch_id INTEGER NOT NULL, close REAL, high REAL, low REAL, volume REAL
);
"""


def completed_session(now: Optional[datetime] = None) -> Optional[str]:
    """Latest US session safe to collect, after a conservative 18:00 ET delay.

    Half days also wait until 18:00. Unknown holiday years stay unknown.
    A naive injected clock is interpreted as Eastern, like maintenance.
    """
    et = ZoneInfo("America/New_York")
    now = now or datetime.now(timezone.utc)
    local = now.replace(tzinfo=et) if now.tzinfo is None else now.astimezone(et)
    day = local.date()
    if local.hour < 18:
        day -= timedelta(days=1)
    while holiday_calendar_covers(day.year):
        if is_trading_day(day):
            return day.isoformat()
        day -= timedelta(days=1)
    return None


def fetch_yahoo(ticker: str, start: Optional[str], through: str) -> list[dict]:
    """Explicit provider conventions, no automatic price repair or partial day.

    Yahoo Close is already split-adjusted; it is NOT an original as-traded
    close. Preserve it alongside Adj Close and the supplied action fields.
    Dates retain exchange-local labels rather than converting midnight to UTC.
    """
    import yfinance as yf
    end = (date.fromisoformat(through) + timedelta(days=1)).isoformat()
    kwargs: dict = dict(interval="1d", end=end, auto_adjust=False, back_adjust=False,
                  actions=True, repair=False, timeout=20)
    if start:
        kwargs["start"] = start
    else:
        kwargs["period"] = "max"
    frame = yf.Ticker(ticker).history(**kwargs)
    if frame is None or frame.empty:
        return []
    required = {"Close", "Adj Close", "High", "Low", "Volume", "Dividends", "Stock Splits"}
    if not required.issubset(frame.columns):
        raise ValueError("Provider omitted required price/action columns")
    rows = []
    for idx, rec in frame.iterrows():
        source_close, adj_close = float(rec["Close"]), float(rec["Adj Close"])
        ratio = adj_close / source_close if source_close > 0 else math.nan
        rows.append({"date": idx.strftime("%Y-%m-%d"), "close": adj_close,
                     "high": float(rec["High"]) * ratio, "low": float(rec["Low"]) * ratio,
                     "volume": float(rec["Volume"]), "source_close": source_close,
                     "dividend": float(rec["Dividends"]), "split": float(rec["Stock Splits"])})
    return rows


def _validate(rows: list[dict], start: Optional[str], through: str) -> list[dict]:
    if not rows:
        raise ValueError("Empty response; coverage remains unknown")
    seen = set()
    out = []
    for row in rows:
        day = row["date"]
        if date.fromisoformat(day).isoformat() != day or day in seen:
            raise ValueError("Invalid or duplicate session date")
        seen.add(day)
        if day > through or (start and day < start):
            raise ValueError("Response contains a date outside the requested window")
        if date.fromisoformat(day).weekday() >= 5:
            raise ValueError("Daily equity bar on a weekend")
        values = {key: float(row[key]) for key in ("close", "high", "low", "volume")}
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError(f"Nonfinite OHLCV at {day}")
        if min(values[k] for k in ("close", "high", "low")) <= 0 or values["volume"] < 0:
            raise ValueError(f"Nonpositive price or negative volume at {day}")
        # Multiplying by Adj Close / Close can differ by one floating-point
        # unit when the close is exactly the day's high or low.
        tolerance = values["close"] * 1e-10
        if values["low"] > values["high"] + tolerance or not values["low"] - tolerance <= values["close"] <= values["high"] + tolerance:
            raise ValueError(f"Inconsistent adjusted high/low/close at {day}")
        rec: dict = {"date": day, **values}
        for key in ("source_close", "dividend", "split"):
            value = row.get(key)
            rec[key] = float(value) if value is not None else None
            if rec[key] is not None and (not math.isfinite(rec[key]) or rec[key] < 0):
                raise ValueError(f"Invalid provider {key} at {day}")
        out.append(rec)
    return sorted(out, key=lambda r: r["date"])


def _unfinished_newest(raw: list[dict], through: str) -> Optional[str]:
    """The completed session's bar when the provider has not given it a price yet.

    At 20:15 ET on 2026-11-30 and 2026-12-01 the provider's newest bar had a volume but no close, high or low.
    That bar is left out (never filled); the earlier rows still pass the usual checks, and the symbol stays stale
    so a later run fetches the session again. A priceless bar anywhere else still fails the whole response.
    """
    dated = [row for row in raw if row.get("date") == through]
    if len(dated) != 1 or max(str(row.get("date")) for row in raw) != through:
        return None

    def priced(value: Any) -> bool:
        try:
            return math.isfinite(float(value))
        except (TypeError, ValueError):
            return False
    return None if all(priced(dated[0].get(key)) for key in ("close", "high", "low")) else through


def _skipped_session(ticker: str, last: Optional[str], rows: list[dict], through: str) -> Optional[str]:
    """The first recent session the response jumps over: newer bars are there, that one is not.

    On 2026-12-23 the provider answered with 12-21 and 12-23 but no 12-22, for every New York symbol. Storing the later
    bar makes a two-day move look like one day, which bends every average, RSI and volatility that crosses it. Only
    sessions after the newest stored bar count, and only the last `GAP_HOLD_SESSIONS`: a stock halted for longer
    really has no bar, and must not stay stuck.
    """
    if not last or not rows:
        return None
    have = {r["date"] for r in rows}
    recent = sorted(sessions(ticker, (date.fromisoformat(through) - timedelta(days=21)).isoformat(), through))[-GAP_HOLD_SESSIONS:]
    return next((d for d in recent if last < d < max(have) and d not in have), None)


def _with_deadline(fetcher: Callable[[str, Optional[str]], list[dict]],
                   seconds: Optional[float]) -> Callable[[str, Optional[str]], list[dict]]:
    """Give up on a provider call after `seconds`, even if the library's own timeout does not fire.

    A safeguard, not the cause of a known failure: the 2026-12-02 research run that stopped after 40 s ended with
    0xC000013A, the code of a closed console window (see src/scheduled_run.py), not a timeout. The abandoned call
    runs on in a daemon thread whose answer is discarded, so it can neither write nor keep the process alive.
    """
    if not seconds:
        return fetcher

    def call(ticker: str, start: Optional[str]) -> list[dict]:
        box: dict = {}

        def work() -> None:
            try:
                box["rows"] = fetcher(ticker, start)
            except BaseException as exc:  # handed back to the caller below
                box["error"] = exc
        worker = threading.Thread(target=work, name=f"price-fetch-{ticker}", daemon=True)
        worker.start()
        worker.join(seconds)
        if worker.is_alive():
            raise TimeoutError(f"Provider did not answer within {seconds:g} s")
        if "error" in box:
            raise box["error"]
        return box["rows"]
    return call


def _different(old: tuple, row: dict, *, settled: bool = True) -> bool:
    """Whether a stored bar was revised in a way that means the older history may have been re-based too.

    The newest stored bar (`settled=False`) is judged on its close alone: the provider corrects that day's high, low and
    volume overnight, which says nothing about the bars before it. Counting that as a revision re-downloaded the full
    history of nearly every ticker each evening, and the 2026-12-23 run was cut off with 347 of 811 still to do.
    """
    if not settled:
        old, row = old[:1] * 4, {k: row["close"] for k in ("close", "high", "low", "volume")}
    return any(a is None or not math.isfinite(float(a)) or
               not math.isclose(float(a), row[k], rel_tol=PRICE_TOLERANCE, abs_tol=1e-8)
               for a, k in zip(old, ("close", "high", "low", "volume")))


def _no_longer_served(con: sqlite3.Connection) -> set[str]:
    """Tickers refused as "likely delisted/acquired" on each of the last days they were asked for, with no price since."""
    if not con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='price_fetches'").fetchone():
        return set()
    return {str(tk).upper() for tk, in con.execute(
        "SELECT f.ticker FROM price_fetches f WHERE f.error LIKE '%likely delisted/acquired%' AND f.id > COALESCE("
        "(SELECT MAX(a.id) FROM price_fetches a WHERE a.ticker=f.ticker AND a.accepted=1), 0) "
        "GROUP BY f.ticker HAVING COUNT(DISTINCT substr(f.fetched_at,1,10)) >= ?", (GONE_AFTER_ANSWERS,))}


def inactive_ohlcv_tickers(
    db_path: str,
    *,
    through: Optional[str] = None,
    stale_days: int = 14,
) -> set[str]:
    """Tickers that should not be re-fetched nightly: known delistings, stale <=2-row stubs, and tickers the provider
    has stopped serving.

    Historical rows in ``ohlcv`` are never deleted (preserving survivorship history). A ticker with >2 rows leaves only
    when it is listed in ``DELISTED_OR_ACQUIRED``, or when the provider sent back no more than two bars of its long
    history on `GONE_AFTER_ANSWERS` different days since the last accepted answer. A halted stock keeps its history at
    the provider, so it stays.
    """
    from src.equity_playbooks.universe import DELISTED_OR_ACQUIRED

    inactive: set[str] = set(DELISTED_OR_ACQUIRED)
    path = Path(db_path)
    if not path.is_file():
        return inactive
    ref_day = through or completed_session()
    if not ref_day:
        return inactive
    try:
        ref_date = date.fromisoformat(ref_day)
    except ValueError:
        return inactive
    try:
        with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as con:
            rows = con.execute("SELECT ticker, COUNT(*), MAX(date) FROM ohlcv GROUP BY ticker").fetchall()
            gone = _no_longer_served(con)
        for tk, cnt, last_d in rows:
            if not tk or not last_d:
                continue
            if int(cnt or 0) > 2:
                if str(tk).upper() in gone and str(last_d)[:10] < ref_day:
                    inactive.add(str(tk).upper())
                continue
            try:
                if (ref_date - date.fromisoformat(str(last_d)[:10])).days > stale_days:
                    inactive.add(str(tk).upper())
            except ValueError:
                continue
    except sqlite3.Error:
        pass
    return inactive


def refresh_universe(db_path: str, tickers: list[str], *,
                     through: Optional[str] = None, now: Optional[datetime] = None,
                     fetcher: Optional[Callable[[str, Optional[str]], list[dict]]] = None,
                     pause: float = .5, attempts: int = 2,
                     request_deadline: Optional[float] = REQUEST_DEADLINE,
                     reject_stale_stubs: bool = True) -> dict:
    """Per-symbol atomic writes; bounded retries; partial success is incomplete.

    A full response must retain every previously stored session. Revisions
    outside a 35-day overlap are checked by the monthly full refresh. Intraday
    and future bars are rejected. Latest dates alone never prove continuity.
    Each provider call is abandoned after `request_deadline` seconds.

    The provider usually prices the day's New York bars only around 22:00 ET. Once the first `NOT_READY_AFTER` answers
    all lack that price, symbols that already hold every earlier session are left `stale` without a request, for a
    later run. A symbol missing an earlier session is still fetched: that bar is out even when tonight's is not.

    A response that jumps over a recent session is asked for again; if it still does, the bars after the jump are held
    back and the symbol stays `stale`, so nothing is computed across a missing day (see `_skipped_session`).
    """
    if attempts < 1:
        raise ValueError("attempts must be positive")
    fixed_clock = now is not None
    now = now or datetime.now(timezone.utc)
    observed_at = now.replace(tzinfo=ZoneInfo("America/New_York")) if now.tzinfo is None else now
    stamp = observed_at.astimezone(timezone.utc).isoformat()
    through = through or completed_session(now)
    if through is None:
        raise ValueError("Holiday calendar does not cover the completed session")
    date.fromisoformat(through)
    fetcher = _with_deadline(fetcher or (lambda ticker, start: fetch_yahoo(ticker, start, through)),
                             request_deadline)
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict] = {}
    consecutive_failed = 0
    unfinished_bars, publishing = 0, False
    with closing(_conn(db_path)) as con:
        con.executescript(_SCHEMA)
        for ticker in dict.fromkeys(s.strip().upper() for s in tickers if s.strip()):
            result: dict = {"status": "failed", "inserted": 0, "revised": 0, "error": None}
            results[ticker] = result
            if consecutive_failed >= 5:
                result["error"] = "Feed stopped after five consecutive failed symbols; retry required"
                continue
            old = {r[0]: r[1:] for r in con.execute(
                "SELECT date,close,high,low,volume FROM ohlcv WHERE ticker=? ORDER BY date", (ticker,))}
            state = con.execute("SELECT source,adjustment,last_full FROM price_state WHERE ticker=?", (ticker,)).fetchone()
            last = max(old) if old else None
            full = (not state or state[:2] != (SOURCE, ADJUSTMENT) or
                    (date.fromisoformat(stamp[:10]) - date.fromisoformat(state[2][:10])).days >= FULL_REFRESH_DAYS)
            start = None if full or not last else (date.fromisoformat(last) - timedelta(days=OVERLAP_DAYS)).isoformat()
            if last and last > through:
                # A historical --through must not rewrite a newer stored history.
                result["error"] = "Archive extends beyond requested completed session"
                continue
            if (not publishing and unfinished_bars >= NOT_READY_AFTER and not is_toronto(ticker)
                    and last and previous_session(ticker, through) <= last < through):
                result.update(status="stale", last=last,
                              error=f"Provider has not published the {through} prices yet; a later run asks again")
                continue
            for request in range(2):  # overlap, then full rebase if needed
                rows = None
                fetch_id = None
                unfinished = None
                skipped = None
                newest_sent = None
                for attempt in range(attempts):
                    payload = None
                    digest = None
                    try:
                        raw = fetcher(ticker, start)
                        # Archive exactly the normalized provider response before validation.
                        encoded = json.dumps(raw, sort_keys=True, separators=(",", ":"), allow_nan=True).encode()
                        payload, digest = zlib.compress(encoded), hashlib.sha256(encoded).hexdigest()
                        unfinished = _unfinished_newest(raw, through)
                        rows = _validate([r for r in raw if r.get("date") != unfinished], start, through)
                        newest_sent = max(r["date"] for r in rows)
                        skipped = _skipped_session(ticker, last, rows, through)
                        error = f"Provider left out the {skipped} session" if skipped else None
                    except Exception as exc:
                        rows = None
                        error = f"{type(exc).__name__}: {exc}"
                    if not fixed_clock:
                        stamp = datetime.now(timezone.utc).isoformat()
                    with con:
                        cur = con.execute(
                            "INSERT INTO price_fetches(ticker,requested_start,end_exclusive,fetched_at,source,adjustment,sha256,payload,error) "
                            "VALUES(?,?,?,?,?,?,?,?,?)", (ticker, start, (date.fromisoformat(through) + timedelta(days=1)).isoformat(),
                                                         stamp, SOURCE, ADJUSTMENT, digest, payload, error))
                        fetch_id = cur.lastrowid
                    if rows is not None and not (skipped and attempt + 1 < attempts):
                        break
                    result["error"] = error
                    if pause and attempt + 1 < attempts:
                        time.sleep(pause)
                if rows is None:
                    break
                if skipped:
                    rows = [r for r in rows if r["date"] < skipped]
                incoming = {r["date"]: r for r in rows}
                # A stored bar for the unfinished session stays as it was: the provider gave nothing to compare.
                required_dates = {d for d in old if (start is None or d >= start) and d != unfinished}
                error = None
                if not required_dates.issubset(incoming):
                    missing_n = len(required_dates - set(incoming))
                    if len(incoming) <= 2 and missing_n >= 5:
                        error = (
                            f"Response omitted {missing_n} previously stored dates (only {len(incoming)} "
                            "terminal bar(s) returned; symbol likely delisted/acquired); refused partial replacement"
                        )
                    else:
                        error = "Response omitted previously stored dates; refused partial replacement"
                elif reject_stale_stubs and not old and start is None and len(incoming) <= 2:
                    newest_day = max(incoming)
                    lag_days = (date.fromisoformat(through) - date.fromisoformat(newest_day)).days
                    if lag_days > 14:
                        error = (
                            f"Provider returned only {len(incoming)} stale bar(s) ending {newest_day} "
                            f"({lag_days}d behind {through}; likely delisted/acquired); refused stub insert"
                        )
                elif start and not required_dates:
                    error = "No exact-date overlap; source consistency is unknown"
                elif start and any(_different(old[d], incoming[d], settled=d != last) for d in required_dates):
                    with con:
                        con.execute("UPDATE price_fetches SET error=? WHERE id=?",
                                    ("Overlap revision detected; full refresh required", fetch_id))
                    start, full = None, True
                    continue
                if error:
                    with con:
                        con.execute("UPDATE price_fetches SET error=? WHERE id=?", (error, fetch_id))
                    result["error"] = error
                    break
                # Commit prices, provenance, old versions and state as one transaction.
                with con:
                    for row in rows:
                        day = row["date"]
                        if day in old and old[day] != tuple(row[k] for k in ("close", "high", "low", "volume")):
                            con.execute("INSERT INTO ohlcv_revisions(ticker,date,fetch_id,close,high,low,volume) VALUES(?,?,?,?,?,?,?)",
                                        (ticker, day, fetch_id, *old[day]))
                            result["revised"] += 1
                        elif day not in old:
                            result["inserted"] += 1
                        con.execute("INSERT OR REPLACE INTO ohlcv VALUES(?,?,?,?,?,?)",
                                    (ticker, day, row["close"], row["high"], row["low"], row["volume"]))
                        con.execute("INSERT INTO ohlcv_evidence VALUES(?,?,?,?,?,?,?) "
                                    "ON CONFLICT(ticker,date) DO UPDATE SET fetch_id=excluded.fetch_id, "
                                    "source_close=excluded.source_close,dividend=excluded.dividend,split=excluded.split",
                                    (ticker, day, fetch_id, stamp, row["source_close"], row["dividend"], row["split"]))
                    con.execute("INSERT OR REPLACE INTO price_state VALUES(?,?,?,?,?)",
                                (ticker, SOURCE, ADJUSTMENT, stamp, stamp if full or state is None else state[2]))
                    con.execute("UPDATE price_fetches SET accepted=1 WHERE id=?", (fetch_id,))
                # A latest bar is not proof of continuous coverage. Compare
                # exact benchmark dates and maintained-calendar sessions.
                all_dates = set(old) | set(incoming)
                first = min(all_dates)
                year_start = max(first, through[:4] + "-01-01")
                if is_toronto(ticker):
                    reference = sessions(ticker, year_start, through)
                else:
                    reference = {r[0] for r in con.execute(
                        "SELECT date FROM ohlcv WHERE ticker='SPY' AND date>=? AND date<=?", (first, through))}
                    if holiday_calendar_covers(int(through[:4])):
                        reference |= sessions(ticker, year_start, through)
                # A full refresh may have just repaired a legacy NULL close.
                # Inspect the accepted values instead of coercing that old NULL.
                values = {d: incoming[d]["close"] if d in incoming else float(old[d][0]) for d in all_dates}
                dates = sorted(values)
                large_moves = [{"date": b, "return": values[b] / values[a] - 1}
                               for a, b in zip(dates, dates[1:])
                               if values[a] > 0 and abs(values[b] / values[a] - 1) > .45]
                status = ("stale" if max(all_dates) < last_session(ticker, through) else
                          "quality_review" if reference - all_dates else "updated")
                result.update(status=status, last=max(all_dates), full_refresh=full, large_moves=large_moves,
                              error=(f"Provider left out the {skipped} session; the bars after it are held back until it is sent"
                                     if skipped else None))
                if skipped:
                    result["skipped"] = skipped
                if unfinished:
                    result["unfinished"] = unfinished
                if not is_toronto(ticker):
                    unfinished_bars += status == "stale" and unfinished is not None
                    publishing = publishing or newest_sent == through
                break
            consecutive_failed = consecutive_failed + 1 if result["status"] == "failed" else 0
            if pause:
                time.sleep(pause)
    return {"through": through, "symbols": results,
            "complete": bool(results) and all(r["status"] == "updated" for r in results.values()),
            "inserted": sum(r["inserted"] for r in results.values()),
            "revised": sum(r["revised"] for r in results.values())}
