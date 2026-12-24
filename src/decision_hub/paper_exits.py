"""Close paper decisions by their own rule: at the stop, or when the time limit is up.

A paper trade that waits for a person to close it is not a record of the plan. Paper decisions logged from 2026-12-24
carry `auto_exit = 1` when a rule can price them: shares, spot coins and perps with a stop. Each is walked over finished
daily bars after the entry. Older rows, real-money rows and options (the contract is not stored, so there is no price)
are never touched; they show as needing a decision instead.

The rule, one bar at a time: a bar that opens past the stop closes at the open, one that reaches the stop closes at the
stop, and the first bar on or after the exit date closes at its close. Stored stock bars have no open; when a stock's
whole day is past the stop, it closes at that day's close. On the entry day only the close is checked, because the day's
low may have come before the entry. Round-trip costs are taken off.
"""
from __future__ import annotations

import datetime as dt
import logging
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from src.decision_hub import journal as jmod
from src.paths import repo_path

logger = logging.getLogger("paper_exits")
# Round trip in basis points: shares as `cost_check` assumes; coins at Hyperliquid's base taker fee (4.5) plus 1 a side.
COST_BPS: Dict[str, float] = {"shares": 6.0, "spot_1x": 16.0, "hl_perp": 11.0}
MAX_PRICE_GAP = 0.25        # stored close vs entry on the entry day; more means a split or a wrong symbol, so hands off
Bar = Tuple[str, Optional[float], float, float, float]        # date, open (None for stocks), high, low, close


@dataclass(frozen=True)
class Exit:
    date: str
    price: float
    reason: str             # "stop" | "time"


def find_exit(*, sign: float, stop: Optional[float], exit_date: Optional[str], entry_day: str, bars: Sequence[Bar]) -> Optional[Exit]:
    """The first bar that ends the trade, or None while it is still open."""
    for day, op, hi, lo, cl in bars:
        if day < entry_day:
            continue
        if stop:
            if day > entry_day:
                if op is not None and sign * (op - stop) <= 0:
                    return Exit(day, op, "stop")
                if op is None and sign * ((hi if sign > 0 else lo) - stop) < 0:
                    return Exit(day, cl, "stop")
                if sign * ((lo if sign > 0 else hi) - stop) <= 0:
                    return Exit(day, stop, "stop")
            elif sign * (cl - stop) <= 0:
                return Exit(day, cl, "stop")
        if exit_date and day >= exit_date:
            return Exit(day, cl, "time")
    return None


def _equity_bars(symbol: str, since: str, through: str, ohlcv_db: str) -> List[Bar]:
    with closing(sqlite3.connect(f"file:{repo_path(ohlcv_db)}?mode=ro", uri=True, timeout=5.0)) as con:
        rows = con.execute("SELECT date, high, low, close FROM ohlcv WHERE ticker=? AND date>=? AND date<=? ORDER BY date",
                           (symbol, since, through)).fetchall()
    return [(str(d)[:10], None, float(h), float(lo), float(c)) for d, h, lo, c in rows
            if all(isinstance(x, (int, float)) and x > 0 for x in (h, lo, c))]


def _crypto_bars(symbol: str, since: str, through: str, market_db: str) -> List[Bar]:
    from src.crypto_desk.db import load_perp_candles

    start = int(dt.datetime.fromisoformat(since).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)
    df = load_perp_candles(symbol, "1d", start_ms=start, db_path=market_db)
    out: List[Bar] = []
    for t, o, h, lo, c in (df[["open_time_ms", "open", "high", "low", "close"]].itertuples(index=False) if not df.empty else ()):
        day = dt.datetime.fromtimestamp(int(t) / 1000.0, tz=dt.timezone.utc).date().isoformat()
        if day <= through:
            out.append((day, float(o), float(h), float(lo), float(c)))
    return out


def close_due(
    *, now: Optional[dt.datetime] = None, journal_db: str = jmod.DEFAULT_JOURNAL_DB_PATH,
    ohlcv_db: str = "data/equity_ohlcv.db", market_db: str = "data/crypto_market.db",
) -> List[Dict[str, Any]]:
    """Close every paper decision whose rule has fired on finished daily bars. Safe to run as often as wanted."""
    import os

    from src.breakout.refresh import completed_session

    if not os.path.isfile(repo_path(journal_db)):
        return []
    ref = now or dt.datetime.now(dt.timezone.utc)
    done: List[Dict[str, Any]] = []
    for row in jmod.list_decisions(status="open", db_path=journal_db):
        if row.get("mode") != "paper" or not row.get("auto_exit"):
            continue
        crypto = str(row["asset_class"]) == "crypto"
        entry_day = _entry_day(row, crypto)
        through = (ref.astimezone(dt.timezone.utc).date() - dt.timedelta(days=1)).isoformat() if crypto else completed_session(ref)
        if through is None:
            continue
        try:
            bars = (_crypto_bars(str(row["symbol"]), entry_day, through, market_db) if crypto
                    else _equity_bars(str(row["symbol"]), entry_day, through, ohlcv_db))
        except Exception:  # noqa: BLE001 - without its price table a trade stays open; the reason goes to the log
            logger.exception("no bars for paper decision %s (%s)", row["id"], row["symbol"])
            continue
        entry, sign = float(row["entry_px"]), 1.0 if row["direction"] == "bull" else -1.0
        if not bars or abs(bars[0][4] / entry - 1.0) > MAX_PRICE_GAP:
            continue
        got = find_exit(sign=sign, stop=row.get("stop_px"), exit_date=(row.get("exit_date") or None), entry_day=entry_day, bars=bars)
        if got is None:
            continue
        qty = float(row["max_risk_usd"]) / abs(entry - float(row["stop_px"]))
        cost = qty * entry * COST_BPS[str(row["vehicle"])] / 10_000.0
        pnl = sign * (got.price - entry) * qty - cost
        why = "its stop was reached" if got.reason == "stop" else "its time limit was up"
        jmod.close_decision(
            int(row["id"]), pnl_usd=round(pnl, 2), exit_px=got.price, underlying_exit_px=got.price, db_path=journal_db,
            lesson=f"Closed by rule on {got.date}: {why}. Finished daily bars, after an assumed ${cost:.2f} of costs.",
            now_ms=int(ref.timestamp() * 1000))
        done.append({"id": int(row["id"]), "symbol": row["symbol"], "date": got.date, "price": got.price, "reason": got.reason,
                     "pnl_usd": round(pnl, 2)})
    return done


def _entry_day(row: Mapping[str, Any], crypto: bool) -> str:
    from zoneinfo import ZoneInfo

    tz: dt.tzinfo = dt.timezone.utc if crypto else ZoneInfo("America/New_York")
    return dt.datetime.fromtimestamp(int(row["created_ms"]) / 1000.0, tz=tz).date().isoformat()


__all__ = ["COST_BPS", "Exit", "find_exit", "close_due"]
