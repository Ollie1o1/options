"""Derived replay archive: weekly 15:45 ET OPRA quotes for index ETFs, in the daily archive's shape.

The daily option archive only grows from the evening scheduler. For SPY, QQQ and IWM the local OPRA cache
already holds weekly consolidated quotes, and the Alpaca minute bars hold the stock price at the same time.
This module copies a trimmed, two-sided subset into ``chain_snapshots`` so the existing replay reads it
unchanged. The OPRA cache is opened read-only and nothing is filled in: a missing bar leaves the stock
price empty and a missing quote leaves the contract absent.
"""
from __future__ import annotations

import datetime as dt
import math
import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Optional

import pandas as pd

from src.chain_archive import ensure_db
from src.paths import repo_path

REPLAY_DB = "data/opra_replay.db"
OPRA_DB = "data/databento_opra.db"
INTRADAY_DIR = "data/intraday"
SYMBOLS = ("SPY", "QQQ", "IWM")
SOURCE = "OPRA consolidated quotes"
CLOCK = "15:45"
FIRST_DAY = "2024-01-01"
MAX_DTE = 120
MONEYNESS = 0.10
_CONTRACT = re.compile(r"([A-Z]{1,6})(\d{6})([CP])(\d{8})")


def available(path: str = REPLAY_DB) -> bool:
    return Path(repo_path(path)).is_file()


def _clock(day: str) -> pd.Timestamp:
    return pd.Timestamp(f"{day} {CLOCK}", tz="America/New_York")


def stock_prices(symbol: str, days: list[str], intraday_dir: str = INTRADAY_DIR) -> dict[str, float]:
    """Close of the one-minute bar ending at 15:45 ET (bars are stamped at their start)."""
    by_month: dict[str, list[str]] = {}
    for day in days:
        by_month.setdefault(day[:7], []).append(day)
    prices: dict[str, float] = {}
    for month, group in by_month.items():
        file = Path(repo_path(intraday_dir), symbol, f"{month}.parquet")
        if not file.is_file():
            continue
        bars = pd.read_parquet(file, columns=["t", "c"])
        stamps = pd.to_datetime(bars["t"], utc=True, errors="coerce")
        for day in group:
            match = bars.loc[stamps == _clock(day) - pd.Timedelta(minutes=1), "c"]
            if len(match) == 1:
                price = float(match.iloc[0])
                if math.isfinite(price) and price > 0:
                    prices[day] = price
    return prices


def _usable(row: tuple, symbol: str, day: str, spot: Optional[float]) -> bool:
    contract, expiration, strike, kind, bid, ask, bid_size, ask_size, stamp = row
    identity = _CONTRACT.fullmatch(str(contract))
    try:
        expires = dt.date.fromisoformat(expiration)
    except (TypeError, ValueError):
        return False
    days = (expires - dt.date.fromisoformat(day)).days
    if identity is None or identity.group(1) != symbol or not 0 < days <= MAX_DTE:
        return False
    if identity.group(2) != expires.strftime("%y%m%d") or identity.group(3) != str(kind)[0].upper():
        return False
    if int(identity.group(4)) / 1000 != strike or None in (bid, ask) or not 0 < bid <= ask:
        return False
    if (bid_size or 0) < 1 or (ask_size or 0) < 1 or pd.Timestamp(stamp) != _clock(day):
        return False
    return spot is None or abs(strike / spot - 1) <= MONEYNESS


def build(*, out_path: str = REPLAY_DB, opra_db: str = OPRA_DB, intraday_dir: str = INTRADAY_DIR,
          symbols: tuple[str, ...] = SYMBOLS, first_day: str = FIRST_DAY) -> dict[str, Any]:
    """Rebuild the derived archive atomically and return per-symbol coverage."""
    target = Path(repo_path(out_path))
    temp = target.with_suffix(".building")
    if temp.exists():
        temp.unlink()
    ensure_db(str(temp))
    built_at = dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat()
    source = Path(repo_path(opra_db)).resolve().as_uri() + "?mode=ro"
    report: dict[str, Any] = {"built_at": built_at, "clock_et": CLOCK, "symbols": {}}
    with closing(sqlite3.connect(source, uri=True)) as opra, closing(sqlite3.connect(temp)) as out:
        for symbol in symbols:
            days = [d for d, in opra.execute(
                "SELECT DISTINCT date FROM opra_chain WHERE symbol=? AND clock_et=? AND date>=? "
                "AND dataset='OPRA.PILLAR' AND schema='cbbo-1m' ORDER BY date", (symbol, CLOCK, first_day))]
            spots = stock_prices(symbol, days, intraday_dir)
            rows = 0
            for day in days:
                spot = spots.get(day)
                quotes = [r for r in opra.execute(
                    "SELECT contract,expiration,strike,LOWER(type),bid,ask,bid_size,ask_size,ts_event FROM opra_chain "
                    "WHERE symbol=? AND date=? AND clock_et=? AND dataset='OPRA.PILLAR' AND schema='cbbo-1m'",
                    (symbol, day, CLOCK)) if _usable(r, symbol, day, spot)]
                out.executemany(
                    "INSERT OR REPLACE INTO chain_snapshots (symbol,snap_date,contract,type,strike,expiration,bid,ask,"
                    "bid_size,ask_size,spot,snapshot_ts,source) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    [(symbol, day, c, k, s, e, b, a, bs, asz, spot, st, SOURCE) for c, e, s, k, b, a, bs, asz, st in quotes])
                out.executemany(
                    "INSERT OR REPLACE INTO archive_quote_times (contract,snap_date,quote_at,fetched_at) VALUES (?,?,?,?)",
                    [(q[0], day, q[8], built_at) for q in quotes])
                rows += len(quotes)
            out.commit()
            report["symbols"][symbol] = {"dates": len(days), "with_stock_price": len(spots), "rows": rows,
                                         "first": days[0] if days else None, "last": days[-1] if days else None}
        out.execute("VACUUM")
    os.replace(temp, target)
    return report


def summary(symbol: str, path: str = REPLAY_DB) -> Optional[dict[str, Any]]:
    """Dates, range and how many have a stock price, or None when the symbol is not in the derived archive."""
    if not available(path):
        return None
    try:
        with closing(sqlite3.connect(Path(repo_path(path)).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            count, first, last, priced = conn.execute(
                "SELECT COUNT(*), MIN(snap_date), MAX(snap_date), SUM(has_spot) FROM ("
                "SELECT snap_date, MAX(spot IS NOT NULL) AS has_spot FROM chain_snapshots WHERE symbol=? GROUP BY snap_date)",
                (symbol.strip().upper(),)).fetchone()
    except sqlite3.Error:
        return None
    if not count:
        return None
    return {"dates": count, "first": first, "last": last, "with_stock_price": priced or 0}
