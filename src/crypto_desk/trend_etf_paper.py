"""Forward paper book of the long BTC/ETH trend rule held through IBIT and ETHA.

Registration: docs/PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md. The signal is the coin study's own
(`src/crypto_desk/trend_paper.py::signal`); only the trade differs: a fund bought at the week's first NYSE open and sold
at the next week's, or at a stop that can only be hit while the exchange is open.

The always-on server runs `record` each evening. Until the study stops, only counts are shown (`status`); outcomes are
read through `src/interim_reads.py`.

    python -m src.crypto_desk.trend_etf_paper record
    python -m src.crypto_desk.trend_etf_paper status
"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import os
import sqlite3
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from src.crypto_desk import btc_trend_study as bts
from src.crypto_desk import trend_paper as tp
from src.paths import repo_path

REGISTRATION = "docs/PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md"
FUNDS: Dict[str, str] = {"BTC": "IBIT", "ETH": "ETHA"}
FIRST_SIGNAL = dt.date(2026, 12, 27)          # a Sunday; bought Monday 2026-12-28
READ_DATE = dt.date(2027, 6, 1)
MIN_WEEKS, MIN_ACTIVE_WEEKS = 12, 8
GIVE_UP_DAYS = 12                             # after the signal; a week still without its prices is missing
SETTLE = dt.timedelta(minutes=30)             # a session's bar counts as complete this long after its close
DEFAULT_DB = "data/trend_etf_paper.db"
ET = ZoneInfo("America/New_York")
BarsLoader = Callable[[str], pd.DataFrame]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weeks (
    signal_day TEXT NOT NULL,         -- the Sunday whose completed bars set the lean (UTC)
    coin TEXT NOT NULL,
    fund TEXT NOT NULL,
    side TEXT NOT NULL,               -- long | flat | missing
    stop_frac REAL,
    entry_day TEXT, entry_px REAL,
    status TEXT NOT NULL,             -- open | closed | missing (a flat week is closed at once)
    exit_day TEXT, exit_px REAL,
    exit_reason TEXT,                 -- time | stop
    gross REAL, cost REAL,
    recorded_utc TEXT NOT NULL,
    PRIMARY KEY (signal_day, coin)
);
"""


class ReadLocked(RuntimeError):
    pass


@contextlib.contextmanager
def connect(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    path = repo_path(db_path or DEFAULT_DB)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    conn = sqlite3.connect(path, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.executescript(_SCHEMA)
        yield conn
        conn.commit()
    finally:
        conn.close()


def sessions(sunday: dt.date) -> List[dt.date]:
    """NYSE sessions of the week after `sunday`."""
    from src.exchange_calendar import is_session

    return [d for d in (sunday + dt.timedelta(days=i) for i in range(1, 6)) if is_session("SPY", d)]


def _fund_bars(fund: str, now: dt.datetime) -> pd.DataFrame:
    """Unadjusted daily bars indexed by date. Empty when the source gives nothing."""
    import yfinance as yf

    df = yf.download(fund, start=FIRST_SIGNAL.isoformat(), end=(now.date() + dt.timedelta(days=2)).isoformat(),
                     interval="1d", auto_adjust=False, progress=False)
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    out = df[["Open", "High", "Low", "Close"]].astype(float)
    out.columns = ["open", "high", "low", "close"]
    out.index = [pd.Timestamp(x).date() for x in out.index]
    return out


def completed(bars: pd.DataFrame, now: dt.datetime) -> pd.DataFrame:
    """Whole bars of sessions that have closed. A bar with a missing price is dropped, never filled."""
    from src.o1_paper import close_time

    if bars is None or bars.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    keep = [d for d in bars.index if close_time(d) + SETTLE <= now]
    got = bars.loc[keep]
    return got[(got > 0).all(axis=1) & got.notna().all(axis=1)]


def _resolve(bars: pd.DataFrame, sunday: dt.date, stop_frac: float) -> Optional[Dict[str, Any]]:
    """The week's trade once it is settled: stopped on a completed bar, or sold at the next week's first open."""
    held: List[Dict[str, float]] = []
    days = sessions(sunday)
    for day in days:
        if day not in bars.index:
            break                              # not closed yet, or missing: nothing past a gap is used
        held.append({k: float(v) for k, v in bars.loc[day].items()})
        dist = held[0]["open"] * stop_frac
        if held[-1]["low"] <= held[0]["open"] - dist:
            fill = bts.trade(1, held, next_open=math.nan, stop_dist=dist)
            return {"fill": fill, "entry": held[0]["open"], "exit_day": day}
    nxt = sessions(sunday + dt.timedelta(days=7))
    if not days or len(held) < len(days) or not nxt or nxt[0] not in bars.index:
        return None
    dist = held[0]["open"] * stop_frac
    fill = bts.trade(1, held, next_open=float(bars.loc[nxt[0], "open"]), stop_dist=dist)
    return {"fill": fill, "entry": held[0]["open"], "exit_day": nxt[0]}


def record(now: Optional[dt.datetime] = None, *, db_path: Optional[str] = None, coin_bars: Optional[BarsLoader] = None,
           fund_bars: Optional[BarsLoader] = None) -> Dict[str, Any]:
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    now_ms, stamp = int(now.timestamp() * 1000), now.isoformat(timespec="seconds")
    out: Dict[str, Any] = {"signals": 0, "entered": 0, "closed": 0, "missing": 0}
    sundays: List[dt.date] = []
    d = FIRST_SIGNAL
    while tp._ms(d) + tp.DAY_MS <= now_ms:
        sundays.append(d)
        d += dt.timedelta(days=7)
    if not sundays:
        return {**out, "status": "before_first_signal"}
    load_coin = coin_bars or tp._default_loader(now_ms)
    load_fund = fund_bars or (lambda fund: _fund_bars(fund, now))
    with connect(db_path) as conn:
        for coin, fund in FUNDS.items():
            known = {r["signal_day"] for r in conn.execute("SELECT signal_day FROM weeks WHERE coin=?", (coin,))}
            todo = [s for s in sundays if s.isoformat() not in known]
            bars = tp._completed(load_coin(coin), now_ms) if todo else None
            for sunday in todo:
                assert bars is not None
                side, dist = tp.signal(bars, tp._ms(sunday))
                frac = None
                if side != "missing" and dist is not None:
                    frac = dist / float(bars.loc[tp._ms(sunday), "close"])
                    if not 0.0 < frac < 1.0:
                        side, frac = "flat", None
                status = {"long": "open", "flat": "closed", "missing": "missing"}[side]
                conn.execute("INSERT INTO weeks (signal_day, coin, fund, side, stop_frac, status, recorded_utc)"
                             " VALUES (?,?,?,?,?,?,?)", (sunday.isoformat(), coin, fund, side, frac, status, stamp))
                out["signals"] += 1
            live = [dict(r) for r in conn.execute(
                "SELECT * FROM weeks WHERE coin=? AND status='open' ORDER BY signal_day", (coin,))]
            if not live:
                continue
            prices = completed(load_fund(fund), now)
            for row in live:
                key = (row["signal_day"], coin)
                sunday = dt.date.fromisoformat(row["signal_day"])
                first = next(iter(sessions(sunday)), None)
                if row["entry_px"] is None and first is not None and first in prices.index:
                    conn.execute("UPDATE weeks SET entry_day=?, entry_px=? WHERE signal_day=? AND coin=?",
                                 (first.isoformat(), float(prices.loc[first, "open"]), *key))
                    out["entered"] += 1
                got = _resolve(prices, sunday, float(row["stop_frac"]))
                if got is None:
                    if now.date() > sunday + dt.timedelta(days=GIVE_UP_DAYS):
                        conn.execute("UPDATE weeks SET status='missing' WHERE signal_day=? AND coin=?", key)
                        out["missing"] += 1
                    continue
                fill, entry = got["fill"], got["entry"]
                w = bts.weight(entry, entry * float(row["stop_frac"]))
                conn.execute("UPDATE weeks SET status='closed', exit_day=?, exit_px=?, exit_reason=?, gross=?, cost=?"
                             " WHERE signal_day=? AND coin=?",
                             (got["exit_day"].isoformat(), entry * (1.0 + fill.gross / w), fill.reason, fill.gross, fill.cost, *key))
                out["closed"] += 1
    out["status"] = "recorded"
    return out


def _by_week(rows: Sequence[Dict[str, Any]]) -> Dict[str, Dict[str, Dict[str, Any]]]:
    out: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["signal_day"], {})[r["coin"]] = r
    return out


def _complete(week: Dict[str, Dict[str, Any]]) -> bool:
    return all(c in week and week[c]["status"] == "closed" for c in FUNDS)


def counts(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only; safe to show while the study runs."""
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT signal_day, coin, side, status FROM weeks")]
    weeks = _by_week(rows)
    done = {w for w, v in weeks.items() if _complete(v)}
    return {"weeks": len(weeks), "completed_weeks": len(done), "weeks_needed": MIN_WEEKS,
            "long_weeks": sum(any(r["side"] == "long" for r in weeks[w].values()) for w in done),
            "long_weeks_needed": MIN_ACTIVE_WEEKS, "open": sum(r["status"] == "open" for r in rows),
            "missing": sum(any(r["status"] == "missing" for r in v.values()) for v in weeks.values())}


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None, interim: bool = False) -> Dict[str, Any]:
    """The registered read over complete weeks. Locked before READ_DATE unless called by the sequential reads."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE and not interim:
        raise ReadLocked(f"Crypto trend ETF paper study is locked until {READ_DATE.isoformat()}; use counts().")
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM weeks ORDER BY signal_day")]
    weeks = [v for _w, v in sorted(_by_week(rows).items()) if _complete(v)]
    active = sum(any(r["side"] == "long" for r in v.values()) for v in weeks)
    out: Dict[str, Any] = {"registration": REGISTRATION, "read_on": today.isoformat(), "weeks": len(weeks),
                           "active_weeks": active, "counts": counts(db_path=db_path)}
    if len(weeks) < MIN_WEEKS or active < MIN_ACTIVE_WEEKS:
        return {**out, "verdict": "WAITING_SAMPLE"}

    def weekly(mult: float) -> np.ndarray:
        return np.array([sum(float(r["gross"]) - mult * float(r["cost"]) for r in v.values() if r["side"] == "long")
                         / len(FUNDS) for v in weeks], dtype=float)

    w1, w2 = weekly(1.0), weekly(2.0)
    mean, sd = float(w1.mean()), float(w1.std(ddof=1))
    t = mean / (sd / math.sqrt(len(w1))) if sd > 0 else 0.0
    out.update(mean_weekly=mean, t=t, mean_weekly_2x=float(w2.mean()),
               stops=sum(r["exit_reason"] == "stop" for v in weeks for r in v.values()))
    out["verdict"] = "PASS" if t >= bts.T_MIN and mean > 0 and out["mean_weekly_2x"] > 0 else "FAIL"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    if list(sys.argv[1:] if argv is None else argv)[:1] == ["record"]:
        print(record())
        return 0
    c = counts()
    print(f"Crypto trend ETF paper (counts only until the study stops; {REGISTRATION}): {c['completed_weeks']} complete "
          f"weeks (needs {MIN_WEEKS}), {c['long_weeks']} with a position (needs {MIN_ACTIVE_WEEKS}), {c['open']} open, "
          f"{c['missing']} missing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
