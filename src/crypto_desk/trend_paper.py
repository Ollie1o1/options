"""Forward paper book of the long BTC/ETH trend lean (docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md).

The registered history rule (`src/crypto_desk/btc_trend_study.py`), long side only, on Hyperliquid perp daily bars.
Each Sunday's completed bars set the lean; a long enters at Monday's open and leaves at the next Monday's open or at
its 2-ATR stop. Every week also stores what a long would have earned, so the rotation timing test can be described
at the read; only weeks with a long lean count in the book.

The always-on server runs `record` each evening after 00:00 UTC. Until the study stops, only counts are shown
(`status`); outcomes are read through `src/interim_reads.py`.

    python -m src.crypto_desk.trend_paper record
    python -m src.crypto_desk.trend_paper status
"""
from __future__ import annotations

import contextlib
import datetime as dt
import math
import os
import sqlite3
import sys
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence

import numpy as np
import pandas as pd

from src.crypto_desk import btc_trend_study as bts
from src.crypto_desk.coin_call import HOLD_DAYS, SMA_DAYS, STOP_ATR, lean
from src.crypto_desk.scanners import compute_atr
from src.paths import repo_path

REGISTRATION = "docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md"
COINS = ("BTC", "ETH")
DAY_MS = 86_400_000
FIRST_SIGNAL = dt.date(2026, 12, 20)          # a Sunday; entered Monday 2026-12-21
READ_DATE = dt.date(2027, 6, 1)
MIN_WEEKS, MIN_ACTIVE_WEEKS, MIN_ROTATION_WEEKS = 12, 8, 17
DEFAULT_DB = "data/trend_paper.db"
BarsLoader = Callable[[str], pd.DataFrame]

_SCHEMA = """
CREATE TABLE IF NOT EXISTS weeks (
    signal_day TEXT NOT NULL,         -- the Sunday whose completed bars set the lean (UTC)
    coin TEXT NOT NULL,
    side TEXT NOT NULL,               -- long | flat (short or no lean) | missing
    stop_dist REAL,
    entry_px REAL,
    status TEXT NOT NULL,             -- open | closed | missing
    exit_px REAL,
    exit_reason TEXT,                 -- time | stop
    long_gross REAL, long_cost REAL, long_financing REAL,   -- what a long earned this week, whatever the lean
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


def _ms(day: dt.date) -> int:
    return int(dt.datetime(day.year, day.month, day.day, tzinfo=dt.timezone.utc).timestamp() * 1000)


def _completed(df: pd.DataFrame, now_ms: int) -> pd.DataFrame:
    """Daily bars whose UTC day has ended, one per day."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["open", "high", "low", "close"])
    d = df.drop_duplicates("open_time_ms", keep="last")
    d = d[d["open_time_ms"] + DAY_MS <= now_ms]
    return d.set_index("open_time_ms")[["open", "high", "low", "close"]].astype(float)


def signal(bars: pd.DataFrame, sunday_ms: int) -> tuple[str, Optional[float]]:
    """The registered lean from the 100 completed bars through `sunday_ms`: ('long'|'flat'|'missing', stop distance)."""
    past = bars.reindex(pd.Index(range(sunday_ms - (SMA_DAYS - 1) * DAY_MS, sunday_ms + 1, DAY_MS), name="open_time_ms"))
    if past["close"].isna().any():
        return "missing", None
    atr = compute_atr(past.reset_index(), 14)
    if not atr:
        return "missing", None
    side = lean(past["close"].to_numpy(dtype=float)).side
    return ("long" if side == "long" else "flat"), STOP_ATR * float(atr)


def _week_bars(bars: pd.DataFrame, sunday_ms: int) -> List[Dict[str, float]]:
    """The completed bars from Monday on, stopping at the first gap."""
    out: List[Dict[str, float]] = []
    for i in range(1, HOLD_DAYS + 1):
        day = sunday_ms + i * DAY_MS
        if day not in bars.index:
            break
        out.append({k: float(v) for k, v in bars.loc[day].items()})
    return out


def _resolve(bars: pd.DataFrame, raw: pd.DataFrame, sunday_ms: int, stop_dist: float) -> Optional[bts.Fill]:
    """A long's fill once it is known: the stop was hit on a completed bar, or the week ended and the next Monday opened."""
    week = _week_bars(bars, sunday_ms)
    if not week:
        return None
    entry = week[0]["open"]
    if any(b["low"] <= entry - stop_dist for b in week):
        return bts.trade(1, week, next_open=math.nan, stop_dist=stop_dist)
    if len(week) < HOLD_DAYS:
        return None
    nxt = raw[raw["open_time_ms"] == sunday_ms + (HOLD_DAYS + 1) * DAY_MS]
    if nxt.empty:
        return None
    return bts.trade(1, week, next_open=float(nxt["open"].iloc[-1]), stop_dist=stop_dist)


def _default_loader(now_ms: int) -> BarsLoader:
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False)
    return lambda coin: desk._candles(coin, "1d", 200.0, 3600, now_ms)


def record(now: Optional[dt.datetime] = None, *, db_path: Optional[str] = None,
           bars_loader: Optional[BarsLoader] = None) -> Dict[str, Any]:
    now = (now or dt.datetime.now(dt.timezone.utc)).astimezone(dt.timezone.utc)
    now_ms = int(now.timestamp() * 1000)
    loader = bars_loader or _default_loader(now_ms)
    stamp = now.isoformat(timespec="seconds")
    out: Dict[str, Any] = {"signals": 0, "entered": 0, "closed": 0}
    sundays = []
    d = FIRST_SIGNAL
    while _ms(d) + DAY_MS <= now_ms:
        sundays.append(d)
        d += dt.timedelta(days=7)
    if not sundays:
        out["status"] = "before_first_signal"
        return out
    with connect(db_path) as conn:
        for coin in COINS:
            raw = loader(coin)
            bars = _completed(raw, now_ms)
            for sunday in sundays:
                key = (sunday.isoformat(), coin)
                row = conn.execute("SELECT * FROM weeks WHERE signal_day=? AND coin=?", key).fetchone()
                sms = _ms(sunday)
                if row is None:
                    side, dist = signal(bars, sms)
                    conn.execute("INSERT INTO weeks (signal_day, coin, side, stop_dist, status, recorded_utc)"
                                 " VALUES (?,?,?,?,?,?)",
                                 (*key, side, dist, "missing" if side == "missing" else "open", stamp))
                    out["signals"] += 1
                    row = conn.execute("SELECT * FROM weeks WHERE signal_day=? AND coin=?", key).fetchone()
                if row["status"] != "open":
                    continue
                monday = raw[raw["open_time_ms"] == sms + DAY_MS] if raw is not None and not raw.empty else raw
                if row["entry_px"] is None and monday is not None and not monday.empty:
                    conn.execute("UPDATE weeks SET entry_px=? WHERE signal_day=? AND coin=?",
                                 (float(monday["open"].iloc[-1]), *key))
                    out["entered"] += row["side"] == "long"
                fill = _resolve(bars, raw, sms, float(row["stop_dist"]))
                if fill is None:
                    if sms + (HOLD_DAYS + 2) * DAY_MS <= now_ms and len(_week_bars(bars, sms)) < HOLD_DAYS:
                        conn.execute("UPDATE weeks SET status='missing' WHERE signal_day=? AND coin=?", key)
                    continue
                week = _week_bars(bars, sms)
                entry = week[0]["open"]
                exit_px = entry * (1.0 + fill.gross / bts.weight(entry, float(row["stop_dist"])))
                conn.execute("UPDATE weeks SET status='closed', exit_reason=?, exit_px=?, long_gross=?, long_cost=?,"
                             " long_financing=? WHERE signal_day=? AND coin=?",
                             (fill.reason, exit_px, fill.gross, fill.cost, fill.financing, *key))
                out["closed"] += 1
    out["status"] = "recorded"
    return out


def counts(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only; safe to show while the study runs."""
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT signal_day, side, status FROM weeks")]
    weeks = {r["signal_day"] for r in rows}
    done = {w for w in weeks if all(r["status"] != "open" for r in rows if r["signal_day"] == w)}
    return {"weeks": len(weeks), "completed_weeks": len(done), "weeks_needed": MIN_WEEKS,
            "long_weeks": len({r["signal_day"] for r in rows if r["side"] == "long" and r["signal_day"] in done}),
            "long_weeks_needed": MIN_ACTIVE_WEEKS, "open": sum(r["status"] == "open" and r["side"] == "long" for r in rows),
            "missing": sum(r["status"] == "missing" for r in rows)}


def _net(row: Dict[str, Any], mult: float) -> float:
    if row["status"] != "closed" or row["long_gross"] is None:
        return 0.0
    return float(row["long_gross"]) - mult * float(row["long_cost"]) - float(row["long_financing"])


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None, interim: bool = False) -> Dict[str, Any]:
    """The registered read over completed weeks. Locked before READ_DATE unless called by the sequential reads."""
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE and not interim:
        raise ReadLocked(f"Crypto trend paper study is locked until {READ_DATE.isoformat()}; use counts().")
    with connect(db_path) as conn:
        rows = [dict(r) for r in conn.execute("SELECT * FROM weeks WHERE signal_day < ? ORDER BY signal_day",
                                              ((today - dt.timedelta(days=HOLD_DAYS + 1)).isoformat(),))]
    by_week: Dict[str, Dict[str, Dict[str, Any]]] = {}
    for r in rows:
        by_week.setdefault(r["signal_day"], {})[r["coin"]] = r
    weeks = sorted(w for w, coins in by_week.items() if all(c in coins and coins[c]["status"] != "open" for c in COINS))
    out: Dict[str, Any] = {"registration": REGISTRATION, "read_on": today.isoformat(), "counts": counts(db_path=db_path)}
    active = [w for w in weeks if any(by_week[w][c]["side"] == "long" for c in COINS)]

    def weekly(mult: float, sides: Optional[Dict[str, Sequence[bool]]] = None) -> np.ndarray:
        vals: List[float] = []
        for i, w in enumerate(weeks):
            nets = []
            for c in COINS:
                is_long = sides[c][i] if sides is not None else by_week[w][c]["side"] == "long"
                nets.append(_net(by_week[w][c], mult) if is_long else 0.0)
            vals.append(sum(nets) / len(COINS))
        return np.array(vals, dtype=float)

    if len(weeks) < MIN_WEEKS or len(active) < MIN_ACTIVE_WEEKS:
        out.update(verdict="WAITING_SAMPLE", weeks=len(weeks), active_weeks=len(active))
        return out
    w1, w2 = weekly(1.0), weekly(2.0)
    mean, sd = float(w1.mean()), float(w1.std(ddof=1))
    t = mean / (sd / math.sqrt(len(w1))) if sd > 0 else 0.0
    out.update(weeks=len(weeks), active_weeks=len(active), mean_weekly=mean, t=t, mean_weekly_2x=float(w2.mean()),
               stops=sum(by_week[w][c]["exit_reason"] == "stop" for w in weeks for c in COINS
                         if by_week[w][c]["side"] == "long"))
    if len(weeks) >= MIN_ROTATION_WEEKS:
        base = {c: [by_week[w][c]["side"] == "long" for w in weeks] for c in COINS}
        rotated = [float(weekly(1.0, {c: list(np.roll(base[c], k)) for c in COINS}).mean())
                   for k in range(bts.MIN_OFFSET, len(weeks) - bts.MIN_OFFSET + 1)]
        out["p_timing_descriptive"] = (1 + sum(x >= mean for x in rotated)) / (1 + len(rotated))
    out["verdict"] = "PASS" if t >= bts.T_MIN and mean > 0 and out["mean_weekly_2x"] > 0 else "FAIL"
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["record"]:
        print(record())
        return 0
    c = counts()
    print(f"Crypto trend paper (counts only until the study stops; {REGISTRATION}): {c['completed_weeks']} completed "
          f"weeks (needs {MIN_WEEKS}), {c['long_weeks']} with a long (needs {MIN_ACTIVE_WEEKS}), {c['open']} open, "
          f"{c['missing']} missing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
