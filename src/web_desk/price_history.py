"""Daily prices of one ticker for the Ticker card's chart, read from the local price store (`data/equity_ohlcv.db`)."""
from __future__ import annotations

import math
import os
import sqlite3
from typing import Any, Dict, List, Optional


def _rolling_sma(values: List[Optional[float]], window: int, start: int) -> List[Optional[float]]:
    """Exact rolling simple moving average for indices [start, len(values)), None where short or gapped."""
    out: List[Optional[float]] = []
    for i in range(start, len(values)):
        if i < window - 1:
            out.append(None)
            continue
        win = values[i - window + 1 : i + 1]
        if any(v is None for v in win):
            out.append(None)
        else:
            out.append(math.fsum(v for v in win if v is not None) / window)
    return out


def desk_price_history(
    ticker: str,
    ohlcv_db: str,
    *,
    days: int = 252,
) -> Optional[Dict[str, Any]]:
    """Adjusted daily closes, highs, lows and volume plus 50- and 200-day averages for one ticker from `equity_ohlcv.db`.

    Averages are computed over the full stored history and then cut to the last `days` sessions.
    Missing or non-finite values remain None (gaps); nothing is filled or bridged. The store has no opening prices, so
    no candle can be drawn. `high_52w` and `low_52w` are the extremes of the last 252 sessions. Returns None when
    the database, table, or usable rows are absent.
    """
    tk = (ticker or "").upper().strip()
    if not tk or not ohlcv_db or days <= 0 or not os.path.isfile(ohlcv_db):
        return None
    try:
        con = sqlite3.connect(ohlcv_db)
        try:
            rows = con.execute(
                "SELECT date, close, high, low, volume FROM ohlcv WHERE ticker = ? ORDER BY date ASC",
                (tk,),
            ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return None
    if not rows:
        return None

    def positive(raw: Any) -> Optional[float]:
        try:
            val = float(raw)
        except (TypeError, ValueError):
            return None
        return val if (math.isfinite(val) and val > 0.0) else None

    dates: List[str] = []
    closes: List[Optional[float]] = []
    highs: List[Optional[float]] = []
    lows: List[Optional[float]] = []
    volumes: List[Optional[float]] = []
    for raw_date, raw_close, raw_high, raw_low, raw_volume in rows:
        if not raw_date:
            continue
        dates.append(str(raw_date))
        closes.append(positive(raw_close))
        hi, lo = positive(raw_high), positive(raw_low)
        ordered = hi is not None and lo is not None and hi >= lo
        highs.append(hi if ordered else None)
        lows.append(lo if ordered else None)
        volumes.append(positive(raw_volume))

    if not dates:
        return None
    start = max(0, len(dates) - days)
    sliced_closes = closes[start:]
    if not any(v is not None for v in sliced_closes):
        return None
    return {
        "dates": dates[start:],
        "close": sliced_closes,
        "sma50": _rolling_sma(closes, 50, start),
        "sma200": _rolling_sma(closes, 200, start),
        "high": highs[start:],
        "low": lows[start:],
        "volume": volumes[start:],
        "high_52w": max((v for v in highs[-252:] if v is not None), default=None) if len(dates) >= 252 else None,
        "low_52w": min((v for v in lows[-252:] if v is not None), default=None) if len(dates) >= 252 else None,
        "adjusted": True,
    }


__all__ = ["desk_price_history"]
