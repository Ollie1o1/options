"""Run the fixed same-sector peer comparison in docs/PREREG_PULLBACK_PEERS_20261128.md."""
from __future__ import annotations

import bisect
import datetime as dt
import json
from collections import Counter
from statistics import mean
from typing import Any

import numpy as np

from scripts.backtest_equity_pullbacks import (
    HOLDOUT_START, TRAIN_END, TRAIN_START, load_earnings_calendar, simulate_symbol_pullbacks,
)
from src.data_fetching import SECTOR_MAP
from src.equity_playbooks.backtest import BenchmarkSeries, load_equity_ohlcv
from src.equity_playbooks.indicators import bad_jump_mask, mom_12_1_series, sma, trailing_median_dollar_vol
from src.intraday.stats import block_bootstrap_means

PROTOCOL = "docs/PREREG_PULLBACK_PEERS_20261128.md"
RT_COST = 0.0010
PEERS = 3
VOL_WINDOW = 60
BLOCK = 10
# Exchange-traded funds in the sector map are benchmarks, not stocks to compare.
ETFS = frozenset(SECTOR_MAP.values()) | {"SPY", "QQQ", "GDX", "IWM", "DIA", "SMH", "XBI"}


class Series:
    def __init__(self, dates: list[str], closes: np.ndarray, volumes: np.ndarray):
        self.dates, self.closes = dates, closes
        self.index = {day: i for i, day in enumerate(dates)}
        self.jumps = bad_jump_mask(closes, max_abs_daily_ret=0.45)
        self.sma200 = sma(closes, 200)
        self.mom = mom_12_1_series(closes, 252, 21)
        self.dollar_volume = trailing_median_dollar_vol(closes, volumes, 20)
        logs = np.full(closes.size, np.nan)
        logs[1:] = np.log(closes[1:] / closes[:-1])
        self.log_returns = logs

    def volatility(self, i: int) -> float | None:
        if i < VOL_WINDOW:
            return None
        window = self.log_returns[i - VOL_WINDOW + 1: i + 1]
        return float(np.std(window, ddof=1)) if np.all(np.isfinite(window)) else None

    def eligible(self, i: int, entry: int | None, exit: int | None) -> bool:
        if i < 252 or entry is None or exit is None:
            return False
        close = self.closes[i]
        return bool(np.isfinite(close) and close >= 10.0 and np.isfinite(self.dollar_volume[i])
                    and self.dollar_volume[i] >= 20_000_000.0 and not np.any(self.jumps[i - 20: i + 1])
                    and not np.any(self.jumps[entry: exit + 1]) and self.closes[entry] > 0)

    def uptrend(self, i: int) -> bool:
        return bool(np.isfinite(self.sma200[i]) and self.closes[i] > self.sma200[i]
                    and np.isfinite(self.mom[i]) and self.mom[i] > 0.0)

    def window(self, entry: int, exit: int) -> float:
        return float(self.closes[exit] / self.closes[entry] - 1.0 - RT_COST)


def _earnings_near(dates: list[str], day: str) -> bool:
    end = (dt.date.fromisoformat(day) + dt.timedelta(days=10)).isoformat()
    i = bisect.bisect_left(dates, day)
    return i < len(dates) and dates[i] <= end


def _compare(trade, signal: Series, pool: dict[str, Series], signalling: set[str],
             earnings: dict[str, list[str]], *, trend: bool) -> dict[str, Any]:
    t = signal.index[trade.signal_date]
    vol = signal.volatility(t)
    if vol is None:
        return {"status": "missing_signal_volatility"}
    candidates = []
    for ticker, series in pool.items():
        if ticker == trade.ticker or ticker in signalling:
            continue
        i, entry, exit = (series.index.get(day) for day in (trade.signal_date, trade.entry_date, trade.exit_date))
        if i is None or not series.eligible(i, entry, exit) or _earnings_near(earnings.get(ticker, []), trade.signal_date):
            continue
        if trend and not series.uptrend(i):
            continue
        peer_vol = series.volatility(i)
        if peer_vol is not None:
            candidates.append((abs(peer_vol - vol), ticker, series.window(entry, exit)))  # type: ignore[arg-type]
    if not candidates:
        return {"status": "no_peer"}
    chosen = sorted(candidates)[:PEERS]
    peer = mean(ret for _, _, ret in chosen)
    return {"status": "compared", "peers": [ticker for _, ticker, _ in chosen], "peer_return": peer,
            "excess": trade.net_return - peer}


def _stats(values_by_day: dict[str, list[float]], grid: list[str], seed: int) -> dict[str, Any]:
    daily = [mean(values_by_day[day]) if values_by_day.get(day) else None for day in grid]
    valid = [value for value in daily if value is not None]
    if not valid:
        return {"dates": 0, "mean": None, "ci95": None}
    numerator = block_bootstrap_means([value or 0.0 for value in daily], block=BLOCK, seed=seed)
    weights = block_bootstrap_means([float(value is not None) for value in daily], block=BLOCK, seed=seed)
    ok = weights > 0
    ci = np.quantile(numerator[ok] / weights[ok], [0.025, 0.975]).tolist() if len(valid) >= 20 else None
    return {"dates": len(valid), "mean": mean(valid), "ci95": ci}


def summarize(rows: list[dict], grid: list[str], key: str) -> dict[str, Any]:
    compared = [r for r in rows if r[key]["status"] == "compared"]
    by_day: dict[str, list[float]] = {}
    for r in compared:
        by_day.setdefault(r["entry_date"], []).append(r[key]["excess"])
    excess = [r[key]["excess"] for r in compared]
    return {
        "signals": len(rows), "coverage": dict(Counter(r[key]["status"] for r in rows)), "trades_compared": len(compared),
        "signal_minus_peer": _stats(by_day, grid, 20261128),
        "mean_signal_return": mean(r["net_return"] for r in compared) if compared else None,
        "mean_peer_return": mean(r[key]["peer_return"] for r in compared) if compared else None,
        "beat_peers": (sum(x > 0 for x in excess) / len(excess)) if excess else None,
        "p10_excess": float(np.quantile(excess, 0.10)) if excess else None,
        "by_year": {year: mean(r[key]["excess"] for r in compared if r["entry_date"].startswith(year))
                    for year in sorted({r["entry_date"][:4] for r in compared})},
    }


def evaluate(db_path: str = "data/equity_ohlcv.db", earnings_db: str = "data/dolt_options.db") -> dict[str, Any]:
    book = load_equity_ohlcv(db_path)
    earnings = load_earnings_calendar(earnings_db)
    spy_dates, spy_closes, _ = book["SPY"]
    spy = BenchmarkSeries(spy_dates, spy_closes)
    stocks = {t: v for t, v in book.items() if t not in ETFS and SECTOR_MAP.get(t) not in (None, "SPY")}
    series = {t: Series(*v) for t, v in stocks.items()}
    trades = []
    no_sector = 0
    for ticker, (dates, closes, volumes) in sorted(book.items()):
        found, _ = simulate_symbol_pullbacks(ticker, dates, closes, volumes, spy, earnings, stratum="liquid",
                                             rt_cost=RT_COST, next_day_fill=True)
        if ticker in series:
            trades.extend(found)
        else:
            no_sector += len(found)
    signalling: dict[str, set[str]] = {}
    for trade in trades:
        signalling.setdefault(trade.signal_date, set()).add(trade.ticker)
    sectors: dict[str, dict[str, Series]] = {}
    for ticker, s in series.items():
        sectors.setdefault(SECTOR_MAP[ticker], {})[ticker] = s
    rows = []
    for trade in sorted(trades, key=lambda tr: (tr.entry_date, tr.ticker)):
        pool = sectors[SECTOR_MAP[trade.ticker]]
        rows.append({
            "ticker": trade.ticker, "sector": SECTOR_MAP[trade.ticker], "signal_date": trade.signal_date,
            "entry_date": trade.entry_date, "exit_date": trade.exit_date, "exit_reason": trade.exit_reason,
            "net_return": trade.net_return,
            "primary": _compare(trade, series[trade.ticker], pool, signalling[trade.signal_date], earnings, trend=False),
            "trend_peers": _compare(trade, series[trade.ticker], pool, signalling[trade.signal_date], earnings, trend=True),
        })
    windows = {"holdout": (HOLDOUT_START, spy_dates[-1]), "train": (TRAIN_START, TRAIN_END)}
    out: dict[str, Any] = {"schema_version": 1, "protocol": PROTOCOL, "price_db": db_path, "round_trip_cost": RT_COST,
                           "peers_per_signal": PEERS, "volatility_window": VOL_WINDOW, "block_sessions": BLOCK,
                           "stocks_with_sector": len(series), "signals_without_sector": no_sector, "windows": {}}
    for label, (start, end) in windows.items():
        grid = [day for day in spy_dates if start <= day <= end]
        subset = [r for r in rows if start <= r["signal_date"] <= end]
        out["windows"][label] = {"start": start, "end": end,
                                 **{key: summarize(subset, grid, key) for key in ("primary", "trend_peers")}}
    out["cases"] = rows
    return out


if __name__ == "__main__":
    print(json.dumps(evaluate(), indent=2, allow_nan=False))
