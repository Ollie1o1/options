"""Descriptive read of the weekly coin-call log (`docs/PREREG_CRYPTO_BTC_TREND_20261130.md`, "Forward log").

Written 2026-12-18, before any outcome of the log was computed (the estimator note at the end of the registration lists
the choices it left open). One call per coin (BTC, ETH, SOL) per UTC week is stored in `coin_calls` of
`data/crypto_paper.db`. Each call is followed exactly as the registered rule trades (`btc_trend_study.trade`): enter at
Monday's open, leave at the next Monday's open or at the call's stop (its distance from the call's price, 2 ATR), weight
so the stop loses 1% of capital, 10 bps a side plus 10 bps on a stop, longs pay 11% a year. A week without a lean counts
as zero. Prices are Hyperliquid daily bars; a call whose week has a missing bar is left out and counted.

The read is descriptive (about 25 weeks of three coins that move together): there is no pass rule, and the registration
lets it only lower a label or a size. Before 2027-06-01 only counts are shown.

    python -m src.crypto_desk.coin_call_forward counts
    python -m src.crypto_desk.coin_call_forward read     # refuses before 2027-06-01
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import sys
from contextlib import closing
from typing import Any, Callable, Dict, List, Optional, Sequence

import pandas as pd

from src.crypto_desk import btc_trend_study as bts
from src.paths import repo_path

REGISTRATION = "docs/PREREG_CRYPTO_BTC_TREND_20261130.md"
READ_DATE = dt.date(2027, 6, 1)
COINS = ("BTC", "ETH", "SOL")
DAY_MS = 86_400_000
DEFAULT_DB = "data/crypto_paper.db"

BarsLoader = Callable[[str], pd.DataFrame]      # coin -> daily bars: open_time_ms, open, high, low, close


class ReadLocked(RuntimeError):
    pass


def calls(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    path = repo_path(db_path or DEFAULT_DB)
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT week_ms, coin, side, price, stop_px, call_json FROM coin_calls "
                                "ORDER BY week_ms, coin").fetchall()
    except sqlite3.Error:
        return []
    return [dict(r) for r in rows if str(r["coin"]) in COINS]


def counts(*, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only: calls, weeks and sides per coin."""
    rows = calls(db_path)
    per: Dict[str, Dict[str, int]] = {}
    for r in rows:
        d = per.setdefault(str(r["coin"]), {"calls": 0, "long": 0, "short": 0, "no_lean": 0})
        d["calls"] += 1
        d[str(r["side"]) if r["side"] in ("long", "short") else "no_lean"] += 1
    return {"calls": len(rows), "weeks": len({int(r["week_ms"]) for r in rows}), "by_coin": per}


def _odds(call_json: Any) -> Dict[str, Optional[float]]:
    try:
        odds = (json.loads(call_json) or {}).get("odds") or {}
    except (TypeError, ValueError):
        odds = {}
    return {k: (float(odds[k]) if odds.get(k) is not None else None) for k in ("p_below", "p_touch_stop")}


def resolve(call: Dict[str, Any], bars: pd.DataFrame) -> Optional[Dict[str, Any]]:
    """What following one call earned, or None when a bar of its week (or the next Monday's open) is missing."""
    week = int(call["week_ms"])
    side = 1 if call["side"] == "long" else -1 if call["side"] == "short" else 0
    by_t = bars.drop_duplicates("open_time_ms").set_index("open_time_ms") if not bars.empty else bars
    want = [week + i * DAY_MS for i in range(bts.HOLD_DAYS + 1)]
    if bars.empty or not set(want).issubset(by_t.index):
        return None
    rows = by_t.loc[want, ["open", "high", "low", "close"]].astype(float)
    if bool((rows <= 0).to_numpy().any()):
        return None
    week_bars = [{k: float(v) for k, v in r.items()} for r in rows.iloc[:bts.HOLD_DAYS].to_dict("records")]
    next_open = float(rows["open"].iloc[bts.HOLD_DAYS])
    out: Dict[str, Any] = {"coin": call["coin"], "week_ms": week, "side": call["side"],
                           "ended_below": int(next_open < float(call["price"])), **_odds(call.get("call_json"))}
    if side == 0 or call.get("stop_px") is None:
        return {**out, "net": 0.0, "net_2x": 0.0, "traded": False}
    fill = bts.trade(side, week_bars, next_open=next_open, stop_dist=abs(float(call["price"]) - float(call["stop_px"])))
    return {**out, "net": fill.net(), "net_2x": fill.net(2.0), "gross": fill.gross, "traded": True,
            "stopped": int(fill.reason == "stop")}


def _series(values: Sequence[float]) -> Dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"weeks": 0, "mean": None, "t": None}
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1)) if n > 1 else 0.0
    return {"weeks": n, "mean": mean, "t": mean / (sd / math.sqrt(n)) if sd > 0 else None}


def _avg(xs: Sequence[float]) -> Optional[float]:
    return sum(xs) / len(xs) if xs else None


def summarize(resolved: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_coin: Dict[str, Any] = {}
    for coin in COINS:
        mine = [r for r in resolved if r["coin"] == coin]
        if not mine:
            continue
        sides = {}
        for side in ("long", "short"):
            t = [r for r in mine if r["side"] == side and r["traded"]]
            sides[side] = {
                "trades": len(t), "mean_net_per_trade": _avg([r["net"] for r in t]),
                "mean_net_per_trade_2x": _avg([r["net_2x"] for r in t]),
                "right_way": _avg([float(r["gross"] > 0) for r in t]),
                "stopped": _avg([float(r["stopped"]) for r in t]),
                "odds_stop_touch": _avg([r["p_touch_stop"] for r in t if r["p_touch_stop"] is not None]),
            }
        by_coin[coin] = {
            "weekly_1x": _series([r["net"] for r in mine]), "weekly_2x": _series([r["net_2x"] for r in mine]),
            "sides": sides,
            "odds_below": _avg([r["p_below"] for r in mine if r["p_below"] is not None]),
            "ended_below": _avg([float(r["ended_below"]) for r in mine]),
        }
    weeks: Dict[int, List[Dict[str, Any]]] = {}
    for r in resolved:
        weeks.setdefault(int(r["week_ms"]), []).append(r)
    pooled = [sum(x["net"] for x in v) / len(v) for _, v in sorted(weeks.items())]
    pooled_2x = [sum(x["net_2x"] for x in v) / len(v) for _, v in sorted(weeks.items())]
    return {"by_coin": by_coin, "pooled_weekly_1x": _series(pooled), "pooled_weekly_2x": _series(pooled_2x)}


def _default_bars() -> BarsLoader:
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False)
    now_ms = int(dt.datetime.now(dt.timezone.utc).timestamp() * 1000)
    return lambda coin: desk._candles(coin, "1d", 400.0, 3600, now_ms)


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None,
         bars_loader: Optional[BarsLoader] = None) -> Dict[str, Any]:
    today = today or dt.datetime.now(dt.timezone.utc).date()
    if today < READ_DATE:
        raise ReadLocked(f"The coin-call log is locked until {READ_DATE.isoformat()} "
                         f"(today is {today.isoformat()}). Use counts() instead.")
    load = bars_loader or _default_bars()
    rows = calls(db_path)
    frames = {coin: load(coin) for coin in sorted({str(r["coin"]) for r in rows})}
    resolved, unresolved = [], 0
    for r in rows:
        got = resolve(r, frames[str(r["coin"])])
        if got is None:
            unresolved += 1
        else:
            resolved.append(got)
    return {"registration": REGISTRATION, "read_on": today.isoformat(), "verdict": "DESCRIPTIVE",
            "rule": "No pass rule; the registration lets this read only lower a label or a size.",
            "calls": len(rows), "resolved": len(resolved), "unresolved": unresolved, **summarize(resolved)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args[:1] == ["read"]:
        try:
            print(json.dumps(read(), indent=1, default=str))
        except ReadLocked as exc:
            print(str(exc), file=sys.stderr)
            return 2
        return 0
    print(json.dumps(counts(), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
