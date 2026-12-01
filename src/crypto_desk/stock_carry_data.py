"""Download and load the registered data for `stock_carry_study`. The audit reports coverage only, never a funding rate or return."""
from __future__ import annotations

import csv
import datetime as dt
import io
import json
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Sequence, Set, Tuple

from src.crypto_desk import stock_carry_study as st
from src.paths import repo_path

FOLDER = "data/stock_perp_study"
NOT_THE_STOCK = frozenset({"CL", "GOLD"})     # crude oil and gold, not Colgate and the GOLD share (see the pre-run note)
END = st.LAST_WEEK + 8 * st.DAY_MS
Say = Callable[[str], None]


def _path(name: str) -> Path:
    p = Path(repo_path(f"{FOLDER}/{name}"))
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def _day(ms: int) -> str:
    return dt.datetime.fromtimestamp(ms / 1000, dt.timezone.utc).strftime("%Y-%m-%d")


def _midnight(day: str) -> int:
    return int(dt.datetime.fromisoformat(day).replace(tzinfo=dt.timezone.utc).timestamp() * 1000)


def _cached(name: str, make: Callable[[], Any]) -> Any:
    p = _path(name)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    got = make()
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(got), encoding="utf-8")
    tmp.replace(p)
    return got


def parse_bars(raw: Sequence[Mapping[str, Any]]) -> Dict[int, Tuple[float, float, float]]:
    """open_ms -> (high, close, dollar volume)."""
    return {int(b["open_time_ms"]): (float(b["high"]), float(b["close"]), float(b["close"]) * float(b["volume"])) for b in raw}


def parse_funding(raw: Sequence[Mapping[str, Any]]) -> Dict[int, float]:
    """Rates keyed by the hour they were paid: stamps land a few milliseconds after it."""
    return {int(round(int(r["time_ms"]) / st.HOUR_MS)) * st.HOUR_MS: float(r["funding_rate"]) for r in raw}


def stock_at_decision(bars: Sequence[Mapping[str, Any]], day_ms: int) -> Dict[int, float]:
    """The close of the last minute bar starting 15:55 to 15:59 UTC, keyed by 16:00 UTC."""
    lo, hi = day_ms + 16 * st.HOUR_MS - 300_000, day_ms + 16 * st.HOUR_MS
    best: Tuple[int, float] = (-1, 0.0)
    for b in bars:
        t = int(dt.datetime.fromisoformat(str(b["t"]).replace("Z", "+00:00")).timestamp() * 1000)
        if lo <= t < hi and float(b["v"]) > 0.0 and t > best[0]:
            best = (t, float(b["c"]))
    return {hi: best[1]} if best[0] >= 0 else {}


def download(say: Say) -> None:
    import requests

    from src.crypto_desk.hyperliquid import HyperliquidClient
    from src.intraday.alpaca_bars import DATA_URL, fetch_calendar, load_credentials

    client = HyperliquidClient()

    def meta() -> List[Dict[str, Any]]:
        r = requests.post("https://api.hyperliquid.xyz/info", json={"type": "meta", "dex": "xyz"}, timeout=30)
        r.raise_for_status()
        return [{"symbol": a["name"].split(":")[1], "growth": a.get("growthMode") == "enabled",
                 "delisted": bool(a.get("isDelisted"))} for a in r.json()["universe"]]

    universe = [u for u in _cached("universe.json", meta) if u["symbol"].isalpha()]
    for i, u in enumerate(universe):
        sym = u["symbol"]
        _cached(f"bars/{sym}.json", lambda: client.get_candle_snapshot(f"xyz:{sym}", "4h", st.HISTORY_START, END))
        if i % 20 == 0:
            say(f"candles {i}/{len(universe)}")
    cal = fetch_calendar(refresh=False)
    days = [_midnight(d.isoformat()) for d in cal["date"]]
    days = [d for d in days if st.HISTORY_START <= d < END]
    _cached("trading.json", lambda: days)
    key, secret = load_credentials()
    headers = {"APCA-API-KEY-ID": key, "APCA-API-SECRET-KEY": secret}

    def minute(day: int) -> Dict[str, List[Dict[str, Any]]]:
        out: Dict[str, List[Dict[str, Any]]] = {}
        params: Dict[str, Any] = {
            "symbols": ",".join(u["symbol"] for u in universe), "timeframe": "1Min", "feed": "sip", "adjustment": "raw",
            "start": f"{_day(day)}T15:55:00Z", "end": f"{_day(day)}T15:59:59Z", "limit": 10000,
        }
        while True:
            for attempt in range(6):
                r = requests.get(DATA_URL, headers=headers, params=params, timeout=60)
                if r.status_code == 200:
                    break
                if r.status_code != 429 and r.status_code < 500:
                    raise RuntimeError(f"Alpaca {r.status_code}: {r.text[:200]}")
                time.sleep(2.0 ** attempt)
            else:
                raise RuntimeError(f"Alpaca kept failing for {_day(day)}")
            body = r.json()
            for s, bars in (body.get("bars") or {}).items():
                out.setdefault(s, []).extend(bars)
            if not body.get("next_page_token"):
                time.sleep(0.35)
                return out
            params["page_token"] = body["next_page_token"]

    for i, d in enumerate(days):
        _cached(f"stock/{_day(d)}.json", lambda: minute(d))
        if i % 40 == 0:
            say(f"stock days {i}/{len(days)}")
    _cached("bills.json", _download_bills)
    screened = _screened(universe, days)
    _cached("screened.json", lambda: screened)
    _cached("splits.json", lambda: _download_splits(screened))
    for i, sym in enumerate(screened):
        _cached(f"funding/{sym}.json", lambda: client.get_funding_history(f"xyz:{sym}", st.HISTORY_START, END, max_pages=40))
        say(f"funding {i + 1}/{len(screened)} {sym}")


def _download_bills() -> Dict[str, float]:
    import requests

    r = requests.get("https://fred.stlouisfed.org/graph/fredgraph.csv",
                     params={"id": "DTB3", "cosd": "2025-12-15", "coed": _day(END)}, timeout=60)
    r.raise_for_status()
    out: Dict[str, float] = {}
    for row in list(csv.reader(io.StringIO(r.text)))[1:]:
        if len(row) == 2 and row[1] not in ("", "."):
            out[row[0]] = float(row[1]) / 100.0
    return out


def _download_splits(symbols: Sequence[str]) -> Dict[str, List[str]]:
    import yfinance as yf

    out: Dict[str, List[str]] = {}
    for s in symbols:
        got = yf.Ticker(s).splits
        out[s] = [d.strftime("%Y-%m-%d") for d in got.index if d.strftime("%Y-%m-%d") >= "2025-12-22"]
        time.sleep(0.3)
    return out


def _stocks(days: Sequence[int]) -> Dict[str, Dict[int, float]]:
    out: Dict[str, Dict[int, float]] = {}
    for d in days:
        p = _path(f"stock/{_day(d)}.json")
        if p.exists():
            for s, bars in json.loads(p.read_text(encoding="utf-8")).items():
                out.setdefault(s, {}).update(stock_at_decision(bars, d))
    return out


def _bars(sym: str) -> Dict[int, Tuple[float, float, float]]:
    return parse_bars(json.loads(_path(f"bars/{sym}.json").read_text(encoding="utf-8")))


def _screened(universe: Sequence[Mapping[str, Any]], days: Sequence[int]) -> List[str]:
    """Markets that pass price and volume on at least one decision date. Funding is not looked at."""
    stocks, times = _stocks(days), st.decision_times(days)
    keep: List[str] = []
    for u in universe:
        m = st.Market(u["symbol"], False, _bars(u["symbol"]), {}, stocks.get(u["symbol"], {}))
        m.funding = {h: 0.0 for t in times for h in range(t - 167 * st.HOUR_MS, t + st.HOUR_MS, st.HOUR_MS)}
        if any(st.eligible_apr(m, t) is not None for t in times[:-1]):
            keep.append(u["symbol"])
    return keep


def load() -> Tuple[Dict[str, st.Market], List[int], Dict[int, float]]:
    def read(name: str) -> Any:
        return json.loads(_path(name).read_text(encoding="utf-8"))

    days: List[int] = read("trading.json")
    stocks, splits = _stocks(days), read("splits.json")
    growth = {u["symbol"]: bool(u["growth"]) for u in read("universe.json")}
    markets: Dict[str, st.Market] = {}
    for s in (x for x in read("screened.json") if x not in NOT_THE_STOCK):
        dates: Set[int] = {_midnight(x) for x in splits.get(s, [])}
        markets[s] = st.Market(s, growth[s], _bars(s), parse_funding(read(f"funding/{s}.json")), stocks.get(s, {}), dates)
    return markets, days, {_midnight(k): float(v) for k, v in read("bills.json").items()}


def audit() -> List[str]:
    """Coverage only: no rate, no return, no average."""
    markets, days, bills = load()
    times = st.decision_times(days)
    lines = [f"{len(markets)} markets, {len(days)} trading days, {len(times) - 1} weeks, {len(bills)} bill yields"]
    total = 0
    for s, m in sorted(markets.items()):
        ok = sum(st.eligible_apr(m, t) is not None for t in times[:-1])
        total += ok
        hours = sorted(m.funding)
        gaps = sum(b - a != st.HOUR_MS for a, b in zip(hours, hours[1:]))
        keys = sorted(m.bars)
        bar_gaps = sum(b - a != st.BAR_MS for a, b in zip(keys, keys[1:]))
        clash = sum(1 for t in times if m.perp(t) and m.stock.get(t) and m.pair(t) is None)
        lines.append(f"{s:6} eligible weeks {ok:2}  prints {len(hours)} (gaps {gaps})  bars {len(keys)} (gaps {bar_gaps})  "
                     f"stock days {len(m.stock)}  price clashes {clash}  splits {sorted(_day(x) for x in m.splits)}  "
                     f"growth {m.growth}")
    lines.append(f"{total} eligible market-weeks before funding; by week: "
                 + " ".join(str(sum(st.eligible_apr(m, t) is not None for m in markets.values())) for t in times[:-1]))
    return lines


__all__ = ["audit", "download", "load", "parse_bars", "parse_funding", "stock_at_decision"]
