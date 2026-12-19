"""Estimator for `docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md`: are Hyperliquid liquidation clusters touched more
often than the Odds model says, going forward?

Written 2026-12-18, before any outcome was computed (the estimator note at the end of the registration lists the
choices the registration left open). The statistic is H1 of `docs/PREREG_CRYPTO_LEVELS_20261208.md`, through the same
code (`levels_study.weekly_diff` and `read_weekly`):

- each stored snapshot (`liq_map_snapshots`, first map per coin per UTC day) of BTC, ETH and SOL gives its clusters,
  draws, order book walls and H1 control grid, each with the model's 7-day touch probability as stored;
- touched = the level was reached within the 168 one-hour Hyperliquid bars that open after the snapshot (high at or
  above a level above the price, low at or below one below it); a snapshot without all 168 bars is left out;
- excess = touched minus probability; cells are (UTC week, side, probability tenth); the weekly D is the cluster-weighted
  mean over cells holding clusters and controls of [clusters' mean excess minus controls' mean excess]; mean over weeks,
  t = mean / (sd / sqrt(weeks)); DRAW at mean >= +0.03 and t >= 2.24, REPEL at <= -0.03 and <= -2.24, else NO DIFFERENCE.

Before 2027-06-01 only counts are available (`counts`), except through the two-week reads (`src/interim_reads.py`),
which show a decision only. Minimum sample: 12 distinct weeks containing a cluster and 60 cluster instances.

    python -m src.crypto_desk.liq_map_forward counts
    python -m src.crypto_desk.liq_map_forward read     # refuses before 2027-06-01
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import sys
from contextlib import closing
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import pandas as pd

from src.crypto_desk import levels_study as ls
from src.paths import repo_path

REGISTRATION = "docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md"
READ_DATE = dt.date(2027, 6, 1)
COINS: Tuple[str, ...] = ("BTC", "ETH", "SOL")
HOURS = 168
HOUR_MS = 3_600_000
DAY_MS = 86_400_000
MIN_WEEKS = 12
MIN_CLUSTERS = 60
MIN_EFFECT = 0.03
T_BAR = 2.24
LABELS = ("DRAW", "REPEL", "NO DIFFERENCE")
SHELF = "structural_shelf"            # orderbook.py: a shelf of 10 or more resting orders
DEFAULT_DB = "data/crypto_market.db"

HourlyLoader = Callable[[str, int, int], pd.DataFrame]        # coin, start_ms, end_ms -> open_time_ms, high, low


class ReadLocked(RuntimeError):
    pass


def week_of(ts_ms: int) -> int:
    """The UTC week (Monday start) as days since 1970-01-01."""
    day = int(ts_ms) // DAY_MS
    return day - (day + 3) % 7


def snapshots(db_path: Optional[str] = None) -> List[Dict[str, Any]]:
    path = repo_path(db_path or DEFAULT_DB)
    try:
        with closing(sqlite3.connect(f"file:{path}?mode=ro", uri=True)) as conn:
            rows = conn.execute("SELECT coin, ts_ms, payload_json FROM liq_map_snapshots ORDER BY ts_ms").fetchall()
    except sqlite3.Error:
        return []
    out = []
    for coin, ts_ms, blob in rows:
        if str(coin) not in COINS:
            continue
        try:
            payload = json.loads(blob)
        except ValueError:
            continue
        if isinstance(payload, dict):
            out.append({"coin": str(coin), "ts_ms": int(ts_ms), **{k: v for k, v in payload.items() if k != "coin"}})
    return out


def _elapsed(snap: Mapping[str, Any], now_ms: int) -> bool:
    return _first_bar(int(snap["ts_ms"])) + HOURS * HOUR_MS <= now_ms


def _first_bar(ts_ms: int) -> int:
    """Open time of the first one-hour bar that starts at or after the snapshot."""
    return -(-int(ts_ms) // HOUR_MS) * HOUR_MS


def counts(now: Optional[dt.datetime] = None, *, db_path: Optional[str] = None) -> Dict[str, Any]:
    """Counts only: snapshots, those whose 168 hours have passed, and the weeks and clusters among them."""
    now_ms = int((now or dt.datetime.now(dt.timezone.utc)).timestamp() * 1000)
    snaps = snapshots(db_path)
    done = [s for s in snaps if _elapsed(s, now_ms)]
    with_clusters = [s for s in done if s.get("clusters")]
    return {
        "snapshots": len(snaps),
        "coins": len({s["coin"] for s in snaps}),
        "elapsed": len(done),
        "cluster_weeks": len({week_of(s["ts_ms"]) for s in with_clusters}),
        "weeks_needed": MIN_WEEKS,
        "clusters": sum(len(s["clusters"]) for s in with_clusters),
        "clusters_needed": MIN_CLUSTERS,
    }


def _window(hourly: Optional[pd.DataFrame], ts_ms: int) -> Optional[Tuple[float, float, List[float], List[float]]]:
    """Highs and lows of the 168 bars after the snapshot, or None when any bar is missing."""
    start = _first_bar(ts_ms)
    want = list(range(start, start + HOURS * HOUR_MS, HOUR_MS))
    if hourly is None or hourly.empty:
        return None
    by_t = hourly.drop_duplicates("open_time_ms").set_index("open_time_ms")
    if not set(want).issubset(by_t.index):
        return None
    rows = by_t.loc[want]
    highs, lows = rows["high"].astype(float).tolist(), rows["low"].astype(float).tolist()
    if any(not (h > 0 and lo > 0) for h, lo in zip(highs, lows)):
        return None
    return max(highs), min(lows), highs, lows


def instances(snap: Mapping[str, Any], high: float, low: float) -> Dict[str, List[ls.Inst]]:
    """Clusters, draws, structural shelves and controls of one snapshot as H1 instances. A level whose stored
    probability is missing has no excess and is left out (counted by `read`)."""
    price = float(snap["price"])
    week = week_of(int(snap["ts_ms"]))
    coin = str(snap["coin"])

    def inst(px: Any, p: Any, is_level: bool, tags: Tuple[str, ...]) -> Optional[ls.Inst]:
        if px is None or p is None:
            return None
        level = float(px)
        if not level > 0 or level == price:
            return None
        above = level > price
        touched = int(high >= level) if above else int(low <= level)
        return ls.Inst(week, coin, is_level, above, float(p), touched, None, tags, "none")

    def many(items: Iterable[Optional[ls.Inst]]) -> List[ls.Inst]:
        return [x for x in items if x is not None]

    return {
        "clusters": many(inst(c.get("px"), c.get("p"), True, ("cluster",)) for c in snap.get("clusters") or []),
        "draws": many(inst(d.get("px"), d.get("p"), True, tuple(d.get("tags") or ())) for d in snap.get("draws") or []),
        "shelves": many(inst(w.get("px"), w.get("p"), True, ("shelf",)) for w in snap.get("walls") or []
                        if w.get("classification") == SHELF),
        "controls": many(inst(c.get("px"), c.get("p"), False, ()) for c in snap.get("controls") or []),
    }


def _default_hourly(now_ms: int) -> HourlyLoader:
    from src.crypto_desk.live import CryptoDesk

    desk = CryptoDesk(record_shadow=False)

    def load(coin: str, start_ms: int, _end_ms: int) -> pd.DataFrame:
        return desk._candles(coin, "1h", (now_ms - start_ms) / DAY_MS + 2.0, 3600, now_ms)

    return load


def _block(levels: Sequence[ls.Inst], controls: Sequence[ls.Inst],
           keep: Optional[Callable[[ls.Inst], bool]] = None) -> Dict[str, Any]:
    weekly = ls.weekly_diff([*levels, *controls], keep=keep)
    out = ls.read_weekly(weekly, effect=MIN_EFFECT, labels=LABELS)
    out["levels"] = sum(1 for x in levels if keep is None or keep(x))
    return out


def read(today: Optional[dt.date] = None, *, db_path: Optional[str] = None, hourly: Optional[HourlyLoader] = None,
         now: Optional[dt.datetime] = None, interim: bool = False) -> Dict[str, Any]:
    """The registered read. Refuses before READ_DATE unless called by the two-week reads, which show a decision only."""
    now = now or dt.datetime.now(dt.timezone.utc)
    today = today or now.date()
    if today < READ_DATE and not interim:
        raise ReadLocked(f"The liquidation map study is locked until {READ_DATE.isoformat()} "
                         f"(today is {today.isoformat()}). Use counts() instead.")
    c = counts(now, db_path=db_path)
    base: Dict[str, Any] = {"registration": REGISTRATION, "read_on": today.isoformat(), "counts": c}
    if c["cluster_weeks"] < MIN_WEEKS or c["clusters"] < MIN_CLUSTERS:
        return {**base, "verdict": "WAITING_SAMPLE"}       # outcomes are not computed until the sample holds
    now_ms = int(now.timestamp() * 1000)
    load = hourly or _default_hourly(now_ms)
    snaps = [s for s in snapshots(db_path) if _elapsed(s, now_ms)]
    frames: Dict[str, pd.DataFrame] = {}
    pooled: Dict[str, List[ls.Inst]] = {"clusters": [], "draws": [], "shelves": [], "controls": []}
    left_out = 0
    for coin in sorted({s["coin"] for s in snaps}):
        first = min(int(s["ts_ms"]) for s in snaps if s["coin"] == coin)
        frames[coin] = load(coin, _first_bar(first), now_ms)
    for s in snaps:
        w = _window(frames.get(s["coin"]), int(s["ts_ms"]))
        if w is None:
            left_out += 1
            continue
        for key, items in instances(s, w[0], w[1]).items():
            pooled[key].extend(items)
    ctl = pooled["controls"]
    result = {
        **base,
        "snapshots_read": len(snaps) - left_out,
        "snapshots_left_out": left_out,
        "clusters": _block(pooled["clusters"], ctl),
        "reported": {
            "draws": _block(pooled["draws"], ctl),
            "shelves": _block(pooled["shelves"], ctl),
            "clusters_above_short_liquidations": _block(pooled["clusters"], ctl, lambda x: x.above),
            "clusters_below_long_liquidations": _block(pooled["clusters"], ctl, lambda x: not x.above),
        },
    }
    result["verdict"] = result["clusters"]["reading"]
    return result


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
