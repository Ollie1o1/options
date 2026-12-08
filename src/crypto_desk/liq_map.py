"""Hyperliquid's own liquidation map: where sampled accounts' open positions get liquidated.

Fixed by docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md. Hyperliquid publishes every account's positions and
liquidation prices, so this is a count, not the leverage guess other venues' heatmaps make. It sees Hyperliquid only;
Binance and Bybit positions are invisible.

- Accounts: from the public leaderboard, the 300 largest by account value and the 900 largest by weekly volume not
  already chosen. Each account's positions are read with `clearinghouseState`.
- Coverage: sampled position value over the coin's Hyperliquid open interest.
- Bins: 0.25 ATR wide, out to 6 ATR either side of the price; long liquidations below the price, short above.
- Cluster: a bin holding at least 1% of the coin's open interest and at least $250k, placed at the value-weighted
  mean liquidation price of its positions.

The aggregation is pure; `sweep` takes the request function, so tests make no network calls. Addresses are only
used to read positions; nothing here stores or shows them.
"""
from __future__ import annotations

import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
TOP_VALUE, TOP_VOLUME = 300, 900
STATE_WEIGHT = 2.0
MAX_READS_PER_SEC = 5.0          # 600 weight a minute, leaving room under Hyperliquid's 1,200 for the desk's own reads
WORKERS = 8                      # enough threads that an occasional slow reply does not stall the 5-a-second pace
BIN_ATR, MAX_ATR = 0.25, 6.0
CLUSTER_OI_SHARE, CLUSTER_MIN_USD = 0.01, 250_000.0

_ADDR = re.compile(r"^0x[0-9a-fA-F]{40}$")


def _f(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _week_volume(row: Mapping[str, Any]) -> float:
    for item in row.get("windowPerformances") or []:
        if isinstance(item, (list, tuple)) and len(item) == 2 and item[0] == "week" and isinstance(item[1], Mapping):
            return _f(item[1].get("vlm")) or 0.0
    return 0.0


def pick_accounts(rows: Iterable[Mapping[str, Any]], *, top_value: int = TOP_VALUE,
                  top_volume: int = TOP_VOLUME) -> List[str]:
    """The registered sample: the largest accounts by value, then the most active by weekly volume."""
    clean: List[Tuple[str, float, float]] = []
    seen = set()
    for r in rows:
        addr = str(r.get("ethAddress") or "").lower()
        if not _ADDR.match(addr) or addr in seen:
            continue
        seen.add(addr)
        clean.append((addr, _f(r.get("accountValue")) or 0.0, _week_volume(r)))
    by_value = [a for a, _, _ in sorted(clean, key=lambda x: (-x[1], x[0]))[:top_value]]
    chosen = set(by_value)
    by_volume = [a for a, _, _ in sorted(clean, key=lambda x: (-x[2], x[0])) if a not in chosen][:top_volume]
    return by_value + by_volume


def fetch_leaderboard(*, get: Optional[Callable[..., Any]] = None, timeout: float = 60.0) -> List[Dict[str, Any]]:
    import requests

    resp = (get or requests.get)(LEADERBOARD_URL, timeout=timeout)
    resp.raise_for_status()
    rows = resp.json().get("leaderboardRows")
    return list(rows) if isinstance(rows, list) else []


@dataclass(frozen=True)
class Position:
    coin: str
    long: bool
    value_usd: float
    liq_px: Optional[float]


def parse_state(raw: Any) -> List[Position]:
    """Open perp positions from a `clearinghouseState` reply."""
    out: List[Position] = []
    if not isinstance(raw, Mapping):
        return out
    for wrap in raw.get("assetPositions") or []:
        pos = wrap.get("position") if isinstance(wrap, Mapping) else None
        if not isinstance(pos, Mapping):
            continue
        szi = _f(pos.get("szi")) or 0.0
        value = abs(_f(pos.get("positionValue")) or 0.0)
        if szi == 0.0 or value <= 0.0:
            continue
        liq = _f(pos.get("liquidationPx"))
        out.append(Position(str(pos.get("coin") or ""), szi > 0.0, value, liq if liq and liq > 0 else None))
    return out


@dataclass(frozen=True)
class Sweep:
    asof_ms: int
    accounts: int
    read: int
    failed: int
    positions: Mapping[str, Tuple[Position, ...]]

    def for_coin(self, coin: str) -> Tuple[Position, ...]:
        return tuple(self.positions.get(coin, ()))


def sweep(addresses: Sequence[str], fetch_state: Callable[[str], Any], *, now_ms: int, workers: int = WORKERS,
          max_per_sec: float = MAX_READS_PER_SEC, progress: Optional[Callable[[int, int], None]] = None,
          sleeper: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> Sweep:
    """Read every account's positions, paced to `max_per_sec`; a failed read is counted and skipped."""
    lock = threading.Lock()
    nxt = [clock()]
    done = [0]
    gap = 1.0 / max_per_sec if max_per_sec > 0 else 0.0

    def one(addr: str) -> Optional[List[Position]]:
        with lock:
            now = clock()
            wait = max(0.0, nxt[0] - now)
            nxt[0] = max(now, nxt[0]) + gap
        if wait > 0:
            sleeper(wait)
        try:
            got: Optional[List[Position]] = parse_state(fetch_state(addr))
        except Exception:  # noqa: BLE001 - one unreadable account must not stop the map
            got = None
        with lock:
            done[0] += 1
            n = done[0]
        if progress is not None:
            progress(n, len(addresses))
        return got

    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        results = list(ex.map(one, addresses))
    by_coin: Dict[str, List[Position]] = {}
    for res in results:
        for p in res or []:
            by_coin.setdefault(p.coin, []).append(p)
    return Sweep(int(now_ms), len(addresses), sum(r is not None for r in results), sum(r is None for r in results),
                 {c: tuple(v) for c, v in by_coin.items()})


def build_map(coin: str, positions: Iterable[Position], *, price: float, atr: float,
              oi_usd: Optional[float]) -> Dict[str, Any]:
    """Bins and clusters for one coin at `price`. Pure."""
    n_bins = int(round(MAX_ATR / BIN_ATR))
    width = BIN_ATR * atr
    bins: Dict[Tuple[str, int], List[Position]] = {}
    sampled = sampled_long = sampled_short = beyond_long = beyond_short = no_liq = wrong = 0.0
    for p in positions:
        sampled += p.value_usd
        if p.long:
            sampled_long += p.value_usd
        else:
            sampled_short += p.value_usd
        if p.liq_px is None:
            no_liq += p.value_usd
            continue
        if p.long != (p.liq_px < price):
            wrong += p.value_usd
            continue
        k = int(abs(price - p.liq_px) // width) if width > 0 else n_bins
        if k >= n_bins:
            if p.long:
                beyond_long += p.value_usd
            else:
                beyond_short += p.value_usd
            continue
        bins.setdefault(("long" if p.long else "short", k), []).append(p)
    floor = max(CLUSTER_OI_SHARE * (oi_usd or 0.0), CLUSTER_MIN_USD)
    rows: List[Dict[str, Any]] = []
    for (side, k), ps in sorted(bins.items(), key=lambda kv: (kv[0][0], kv[0][1])):
        value = sum(p.value_usd for p in ps)
        px = sum(p.value_usd * float(p.liq_px or 0.0) for p in ps) / value
        near, far = k * width, (k + 1) * width
        lo, hi = (price - far, price - near) if side == "long" else (price + near, price + far)
        rows.append({
            "side": side, "lo_px": lo, "hi_px": hi, "px": px, "value_usd": value, "positions": len(ps),
            "dist_atr": abs(px - price) / atr, "dist_frac": (px - price) / price,
            "cluster": bool(oi_usd) and value >= floor,
        })
    within = {s: sum(r["value_usd"] for r in rows if r["side"] == s) for s in ("long", "short")}
    return {
        "coin": coin, "price": price, "atr": atr, "oi_usd": oi_usd, "sampled_usd": sampled,
        "sampled_by_side": {"long": sampled_long, "short": sampled_short},
        "coverage": (sampled / oi_usd) if oi_usd else None,
        "cluster_floor_usd": floor if oi_usd else None,
        "bins": rows, "clusters": [r for r in rows if r["cluster"]],
        "within_usd": within, "beyond_usd": {"long": beyond_long, "short": beyond_short},
        "no_liq_usd": no_liq, "wrong_side_usd": wrong,
    }


__all__ = [
    "BIN_ATR", "CLUSTER_MIN_USD", "CLUSTER_OI_SHARE", "LEADERBOARD_URL", "MAX_ATR", "Position", "STATE_WEIGHT",
    "Sweep", "TOP_VALUE", "TOP_VOLUME", "build_map", "fetch_leaderboard", "parse_state", "pick_accounts", "sweep",
]
