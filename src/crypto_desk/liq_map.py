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

import dataclasses
import math
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LEADERBOARD_URL = "https://stats-data.hyperliquid.xyz/Mainnet/leaderboard"
HLP_VAULT_ADDRESS = "0xdfc24b077bc1425ad1dea75bcb6f8158e10df303"
TOP_VALUE, TOP_VOLUME = 300, 900
STATE_WEIGHT = 2.0
MAX_READS_PER_SEC = 5.0          # 600 weight a minute, leaving room under Hyperliquid's 1,200 for the desk's own reads
WORKERS = 8                      # enough threads that an occasional slow reply does not stall the 5-a-second pace
BIN_ATR, MAX_ATR = 0.25, 6.0
CLUSTER_OI_SHARE, CLUSTER_MIN_USD = 0.01, 250_000.0
COHORT_IMBALANCE_MIN = 0.12      # >= 62% or <= 38% long share to call a cohort skewed
COHORT_MIN_GROSS_USD = 2_000_000.0
PAIN_MAX_PER_SIDE = 4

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


def pick_account_cohorts(rows: Iterable[Mapping[str, Any]], *, top_value: int = TOP_VALUE,
                         top_volume: int = TOP_VOLUME) -> Tuple[List[str], Dict[str, str]]:
    """The registered sample plus cohort tags: `whale` (top account value) vs `active` (top weekly volume)."""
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
    cohorts = {a: "whale" for a in by_value}
    cohorts.update({a: "active" for a in by_volume})
    return by_value + by_volume, cohorts


def pick_accounts(rows: Iterable[Mapping[str, Any]], *, top_value: int = TOP_VALUE,
                  top_volume: int = TOP_VOLUME) -> List[str]:
    """The registered sample: the largest accounts by value, then the most active by weekly volume."""
    return pick_account_cohorts(rows, top_value=top_value, top_volume=top_volume)[0]


def extract_hlp_addresses(vault_details: Any, *, parent: str = HLP_VAULT_ADDRESS) -> List[str]:
    """Parent HLP vault plus any child strategy sub-vault addresses returned by `vaultDetails`."""
    out: List[str] = []
    seen: set[str] = set()

    def _add(raw_addr: Any) -> None:
        a = str(raw_addr or "").strip().lower()
        if _ADDR.match(a) and a not in seen:
            seen.add(a)
            out.append(a)

    _add(parent)
    if isinstance(vault_details, Mapping):
        rel = vault_details.get("relationship")
        data = rel.get("data") if isinstance(rel, Mapping) else None
        children = data.get("childAddresses") if isinstance(data, Mapping) else None
        if isinstance(children, (list, tuple)):
            for child in children:
                _add(child)
    return out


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
    entry_px: Optional[float] = None
    unrealized_pnl: Optional[float] = None
    leverage: Optional[float] = None
    margin_used: Optional[float] = None
    is_cross: bool = True
    cohort: str = "unknown"


def parse_state(raw: Any, *, cohort: str = "unknown") -> List[Position]:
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
        entry = _f(pos.get("entryPx"))
        upnl = _f(pos.get("unrealizedPnl"))
        margin = _f(pos.get("marginUsed"))
        lev_obj = pos.get("leverage")
        lev_val: Optional[float] = None
        is_cross = True
        if isinstance(lev_obj, Mapping):
            lv = _f(lev_obj.get("value"))
            if lv is not None and lv > 0.0:
                lev_val = lv
            is_cross = str(lev_obj.get("type") or "cross").strip().lower() != "isolated"
        out.append(Position(
            str(pos.get("coin") or ""), szi > 0.0, value,
            liq if liq and liq > 0 else None,
            entry_px=entry if entry and entry > 0 else None,
            unrealized_pnl=upnl,
            leverage=lev_val,
            margin_used=margin if margin is not None and margin >= 0 else None,
            is_cross=is_cross,
            cohort=cohort,
        ))
    return out


@dataclass(frozen=True)
class Sweep:
    asof_ms: int
    accounts: int
    read: int
    failed: int
    positions: Mapping[str, Tuple[Position, ...]]
    hlp_positions: Mapping[str, Tuple[Position, ...]] = field(default_factory=dict)
    hlp_vaults_read: int = 0
    hlp_vaults_total: int = 0

    def for_coin(self, coin: str) -> Tuple[Position, ...]:
        return tuple(self.positions.get(coin, ()))

    def hlp_for_coin(self, coin: str) -> Tuple[Position, ...]:
        return tuple(self.hlp_positions.get(coin, ()))


_SAVED_LAYOUT = 1
_POSITION_FIELDS: Tuple[str, ...] = tuple(f.name for f in dataclasses.fields(Position))


def sweep_to_payload(s: Sweep) -> Dict[str, Any]:
    """A finished read as plain JSON, so the desk can show it again after a restart (one row per position)."""
    def rows(by_coin: Mapping[str, Tuple[Position, ...]]) -> Dict[str, List[List[Any]]]:
        return {c: [[getattr(p, f) for f in _POSITION_FIELDS] for p in ps] for c, ps in by_coin.items()}

    return {
        "v": _SAVED_LAYOUT, "fields": list(_POSITION_FIELDS), "asof_ms": s.asof_ms, "accounts": s.accounts,
        "read": s.read, "failed": s.failed, "positions": rows(s.positions), "hlp_positions": rows(s.hlp_positions),
        "hlp_vaults_read": s.hlp_vaults_read, "hlp_vaults_total": s.hlp_vaults_total,
    }


def sweep_from_payload(raw: Any) -> Optional[Sweep]:
    """The read `sweep_to_payload` saved; None when it is missing or written in another layout."""
    if not isinstance(raw, Mapping) or raw.get("v") != _SAVED_LAYOUT:
        return None
    if tuple(raw.get("fields") or ()) != _POSITION_FIELDS:
        return None
    try:
        def back(by_coin: Any) -> Dict[str, Tuple[Position, ...]]:
            return {str(c): tuple(Position(*row) for row in rows) for c, rows in dict(by_coin or {}).items()}

        return Sweep(
            int(raw["asof_ms"]), int(raw["accounts"]), int(raw["read"]), int(raw["failed"]), back(raw["positions"]),
            hlp_positions=back(raw.get("hlp_positions")), hlp_vaults_read=int(raw.get("hlp_vaults_read", 0)),
            hlp_vaults_total=int(raw.get("hlp_vaults_total", 0)),
        )
    except (KeyError, TypeError, ValueError):
        return None


def sweep(addresses: Sequence[str], fetch_state: Callable[[str], Any], *, now_ms: int, workers: int = WORKERS,
          max_per_sec: float = MAX_READS_PER_SEC, progress: Optional[Callable[[int, int], None]] = None,
          sleeper: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
          cohorts: Optional[Mapping[str, str]] = None, hlp_addresses: Sequence[str] = ()) -> Sweep:
    """Read every account's positions, paced to `max_per_sec`; a failed read is counted and skipped."""
    lock = threading.Lock()
    nxt = [clock()]
    done = [0]
    gap = 1.0 / max_per_sec if max_per_sec > 0 else 0.0

    def _cohort_for(idx: int, addr: str) -> str:
        if cohorts is not None:
            return str(cohorts.get(addr, cohorts.get(addr.lower(), "unknown")))
        # Default pick_accounts ordering is top_value (whales) followed by top_volume (active)
        if len(addresses) > TOP_VALUE:
            return "whale" if idx < TOP_VALUE else "active"
        return "unknown"

    def one(item: Tuple[int, str, str, bool]) -> Optional[List[Position]]:
        _, addr, cohort, track = item
        with lock:
            now = clock()
            wait = max(0.0, nxt[0] - now)
            nxt[0] = max(now, nxt[0]) + gap
        if wait > 0:
            sleeper(wait)
        try:
            got: Optional[List[Position]] = parse_state(fetch_state(addr), cohort=cohort)
        except Exception:  # noqa: BLE001 - one unreadable account must not stop the map
            got = None
        if track:
            with lock:
                done[0] += 1
                n = done[0]
            if progress is not None:
                progress(n, len(addresses))
        return got

    work = [(i, a, _cohort_for(i, a), True) for i, a in enumerate(addresses)]
    hlp_work = [(i, a, "hlp", False) for i, a in enumerate(hlp_addresses)]
    with ThreadPoolExecutor(max(1, int(workers))) as ex:
        results = list(ex.map(one, work))
        hlp_results = list(ex.map(one, hlp_work)) if hlp_work else []
    by_coin: Dict[str, List[Position]] = {}
    for res in results:
        for p in res or []:
            by_coin.setdefault(p.coin, []).append(p)
    hlp_by_coin: Dict[str, List[Position]] = {}
    for res in hlp_results:
        for p in res or []:
            hlp_by_coin.setdefault(p.coin, []).append(p)
    return Sweep(
        int(now_ms), len(addresses), sum(r is not None for r in results), sum(r is None for r in results),
        {c: tuple(v) for c, v in by_coin.items()},
        hlp_positions={c: tuple(v) for c, v in hlp_by_coin.items()},
        hlp_vaults_read=sum(r is not None for r in hlp_results),
        hlp_vaults_total=len(hlp_work),
    )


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


def _summarize_cohort(ps: Sequence[Position], *, price: float) -> Dict[str, Any]:
    longs = [p for p in ps if p.long]
    shorts = [p for p in ps if not p.long]
    long_usd = sum(p.value_usd for p in longs)
    short_usd = sum(p.value_usd for p in shorts)
    gross = long_usd + short_usd

    def _wavg(items: Sequence[Position], attr: str) -> Optional[float]:
        num = den = 0.0
        for p in items:
            v = getattr(p, attr)
            if v is not None and math.isfinite(float(v)):
                num += p.value_usd * float(v)
                den += p.value_usd
        return (num / den) if den > 0 else None

    def _underwater(items: Sequence[Position], is_long: bool) -> float:
        tot = 0.0
        for p in items:
            if p.unrealized_pnl is not None:
                if p.unrealized_pnl < 0.0:
                    tot += p.value_usd
            elif p.entry_px is not None:
                if (is_long and p.entry_px > price) or (not is_long and p.entry_px < price):
                    tot += p.value_usd
        return tot

    long_upnl = sum(p.unrealized_pnl for p in longs if p.unrealized_pnl is not None)
    short_upnl = sum(p.unrealized_pnl for p in shorts if p.unrealized_pnl is not None)
    has_upnl_l = any(p.unrealized_pnl is not None for p in longs)
    has_upnl_s = any(p.unrealized_pnl is not None for p in shorts)
    return {
        "long_usd": long_usd,
        "short_usd": short_usd,
        "gross_usd": gross,
        "net_usd": long_usd - short_usd,
        "long_share": (long_usd / gross) if gross > 0 else None,
        "positions_long": len(longs),
        "positions_short": len(shorts),
        "avg_leverage_long": _wavg(longs, "leverage"),
        "avg_leverage_short": _wavg(shorts, "leverage"),
        "avg_entry_long": _wavg(longs, "entry_px"),
        "avg_entry_short": _wavg(shorts, "entry_px"),
        "long_upnl_usd": long_upnl if has_upnl_l else None,
        "short_upnl_usd": short_upnl if has_upnl_s else None,
        "long_underwater_usd": _underwater(longs, True),
        "short_underwater_usd": _underwater(shorts, False),
    }


def _cohort_divergence(whale: Mapping[str, Any], active: Mapping[str, Any]) -> str:
    w_sh, a_sh = whale.get("long_share"), active.get("long_share")
    w_gr, a_gr = float(whale.get("gross_usd") or 0.0), float(active.get("gross_usd") or 0.0)
    if w_sh is None or a_sh is None or min(w_gr, a_gr) < COHORT_MIN_GROSS_USD:
        return "balanced"
    w_dir = 1 if w_sh >= 0.5 + COHORT_IMBALANCE_MIN else -1 if w_sh <= 0.5 - COHORT_IMBALANCE_MIN else 0
    a_dir = 1 if a_sh >= 0.5 + COHORT_IMBALANCE_MIN else -1 if a_sh <= 0.5 - COHORT_IMBALANCE_MIN else 0
    if w_dir == 1 and a_dir == -1:
        return "whales_long_active_short"
    if w_dir == -1 and a_dir == 1:
        return "whales_short_active_long"
    if w_dir == 1 and a_dir == 1:
        return "aligned_long"
    if w_dir == -1 and a_dir == -1:
        return "aligned_short"
    return "balanced"


def build_positioning(
    coin: str,
    positions: Iterable[Position],
    *,
    price: float,
    atr: float,
    oi_usd: Optional[float] = None,
    hlp_positions: Iterable[Position] = (),
    hlp_vaults_read: int = 0,
) -> Dict[str, Any]:
    """Cohort split (whales vs active), trapped underwater entry clusters, and HLP vault inventory. Pure, unchecked."""
    ps = list(positions)
    hlp_ps = list(hlp_positions)
    all_sum = _summarize_cohort(ps, price=price)
    whale_sum = _summarize_cohort([p for p in ps if p.cohort == "whale"], price=price)
    active_sum = _summarize_cohort([p for p in ps if p.cohort == "active"], price=price)
    div = _cohort_divergence(whale_sum, active_sum)

    # Underwater entry clusters ("pain zones"): longs entered above price, shorts entered below price
    n_bins = int(round(MAX_ATR / BIN_ATR))
    width = BIN_ATR * atr
    pain_bins: Dict[Tuple[str, int], List[Position]] = {}
    for p in ps:
        if p.entry_px is None or p.entry_px <= 0 or width <= 0:
            continue
        is_trapped_long = p.long and p.entry_px > price
        is_trapped_short = (not p.long) and p.entry_px < price
        if not (is_trapped_long or is_trapped_short):
            continue
        k = int(abs(p.entry_px - price) // width)
        if k >= n_bins:
            continue
        pain_bins.setdefault(("long" if p.long else "short", k), []).append(p)

    floor = max(CLUSTER_OI_SHARE * (oi_usd or 0.0), CLUSTER_MIN_USD)
    pain_by_side: Dict[str, List[Dict[str, Any]]] = {"long": [], "short": []}
    for (side, k), group in pain_bins.items():
        val = sum(p.value_usd for p in group)
        if val < floor:
            continue
        px = sum(p.value_usd * float(p.entry_px or 0.0) for p in group) / val
        upnl = sum(p.unrealized_pnl for p in group if p.unrealized_pnl is not None)
        has_upnl = any(p.unrealized_pnl is not None for p in group)
        near, far = k * width, (k + 1) * width
        lo, hi = (price + near, price + far) if side == "long" else (price - far, price - near)
        pain_by_side[side].append({
            "side": side,               # "long" trapped above price (breakeven supply), "short" trapped below price
            "above": side == "long",
            "lo_px": lo, "hi_px": hi, "px": px, "value_usd": val, "positions": len(group),
            "upnl_usd": upnl if has_upnl else None,
            "dist_atr": abs(px - price) / atr, "dist_frac": (px - price) / price,
        })
    pain_zones: List[Dict[str, Any]] = []
    for side in ("long", "short"):
        pain_zones += sorted(pain_by_side[side], key=lambda r: -r["value_usd"])[:PAIN_MAX_PER_SIDE]
    pain_zones.sort(key=lambda r: abs(r["dist_frac"]))

    hlp_out: Optional[Dict[str, Any]] = None
    if hlp_ps or hlp_vaults_read > 0:
        h_sum = _summarize_cohort(hlp_ps, price=price)
        net = float(h_sum["net_usd"])
        h_side = "long" if net > 1_000.0 else "short" if net < -1_000.0 else "flat"
        upnl_parts = [x for x in (h_sum["long_upnl_usd"], h_sum["short_upnl_usd"]) if x is not None]
        hlp_out = {
            "side": h_side,
            "net_usd": net,
            "long_usd": h_sum["long_usd"],
            "short_usd": h_sum["short_usd"],
            "positions": len(hlp_ps),
            "vaults_read": int(hlp_vaults_read),
            "unrealized_pnl": sum(upnl_parts) if upnl_parts else None,
            "avg_entry": h_sum["avg_entry_long"] if h_side == "long" else h_sum["avg_entry_short"] if h_side == "short" else None,
            "oi_share": (abs(net) / oi_usd) if (oi_usd and oi_usd > 0) else None,
        }

    return {
        "coin": coin,
        "price": price,
        "cohorts": {"all": all_sum, "whale": whale_sum, "active": active_sum},
        "divergence": div,
        "pain_floor_usd": floor,
        "pain_zones": pain_zones,
        "hlp": hlp_out,
    }


__all__ = [
    "BIN_ATR", "CLUSTER_MIN_USD", "CLUSTER_OI_SHARE", "COHORT_IMBALANCE_MIN", "COHORT_MIN_GROSS_USD",
    "HLP_VAULT_ADDRESS", "LEADERBOARD_URL", "MAX_ATR", "PAIN_MAX_PER_SIDE", "Position", "STATE_WEIGHT",
    "Sweep", "TOP_VALUE", "TOP_VOLUME", "build_map", "build_positioning", "extract_hlp_addresses",
    "fetch_leaderboard", "parse_state", "pick_account_cohorts", "pick_accounts", "sweep", "sweep_from_payload",
    "sweep_to_payload",
]
