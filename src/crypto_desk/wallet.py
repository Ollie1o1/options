"""Read-only Hyperliquid wallet monitor plus optional Solana spot-collateral reader.

Uses only public `info` requests keyed by a public address. There is no signing path in this package.
Anything that could not be read is reported as unknown; it is never shown as zero or as protected.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from src.crypto_desk.feeds import fetch_helius_solana_balances
from src.crypto_desk.hyperliquid import HyperliquidClient, PerpAssetContext
from src.crypto_desk.pricing import funding_payment_usd
from src.crypto_desk.profile import CryptoProfile

LIQ_WATCH_FRAC: float = 0.15
LIQ_DANGER_FRAC: float = 0.10
LIQ_CRITICAL_FRAC: float = 0.05

SolanaReader = Callable[[str], Dict[str, Any]]


def liq_alert_level(liq_dist_frac: Optional[float]) -> str:
    """`OK` / `WATCH` (<15%) / `DANGER` (<10%) / `CRITICAL` (<5%) / `UNKNOWN`."""
    if liq_dist_frac is None:
        return "UNKNOWN"
    if liq_dist_frac < LIQ_CRITICAL_FRAC:
        return "CRITICAL"
    if liq_dist_frac < LIQ_DANGER_FRAC:
        return "DANGER"
    if liq_dist_frac < LIQ_WATCH_FRAC:
        return "WATCH"
    return "OK"


@dataclass(frozen=True)
class WalletPosition:
    coin: str
    side: str
    size: float
    entry_px: float
    mark_px: Optional[float]
    value_usd: float
    unrealized_pnl_usd: float
    return_on_equity: float
    leverage: float
    margin_mode: str
    margin_used_usd: float
    liq_px: Optional[float]
    liq_dist_frac: Optional[float]
    alert_level: str
    funding_received_usd: float           # since open; negative = paid
    hourly_carry_usd: Optional[float]     # at the current rate; negative = paying
    stop_px: Optional[float]
    stop_coverage_frac: float
    risk_to_stop_usd: Optional[float]
    flags: Tuple[str, ...]


@dataclass(frozen=True)
class WalletSnapshot:
    status: str                           # LIVE / NOT_CONFIGURED / ERROR
    note: str
    asof_ms: int
    address: Optional[str] = None
    account_value_usd: Optional[float] = None
    withdrawable_usd: Optional[float] = None
    margin_used_usd: Optional[float] = None
    total_notional_usd: Optional[float] = None
    account_leverage: Optional[float] = None
    cross_margin_ratio: Optional[float] = None    # maintenance / cross equity; 1.0 = liquidation
    open_risk_usd: float = 0.0
    unprotected_notional_usd: float = 0.0
    hourly_carry_usd: Optional[float] = None
    positions: Tuple[WalletPosition, ...] = ()
    spot_balances: Tuple[Dict[str, Any], ...] = ()
    solana: Optional[Dict[str, Any]] = field(default=None)


def _protective_stop(
    orders: Sequence[Mapping[str, Any]],
    coin: str,
    side: str,
    size: float,
    ref_px: float,
) -> Tuple[Optional[float], float]:
    """Nearest reduce-only trigger on the losing side and the share of the position it covers."""
    close_side = "A" if side == "long" else "B"
    stops: List[Tuple[float, float]] = []
    for o in orders:
        if o["coin"] != coin or not o["is_trigger"] or not o["reduce_only"] or o["side"] != close_side:
            continue
        px = float(o["trigger_px"])
        losing = px < ref_px if side == "long" else px > ref_px
        if px > 0.0 and losing:
            covered = size if o["is_position_tpsl"] else float(o["size"])
            stops.append((px, covered))
    if not stops:
        return None, 0.0
    nearest = max(p for p, _ in stops) if side == "long" else min(p for p, _ in stops)
    frac = min(1.0, sum(sz for _, sz in stops) / size) if size > 0.0 else 0.0
    return nearest, frac


def _build_position(
    raw: Mapping[str, Any],
    asset: Optional[PerpAssetContext],
    orders: Optional[Sequence[Mapping[str, Any]]],
) -> WalletPosition:
    coin, side = str(raw["coin"]), str(raw["side"])
    sign = 1.0 if side == "long" else -1.0
    size = abs(float(raw["szi"]))
    mark = asset.mark_px if asset is not None and asset.mark_px > 0.0 else None
    liq_px = raw["liquidation_px"]
    liq_px = float(liq_px) if liq_px is not None and float(liq_px) > 0.0 else None
    liq_dist = max(0.0, sign * (mark - liq_px) / mark) if mark is not None and liq_px is not None else None
    # No liquidation price on a long means it cannot be liquidated; only treat it as safe when marked
    level = "OK" if (liq_px is None and mark is not None) else liq_alert_level(liq_dist)

    ref = mark if mark is not None else float(raw["entry_px"])
    flags: List[str] = []
    stop_px: Optional[float] = None
    coverage = 0.0
    if orders is None:
        flags.append("STOPS_UNKNOWN")
    else:
        stop_px, coverage = _protective_stop(orders, coin, side, size, ref)
        if stop_px is None:
            flags.append("NO_STOP")
        elif coverage < 0.999:
            flags.append("PARTIAL_STOP")
        if stop_px is not None and liq_px is not None and sign * (stop_px - liq_px) <= 0.0:
            flags.append("STOP_BEYOND_LIQ")
    if level in ("DANGER", "CRITICAL"):
        flags.append("LIQ_PROXIMITY")

    risk = (
        size * coverage * max(0.0, sign * (mark - stop_px))
        if stop_px is not None and mark is not None
        else None
    )
    carry = (
        funding_payment_usd(side=side, position_size=size, oracle_px=asset.oracle_px, hourly_rate=asset.funding_hourly)
        if asset is not None and asset.oracle_px > 0.0 else None
    )
    return WalletPosition(
        coin=coin,
        side=side,
        size=size,
        entry_px=float(raw["entry_px"]),
        mark_px=mark,
        value_usd=float(raw["position_value_usd"]),
        unrealized_pnl_usd=float(raw["unrealized_pnl_usd"]),
        return_on_equity=float(raw["return_on_equity"]),
        leverage=float(raw["leverage_value"]),
        margin_mode=str(raw["leverage_type"]),
        margin_used_usd=float(raw["margin_used_usd"]),
        liq_px=liq_px,
        liq_dist_frac=liq_dist,
        alert_level=level,
        funding_received_usd=-float(raw["cum_funding_since_open_usd"]),
        hourly_carry_usd=carry,
        stop_px=stop_px,
        stop_coverage_frac=coverage,
        risk_to_stop_usd=risk,
        flags=tuple(flags),
    )


def read_wallet(
    profile: CryptoProfile,
    client: HyperliquidClient,
    *,
    assets: Mapping[str, PerpAssetContext],
    now_ms: Optional[int] = None,
    solana_reader: SolanaReader = fetch_helius_solana_balances,
) -> WalletSnapshot:
    """Read the configured public wallet. Never raises on a feed failure and never hides one."""
    now = int(now_ms if now_ms is not None else time.time() * 1000)
    solana: Optional[Dict[str, Any]] = None
    if profile.solana_wallet_address:
        try:
            solana = solana_reader(profile.solana_wallet_address)
        except Exception as exc:
            solana = {"available": False, "reason": str(exc), "sol_balance": None, "spl_tokens": []}

    addr = profile.hl_wallet_address
    if not addr:
        return WalletSnapshot(
            status="NOT_CONFIGURED",
            note="Add your public Hyperliquid 0x address in Settings to monitor live positions.",
            asof_ms=now,
            solana=solana,
        )
    try:
        state = client.get_clearinghouse_state(addr)
    except Exception as exc:
        return WalletSnapshot(
            status="ERROR", note=f"Hyperliquid account read failed: {exc}", asof_ms=now, address=addr, solana=solana
        )

    orders: Optional[List[Dict[str, Any]]]
    try:
        orders = client.get_open_orders(addr)
    except Exception:
        orders = None
    try:
        spot = client.get_spot_clearinghouse_state(addr)
    except Exception:
        spot = []

    positions = tuple(_build_position(p, assets.get(str(p["coin"])), orders) for p in state["positions"])
    ms = state["margin_summary"]
    equity = float(ms.get("account_value_usd") or 0.0)
    cross_eq = float(state.get("cross_account_value_usd") or 0.0)
    total_ntl = float(ms.get("total_ntl_pos_usd") or 0.0)
    carries = [p.hourly_carry_usd for p in positions]
    return WalletSnapshot(
        status="LIVE",
        note="" if orders is not None else "Open orders could not be read; stop coverage is unknown.",
        asof_ms=now,
        address=addr,
        account_value_usd=equity,
        withdrawable_usd=float(state.get("withdrawable_usd") or 0.0),
        margin_used_usd=float(ms.get("total_margin_used_usd") or 0.0),
        total_notional_usd=total_ntl,
        account_leverage=(total_ntl / equity) if equity > 0.0 else None,
        cross_margin_ratio=(
            float(state.get("cross_maintenance_margin_usd") or 0.0) / cross_eq if cross_eq > 0.0 else None
        ),
        open_risk_usd=sum(p.risk_to_stop_usd or 0.0 for p in positions),
        unprotected_notional_usd=sum(p.value_usd * (1.0 - p.stop_coverage_frac) for p in positions),
        hourly_carry_usd=None if any(c is None for c in carries) else float(sum(c or 0.0 for c in carries)),
        positions=positions,
        spot_balances=tuple(spot),
        solana=solana,
    )


__all__ = ["WalletPosition", "WalletSnapshot", "liq_alert_level", "read_wallet"]
