"""Offline tests for `src.crypto_desk.wallet` (strictly read-only Hyperliquid + Solana monitor)."""
from __future__ import annotations

import inspect
from typing import Any, Dict, List

import pytest

from src.crypto_desk import wallet as wallet_mod
from src.crypto_desk.hyperliquid import HyperliquidClient
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.wallet import liq_alert_level, read_wallet
from tests.crypto_desk.test_scanners import _make_perp

ADDR = "0xAbCdEf0123456789aBcDeF0123456789AbCdEf01"
HOUR_MS = 3_600_000


def _position(coin: str, szi: float, entry: float, value: float, liq: Any, *, lev: float = 5.0,
              funding: float = 0.0, upnl: float = 0.0, kind: str = "isolated") -> Dict[str, Any]:
    return {"position": {
        "coin": coin, "szi": str(szi), "entryPx": str(entry), "positionValue": str(value),
        "unrealizedPnl": str(upnl), "returnOnEquity": "0.1", "liquidationPx": None if liq is None else str(liq),
        "marginUsed": str(value / lev), "leverage": {"type": kind, "value": lev}, "maxLeverage": 20,
        "cumFunding": {"allTime": str(funding), "sinceOpen": str(funding), "sinceChange": "0"},
    }}


class Transport:
    def __init__(self, positions: List[Dict[str, Any]], orders: List[Dict[str, Any]], **over: Any) -> None:
        self.types: List[str] = []
        self.payloads = {
            "clearinghouseState": {
                "marginSummary": {"accountValue": "10000", "totalNtlPos": "20000", "totalRawUsd": "0",
                                  "totalMarginUsed": "4000"},
                "crossMarginSummary": {"accountValue": "8000", "totalNtlPos": "0", "totalRawUsd": "0",
                                       "totalMarginUsed": "0"},
                "crossMaintenanceMarginUsed": "1600", "withdrawable": "5000", "assetPositions": positions,
                "time": 1_760_000_000_000,
            },
            "spotClearinghouseState": {"balances": [{"coin": "USDC", "token": 0, "total": "250", "hold": "0"}]},
            "frontendOpenOrders": orders,
        }
        self.payloads.update(over)

    def __call__(self, url: str, payload: Dict[str, Any], timeout: float) -> Any:
        self.types.append(str(payload["type"]))
        out = self.payloads[payload["type"]]
        if isinstance(out, Exception):
            raise out
        return out


def _stop(coin: str, px: float, side: str, sz: float, reduce_only: bool = True) -> Dict[str, Any]:
    return {"coin": coin, "side": side, "limitPx": "0", "sz": str(sz), "oid": 1, "timestamp": 1,
            "isTrigger": True, "triggerPx": str(px), "reduceOnly": reduce_only, "isPositionTpsl": False,
            "orderType": "Stop Market", "triggerCondition": f"Price below {px}", "origSz": str(sz)}


def _read(tr: Transport, **kw: Any) -> Any:
    client = HyperliquidClient(transport=tr)
    prof = CryptoProfile(hl_wallet_address=ADDR)
    assets = {"BTC": _make_perp("BTC", 60_000.0, funding_apr=0.1095), "SOL": _make_perp("SOL", 70.0, funding_apr=-0.5)}
    return read_wallet(prof, client, assets=assets, **kw)


def test_wallet_is_unavailable_without_a_configured_address_and_makes_no_request() -> None:
    tr = Transport([], [])
    snap = read_wallet(CryptoProfile(), HyperliquidClient(transport=tr), assets={})
    assert snap.status == "NOT_CONFIGURED" and tr.types == []


def test_wallet_only_ever_sends_read_only_info_requests() -> None:
    tr = Transport([_position("BTC", 0.1, 60_000, 6_000, 50_000)], [])
    _read(tr)
    assert set(tr.types) <= {"clearinghouseState", "spotClearinghouseState", "frontendOpenOrders"}
    src = inspect.getsource(wallet_mod)
    for forbidden in ("/exchange", "private_key", "sign(", "eth_account", "cancel"):
        assert forbidden not in src


def test_position_liq_distance_and_hourly_carry_are_measured_from_the_live_mark() -> None:
    snap = _read(Transport([_position("BTC", 0.1, 58_000, 6_000, 51_000),
                            _position("SOL", -100, 72.0, 7_000, 84.0, funding=-12.5)], []))
    btc, sol = {p.coin: p for p in snap.positions}["BTC"], {p.coin: p for p in snap.positions}["SOL"]
    assert btc.liq_dist_frac == pytest.approx(0.15)
    assert sol.liq_dist_frac == pytest.approx(0.20)
    assert btc.hourly_carry_usd == pytest.approx(-6_000 * 0.1095 / 8760)   # long pays positive funding
    assert sol.hourly_carry_usd == pytest.approx(-7_000 * 0.5 / 8760)      # short pays negative funding
    # Hyperliquid reports funding paid as positive; a negative figure was received
    assert sol.funding_received_usd == pytest.approx(12.5)


def test_missing_mark_leaves_distance_unavailable_rather_than_guessing() -> None:
    snap = _read(Transport([_position("DOGE", 100, 0.1, 10, 0.05)], []))
    p = snap.positions[0]
    assert p.mark_px is None and p.liq_dist_frac is None and p.alert_level == "UNKNOWN"


def test_stop_coverage_recognises_reduce_only_triggers_on_the_losing_side_only() -> None:
    pos = [_position("BTC", 0.1, 60_000, 6_000, 50_000)]
    assert _read(Transport(pos, [])).positions[0].stop_px is None
    assert "NO_STOP" in _read(Transport(pos, [])).positions[0].flags
    covered = _read(Transport(pos, [_stop("BTC", 57_000, "A", 0.1)])).positions[0]
    assert covered.stop_px == 57_000 and covered.stop_coverage_frac == pytest.approx(1.0) and "NO_STOP" not in covered.flags
    partial = _read(Transport(pos, [_stop("BTC", 57_000, "A", 0.04)])).positions[0]
    assert partial.stop_coverage_frac == pytest.approx(0.4) and "PARTIAL_STOP" in partial.flags
    take_profit = _read(Transport(pos, [_stop("BTC", 66_000, "A", 0.1)])).positions[0]
    assert take_profit.stop_px is None
    entry_trigger = _read(Transport(pos, [_stop("BTC", 57_000, "A", 0.1, reduce_only=False)])).positions[0]
    assert entry_trigger.stop_px is None


def test_stop_beyond_the_liquidation_price_is_flagged_as_useless() -> None:
    pos = [_position("BTC", 0.1, 60_000, 6_000, 55_000)]
    p = _read(Transport(pos, [_stop("BTC", 54_000, "A", 0.1)])).positions[0]
    assert "STOP_BEYOND_LIQ" in p.flags


def test_full_position_tpsl_trigger_with_zero_size_counts_as_full_coverage() -> None:
    order = {**_stop("BTC", 57_000, "A", 0.0), "isPositionTpsl": True}
    p = _read(Transport([_position("BTC", 0.1, 60_000, 6_000, 50_000)], [order])).positions[0]
    assert p.stop_coverage_frac == 1.0


def test_open_orders_failure_marks_stops_unknown_instead_of_missing() -> None:
    p = _read(Transport([_position("BTC", 0.1, 60_000, 6_000, 50_000)], [],
                        frontendOpenOrders=RuntimeError("boom"))).positions[0]
    assert "NO_STOP" not in p.flags and "STOPS_UNKNOWN" in p.flags


def test_account_margin_ratio_and_open_risk_to_stops() -> None:
    snap = _read(Transport([_position("BTC", 0.1, 60_000, 6_000, 50_000)], [_stop("BTC", 57_000, "A", 0.1)]))
    assert snap.status == "LIVE"
    assert snap.cross_margin_ratio == pytest.approx(0.2)
    assert snap.account_value_usd == 10_000 and snap.account_leverage == pytest.approx(2.0)
    assert snap.open_risk_usd == pytest.approx(300.0)   # 0.1 BTC x ($60k mark - $57k stop)
    assert snap.unprotected_notional_usd == 0.0


def test_unstopped_notional_is_reported_instead_of_an_invented_risk() -> None:
    snap = _read(Transport([_position("BTC", 0.1, 60_000, 6_000, 50_000)], []))
    assert snap.open_risk_usd == 0.0 and snap.unprotected_notional_usd == pytest.approx(6_000.0)


@pytest.mark.parametrize("dist,level", [(0.40, "OK"), (0.14, "WATCH"), (0.08, "DANGER"), (0.03, "CRITICAL"),
                                        (None, "UNKNOWN")])
def test_liq_alert_levels(dist: Any, level: str) -> None:
    assert liq_alert_level(dist) == level


def test_clearinghouse_failure_is_reported_as_error_not_as_an_empty_account() -> None:
    snap = _read(Transport([], [], clearinghouseState=RuntimeError("down")))
    assert snap.status == "ERROR" and snap.account_value_usd is None and "down" in snap.note


def test_solana_balances_are_optional_and_never_block_the_hyperliquid_read() -> None:
    def helius(addr: str) -> Dict[str, Any]:
        raise RuntimeError("helius down")

    tr = Transport([], [])
    prof = CryptoProfile(hl_wallet_address=ADDR, solana_wallet_address="TokenkegQfeZyiNwAJbNbGKPFXCWuBvf9Ss623VQ5DA")
    snap = read_wallet(prof, HyperliquidClient(transport=tr), assets={}, solana_reader=helius)
    assert snap.status == "LIVE" and snap.solana is not None and snap.solana["available"] is False
