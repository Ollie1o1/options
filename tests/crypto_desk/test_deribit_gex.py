"""Offline tests for Deribit GEX, strike walls, gamma flip, and expiry pin (`src/crypto_desk/deribit_gex.py`)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from src.crypto_desk import deribit_gex as dg


def _ms(y: int, m: int, d: int, h: int = 8) -> int:
    return int(dt.datetime(y, m, d, h, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)


def test_pinning_chain_identifies_walls_friday_expiry_and_max_pain() -> None:
    # Wednesday 2026-12-09 08:00 UTC -> Friday 2026-12-11 08:00 UTC is 48h away (Friday expiry pin window)
    now_ms = _ms(2026, 12, 9, 8)
    fri_ms = _ms(2026, 12, 11, 8)
    later_ms = _ms(2026, 12, 25, 8)
    rows = [
        {"strike": 52_000.0, "type": "call", "mark_iv": 0.55, "open_interest": 1_200.0, "expiration_timestamp_ms": fri_ms},
        {"strike": 50_000.0, "type": "call", "mark_iv": 0.52, "open_interest": 900.0, "expiration_timestamp_ms": fri_ms},
        {"strike": 50_000.0, "type": "put", "mark_iv": 0.54, "open_interest": 300.0, "expiration_timestamp_ms": fri_ms},
        {"strike": 47_000.0, "type": "put", "mark_iv": 0.58, "open_interest": 450.0, "expiration_timestamp_ms": fri_ms},
        {"strike": 55_000.0, "type": "call", "mark_iv": 0.60, "open_interest": 400.0, "expiration_timestamp_ms": later_ms},
    ]
    g = dg.analyze_gex(pd.DataFrame(rows), coin="BTC", spot_px=50_000.0, now_ms=now_ms, atr=2_000.0)
    assert g is not None
    assert g["regime"] == "pinning" and g["net_gex_1pct_usd"] > 0 and g["gross_gex_1pct_usd"] > g["net_gex_1pct_usd"]
    assert g["call_wall"]["px"] in (50_000.0, 52_000.0)
    assert g["put_wall"]["px"] in (47_000.0, 50_000.0)
    exp = g["next_expiry"]
    assert exp["is_friday_expiry"] is True and exp["pin_window"] is True
    assert exp["hours_to_expiry"] == pytest.approx(48.0)
    assert exp["max_pain_px"] == pytest.approx(50_000.0)
    assert exp["top_pin_strike"] == pytest.approx(50_000.0)
    assert "estimated dealer sign" in g["lines"][0]


def test_accelerating_chain_computes_gamma_flip_and_handles_percent_iv() -> None:
    now_ms = _ms(2026, 12, 9, 8)
    exp_ms = _ms(2026, 12, 18, 8)
    # Heavy puts below 100 and heavy calls above 110 -> gamma flips between 95 and 115; percent IV (65.0) normalized
    rows = [
        {"strike": 92.0, "type": "put", "mark_iv": 68.0, "open_interest": 8_000.0, "expiration_timestamp_ms": exp_ms},
        {"strike": 96.0, "type": "put", "mark_iv": 65.0, "open_interest": 10_000.0, "expiration_timestamp_ms": exp_ms},
        {"strike": 108.0, "type": "call", "mark_iv": 62.0, "open_interest": 9_000.0, "expiration_timestamp_ms": exp_ms},
        {"strike": 112.0, "type": "call", "mark_iv": 64.0, "open_interest": 7_000.0, "expiration_timestamp_ms": exp_ms},
    ]
    g = dg.analyze_gex(pd.DataFrame(rows), coin="SOL", spot_px=98.0, now_ms=now_ms)
    assert g is not None
    assert g["regime"] == "accelerating" and g["net_gex_1pct_usd"] < 0
    assert g["gamma_flip"] is not None and 96.0 < g["gamma_flip"] < 110.0


def test_empty_or_expired_chain_returns_none() -> None:
    now_ms = _ms(2026, 12, 9, 8)
    assert dg.analyze_gex(None, coin="BTC", spot_px=50_000.0, now_ms=now_ms) is None
    expired = pd.DataFrame([
        {"strike": 50_000.0, "type": "call", "mark_iv": 0.5, "open_interest": 100.0, "expiration_timestamp_ms": now_ms - 1000}
    ])
    assert dg.analyze_gex(expired, coin="BTC", spot_px=50_000.0, now_ms=now_ms) is None
