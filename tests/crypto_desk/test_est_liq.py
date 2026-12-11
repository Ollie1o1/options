"""Estimated liquidation map rebuilt from open-interest changes (pure, made-up numbers)."""
from __future__ import annotations

import pytest

from src.crypto_desk import est_liq as el

DAY = 86_400_000
P = el.EstLiqParams()


def book() -> el.EstLiqBook:
    return el.EstLiqBook(P)


def test_oi_increase_creates_long_and_short_liqs():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000_000.0, buy_share=0.5)
    inv = b.inventory()
    assert inv["usd"].sum() == pytest.approx(1_000_000.0)
    long100 = inv[(inv["side"] == 1) & (inv["lev"] == 100.0)]
    short100 = inv[(inv["side"] == -1) & (inv["lev"] == 100.0)]
    assert float(long100["liq_px"].iloc[0]) == pytest.approx(100.0 * (1 - 0.01 + 0.005))
    assert float(short100["liq_px"].iloc[0]) == pytest.approx(100.0 * (1 + 0.01 - 0.005))
    assert float(long100["usd"].iloc[0]) == pytest.approx(1_000_000.0 * 0.5 * 0.10)


def test_split_follows_buy_share_bounded():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.95)
    inv = b.inventory()
    assert inv[inv["side"] == 1]["usd"].sum() == pytest.approx(700.0)          # capped at 0.7
    assert inv[inv["side"] == -1]["usd"].sum() == pytest.approx(300.0)


def test_cross_liquidates_and_counts_it():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.5)
    # A drop to 98.4 takes out the 100x (99.5) and 50x (98.5) longs; 25x (96.5) and 10x (90.5) survive.
    out = b.step(1, high=100.0, low=98.4, vwap=99.0, oi_delta_usd=0.0, buy_share=0.5)
    assert out["liquidated_long_usd"] == pytest.approx(500.0 * (0.10 + 0.20))
    inv = b.inventory()
    assert set(inv[inv["side"] == 1]["lev"]) == {10.0, 25.0}


def test_oi_decrease_beyond_liquidations_scales_the_rest():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.5)
    b.step(1, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=-250.0, buy_share=0.5)
    assert b.inventory()["usd"].sum() == pytest.approx(750.0)


def test_oi_decrease_explained_by_liquidations_does_not_scale_twice():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.5)
    out = b.step(1, high=100.0, low=98.4, vwap=99.0, oi_delta_usd=-100.0, buy_share=0.5)   # 150 liquidated
    assert out["liquidated_long_usd"] == pytest.approx(150.0)
    assert b.inventory()["usd"].sum() == pytest.approx(850.0)


def test_age_out_after_30_days():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.5)
    b.step(31 * DAY, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=500.0, buy_share=0.5)
    inv = b.inventory()
    assert inv["usd"].sum() == pytest.approx(500.0)
    assert int(inv["ts_ms"].min()) == 31 * DAY


def test_clusters_by_quarter_atr_with_min_share():
    b = book()
    b.step(0, high=100.0, low=100.0, vwap=100.0, oi_delta_usd=1_000.0, buy_share=0.5)
    cl = b.clusters(price=100.0, atr=2.0, min_share=0.15)
    sides = {(c["side"], round(c["px"], 2)) for c in cl}
    assert ("long_liq", 96.5) in sides and ("short_liq", 103.5) in sides            # 25x: 17.5% each
    assert all(c["share"] >= 0.15 for c in cl)
    assert all((c["px"] < 100.0) == (c["side"] == "long_liq") for c in cl)
