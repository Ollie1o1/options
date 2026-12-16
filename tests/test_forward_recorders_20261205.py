"""Offline unit tests for Phase 2 nightly forward recorders and vol/crypto context archives."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import crowding_forward as cf
from src.odds import earnings_move_forward as emf
from src.odds import news_volume_forward as nvf
from src.odds import vol_context_archive as vca
from src.odds.pop_forward import ReadLocked


def _make_ohlcv_db(path: Path, ticker: str, n_days: int = 700, end: dt.date = dt.date(2026, 12, 18)) -> List[str]:
    rng = np.random.default_rng(42)
    dates: List[str] = []
    cur = end
    while len(dates) < n_days:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()
    rets = rng.normal(0.0, 0.014, size=len(dates))
    closes = 100.0 * np.exp(np.cumsum(rets))
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    con.executemany(
        "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
        [(ticker, d, float(c), float(c * 1.01), float(c * 0.99), 1_000_000.0) for d, c in zip(dates, closes)],
    )
    con.commit()
    con.close()
    return dates


def _make_chain_db(path: Path, symbol: str, snap_date: str, earnings_date: str, spot: float = 100.0) -> None:
    con = sqlite3.connect(str(path))
    con.execute(
        "CREATE TABLE IF NOT EXISTS chain_snapshots ("
        "symbol TEXT, snap_date TEXT, contract TEXT, type TEXT, strike REAL, expiration TEXT, "
        "bid REAL, ask REAL, iv REAL, delta REAL, gamma REAL, open_interest REAL, spot REAL)"
    )
    con.execute("CREATE TABLE IF NOT EXISTS archive_earnings (symbol TEXT, snap_date TEXT, event_date TEXT)")
    con.execute("INSERT INTO archive_earnings VALUES (?,?,?)", (symbol, snap_date, earnings_date))
    sd = dt.date.fromisoformat(snap_date)
    exp_earn = (dt.date.fromisoformat(earnings_date) + dt.timedelta(days=2)).isoformat()
    exp_front = (sd + dt.timedelta(days=25)).isoformat()
    exp_back = (sd + dt.timedelta(days=90)).isoformat()
    rows = [
        # Pre-earnings ATM straddle: mid = 2.0 + 2.0 = 4.0 -> 4.0% implied move
        (symbol, snap_date, "C1", "call", 100.0, exp_earn, 1.9, 2.1, 0.45, 0.51, 0.04, 1000, spot),
        (symbol, snap_date, "P1", "put", 100.0, exp_earn, 1.9, 2.1, 0.45, -0.49, 0.04, 1000, spot),
        # Front 25d chain (high front IV = 0.50, negative put skew & put-call parity borrow)
        (symbol, snap_date, "CF", "call", 100.0, exp_front, 4.0, 4.2, 0.50, 0.52, 0.03, 500, spot),
        (symbol, snap_date, "PF", "put", 100.0, exp_front, 5.2, 5.4, 0.50, -0.48, 0.03, 1500, spot),
        (symbol, snap_date, "PF25", "put", 90.0, exp_front, 1.5, 1.7, 0.58, -0.25, 0.02, 1200, spot),
        (symbol, snap_date, "CF25", "call", 110.0, exp_front, 1.2, 1.4, 0.47, 0.25, 0.02, 800, spot),
        # Back 90d chain (lower IV = 0.30 -> term_ratio = 1.67)
        (symbol, snap_date, "CB", "call", 100.0, exp_back, 6.0, 6.2, 0.30, 0.52, 0.02, 400, spot),
        (symbol, snap_date, "PB", "put", 100.0, exp_back, 5.8, 6.0, 0.30, -0.48, 0.02, 400, spot),
    ]
    con.executemany("INSERT INTO chain_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    con.close()


def test_earnings_move_forward_record_and_lock(tmp_path):
    ohlcv_db = tmp_path / "ohlcv.db"
    chain_db = tmp_path / "chain.db"
    log_path = tmp_path / "earn_log.jsonl"
    dates = _make_ohlcv_db(ohlcv_db, "NVDA", n_days=700, end=dt.date(2026, 12, 18))
    origin = "2026-12-08"
    earn_date = "2026-12-10"
    _make_chain_db(chain_db, "NVDA", origin, earn_date, spot=100.0)

    # 8 past SEC 8-K item 2.02 reaction timestamps (all well before origin)
    accepted = [f"{dates[i]}T12:00:00Z" for i in range(100, 580, 60)]

    res = emf.record(
        today=dt.date(2026, 12, 9),
        archive_db=str(chain_db),
        ohlcv_db=str(ohlcv_db),
        log_path=str(log_path),
        accepted_for=lambda sym: accepted,
    )
    assert res["logged"] == 1
    assert res["total"] == 1
    # Idempotent second run
    res2 = emf.record(
        today=dt.date(2026, 12, 9),
        archive_db=str(chain_db),
        ohlcv_db=str(ohlcv_db),
        log_path=str(log_path),
        accepted_for=lambda sym: accepted,
    )
    assert res2["logged"] == 0
    assert emf.counts(str(log_path))["observations"] == 1

    with pytest.raises(ReadLocked):
        emf.read(today=dt.date(2027, 5, 31), log_path=str(log_path), ohlcv_db=str(ohlcv_db))

    out = emf.read(today=dt.date(2027, 6, 1), log_path=str(log_path), ohlcv_db=str(ohlcv_db))
    assert out["resolved"] == 1


@dataclass
class _DummyNews:
    headline: str
    source: str
    published: dt.datetime
    sentiment: float = 0.0
    relevance: float = 1.0
    url: str = ""


def test_news_volume_baseline_record_and_lock(tmp_path):
    news_db = tmp_path / "news.db"
    ohlcv_db = tmp_path / "ohlcv.db"
    log_path = tmp_path / "news_log.jsonl"
    _make_ohlcv_db(ohlcv_db, "AAPL", n_days=700, end=dt.date(2026, 12, 24))

    # Populate 16 prior days with 2 headlines each, then 8 headlines on 2026-12-08 (4x median)
    from src.news_archive import archive_items

    for k in range(1, 17):
        day = dt.date(2026, 12, 8) - dt.timedelta(days=k)
        ts = dt.datetime(day.year, day.month, day.day, 14, 0, tzinfo=dt.timezone.utc)
        archive_items(
            [_DummyNews(f"Headline {k}-{j}", "Wire", ts) for j in range(2)],
            "AAPL",
            db_path=str(news_db),
            now=ts,
        )

    origin = dt.date(2026, 12, 8)
    ts_today = dt.datetime(2026, 12, 8, 15, 0, tzinfo=dt.timezone.utc)
    res = nvf.record(
        today=origin,
        symbols=["AAPL"],
        news_db=str(news_db),
        ohlcv_db=str(ohlcv_db),
        log_path=str(log_path),
        fetcher=lambda sym: [_DummyNews(f"Breaking {j}", "Wire", ts_today) for j in range(8)],
        n_paths=500,
    )
    assert res["archived"] == 8
    assert res["logged"] == 1
    rows = nvf.read_log(str(log_path))
    assert rows[0]["flagged"] is True
    assert rows[0]["ratio"] == 4.0

    with pytest.raises(ReadLocked):
        nvf.read(today=dt.date(2027, 5, 31), log_path=str(log_path), ohlcv_db=str(ohlcv_db))

    out = nvf.read(today=dt.date(2027, 6, 1), log_path=str(log_path), ohlcv_db=str(ohlcv_db))
    assert out["resolved"] == 1 and out["flagged_n"] == 1


def test_vol_context_archive_extracts_market_and_chain_metrics(tmp_path):
    chain_db = tmp_path / "chain.db"
    vol_db = tmp_path / "vol_ctx.db"
    _make_chain_db(chain_db, "NVDA", "2026-12-08", "2026-12-10", spot=100.0)

    def fake_get_text(url: str) -> str:
        if "VIX9D" in url:
            return "DATE,CLOSE\n2026-12-08,24.0\n"
        if "VIX3M" in url:
            return "DATE,CLOSE\n2026-12-08,20.0\n"
        if "VIX6M" in url:
            return "DATE,CLOSE\n2026-12-08,21.0\n"
        if "VVIX" in url:
            return "DATE,CLOSE\n2026-12-08,112.0\n"
        if "SKEW" in url:
            return "DATE,CLOSE\n2026-12-08,145.0\n"
        if "VIX_History" in url:
            return "DATE,CLOSE\n2026-12-08,22.0\n"
        if "BAMLH0A0HYM2" in url:
            return "DATE,BAMLH0A0HYM2\n2026-12-08,4.15\n"
        if "BAMLC0A0CM" in url:
            return "DATE,BAMLC0A0CM\n2026-12-08,1.05\n"
        if "DFF" in url:
            return "DATE,DFF\n2026-12-08,4.50\n"
        return "DATE,VAL\n2026-12-08,4.20\n"

    ent, mx = vca.event_uncertainty_metrics([0.52, 0.48])
    assert ent is not None and ent > 0.99 and mx == 0.52

    res = vca.record(
        "2026-12-08",
        db_path=str(vol_db),
        archive_db=str(chain_db),
        get_text=fake_get_text,
        kalshi_fn=lambda: {
            "fomc_entropy": ent, "fomc_max_prob": mx,
            "cpi_entropy": None, "cpi_max_prob": None, "brackets": {},
        },
    )
    assert res["symbols_archived"] == 1
    mkt = vca.latest_market_context(str(vol_db))
    assert mkt is not None and mkt["vix_term_ratio"] == 1.2 and mkt["hy_oas"] == 4.15
    sym = vca.latest_symbol_chain_structure("NVDA", str(vol_db))
    assert sym is not None
    assert sym["iv_term_ratio"] is not None and sym["iv_term_ratio"] > 1.5
    assert sym["implied_borrow_ann"] is not None and sym["implied_borrow_ann"] > 0.15
    assert sym["net_gex_usd"] is not None and sym["net_gex_usd"] < 0


def test_crypto_crowding_archive_and_forward_lock(tmp_path):
    cdb = tmp_path / "crypto_crowd.db"
    log_path = tmp_path / "crypto_log.jsonl"

    def fake_post(url: str, payload: Dict[str, Any]) -> Any:
        t = payload.get("type")
        if t == "metaAndAssetCtxs":
            return [
                {"universe": [{"name": "BTC"}, {"name": "ETH"}, {"name": "SOL"}]},
                [
                    {"markPx": "100100", "oraclePx": "100000", "funding": "0.00005", "openInterest": "20000", "dayNtlVlm": "5000000000"},
                    {"markPx": "3500", "oraclePx": "3500", "funding": "0.00001", "openInterest": "50000", "dayNtlVlm": "1000000000"},
                    {"markPx": "200", "oraclePx": "200", "funding": "0.00001", "openInterest": "100000", "dayNtlVlm": "500000000"},
                ],
            ]
        if t == "predictedFundings":
            return [["BTC", [["HlPerp", {"fundingRate": "0.00006"}]]]]
        if t == "l2Book":
            return {
                "levels": [
                    [{"px": "99900", "sz": "2.0"}, {"px": "99000", "sz": "5.0"}],
                    [{"px": "100100", "sz": "1.5"}, {"px": "101000", "sz": "4.0"}],
                ]
            }
        return {}

    def fake_get_json(url: str) -> Any:
        if "kraken" in url:
            return {"tickers": [{"symbol": "PF_XBTUSD", "fundingRate": 0.00001}]}
        if "bybit" in url:
            return {"result": {"list": [{"symbol": "BTCUSDT", "fundingRate": "0.0001"}]}}
        if "get_volatility_index_data" in url:
            return {"result": {"data": [[1700000000000, 50, 52, 49, 55.5]]}}
        if "get_book_summary_by_currency" in url:
            return {
                "result": [
                    {"instrument_name": "BTC-15DEC26-100000-C", "mark_iv": 62.0, "underlying_price": 100000.0},
                    {"instrument_name": "BTC-08JAN27-100000-C", "mark_iv": 54.0, "underlying_price": 100000.0},
                    {"instrument_name": "BTC-08JAN27-110000-C", "mark_iv": 52.0, "underlying_price": 100000.0},
                    {"instrument_name": "BTC-08JAN27-90000-P", "mark_iv": 60.0, "underlying_price": 100000.0},
                ]
            }
        if "coinbase" in url:
            return {"price": "100080.0"}
        if "binance" in url:
            return {"price": "100000.0"}
        if "stablecoins.llama.fi" in url:
            return {"peggedAssets": [{"symbol": "USDT", "price": 0.9995}, {"symbol": "USDe", "price": 0.9960}]}
        if "mempool.space" in url:
            return {"fastestFee": 65}
        return {}

    def fake_get_text(url: str) -> str:
        return "<table><tr><td>07 Dec 2026</td><td>100.0</td><td>(250.5)</td></tr></table>"

    snap = ca.record(
        "2026-12-08",
        db_path=str(cdb),
        get_json=fake_get_json,
        post_json=fake_post,
        get_text=fake_get_text,
    )
    assert snap["coins_written"] == 3
    btc_hist = ca.load_coin_history("BTC", db_path=str(cdb))
    assert len(btc_hist) == 1
    row = btc_hist[0]
    assert row["hl_funding_ann"] is not None and row["hl_funding_ann"] > 0.40
    assert row["deribit_term_slope"] is not None and row["deribit_term_slope"] > 0.05
    assert row["deribit_rr_25d"] is not None and row["deribit_rr_25d"] < 0
    assert row["etf_net_flow_usd_m"] == -250.5
    assert row["stablecoin_max_depeg_bps"] == 40.0 and row["worst_stablecoin"] == "USDE"
    assert row["chain_congestion_flag"] == 1

    # Synthetic Bitstamp daily bars for forward odds logging
    rng = np.random.default_rng(7)
    n_bars = 900
    start_d = dt.date(2024, 7, 1)
    times = [
        int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
        for d in (start_d + dt.timedelta(days=i) for i in range(n_bars))
    ]
    closes = 60_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.025, size=n_bars)))
    bars = pd.DataFrame({
        "open_time_ms": times,
        "close": closes,
        "high": closes * 1.02,
        "low": closes * 0.98,
        "volume": np.full(n_bars, 1000.0),
    })

    fwd = cf.record(
        today=dt.date(2026, 12, 8),
        archive_db=str(cdb),
        log_path=str(log_path),
        bars_loader=lambda c: bars,
        capture_snapshot=False,
        n_paths=500,
    )
    assert fwd["logged"] == 3
    logged = cf.read_log(str(log_path))
    btc_log = next(r for r in logged if r["coin"] == "BTC")
    assert btc_log["crowded"] is True

    with pytest.raises(ReadLocked):
        cf.read(today=dt.date(2027, 5, 31), log_path=str(log_path), bars_loader=lambda c: bars)

    out = cf.read(today=dt.date(2027, 6, 1), log_path=str(log_path), bars_loader=lambda c: bars)
    assert out["resolved"] == 3 and out["crowded_n"] == 1


def test_news_volume_universe_was_widened_to_100_stocks_before_any_observation() -> None:
    from src.selector_study.db import AGREED_SYMBOLS

    syms = nvf._study_symbols("unused")
    stocks = [s for s in syms if s not in nvf.FUNDS]
    assert len(stocks) == 100 and len(set(nvf.ADDED_20261216)) == len(nvf.ADDED_20261216) == 84
    assert {s for s in AGREED_SYMBOLS if s not in nvf.FUNDS} <= set(stocks)
    assert not set(nvf.ADDED_20261216) & nvf.FUNDS

