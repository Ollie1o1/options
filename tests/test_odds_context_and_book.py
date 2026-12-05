"""Offline unit tests for equity event/landmine flags (Phase 4), crypto context (Phase 5), and cross-asset book (Phase 6)."""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import odds_context as coc
from src.odds import event_flags as ef
from src.odds import service as sv
from src.odds import vol_context_archive as vca


def _equity_db(path: Path, tickers=("SPY", "QQQ", "AMD"), n: int = 800, end: dt.date = dt.date(2026, 12, 4)) -> List[str]:
    dates: List[str] = []
    cur = end
    while len(dates) < n:
        if cur.weekday() < 5:
            dates.append(cur.isoformat())
        cur -= dt.timedelta(days=1)
    dates.reverse()
    rng = np.random.default_rng(11)
    common = rng.normal(0.0, 0.009, size=n)
    con = sqlite3.connect(str(path))
    con.execute("CREATE TABLE IF NOT EXISTS ohlcv (ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL)")
    for j, t in enumerate(tickers):
        r = common + np.random.default_rng(j + 30).normal(0.0, 0.007, size=n)
        c = 100.0 * np.exp(np.cumsum(r))
        con.executemany(
            "INSERT INTO ohlcv VALUES (?,?,?,?,?,?)",
            [(t, dates[i], float(c[i]), float(c[i] * 1.006), float(c[i] * 0.994), 2_000_000.0) for i in range(n)],
        )
    con.commit()
    con.close()
    return dates


def test_equity_context_flags_covers_macro_bellwether_chain_and_filings(tmp_path):
    odb = tmp_path / "ohlcv.db"
    dates = _equity_db(odb, tickers=("AMD",), n=700, end=dt.date(2026, 12, 4))
    hist = pd.DataFrame({"date": dates, "close": np.full(len(dates), 150.0), "high": np.full(len(dates), 152.0), "low": np.full(len(dates), 148.0)})

    # Calendar with FOMC inside window (2026-12-09)
    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"events": {"FOMC": ["2026-12-09"], "CPI": ["2026-12-10"], "NFP": []}}), encoding="utf-8")

    # Archive DB with bellwether NVDA earnings on 2026-12-10
    adb = tmp_path / "chain.db"
    con = sqlite3.connect(str(adb))
    con.execute("CREATE TABLE archive_earnings (symbol TEXT, snap_date TEXT, event_date TEXT)")
    con.execute("INSERT INTO archive_earnings VALUES ('NVDA', '2026-12-04', '2026-12-10')")
    con.commit()
    con.close()

    # Vol context DB with VIX backwardation, HY stress, Kalshi contested FOMC, IV inversion, HTB borrow, negative GEX
    vdb = vca.ensure_db(str(tmp_path / "vol.db"))
    con = sqlite3.connect(vdb)
    con.execute(
        "INSERT INTO market_vol_daily VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("2026-12-04", 26.0, 23.0, 21.0, 22.0, 115.0, 140.0, 1.24, 5.40, 1.2, 4.3, 4.1, 4.5, 0.98, 0.55, None, None, "{}", "2026-12-04T22:00:00Z"),
    )
    con.execute(
        "INSERT INTO symbol_chain_structure VALUES (?,?,?,?,?,?,?,?,?,?,?)",
        ("2026-12-04", "AMD", 150.0, 0.65, 0.45, 1.44, 0.14, -50_000_000.0, 152.0, 0.08, 0.03),
    )
    con.commit()
    con.close()

    # Catalyst DB with PDUFA inside window
    cat_db = tmp_path / "catalyst.db"
    con = sqlite3.connect(str(cat_db))
    con.execute("CREATE TABLE pdufa (ticker TEXT, pdufa_date TEXT, drug TEXT)")
    con.execute("INSERT INTO pdufa VALUES ('AMD', '2026-12-08', 'DemoCatalyst')")
    con.commit()
    con.close()

    subs = {
        "filings": {
            "recent": {
                "form": ["8-K", "424B5"],
                "filingDate": ["2026-12-01", "2026-11-28"],
                "items": [["4.02"], []],
            }
        }
    }
    filings = ef.parse_material_filings(subs, dt.date(2026, 12, 4))
    assert len(filings) == 2

    ctx = ef.build_equity_context_flags(
        "AMD",
        asof=dt.date(2026, 12, 4),
        end_date=dt.date(2026, 12, 11),
        hist=hist,
        next_ex_div=dt.date(2026, 12, 8),
        calendar_path=str(cal),
        archive_db=str(adb),
        vol_db=vdb,
        catalyst_db=str(cat_db),
        material_filings=filings,
    )
    ids = {f["id"] for f in ctx["flags"]}
    assert {
        "macro_event", "ex_dividend", "pdufa", "material_sec_filing",
        "bellwether_earnings", "unexplained_event_vol", "hard_to_borrow",
        "dealer_gex", "vix_backwardation", "credit_stress",
    }.issubset(ids)
    assert any("contested" in ln for ln in ctx["lines"])


def test_crypto_odds_context_flags_crowding_thin_book_deribit_and_depeg(tmp_path):
    cdb = ca.ensure_db(str(tmp_path / "crypto_crowd.db"))
    con = sqlite3.connect(cdb)
    # 25 prior normal days with depth=10M and funding=0.05
    for k in range(25, 0, -1):
        d = (dt.date(2026, 12, 4) - dt.timedelta(days=k)).isoformat()
        con.execute(
            "INSERT INTO crypto_daily_snapshot VALUES (" + ",".join(["?"] * 30) + ")",
            (d, "BTC", 95000.0, 0.000005, 0.0438, 0.000005, 1e9, 2e9, 0.5, 1.0, 0.01,
             5e6, 5e6, 10_000_000.0, 0.0, 50.0, 0.48, 0.50, -0.02, 0.01, 20, 0, 100.0, 2.0, 2.0, "USDT", 12.0, 0, "{}", "2026-12-01T00:00:00Z"),
        )
    # Latest day: high funding (45%/yr), thin depth (1M), Deribit backwardation (+0.08), steep put skew (-0.07), ETF shock (-600M), USDe depeg (45 bps), congestion
    con.execute(
        "INSERT INTO crypto_daily_snapshot VALUES (" + ",".join(["?"] * 30) + ")",
        ("2026-12-04", "BTC", 95000.0, 0.000051, 0.45, 0.00005, 1.4e9, 2e9, 0.7, 15.0, 0.15,
         5e5, 5e5, 1_000_000.0, 0.0, 65.0, 0.68, 0.60, 0.08, -0.07, 21, 0, -600.0, -22.0, 45.0, "USDE", 75.0, 1, "{}", "2026-12-04T22:00:00Z"),
    )
    con.commit()
    con.close()

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"events": {"FOMC": ["2026-12-09"], "CPI": [], "NFP": []}}), encoding="utf-8")

    ctx = coc.build_crypto_odds_context("BTC", asof=dt.date(2026, 12, 4), horizon_days=7, archive_db=cdb, calendar_path=str(cal))
    ids = {f["id"] for f in ctx["flags"]}
    assert {
        "crypto_macro_event", "crypto_crowding", "thin_book", "deribit_backwardation",
        "deribit_put_skew", "etf_flow_shock", "coinbase_basis", "stablecoin_depeg", "chain_congestion",
    }.issubset(ids)


def test_cross_asset_book_bad_week_and_stress_regime(tmp_path):
    odb = tmp_path / "ohlcv.db"
    dates = _equity_db(odb, tickers=("SPY", "QQQ"), n=700, end=dt.date(2026, 12, 4))
    rng = np.random.default_rng(99)
    btc_closes = 60_000.0 * np.exp(np.cumsum(rng.normal(0.0, 0.03, size=len(dates))))
    btc_df = pd.DataFrame({"date": dates, "close": btc_closes})

    res = sv.book_bad_week(
        {"SPY": 5000, "QQQ": 3000, "BTC": 2000},
        ohlcv_db=str(odb),
        crypto_frames={"BTC": btc_df},
        n_paths=4000,
    )
    assert res["cross_asset_crypto"] == ["BTC"]
    assert 0 < res["joint_bad_week_usd"] <= res["sum_of_own_usd"]
    assert res["stress_bad_week_usd"] is not None and res["stress_bad_week_usd"] > 0
    assert res["stress_text"] and "Stressed-regime" in res["stress_text"]
