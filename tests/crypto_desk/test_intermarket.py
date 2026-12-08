"""Offline unit and integration tests for intermarket equities & institutional spot-flow context."""
from __future__ import annotations

import dataclasses
import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import coin_call as cc
from src.crypto_desk import crowding_archive as ca
from src.crypto_desk import intermarket as im
from src.crypto_desk import odds_context as coc
from src.crypto_desk.payload import clean
from src.crypto_desk.profile import CryptoProfile
from src.crypto_desk.trade_lab import (
    BookPositionInput,
    build_evidence_compass,
    build_trade_plan,
    portfolio_equity_stress,
    simulate_trade_lab,
)
from tests.crypto_desk.test_scanners import _make_deep_book, _make_perp

DAY_MS = 86_400_000


def _trading_dates(end: dt.date, n: int) -> List[dt.date]:
    out: List[dt.date] = []
    cur = end
    while len(out) < n:
        if cur.weekday() < 5:
            out.append(cur)
        cur -= dt.timedelta(days=1)
    out.reverse()
    return out


def _correlated_series(
    end: dt.date,
    *,
    n: int = 75,
    eq_drift: float = 0.004,
    btc_beta: float = 2.0,
    noise: float = 0.002,
    seed: int = 17,
) -> tuple[List[Dict[str, Any]], pd.DataFrame]:
    """Generate aligned trading-day equity rows and daily BTC OHLC bars with known beta & correlation."""
    dates = _trading_dates(end, n)
    rng = np.random.default_rng(seed)
    eq_rets = rng.normal(eq_drift, 0.008, size=n)
    eq_px = 500.0 * np.exp(np.cumsum(eq_rets))
    eq_rows = [{"trade_date": d.isoformat(), "symbol": "QQQ", "close": float(p)} for d, p in zip(dates, eq_px)]

    btc_rets = btc_beta * eq_rets + rng.normal(0.0, noise, size=n)
    btc_px = 90_000.0 * np.exp(np.cumsum(btc_rets))
    btc_df = pd.DataFrame({
        "open_time_ms": [
            int(dt.datetime(d.year, d.month, d.day, tzinfo=dt.timezone.utc).timestamp() * 1000)
            for d in dates
        ],
        "open": btc_px,
        "high": btc_px * 1.02,
        "low": btc_px * 0.98,
        "close": btc_px,
        "volume": np.full(n, 1000.0),
    })
    return eq_rows, btc_df


# ── Archive parsers & storage ─────────────────────────────────────────────


def test_farside_and_equity_csv_parsers_handle_real_and_malformed_inputs() -> None:
    html = """
    <table>
      <tr><th>Date</th><th>IBIT</th><th>Total</th></tr>
      <tr><td>01 Dec 2026</td><td>120.0</td><td>210.5</td></tr>
      <tr><td>02 Dec 2026</td><td>-</td><td>-</td></tr>
      <tr><td>03 Dec 2026</td><td>0.0</td><td>0.0</td></tr>
      <tr><td>04 Dec 2026</td><td>(80.0)</td><td>(145.2)</td></tr>
      <tr><td>2026-12-07</td><td>310.0</td><td>420.0</td></tr>
    </table>
    """
    recent = ca.parse_farside_recent_totals(html, limit=10)
    assert recent == [
        ("2026-12-07", 420.0),
        ("2026-12-04", -145.2),
        ("2026-12-03", 0.0),
        ("2026-12-01", 210.5),
    ]
    assert ca.parse_farside_latest_total(html) == 420.0

    stooq = "Date,Open,High,Low,Close,Volume\n2026-12-04,510,515,509,514.25,1000\n2026-12-07,515,520,514,519.50,1200\n"
    assert ca.parse_stooq_daily_csv(stooq) == [("2026-12-07", 519.5), ("2026-12-04", 514.25)]
    assert ca.parse_stooq_daily_csv("<html>not csv</html>") == []

    vix = "DATE,OPEN,HIGH,LOW,CLOSE\n12/04/2026,14.5,15.0,14.0,14.25\n12/07/2026,15.0,16.2,14.8,15.80\n"
    assert ca.parse_cboe_vix_csv(vix) == [("2026-12-07", 15.8), ("2026-12-04", 14.25)]

    yahoo = {
        "chart": {
            "result": [{
                "timestamp": [
                    int(dt.datetime(2026, 12, 4, 21, 0, tzinfo=dt.timezone.utc).timestamp()),
                    int(dt.datetime(2026, 12, 7, 21, 0, tzinfo=dt.timezone.utc).timestamp()),
                ],
                "indicators": {"quote": [{"close": [595.0, 601.5]}]},
            }]
        }
    }
    assert ca.parse_yahoo_chart_closes(yahoo) == [("2026-12-07", 601.5), ("2026-12-04", 595.0)]


def test_archive_record_writes_etf_history_and_equities_with_yahoo_fallback(tmp_path: Path) -> None:
    cdb = str(tmp_path / "crowd.db")

    def fake_post(url: str, payload: Dict[str, Any]) -> Any:
        t = payload.get("type")
        if t == "metaAndAssetCtxs":
            return [
                {"universe": [{"name": "BTC"}]},
                [{"markPx": "95000", "oraclePx": "95000", "funding": "-0.00001", "openInterest": "10000", "dayNtlVlm": "2000000000"}],
            ]
        return {}

    def fake_get_text(url: str) -> str:
        if "farside.co.uk/btc" in url:
            return (
                "<table>"
                "<tr><td>03 Dec 2026</td><td>50</td><td>180.0</td></tr>"
                "<tr><td>04 Dec 2026</td><td>80</td><td>240.0</td></tr>"
                "<tr><td>08 Dec 2026</td><td>99</td><td>999.0</td></tr>"
                "</table>"
            )
        if "qqq.us" in url:
            return "Date,Open,High,Low,Close,Volume\n2026-12-04,510,515,509,514.25,1000\n2026-12-07,515,520,514,519.50,1200\n"
        if "spy.us" in url:
            return "No data"  # triggers Yahoo fallback for SPY
        if "VIX_History" in url:
            return "DATE,OPEN,HIGH,LOW,CLOSE\n12/04/2026,15,16,14,15.2\n12/07/2026,15,16,14,14.8\n"
        return ""

    def fake_get_json(url: str) -> Any:
        if "finance.yahoo.com" in url and "SPY" in url:
            return {
                "chart": {
                    "result": [{
                        "timestamp": [int(dt.datetime(2026, 12, 7, 21, 0, tzinfo=dt.timezone.utc).timestamp())],
                        "indicators": {"quote": [{"close": [602.0]}]},
                    }]
                }
            }
        return {}

    res = ca.record(
        "2026-12-07",
        db_path=cdb,
        coins=("BTC",),
        get_json=fake_get_json,
        post_json=fake_post,
        get_text=fake_get_text,
    )
    assert res["coins_written"] == 1
    assert res["etf_rows_written"] == 2  # 2026-12-08 strictly excluded (> snap_date)
    assert res["equity_rows_written"] == 5

    etf = ca.load_etf_flow_history("BTC", db_path=cdb)
    assert [r["flow_date"] for r in etf] == ["2026-12-04", "2026-12-03"]
    assert ca.load_equity_macro_history("QQQ", db_path=cdb)[0]["close"] == 519.5
    assert ca.load_equity_macro_history("SPY", db_path=cdb)[0]["close"] == 602.0
    assert ca.load_equity_macro_history("VIX", db_path=cdb)[0]["close"] == 14.8


# ── Equities macro & spot-flow classification ─────────────────────────────


def test_equities_risk_on_conflicts_with_short_and_risk_off_conflicts_with_long() -> None:
    asof = dt.date(2026, 12, 7)
    qqq_up, btc_up = _correlated_series(asof, eq_drift=0.004, btc_beta=2.2, noise=0.003)
    vix_calm = [{"trade_date": r["trade_date"], "symbol": "VIX", "close": 14.5} for r in qqq_up]

    eq_on = im.compute_equity_context(btc_up, asof_date=asof, qqq_rows=qqq_up, vix_rows=vix_calm)
    assert eq_on["available"] is True
    assert eq_on["regime"] == "risk_on" and eq_on["lean"] == "long"
    assert eq_on["stressed"] is False
    assert eq_on["btc_qqq_corr_30d"] is not None and eq_on["btc_qqq_corr_30d"] > 0.70
    assert eq_on["btc_qqq_beta_30d"] is not None and eq_on["btc_qqq_beta_30d"] > 1.5

    chk_short = im.check_equity_conflict("short", eq_on)
    chk_long = im.check_equity_conflict("long", eq_on)
    assert chk_short is not None and chk_short["status"] == "conflict" and chk_short["severity"] == "warning"
    assert chk_long is not None and chk_long["status"] == "aligned" and chk_long["severity"] == "info"

    # Risk-off & VIX spike -> conflicts with long, stresses crypto
    qqq_dn, btc_dn = _correlated_series(asof, eq_drift=-0.005, btc_beta=2.0, noise=0.003)
    vix_spike = [
        {"trade_date": r["trade_date"], "symbol": "VIX", "close": 18.0 if i < len(qqq_dn) - 1 else 28.5}
        for i, r in enumerate(qqq_dn)
    ]
    eq_off = im.compute_equity_context(btc_dn, asof_date=asof, qqq_rows=qqq_dn, vix_rows=vix_spike)
    assert eq_off["regime"] == "risk_off" and eq_off["stressed"] is True and eq_off["vix_stress"] is True
    chk_long_off = im.check_equity_conflict("long", eq_off)
    assert chk_long_off is not None and chk_long_off["status"] == "conflict"

    # Stale equities archive (> 5 calendar days old) must return unavailable
    stale = im.compute_equity_context(btc_up, asof_date=asof + dt.timedelta(days=10), qqq_rows=qqq_up, vix_rows=vix_calm)
    assert stale["available"] is False and stale["stale"] is True and stale["lean"] == "unavailable"


def test_spot_flow_detects_absorption_distribution_and_contradiction() -> None:
    etf_in = [
        {"flow_date": "2026-12-07", "net_flow_usd_m": 180.0},
        {"flow_date": "2026-12-04", "net_flow_usd_m": 140.0},
        {"flow_date": "2026-12-03", "net_flow_usd_m": 90.0},
    ]
    snaps_absorb = [
        {"snap_date": f"2026-12-0{7 - i}", "coinbase_premium_bps": 12.0, "hl_funding_ann": -0.08, "hl_mark_oracle_bps": -5.0}
        for i in range(5)
    ]
    absorb = im.compute_spot_flow_context("BTC", snap_history=snaps_absorb, etf_rows=etf_in)
    assert absorb["available"] is True
    assert absorb["regime"] == "spot_absorbing" and absorb["lean"] == "long"
    assert absorb["etf_5d_sum_usd_m"] == pytest.approx(410.0) and absorb["etf_streak"] == 3
    chk_s = im.check_spot_flow_alignment("short", absorb)
    assert chk_s is not None and chk_s["status"] == "conflict"

    etf_out = [
        {"flow_date": "2026-12-07", "net_flow_usd_m": -200.0},
        {"flow_date": "2026-12-04", "net_flow_usd_m": -150.0},
    ]
    snaps_dist = [
        {"snap_date": f"2026-12-0{7 - i}", "coinbase_premium_bps": -11.0, "hl_funding_ann": 0.25, "hl_mark_oracle_bps": 5.0}
        for i in range(5)
    ]
    dist = im.compute_spot_flow_context("BTC", snap_history=snaps_dist, etf_rows=etf_out)
    assert dist["regime"] == "spot_distributing" and dist["lean"] == "short"
    chk_l = im.check_spot_flow_alignment("long", dist)
    assert chk_l is not None and chk_l["status"] == "conflict"

    # Contradictory ETF inflow vs Coinbase heavy discount -> neutral/mixed
    snaps_conflict = [{"snap_date": "2026-12-07", "coinbase_premium_bps": -15.0, "hl_funding_ann": 0.05}]
    mixed = im.compute_spot_flow_context("BTC", snap_history=snaps_conflict, etf_rows=etf_in)
    assert mixed["regime"] == "mixed" and mixed["lean"] == "neutral"


# ── Integration: Coin Call, Odds Context, Trade Lab & Decision Hub safety ─


def test_coin_call_adds_conflict_context_without_changing_lean_or_size() -> None:
    asof = dt.date(2026, 12, 7)
    now_ms = int(dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    today_ms = now_ms - now_ms % DAY_MS
    n = 150
    px = np.exp(np.cumsum(np.full(n, -0.005)))
    px = px / px[-1] * 85_000.0
    daily = pd.DataFrame({
        "open_time_ms": [today_ms - (n - i) * DAY_MS for i in range(n)],
        "open": px, "high": px * 1.02, "low": px * 0.98, "close": px,
    })
    asset = _make_perp("BTC", 85_000.0)

    base = cc.build_call("BTC", daily, asset, now_ms=now_ms, surface=None, held=[], bankroll_usd=10_000.0)
    qqq_up, btc_corr_df = _correlated_series(asof, eq_drift=0.004, btc_beta=2.0)
    eq_on = im.compute_equity_context(btc_corr_df, asof_date=asof, qqq_rows=qqq_up)
    flow_abs = im.compute_spot_flow_context(
        "BTC",
        snap_history=[{"snap_date": "2026-12-07", "coinbase_premium_bps": 14.0, "hl_funding_ann": -0.05}],
        etf_rows=[{"flow_date": "2026-12-07", "net_flow_usd_m": 200.0}, {"flow_date": "2026-12-04", "net_flow_usd_m": 150.0}],
    )
    inter = {
        "asof": asof.isoformat(),
        "coin": "BTC",
        "equities": eq_on,
        "spot_flow": flow_abs,
        "wick_warnings": [{"id": "thin_book", "severity": "warning", "text": "thin book"}],
    }
    enriched = cc.build_call(
        "BTC", daily, asset, now_ms=now_ms, surface=None, held=[], bankroll_usd=10_000.0, intermarket=inter
    )

    # Core registered call & sizing MUST remain 100% identical
    assert enriched.side == base.side == "short"
    assert enriched.risk_pct == base.risk_pct == 0.5
    assert enriched.risk_usd == base.risk_usd
    assert enriched.stop_px == base.stop_px
    assert enriched.flip_px == base.flip_px
    assert any("Equities conflict" in r for r in enriched.reasons_against)
    assert any("Spot flow conflict" in r for r in enriched.reasons_against)
    assert any("stop-wick risk" in r for r in enriched.reasons_against)


def test_odds_context_and_trade_lab_surface_intermarket_and_keep_finder_untouched(tmp_path: Path) -> None:
    asof = dt.date(2026, 12, 7)
    now_ms = int(dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.timezone.utc).timestamp() * 1000)
    cdb = ca.ensure_db(str(tmp_path / "crowd.db"))
    qqq_up, btc_df = _correlated_series(asof, eq_drift=0.004, btc_beta=2.0, noise=0.002)

    con = sqlite3.connect(cdb)
    con.executemany(
        "INSERT INTO equity_macro_daily VALUES (?,?,?,?)",
        [(r["trade_date"], "QQQ", r["close"], "2026-12-07T00:00:00Z") for r in qqq_up]
        + [(r["trade_date"], "VIX", 15.0, "2026-12-07T00:00:00Z") for r in qqq_up],
    )
    con.executemany(
        "INSERT INTO etf_daily_flow VALUES (?,?,?,?)",
        [("2026-12-07", "BTC", 220.0, "2026-12-07T00:00:00Z"), ("2026-12-04", "BTC", 180.0, "2026-12-07T00:00:00Z")],
    )
    con.execute(
        "INSERT INTO crypto_daily_snapshot VALUES (" + ",".join(["?"] * 30) + ")",
        ("2026-12-07", "BTC", 95_000.0, -0.00001, -0.0876, -0.00001, 1e9, 2e9, 0.5, -5.0, -0.02,
         5e6, 5e6, 10_000_000.0, 0.0, 50.0, 0.56, 0.50, 0.06, -0.02, 18, 0, 220.0, 12.0, 2.0, "USDT", 12.0, 0, "{}", "2026-12-07T00:00:00Z"),
    )
    con.commit()
    con.close()

    cal = tmp_path / "cal.json"
    cal.write_text(json.dumps({"events": {"FOMC": [], "CPI": [], "NFP": []}}), encoding="utf-8")
    ctx = coc.build_crypto_odds_context(
        "BTC", asof=asof, horizon_days=7, archive_db=cdb, calendar_path=str(cal), side="short", btc_daily=btc_df, asof_ms=now_ms
    )
    ids = {f["id"] for f in ctx["flags"]}
    assert {"equities_conflict", "spot_perp_flow", "deribit_backwardation"}.issubset(ids)

    # Decision Hub path (intermarket=None) MUST keep exact 6 pillars unchanged
    mark = float(btc_df["close"].iloc[-1])
    asset = _make_perp("BTC", mark, max_leverage=40)
    comp_6 = build_evidence_compass(
        asset, daily=btc_df, asof_ms=now_ms, btc_gate=None, btc_corr=1.0, micro=None,
        deribit_info={"available": False}, rv20=None, divergence=None,
    )
    assert len(comp_6["pillars"]) == 6

    # Trade Lab path (with intermarket) includes 8 pillars, call_checks & equity shock stress
    inter = ctx["intermarket"]
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    sim = simulate_trade_lab(
        asset=asset, profile=profile, side="short", compare_both=True,
        stop_pct=0.05, target_r=2.0, hold_hours=72.0,
        daily=btc_df, btc_daily=btc_df, asof_ms=now_ms, book=_make_deep_book("BTC", mark),
        intermarket=inter,
    )
    assert len(sim["compass"]["pillars"]) == 8
    by_id = {p["id"]: p for p in sim["compass"]["pillars"]}
    assert by_id["equities_macro"]["lean"] == "long"
    assert by_id["spot_inst_flow"]["lean"] == "long"
    assert any(c["id"] == "equities_macro" and c["status"] == "conflict" for c in sim["call_checks"])
    assert any(c["id"] == "spot_inst_flow" and c["status"] == "conflict" for c in sim["call_checks"])
    assert any(c["id"] == "deribit_backwardation" for c in sim["call_checks"])

    eq_st = sim["portfolio_equity_stress"]
    assert eq_st["available"] is True and eq_st["benchmark"] == "QQQ"
    # QQQ +5% * BTC beta (~2.0) => ~+10% BTC rally -> triggers the BTC short's 5% stop!
    shock_p5 = next(s for s in eq_st["shocks"] if s["equity_shock_pct"] == 0.05)
    assert any(ev["coin"] == "BTC" and ev["event"] == "stop" for ev in shock_p5["events"])
    assert json.dumps(clean(sim), allow_nan=False)


def test_portfolio_equity_stress_marks_nonpositive_beta_unavailable() -> None:
    asset = _make_perp("BTC", 90_000.0, max_leverage=40)
    profile = CryptoProfile(bankroll_usd=10_000.0, risk_per_trade_pct=1.0)
    plan = build_trade_plan(asset, profile, side="short", stop_pct=0.05, target_r=2.0, hold_hours=72.0)
    res = portfolio_equity_stress(
        plan,
        existing=[BookPositionInput(coin="ETH", side="short", source="paper", qty=1.0, mark_px=3000.0, margin_usd=600.0, stop_px=3200.0, liq_px=3800.0)],
        betas={"ETH": 1.2},
        equity_usd=10_000.0,
        btc_equity_beta=-0.1,
    )
    assert res["available"] is False and res["shocks"] == []


def test_live_desk_wires_local_crowding_db_into_call_and_trade_lab(tmp_path: Path) -> None:
    from src.crypto_desk.live import CryptoDesk, DeskFeeds
    from tests.crypto_desk.test_live import FakeClient

    asof = dt.date(2026, 12, 7)
    now_s = dt.datetime(2026, 12, 7, 12, 0, tzinfo=dt.timezone.utc).timestamp()
    now_ms = int(now_s * 1000)
    today_ms = now_ms - now_ms % DAY_MS

    # Downtrending BTC daily bars (>100 bars) so Coin Call leans short
    n = 140
    px = np.exp(np.cumsum(np.full(n, -0.004)))
    px = px / px[-1] * 90_000.0
    btc_daily = pd.DataFrame({
        "open_time_ms": [today_ms - (n - i) * DAY_MS for i in range(n)],
        "open": px, "high": px * 1.02, "low": px * 0.98, "close": px, "volume": np.full(n, 1000.0),
    })

    # Correlated risk-on equities + spot-absorbing ETF inflows in local crowding DB
    qqq_up, _ = _correlated_series(asof, eq_drift=0.004, btc_beta=2.0)
    cdb = ca.ensure_db(str(tmp_path / "crowd.db"))
    con = sqlite3.connect(cdb)
    con.executemany(
        "INSERT INTO equity_macro_daily VALUES (?,?,?,?)",
        [(r["trade_date"], "QQQ", r["close"], "2026-12-07T00:00:00Z") for r in qqq_up]
        + [(r["trade_date"], "VIX", 14.5, "2026-12-07T00:00:00Z") for r in qqq_up],
    )
    con.executemany(
        "INSERT INTO etf_daily_flow VALUES (?,?,?,?)",
        [("2026-12-07", "BTC", 250.0, "2026-12-07T00:00:00Z"), ("2026-12-04", "BTC", 200.0, "2026-12-07T00:00:00Z")],
    )
    con.execute(
        "INSERT INTO crypto_daily_snapshot VALUES (" + ",".join(["?"] * 30) + ")",
        ("2026-12-07", "BTC", 90_000.0, -0.00001, -0.0876, -0.00001, 1e9, 2e9, 0.5, -4.0, -0.02,
         5e6, 5e6, 10_000_000.0, 0.0, 50.0, 0.48, 0.50, -0.02, 0.0, 18, 0, 250.0, 12.0, 2.0, "USDT", 12.0, 0, "{}", "2026-12-07T00:00:00Z"),
    )
    con.commit()
    con.close()

    client = FakeClient()
    client.candles["BTC"] = btc_daily
    client.assets["BTC"] = dataclasses.replace(_make_perp("BTC", 90_000.0, max_leverage=40), funding_hourly=-0.00001, sz_decimals=5)
    feeds = DeskFeeds(
        client=client,  # type: ignore[arg-type]
        macro=lambda: [],
        crypto_contracts=lambda: [],
        deribit_chain=lambda c: pd.DataFrame(),
        oi_history=lambda c: {},
        kraken=lambda: {},
        context=lambda: {},
        usdc_chain=lambda c: pd.DataFrame(),
    )
    desk = CryptoDesk(
        feeds=feeds,
        market_db=str(tmp_path / "m.db"),
        paper_db=str(tmp_path / "p.db"),
        profile_path=str(tmp_path / "profile.json"),
        clock=lambda: now_s,
        record_shadow=False,
        evidence_path=None,
        crowding_db=cdb,
    )

    call = desk.coin_call("BTC")
    assert call.side == "short" and call.risk_pct == 0.5
    assert any("Equities conflict" in r for r in call.reasons_against)
    assert any("Spot flow conflict" in r for r in call.reasons_against)

    sim = desk.simulate_trade("BTC", side="short", stop_pct=0.05, hold_hours=72.0)
    assert len(sim["compass"]["pillars"]) == 8
    assert any(c["id"] == "equities_macro" and c["status"] == "conflict" for c in sim["call_checks"])
    assert any(c["id"] == "spot_inst_flow" and c["status"] == "conflict" for c in sim["call_checks"])

