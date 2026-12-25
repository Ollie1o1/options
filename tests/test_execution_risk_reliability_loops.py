"""Offline unit & regression tests for Milestones 1-3 (Execution, Risk-Sizing & Reliability Loops)."""
from __future__ import annotations

import datetime as dt
import json
import math
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner


def _make_ohlcv_db(path: Path, tickers: Dict[str, List[tuple[str, float]]]) -> str:
    con = sqlite3.connect(path)
    try:
        con.execute(
            "CREATE TABLE IF NOT EXISTS ohlcv ("
            "ticker TEXT, date TEXT, close REAL, high REAL, low REAL, volume REAL, "
            "PRIMARY KEY (ticker, date))"
        )
        rows = []
        for tk, series in tickers.items():
            for d, c in series:
                rows.append((tk, d, float(c), float(c) * 1.01, float(c) * 0.99, 1_000_000.0))
        con.executemany("INSERT OR REPLACE INTO ohlcv VALUES (?,?,?,?,?,?)", rows)
        con.commit()
    finally:
        con.close()
    return str(path)


def _synth_series(n: int = 560, start_px: float = 100.0, daily_vol: float = 0.012, seed: int = 11) -> List[tuple[str, float]]:
    rng = np.random.default_rng(seed)
    d = dt.date(2024, 1, 2)
    out: List[tuple[str, float]] = []
    px = start_px
    while len(out) < n:
        if d.weekday() < 5:
            if out:
                px = px * math.exp(float(rng.normal(0.0002, daily_vol)))
            out.append((d.isoformat(), round(px, 4)))
        d += dt.timedelta(days=1)
    return out


# ── Milestone 1: Nightly Pipeline, Capture Health & Exit-Alert Heartbeat ──


def test_reap_stale_runs_transitions_abandoned_research_and_archive_runs(tmp_path: Path) -> None:
    from src.chain_archive import ensure_db, reap_stale_runs

    db = str(tmp_path / "chain.db")
    ensure_db(db)
    now = dt.datetime(2026, 12, 5, 1, 30, tzinfo=dt.timezone.utc)  # 20:30 ET on 2026-12-04
    with closing(sqlite3.connect(db)) as con, con:
        # Stale from prior session
        con.execute(
            "INSERT INTO research_runs (session, started_at, status) VALUES (?,?,?)",
            ("2026-12-02", "2026-12-03T02:15:00+00:00", "running"),
        )
        # Fresh in-progress row (< 60m old, same session) — must NOT be reaped
        con.execute(
            "INSERT INTO research_runs (session, started_at, status) VALUES (?,?,?)",
            ("2026-12-04", "2026-12-05T01:15:00+00:00", "running"),
        )
        # Stale archive run (> 60m old on same session)
        con.execute(
            "INSERT INTO archive_runs (session, started_at, status) VALUES (?,?,?)",
            ("2026-12-04", "2026-12-04T23:15:00+00:00", "running"),
        )
        # Already completed run — untouched
        con.execute(
            "INSERT INTO archive_runs (session, started_at, finished_at, status) VALUES (?,?,?,?)",
            ("2026-12-03", "2026-12-03T23:15:00+00:00", "2026-12-03T23:20:00+00:00", "complete"),
        )

    counts = reap_stale_runs(db, now=now, max_age_minutes=60)
    assert counts == {"research_runs": 1, "archive_runs": 1}

    with closing(sqlite3.connect(db)) as con:
        r_rows = con.execute("SELECT session, status, finished_at, detail FROM research_runs ORDER BY id").fetchall()
        a_rows = con.execute("SELECT session, status, finished_at, detail FROM archive_runs ORDER BY id").fetchall()
    assert r_rows[0][1] == "interrupted" and r_rows[0][2] is not None and "reaped" in str(r_rows[0][3])
    assert r_rows[1][1] == "running" and r_rows[1][2] is None
    assert a_rows[0][1] == "interrupted" and a_rows[0][2] is not None
    assert a_rows[1][1] == "complete"


def test_capture_health_flags_stale_running_and_interrupted_and_excludes_delisted(tmp_path: Path) -> None:
    from src.capture_health import capture_health
    from src.chain_archive import ensure_db

    chain_db = str(tmp_path / "chain.db")
    eq_db = str(tmp_path / "eq.db")
    ensure_db(chain_db)
    mon, tue, wed = "2026-11-30", "2026-12-01", "2026-12-02"
    with closing(sqlite3.connect(chain_db)) as con, con:
        for d in (mon, tue, wed):
            con.execute(
                "INSERT INTO chain_snapshots (symbol,snap_date,contract,type,strike,expiration,bid,ask,spot,source) "
                "VALUES ('SPY',?,'SPY270115C00500000','call',500,'2027-01-15',5,5.1,500,'fx')",
                (d,),
            )
            con.execute(
                "INSERT INTO archive_runs (session,started_at,finished_at,status,requested,covered) "
                "VALUES (?,?,?,?,1,1)",
                (d, f"{d}T23:15:00+00:00", f"{d}T23:20:00+00:00", "complete"),
            )
        # Monday clean, Tuesday stuck in 'running', Wednesday reaped as 'interrupted'
        con.execute(
            "INSERT INTO research_runs (session,started_at,finished_at,status,price_failures) VALUES (?,?,?,?,0)",
            (mon, f"{mon}T01:15:00+00:00", f"{mon}T01:20:00+00:00", "recorded"),
        )
        con.execute(
            "INSERT INTO research_runs (session,started_at,status) VALUES (?,?,?)",
            (tue, f"{tue}T01:15:00+00:00", "running"),
        )
        con.execute(
            "INSERT INTO research_runs (session,started_at,finished_at,status,detail) VALUES (?,?,?,?,?)",
            (wed, f"{wed}T01:15:00+00:00", f"{wed}T02:30:00+00:00", "interrupted", "reaped stale running job"),
        )
    # Equity DB includes delisted AES/VAL only on Monday — must NOT trigger missing_stock_prices on Tue/Wed!
    _make_ohlcv_db(
        Path(eq_db),
        {
            "SPY": [(mon, 500.0), (tue, 501.0), (wed, 502.0)],
            "QQQ": [(mon, 400.0), (tue, 401.0), (wed, 402.0)],
            "AES": [(mon, 15.0)],
            "VAL": [(mon, 45.0)],
        },
    )

    now = dt.datetime(2026, 12, 3, 10, 0)  # ET Thursday morning — all 3 windows closed
    rep = capture_health(now=now, days=3, chain_db=chain_db, equity_db=eq_db, study_db=str(tmp_path / "none.db"))
    by_day = {r["session"]: r for r in rep["sessions"]}
    assert rep["expected_equity_symbols"] == 2
    assert by_day[mon]["state"] == "verified"
    assert by_day[tue]["research_job"] == "stale_running"
    assert "provider_failure" in by_day[tue]["issues"]
    assert "missing_stock_prices" not in by_day[tue]["issues"]
    assert by_day[wed]["research_job"] == "interrupted"
    assert "provider_failure" in by_day[wed]["issues"]
    assert "missing_stock_prices" not in by_day[wed]["issues"]


def test_refresh_delisted_terminal_bars_and_stub_rejection_and_collection_exclusion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.breakout.data import load_series, upsert_ohlcv
    from src.breakout.refresh import refresh_universe
    from src.discovery_research import collection

    db = str(tmp_path / "eq.db")
    now = dt.datetime(2026, 12, 4, 23, 30, tzinfo=dt.timezone.utc)
    hist_days = [
        "2026-11-16", "2026-11-17", "2026-11-18", "2026-11-19", "2026-11-20",
        "2026-11-23", "2026-11-24", "2026-11-25", "2026-11-27",
    ]
    def _mk_rows(days: List[str], px: float = 20.0) -> List[dict]:
        return [
            {"date": d, "close": px, "high": px * 1.01, "low": px * 0.99, "volume": 1000.0,
             "source_close": px, "dividend": 0.0, "split": 0.0}
            for d in days
        ]

    # 1. Seed AES with full prior history, then simulate Yahoo returning only 1 terminal bar (2026-12-04)
    upsert_ohlcv(db, "AES", _mk_rows(hist_days))
    res_aes = refresh_universe(
        db, ["AES"], through="2026-12-04", now=now, pause=0,
        fetcher=lambda tk, start: _mk_rows(["2026-12-04"]),
    )
    assert res_aes["symbols"]["AES"]["status"] == "failed"
    err_aes = str(res_aes["symbols"]["AES"]["error"] or "")
    assert "omitted" in err_aes and "delisted" in err_aes
    # Historical rows strictly preserved (survivorship hygiene)
    assert len(load_series(db, "AES").dates) == len(hist_days)

    # 2. Initial full fetch returning <=2 bars >14d stale (ROKU/KVUE/EA pattern) is refused
    res_stub = refresh_universe(
        db, ["ROKU"], through="2026-12-04", now=now, pause=0,
        fetcher=lambda tk, start: _mk_rows(["2026-10-05"]),
    )
    assert res_stub["symbols"]["ROKU"]["status"] == "failed"
    assert "stub" in str(res_stub["symbols"]["ROKU"]["error"] or "")
    assert load_series(db, "ROKU") is None

    # 3. Pre-existing 1-row stale stub + known delisted AES are excluded by collection.collect()
    upsert_ohlcv(db, "OLDSTUB", _mk_rows(["2026-08-04"]))
    upsert_ohlcv(db, "SPY", _mk_rows(["2026-12-03", "2026-12-04"], px=600.0))
    cfg = tmp_path / "disc.json"
    cfg.write_text(json.dumps({"universe": ["SPY"], "evaluation": {"start": "2026-12-03"}}), encoding="utf-8")

    seen_syms: List[str] = []
    def _fake_refresh(prices_path: str, syms: List[str], now: Any = None) -> dict:
        seen_syms.extend(syms)
        return {"through": "2026-12-04", "symbols": {s: {"status": "updated", "inserted": 0, "revised": 0} for s in syms},
                "complete": True, "inserted": 0, "revised": 0}

    monkeypatch.setattr(collection, "refresh_universe", _fake_refresh)
    out = collection.collect(
        config_path=str(cfg),
        prices_path=db,
        news_path=str(tmp_path / "none_news.db"),
        analysts_path=str(tmp_path / "none_est.db"),
        output_dir=str(tmp_path / "out"),
        now=now,
    )
    assert seen_syms == ["SPY"]
    assert "AES" in out["excluded_inactive"] and "OLDSTUB" in out["excluded_inactive"]


def test_scheduled_run_writes_heartbeat_and_deadman_switch_alerts(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src import scheduled_run
    from src.chain_archive import ensure_db
    from src.notifications import append_alert_log, evaluate_deadman_switch

    log_dir = tmp_path / "logs"
    monkeypatch.setattr(scheduled_run, "JOBS", frozenset({"dummy.ok", "dummy.fail"}))

    def _fake_run_module(mod: str, **_kw: Any) -> None:
        if mod == "dummy.fail":
            raise SystemExit(1)

    monkeypatch.setattr(scheduled_run.runpy, "run_module", _fake_run_module)
    assert scheduled_run.main(["dummy.ok"], log_dir=str(log_dir)) == 0
    assert scheduled_run.main(["dummy.fail"], log_dir=str(log_dir)) == 1
    hb = scheduled_run.load_heartbeat(str(log_dir))
    assert hb["ok"]["exit_code"] == 0 and hb["ok"]["status"] == "ok"
    assert hb["fail"]["exit_code"] == 1 and hb["fail"]["status"] == "failed"

    # Build a chain DB with a stale running job + one stale cache file
    chain_db = str(tmp_path / "chain.db")
    ensure_db(chain_db)
    with closing(sqlite3.connect(chain_db)) as con, con:
        con.execute(
            "INSERT INTO research_runs (session,started_at,status) VALUES (?,?,?)",
            ("2026-12-03", "2026-12-04T01:15:00+00:00", "running"),
        )
    stale_cache = tmp_path / "macro_plumbing.json"
    stale_cache.write_text("{}", encoding="utf-8")
    old_ts = dt.datetime(2026, 11, 20, tzinfo=dt.timezone.utc).timestamp()
    os.utime(stale_cache, (old_ts, old_ts))

    evs = evaluate_deadman_switch(
        now=dt.datetime(2026, 12, 4, 23, 30, tzinfo=dt.timezone.utc),
        chain_db=chain_db,
        equity_db=str(tmp_path / "none.db"),
        log_dir=str(log_dir),
        cache_paths=[("macro_plumbing", str(stale_cache)), ("missing_cache", str(tmp_path / "missing.json"))],
        max_cache_age_days=4,
    )
    titles = [e.title for e in evs]
    assert any("Capture Job Failed" in t for t in titles)
    assert any("Non-Zero Exit" in t for t in titles)
    assert any("Caches Stale" in t for t in titles)

    # Local alert log audit trail
    alog = tmp_path / "alerts.log"
    append_alert_log(evs, mode="check", discord_sent=False, desktop_sent=False, log_path=str(alog))
    lines = [json.loads(ln) for ln in alog.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 1 and lines[0]["event_count"] == len(evs)


def test_vol_regime_reads_macro_plumbing_vix_curve_and_vix_cache_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from src.odds import service as odds_svc
    from src.topdown import macro as td_macro

    plumb = tmp_path / "macro_plumbing.json"
    plumb.write_text(
        json.dumps({
            "updated_at": "2026-12-04T22:00:00Z",
            "vix_curve": {"vix9d": 15.2, "vix": 16.4, "vix3m": 18.8, "vix6m": 20.1},
        }),
        encoding="utf-8",
    )
    monkeypatch.setattr(td_macro, "repo_path", lambda p: str(plumb) if "macro_plumbing.json" in str(p) else str(tmp_path / "empty_dir" / p))
    vol = td_macro.vol_regime(today=dt.date(2026, 12, 5))
    assert vol["vix"] == 16.4
    assert vol["vix3m"] == 18.8
    assert vol["term"] == "CONTANGO"
    assert vol["stale"] is False

    # refresh_vix_cache offline fallback to macro_plumbing.json
    monkeypatch.setenv(odds_svc.OFFLINE_ENV, "1")
    vix_out = tmp_path / "vix_latest.json"
    got = odds_svc.refresh_vix_cache(cache_path=str(vix_out), plumbing_path=str(plumb), vol_db=str(tmp_path / "none.db"),
                                       rates_path=str(tmp_path / "none.json"))
    assert got == ("2026-12-04", 16.4)
    assert json.loads(vix_out.read_text(encoding="utf-8"))["source"] == "macro_plumbing"


def test_notifications_detects_journal_exits_sleeve_guard_state_only_and_deadman() -> None:
    from src.notifications import AlertEvent, detect_action_events, summarize_for_macos
    from src.radar.schema import RadarSnapshot

    snap = RadarSnapshot("2026-12-04", "NEUTRAL", 600.0, 0.2, "CONTANGO", 16.0, 14.0, 0.1, "CPI")
    book = {
        "exit_alerts": [],
        "paper_options": [
            {"entry_id": 7, "ticker": "SPY", "strategy_name": "Bull Put", "expiration": "2026-12-20", "dte": 15},
        ],
    }
    journal_alerts = [
        {"entry_id": 4, "symbol": "NVDA", "code": "STOP_HIT", "severity": "CRITICAL", "label": "STOP HIT", "detail": "NVDA broke stop $125"},
    ]
    sg = {"state": "PAUSE", "as_of": "2026-12-04", "sessions": 12, "rules": "docs/CORE_SLEEVE_STOP_RULES.md"}
    dm = [AlertEvent("deadman:test", "WARN", "DEADMAN", "Nightly Capture Job Failed", "2026-12-04 research=stale_running")]

    evs = detect_action_events(
        snap, book, {"pipes": {}}, cloud_mode=False,
        journal_alerts=journal_alerts, sleeve_guard=sg, prev_sleeve_guard_state="OK", deadman_events=dm,
    )
    cats = {e.category for e in evs}
    assert {"EXIT_ALERT", "SLEEVE_GUARD", "DEADMAN"}.issubset(cats)
    sg_ev = next(e for e in evs if e.category == "SLEEVE_GUARD")
    assert sg_ev.severity == "CRITICAL" and "OK -> PAUSE" in sg_ev.title
    # Locked-study rule: sleeve_guard alert must NEVER print returns or drawdown percentages!
    assert "%" not in sg_ev.body

    # In cloud mode, local dead-man alerts are suppressed
    evs_cloud = detect_action_events(snap, {}, {"pipes": {}}, cloud_mode=True, deadman_events=dm)
    assert not any(e.category == "DEADMAN" for e in evs_cloud)
    mac = summarize_for_macos(evs)
    assert mac is not None and mac[2] is True


# ── Milestone 2: Calibrated Odds as Active Pre-Trade Sizing & Friction Brakes ──


def test_marginal_book_bad_week_cross_asset_equity_plus_crypto_before_vs_after(tmp_path: Path) -> None:
    from src.odds.service import marginal_book_bad_week

    spy = _synth_series(560, 500.0, 0.010, seed=1)
    qqq = _synth_series(560, 420.0, 0.013, seed=2)
    btc = _synth_series(560, 80_000.0, 0.032, seed=3)
    eq_db = _make_ohlcv_db(tmp_path / "eq.db", {"SPY": spy, "QQQ": qqq})
    btc_df = pd.DataFrame(btc, columns=["date", "close"])

    # Adding long BTC to an existing equity book increases whole-book 1-in-20 bad week
    add_long = marginal_book_bad_week(
        {"SPY": 5000.0, "QQQ": 3000.0},
        candidate_ticker="BTC",
        candidate_usd=2000.0,
        direction="bull",
        ohlcv_db=eq_db,
        crypto_frames={"BTC": btc_df},
        n_paths=5_000,
    )
    assert add_long["available"] is True
    assert "BTC" in add_long["cross_asset_crypto"]
    assert add_long["before_bad_week_usd"] > 0
    assert add_long["after_bad_week_usd"] > add_long["before_bad_week_usd"]
    assert add_long["marginal_bad_week_usd"] > 0
    assert add_long["after_stress_usd"] is not None

    # Adding a short SPY hedge against long SPY reduces whole-book 1-in-20 bad week
    hedge = marginal_book_bad_week(
        {"SPY": 5000.0, "QQQ": 3000.0},
        candidate_ticker="SPY",
        candidate_usd=3000.0,
        direction="bear",
        ohlcv_db=eq_db,
        n_paths=5_000,
    )
    assert hedge["available"] is True
    assert hedge["hedging"] is True
    assert hedge["marginal_bad_week_usd"] < 0


def test_prebuy_gate_odds_brakes_noise_stop_crypto_liq_and_cheap_vol_short() -> None:
    from src.decision_hub.gate import evaluate_prebuy_gate

    v_shares = {
        "id": "shares", "name": "Long shares", "available": True, "tfsa_blocked": False,
        "cost_drag_pct": 2.0, "cost_usd": 3.0, "right_1sd_usd": 200.0, "max_loss_usd": 100.0, "shares_qty": 10.0,
    }
    # (a) Stop inside weekly noise (p_stop_touched >= 40%)
    g_noise = evaluate_prebuy_gate(
        asset_class="equity", symbol="NVDA", direction="bull", spot_px=130.0, stop_px=126.0, target_px=145.0,
        horizon_days=14.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_shares, all_vehicles=[v_shares],
        spread_or_slip_bps=4.0, execution_window_note="Optimal",
        history_odds={"available": True, "noise_stop": {"long": 0.065}, "trade": {"p_stop_touched": 0.58}},
    )
    assert g_noise["total_checks"] == 4
    assert any(b["code"] == "STOP_IN_NOISE" for b in g_noise["odds_brakes"])
    rb_chk = next(c for c in g_noise["checks"] if c["id"] == "risk_budget")
    assert rb_chk["status"] == "amber"

    # (b) Crypto leverage p_liq > 5% and liq_before_stop
    v_perp = {
        "id": "hl_perp", "name": "BTC 10x Perp", "available": True, "tfsa_blocked": False,
        "cost_drag_pct": 5.0, "cost_usd": 10.0, "right_1sd_usd": 300.0, "max_loss_usd": 100.0,
        "leverage": 10.0, "notional_usd": 2000.0, "margin_usd": 200.0,
    }
    v_spot = {
        "id": "spot_1x", "name": "BTC 1x Spot", "available": True, "tfsa_blocked": False,
        "cost_drag_pct": 4.0, "cost_usd": 8.0, "right_1sd_usd": 300.0, "max_loss_usd": 100.0,
    }
    g_liq = evaluate_prebuy_gate(
        asset_class="crypto", symbol="BTC", direction="bull", spot_px=90_000.0, stop_px=81_000.0, target_px=105_000.0,
        horizon_days=7.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_perp, all_vehicles=[v_perp, v_spot],
        spread_or_slip_bps=6.0, execution_window_note="24/7",
        history_odds={
            "available": True,
            "leverage": [{"side": "long", "max_safe_leverage": 4.0}],
            "trade": {"p_stop_touched": 0.35, "p_liq": 0.14, "liq_before_stop": False},
        },
    )
    assert any(b["code"] == "CRYPTO_LIQ_RISK" and b["level"] == "red" for b in g_liq["odds_brakes"])
    assert g_liq["verdict"] == "RESIZE_OR_SWITCH" and g_liq["suggested_vehicle_id"] == "spot_1x"

    g_lbs = evaluate_prebuy_gate(
        asset_class="crypto", symbol="BTC", direction="bull", spot_px=90_000.0, stop_px=75_000.0, target_px=105_000.0,
        horizon_days=7.0, risk_usd=100.0, equity_usd=10_000.0, selected_vehicle=v_perp, all_vehicles=[v_perp],
        spread_or_slip_bps=6.0, execution_window_note="24/7",
        history_odds={"available": True, "trade": {"p_stop_touched": 0.25, "p_liq": 0.28, "liq_before_stop": True}},
    )
    assert any(b["code"] == "CRYPTO_LIQ_BEFORE_STOP" and b["level"] == "red" for b in g_lbs["odds_brakes"])
    assert g_lbs["verdict"] == "PASS"

    # (c) Short-vol credit spread staged while options are cheap vs calibrated GARCH (< 1.15x)
    v_credit = {
        "id": "bull_put_spread", "name": "SPY 570/540P Bull Put", "available": True, "tfsa_blocked": False,
        "is_credit": True, "short_strike": 570.0, "long_strike": 540.0, "expiration": "2027-03-19",
        "credit_mid": 4.00, "credit_cross": 3.80, "friction_pct": 0.05,
        "cost_drag_pct": 8.0, "cost_usd": 20.0, "right_1sd_usd": 380.0, "max_loss_usd": 200.0,
    }
    g_cheap_amber = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=600.0, stop_px=570.0, target_px=None,
        horizon_days=60.0, risk_usd=200.0, equity_usd=20_000.0, selected_vehicle=v_credit, all_vehicles=[v_credit],
        spread_or_slip_bps=50.0, execution_window_note="Optimal", market_vs_model=1.08,
    )
    assert any(b["code"] == "CHEAP_VOL_SHORT" and b["level"] == "amber" for b in g_cheap_amber["odds_brakes"])
    cw_amber = next(c for c in g_cheap_amber["checks"] if c["id"] == "cost_wall")
    assert cw_amber["status"] == "amber"

    g_cheap_red = evaluate_prebuy_gate(
        asset_class="equity", symbol="SPY", direction="bull", spot_px=600.0, stop_px=570.0, target_px=None,
        horizon_days=60.0, risk_usd=200.0, equity_usd=20_000.0, selected_vehicle=v_credit, all_vehicles=[v_credit],
        spread_or_slip_bps=50.0, execution_window_note="Optimal", market_vs_model=0.92,
    )
    assert any(b["code"] == "CHEAP_VOL_SHORT" and b["level"] == "red" for b in g_cheap_red["odds_brakes"])
    assert g_cheap_red["verdict"] == "PASS"

    # Broker-native GTC 50% TP, Stop-Limit & 21-DTE fields on credit spread ticket
    tkt = g_cheap_amber["order_ticket"]
    assert tkt["gtc_tp50_limit_px"] == pytest.approx(2.00)
    assert tkt["stop_limit_trigger_px"] == pytest.approx(8.00)
    assert tkt["stop_limit_px"] == pytest.approx(8.60)
    assert tkt["exit_21dte_date"] == "2027-02-26"
    assert "GTC TP 50%:" in tkt["plain_text"]
    assert "Stop-Limit:" in tkt["plain_text"]
    assert "Walk-Away:" in tkt["plain_text"]


def test_desk_staging_ticket_wires_book_impact_odds_brakes_and_gtc_tp50(tmp_path: Path) -> None:
    from src.profile import UserProfile, save_profile
    from src.structure.staging import build_trade_staging_ticket

    spy = _synth_series(560, 500.0, 0.018, seed=21)
    qqq = _synth_series(560, 420.0, 0.020, seed=22)
    exp_45d = (dt.date.fromisoformat(spy[-1][0]) + dt.timedelta(days=45)).isoformat()
    eq_db = _make_ohlcv_db(tmp_path / "eq.db", {"SPY": spy, "QQQ": qqq})
    prof_path = str(tmp_path / "profile.json")
    save_profile(
        UserProfile(tfsa_usd=10_000.0, taxable_usd=20_000.0, risk_budget_usd=2_000.0, account_type="taxable",
                    core_holdings={"QQQ": 10.0}),
        path=prof_path,
    )

    # 1. Credit spread staged with very low IV (0.10) vs ~28% GARCH vol -> CHEAP_VOL_SHORT + GTC TP50 + book_impact
    t_opt = build_trade_staging_ticket(
        {
            "asset_type": "option", "ticker": "SPY", "strategy": "O1 Bull Put", "spot": spy[-1][1],
            "is_credit": True, "tfsa_legal": False, "mid_price": 4.20, "bid": 4.00, "ask": 4.40,
            "max_risk_usd": 1500.0, "expiration": exp_45d, "strikes_label": "480/450P", "iv": 0.10,
        },
        profile_path=prof_path,
        own_picks_db=str(tmp_path / "picks.db"),
        paper_db=str(tmp_path / "paper.db"),
        fills_db=str(tmp_path / "fills.db"),
        ohlcv_db=eq_db,
    )
    gate_codes = {g["code"] for g in t_opt["gates"]}
    assert "CHEAP_VOL_SHORT" in gate_codes
    assert t_opt["market_vs_model"] is not None and t_opt["market_vs_model"] < 1.15
    assert t_opt["gtc_tp50_limit_px"] == pytest.approx(2.10)
    assert t_opt["stop_limit_trigger_px"] == pytest.approx(8.40)
    assert t_opt["stop_limit_px"] == pytest.approx(9.03)
    assert t_opt["walk_away_limit_px"] is not None
    assert "GTC TP 50%:" in t_opt["broker_ticket"]
    assert "STOP-LIMIT:" in t_opt["broker_ticket"]
    assert t_opt["book_impact"]["available"] is True
    assert t_opt["book_impact"]["after_bad_week_usd"] > t_opt["book_impact"]["before_bad_week_usd"]

    # 2. Stock staged with razor-thin 0.5% stop -> STOP_IN_NOISE brake
    spot_now = spy[-1][1]
    t_stk = build_trade_staging_ticket(
        {
            "asset_type": "stock", "ticker": "SPY", "strategy": "Uptrend Pullback",
            "spot": spot_now, "price": spot_now, "stop_price": round(spot_now * 0.995, 2), "tfsa_legal": True,
        },
        profile_path=prof_path,
        own_picks_db=str(tmp_path / "picks.db"),
        paper_db=str(tmp_path / "paper.db"),
        fills_db=str(tmp_path / "fills.db"),
        ohlcv_db=eq_db,
    )
    assert any(g["code"] == "STOP_IN_NOISE" for g in t_stk["gates"])
    assert t_stk["p_stop_touched"] is not None and t_stk["p_stop_touched"] >= 0.40
    assert "STOP-LIMIT" in t_stk["broker_ticket"]


# ── Milestone 3: Frictionless Execution & Measurement Loop ───────────────


def test_one_click_o1_fill_logging_on_desk_and_decide_updates_live_readout(tmp_path: Path) -> None:
    from src.decision_hub.engine import DecisionHub
    from src.decision_hub.web import DecisionWebApp
    from src.structure.staging import record_desk_real_fill

    fills_db = str(tmp_path / "fills.db")
    dh = DecisionHub(
        equity_hub_loader=lambda: None,
        crypto_desk_loader=lambda: None,
        journal_db=str(tmp_path / "journal.db"),
        fills_db=fills_db,
    )
    app = DecisionWebApp(hub=dh)
    hdr_get = {"Host": "127.0.0.1:8000"}
    hdr_post = {"Host": "127.0.0.1:8000", "X-Decision-Hub": "1"}

    # 1-click Filled from /decide
    r1 = app.handle(
        "POST", "/decide/api/log-fill", headers=hdr_post,
        body=json.dumps({
            "broker": "ibkr", "ticker": "SPY", "structure": "O1 Bull Put 570/540P",
            "side": "SELL", "bid": 4.00, "ask": 5.00, "limit_posted": 4.40, "filled": True,
        }).encode("utf-8"),
    )
    assert r1 is not None and r1.status == 200
    d1 = json.loads(r1.body)
    assert d1["ok"] is True and d1["realized_k"] == pytest.approx(0.20, abs=1e-3)
    assert d1["o1_verdict"]["attempts"] == 1 and d1["o1_verdict"]["filled"] == 1
    assert d1["o1_verdict"]["median_k"] == pytest.approx(0.20, abs=1e-3)

    # 1-click Aborted from /desk
    d2 = record_desk_real_fill(
        {
            "broker": "ibkr", "ticker": "SPY", "structure": "O1 Bull Put 570/540P",
            "side": "SELL", "bid": 4.00, "ask": 5.00, "limit_posted": 4.45, "filled": False,
        },
        fills_db=fills_db,
    )
    assert d2["o1_verdict"]["attempts"] == 2
    assert d2["o1_verdict"]["filled"] == 1
    assert d2["o1_verdict"]["fill_rate"] == pytest.approx(0.50)
    assert "med k 0.20" in d2["o1_progress_line"] and "(2 att)" in d2["o1_progress_line"]

    # GET /decide/api/o1-fills reflects both attempts
    r3 = app.handle("GET", "/decide/api/o1-fills", headers=hdr_get)
    assert r3 is not None and r3.status == 200
    d3 = json.loads(r3.body)
    assert d3["attempts"] == 2 and d3["filled"] == 1 and d3["median_k"] == pytest.approx(0.20, abs=1e-3)


def test_wealthsimple_usd_csv_statement_and_rebalance_apply_and_sleeve_guard_badge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.cli.rebalance import rebalance_cmd
    from src.cli.today import today_cmd
    from src.decision_hub.web_page import DECIDE_HTML
    from src.profile import import_wealthsimple_csv_text, load_profile
    from src.radar.schema import RadarSnapshot
    from src.web_terminal import TERMINAL_HTML

    prof_path = str(tmp_path / "tfsa_profile.json")
    picks_db = str(tmp_path / "own_picks.db")
    # Mix of tabular USD rows (with .US suffix) AND Wealthsimple statement description-only rows
    csv_text = "\n".join([
        "date,transaction,symbol,quantity,price,currency,description",
        "2026-12-01,BUY_LIMIT,XLK.US,5.25,220.00,USD,",
        "2026-12-02,BUY,,,,USD,\"XLV - Health Care Select Sector: Bought 8.5000 shares @ $145.00\"",
        "2026-12-03,BUY,NVDA,2.0,130.00,USD,",
        "2026-12-04,DIVIDEND,XLK,0,0,USD,Quarterly dividend",
    ])
    res1 = import_wealthsimple_csv_text(csv_text, profile_path=prof_path, own_picks_db=picks_db)
    assert res1["core_updates"] == 2
    assert res1["picks_logged"] == 1
    assert res1["imported_count"] == 3
    assert res1["currencies"] == ["USD"]
    assert res1["core_holdings"]["XLK"] == pytest.approx(5.25)
    assert res1["core_holdings"]["XLV"] == pytest.approx(8.50)

    # Re-importing the exact same CSV is 100% idempotent
    res2 = import_wealthsimple_csv_text(csv_text, profile_path=prof_path, own_picks_db=picks_db)
    assert res2["core_updates"] == 0 and res2["skipped_duplicates"] == 3

    # Verify opt rebalance --apply and opt today --json include sleeve_guard (state-only, never returns!)
    spy = _synth_series(280, 500.0, 0.010, seed=41)
    xlk = _synth_series(280, 220.0, 0.012, seed=42)
    xlv = _synth_series(280, 145.0, 0.009, seed=43)
    eq_db = _make_ohlcv_db(tmp_path / "eq.db", {"SPY": spy, "XLK": xlk, "XLV": xlv})
    snap = RadarSnapshot(
        generated_at="2026-12-04T20:00:00", regime_posture="RISK_ON", spy_last=spy[-1][1],
        spy_chg_1d_pct=0.4, vix_term="CONTANGO", vix=15.0, vix_3m=17.0, spy_rv20=12.0, qqq_chg_1d_pct=0.5,
        next_macro_event="CPI",
        core_allocation=[
            {"ticker": "XLK", "target_weight": 0.40},
            {"ticker": "XLV", "target_weight": 0.40},
            {"ticker": "CASH", "target_weight": 0.20},
        ],
    )
    monkeypatch.setattr("src.cli.rebalance.load_cached_radar", lambda *a, **k: snap)
    monkeypatch.setattr("src.cli.today.load_cached_radar", lambda *a, **k: snap)

    runner = CliRunner()
    ctx_obj = {"ohlcv_db": eq_db, "own_picks_db": picks_db, "profile_path": prof_path, "no_color": True}
    r_reb = runner.invoke(rebalance_cmd, ["--apply", "--json"], obj=ctx_obj)
    assert r_reb.exit_code == 0, r_reb.output
    reb_json = json.loads(r_reb.output)
    assert reb_json["applied"] is True
    assert reb_json["sleeve_guard"]["state"] in ("OK", "REVIEW", "PAUSE", "WAITING", "UNAVAILABLE")
    assert set(reb_json["sleeve_guard"].keys()) == {"state", "as_of", "sessions", "rules"}
    saved_prof = load_profile(prof_path)
    assert saved_prof.last_rebalance_date is not None and "XLK" in saved_prof.core_holdings

    r_today = runner.invoke(today_cmd, ["--json"], obj=ctx_obj)
    assert r_today.exit_code == 0, r_today.output
    today_json = json.loads(r_today.output)
    assert set(today_json["sleeve_guard"].keys()) == {"state", "as_of", "sessions", "rules"}

    # Verify HTML wiring on /desk and /decide
    assert 'id="tb-guard"' in TERMINAL_HTML and 'id="tm-book-impact"' in TERMINAL_HTML
    assert "quickLogFill(true)" in TERMINAL_HTML and "quickLogFill(false)" in TERMINAL_HTML
    assert 'data-ev-fill="1"' in DECIDE_HTML and 'data-ev-fill="0"' in DECIDE_HTML
    assert "bookImpactHtml" in DECIDE_HTML and "odds_p_stop" in DECIDE_HTML


def test_decide_evaluate_journal_log_persists_trade_and_calibrated_odds_fields(tmp_path: Path) -> None:
    from src.decision_hub.engine import DecisionHub
    from src.decision_hub.web import DecisionWebApp

    jdb = str(tmp_path / "journal.db")
    dh = DecisionHub(
        equity_hub_loader=lambda: None,
        crypto_desk_loader=lambda: None,
        journal_db=jdb,
        fills_db=str(tmp_path / "fills.db"),
    )
    app = DecisionWebApp(hub=dh)
    hdr_post = {"Host": "127.0.0.1:8000", "X-Decision-Hub": "1"}
    r = app.handle(
        "POST", "/decide/api/journal/log", headers=hdr_post,
        body=json.dumps({
            "asset_class": "equity", "symbol": "SPY", "direction": "bull", "vehicle": "bull_put_spread",
            "source": "tier1_proven", "thesis_tag": "skew_vol", "conviction": 2,
            "thesis": "SPY bull put credit spread staged with GTC 50% TP.",
            "entry_px": 600.0, "stop_px": 570.0, "target_px": 618.0, "exit_date": "2027-02-26",
            "max_risk_usd": 300.0, "mode": "paper", "gate_verdict": "PROCEED", "gate_pass_count": 4,
            "user_win_prob": 0.68, "market_win_prob": 0.62,
            "odds_p_stop": 0.24, "odds_p_target_first": 0.64, "odds_bad_week_pct": 0.042,
            "odds_book_marginal_usd": 85.0, "odds_market_vs_model": 1.28,
        }).encode("utf-8"),
    )
    assert r is not None and r.status == 200
    row = json.loads(r.body)["row"]
    assert row["odds_p_stop"] == pytest.approx(0.24)
    assert row["odds_p_target_first"] == pytest.approx(0.64)
    assert row["odds_bad_week_pct"] == pytest.approx(0.042)
    assert row["odds_book_marginal_usd"] == pytest.approx(85.0)
    assert row["odds_market_vs_model"] == pytest.approx(1.28)
