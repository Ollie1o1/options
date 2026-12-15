"""Paper plan journal: log a trade card, resolve it from later candles, calibrate predicted vs actual."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import plan_journal as pj

BAR = 900_000
HOUR = 3_600_000
T0 = 1_765_000_800_000 // BAR * BAR


def card(**kw: Any) -> Dict[str, Any]:
    inputs = {"coin": "BTC", "side": "long", "entry": 100.0, "stop": 99.0, "target": 103.0, "hold_hours": 24.0,
              "risk_pct": 0.5, "equity_usd": 10_000.0, "order_mode": "maker_alo", "slip_bps": 2.0, "context_key": None}
    inputs.update(kw)
    return {
        "inputs": inputs,
        "geometry": {"stop_dist": 0.01, "target_dist": 0.03, "reward_r": 3.0, "p_target_no_lean": 0.25},
        "no_lean": {"available": True, "p_target": 0.2, "p_stop": 0.6, "p_neither": 0.2, "win_share_decided": 0.25,
                    "expected_r": -0.15},
        "break_even": {"cost_frac": 0.001, "cost_r": 0.1, "win_share": 0.275},
        "measured": {"grade": "UNTESTED", "key": None},
        "size": {"risk_usd": 50.0, "notional_usd": 4545.0},
        "verdict": "x",
        "provenance": {"as_of_ms": T0, "coin_price": 100.0},
    }


def bars(rows: List[tuple], start: int = T0) -> pd.DataFrame:
    """(open, high, low, close) 15-minute bars from `start`."""
    return pd.DataFrame({"open_time_ms": [start + i * BAR for i in range(len(rows))],
                         "open": [r[0] for r in rows], "high": [r[1] for r in rows],
                         "low": [r[2] for r in rows], "close": [r[3] for r in rows]})


@pytest.fixture()
def db(tmp_path: Path) -> str:
    return str(tmp_path / "p.db")


def test_log_and_list(db: str):
    pid = pj.log_plan(card(), db_path=db, now_ms=T0)
    rows = pj.list_plans(db_path=db)
    assert [r["id"] for r in rows] == [pid]
    r = rows[0]
    assert r["coin"] == "BTC" and r["status"] == "open" and r["p_target_no_lean"] == pytest.approx(0.2)
    assert json.loads(r["card_json"])["verdict"] == "x"


@pytest.mark.parametrize("bad", [dict(side="up"), dict(stop=101.0), dict(target=99.5), dict(hold_hours=500.0),
                                 dict(entry=float("nan"))])
def test_log_rejects_a_card_that_is_not_a_trade(db: str, bad: Dict[str, Any]):
    with pytest.raises(ValueError):
        pj.log_plan(card(**bad), db_path=db, now_ms=T0)


def row(**kw: Any) -> Dict[str, Any]:
    base = {"id": 1, "logged_ms": T0, "coin": "BTC", "side": "long", "entry": 100.0, "stop": 99.0, "target": 103.0,
            "hold_hours": 24.0, "price_at_log": 100.0, "status": "open"}
    base.update(kw)
    return base


def test_resolve_target_first():
    c = bars([(100, 100.5, 99.5, 100.2), (100.2, 103.1, 100.1, 102.9)])
    up = pj.resolve_one(row(), c, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up["status"] == "target" and up["exit_px"] == 103.0 and up["r_multiple"] == pytest.approx(3.0)


def test_same_candle_counts_stop_first():
    c = bars([(100, 103.5, 98.5, 100)])
    up = pj.resolve_one(row(), c, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up["status"] == "stop" and up["r_multiple"] == pytest.approx(-1.0)


def test_gap_through_stop_exits_at_the_open():
    c = bars([(98.0, 98.5, 97.5, 98.2)])
    up = pj.resolve_one(row(), c, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up["status"] == "stop" and up["exit_px"] == 98.0 and up["r_multiple"] == pytest.approx(-2.0)


def test_time_exit_after_the_hold():
    c = bars([(100, 100.5, 99.5, 100.4)] * 96 + [(100.4, 100.6, 100.2, 100.5)])
    up = pj.resolve_one(row(), c, now_ms=T0 + 200 * BAR, interval_ms=BAR)
    assert up["status"] == "time" and up["exit_px"] == 100.4 and up["r_multiple"] == pytest.approx(0.4)


def test_still_open_before_the_hold_ends():
    c = bars([(100, 100.5, 99.5, 100.4)] * 10)
    assert pj.resolve_one(row(), c, now_ms=T0 + 11 * BAR, interval_ms=BAR) is None


def test_only_bars_after_the_log_count():
    c = bars([(100, 103.5, 99.5, 100)], start=T0 - BAR)           # the bar before the log hit the target
    assert pj.resolve_one(row(), c, now_ms=T0 + 2 * BAR, interval_ms=BAR) is None


def test_limit_entry_waits_for_its_fill_and_expires_unfilled():
    r = row(entry=99.5, stop=98.5, target=102.5, price_at_log=100.0)
    c = bars([(100, 100.4, 99.8, 100.1)] * 97)
    up = pj.resolve_one(r, c, now_ms=T0 + 200 * BAR, interval_ms=BAR)
    assert up["status"] == "unfilled"
    c2 = bars([(100, 100.4, 99.4, 99.6), (99.6, 102.6, 99.5, 102.4)])
    up2 = pj.resolve_one(r, c2, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up2["status"] == "target" and up2["r_multiple"] == pytest.approx(3.0)


def test_fill_bar_can_only_stop():
    r = row(entry=99.5, stop=98.5, target=102.5, price_at_log=100.0)
    c = bars([(100, 102.6, 98.4, 101)])
    up = pj.resolve_one(r, c, now_ms=T0 + 5 * BAR, interval_ms=BAR)
    assert up["status"] == "stop"


def test_calibration_needs_twenty_resolved(db: str):
    rows = [dict(row(id=i, status="target" if i % 4 == 0 else "stop", r_multiple=3.0 if i % 4 == 0 else -1.0),
                 p_target_no_lean=0.2, p_stop_no_lean=0.6, expected_r=-0.1) for i in range(19)]
    assert pj.calibration(rows)["ready"] is False
    rows.append(dict(rows[0], id=99))
    cal = pj.calibration(rows)
    assert cal["ready"] is True and cal["resolved"] == 20
    b = cal["buckets"][0]
    assert b["predicted"] == pytest.approx(0.25) and b["n"] == 20


def test_intraday_map_rows_are_separate_from_the_first_of_day_table(tmp_path: Path):
    from src.crypto_desk import db as cdb

    path = str(tmp_path / "m.db")
    cdb.init_db(path)
    assert cdb.insert_liq_map_intraday("BTC", sweep_ms=1, ts_ms=10, payload={"clusters": []}, db_path=path)
    assert not cdb.insert_liq_map_intraday("BTC", sweep_ms=1, ts_ms=20, payload={"clusters": []}, db_path=path)
    assert cdb.insert_liq_map_intraday("BTC", sweep_ms=2, ts_ms=30, payload={"clusters": []}, db_path=path)
    assert cdb.liq_map_intraday_count(db_path=path) == 2
    assert cdb.liq_map_snapshot_counts(db_path=path)["snapshots"] == 0


# ── desk, routes and CLI ────────────────────────────────────────────────────

from tests.crypto_desk.test_live import env  # noqa: E402,F401  (pytest fixture)

HOST = {"Host": "127.0.0.1:8000"}
WRITE = {**HOST, "X-Crypto-Desk": "1"}


def _live_card(env: Dict[str, Any]) -> Dict[str, Any]:  # noqa: F811
    from src.crypto_desk.payload import clean

    px = float(env["client"].assets["AAA"].mark_px)
    return clean(env["desk"].plan_card("AAA", side="long", stop_px=px * 0.99, target_px=px * 1.03, hold_hours=24))


def test_routes_log_and_list_plans(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    r = app.handle("POST", "/crypto/api/plans/log", headers=WRITE, body=json.dumps({"card": _live_card(env)}).encode())
    assert r is not None and r.status == 200, r.body if r else None
    assert json.loads(r.body.decode())["id"] >= 1
    g = app.handle("GET", "/crypto/api/plans", headers=HOST)
    assert g is not None and g.status == 200
    data = json.loads(g.body.decode())
    assert len(data["plans"]) == 1 and data["plans"][0]["coin"] == "AAA"
    assert data["calibration"]["ready"] is False


def test_route_log_needs_the_write_header_and_a_real_card(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    body = json.dumps({"card": _live_card(env)}).encode()
    assert app.handle("POST", "/crypto/api/plans/log", headers=HOST, body=body).status == 403
    bad = app.handle("POST", "/crypto/api/plans/log", headers=WRITE, body=json.dumps({"card": {"x": 1}}).encode())
    assert bad is not None and bad.status == 400


def test_cli_plans_json(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from click.testing import CliRunner

    from src.cli import crypto as crypto_cli
    from src.cli.main import cli

    env["desk"].log_plan(_live_card(env))
    monkeypatch.setattr(crypto_cli, "_desk", lambda: env["desk"])
    res = CliRunner().invoke(cli, ["--json", "crypto", "plans"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["plans"][0]["coin"] == "AAA"


# ── Phase 1: MAE/MFE path forensics, timing, edge efficiency & thesis lock ──


def test_resolve_path_forensics_target_stop_time_short_and_limit():
    # 1. Immediate long target hit after -0.5R drawdown -> mae_r=-0.5, mfe_r=+3.0, eff=1.0
    c_win = bars([(100.0, 100.8, 99.5, 100.4), (100.4, 103.4, 100.0, 103.0)])
    up = pj.resolve_one(row(), c_win, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up is not None
    assert up["status"] == "target"
    assert up["mae_r"] == pytest.approx(-0.5)
    assert up["mfe_r"] == pytest.approx(3.0)
    assert up["time_to_fill_min"] == pytest.approx(0.0)
    assert up["hold_min"] == pytest.approx(30.0)
    assert up["edge_efficiency"] == pytest.approx(1.0)

    # 2. Stop hit after seeing +1.8R favorable excursion -> mfe_r=+1.8, mae_r=-1.0, eff=-1/1.8
    c_stop = bars([(100.0, 101.8, 99.6, 101.2), (101.2, 101.4, 98.7, 99.0)])
    up_s = pj.resolve_one(row(), c_stop, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up_s is not None and up_s["status"] == "stop"
    assert up_s["mfe_r"] == pytest.approx(1.8)
    assert up_s["mae_r"] == pytest.approx(-1.0)
    assert up_s["edge_efficiency"] == pytest.approx(-1.0 / 1.8)

    # 3. Gap through stop on open -> mae_r=-2.0, mfe_r=0.0, edge_efficiency=None
    c_gap = bars([(98.0, 98.5, 97.5, 98.2)])
    up_g = pj.resolve_one(row(), c_gap, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up_g is not None and up_g["mae_r"] == pytest.approx(-2.0)
    assert up_g["mfe_r"] == pytest.approx(0.0)
    assert up_g["edge_efficiency"] is None

    # 4. Time exit with partial capture -> 0 < edge_efficiency < 1
    c_time = bars([(100.0, 102.0, 99.6, 101.0)] + [(101.0, 101.2, 100.4, 100.8)] * 95)
    up_t = pj.resolve_one(row(), c_time, now_ms=T0 + 120 * BAR, interval_ms=BAR)
    assert up_t is not None and up_t["status"] == "time"
    assert up_t["mfe_r"] == pytest.approx(2.0)
    assert up_t["mae_r"] == pytest.approx(-0.4)
    assert up_t["r_multiple"] == pytest.approx(0.8)
    assert up_t["edge_efficiency"] == pytest.approx(0.4)
    assert up_t["hold_min"] == pytest.approx(96 * 15.0)

    # 5. Short trade path forensics (favorable is down, adverse is up)
    r_sh = row(side="short", entry=100.0, stop=101.0, target=97.0, price_at_log=100.0)
    c_sh = bars([(100.0, 100.4, 98.5, 98.8), (98.8, 99.1, 96.5, 97.1)])
    up_sh = pj.resolve_one(r_sh, c_sh, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up_sh is not None and up_sh["status"] == "target"
    assert up_sh["r_multiple"] == pytest.approx(3.0)
    assert up_sh["mae_r"] == pytest.approx(-0.4)
    assert up_sh["mfe_r"] == pytest.approx(3.0)
    assert up_sh["edge_efficiency"] == pytest.approx(1.0)

    # 6. Delayed limit fill: time_to_fill_min = 30m (bar index 2), fill-bar high doesn't inflate MFE
    r_lim = row(entry=99.0, stop=98.0, target=102.0, price_at_log=100.0)
    c_lim = bars([
        (100.0, 100.5, 99.5, 100.2),   # bar 0: no fill
        (100.2, 100.4, 99.3, 99.6),    # bar 1: no fill
        (99.6, 101.5, 98.7, 99.2),     # bar 2: limit fills @ 99.0 (pre-fill high 101.5 ignored; close 99.2 -> +0.2R, low 98.7 -> -0.3R)
        (99.2, 99.6, 97.9, 98.1),      # bar 3: stops @ 98.0
    ])
    up_l = pj.resolve_one(r_lim, c_lim, now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert up_l is not None and up_l["status"] == "stop"
    assert up_l["time_to_fill_min"] == pytest.approx(30.0)
    assert up_l["hold_min"] == pytest.approx(30.0)
    assert up_l["mfe_r"] == pytest.approx(0.2)
    assert up_l["mae_r"] == pytest.approx(-1.0)

    # 7. Unfilled expiration keeps forensics fields None
    r_unf = row(entry=95.0, stop=94.0, target=98.0, price_at_log=100.0)
    up_u = pj.resolve_one(r_unf, bars([(100.0, 100.5, 99.5, 100.1)] * 97), now_ms=T0 + 200 * BAR, interval_ms=BAR)
    assert up_u is not None and up_u["status"] == "unfilled"
    assert up_u["mae_r"] is None and up_u["mfe_r"] is None and up_u["time_to_fill_min"] is None
    assert up_u["hold_min"] is None and up_u["edge_efficiency"] is None


def test_thesis_lock_persistence_migration_and_forensics_summary(tmp_path: Path):
    import sqlite3

    # Create a legacy plan_journal table WITHOUT the 9 new columns to verify idempotent ALTER migration
    db_file = str(tmp_path / "legacy_plans.db")
    con = sqlite3.connect(db_file)
    con.executescript(
        """
        CREATE TABLE plan_journal (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            logged_ms INTEGER NOT NULL, coin TEXT NOT NULL, side TEXT NOT NULL,
            entry REAL NOT NULL, stop REAL NOT NULL, target REAL NOT NULL,
            hold_hours REAL NOT NULL, price_at_log REAL NOT NULL,
            p_target_geometry REAL, p_target_no_lean REAL, p_stop_no_lean REAL,
            break_even REAL, cost_r REAL, expected_r REAL,
            measured_grade TEXT, measured_key TEXT, risk_usd REAL,
            card_json TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open',
            fill_ms INTEGER, resolved_ms INTEGER, exit_px REAL, r_multiple REAL
        );
        """
    )
    con.close()

    pid1 = pj.log_plan(
        card(),
        db_path=db_file,
        now_ms=T0,
        thesis_note="Reclaim PDL into equal 1h highs draw",
        setup_tag="sweep_reclaim",
        chart_read_stance="LONG PULLBACK · CLEAN DRAW",
        chart_read_interval="1h",
    )
    pid2 = pj.log_plan(
        card(coin="ETH"),
        db_path=db_file,
        now_ms=T0 + BAR,
        thesis_note="Short fade failed",
        setup_tag="LEVEL_FADE",
        chart_read_stance="CHOP / STAND ASIDE",
        chart_read_interval="15m",
    )
    rows = pj.list_plans(db_path=db_file)
    by_id = {r["id"]: r for r in rows}
    assert by_id[pid1]["thesis_note"] == "Reclaim PDL into equal 1h highs draw"
    assert by_id[pid1]["setup_tag"] == "SWEEP_RECLAIM"
    assert by_id[pid1]["chart_read_stance"] == "LONG PULLBACK · CLEAN DRAW"
    assert by_id[pid1]["chart_read_interval"] == "1h"

    u1 = pj.resolve_one(by_id[pid1], bars([(100.0, 100.6, 99.6, 100.3), (100.3, 103.2, 100.1, 103.0)]),
                        now_ms=T0 + 10 * BAR, interval_ms=BAR)
    u2 = pj.resolve_one(by_id[pid2], bars([(100.0, 101.4, 99.5, 101.0), (101.0, 101.1, 98.8, 99.0)], start=T0 + BAR),
                        now_ms=T0 + 10 * BAR, interval_ms=BAR)
    assert u1 is not None and u2 is not None
    pj.save_resolutions([u1, u2], db_path=db_file)

    resolved_rows = pj.list_plans(db_path=db_file)
    f = pj.forensics_summary(resolved_rows)
    assert f["total"] == 2 and f["resolved"] == 2 and f["targets"] == 1 and f["stops"] == 1
    assert f["n_with_path"] == 2
    assert f["winners_median_mae_r"] == pytest.approx(-0.4)
    assert f["losers_median_mfe_r"] == pytest.approx(1.4)
    assert {g["setup_tag"] for g in f["by_setup_tag"]} == {"SWEEP_RECLAIM", "LEVEL_FADE"}
    assert len(f["by_stance"]) == 2


def test_routes_persist_thesis_metadata_and_return_forensics(env: Dict[str, Any]) -> None:  # noqa: F811
    from src.crypto_desk.web import CryptoWebApp

    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    payload = {
        "card": _live_card(env),
        "thesis_note": "Testing thesis lock over HTTP",
        "setup_tag": "pullback",
        "chart_read_stance": "BULLISH PULLBACK",
        "chart_read_interval": "1h",
    }
    r = app.handle("POST", "/crypto/api/plans/log", headers=WRITE, body=json.dumps(payload).encode())
    assert r is not None and r.status == 200, r.body if r else None
    g = app.handle("GET", "/crypto/api/plans", headers=HOST)
    assert g is not None and g.status == 200
    data = json.loads(g.body.decode())
    assert "forensics" in data and data["forensics"]["total"] == 1
    p0 = data["plans"][0]
    assert p0["thesis_note"] == "Testing thesis lock over HTTP"
    assert p0["setup_tag"] == "PULLBACK"
    assert p0["chart_read_stance"] == "BULLISH PULLBACK"
    assert p0["chart_read_interval"] == "1h"
