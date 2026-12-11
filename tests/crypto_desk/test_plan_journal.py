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
