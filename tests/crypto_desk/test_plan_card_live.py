"""Plan card through the live desk, the /crypto API and the CLI (offline fakes)."""
from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from src.crypto_desk.web import CryptoWebApp
from tests.crypto_desk.test_live import env  # noqa: F401  (pytest fixture)

HOST = {"Host": "127.0.0.1:8000"}


@pytest.fixture()
def app(env: Dict[str, Any]) -> CryptoWebApp:  # noqa: F811
    return CryptoWebApp(env["desk"], run_async=lambda fn: fn())


def _px(env: Dict[str, Any], coin: str = "AAA") -> float:  # noqa: F811
    return float(env["client"].assets[coin].mark_px)


def test_desk_plan_card_defaults_entry_to_live_price(env: Dict[str, Any]) -> None:  # noqa: F811
    px = _px(env)
    out = env["desk"].plan_card("AAA", side="long", stop_px=px * 0.99, target_px=px * 1.03)
    assert out["inputs"]["entry"] == pytest.approx(px)
    assert out["geometry"]["reward_r"] == pytest.approx(3.0)
    assert out["size"]["risk_usd"] > 0
    assert out["provenance"]["coin_price"] == pytest.approx(px)


def test_plan_card_route_ok(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    px = _px(env)
    r = app.handle("GET", f"/crypto/api/plan-card/AAA?side=long&stop={px * 0.99}&target={px * 1.02}&hold=24", headers=HOST)
    assert r is not None and r.status == 200, r.body if r else None
    data = json.loads(r.body.decode())
    assert data["geometry"]["reward_r"] == pytest.approx(2.0)
    assert data["inputs"]["hold_hours"] == pytest.approx(24.0)


def test_plan_card_route_bad_side_400(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    px = _px(env)
    r = app.handle("GET", f"/crypto/api/plan-card/AAA?side=up&stop={px * 0.99}&target={px * 1.02}",
                   headers=HOST)
    assert r is not None and r.status == 400


def test_plan_card_route_wrong_side_stop_400(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    px = _px(env)
    r = app.handle("GET", f"/crypto/api/plan-card/AAA?side=long&stop={px * 1.01}&target={px * 1.02}",
                   headers=HOST)
    assert r is not None and r.status == 400
    assert "stop must be below" in json.loads(r.body.decode())["error"]


def test_plan_card_route_missing_numbers_400(app: CryptoWebApp) -> None:
    r = app.handle("GET", "/crypto/api/plan-card/AAA?side=long", headers=HOST)
    assert r is not None and r.status == 400


def test_cli_card_json(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from click.testing import CliRunner

    from src.cli import crypto as crypto_cli
    from src.cli.main import cli

    monkeypatch.setattr(crypto_cli, "_desk", lambda: env["desk"])
    px = _px(env)
    res = CliRunner().invoke(cli, ["--json", "crypto", "card", "AAA", "--side", "long", "--stop", str(px * 0.99),
                                   "--target", str(px * 1.03)])
    assert res.exit_code == 0, res.output
    data = json.loads(res.output)
    assert data["geometry"]["reward_r"] == pytest.approx(3.0)


def test_card_panel_renders_verdict_and_break_even(env: Dict[str, Any]) -> None:  # noqa: F811
    import io as _io

    from rich.console import Console

    from src.crypto_desk import render as r
    from src.crypto_desk.payload import clean

    px = _px(env)
    o = clean(env["desk"].plan_card("AAA", side="short", stop_px=px * 1.01, target_px=px * 0.97))
    buf = _io.StringIO()
    Console(file=buf, width=140, color_system=None).print(r.plan_card_panel(o))
    text = buf.getvalue()
    assert "Break-even after fees" in text and "geometry" in text.lower() and "AAA short" in text


def test_route_passes_the_target_lines_card(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    px = _px(env)
    r = app.handle("GET", f"/crypto/api/plan-card/AAA?side=long&stop={px * 0.99}&target={px * 1.02}"
                          "&context=line:day_hl&target_context=line:equal_1h", headers=HOST)
    assert r is not None and r.status == 200
    data = json.loads(r.body.decode())
    assert data["measured"]["key"] == "line:day_hl" and data["measured_target"]["grade"] == "LEAD"


@pytest.mark.parametrize("interval,minutes", [("5m", 5), ("15m", 15)])
def test_chart_candles_route_serves_intraday_bars(app: CryptoWebApp, interval: str, minutes: int) -> None:
    r = app.handle("GET", f"/crypto/api/candles/AAA?interval={interval}", headers=HOST)
    assert r is not None and r.status == 200, r.body if r else None
    data = json.loads(r.body.decode())
    assert data["interval"] == interval and len(data["bars"]) > 50
    ts = [b["t"] for b in data["bars"]]
    assert ts == sorted(ts) and ts[1] - ts[0] == minutes * 60


def test_chart_candles_route_refuses_other_intervals(app: CryptoWebApp) -> None:
    r = app.handle("GET", "/crypto/api/candles/AAA?interval=1m", headers=HOST)
    assert r is not None and r.status == 400


def test_levels_and_candles_routes_include_timeframe_chart_reads(app: CryptoWebApp) -> None:
    r_lv = app.handle("GET", "/crypto/api/levels/AAA", headers=HOST)
    assert r_lv is not None and r_lv.status == 200
    lv_data = json.loads(r_lv.body.decode())
    assert set(lv_data["chart_reads"].keys()) >= {"1d", "1h", "15m"}
    assert [s["iv"] for s in lv_data["timeframe_strip"]] == ["5m", "15m", "1h", "1d"]
    assert lv_data["chart_reads"]["15m"]["interval_label"] == "15M"
    assert lv_data["chart_reads"]["15m"]["headline"]

    r_5m = app.handle("GET", "/crypto/api/candles/AAA?interval=5m", headers=HOST)
    assert r_5m is not None and r_5m.status == 200
    c_data = json.loads(r_5m.body.decode())
    assert c_data["chart_read"]["interval"] == "5m"
    assert c_data["chart_read"]["interval_label"] == "5M"
    assert c_data["strip_item"]["iv"] == "5m"
