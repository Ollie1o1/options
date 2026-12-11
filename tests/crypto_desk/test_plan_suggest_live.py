"""Suggested plans through the live desk, the /crypto API and the CLI (offline fakes)."""
from __future__ import annotations

import json
from typing import Any, Dict

import pytest

from src.crypto_desk.web import CryptoWebApp
from tests.crypto_desk.test_live import env  # noqa: F401  (pytest fixture)

HOST = {"Host": "127.0.0.1:8000"}


def _check_side(out: Dict[str, Any], side: str) -> None:
    got = out[side]
    assert ("card" in got) != ("reason" in got)
    if "card" in got:
        s, c = got["suggestion"], got["card"]
        sign = 1 if side == "long" else -1
        assert sign * (s["entry"] - s["stop"]) > 0 and sign * (s["target"] - s["entry"]) > 0
        assert 1.5 <= s["reward_r"] <= 6.0
        assert c["inputs"]["side"] == side and c["measured_target"]["key"] == s["target_key"]
        assert c["size"]["risk_pct"] <= 0.5


def test_desk_suggests_both_sides_with_cards_or_reasons(env: Dict[str, Any]) -> None:  # noqa: F811
    out = env["desk"].suggest_plans("AAA", hold_hours=48)
    assert out["coin"] == "AAA" and out["atr"] > 0 and out["rules"]
    _check_side(out, "long")
    _check_side(out, "short")


def test_desk_builds_a_card_when_a_measured_line_fits(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from src.crypto_desk import intraday_levels as il

    price = float(env["client"].assets["AAA"].mark_px)
    first = env["desk"].suggest_plans("AAA")
    atr = first["atr"]
    monkeypatch.setattr(il, "intraday_lines", lambda *a, **k: [
        il.Line(price + 1.0 * atr, "above", "equal_1h", "equal 1h highs (2)", 0),     # 2R above a 0.5-ATR stop
        il.Line(price - 0.1 * atr, "below", "round", "round number", 0),             # too close for a short target
    ])
    out = env["desk"].suggest_plans("AAA", hold_hours=48)
    _check_side(out, "long")
    assert out["long"]["suggestion"]["target_kind"] == "equal_1h"
    assert out["long"]["suggestion"]["reward_r"] == pytest.approx(2.0)
    assert out["long"]["card"]["measured_target"]["finding"] == "DRAW"
    assert "reason" in out["short"]


def test_suggest_route(env: Dict[str, Any]) -> None:  # noqa: F811
    app = CryptoWebApp(env["desk"], run_async=lambda fn: fn())
    r = app.handle("GET", "/crypto/api/suggest/AAA?hold=24", headers=HOST)
    assert r is not None and r.status == 200, r.body if r else None
    data = json.loads(r.body.decode())
    assert data["hold_hours"] == pytest.approx(24.0)
    _check_side(data, "long")


def test_cli_suggest_json(env: Dict[str, Any], monkeypatch: pytest.MonkeyPatch) -> None:  # noqa: F811
    from click.testing import CliRunner

    from src.cli import crypto as crypto_cli
    from src.cli.main import cli

    monkeypatch.setattr(crypto_cli, "_desk", lambda: env["desk"])
    res = CliRunner().invoke(cli, ["--json", "crypto", "suggest", "AAA", "--hold", "48"])
    assert res.exit_code == 0, res.output
    assert json.loads(res.output)["coin"] == "AAA"
    plain = CliRunner().invoke(cli, ["crypto", "suggest", "AAA"])
    assert plain.exit_code == 0, plain.output
    assert "not a forecast" in plain.output.lower() or "neither is a forecast" in plain.output.lower()
