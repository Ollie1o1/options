"""Offline tests for the `/crypto` request layer, payloads, page, and both server integrations."""
from __future__ import annotations

import json
import re
import threading
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional

import pytest

from src.crypto_desk import payload as payload_mod
from src.crypto_desk import web as web_mod
from src.crypto_desk.payload import GATE_TEXT, clean, gate_rows
from src.crypto_desk.profile import load_crypto_profile
from src.crypto_desk.staging import HARD_GATES
from src.crypto_desk.web import CryptoWebApp
from src.crypto_desk.web_page import CRYPTO_HTML
from tests.crypto_desk.test_live import env  # noqa: F401  (pytest fixture)

HOST = {"Host": "127.0.0.1:8000"}
WRITE = {**HOST, "X-Crypto-Desk": "1"}


@pytest.fixture()
def app(env: Dict[str, Any]) -> CryptoWebApp:  # noqa: F811
    return CryptoWebApp(env["desk"], run_async=lambda fn: fn())


def _get(app: CryptoWebApp, path: str, headers: Optional[Dict[str, str]] = None) -> Any:
    r = app.handle("GET", path, headers=headers or HOST)
    assert r is not None
    return r


def _post(app: CryptoWebApp, path: str, body: Any, headers: Optional[Dict[str, str]] = None) -> Any:
    r = app.handle("POST", path, headers=headers or WRITE, body=json.dumps(body).encode())
    assert r is not None
    return r


def _data(r: Any) -> Any:
    return json.loads(r.body.decode())


# ── Security boundary ─────────────────────────────────────────────────────

def test_paths_outside_crypto_are_left_to_the_tfsa_desk(app: CryptoWebApp) -> None:
    for path in ("/", "/desk", "/desk/api/overview", "/cryptonite", "/cryptox/api"):
        assert app.handle("GET", path, headers=HOST) is None
    assert web_mod.is_crypto_path("/crypto/api/overview?x=1") and not web_mod.is_crypto_path("/cryptox")


@pytest.mark.parametrize("host", ["evil.example", "evil.example:8000", "", "127.0.0.1.evil.example"])
def test_foreign_host_headers_are_refused(app: CryptoWebApp, host: str) -> None:
    assert _get(app, "/crypto/api/overview", {"Host": host}).status == 403
    assert _post(app, "/crypto/api/refresh", {}, {"Host": host, "X-Crypto-Desk": "1"}).status == 403


def test_writes_need_the_custom_header_so_other_sites_cannot_post(app: CryptoWebApp) -> None:
    before = _data(_get(app, "/crypto/api/profile"))
    r = _post(app, "/crypto/api/profile", {"bankroll_usd": 1}, HOST)
    assert r.status == 403 and _data(_get(app, "/crypto/api/profile")) == before


def test_bad_json_wrong_method_and_oversize_bodies(app: CryptoWebApp) -> None:
    bad = app.handle("POST", "/crypto/api/stage", headers=WRITE, body=b"{nope")
    assert bad is not None and bad.status == 400
    big = app.handle("POST", "/crypto/api/stage", headers=WRITE, body=b"x" * 70_000)
    assert big is not None and big.status == 413
    put = app.handle("PUT", "/crypto/api/stage", headers=WRITE)
    assert put is not None and put.status == 405
    assert _get(app, "/crypto/api/nothing").status == 404


def test_unexpected_failures_do_not_leak_internals(app: CryptoWebApp, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a: Any, **k: Any) -> Any:
        raise RuntimeError("secret path C:/Users/x")

    monkeypatch.setattr(app.desk, "coin_detail", boom)
    r = _get(app, "/crypto/api/coin/BTC")
    assert r.status == 500 and "secret" not in r.body.decode()


# ── Overview ──────────────────────────────────────────────────────────────

def test_overview_scans_in_the_background_and_returns_strict_json(app: CryptoWebApp) -> None:
    d = _data(_get(app, "/crypto/api/overview"))
    snap = d["snapshot"]
    assert snap["status"] == "DEGRADED"          # Deribit is off in this fixture and the page must say so
    assert snap["market"]["regime"] in ("bull", "bear", "chop", "unknown")
    assert any(s["coin"] == "AAA" for s in snap["signals"])
    assert "NaN" not in json.dumps(d) and "Infinity" not in json.dumps(d)


def test_overview_before_the_first_scan_reports_progress(env: Dict[str, Any]) -> None:  # noqa: F811
    started: List[Any] = []
    app = CryptoWebApp(env["desk"], run_async=started.append)
    d = _data(_get(app, "/crypto/api/overview"))
    assert d["snapshot"] is None and d["refreshing"] is True and len(started) == 1
    _get(app, "/crypto/api/overview")
    assert len(started) == 1                     # never two scans at once


def test_market_outage_is_shown_and_the_last_snapshot_survives(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    _get(app, "/crypto/api/overview")
    env["client"].fail.add("meta")
    env["clock"]["t"] += 120
    d = _data(_get(app, "/crypto/api/overview"))
    assert "unavailable" in d["error"] and d["snapshot"] is not None and d["refreshing"] is False


def test_shadow_payload_carries_counts_and_read_date_only(app: CryptoWebApp) -> None:
    sh = _data(_get(app, "/crypto/api/overview"))["snapshot"]["shadow"]
    assert sh["read_date"] == "2027-06-01" and sh["total"] > 0
    assert not any(w in json.dumps(sh).lower() for w in ("pnl", "return", "win", "r_multiple"))


def test_signal_rows_hide_the_target_when_the_plan_has_none(app: CryptoWebApp) -> None:
    row = next(s for s in _data(_get(app, "/crypto/api/overview"))["snapshot"]["signals"] if s["coin"] == "AAA")
    assert row["target_px"] is None and row["time_exit_hours"] == 120.0
    assert row["rail"]["stop"] < row["rail"]["entry"]


# ── Ticket round trip ─────────────────────────────────────────────────────

def test_stage_open_close_tag_and_export(app: CryptoWebApp) -> None:
    _get(app, "/crypto/api/overview")
    t = _data(_post(app, "/crypto/api/stage", {"playbook_id": "xsect_momentum", "coin": "AAA", "order_mode": "taker"}))
    assert t["kind"] == "perp" and t["rail"]["rungs"] and t["checklist"]
    opened = _post(app, "/crypto/api/paper/open", {"ticket_id": t["ticket_id"], "reason": "test"})
    pid = _data(opened)["position_id"]
    open_rows = _data(_get(app, "/crypto/api/overview"))["snapshot"]["paper"]["open"]
    assert [r["id"] for r in open_rows] == [pid] and open_rows[0]["rail"]["mark"]
    closed = _data(_post(app, "/crypto/api/paper/close", {"id": pid, "tag": "good_process", "note": "n"}))
    assert closed["status"] == "closed"
    assert _post(app, "/crypto/api/paper/tag", {"id": pid, "tag": "exited_early"}).status == 200
    snap = _data(_get(app, "/crypto/api/overview"))["snapshot"]
    assert snap["paper"]["closed"][0]["close_tag"] == "exited_early"
    csv = _get(app, "/crypto/api/paper/export")
    assert csv.content_type.startswith("text/csv") and b"AAA" in csv.body
    assert "attachment" in csv.headers["Content-Disposition"]


def test_manual_ticket_and_its_errors(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    px = env["client"].assets["ETH"].mark_px
    ok = _data(_post(app, "/crypto/api/stage-manual", {"coin": "ETH", "side": "short", "stop_px": px * 1.04}))
    assert ok["side"] == "short" and ok["target_px"] is None
    assert "take profit" not in ok["summary_text"]
    for body, msg in (({"coin": "ETH", "side": "long"}, "stop"), ({"coin": "ETH", "side": "up", "stop_px": 1}, "Side"),
                      ({"coin": "ETH", "side": "long", "stop_px": "abc"}, "number")):
        r = _post(app, "/crypto/api/stage-manual", body)
        assert r.status == 400 and msg in _data(r)["error"]


def test_hard_gated_ticket_cannot_be_opened_through_the_api(app: CryptoWebApp) -> None:
    _get(app, "/crypto/api/overview")
    t = _data(_post(app, "/crypto/api/stage", {"playbook_id": "xsect_momentum", "coin": "AAA", "leverage": 10}))
    assert any(g["code"] == "LIQ_TRAP" and g["hard"] for g in t["gates"])
    r = _post(app, "/crypto/api/paper/open", {"ticket_id": t["ticket_id"], "reason": "yolo"})
    assert r.status == 400 and "cannot be overridden" in _data(r)["error"]


def test_simulate_endpoint_returns_mirror_models_and_validates_inputs(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    before = _data(_get(app, "/crypto/api/overview"))["snapshot"]["shadow"]["total"]
    px = env["client"].assets["ETH"].mark_px
    r = _post(app, "/crypto/api/simulate", {
        "coin": "ETH", "side": "long", "compare_both": True,
        "stop_px": px * 0.95, "target_px": px * 1.10, "hold_hours": 72,
        "view_drift_pct": 0.04, "view_vol_mult": 1.1,
    })
    assert r.status == 200
    d = _data(r)
    assert d["coin"] == "ETH" and d["primary"]["plan"]["side"] == "long"
    assert d["mirror"]["plan"]["side"] == "short"
    assert d["compass"]["pillars"] and d["survival_frontier"]["rows"] and d["portfolio_stress"]["shocks"]
    assert "NaN" not in json.dumps(d) and "Infinity" not in json.dumps(d)
    # Read-only: must never touch the forward shadow sample
    assert _data(_get(app, "/crypto/api/overview"))["snapshot"]["shadow"]["total"] == before
    # Security & input validation
    assert _post(app, "/crypto/api/simulate", {"coin": "ETH"}, HOST).status == 403
    for bad in (
        {"coin": "ETH", "side": "up"},
        {"coin": "ETH", "side": "long", "stop_px": px * 1.05},
        {"coin": "ETH", "view_vol_mult": 0},
        {"coin": "NOPE_COIN"},
    ):
        assert _post(app, "/crypto/api/simulate", bad).status == 400


def test_simulate_includes_open_paper_position_in_btc_stress(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    _get(app, "/crypto/api/overview")
    px = env["client"].assets["ETH"].mark_px
    tk = _data(_post(app, "/crypto/api/stage-manual", {
        "coin": "ETH", "side": "long", "stop_px": px * 0.94, "order_mode": "taker",
    }))
    _post(app, "/crypto/api/paper/open", {"ticket_id": tk["ticket_id"], "reason": "stress test"})
    sim = _data(_post(app, "/crypto/api/simulate", {
        "coin": "BTC", "side": "long", "stop_pct": 0.05, "hold_hours": 72,
    }))
    assert sim["portfolio_stress"]["existing_positions_count"] == 1
    assert sim["portfolio_stress"]["candidate_btc_beta"] == pytest.approx(1.0)


# ── Settings ──────────────────────────────────────────────────────────────

def test_settings_save_validate_and_refuse_secrets(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    r = _post(app, "/crypto/api/profile", {"bankroll_usd": 5000, "risk_per_trade_pct": 1.5, "hl_fee_tier": 2})
    assert r.status == 200
    p = load_crypto_profile(env["profile_path"])
    assert (p.bankroll_usd, p.risk_per_trade_pct, p.hl_fee_tier) == (5000.0, 1.5, 2)
    addr = "0xAbCdEf0123456789aBcDeF0123456789AbCdEf01"
    assert _post(app, "/crypto/api/profile", {"hl_wallet_address": addr}).status == 200
    assert load_crypto_profile(env["profile_path"]).hl_wallet_address == addr
    for bad in ({"hl_wallet_address": "0x" + "1a" * 32}, {"private_key": "x"}, {"nope": 1}, {"bankroll_usd": "abc"}):
        assert _post(app, "/crypto/api/profile", bad).status == 400
    assert load_crypto_profile(env["profile_path"]).hl_wallet_address == addr
    assert _post(app, "/crypto/api/profile", {"hl_wallet_address": ""}).status == 200
    assert load_crypto_profile(env["profile_path"]).hl_wallet_address is None


# ── Payload helpers ───────────────────────────────────────────────────────

def test_clean_turns_every_non_finite_number_into_null() -> None:
    import numpy as np

    out = clean({"a": float("inf"), "b": [float("nan"), np.float64(2.5), np.int64(3)], "c": (1, None, True)})
    assert out == {"a": None, "b": [None, 2.5, 3], "c": [1, None, True]}


def test_every_hard_gate_has_a_plain_language_explanation() -> None:
    assert not [g for g in HARD_GATES if g not in GATE_TEXT]
    row = gate_rows(("SLOW_BREAKEVEN (232.8h > 168h cap)", "LIQ_TRAP"))
    assert row[0]["code"] == "SLOW_BREAKEVEN" and row[1]["hard"] is True


def test_scoreboard_lists_all_four_playbooks_even_before_any_test(app: CryptoWebApp) -> None:
    rows = _data(_get(app, "/crypto/api/overview"))["snapshot"]["scoreboard"]
    assert [r["playbook_id"] for r in rows] == list(payload_mod.PLAYBOOK_ORDER)
    assert all(r["tested"] is False for r in rows)


# ── Page ──────────────────────────────────────────────────────────────────

def test_page_is_self_contained_and_carries_its_own_theme_key() -> None:
    assert "crypto-desk-theme" in CRYPTO_HTML and "desk-bloomberg-theme" not in CRYPTO_HTML
    assert not re.findall(r"""(?:src|href)=["']https?://""", CRYPTO_HTML)
    assert 'href="/desk"' in CRYPTO_HTML
    for tab in ("desk", "trade", "signals", "carry", "book", "lab", "odds", "levels"):
        assert f'id="tab-{tab}"' in CRYPTO_HTML
    assert "/crypto/api/simulate" in CRYPTO_HTML or "'simulate'" in CRYPTO_HTML
    assert "data-sim" in CRYPTO_HTML and "placeLadderLabels" in CRYPTO_HTML


def test_page_escapes_every_server_string_it_inserts() -> None:
    """Titles and rationales come from third-party APIs; only esc()/number formatters may reach innerHTML."""
    script = CRYPTO_HTML.split("<script>", 1)[1]
    raw = re.findall(r"\$\{(?:s|r|o|v|t|p|w|g|a|e|x)\.(?:title|rationale|coin|note|reason|text|detail|tier_note|name)\}", script)
    assert raw == []


def test_page_script_parses_when_node_is_available(tmp_path: Any) -> None:
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js = tmp_path / "page.js"
    js.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    res = subprocess.run([node, "--check", str(js)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


# ── Server integration ────────────────────────────────────────────────────

def test_tfsa_terminal_links_to_the_crypto_desk() -> None:
    from src.web_terminal import TERMINAL_HTML

    assert 'href="/crypto"' in TERMINAL_HTML


def test_stdlib_server_routes_crypto_and_keeps_the_tfsa_desk(app: CryptoWebApp, monkeypatch: pytest.MonkeyPatch) -> None:
    import socket

    from src import web_terminal

    monkeypatch.setattr(web_mod, "get_app", lambda: app)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    threading.Thread(target=web_terminal.serve_web_terminal, kwargs={"port": port}, daemon=True).start()
    base = f"http://127.0.0.1:{port}"

    def fetch(path: str, data: Optional[bytes] = None, headers: Optional[Dict[str, str]] = None) -> Any:
        req = urllib.request.Request(base + path, data=data, headers=headers or {})
        for _ in range(50):
            try:
                with urllib.request.urlopen(req, timeout=20) as resp:
                    return resp.status, resp.read()
            except urllib.error.HTTPError as exc:
                return exc.code, exc.read()
            except urllib.error.URLError:
                threading.Event().wait(0.1)
        raise AssertionError("server did not start")

    assert fetch("/health") == (200, b'{"status":"ok"}')
    status, body = fetch("/crypto")
    assert status == 200 and b"crypto-desk-theme" in body
    assert fetch("/desk")[0] == 200
    assert json.loads(fetch("/crypto/api/overview")[1])["snapshot"]["signals"]
    assert fetch("/crypto/api/refresh", b"{}", {"Content-Type": "application/json"})[0] == 403
    ok = fetch("/crypto/api/refresh", b"{}", {"Content-Type": "application/json", "X-Crypto-Desk": "1"})
    assert ok[0] == 200


def test_page_response_forbids_framing_and_foreign_content(app: CryptoWebApp) -> None:
    csp = _get(app, "/crypto").headers["Content-Security-Policy"]
    assert "default-src 'none'" in csp and "frame-ancestors 'none'" in csp and "connect-src 'self'" in csp


def test_levels_routes_return_screen_status_and_require_csrf_for_resweep(app: CryptoWebApp, env: Dict[str, Any]) -> None:  # noqa: F811
    from tests.crypto_desk.test_levels_live import wire

    wire(env)
    st = _data(_get(app, "/crypto/api/levels-status"))
    assert st["status"] == "idle"
    res = _data(_get(app, "/crypto/api/levels/aaa"))
    assert res["coin"] == "AAA" and res["levels"] and res["liq"]["status"] == "ready"
    assert _post(app, "/crypto/api/levels-map", {}, HOST).status == 403
    ok = _post(app, "/crypto/api/levels-map", {}, WRITE)
    assert ok.status == 200 and _data(ok)["started"] is True
    sw = _data(_get(app, "/crypto/api/sweeps?coins=AAA"))
    assert sw["coins_scanned"] == ["AAA"] and isinstance(sw["setups"], list)
    assert "gexCard" in CRYPTO_HTML and "intradayOddsCard" in CRYPTO_HTML and "microFlowStrip" in CRYPTO_HTML
