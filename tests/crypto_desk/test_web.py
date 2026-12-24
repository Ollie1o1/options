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
    assert 'href="/desk#tab=' in CRYPTO_HTML
    for tab in ("desk", "trade", "signals", "carry", "book", "lab", "odds", "levels", "coin"):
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

    assert 'href="/crypto#tab=' in TERMINAL_HTML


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
    assert "script-src 'self' 'unsafe-inline'" in csp, "must allow same-origin vendored chart script"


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


def test_tab8_cockpit_renders_cleanly_in_node_with_no_overlaps_or_nans(tmp_path: Any) -> None:
    """End-to-end Python -> JSON -> Node.js check for Tab 8 ladder, toggles, bento bar, SVGs, and inspector."""
    import shutil
    import subprocess

    import numpy as np
    import pandas as pd

    from src.crypto_desk import levels as lv
    from src.crypto_desk import levels_screen as ls
    from src.crypto_desk import liq_map as lm
    from src.crypto_desk import odds_model as om

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")

    today = 20_430
    now_ms = today * lv.DAY_MS + 14 * 3_600_000
    i = np.arange(260)
    close = 78_000.0 * np.exp(0.0010 * i) * (1.0 + 0.08 * np.sin(i * 2.0 * np.pi / 18.0))
    open_ = np.r_[close[0], close[:-1]]
    bars = lv.Bars(
        day=np.arange(today - 260, today, dtype=np.int64),
        open=open_, high=np.maximum(open_, close) * 1.018, low=np.minimum(open_, close) * 0.982, close=close,
    )
    price = float(close[-1])
    atr = float(lv.atr(bars.upto(today)) or price * 0.03)
    fit = om.GarchFit(0.08, 0.88, 0.0, 0.0009, 0.0009, np.array([-1.2, -0.6, 0.6, 1.2]), False, 1000)
    paths = om.simulate(fit, 7, n_paths=1000, seed=7)

    rng = np.random.default_rng(42)
    n_h = 20 * 24
    h_ts = np.array([now_ms - (n_h - k) * 3_600_000 for k in range(n_h)], dtype=np.int64)
    h_cl = price * np.exp(np.cumsum(rng.normal(0.0, 0.0055, size=n_h)))
    h_cl = h_cl * (price / float(h_cl[-1]))
    h_op = np.r_[h_cl[0], h_cl[:-1]]
    c1h = pd.DataFrame({
        "open_time_ms": h_ts, "open": h_op,
        "high": np.maximum(h_op, h_cl) * 1.003, "low": np.minimum(h_op, h_cl) * 0.997,
        "close": h_cl, "volume": rng.uniform(500.0, 2000.0, size=n_h),
    })

    positions = [
        lm.Position("BTC", True, 28e6, price - 1.2 * atr, entry_px=price * 1.03, unrealized_pnl=-700e3, leverage=6.0, cohort="whale"),
        lm.Position("BTC", False, 24e6, price + 1.1 * atr, entry_px=price * 0.97, unrealized_pnl=-650e3, leverage=8.0, cohort="active"),
    ]
    hlp_pos = [lm.Position("BTC", True, 12e6, None, entry_px=price * 0.99, unrealized_pnl=60e3, leverage=2.0, cohort="hlp")]
    lmap = lm.build_map("BTC", positions, price=price, atr=atr, oi_usd=400e6)
    pos = lm.build_positioning("BTC", positions, price=price, atr=atr, oi_usd=400e6, hlp_positions=hlp_pos, hlp_vaults_read=4)
    liq = {"status": "ready", "accounts": 1200, "accounts_read": 1190, "age_sec": 300, "map": lmap, "positioning": pos}

    exp_ms = now_ms + 36 * 3_600_000
    step = round(price * 0.025 / 500) * 500 or 2000
    base_k = round(price / step) * step
    chain = pd.DataFrame([
        {"strike": float(base_k + m * step), "type": kind, "mark_iv": 0.58,
         "open_interest": 2200.0 if (kind == "call" and m > 0) or (kind == "put" and m < 0) else 700.0,
         "expiration_timestamp_ms": exp_ms}
        for m in (-2, -1, 0, 1, 2) for kind in ("call", "put")
    ])
    walls = [
        {"px": price * 0.985, "side": "bid", "usd": 6e6, "classification": "structural_shelf"},
        {"px": price * 1.015, "side": "ask", "usd": 3e6, "classification": "concentrated_spoofable"},
    ]
    payload = clean(ls.build_screen(
        "BTC", bars, price=price, now_ms=now_ms, paths=paths, odds_evidence={"label": "checked"},
        liq=liq, walls=walls, equity_usd=20_000.0, risk_pct=1.0, max_leverage=40, leverage_cap=10.0,
        candles_1h=c1h, deribit_chain=chain, spot_px=price * 0.9985, funding_hourly=0.000045,
    ))
    sparse = clean(ls.build_screen(
        "kPEPE", bars, price=price, now_ms=now_ms, liq={"status": "reading", "progress": [200, 1200]},
    ))

    js_path = tmp_path / "page.js"
    js_path.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    data_path = tmp_path / "payloads.json"
    data_path.write_text(json.dumps({"btc": payload, "sparse": sparse}, allow_nan=False), encoding="utf-8")
    runner = tmp_path / "run.js"
    runner.write_text(r"""
const fs = require('fs');
const vm = require('vm');
const scriptSrc = fs.readFileSync(process.argv[2], 'utf8');
const { btc, sparse } = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({
  innerHTML: '', textContent: '', value: '', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop },
  setAttribute: noop, getAttribute: () => null, addEventListener: noop,
  querySelector: () => null, querySelectorAll: () => [], contains: () => false,
  closest: () => null, focus: noop, blur: noop, showModal: noop, close: noop, open: false,
});
const byId = {};
const ctx = {
  console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error,
  isFinite, isNaN, parseFloat, parseInt, encodeURIComponent, decodeURIComponent,
  setTimeout: () => 0, clearTimeout: noop, requestAnimationFrame: noop,
  innerWidth: 1440, innerHeight: 900,
  localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: {
    documentElement: { setAttribute: noop, getAttribute: () => 'dark' },
    body: { appendChild: noop }, activeElement: { tagName: 'BODY', blur: noop }, hidden: false,
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelectorAll: () => [], addEventListener: noop,
  },
  addEventListener: noop,
  fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }),
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(scriptSrc + '\n;globalThis.__S = S;', ctx);
const S = ctx.__S;

function checkClean(html, lbl) {
  for (const re of [/\bNaN\b/, /\bundefined\b/, /\bInfinity\b/, /\[object Object\]/]) {
    if (re.test(html)) throw new Error(`${lbl} matched ${re}`);
  }
}
function checkNoOverlap(svg, lbl) {
  const re = /<text([^>]*)>([\s\S]*?)<\/text>/g, boxes = [];
  let m;
  while ((m = re.exec(svg)) !== null) {
    const a = m[1], t = m[2].replace(/<[^>]+>/g, '').trim();
    const xm = a.match(/\bx="([^"]+)"/), ym = a.match(/\by="([^"]+)"/);
    if (!t || !xm || !ym) continue;
    const x = parseFloat(xm[1]), y = parseFloat(ym[1]);
    const anc = (a.match(/text-anchor="([^"]+)"/) || [])[1] || 'start';
    const fsM = a.match(/font-size:([0-9.]+)px/);
    const cw = fsM ? parseFloat(fsM[1]) * 0.58 : 6.2, fh = fsM ? parseFloat(fsM[1]) : 10.5;
    const w = t.length * cw;
    const x0 = anc === 'end' ? x - w : anc === 'middle' ? x - w / 2 : x;
    boxes.push({ t, x0, x1: x0 + w, y0: y - fh * 0.85, y1: y + fh * 0.15 });
  }
  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const a = boxes[i], b = boxes[j];
      if (Math.min(a.x1, b.x1) - Math.max(a.x0, b.x0) > 1 && Math.min(a.y1, b.y1) - Math.max(a.y0, b.y0) > 1) {
        throw new Error(`${lbl} overlap: "${a.t}" vs "${b.t}"`);
      }
    }
  }
}

S.levels.result = btc;
const chartHtml = ctx.levelsOut(S.levels);
checkClean(chartHtml, 'levelsOut(btc,chart)');
for (const tok of ['id="lv-pc"', 'data-lvview="chart"', 'data-lvview="ladder"', 'data-lviv="1d"', 'data-lviv="1h"', 'lv-bento', 'data-lvlayer="gex"', 'lv-clock', 'lv-liq-24', 'lv-dr-says', 'lv-dr-tested', 'UNTESTED', 'UNCHECKED']) {
  if (!chartHtml.includes(tok)) throw new Error('chart view missing ' + tok);
}
const lines = ctx.levelsChartLines(btc);
if (!lines.length || lines.some(l => !isFinite(l.price) || l.price <= 0)) throw new Error('bad levelsChartLines');
if (lines.filter(l => l.pick && l.pick.kind === 'Level').length > 6) throw new Error('too many level lines');
if (lines.filter(l => l.pick && l.pick.kind === 'Liq').length > 4) throw new Error('too many liq lines');
if (lines.filter(l => l.pick && l.pick.kind === 'Wall').length > 4) throw new Error('too many wall lines');
if (lines.filter(l => l.pick && l.pick.kind === 'Pain').length > 2) throw new Error('too many pain lines');
const firstPickable = lines.find(l => l.pick);
S.levels.pick = null;
ctx.lvChartPick(lines, firstPickable.price * 1.001);
if (!S.levels.pick || S.levels.pick.price !== firstPickable.price) throw new Error('lvChartPick did not pick nearby line');
S.levels.pick = null;
ctx.lvChartPick(lines, firstPickable.price * 2.5);
if (S.levels.pick !== null) throw new Error('lvChartPick picked far price');
S.levels.layers.liqs = false;
if (ctx.levelsChartLines(btc).some(l => l.pick && l.pick.kind === 'Liq')) throw new Error('liqs layer toggle ignored');
S.levels.layers.liqs = true;

S.levels.view = 'ladder';
const full = ctx.levelsOut(S.levels);
checkClean(full, 'levelsOut(btc)');
for (const tok of ['lv-bento', 'data-lvlayer="gex"', 'data-lvpick="0"', 'lv-clock', 'lv-liq-24', 'lv-dr-says', 'lv-dr-tested', 'UNTESTED', 'UNCHECKED']) {
  if (!full.includes(tok)) throw new Error('missing ' + tok);
}
for (const [nm, html] of [['gexCard', ctx.gexCard(btc)], ['positioningCard', ctx.positioningCard(btc)], ['levelsBento', ctx.levelsBento(btc)]]) {
  checkClean(html, nm);
  if (/--crimson|class="[^"]*\bliq\b/.test(html)) throw new Error('crimson misused in ' + nm);
}
checkNoOverlap(ctx.ladderSvg(btc), 'ladderSvg');
checkNoOverlap(ctx.gexProfileSvg(btc.gex), 'gexProfileSvg');
checkNoOverlap(ctx.intradayWhiskerSvg(btc.intraday_odds, btc.price), 'intradayWhiskerSvg');
checkNoOverlap(ctx.positioningBarsSvg(btc.positioning), 'positioningBarsSvg');
for (const k of ['levels', 'liqs', 'gex', 'pain', 'range24h', 'sweeps', 'walls']) {
  const s = ctx.ladderSvg(btc, { ...S.levels.layers, [k]: false });
  checkClean(s, 'toggle-' + k);
  checkNoOverlap(s, 'toggle-' + k);
}
const p0 = S.levels.pickItems[0];
const sd = p0.price < btc.price ? 'long' : 'short';
S.levels.pick = { ...p0, side: sd };
const insp = ctx.levelInspectorCard(btc);
checkClean(insp, 'inspector');
if (!insp.includes('Test in Trade Lab')) throw new Error('inspector missing Trade Lab CTA');

S.levels.pick = null;
S.levels.result = sparse;
S.levels.view = 'chart';
checkClean(ctx.levelsOut(S.levels), 'levelsOut(sparse,chart)');
S.levels.view = 'ladder';
checkClean(ctx.levelsOut(S.levels), 'levelsOut(sparse)');
checkNoOverlap(ctx.ladderSvg(sparse), 'ladderSvg(sparse)');
""", encoding="utf-8")

    res = subprocess.run([node, str(runner), str(js_path), str(data_path)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr or res.stdout



def test_server_launch_starts_the_levels_account_read_in_the_background() -> None:
    started: List[bool] = []
    queued: List[Any] = []

    class _Desk:
        def start_liq_sweep(self) -> bool:
            started.append(True)
            return True

    class _App:
        desk = _Desk()

    web_mod.warm_levels_map(app_factory=_App, run_async=queued.append)
    assert not started, "nothing runs on the launching thread"
    queued.pop()()
    assert started == [True]


def test_a_failed_launch_read_never_stops_the_server() -> None:
    def broken() -> Any:
        raise RuntimeError("no network")

    queued: List[Any] = []
    web_mod.warm_levels_map(app_factory=broken, run_async=queued.append)
    queued.pop()()  # swallowed: the Levels tab starts the read again when opened
