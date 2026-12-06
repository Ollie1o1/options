"""Unit tests for the static interactive web demo exporter and client-side Black-Scholes engine."""
from __future__ import annotations

import json
import math
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from scripts.export_web_demo import ENGINE_SRC, _clean_obj, _sanitize_desk_overview, rewrite_demo_html
from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.guide_page import GUIDE_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.web_terminal import TERMINAL_HTML


def test_rewrite_demo_html_rewrites_all_pages_cleanly() -> None:
    for name, raw in (
        ("decide", DECIDE_HTML),
        ("desk", TERMINAL_HTML),
        ("crypto", CRYPTO_HTML),
        ("guide", GUIDE_HTML),
    ):
        out = rewrite_demo_html(raw, page_name=name, snapshot_date="2026-12-04")
        assert 'src="./demo-engine.js"' in out
        assert "INTERACTIVE DEMO" in out
        assert "2026-12-04" in out
        assert 'href="/decide"' not in out
        assert 'href="/desk"' not in out
        assert 'href="/crypto"' not in out
        assert 'href="/guide' not in out
        assert "location.href = '/decide'" not in out
        assert "location.href = '/desk'" not in out
        assert "location.href = '/crypto'" not in out
        assert not re.findall(r"""(?:src|href)=["']https?://""", out), f"External asset URL in {name}"


def test_clean_obj_scrubs_local_paths_and_nonfinite_floats() -> None:
    dirty = {
        "path": r"C:\Users\Alice\desktop\secret.db failed",
        "unix": "/Users/alice/private/key.pem",
        "bad_nan": float("nan"),
        "bad_inf": float("inf"),
        "good": 42.123456789,
    }
    cleaned = _clean_obj(dirty)
    assert "Alice" not in cleaned["path"]
    assert "alice" not in cleaned["unix"]
    assert "<local>" in cleaned["path"]
    assert cleaned["bad_nan"] is None
    assert cleaned["bad_inf"] is None
    assert abs(cleaned["good"] - 42.123457) < 1e-6


def test_sanitize_desk_overview_removes_personal_holdings() -> None:
    raw = {
        "profile": {"tfsa_usd": 999999.0, "core_holdings": {"SPY": 500}},
        "book": {"equity_picks": [{"pick_id": 1, "ticker": "NVDA"}]},
        "portfolio_heat": {"open_options": [{"entry_id": 1, "ticker": "SPY"}], "total_heat_usd": 1200.0},
        "attribution": {"strategy_edge": {"pnl_usd": 4500.0, "trades": 12}},
        "tfsa_safety": {"trades_ytd": 42},
    }
    san = _sanitize_desk_overview(raw)
    assert san["profile"]["tfsa_usd"] == 15000.0
    assert san["profile"]["core_holdings"] == {}
    assert san["book"]["equity_picks"] == []
    assert san["portfolio_heat"]["open_options"] == []
    assert san["portfolio_heat"]["total_heat_usd"] == 0.0
    assert san["tfsa_safety"]["trades_ytd"] == 0


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_demo_engine_js_syntax_and_black_scholes_parity(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    check = subprocess.run([node, "--check", str(ENGINE_SRC)], capture_output=True, text=True)
    assert check.returncode == 0, f"demo engine JS syntax error:\n{check.stderr}"

    # Verify put-call parity and reference Black-Scholes pricing inside Node
    harness = f"""
const window = {{ addEventListener() {{}}, __DEMO_META: {{ page: 'desk', snapshotDate: '2026-12-04' }} }};
const location = {{ search: '', href: 'https://example.com/options-desk/desk.html' }};
const document = {{ addEventListener() {{}} }};
const sessionStorage = {{ getItem: () => null, setItem() {{}} }};
const localStorage = {{ getItem: () => null, setItem() {{}} }};
const fs = require('fs');
const code = fs.readFileSync({json.dumps(str(ENGINE_SRC))}, 'utf8');
new Function('window', 'location', 'document', 'sessionStorage', 'localStorage', code)(window, location, document, sessionStorage, localStorage);
const {{ normCdf, bsPrice, bsGreeks }} = window.__DEMO_BS;
const S = 100, K = 105, T = 0.5, r = 0.043, sig = 0.25;
const c = bsPrice('call', S, K, T, r, sig);
const p = bsPrice('put', S, K, T, r, sig);
const g = bsGreeks('call', S, K, T, r, sig);
console.log(JSON.stringify({{ c, p, rhs: S - K * Math.exp(-r * T), cdf0: normCdf(0), delta: g.delta, vega: g.vega1pct }}));
"""
    js_file = tmp_path / "bs_check.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, check=True)
    out = json.loads(res.stdout)
    assert abs(out["cdf0"] - 0.5) < 1e-6
    assert abs((out["c"] - out["p"]) - out["rhs"]) < 1e-4
    assert 0.35 < out["delta"] < 0.55
    assert out["vega"] > 0.20
    assert math.isfinite(out["c"]) and out["c"] > 5.0
