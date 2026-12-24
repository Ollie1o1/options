"""Consistency & syntax guards for the unified web cockpit chrome across /now, /decide, /desk, /crypto, and /guide."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.guide_page import GUIDE_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.now_desk.ui import NOW_HTML
from src.web_chrome import SHARED_DENSITY_KEY, SHARED_THEME_KEY, UI_KIT_JS, theme_js
from src.web_terminal import TERMINAL_HTML

ALL_PAGES = (
    ("now", NOW_HTML),
    ("decide", DECIDE_HTML),
    ("desk", TERMINAL_HTML),
    ("crypto", CRYPTO_HTML),
    ("guide", GUIDE_HTML),
)


def test_all_pages_share_unified_chrome_theme_and_sizing() -> None:
    for name, html in ALL_PAGES:
        for placeholder in ("/*SHARED_CSS*/", "/*THEME_JS*/", "/*UI_KIT_JS*/", "/*FAN_CSS*/", "/*FAN_JS*/"):
            assert placeholder not in html, f"Unreplaced placeholder {placeholder} in {name}"
        assert not re.findall(r"""(?:src|href)=["']https?://""", html), f"External asset URL in {name}"
        assert "--page-max: 1500px;" in html, f"Missing unified container max-width in {name}"
        assert 'class="app-header"' in html, f"Missing unified header in {name}"
        assert 'class="switch"' in html, f"Missing unified desk switcher in {name}"
        assert 'class="tabs"' in html, f"Missing unified tab bar in {name}"
        assert 'id="cmd-dlg"' in html, f"Missing command palette dialog in {name}"
        assert 'id="b-cmd"' in html, f"Missing command palette trigger button in {name}"
        assert 'id="b-density"' in html, f"Missing density toggle button in {name}"
        assert SHARED_THEME_KEY in html, f"Missing shared theme key in {name}"
        assert SHARED_DENSITY_KEY in html, f"Missing shared density key in {name}"
        assert "['dark', 'quant_desk', 'paper']" in html, f"Theme list diverged in {name}"
        for fn in ("toggleDensity", "sparkSvg", "wireSortableTables", "showHudToast", "hudTip"):
            assert fn in html, f"Missing shared UI kit helper {fn} in {name}"
        assert html.count("<script>") == 1 and html.count("</script>") == 1, f"Expected single <script> in {name}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_all_page_scripts_parse_cleanly_in_node(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    for name, html in ALL_PAGES:
        script = html.split("<script>", 1)[1].split("</script>", 1)[0]
        js_file = tmp_path / f"{name}.js"
        js_file.write_text(script, encoding="utf-8")
        res = subprocess.run([node, "--check", str(js_file)], capture_output=True, text=True)
        assert res.returncode == 0, f"{name} JS syntax error:\n{res.stderr}"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_theme_toggle_syncs_across_pages_via_shared_key(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    # Simulate toggling theme on Decide, then booting TFSA and Crypto with the same localStorage.
    harness = r"""
const store = {};
const localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
};
function runPage(code, fnName, callToggle) {
  const attrs = { 'data-theme': 'amber_crt' };
  const btn = { textContent: '' };
  const document = {
    documentElement: {
      getAttribute: k => attrs[k] || null,
      setAttribute: (k, v) => { attrs[k] = String(v); },
    },
    getElementById: () => btn,
  };
  const window = { addEventListener() {} };
  const runner = new Function('localStorage', 'document', 'window', code + (callToggle ? `\n${fnName}();` : '') + '\nreturn { theme: document.documentElement.getAttribute("data-theme"), label: document.getElementById("b-theme").textContent };');
  return runner(localStorage, document, window);
}
const decideCode = """ + json.dumps(theme_js("decision-hub-theme")) + r""";
const deskCode = """ + json.dumps(theme_js("desk-bloomberg-theme", fn_name="cycleTheme")) + r""";
const cryptoCode = """ + json.dumps(theme_js("crypto-desk-theme")) + r""";

const d1 = runPage(decideCode, 'theme', true);   // dark -> quant_desk
const t1 = runPage(deskCode, 'cycleTheme', false); // reads quant_desk
const c1 = runPage(cryptoCode, 'theme', true);   // quant_desk -> paper
const d2 = runPage(decideCode, 'theme', false);  // reads paper
console.log(JSON.stringify({ d1, t1, c1, d2, store }));
"""
    js_file = tmp_path / "sync.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(res.stdout)
    assert out["d1"]["theme"] == "quant_desk"
    assert out["t1"]["theme"] == "quant_desk"
    assert out["c1"]["theme"] == "paper"
    assert out["d2"]["theme"] == "paper"
    assert out["store"][SHARED_THEME_KEY] == "paper"


@pytest.mark.skipif(shutil.which("node") is None, reason="node not installed")
def test_ui_kit_density_sync_sparklines_vix_and_chips(tmp_path: Path) -> None:
    node = shutil.which("node")
    assert node is not None
    harness = r"""
const store = {};
const localStorage = {
  getItem: k => (k in store ? store[k] : null),
  setItem: (k, v) => { store[k] = String(v); },
};
function bootKit(toggle) {
  const attrs = {};
  const btn = { textContent: '' };
  const toast = { textContent: '', className: '', classList: { remove() {} }, setAttribute() {} };
  const document = {
    readyState: 'complete',
    documentElement: {
      getAttribute: k => attrs[k] || null,
      setAttribute: (k, v) => { attrs[k] = String(v); },
    },
    body: { appendChild() {} },
    getElementById: id => id === 'b-density' ? btn : (id === 'hud-toast' ? toast : null),
    createElement: () => toast,
    querySelectorAll: () => [],
    addEventListener() {},
  };
  const window = { addEventListener() {}, innerWidth: 1400, innerHeight: 900 };
  const fn = new Function('localStorage', 'document', 'window', 'setTimeout', 'clearTimeout', """ + json.dumps(UI_KIT_JS) + r""" + (toggle ? '\ntoggleDensity();' : '') + '\nreturn { density: document.documentElement.getAttribute("data-density"), label: document.getElementById("b-density").textContent, spark: sparkSvg([100, 102, 101, 106]), vix: vixCurveSvg({vix9d:14.2, vix:16.0, vix3m:18.5, vix6m:19.8}, "CONTANGO"), chips: metricChipsHtml("Sharpe 1.19 · PF 1.85 · 74% (n=52) · 12-1m +18.4%") };');
  return fn(localStorage, document, window, () => 0, () => {});
}
const p1 = bootKit(true);   // comfortable -> compact
const p2 = bootKit(false);  // reads compact from shared localStorage
console.log(JSON.stringify({ p1, p2, store }));
"""
    js_file = tmp_path / "uikit.js"
    js_file.write_text(harness, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, encoding="utf-8", check=True)
    out = json.loads(res.stdout)
    assert out["p1"]["density"] == "compact"
    assert out["p2"]["density"] == "compact"
    assert out["store"][SHARED_DENSITY_KEY] == "compact"
    assert "<svg" in out["p1"]["spark"] and "<polyline" in out["p1"]["spark"]
    assert "<svg" in out["p1"]["vix"] and "14.2" in out["p1"]["vix"] and "19.8" in out["p1"]["vix"]
    assert "Sharpe" in out["p1"]["chips"] and "1.19" in out["p1"]["chips"] and "PF" in out["p1"]["chips"]
