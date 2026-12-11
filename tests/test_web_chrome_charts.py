"""The shared price-chart kit (pcMount in src/web_chrome.py), run in Node against a fake page and a fake chart library."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from src.crypto_desk.web_page import CRYPTO_HTML
from src.decision_hub.web_page import DECIDE_HTML
from src.web_chrome import SHARED_CSS, UI_KIT_JS
from src.web_terminal import TERMINAL_HTML
from src.web_vendor import LWC_URL


def test_the_kit_points_at_the_vendored_file_and_keeps_the_attribution() -> None:
    assert "function pcMount(" in UI_KIT_JS and "function pcDispose(" in UI_KIT_JS and "function pcLoad(" in UI_KIT_JS
    assert f"'{LWC_URL}'" in UI_KIT_JS and "__LWC_URL__" not in UI_KIT_JS
    assert "attributionLogo: true" in UI_KIT_JS
    assert ".pc-host" in SHARED_CSS and ".pc-read" in SHARED_CSS


@pytest.mark.parametrize("html", [CRYPTO_HTML, TERMINAL_HTML, DECIDE_HTML], ids=["crypto", "desk", "decide"])
def test_every_web_page_carries_the_kit(html: str) -> None:
    assert "function pcMount(" in html


_HARNESS = r"""
const vars = {'--panel': '#1a1f29', '--ink': '#dce3ee', '--muted': '#8b96a8', '--line': '#293140', '--good': '#4fd18b',
              '--bad': '#f2636b', '--amber': '#f5a623', '--crimson': '#f2636b', '--font-mono': 'monospace'};
const ROOT = mk('root'), byId = {};
function mk(id, tag) {
  const e = { id, tagName: tag || 'DIV', children: [], parentNode: null, style: {}, _html: '', attrs: {}, textContent: '',
    classList: { _s: new Set(), add(c) { this._s.add(c); }, remove(c) { this._s.delete(c); }, contains(c) { return this._s.has(c); } },
    get isConnected() { let p = this; while (p) { if (p === ROOT) return true; p = p.parentNode; } return false; },
    appendChild(c) { if (c.parentNode) c.parentNode.children = c.parentNode.children.filter(x => x !== c);
                     c.parentNode = this; this.children.push(c); return c; },
    set innerHTML(v) { this.children.forEach(c => { c.parentNode = null; }); this.children = []; this._html = String(v); },
    get innerHTML() { return this._html; },
    setAttribute(k, v) { this.attrs[k] = v; }, getAttribute(k) { return this.attrs[k] || null; },
    addEventListener() {}, querySelector() { return null; }, querySelectorAll() { return []; },
  };
  return e;
}
function host(id) { const h = mk(id); byId[id] = h; ROOT.appendChild(h); return h; }
function repaint(id) { const old = byId[id]; ROOT.children = ROOT.children.filter(x => x !== old); old.parentNode = null; return host(id); }
const head = mk('head'); ROOT.appendChild(head);
const docAttrs = {};
let observerCb = null;
class FakeObserver { constructor(cb) { observerCb = cb; } observe() {} disconnect() {} }
const document = {
  readyState: 'complete', head, body: mk('body'),
  documentElement: { getAttribute: k => docAttrs[k] || null, setAttribute: (k, v) => { docAttrs[k] = String(v); } },
  getElementById: id => (byId[id] && byId[id].isConnected) ? byId[id] : null,
  createElement: tag => mk(null, String(tag).toUpperCase()),
  querySelectorAll: () => [], addEventListener() {},
};
const timers = [];
const setTimeout = (fn, ms) => { timers.push({ fn, ms }); return timers.length; };
const clearTimeout = () => {};
function runTimers(maxMs) { const due = timers.splice(0).filter(t => { if (t.ms <= maxMs) return true; timers.push(t); return false; }); due.forEach(t => t.fn()); }
const log = { created: 0, removed: 0, setData: 0, fit: 0, ranges: [], applied: 0, charts: [] };
const LC = {
  ColorType: { Solid: 'solid' }, CrosshairMode: { Normal: 0 }, LineStyle: { Solid: 0, Dotted: 1, Dashed: 2 },
  CandlestickSeries: { type: 'Candlestick' }, LineSeries: { type: 'Line' },
  createChart(node, opts) {
    log.created++;
    const chart = { opts, series: [], removed: false,
      addSeries(def, o) { const s = { def, o, lines: [], data: null,
        setData(d) { log.setData++; s.data = d; }, createPriceLine(p) { s.lines.push(p); return p; },
        removePriceLine(l) { s.lines = s.lines.filter(x => x !== l); }, applyOptions(oo) { log.applied++; s.lastOpts = oo; },
        coordinateToPrice(y) { return 1000 + y; }, priceToCoordinate(px) { return px - 1000; } };
        chart.series.push(s); return s; },
      removeSeries(s) { chart.series = chart.series.filter(x => x !== s); },
      timeScale() { return { fitContent() { log.fit++; }, setVisibleLogicalRange(r) { log.ranges.push(r); } }; },
      subscribeCrosshairMove(fn) { chart.cross = fn; }, subscribeClick(fn) { chart.click = fn; },
      applyOptions(o) { log.applied++; chart.lastApplied = o; },
      remove() { log.removed++; chart.removed = true; } };
    log.charts.push(chart); return chart;
  },
};
const window = { addEventListener() {}, innerWidth: 1400, innerHeight: 900,
                 getComputedStyle: () => ({ getPropertyValue: n => vars[n] || '' }) };
const store = {};
const localStorage = { getItem: k => (k in store ? store[k] : null), setItem: (k, v) => { store[k] = String(v); } };
const kit = new Function('localStorage', 'document', 'window', 'setTimeout', 'clearTimeout', 'MutationObserver',
  KIT + '\nreturn { pcMount, pcDispose, pcLoad, pcZoom };')(localStorage, document, window, setTimeout, clearTimeout, FakeObserver);
const bars = n => Array.from({ length: n }, (_, i) => ({ time: 1700000000 + i * 86400, open: 10 + i, high: 12 + i, low: 9 + i, close: 11 + i }));
const spec = (n, extra) => Object.assign({ kind: 'candles', data: bars(n), height: 300,
  lines: [{ price: 12, color: 'var(--crimson)', title: 'Liq' }, { price: 9, color: '#123456', title: 'Stop', dash: 2 }] }, extra || {});
const out = {};
(async () => {
  // 1. library present: one chart, one setData, two price lines (CSS variables resolved to real colours)
  window.LightweightCharts = LC;
  host('h1');
  kit.pcMount('h1', 'k1', spec(3));
  const c1 = log.charts[0];
  out.first = { created: log.created, setData: log.setData, fit: log.fit, lines: c1.series[0].lines.map(l => [l.price, l.color, l.lineStyle]),
                upColor: c1.series[0].o.upColor, borderUp: c1.series[0].o.borderUpColor, attribution: c1.opts.layout.attributionLogo,
                hostClass: byId.h1.classList.contains('pc-host'), height: byId.h1.style.height };
  // 2. a repaint replaces the host: the chart moves, is not rebuilt, and data is not re-sent when unchanged
  const node = byId.h1.children[0];
  repaint('h1');
  kit.pcMount('h1', 'k1', spec(3));
  out.repaint = { created: log.created, setData: log.setData, attached: node.isConnected && byId.h1.children[0] === node,
                  lines: c1.series[0].lines.length };
  // 3. a new bar is sent, and the user's zoom is kept (no second fit)
  repaint('h1');
  kit.pcMount('h1', 'k1', spec(4));
  out.newBar = { setData: log.setData, fit: log.fit, last: c1.series[0].data[3].close };
  // 4. a second chart elsewhere; once the first host is gone for good the first chart is removed on the next sweep
  host('h2');
  kit.pcMount('h2', 'k2', spec(5));
  runTimers(5000);
  out.bothAlive = { removed: log.removed };
  ROOT.children = ROOT.children.filter(x => x !== byId.h1); byId.h1.parentNode = null;
  kit.pcMount('h2', 'k2', spec(5));
  runTimers(5000);
  out.afterGone = { removed: log.removed, firstRemoved: c1.removed };
  // 5. no bars: a plain message and no chart
  host('h3');
  const before = log.created;
  kit.pcMount('h3', 'k3', { kind: 'candles', data: [], empty: 'No price history for X.' });
  out.empty = { created: log.created - before, html: byId.h3.innerHTML };
  // 6. theme switch re-colours live charts
  vars['--panel'] = '#ffffff';
  const appliedBefore = log.applied;
  if (observerCb) observerCb([{ attributeName: 'data-theme' }]);
  out.theme = { observed: !!observerCb, applied: log.applied - appliedBefore, bg: log.charts[1].lastApplied && log.charts[1].lastApplied.layout.background.color };
  // 7. line charts with averages: null values become gaps, never filled
  host('h5');
  kit.pcMount('h5', 'k5', { kind: 'line', data: [{ time: '2026-01-02', value: 10 }, { time: '2026-01-03', value: 11 }],
    overlays: [{ name: 'SMA 50', color: '#999', data: [{ time: '2026-01-02', value: null }, { time: '2026-01-03', value: 10.5 }] }] });
  const c5 = log.charts[log.charts.length - 1];
  out.line = { series: c5.series.length, gap: c5.series[1].data[0], kept: c5.series[1].data[1] };
  // 9. a click on the chart hands the price under the cursor to the page; clicks off the plot are ignored
  const picked = [];
  const pickInfos = [];
  host('h6');
  kit.pcMount('h6', 'k6', spec(3, { onPick: (v, info) => { picked.push(v); pickInfos.push(info && info.y); } }));
  const c6 = log.charts[log.charts.length - 1];
  c6.click({ point: { x: 5, y: 50 } }); c6.click(null); c6.click({});
  out.pick = picked;
  out.pickInfoY = pickInfos;
  // 10. initialBars zooms recent candles cleanly, pcZoom toggles fit/recent, and scalePrices extends autoscale
  host('h8');
  kit.pcMount('h8', 'k8', spec(20, { initialBars: 8, rightOffset: 10, scalePrices: [5, 50] }));
  const c8 = log.charts[log.charts.length - 1];
  const auto = c8.series[0].o.autoscaleInfoProvider(() => ({ priceRange: { minValue: 10, maxValue: 30 } }));
  const fitBefore = log.fit;
  kit.pcZoom('k8', 'fit');
  out.zoom = { range: log.ranges[log.ranges.length - 1], fitDelta: log.fit - fitBefore, autoRange: auto.priceRange };
  // 8. library missing: a script tag is added once; on error the page shows an SVG of the closes instead
  delete window.LightweightCharts;
  const kit2 = new Function('localStorage', 'document', 'window', 'setTimeout', 'clearTimeout', 'MutationObserver',
    KIT + '\nreturn { pcMount, pcDispose, pcLoad };')(localStorage, document, window, setTimeout, clearTimeout, FakeObserver);
  host('h4');
  kit2.pcMount('h4', 'k4', spec(6));
  kit2.pcMount('h4', 'k4', spec(6));
  host('h7');
  kit2.pcMount('h7', 'k7', { kind: 'line', data: [{ time: '2026-01-02', value: 100 }, { time: '2026-01-03', value: null }, { time: '2026-01-04', value: 110 }] });
  const scripts = head.children.filter(c => c.tagName === 'SCRIPT');
  out.scripts = scripts.map(s => s.src);
  scripts[0].onerror();
  await kit2.pcLoad(); await Promise.resolve(); await Promise.resolve();
  out.fallback = byId.h4.innerHTML;
  out.fallbackGap = byId.h7.innerHTML;
  console.log(JSON.stringify(out));
})().catch(e => { console.error(e && e.stack || e); process.exit(1); });
"""


@pytest.fixture(scope="module")
def kit_run(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js_file: Path = tmp_path_factory.mktemp("pc") / "pc_kit.js"
    js_file.write_text("const KIT = " + json.dumps(UI_KIT_JS) + ";\n" + _HARNESS, encoding="utf-8")
    res = subprocess.run([node, str(js_file)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    out: Dict[str, Any] = json.loads(res.stdout)
    return out


def test_a_chart_is_built_once_with_resolved_colours_hollow_up_candles_and_the_attribution(kit_run: Dict[str, Any]) -> None:
    f = kit_run["first"]
    assert f["created"] == 1 and f["setData"] == 1 and f["fit"] == 1
    assert f["lines"] == [[12, "#f2636b", 0], [9, "#123456", 2]]
    assert f["upColor"] == "rgba(0,0,0,0)" and f["borderUp"] == "#4fd18b"
    assert f["attribution"] is True and f["hostClass"] is True and f["height"] == "300px"


def test_a_repaint_moves_the_chart_instead_of_rebuilding_it(kit_run: Dict[str, Any]) -> None:
    assert kit_run["repaint"] == {"created": 1, "setData": 1, "attached": True, "lines": 2}


def test_a_new_bar_is_sent_and_the_zoom_is_kept(kit_run: Dict[str, Any]) -> None:
    assert kit_run["newBar"] == {"setData": 2, "fit": 1, "last": 14}


def test_a_chart_whose_host_is_gone_is_removed_and_a_live_one_is_not(kit_run: Dict[str, Any]) -> None:
    assert kit_run["bothAlive"]["removed"] == 0
    assert kit_run["afterGone"] == {"removed": 1, "firstRemoved": True}


def test_no_bars_shows_the_message_and_builds_nothing(kit_run: Dict[str, Any]) -> None:
    assert kit_run["empty"]["created"] == 0 and "No price history for X." in kit_run["empty"]["html"]


def test_a_theme_switch_recolours_live_charts(kit_run: Dict[str, Any]) -> None:
    t = kit_run["theme"]
    assert t["observed"] is True and t["applied"] >= 1 and t["bg"] == "#ffffff"


def test_missing_values_in_an_average_stay_gaps(kit_run: Dict[str, Any]) -> None:
    ln = kit_run["line"]
    assert ln["series"] == 2 and ln["gap"] == {"time": "2026-01-02"} and ln["kept"] == {"time": "2026-01-03", "value": 10.5}


def test_without_the_library_the_page_falls_back_to_an_svg_line(kit_run: Dict[str, Any]) -> None:
    assert kit_run["scripts"] == [LWC_URL], "the file is requested once, however many charts ask"
    assert "<svg" in kit_run["fallback"] and "<polyline" in kit_run["fallback"]
    assert "Closes 100 to 110." in kit_run["fallbackGap"], "null gaps must not coerce to 0 in fallback SVG"


def test_a_click_on_the_chart_reports_the_price_under_the_cursor(kit_run: Dict[str, Any]) -> None:
    assert kit_run["pick"] == [1050]
    assert kit_run["pickInfoY"] == [50]


def test_initial_bars_zoom_and_scale_prices_extend_autoscale(kit_run: Dict[str, Any]) -> None:
    z = kit_run["zoom"]
    assert z["range"] == {"from": 12, "to": 30}
    assert z["fitDelta"] == 1
    assert z["autoRange"] == {"minValue": 5, "maxValue": 50}
