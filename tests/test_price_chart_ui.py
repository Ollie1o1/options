"""What the price charts draw on top of the prices (src/price_chart_ui.py), run in Node with a recording canvas.

The numbers here are made up. The base behaviour of `pcMount` is covered in tests/test_web_chrome_charts.py.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict

import pytest

from src.crypto_desk.ui.js_price_map import JS_PRICE_MAP
from src.price_chart_ui import PRICE_CHART_CSS, PRICE_CHART_JS
from src.web_chrome import UI_KIT_JS
from src.web_terminal import TERMINAL_HTML

_HARNESS = r"""
function mk(tag) {
  return { tagName: tag, children: [], parentNode: null, style: {}, _h: '', isConnected: true, classList: { add() {}, remove() {}, contains() { return false; } },
    appendChild(c) { c.parentNode = this; this.children.push(c); return c; }, set innerHTML(v) { this._h = String(v); this.children = []; }, get innerHTML() { return this._h; },
    setAttribute() {}, getAttribute() { return null; }, addEventListener() {}, querySelector() { return null; } };
}
const byId = {}, ids = id => (byId[id] = byId[id] || mk('DIV'));
const document = { documentElement: mk('HTML'), head: mk('HEAD'), body: mk('BODY'), createElement: mk, getElementById: ids, querySelectorAll: () => [], addEventListener() {} };
let PLOT = 800, HEIGHT = 300, LO = 80, HI = 140, visible = null;
const charts = [];
const LC = { ColorType: { Solid: 's' }, CrosshairMode: { Normal: 0 }, LineStyle: { Solid: 0, Dotted: 1, Dashed: 2 }, CandlestickSeries: 'candles', LineSeries: 'line', AreaSeries: 'area', HistogramSeries: 'volume',
  createChart(node, opts) {
    const c = { opts, series: [], ranges: [] };
    Object.assign(c, {
      addSeries(def, o, pane) { const s = { def, o, pane, prims: [], setData(d) { s.data = d; }, applyOptions(x) { Object.assign(s.o, x); }, createPriceLine: p => p, removePriceLine() {},
        attachPrimitive(p) { s.prims.push(p); p.attached({ requestUpdate() {} }); }, priceScale: () => ({ applyOptions() {} }),
        priceToCoordinate: p => (HI - p) / (HI - LO) * HEIGHT, coordinateToPrice: y => HI - y / HEIGHT * (HI - LO) }; c.series.push(s); return s; },
      removeSeries(s) { c.series = c.series.filter(x => x !== s); }, panes: () => [{ setStretchFactor() {} }, { setStretchFactor() {} }],
      timeScale: () => ({ width: () => PLOT, fitContent() { c.ranges.push('fit'); }, setVisibleLogicalRange(r) { visible = r; c.ranges.push(r); }, getVisibleLogicalRange: () => visible, subscribeSizeChange(f) { c.resize = f; },
        logicalToCoordinate: i => (i - visible.from) / (visible.to - visible.from) * PLOT }),
      subscribeCrosshairMove(f) { c.cross = f; }, subscribeClick(f) { c.click = f; }, applyOptions(o) { if (o.timeScale && 'rightOffset' in o.timeScale) visible = { from: 0, to: 10 }; c.recoloured = o.layout.textColor; }, remove() {} });
    charts.push(c); return c;
  } };
let themed = null; class MutationObserver { constructor(f) { themed = f; } observe() {} }
const window = { LightweightCharts: LC, addEventListener() {}, innerWidth: 1400, getComputedStyle: () => ({ getPropertyValue: () => '' }) };
const localStorage = { getItem: () => null, setItem() {} };
function paint(chart) {   // draws our layer on a canvas that writes down every word, shape and box
  const rec = { text: [], rect: [], ops: 0 };
  const ctx = new Proxy({ measureText: s => ({ width: String(s).length * 6 }), fillText(s, x, y) { rec.text.push({ s: String(s), x, y, font: this.font }); }, fillRect(x, y, w, h) { rec.rect.push({ x, y, w, h, fill: this.fillStyle }); } },
    { get: (t, k) => (k in t ? t[k] : () => { rec.ops++; }), set: (t, k, v) => { t[k] = v; return true; } });
  chart.series[0].prims[0].paneViews().forEach(v => v.renderer().draw({ useMediaCoordinateSpace: f => f({ context: ctx, mediaSize: { width: PLOT, height: HEIGHT } }) }));
  return rec;
}
const kit = new Function('localStorage', 'document', 'window', 'setTimeout', 'clearTimeout', 'MutationObserver', KIT + '\nreturn { pcMount, pcZoom, pcBigMoves, pcSkeleton, pcKey, _pcBig, _pcTick, _pcBusy };')(localStorage, document, window, () => 0, () => {}, MutationObserver);
const DAY = 86400, T0 = 1700006400, bars = n => Array.from({ length: n }, (_, i) => ({ time: T0 + i * DAY, open: 100, high: 103, low: 98, close: 101 }));
const out = {}, last = () => charts[charts.length - 1];
const mark = (price, label, extra) => Object.assign({ price, label, tone: 'good', shape: 'dot', prio: 50 }, extra || {});
const names = rec => rec.text.filter(t => /^[a-z]/i.test(t.s) && t.s !== 'Volume');

// 1. volume sits in its own strip, a missing value stays a gap, and a bar at twice the usual stands out
const vol = Array.from({ length: 30 }, (_, i) => ({ value: i === 5 ? null : i === 29 ? 250 : 100 }));
kit.pcMount('v', 'v', { kind: 'candles', data: bars(30), volume: vol });
const vs = last().series.find(s => s.def === 'volume');
out.volume = { pane: vs.pane, gap: Object.keys(vs.data[5]), usual: vs.data[28].color, busy: vs.data[29].color, value: vs.data[29].value };
kit.pcMount('v0', 'v0', { kind: 'candles', data: bars(5), volume: bars(5).map(() => ({ value: undefined })) });
out.noVolume = last().series.some(s => s.def === 'volume');

// 2. names: crowded ones are pushed apart, those out of view become at most two arrows each way, price order is kept
const crowd = [mark(110, 'one'), mark(110.1, 'two'), mark(110.2, 'three'), mark(109.9, 'four'), mark(200, 'far top', { prio: 90 }), mark(180, 'top b'), mark(170, 'top c'), mark(20, 'far low'), mark(null, 'no price'), mark(NaN, 'bad price')];
kit.pcMount('n', 'n', { kind: 'candles', data: bars(60), marks: crowd, initialBars: 40 });
let rec = paint(last()), nm = names(rec);
out.names = nm.map(t => t.s); out.ys = nm.map(t => t.y).sort((a, b) => a - b);
out.order = nm.slice().sort((a, b) => a.y - b.y).map(t => t.s);
out.range = last().ranges[last().ranges.length - 1]; out.count = 60;
// the last bar stays left of the names
out.lastBarX = (59 - visible.from) / (visible.to - visible.from) * PLOT;

// 3. the range ahead: drawn after the last bar, and it widens the scale only while the last bar is in view
const ahead = [1, 2, 3].map(k => ({ bars: k, label: `In ${k} days`, lo50: 100 - k, hi50: 102 + k, lo80: 100 - 3 * k, hi80: 102 + 3 * k }));
kit.pcMount('a', 'a', { kind: 'candles', data: bars(40), ahead, marks: [mark(105, 'level', { detail: 'Said here.' })] });
const auto = () => last().series[0].o.autoscaleInfoProvider(() => ({ priceRange: { minValue: 98, maxValue: 103 } })).priceRange;
out.autoLive = auto(); const keep = visible; visible = { from: 0, to: 20 }; out.autoPast = auto(); visible = keep;
last().cross({ logical: 41, point: { x: 10, y: 5 }, seriesData: new Map() });
const read = () => byId.a.children[0].children[0].innerHTML;
out.readAhead = read();
paint(last()); last().cross({ logical: 10, time: T0 + 10 * DAY, point: { x: 10, y: (140 - 105) / 60 * 300 }, seriesData: new Map([[last().series[0], bars(40)[10]]]) });
out.readNear = read();
kit.pcMount('bad', 'bad', { kind: 'candles', data: bars(5), ahead: [{ bars: 1, lo50: 99, hi50: null, lo80: 97, hi80: 105 }] });
out.badAhead = !!last().series[0].o.autoscaleInfoProvider;

// 4. a view the user has not moved follows a resize; words are escaped
kit.pcMount('x', 'x', { kind: 'candles', data: bars(40), marks: [mark(105, 'level')], status: '<b>old</b>' });
const before = last().ranges.length; PLOT = 300; last().resize(); out.refit = last().ranges.length - before;
rec = paint(last()); out.phone = rec.text.map(t => t.s); PLOT = 800;
out.status = byId.x.children[0].children[0].innerHTML;

visible = { from: 7, to: 33 }; themed([]); out.themeView = visible; out.recoloured = !!last().recoloured;

// 4b. the page's zoom buttons: all, back to recent, and a new chart opened on "all"
const zoomed = zoom => { kit.pcMount('z', 'z', { kind: 'candles', data: bars(180), marks: [mark(105, 'level')], initialBars: 72, zoom }); return Math.round(visible.from); };
out.zoom = [zoomed('recent'), zoomed('fit'), zoomed('recent'), zoomed('fit'), zoomed('recent')];
visible = { from: 20, to: 60 }; out.zoomKept = zoomed('recent');
kit.pcMount('z2', 'z2', { kind: 'candles', data: bars(180), marks: [mark(105, 'level')], initialBars: 72, zoom: 'fit' }); out.zoomNew = Math.round(visible.from);

// 5. small helpers
const calm = Array.from({ length: 40 }, (_, i) => 100 + (i % 2)), jump = calm.slice(); jump[30] = 125;
out.moves = kit.pcBigMoves(jump, jump.map((_, i) => T0 + i * DAY), 30).map(m => [m.i, m.up, m.text]);
const longAgo = calm.concat(Array(320).fill(100)); longAgo[30] = 125;
out.oldMove = kit.pcBigMoves(longAgo, longAgo.map((_, i) => T0 + i * DAY), 359)[0].text;
out.noMoves = kit.pcBigMoves(calm, calm.map((_, i) => T0 + i * DAY), 30);
out.big = [kit._pcBig(1e9), kit._pcBig(44500), kit._pcBig(116.8e6), kit._pcBig(7)];
out.ticks = [kit._pcTick('2026-12-02', 2), kit._pcTick('2026-12-01', 1), kit._pcTick('2026-01-02', 0), kit._pcTick(1700006400, 3)];
out.short = kit._pcBusy([{ value: 1 }, { value: 9 }], 1);
kit.pcMount('l', 'l', { kind: 'candles', data: [], loading: 'Loading BTC prices…', height: 470 });
out.loading = [byId.l.style.height, byId.l.innerHTML];
out.key = kit.pcKey([['dot', 'var(--good)', 'a <b>']]);
console.log(JSON.stringify(out));
"""


def _node(script: str, folder: Path) -> Dict[str, Any]:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    js = folder / "run.js"
    js.write_text(script, encoding="utf-8")
    res = subprocess.run([node, str(js)], capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, res.stderr
    out: Dict[str, Any] = json.loads(res.stdout)
    return out


@pytest.fixture(scope="module")
def drawn(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    return _node("const KIT = " + json.dumps(PRICE_CHART_JS) + ";\n" + _HARNESS, tmp_path_factory.mktemp("kit"))


def test_the_kit_is_part_of_every_page_once_and_respects_reduced_motion() -> None:
    assert UI_KIT_JS.count("function pcMount(") == 1 and PRICE_CHART_JS in UI_KIT_JS
    assert "prefers-reduced-motion" in PRICE_CHART_CSS and "prefers-reduced-motion" in PRICE_CHART_JS


def test_volume_has_its_own_strip_and_a_missing_value_stays_a_gap(drawn: Dict[str, Any]) -> None:
    v = drawn["volume"]
    assert v["pane"] == 1 and v["gap"] == ["time"] and v["value"] == 250
    assert v["busy"] != v["usual"]
    assert drawn["noVolume"] is False
    assert drawn["short"] is None, "two bars are too few to say what is usual"


def test_names_never_overlap_and_a_mark_without_a_price_is_not_drawn(drawn: Dict[str, Any]) -> None:
    ys = drawn["ys"]
    assert all(b - a >= 16.9 for a, b in zip(ys, ys[1:])), ys
    assert ys[0] >= 0 and ys[-1] <= 300
    assert "no price" not in drawn["names"] and "bad price" not in drawn["names"]


def test_names_beyond_the_view_are_two_arrows_each_way_in_price_order(drawn: Dict[str, Any]) -> None:
    assert drawn["order"] == ["far top", "top c", "three", "two", "one", "four", "far low"]


def test_the_last_bar_stays_clear_of_the_names(drawn: Dict[str, Any]) -> None:
    assert drawn["lastBarX"] < 800 - 240


def test_the_range_ahead_widens_the_scale_only_while_the_last_bar_shows(drawn: Dict[str, Any]) -> None:
    assert drawn["autoLive"] == {"minValue": 91, "maxValue": 111}
    assert drawn["autoPast"] == {"minValue": 98, "maxValue": 103}
    assert drawn["badAhead"] is False, "a step with a missing edge is not a range"


def test_the_readout_names_the_range_or_the_level_under_the_cursor(drawn: Dict[str, Any]) -> None:
    assert "In 2 days" in drawn["readAhead"] and "<b>98</b> to <b>104</b>" in drawn["readAhead"]
    assert "level 105" in drawn["readNear"] and "Said here." in drawn["readNear"] and "Since then" in drawn["readNear"]


def test_a_resize_refits_and_a_narrow_chart_puts_the_price_under_the_name(drawn: Dict[str, Any]) -> None:
    assert drawn["refit"] == 1
    assert "level" in drawn["phone"] and "105" in drawn["phone"]
    assert "&lt;b&gt;old&lt;/b&gt;" in drawn["status"]


def test_a_theme_switch_keeps_the_view(drawn: Dict[str, Any]) -> None:
    assert drawn["themeView"] == {"from": 7, "to": 33} and drawn["recoloured"] is True


def test_the_zoom_buttons_go_both_ways_and_leave_a_moved_view_alone(drawn: Dict[str, Any]) -> None:
    recent, everything = 180 - 72, 0
    assert [abs(v) for v in drawn["zoom"]] == [recent, everything, recent, everything, recent]
    assert drawn["zoomKept"] == 20, "the same choice again on a repaint must not undo the user's own move"
    assert abs(drawn["zoomNew"]) == everything


def test_only_moves_far_outside_the_usual_day_are_named(drawn: Dict[str, Any]) -> None:
    assert [m[:2] for m in drawn["moves"]] == [[30, True], [31, False]]
    assert drawn["moves"][0][2].startswith("+24% on ")
    assert drawn["noMoves"] == []
    assert drawn["oldMove"] == "+24% on Dec 15, 2023", "a day from another year carries its year"


def test_small_words_and_the_loading_outline(drawn: Dict[str, Any]) -> None:
    assert drawn["big"] == ["1B", "44.5K", "116.8M", "7.00"]
    assert drawn["ticks"] == ["Dec 2", "Dec", "2026", "00:00"]
    assert drawn["loading"][0] == "470px" and "Loading BTC prices…" in drawn["loading"][1] and "pc-skel" in drawn["loading"][1]
    assert "a &lt;b&gt;" in drawn["key"]


# ── the coin chart: what each line is called ──────────────────────────────

_COIN = r"""
const ok = x => typeof x === 'number' && isFinite(x), esc = s => String(s), axp = v => '$' + Math.round(v), pct = (v, d = 1) => (v * 100).toFixed(d) + '%';
const kbig = v => '$' + (v / 1e6).toFixed(1) + 'M', pcKey = k => k.map(x => x[2]).join('|'), pcBigMoves = () => [], activePlanState = () => null;
const LV_IV_WORD = { '1d': 'daily', '1h': 'hourly', '15m': '15-minute' }, LV_INITIAL_BARS = { '1d': 72 };
const S = { levels: { iv: '1d', layers: { levels: true, liqs: true, avg: true, ahead: true } } };
MAP
const D = 86400, daily = Array.from({ length: 120 }, (_, i) => ({ t: i * D, o: 1, h: 1, l: 1, c: i + 1, v: 5 }));
const asof = (119 * D + 3600) * 1000;   // the 120th day is still forming
const r = { coin: 'BTC', price: 100, asof_ms: asof, chart: { daily }, odds: { label: 'checked' }, levels: [{ finding: 'DRAW' }, { finding: 'BREAKS' }],
  range_ahead: [1, 7].map(d => ({ days: d, lo50: 99, hi50: 101, lo80: 90, hi80: 110 })), liq: { map: { bins: [{ lo_px: 80, hi_px: 81, value_usd: 5e6 }] } } };
const line = (price, prio, title, pick, color) => ({ price, prio, title, pick, color });
const out = {};
out.draw = pmMark(line(110, 50, 'x', { kind: 'Level', label: 'round number', finding: 'DRAW', p_touch: 0.4 }), r);
out.breaks = pmMark(line(95, 50, 'x', { kind: 'Level', label: "yesterday's low", finding: 'BREAKS' }), r);
out.liqs = [pmMark(line(120, 60, 'x', { kind: 'Liq', label: 'short liquidations', usd: 82.1e6 }), r).label, pmMark(line(80, 60, 'x', { kind: 'Liq', label: 'long liquidations', usd: 9.4e6 }), r).label];
out.stop = pmMark(line(90, 96, 'STOP $90', null, 'var(--bad)'), r);
const a = pmAverage(daily, 100, asof);
out.avg = { n: a.length, first: a[0], last: a[a.length - 1] };
const day = priceMapSpec(r, daily, '1d', []); S.levels.iv = '1h';
const hour = priceMapSpec(r, [{ t: 119 * D, c: 100, v: 1 }], '1h', []), hourWords = lvChartLegend(r); S.levels.iv = '15m';
const quarter = priceMapSpec(r, [{ t: 119 * D, c: 100, v: 1 }], '15m', []), quarterWords = lvChartLegend(r); S.levels.iv = '1d';
out.today = day.overlays[0].data[119].value; out.yesterday = day.overlays[0].data[118].value;
out.ahead = [day.ahead.map(x => x.bars), hour.ahead.map(x => x.bars), quarter.ahead.length];
out.hourMark = hour.marks[0]; out.profile = day.profile;
out.words = [lvChartLegend(r), lvChartLegend({ ...r, coin: 'SOL', odds: { label: 'descriptive' } }), hourWords, quarterWords];
S.levels.layers.ahead = false; S.levels.layers.avg = false; S.levels.layers.liqs = false;
const off = priceMapSpec(r, daily, '1d', []); out.off = [off.ahead.length, off.overlays.length, off.profile.length, lvChartLegend(r)];
out.replay = pmReplayMarks([{ price: 5, title: 'STOP $5' }, { price: 6, title: 'DRAW round number' }, { price: 7, title: 'BREAKS low' }]).map(m => [m.label, m.shape]);
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def coin(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    return _node(_COIN.replace("MAP\n", JS_PRICE_MAP + "\n", 1), tmp_path_factory.mktemp("coin"))


def test_a_level_says_what_tests_found_in_words_and_shape(coin: Dict[str, Any]) -> None:
    assert (coin["draw"]["shape"], coin["draw"]["tone"], coin["draw"]["label"]) == ("dot", "good", "round number")
    assert "10.0% above the price now" in coin["draw"]["detail"] and "40% chance" in coin["draw"]["detail"]
    assert "reached more often than chance" in coin["draw"]["detail"]
    assert coin["breaks"]["shape"] == "diamond" and "gave way more often" in coin["breaks"]["detail"]
    assert coin["liqs"] == ["$82M forced buying", "$9.4M forced selling"]
    assert coin["stop"]["label"] == "Stop $90" and coin["stop"]["strong"] is True


def test_the_average_uses_finished_days_only(coin: Dict[str, Any]) -> None:
    assert coin["avg"] == {"n": 20, "first": {"t": 99 * 86400, "v": 50.5}, "last": {"t": 118 * 86400, "v": 69.5}}
    assert coin["today"] is None and coin["yesterday"] == 69.5
    assert coin["hourMark"]["label"] == "100-day average" and coin["hourMark"]["price"] == 69.5


def test_the_range_ahead_says_whether_it_was_tested(coin: Dict[str, Any]) -> None:
    assert coin["ahead"] == [[1, 7], [24], 0], "seven days on daily candles, one day on hourly, none below that"
    btc, sol, hourly, quarter = coin["words"]
    assert "passed its test on BTC and ETH" in btc and "in 7 days" in btc and "does not say which way" in btc
    assert "not tested on SOL" in sol and "passed" not in sol
    assert "not tested at 24 hours" in hourly and "Shaded area" not in quarter


def test_a_layer_switched_off_leaves_the_chart_and_its_key(coin: Dict[str, Any]) -> None:
    n_ahead, n_avg, n_profile, words = coin["off"]
    assert (n_ahead, n_avg, n_profile) == (0, 0, 0)
    assert "Shaded area" not in words and "100-day average" not in words and "closed by force" not in words
    assert coin["profile"] == [{"lo": 80, "hi": 81, "value": 5e6}]


def test_the_replay_chart_names_its_lines_and_hands_over_nothing_ahead(coin: Dict[str, Any]) -> None:
    from src.crypto_desk.ui.js_replay import JS_REPLAY

    assert coin["replay"] == [["Stop", "line"], ["round number", "dot"], ["low", "diamond"]]
    mount = JS_REPLAY.split("pcMount('rp-pc'", 1)[1].split("});", 1)[0]
    assert "ahead" not in mount and "volume" not in mount and "notes" not in mount


# ── the stock chart ───────────────────────────────────────────────────────

_STOCK = r"""
const esc = s => String(s), pcKey = k => k.map(x => x[2]).join('|'), pcBigMoves = () => [];
CARD
const dates = ['2026-12-21', '2026-12-22', '2026-12-23', '2026-12-24'], ph = { dates, close: [99, 98, 101, 100], high: [100, 100, 102, 101], low: [97, 97, 99, null], volume: [5, 6, 7, 8], high_52w: 120, low_52w: 70 };
const dos = { atm_iv: 20, chain_as_of: '2026-12-24', next_macro_event: 'CPI 2026-12-29 (5d)', earnings_date: '2027-02-10',
  supports: [{ label: '50d MA', level: 90 }, { label: '20d Low/52w Low', level: 95 }], resistances: [{ label: '52w High', level: 120.05 }] };
const out = {}, full = cardChartSpec({ dossier: dos }, ph, 63);
out.marks = full.marks.map(m => [m.label, m.price]); out.bars = full.ahead.length; out.last = full.ahead[full.ahead.length - 1]; out.future = full.future;
out.band = full.band[3]; out.words = cardChartWords({ dossier: dos }, full);
const bare = cardChartSpec({ dossier: { implied_move_1s_pct: 5 } }, { ...ph, high_52w: null, low_52w: null }, 63);
out.bare = [bare.ahead.length, bare.marks.length, cardChartWords({ dossier: {} }, bare)];
out.none = cardChartSpec({ dossier: dos }, { dates: [], close: [] }, 0);
out.days = [cardDaysTo('2026-12-24', '2026-12-29'), cardDaysTo('2026-12-24', '2026-12-20'), cardDayAhead('2026-12-24', 1)];
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def stock(tmp_path_factory: pytest.TempPathFactory) -> Dict[str, Any]:
    card = TERMINAL_HTML[TERMINAL_HTML.index("/* '20d High/52w High'"):TERMINAL_HTML.index("function setCardTimeframe(tf) {")]
    return _node(_STOCK.replace("CARD\n", card + "\n", 1), tmp_path_factory.mktemp("stock"))


def test_stock_marks_are_named_in_full_once_each(stock: Dict[str, Any]) -> None:
    assert stock["marks"] == [["52-week high", 120], ["52-week low", 70], ["20-day low", 95]]
    assert stock["band"] == {"hi": 101, "lo": None}, "a missing low stays missing"


def test_the_stock_range_comes_from_option_prices_or_is_not_drawn(stock: Dict[str, Any]) -> None:
    import math

    assert stock["bars"] == 21 and stock["last"]["label"] == "By 2027-01-22"
    s = 0.20 * math.sqrt(29 / 365)
    assert stock["last"]["hi50"] == pytest.approx(100 * math.exp(0.6745 * s))
    assert stock["last"]["lo80"] == pytest.approx(100 * math.exp(-1.2816 * s))
    assert "not a forecast" in stock["words"] and "2026-12-24" in stock["words"]
    n_ahead, n_marks, words = stock["bare"]
    assert n_ahead == 0 and n_marks == 0 and "no stored option prices" in words
    assert stock["none"] == {}


def test_known_dates_count_weekdays_and_stay_inside_the_range(stock: Dict[str, Any]) -> None:
    assert stock["future"] == [{"bars": 3, "label": "Inflation"}], "earnings in February is past the drawn range"
    assert stock["days"] == [3, 0, "2026-12-25"]
