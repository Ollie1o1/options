"""Tab 8 trade card: default layers, the graded line list, the card, export and the Shift+S / Shift+T keys."""
from __future__ import annotations

import json
import shutil
import subprocess
from typing import Any

import numpy as np
import pandas as pd
import pytest

from src.crypto_desk import levels as lv
from src.crypto_desk import levels_screen as ls
from src.crypto_desk import plan_card as pc
from src.crypto_desk.payload import clean
from src.crypto_desk.web_page import CRYPTO_HTML

HOUR = 3_600_000


def test_default_layers_are_the_quiet_set():
    assert "layers:{ levels:true, liqs:true, avg:true, ahead:true, gex:false, pain:false, range24h:false, sweeps:true, walls:false }" in CRYPTO_HTML


def test_page_calls_the_plan_card_and_journal_routes():
    assert "'plan-card/'" in CRYPTO_HTML
    assert "plans/log" in CRYPTO_HTML
    assert "api('plans')" in CRYPTO_HTML
    assert 'id="lv-plan"' in CRYPTO_HTML
    assert 'id="book-plans-wrap"' in CRYPTO_HTML
    assert "'candles/'" in CRYPTO_HTML
    assert "'suggest/'" in CRYPTO_HTML


def _payloads() -> Any:
    today = 20_430
    now_ms = today * lv.DAY_MS + 14 * HOUR
    i = np.arange(260)
    close = 78_000.0 * np.exp(0.0010 * i) * (1.0 + 0.08 * np.sin(i * 2.0 * np.pi / 18.0))
    open_ = np.r_[close[0], close[:-1]]
    bars = lv.Bars(day=np.arange(today - 260, today, dtype=np.int64), open=open_,
                   high=np.maximum(open_, close) * 1.018, low=np.minimum(open_, close) * 0.982, close=close)
    price = float(close[-1])
    screen = clean(ls.build_screen("BTC", bars, price=price, now_ms=now_ms, liq={"status": "reading",
                                                                                 "progress": [10, 1200]}))
    rng = np.random.default_rng(3)
    n = 24 * 30
    h_cl = price * np.exp(np.cumsum(rng.normal(0, 0.006, n)))
    hourly = pd.DataFrame({"open_time_ms": now_ms - (n + 1) * HOUR + np.arange(n) * HOUR, "open": h_cl,
                           "high": h_cl, "low": h_cl, "close": h_cl})
    card = clean(pc.build_plan_card(pc.PlanInputs(coin="BTC", side="long", entry=price, stop=price * 0.99,
                                                  target=price * 1.03, hold_hours=24.0, target_key="line:equal_1h"),
                                    hourly=hourly, now_ms=now_ms,
                                    n_paths=1000))
    return screen, card


RUNNER = r"""
const fs = require('fs'); const vm = require('vm');
const src = fs.readFileSync(process.argv[2], 'utf8');
const { screen, card } = JSON.parse(fs.readFileSync(process.argv[3], 'utf8'));
const noop = () => {};
const fakeEl = () => ({ innerHTML: '', textContent: '', value: '', className: '', style: {}, dataset: {},
  classList: { toggle: noop, add: noop, remove: noop }, setAttribute: noop, getAttribute: () => null,
  addEventListener: noop, querySelector: () => null, querySelectorAll: () => [], contains: () => false,
  closest: () => null, focus: noop, blur: noop, showModal: noop, close: noop, open: false });
const byId = {};
const ctx = { console, Math, Date, Number, String, Array, Object, Boolean, RegExp, JSON, Error, isFinite, isNaN,
  parseFloat, parseInt, encodeURIComponent, decodeURIComponent, setTimeout: () => 0, clearTimeout: noop,
  requestAnimationFrame: noop, innerWidth: 1440, innerHeight: 900, localStorage: { getItem: () => null, setItem: noop },
  location: { hash: '', href: '' }, URLSearchParams,
  document: { documentElement: { setAttribute: noop, getAttribute: () => 'dark' }, body: { appendChild: noop },
    activeElement: { tagName: 'BODY', blur: noop }, hidden: false,
    getElementById: id => (byId[id] || (byId[id] = fakeEl())), createElement: () => fakeEl(),
    querySelectorAll: () => [], addEventListener: noop },
  addEventListener: noop, fetch: () => Promise.resolve({ ok: true, json: () => Promise.resolve({}) }) };
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src + '\n;globalThis.__S = S;', ctx);
const S = ctx.__S;
S.tab = 'levels';
S.levels.result = screen;
const empty = ctx.planBox(screen);
for (const tok of ['id="f-plan"', 'data-lvplan="stop|', 'Lines by evidence']) {
  if (!empty.includes(tok)) throw new Error('empty card missing ' + tok);
}
const lv = screen.levels[0];
ctx.setPlanLine('stop', lv.price, lv.card_key);
if (S.levels.plan.stop !== String(lv.price)) throw new Error('stop not set from line');
ctx.setPlanLine('target', 71000, 'line:equal_1h');
if (S.levels.plan.tctx !== 'line:equal_1h') throw new Error('target card key not kept');
S.levels.planRes = card;
const html = ctx.planBox(screen);
for (const tok of ['Geometry', 'No-lean', 'Break-even', 'Target line', 'Equal 1h highs', 'data-planexport="json"', 'data-planexport="csv"',
                   'data-planlog="1"', 'Paper only', 'data-sim="BTC|long|']) {
  if (!html.includes(tok)) throw new Error('card missing ' + tok);
}
if (/NaN|undefined/.test(html)) throw new Error('NaN/undefined in card: ' + html.match(/.{40}(NaN|undefined).{40}/));
const csv = ctx.planCsv(card).split('\n');
if (!csv[0].startsWith('coin,side,entry,stop,target,hold_hours')) throw new Error('csv header ' + csv[0]);
if (!csv[1].startsWith('BTC,long,')) throw new Error('csv row ' + csv[1]);
S.levels.pick = { price: 70000, kind: 'Level', label: 'x' };
ctx.planKey({ key: 'S', shiftKey: true, preventDefault: noop });
if (S.levels.plan.stop !== '70000') throw new Error('Shift+S did not set stop');
ctx.planKey({ key: 'T', shiftKey: true, preventDefault: noop });
if (S.levels.plan.target !== '70000') throw new Error('Shift+T did not set target');
if (vm.runInContext("ioTag({ evidence: { grade: 'FAILED' } })", ctx) !== 'FAILED · TOO NARROW') throw new Error('ioTag');
if (vm.runInContext('ioWord(undefined)', ctx) !== 'unchecked') throw new Error('ioWord default');
const breaks = vm.runInContext("gradePill('LEAD', 'BREAKS')", ctx);
if (!breaks.includes('BREAKS') || breaks.includes('tier LEAD')) throw new Error('a BREAKS finding must not look like a green edge: ' + breaks);
const draws = vm.runInContext("gradePill('LEAD', 'DRAW')", ctx);
if (!draws.includes('DRAW') || !draws.includes('tier LEAD')) throw new Error('DRAW pill: ' + draws);
const sw = ctx.lvViewSwitch({ view: 'chart', iv: '5m' });
for (const tok of ['data-lviv="1d"', 'data-lviv="1h"', 'data-lviv="15m"', 'data-lviv="5m"', '>15M<', '>5M<']) {
  if (!sw.includes(tok)) throw new Error('interval switch missing ' + tok);
}
if (!/data-lviv="5m" aria-pressed="true"/.test(sw)) throw new Error('5m not pressed: ' + sw);
S.levels.candles = { 'BTC:5m': { bars: [{ t: 1, o: 1, h: 2, l: 0.5, c: 1.5 }], at: Date.now(), loading: false } };
S.levels.iv = '5m';
if (ctx.lvChartBars(S.levels).length !== 1) throw new Error('5m bars not read from the cache');
S.levels.iv = '15m';
if (ctx.lvChartBars(S.levels).length !== 0) throw new Error('15m should be empty until fetched');
S.levels.iv = '1d';
if (ctx.lvChartBars(S.levels) !== (screen.chart || {}).daily && ctx.lvChartBars(S.levels).length !== ((screen.chart || {}).daily || []).length) throw new Error('daily bars');
if (!ctx.planBox(screen).includes('data-plansuggest="1"')) throw new Error('no Suggest plans button');
S.levels.suggest = { coin: 'BTC', loading: false, error: '', result: {
  coin: 'BTC', rules: ['Stop 0.5 daily ATR from entry (rule of thumb, untested).'],
  long: { suggestion: { side: 'long', entry: 100, stop: 98, target: 104, reward_r: 2, target_kind: 'equal_1h',
                        target_label: 'equal 1h highs (2)', target_key: 'line:equal_1h', stop_moved_past: null, stop_key: null },
          card: card },
  short: { reason: 'No equal 1h high/low or round number below the price gives 1.5R to 6R with this stop.' } } };
const sg = ctx.planBox(screen);
for (const tok of ['Suggested plans', 'data-planuse="long"', 'equal 1h highs (2)', 'No equal 1h high/low', 'rule of thumb']) {
  if (!sg.includes(tok)) throw new Error('suggestions missing ' + tok);
}
if (sg.includes('data-planuse="short"')) throw new Error('a side without a plan must not offer Use');
ctx.useSuggested('long');
if (S.levels.plan.stop !== '98' || S.levels.plan.target !== '104' || S.levels.plan.tctx !== 'line:equal_1h') throw new Error('Use did not load the plan');
if (S.levels.planRes !== card) throw new Error('Use did not show the card');
const full = ctx.levelsOut(S.levels);
for (const tok of ['sweeps FAILED', 'Equal 1h highs / lows', 'Estimated liquidation cluster', 'After liquidation cascades',
                   'Once touched, yesterday', 'lv-plan-rib', 'lv-pick-bar', 'data-lvzoom="recent"', 'data-lvzoom="fit"']) {
  if (!full.includes(tok)) throw new Error('drawer/chart missing ' + tok);
}
// Active trade plan draws STOP and TARGET on the price chart and includes them in scalePrices
const chartLines = ctx.levelsChartLines(screen, []);
if (!chartLines.some(l => l.title.startsWith('STOP'))) throw new Error('active plan STOP missing from chart lines');
if (!chartLines.some(l => l.title.startsWith('TARGET'))) throw new Error('active plan TARGET missing from chart lines');
// Measured intraday DRAW lines rank above BREAKS/NO DIFFERENCE and appear on the chart in green
const withDraw = { ...screen, intraday_levels: [{ price: screen.price * 1.015, above: true, kind: 'equal_1h', label: 'equal 1h highs (2)', dist_atr: 0.5, dist_frac: 0.015, draw: true, p_touch: null, card_key: 'line:equal_1h', grade: 'LEAD', finding: 'DRAW' }] };
const ranked = ctx.planLines(withDraw);
if (ranked[0].finding !== 'DRAW' || ranked[0].key !== 'line:equal_1h') throw new Error('DRAW line did not rank first: ' + JSON.stringify(ranked[0]));
const drawLines = ctx.levelsChartLines(withDraw, []);
if (!drawLines.some(l => l.title.includes('DRAW') && l.color === 'var(--good)' && l.pick && l.pick.card_key === 'line:equal_1h')) {
  throw new Error('DRAW line missing green color or card_key on chart');
}
// Pixel-distance chart click snaps to a line and preserves its card_key; empty canvas click inspects that price
S.levels.pick = null;
const drawLine = drawLines.find(l => l.pick && l.pick.card_key === 'line:equal_1h');
ctx.lvChartPick(drawLines, drawLine.price, { y: 120, priceToCoordinate: p => p === drawLine.price ? 124 : 300 });
if (!S.levels.pick || S.levels.pick.card_key !== 'line:equal_1h') throw new Error('pixel click did not preserve card_key');
S.levels.pick = null;
ctx.lvChartPick(drawLines, screen.price * 0.995, { y: 200, priceToCoordinate: () => 50 });
if (!S.levels.pick || S.levels.pick.kind !== 'Chart') throw new Error('open-canvas click did not inspect chart price');
// Every layer button changes the chart, or is off and says why
{
  const L0 = { ...S.levels.layers }, res0 = S.levels.result, st0 = S.levels.status, iv0 = S.levels.iv, pick0 = S.levels.pick, p = screen.price;
  S.levels.pick = null; S.levels.iv = '1d'; S.levels.status = null;
  const full24 = { ...screen, coin: 'BTC', intraday_levels: [{ price: p * 1.02, above: true, kind: 'round', label: 'round number', finding: 'DRAW' }], levels: [],
    gex: { call_wall: { px: p * 1.02 }, put_wall: { px: p * 0.93 }, gamma_flip: p * 0.97 },
    walls: [{ px: p * 1.021, side: 'ask', usd: 3e7 }, { px: p * 0.965, side: 'bid', usd: 4e7 }],
    positioning: { ...(screen.positioning || {}), pain_zones: [{ side: 'short', px: p * 0.985, value_usd: 7e7 }] },
    intraday_odds: { horizons: [{ hours: 24, band_50: [-0.01, 0.01], band_80: [-0.03, 0.03] }] }, sweeps: [] };
  const bars = [...Array(180)].map((_, i) => ({ t: i, o: p, h: p * 1.01, l: p * 0.99, c: p }));
  const off = { levels: true, liqs: false, avg: false, ahead: false, gex: false, pain: false, range24h: false, sweeps: false, walls: false };
  const shown = extra => { S.levels.layers = { ...off, ...extra }; const out = []; ctx.levelsChartLines(full24, bars).forEach(l => out.push(l.title, ...(l.also || []).map(x => x.title))); return out; };
  for (const [k, want] of [['gex', ['Call wall', 'Put wall', 'GEX flip']], ['walls', ['Ask', 'Bid']], ['pain', ['Trapped S']], ['range24h', ['24h 80% hi', '24h 80% lo']]]) {
    const base = shown({}), on = shown({ [k]: true });
    for (const w of want) if (base.some(t => t.startsWith(w)) || !on.some(t => t.startsWith(w))) throw new Error('layer ' + k + ' did not show ' + w + ': ' + on.join(' | '));
  }
  const all = shown({ gex: true, walls: true, pain: true, range24h: true });
  for (const w of ['Call wall', 'Put wall', 'GEX flip', 'Ask', 'Bid', 'Trapped S', '24h 80% hi', '24h 80% lo']) if (!all.some(t => t.startsWith(w))) throw new Error('all layers on hid ' + w);
  S.levels.layers = { ...L0, sweeps: true };
  const bar = ctx.ladderToggleBar(full24), btn = (html, k) => html.match(new RegExp('<button[^>]*data-lvlayer="' + k + '"[^>]*>.*?</button>'))[0];
  if (!btn(bar, 'sweeps').includes('disabled') || !btn(bar, 'sweeps').includes('none now') || !btn(bar, 'sweeps').includes('aria-pressed="false"')) throw new Error('an empty layer looks switched on');
  if (btn(bar, 'gex').includes('disabled')) throw new Error('a layer with data is off');
  const alt = ctx.ladderToggleBar({ ...full24, coin: 'HYPE', gex: null, liq: { status: 'failed' } });
  if (!btn(alt, 'gex').includes('BTC, ETH and SOL only') || !btn(alt, 'liqs').includes('could not be read')) throw new Error('an empty layer does not say why');
  Object.assign(S.levels, { layers: L0, result: res0, status: st0, iv: iv0, pick: pick0 });
}
// Clear plan removes STOP/TARGET from chart lines
ctx.clearPlan();
if (ctx.levelsChartLines(screen, []).some(l => l.title.startsWith('STOP') || l.title.startsWith('TARGET'))) {
  throw new Error('clearPlan did not clear chart plan lines');
}
// Phase 1: Pre-Trade Thesis Lock on Trade Card & Plan Journal UI in Tab 5 Book
S.levels.result = {
  ...screen,
  chart_reads: { '1d': { interval: '1d', interval_label: '1D', stance: 'LONG PULLBACK · CLEAN DRAW', stance_tone: 'good', headline: 'x' } },
};
S.levels.iv = '1d';
S.levels.planRes = card;
S.levels.plan.thesis = 'Reclaim PDL into equal 1h highs';
S.levels.plan.setup = 'SWEEP_RECLAIM';
const lockHtml = ctx.planBox(S.levels.result);
for (const tok of ['Pre-Trade Thesis Lock', 'id="pl-thesis"', 'id="pl-setup"', 'LONG PULLBACK', 'data-openjournal="1"']) {
  if (!lockHtml.includes(tok)) throw new Error('thesis lock missing ' + tok);
}
if (/NaN|undefined/.test(lockHtml)) throw new Error('NaN/undefined in thesis lock card');

// Verify planLog POST payload includes thesis_note, setup_tag, chart_read_stance, chart_read_interval
let postedBody = null;
ctx.fetch = (url, opt) => {
  if (String(url).includes('plans/log')) postedBody = JSON.parse(opt.body);
  return Promise.resolve({ ok: true, json: () => Promise.resolve({ id: 7, plans: [], calibration: { ready: false, resolved: 0, min: 20, buckets: [] }, forensics: { total: 0 } }) });
};
S.levels.planLogged = false;
ctx.planLog().then(() => {
  if (!postedBody || postedBody.thesis_note !== 'Reclaim PDL into equal 1h highs' || postedBody.setup_tag !== 'SWEEP_RECLAIM' || postedBody.chart_read_stance !== 'LONG PULLBACK · CLEAN DRAW' || postedBody.chart_read_interval !== '1d') {
    throw new Error('planLog did not send thesis lock metadata: ' + JSON.stringify(postedBody));
  }
  // Tab 5 Book Plan Journal: <20 calibration progress + MAE-vs-MFE scatter + table
  S.plans.data = {
    resolved_now: 1,
    plans: [
      { id: 1, logged_ms: Date.now() - 3600000, coin: 'BTC', side: 'long', entry: 95000, stop: 94000, target: 98000,
        p_target_no_lean: 0.28, p_target_geometry: 0.25, status: 'target', r_multiple: 3.0, mae_r: -0.35, mfe_r: 3.0,
        edge_efficiency: 1.0, time_to_fill_min: 15, hold_min: 180,
        thesis_note: 'Reclaim PDL', setup_tag: 'SWEEP_RECLAIM', chart_read_stance: 'LONG PULLBACK', chart_read_interval: '1h' },
      { id: 2, logged_ms: Date.now() - 7200000, coin: 'ETH', side: 'short', entry: 3500, stop: 3550, target: 3350,
        p_target_no_lean: 0.24, status: 'stop', r_multiple: -1.0, mae_r: -1.0, mfe_r: 1.2, edge_efficiency: -0.8333,
        time_to_fill_min: 0, hold_min: 90, thesis_note: '', setup_tag: 'LEVEL_FADE', chart_read_stance: 'CHOP', chart_read_interval: '15m' },
      { id: 3, logged_ms: Date.now() - 600000, coin: 'SOL', side: 'long', entry: 210, stop: 205, target: 225,
        p_target_no_lean: 0.26, status: 'open', r_multiple: null, mae_r: null, mfe_r: null, edge_efficiency: null,
        time_to_fill_min: null, hold_min: null, thesis_note: 'Watching 1h reclaim', setup_tag: 'PULLBACK', chart_read_stance: '', chart_read_interval: '' },
    ],
    calibration: { ready: false, resolved: 2, decided: 2, min: 20, buckets: [] },
    forensics: {
      total: 3, open: 1, resolved: 2, unfilled: 0, targets: 1, stops: 1, time_exits: 0, n_with_path: 2,
      mean_r: 1.0, median_mae_r: -0.675, median_mfe_r: 2.1, median_edge_efficiency: 0.083,
      winners_median_mae_r: -0.35, losers_median_mfe_r: 1.2, median_time_to_fill_min: 7.5, median_hold_min: 135,
      by_setup_tag: [{ setup_tag: 'SWEEP_RECLAIM', total: 1, resolved: 1, wins: 1, mean_r: 3.0 }],
      by_stance: [],
    },
  };
  S.plans.filter = 'all';
  const jHtml = ctx.planJournalSection();
  for (const tok of ['Paper plans and how they went', 'Calibration Reliability', 'MAE vs MFE Path Scatter', '1R stop', 'SWEEP_RECLAIM', 'LONG PULLBACK', 'Reclaim PDL', '2 / 20']) {
    if (!jHtml.includes(tok)) throw new Error('planJournalSection missing ' + tok);
  }
  if (/NaN|undefined/.test(jHtml)) throw new Error('NaN/undefined in planJournalSection: ' + jHtml.match(/.{40}(NaN|undefined).{40}/));

  // Calibration chart once ready (>=20 resolved)
  const calReadyHtml = ctx.planCalSvg({
    ready: true, resolved: 22, decided: 20, min: 20, mean_r: 0.42, mean_expected_r_no_edge: -0.10,
    buckets: [{ bucket: '20-30%', n: 12, predicted: 0.25, happened: 0.333 }, { bucket: '40-50%', n: 8, predicted: 0.45, happened: 0.50 }],
  });
  if (!calReadyHtml.includes('<svg') || !calReadyHtml.includes('<circle') || !calReadyHtml.includes('Mean R')) {
    throw new Error('ready calibration svg missing elements: ' + calReadyHtml);
  }
  if (/NaN|undefined/.test(calReadyHtml)) throw new Error('NaN/undefined in planCalSvg');

  // Filter to open only (table tbody filters while scatter above retains resolved points)
  S.plans.filter = 'open';
  const openHtml = ctx.planJournalSection();
  const tbody = openHtml.split('<tbody>')[1] || '';
  if (!tbody.includes('SOL') || tbody.includes('Reclaim PDL')) {
    throw new Error('open filter did not filter plans table cleanly');
  }
  console.log('ok');
}).catch(err => { console.error(err); process.exit(1); });
"""


def test_trade_card_renders_and_exports_in_node(tmp_path: Any) -> None:
    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    screen, card = _payloads()
    js = tmp_path / "page.js"
    js.write_text(CRYPTO_HTML.split("<script>", 1)[1].split("</script>", 1)[0], encoding="utf-8")
    data = tmp_path / "data.json"
    data.write_text(json.dumps({"screen": screen, "card": card}, allow_nan=False), encoding="utf-8")
    runner = tmp_path / "run.js"
    runner.write_text(RUNNER, encoding="utf-8")
    res = subprocess.run([node, str(runner), str(js), str(data)], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-2000:]
    assert "ok" in res.stdout
