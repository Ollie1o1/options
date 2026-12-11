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
    assert "layers:{ levels:true, liqs:true, gex:false, pain:false, range24h:false, sweeps:true, walls:false }" in CRYPTO_HTML


def test_page_calls_the_plan_card_and_journal_routes():
    assert "'plan-card/'" in CRYPTO_HTML
    assert "plans/log" in CRYPTO_HTML
    assert 'id="lv-plan"' in CRYPTO_HTML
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
// Clear plan removes STOP/TARGET from chart lines
ctx.clearPlan();
if (ctx.levelsChartLines(screen, []).some(l => l.title.startsWith('STOP') || l.title.startsWith('TARGET'))) {
  throw new Error('clearPlan did not clear chart plan lines');
}
console.log('ok');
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
