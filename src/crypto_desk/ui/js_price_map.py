"""What the coin chart shows on top of its candles, in plain words (Levels tab and Coin page).

`levelsChartLines` (js_levels) decides which prices matter; this module says what each one is, adds the 100-day average,
the forced-closing amounts by price and the range ahead, and writes the key under the chart. Nothing is worked out here
that the Levels payload does not hold, except the average, which uses finished days only as the trend rule does.
"""
from __future__ import annotations

JS_PRICE_MAP = r"""/* ── Coin chart: what is drawn over the candles ───────────────────────── */
const LV_CHART_H = 470;
const PM_TEST = { DRAW: 'reached more often than chance in past tests', BREAKS: 'gave way more often once touched in past tests',
                  'NO DIFFERENCE': 'no different from any other price in past tests', FAILED: 'its rule failed its test' };
const pmUsd = v => Math.abs(v) >= 1e7 && Math.abs(v) < 1e9 ? '$' + Math.round(v / 1e6) + 'M' : kbig(v);
/* one line from levelsChartLines as a named price */
function pmMark(l, r) {
  const k = l.pick || {}, m = { price: l.price, prio: l.prio, label: l.title, tone: 'muted', shape: 'ring', strong: false };
  if (l.prio >= 95) Object.assign(m, { tone: { 'var(--good)': 'good', 'var(--blue)': 'blue', 'var(--crimson)': 'forced' }[l.color] || 'warn', shape: 'line', strong: true,
    label: l.title.replace(/^STOP/, 'Stop').replace(/^TARGET/, 'Target').replace(/^ENTRY/, 'Entry').replace(/^LIQ/, 'Forced close') });
  else if (l.prio === 90) Object.assign(m, { tone: 'blue', shape: 'line', strong: true, label: k.label || 'selected' });
  else if (k.kind === 'Level') Object.assign(m, { label: k.label, tone: k.finding === 'DRAW' ? 'good' : k.finding === 'BREAKS' ? 'warn' : 'muted',
    shape: k.finding === 'DRAW' ? 'dot' : k.finding === 'BREAKS' ? 'diamond' : 'ring' });
  else if (k.kind === 'Liq') Object.assign(m, { label: `${pmUsd(k.usd)} forced ${/long/.test(k.label) ? 'selling' : 'buying'}`, short: `${pmUsd(k.usd)} forced ${/long/.test(k.label) ? 'sell' : 'buy'}`, tone: 'forced', shape: 'bar', line: false });
  else if (k.kind === 'Wall') Object.assign(m, { label: `${pmUsd(k.usd)} waiting to ${/bid/i.test(k.label) ? 'buy' : 'sell'}`, tone: 'ink', shape: 'box' });
  else if (k.kind === 'Pain') Object.assign(m, { label: `${pmUsd(k.usd)} trapped ${/long/i.test(k.label) ? 'buyers' : 'sellers'}`, tone: 'ink', shape: 'box' });
  else if (k.kind === 'GEX') Object.assign(m, { label: k.label, tone: 'ink', shape: 'box' });
  else if (k.kind === 'Sweep') Object.assign(m, { label: l.title, tone: 'accent' });
  else if (/^24h 80%/.test(l.title)) Object.assign(m, { label: l.title.endsWith('hi') ? '24-hour range, top' : '24-hour range, bottom', tone: 'blue', shape: 'box' });
  /* a layer the user switched on comes before the ones shown by default when room is short */
  if (l.prio >= 40 && l.prio <= 50) m.prio = 70;
  const bits = [`${pct(Math.abs(l.price / r.price - 1), 1)} ${l.price >= r.price ? 'above' : 'below'} the price now`];
  if (ok(k.p_touch)) bits.push(`${pct(k.p_touch, 0)} chance of being reached in 7 days from usual movement alone`);
  if (k.kind === 'Level' || k.kind === 'Sweep') bits.push(PM_TEST[k.finding] || 'not tested');
  if (k.kind === 'Liq') bits.push('Hyperliquid positions that get closed by force around here; whether price is drawn to them is still being tested');
  if (['Wall', 'Pain', 'GEX'].includes(k.kind)) bits.push('not tested');
  if (/^24h 80%/.test(l.title)) bits.push('its model failed its test: the ranges were too narrow');
  /* lines at the same price share one name; the readout gives each one's own words */
  const also = (l.also || []).map(x => pmMark(x, r)).filter((x, i, a) => x.label !== m.label && a.findIndex(y => y.label === x.label) === i);
  if (also.length) { m.short = m.short || m.label; m.label = [m.label, ...also.map(x => x.label)].join(' + '); m.prio = Math.max(m.prio, ...also.map(x => x.prio)); }
  m.detail = [bits.join('; ') + '.', ...also.map(x => `Also ${x.label}: ${x.detail.replace(/^[^;]*; /, '')}`)].join(' ');
  return m;
}
/* the average of the last n finished closes on each finished day; the day still forming gets none */
function pmAverage(bars, n, asofMs) {
  const done = bars.filter(b => (b.t + 86400) * 1000 <= asofMs), out = [];
  let sum = 0;
  done.forEach((b, i) => { sum += b.c; if (i >= n) sum -= done[i - n].c; if (i >= n - 1) out.push({ t: b.t, v: sum / n }); });
  return out;
}
/* the Replay gym's own lines as named prices; it draws nothing after the last shown bar */
function pmReplayMarks(lines) {
  return lines.map(l => {
    const own = /^(ENTRY|STOP|TARGET) /.exec(l.title), draw = /^DRAW /.test(l.title);
    return own ? { price: l.price, label: own[1][0] + own[1].slice(1).toLowerCase(), tone: { ENTRY: 'accent', STOP: 'bad', TARGET: 'good' }[own[1]], shape: 'line', strong: true, prio: 95 }
      : { price: l.price, label: l.title.replace(/^(DRAW|BREAKS) /, ''), tone: draw ? 'good' : 'warn', shape: draw ? 'dot' : 'diamond', prio: 50, detail: PM_TEST[draw ? 'DRAW' : 'BREAKS'] + '.' };
  });
}
/* the quick coin window: the same candles, volume and 100-day average as the Coin page, without levels */
function mountCoinPeek(c, candles) {
  const bars = (candles || []).map(k => ({ t: Math.floor(k.t / 1000), o: k.o, h: k.h, l: k.l, c: k.c, v: k.v })).filter(b => [b.t, b.o, b.h, b.l, b.c].every(ok));
  const at = new Map(pmAverage(bars, 100, Date.now()).map(a => [a.t, a.v]));
  pcMount('ch-px', 'coin:' + c, { kind: 'candles', height: 300, fmt: axp, label: c + ' daily candles', empty: 'No daily bars for ' + c + ' yet.', initialBars: LV_INITIAL_BARS['1d'],
    data: bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })), volume: bars.map(b => ({ value: b.v })),
    overlays: at.size ? [{ name: '100-day average', tone: 'strong', width: 2, data: bars.map(b => ({ time: b.t, value: at.has(b.t) ? at.get(b.t) : null })) }] : [],
    notes: pcBigMoves(bars.map(b => b.c), bars.map(b => b.t), LV_INITIAL_BARS['1d']) });
}
function pmAhead(r, iv) {
  const days = S.levels.layers.ahead ? (r.range_ahead || []) : [];
  if (iv === '1d') return days.map(d => ({ bars: d.days, label: `In ${d.days} day${d.days === 1 ? '' : 's'}`, ...d }));
  return iv === '1h' && days.length ? [{ bars: 24, label: 'In 24 hours', ...days[0] }] : [];
}
function priceMapSpec(r, bars, iv, lines) {
  const L = S.levels.layers, daily = ((r.chart || {}).daily || []).filter(b => ok(b.t) && ok(b.c)), avg = L.avg ? pmAverage(daily, 100, r.asof_ms) : [];
  const marks = lines.map(l => pmMark(l, r)), overlays = [], last = avg[avg.length - 1];
  const why = last ? `${pct(Math.abs(r.price / last.v - 1), 1)} ${last.v >= r.price ? 'above' : 'below'} the price now; ${['BTC', 'ETH'].includes(r.coin) ? 'the tested rule buys only above it, with the 28-day move up as well' : 'the long trend'}.` : '';
  if (last && iv === '1d') {
    const at = new Map(avg.map(a => [a.t, a.v]));
    overlays.push({ name: '100-day average', tone: 'strong', width: 2, detail: why, data: bars.map(b => ({ time: b.t, value: at.has(b.t) ? at.get(b.t) : null })) });
  } else if (last) marks.push({ price: last.v, label: '100-day average', tone: 'strong', shape: 'line', prio: 60, detail: why, line: false });
  const map = L.liqs && r.liq && r.liq.map, ap = activePlanState(r);
  const zones = ap && ap.validPair ? [{ from: ap.entry, to: ap.target, tone: 'good' }, { from: ap.entry, to: ap.stop, tone: 'bad' }] : [];
  return { marks, overlays, zones, ahead: pmAhead(r, iv), volume: bars.map(b => ({ value: b.v })),
           profile: map ? (map.bins || []).map(b => ({ lo: b.lo_px, hi: b.hi_px, value: b.value_usd })) : [],
           notes: iv === '1d' ? pcBigMoves(bars.map(b => b.c), bars.map(b => b.t), LV_INITIAL_BARS['1d']) : [] };
}
/* the words under the chart: the range ahead in figures, then what each shape means */
function lvChartLegend(r) {
  const iv = LV_IV_WORD[S.levels.iv] ? S.levels.iv : '1d', L = S.levels.layers, ahead = pmAhead(r, iv), z = ahead[ahead.length - 1];
  const passed = iv === '1d' && (r.odds || {}).label === 'checked';
  const cap = z ? `<p class="pc-cap">Shaded area: where ${esc(r.coin)} ends ${esc(z.label.replace(/^In/, 'in'))} from its usual movement alone. Half the time <b>${axp(z.lo50)} to ${axp(z.hi50)}</b>, 4 times in 5 <b>${axp(z.lo80)} to ${axp(z.hi80)}</b> (${passed ? 'this 7-day range passed its test on BTC and ETH' : iv === '1d' ? `not tested on ${esc(r.coin)}` : 'not tested at 24 hours'}). It does not say which way.</p>` : '';
  const has = f => [...(r.levels || []), ...(r.intraday_levels || [])].some(f), key = [];
  if (L.levels) {
    if (has(x => x.finding === 'DRAW')) key.push(['dot', 'var(--good)', 'Reached more often than chance in past tests']);
    if (has(x => x.finding === 'BREAKS')) key.push(['diamond', 'var(--warn)', 'Gave way more often once touched: a poor place for a stop']);
    if (has(x => x.finding !== 'DRAW' && x.finding !== 'BREAKS')) key.push(['ring', 'var(--muted)', 'No measured difference']);
  }
  if (L.liqs && r.liq && r.liq.map) key.push(['bar', 'var(--crimson)', 'Positions closed by force at that price (Hyperliquid, test still running)']);
  if (L.walls || L.pain || L.gex) key.push(['box', 'var(--ink)', 'Layers you switched on (not tested)']);
  if (L.range24h) key.push(['box', 'var(--blue)', '24-hour range (failed its test: too narrow)']);
  if (L.avg) key.push(['line', 'var(--strong)', iv === '1d' ? '100-day average, finished days' : '100-day average']);
  return `${cap}${pcKey(key)}<p class="pc-cap">Point at the chart to read any day or level. Drag to move, scroll to zoom. A bright volume bar is at least twice the usual.</p>`;
}
/* Candles already saved on this computer, drawn while the live prices and levels are fetched */
async function loadEarlyCandles(coin) {
  const o = S.levels;
  if (o.early && o.early.coin === coin && Date.now() - o.early.at < 60000) return;
  o.early = { coin, bars: [], at: Date.now() };
  try { const res = await api('candles/' + encodeURIComponent(coin) + '?interval=1d&stored=1'); if (o.early.coin === coin) o.early.bars = res.bars || []; }
  catch { /* the live answer is on its way; the place keeps its outline until then */ }
  if (o.coin === coin && !(o.result && o.result.coin === coin)) mountEarlyChart();
}
function mountEarlyChart() {
  const o = S.levels, bars = o.early && o.early.coin === o.coin && (o.iv || '1d') === '1d' ? o.early.bars : [];
  if (!levelsOpen() || o.view !== 'chart' || !$('lv-pc')) return;
  const z = bars[bars.length - 1], name = o.coin;
  pcMount('lv-pc', 'levels:' + o.coin + ':' + (o.iv || '1d'), {
    kind: 'candles', height: LV_CHART_H, fmt: axp, initialBars: LV_INITIAL_BARS['1d'], zoom: o.zoom === 'fit' ? 'fit' : 'recent', label: o.coin + ' daily candles, saved earlier',
    data: bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })), volume: bars.map(b => ({ value: b.v })),
    loading: `Loading ${name} prices…`, status: z ? `Saved prices to ${new Date(z.t * 1000).toISOString().slice(0, 10)}. Getting live prices and levels…` : '',
  });
}
/* The page's outline while a coin is read: the same boxes in the same places, so nothing jumps when they fill */
function levelsWaiting(o, title) {
  const wait = (h, t) => `<div class="box"><h2>${h}</h2>${pcSkeleton(190, t)}</div>`;
  return `<div class="grid"><div class="c12 box" style="min-height:${title === 'Chart' ? 226 : 250}px"><div class="lv-head"><h2>${esc(o.coin)}</h2></div><p class="muted" role="status">Reading live prices, the order book and the levels. The first coin after a start takes about ten seconds.</p></div>
    <div class="c8 lv-stack"><div class="box"><div class="lv-head"><h2>${title}</h2></div>${o.view === 'chart' ? '<div id="lv-pc"></div>' : pcSkeleton(LV_CHART_H, 'Loading the ladder…')}</div></div>
    <div class="c4 lv-stack">${wait('Nearest levels', 'Placing levels…')}${wait('How far it moves', 'Working out ranges…')}</div></div>`;
}
"""

__all__ = ["JS_PRICE_MAP"]
