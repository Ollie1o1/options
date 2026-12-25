"""The Levels tab, part 1: ladder labels, stop-risk helpers, the candle chart and ladder SVG, bento and inspector.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_LEVELS_CHART = r"""function placeLadderLabels(items, minY, maxY, gap, maxKeep) {
  if (!items.length) return [];
  const cap = Math.max(1, Math.min(maxKeep, Math.floor((maxY - minY) / gap) + 1));
  let kept = items.slice();
  if (kept.length > cap) kept = kept.sort((a, b) => (b.prio - a.prio) || (a.y - b.y)).slice(0, cap);
  kept.sort((a, b) => a.y - b.y);
  const ys = kept.map(it => it.y);
  for (let i = 0; i < ys.length; i++) {
    ys[i] = i === 0 ? Math.max(minY, ys[i]) : Math.max(ys[i], ys[i - 1] + gap);
  }
  if (ys[ys.length - 1] > maxY) {
    ys[ys.length - 1] = maxY;
    for (let i = ys.length - 2; i >= 0; i--) ys[i] = Math.min(ys[i], ys[i + 1] - gap);
    if (ys[0] < minY) {
      ys[0] = minY;
      for (let i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + gap);
    }
  }
  return kept.map((it, i) => ({...it, ly: Math.max(minY, Math.min(maxY, ys[i]))}));
}
function shortLevelTag(label) {
  const s = String(label || 'level')
    .replace(/yesterday's high/g, 'PDH').replace(/yesterday's low/g, 'PDL')
    .replace(/last week's high/g, 'PWH').replace(/last week's low/g, 'PWL')
    .replace(/last month's high/g, 'PMH').replace(/last month's low/g, 'PML');
  return s.length <= 24 ? s : s.slice(0, 23) + '…';
}
function levelPriority(x) {
  const t = x.tags || [];
  if (t.includes('equal_highs') || t.includes('equal_lows')) return 60;
  if (t.includes('pmh') || t.includes('pml')) return 50;
  if (t.includes('pwh') || t.includes('pwl')) return 40;
  if (t.includes('pdh') || t.includes('pdl')) return 30;
  return 20 + Math.min(9, x.members || 1);
}
function erfcApprox(x) {
  const ax = Math.abs(x), t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const r = poly * Math.exp(-ax * ax);
  return x >= 0 ? r : 2 - r;
}
function estimateSafeLev(stopFrac, side, r) {
  if (!ok(stopFrac) || stopFrac <= 0 || stopFrac >= 1) return null;
  const snap = S.data && S.data.snapshot;
  const cRow = snap && (snap.coins || []).find(c => c.coin === r.coin);
  const ioLevs = r.intraday_odds && Array.isArray(r.intraday_odds.leverage_table)
    ? r.intraday_odds.leverage_table.map(row => row.leverage).filter(ok) : [];
  const maxLev = (cRow && ok(cRow.max_leverage)) ? cRow.max_leverage : (ioLevs.length ? Math.max(...ioLevs) : 20);
  const userCap = (snap && snap.profile && ok(snap.profile.max_leverage_cap)) ? snap.profile.max_leverage_cap : null;
  const s = side === 'short' ? -1 : 1, dReq = 3.0 * stopFrac;
  let safe;
  if (s === 1 && dReq >= 1.0) {
    safe = 1.0;
  } else {
    const mmr = 1.0 / (2.0 * maxLev), mReq = mmr + 0.00045;
    const inv = mReq + dReq * (1.0 - s * mReq);
    safe = inv <= 0 ? maxLev : 1.0 / inv;
  }
  let cap = maxLev;
  if (ok(userCap)) cap = Math.min(cap, Math.max(1.0, userCap));
  const out = Math.min(safe, cap);
  return out >= 1.0 ? out : null;
}
function cachedStopRisk(r, distFrac, side) {
  const io = r && r.intraday_odds;
  if (!io || !Array.isArray(io.horizons) || !ok(distFrac) || distFrac <= 0) return null;
  const out = {};
  for (const h of io.horizons) {
    const s20 = side === 'long' ? h.stop_20pct_dn : h.stop_20pct_up;
    if (!ok(s20) || s20 <= 0) continue;
    const sig = s20 / 1.2815515655;
    const p = Math.max(0, Math.min(1, erfcApprox((distFrac / sig) / Math.SQRT2)));
    out[String(h.hours)] = p;
  }
  return Object.keys(out).length ? out : null;
}
const LV_LAYERS = [
  ['levels', 'Levels', 'var(--muted)'],
  ['liqs', 'Forced closing', 'var(--crimson)'],
  ['avg', '100-day average', 'var(--strong)'],
  ['ahead', 'Range ahead', 'var(--blue)'],
  ['gex', 'GEX Walls', 'var(--good)'],
  ['pain', 'Pain Zones', 'var(--long)'],
  ['range24h', '24h Range', 'var(--blue)'],
  ['sweeps', 'Sweeps', 'var(--amber)'],
  ['walls', 'Book Walls', 'var(--warn)'],
];
/* Why a layer has nothing to show for this coin right now; '' when it has something */
function lvLayerEmpty(r, k) {
  const majors = ['BTC', 'ETH', 'SOL'].includes(r.coin), has = a => Array.isArray(a) && a.length > 0, iv = S.levels.iv || '1d';
  if (k === 'liqs') {
    if (r.liq && r.liq.map) return '';
    const st = (S.levels.status || r.liq || {}).status;
    return st === 'reading' ? 'being read' : st === 'failed' ? 'could not be read' : 'not read yet';
  }
  if (k === 'avg') return ((r.chart || {}).daily || []).length > 100 ? '' : 'under 100 days of prices';
  if (k === 'ahead') return !has(r.range_ahead) ? 'BTC, ETH and SOL only' : iv === '1d' || iv === '1h' ? '' : '1D and 1H only';
  if (k === 'gex') return r.gex && (r.gex.call_wall || r.gex.put_wall || ok(r.gex.gamma_flip)) ? '' : majors ? 'no reading now' : 'BTC, ETH and SOL only';
  if (k === 'pain') return r.positioning && has(r.positioning.pain_zones) ? '' : 'none now';
  if (k === 'range24h') return r.intraday_odds && has(r.intraday_odds.horizons) ? '' : 'no reading now';
  if (k === 'sweeps') return has(r.sweeps) ? '' : 'none now';
  if (k === 'walls') return has(r.walls) ? '' : 'none now';
  return '';
}
function ladderToggleBar(r) {
  const L = S.levels.layers;
  const pl = r && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  const pbBtn = pl ? `<button type="button" class="lv-tog${S.levels.showPullback ? ' on' : ''}" data-lvpullback="1" aria-pressed="${S.levels.showPullback ? 'true' : 'false'}" title="Daily pullback plan (${esc(pl.side)}, ${esc(pl.tier)})"><i style="background:var(--amber)"></i>Pullback${pl.tier === 'FAILED' ? ' (failed)' : ''}</button>` : '';
  return `<div class="lv-toggles" role="group" aria-label="Price ladder layers">${LV_LAYERS.filter(([k]) => S.levels.view === 'chart' || !['avg', 'ahead'].includes(k)).map(([k, lbl, col]) => {
    const none = r ? lvLayerEmpty(r, k) : '';
    return `<button type="button" class="lv-tog${L[k] && !none ? ' on' : ''}" data-lvlayer="${k}" aria-pressed="${L[k] && !none ? 'true' : 'false'}"${none ? ' disabled' : ''}><i style="background:${col}"></i>${esc(lbl)}${none ? ': ' + esc(none) : ''}</button>`;
  }).join('')}${pbBtn}</div>`;
}
/* ── Levels price chart (shared pcMount kit; candles with measured lines, liqs & active trade plan) ── */
const LV_ABBR = { equal_highs: 'EQH', equal_lows: 'EQL', pmh: 'PMH', pml: 'PML', pwh: 'PWH', pwl: 'PWL', pdh: 'PDH', pdl: 'PDL',
                  swing_high: 'Swing H', swing_low: 'Swing L' };
const LV_INITIAL_BARS = { '1d': 72, '1h': 96, '15m': 96, '5m': 96 };
/* Chart intervals: 1D and 1H come with the Levels payload; 15M and 5M are fetched only when picked */
const LV_IVS = [['1d', '1D'], ['1h', '1H'], ['15m', '15M'], ['5m', '5M']];
const LV_IV_WORD = { '1d': 'daily', '1h': 'hourly', '15m': '15-minute', '5m': '5-minute' };
function lvChartBars(o) {
  const r = o.result; if (!r) return [];
  if (o.iv === '1h') return (r.chart || {}).hourly || [];
  if (o.iv === '15m' || o.iv === '5m') { const c = (o.candles || {})[r.coin + ':' + o.iv]; return c ? c.bars || [] : []; }
  return (r.chart || {}).daily || [];
}
async function loadLevelsCandles(coin, iv) {
  const o = S.levels, key = coin + ':' + iv, c = o.candles[key];
  if (c && (c.loading || Date.now() - c.at < 60000)) return;          // at most one fetch a minute per coin/interval
  o.candles[key] = { bars: c ? c.bars : [], chart_read: c ? c.chart_read : null, at: c ? c.at : 0, loading: true, error: '' };
  try {
    const res = await api('candles/' + encodeURIComponent(coin) + '?interval=' + encodeURIComponent(iv));
    o.candles[key] = { bars: res.bars || [], chart_read: res.chart_read || null, at: Date.now(), loading: false, error: '' };
    if (res.strip_item && o.result && o.result.coin === coin && Array.isArray(o.result.timeframe_strip)) {
      o.result.timeframe_strip = o.result.timeframe_strip.map(x => x.iv === iv ? res.strip_item : x);
    }
  } catch (err) {
    o.candles[key] = { bars: c ? c.bars : [], chart_read: c ? c.chart_read : null, at: Date.now(), loading: false, error: err.message };
  }
  if (levelsOpen() && o.result && o.result.coin === coin && o.iv === iv) {
    mountLevelsChart();
    const cr = $('lv-chart-read'); if (cr) cr.innerHTML = lvChartReadHtml(o);
  }
}
function lvViewSwitch(o) {
  const b = (attr, v, lbl, on, tip) => `<button type="button" class="lv-tog${on ? ' on' : ''}" data-${attr}="${v}" aria-pressed="${on ? 'true' : 'false'}"${tip ? ` title="${esc(tip)}"` : ''}>${lbl}</button>`;
  const zm = o.zoom || 'recent';
  const iv = o.view === 'chart'
    ? `<span style="width:8px"></span>${LV_IVS.map(([v, lbl]) => b('lviv', v, lbl, (o.iv || '1d') === v)).join('')}` +
      `<span style="width:8px"></span>${b('lvzoom', 'recent', 'Focus', zm !== 'fit', 'Zoom to recent candles for readable wicks')}${b('lvzoom', 'fit', 'All', zm === 'fit', 'Fit all loaded candles')}`
    : '';
  return `<div class="lv-toggles" role="group" aria-label="Chart or ladder view">${b('lvview', 'chart', 'Chart', o.view === 'chart')}${b('lvview', 'ladder', 'Ladder', o.view === 'ladder')}${iv}</div>`;
}
function activePlanState(r) {
  const p = S.levels.plan || {};
  if (!r || !ok(r.price) || (p.coin && p.coin !== r.coin)) return null;
  const entry = p.entry !== '' && ok(+p.entry) && +p.entry > 0 ? +p.entry : r.price;
  const customEntry = p.entry !== '' && ok(+p.entry) && +p.entry > 0;
  const stop = p.stop !== '' && ok(+p.stop) && +p.stop > 0 ? +p.stop : null;
  const target = p.target !== '' && ok(+p.target) && +p.target > 0 ? +p.target : null;
  if (stop === null && target === null && !customEntry) return null;
  const side = stop !== null ? (stop < entry ? 'long' : stop > entry ? 'short' : null)
    : target !== null ? (target > entry ? 'long' : target < entry ? 'short' : null) : null;
  const stopDist = stop !== null ? Math.abs(entry - stop) / entry : null;
  const tgtDist = target !== null ? Math.abs(target - entry) / entry : null;
  const validPair = stop !== null && target !== null && side !== null && (side === 'long' ? target > entry : target < entry);
  const rr = validPair && stopDist > 0 ? tgtDist / stopDist : null;
  const res = S.levels.planRes;
  const liqPx = res && res.size && ok(res.size.liq_px_at_safe) ? res.size.liq_px_at_safe : null;
  const liqLev = res && res.size ? (res.size.leverage_used_for_liq || res.size.safe_leverage) : null;
  return { entry, customEntry, stop, target, side, stopDist, tgtDist, validPair, rr, liqPx, liqLev, res, ctx: p.ctx || '', tctx: p.tctx || '' };
}
/* Price lines for the chart: prioritized by actionability (Active Plan > Selected > DRAW/BREAKS > Liqs > Other) with collision pruning */
function levelsChartLines(r, bars) {
  const L = S.levels.layers, price = r.price, raw = [];
  const iv = S.levels.iv || '1d';
  const intraday = iv === '15m' || iv === '5m' || iv === '1h';
  const add = (p, color, title, dash, width, prio, pick) => {
    if (ok(p) && p > 0) raw.push({ price: p, color, title, dash, width, prio, pick });
  };
  const nearest = (arr, n, at) => [
    ...arr.filter(x => at(x) > price).sort((a, b) => at(a) - at(b)).slice(0, n),
    ...arr.filter(x => at(x) <= price).sort((a, b) => at(b) - at(a)).slice(0, n)];
  const top = (arr, n, size) => [...arr].sort((a, b) => size(b) - size(a)).slice(0, n);

  /* Visible candle span for collision pruning & off-scale filtering */
  const list = Array.isArray(bars) ? bars : [];
  const keep = S.levels.zoom === 'fit' ? list.length : (LV_INITIAL_BARS[iv] || 96);
  const vis = list.length > keep ? list.slice(-keep) : list;
  let visLo = price, visHi = price;
  if (vis.length) {
    visLo = Math.min(price, ...vis.map(b => b.l));
    visHi = Math.max(price, ...vis.map(b => b.h));
  } else if (ok(r.atr) && r.atr > 0) {
    visLo = price - r.atr * 2; visHi = price + r.atr * 2;
  }
  const span = Math.max(visHi - visLo, price * (intraday ? 0.008 : 0.04));

  /* Priority 1: User's active Trade Plan (Custom Entry, Stop, Target, Safe-lev Liq) — never pruned */
  const ap = activePlanState(r);
  if (ap) {
    if (ap.customEntry) {
      add(ap.entry, 'var(--blue)', 'ENTRY', 0, 2, 100,
          { price: ap.entry, kind: 'Plan', label: 'Trade card entry', p_touch: null, usd: null, card_key: '' });
    }
    if (ap.stop !== null) {
      const sLbl = `STOP ${spct((ap.stop - ap.entry) / ap.entry, 1)}`;
      add(ap.stop, 'var(--warn)', sLbl, 2, 2, 99,
          { price: ap.stop, kind: 'Plan', label: 'Trade card stop', p_touch: null, usd: null, card_key: ap.ctx });
    }
    if (ap.target !== null) {
      const tLbl = ok(ap.rr) ? `TARGET ${num(ap.rr, 1)}R` : `TARGET ${spct((ap.target - ap.entry) / ap.entry, 1)}`;
      add(ap.target, 'var(--good)', tLbl, 0, 2, 98,
          { price: ap.target, kind: 'Plan', label: 'Trade card target', p_touch: null, usd: null, card_key: ap.tctx });
    }
    if (ok(ap.liqPx) && Math.abs(ap.liqPx - ap.entry) <= span * 2.5) {
      add(ap.liqPx, 'var(--crimson)', `LIQ${ok(ap.liqLev) ? ' ' + num(ap.liqLev, 0) + 'x' : ''}`, 1, 2, 97,
          { price: ap.liqPx, kind: 'Liq', label: 'Plan liquidation price (safe lev)', p_touch: null, usd: null, card_key: '' });
    }
  }

  /* Priority 2: Currently selected / inspected line highlight */
  const sel = S.levels.pick;
  if (sel && ok(sel.price) && sel.price > 0) {
    const dupPlan = raw.some(x => x.prio >= 95 && Math.abs(x.price - sel.price) / price < 0.0005);
    if (!dupPlan) {
      add(sel.price, 'var(--blue)', '▸ ' + shortLevelTag(sel.label || 'Selected'), 2, 2, 90, sel);
    }
  }

  /* Priority 3: Active Sweep */
  const sw0 = L.sweeps && Array.isArray(r.sweeps) && r.sweeps.length ? r.sweeps[0] : null;
  if (sw0 && ok(sw0.entry) && ok(sw0.stop)) {
    add(sw0.entry, sw0.side === 'long' ? 'var(--long)' : 'var(--short)', `${sw0.interval} sweep`, 0, 1, 80,
        { price: sw0.entry, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep entry (FAILED rule)`, p_touch: null, usd: null, card_key: 'setup:sweep_reclaim', grade: 'FAILED', finding: 'FAILED' });
    add(sw0.stop, 'var(--strong)', 'Sweep stop', 2, 1, 79,
        { price: sw0.stop, kind: 'Sweep', label: `${sw0.interval} sweep stop`, p_touch: null, usd: null, card_key: 'setup:sweep_reclaim', grade: 'FAILED', finding: 'FAILED' });
  }

  /* Priority 4 & 5: Measured DRAW (equal_1h, round) in green and BREAKS (PDH/PDL) in amber dashed */
  if (L.levels) {
    (r.intraday_levels || []).filter(x => ok(x.price)).forEach(x => {
      const isEq = x.kind === 'equal_1h';
      const ttl = isEq ? `EQ 1h ${x.above ? 'H' : 'L'} · DRAW` : 'Round · DRAW';
      add(x.price, 'var(--good)', ttl, isEq ? 0 : 2, isEq ? 2 : 1, isEq ? 74 : 70,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
    const daily = (r.levels || []).filter(x => ok(x.price));
    daily.filter(x => x.finding === 'BREAKS').forEach(x => {
      const tag = (x.tags || []).map(t => LV_ABBR[t]).filter(Boolean).slice(0, 2).join('+') || 'PDH/L';
      add(x.price, 'var(--warn)', `${tag} · BREAKS`, 2, 2, 68,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
    nearest(daily.filter(x => x.finding !== 'BREAKS'), 2, x => x.price).forEach(x => {
      const tag = (x.tags || []).map(t => LV_ABBR[t]).filter(Boolean).slice(0, 2).join('+') || 'Level';
      add(x.price, 'var(--muted)', tag, 1, 1, 35,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
  }

  /* Priority 6: HL Liquidation clusters (crimson exclusively for liquidations) */
  const m = r.liq && r.liq.map;
  if (L.liqs && m && Array.isArray(m.clusters)) ['long', 'short'].forEach(side =>
    top(m.clusters.filter(c => c.side === side && ok(c.px)), 2, c => c.value_usd || 0).forEach((c, idx) =>
      add(c.px, 'var(--crimson)', `Liq ${kbig(c.value_usd)} ${side === 'long' ? 'L' : 'S'}`, 0, idx === 0 ? 2 : 1, idx === 0 ? 60 : 52,
          { price: c.px, kind: 'Liq', label: `HL ${side} liquidation cluster`, p_touch: c.p_touch, usd: c.value_usd, card_key: 'line:hl_liq', grade: 'UNTESTED', finding: 'UNTESTED' })));

  /* Priority 7: Optional layers */
  if (L.walls) ['bid', 'ask'].forEach(side =>
    top((r.walls || []).filter(w => w.side === side && ok(w.px)), 2, w => w.usd || 0).forEach(w =>
      add(w.px, side === 'bid' ? 'var(--good)' : 'var(--warn)', (side === 'bid' ? 'Bid ' : 'Ask ') + kbig(w.usd), 2, 1, 48,
          { price: w.px, kind: 'Wall', label: `Book ${side} wall`, p_touch: w.p_touch, usd: w.usd, card_key: '' })));
  if (L.pain && r.positioning) top((r.positioning.pain_zones || []).filter(z => ok(z.px) && ok(z.value_usd) && z.value_usd > 0), 2, z => z.value_usd).forEach(z =>
    add(z.px, z.side === 'long' ? 'var(--long)' : 'var(--short)', `Trapped ${z.side === 'long' ? 'L' : 'S'} ${kbig(z.value_usd)}`, 1, 1, 46,
        { price: z.px, kind: 'Pain', label: `Trapped ${z.side === 'long' ? 'longs' : 'shorts'}`, p_touch: z.p_touch, usd: z.value_usd, card_key: '' }));
  if (L.gex && r.gex) {
    const gx = r.gex;
    if (gx.call_wall && ok(gx.call_wall.px)) add(gx.call_wall.px, 'var(--good)', 'Call wall', 2, 1, 50, { price: gx.call_wall.px, kind: 'GEX', label: 'Deribit call wall', p_touch: null, usd: gx.call_wall.call_gex_1pct_usd, card_key: '' });
    if (gx.put_wall && ok(gx.put_wall.px)) add(gx.put_wall.px, 'var(--short)', 'Put wall', 2, 1, 50, { price: gx.put_wall.px, kind: 'GEX', label: 'Deribit put wall', p_touch: null, usd: gx.put_wall.put_gex_1pct_usd, card_key: '' });
    if (ok(gx.gamma_flip)) add(gx.gamma_flip, 'var(--amber)', 'GEX flip', 2, 1, 49, { price: gx.gamma_flip, kind: 'GEX', label: 'Estimated gamma flip', p_touch: null, usd: null, card_key: '' });
  }
  const io = r.intraday_odds, h24 = L.range24h && io && Array.isArray(io.horizons) ? (io.horizons.find(h => h.hours === 24) || null) : null;
  if (h24 && Array.isArray(h24.band_80) && ok(h24.band_80[0]) && ok(h24.band_80[1])) {
    add(price * (1 + h24.band_80[1]), 'var(--blue)', '24h 80% hi', 1, 1, 44, null);
    add(price * (1 + h24.band_80[0]), 'var(--blue)', '24h 80% lo', 1, 1, 44, null);
  }
  const plan = S.levels.showPullback && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  if (plan) {
    add(plan.limit, 'var(--amber)', 'Pullback entry', 0, 2, 42, { price: plan.limit, kind: 'Plan', label: `Pullback entry (${plan.side})`, p_touch: null, usd: null, card_key: '' });
    add(plan.stop, 'var(--strong)', 'Pullback stop', 2, 1, 41, { price: plan.stop, kind: 'Plan', label: `Pullback stop (${plan.side})`, p_touch: null, usd: null, card_key: '' });
    add(plan.target, 'var(--good)', 'Pullback target', 0, 1, 40, { price: plan.target, kind: 'Plan', label: `Pullback target (${plan.side})`, p_touch: null, usd: null, card_key: '' });
  }

  /* Which lines to keep. The chart spaces the names itself, so only near-duplicates and far-away defaults are left out;
     a line of a layer the user switched on is always kept, and one at the same price shares the name already there */
  raw.sort((a, b) => b.prio - a.prio || Math.abs(a.price - price) - Math.abs(b.price - price));
  const minSep = span * 0.02;
  const maxMargin = span * (intraday ? 1.15 : 1.6);
  const kept = [];
  for (const item of raw) {
    const pinned = item.prio >= 90, asked = item.prio >= 40 && item.prio <= 50;
    if (!pinned && !asked && vis.length && (item.price > visHi + maxMargin || item.price < visLo - maxMargin)) continue;
    const same = pinned ? null : kept.find(k => k.prio < 90 && Math.abs(k.price - item.price) / price < 0.0008);
    if (same) { (same.also = same.also || []).push(item); continue; }
    if (!pinned && !asked && (kept.length >= 12 || kept.some(k => Math.abs(k.price - item.price) < minSep))) continue;
    kept.push(item);
  }
  return kept;
}
/* Snap clicks within 14px to a drawn line; interactive clicks on open canvas inspect that exact chart price */
function lvChartPick(lines, v, info) {
  let best = null, bd = Infinity;
  const hasCoord = info && ok(info.y) && typeof info.priceToCoordinate === 'function';
  if (hasCoord) {
    lines.forEach(l => {
      if (!l.pick) return;
      const ly = info.priceToCoordinate(l.price);
      if (ok(ly)) { const d = Math.abs(ly - info.y); if (d < bd) { bd = d; best = l; } }
    });
    if (best && bd <= 14) { selectLadderLevel(best.pick); return; }
    const curPx = S.levels.result && ok(S.levels.result.price) ? S.levels.result.price : null;
    if (ok(v) && v > 0 && (!curPx || (v >= curPx * 0.4 && v <= curPx * 2.0))) {
      const cleanPx = v >= 1000 ? Math.round(v * 10) / 10 : Number(v.toPrecision(5));
      selectLadderLevel({ price: cleanPx, kind: 'Chart', label: 'Clicked chart price', p_touch: null, usd: null, card_key: '', grade: 'UNTESTED', finding: 'UNTESTED' });
    }
    return;
  }
  lines.forEach(l => { if (l.pick) { const d = Math.abs(l.price - v) / l.price; if (d < bd) { bd = d; best = l; } } });
  if (best && bd <= 0.004) selectLadderLevel(best.pick);
}
function lvChartPlanRibbon(r) {
  const ap = activePlanState(r);
  if (!ap) return '';
  const bits = [`<span>Entry <b class="mono">${esc(axp(ap.entry))}</b>${ap.customEntry ? '' : ' <span class="muted">(live)</span>'}</span>`];
  if (ap.stop !== null) {
    const sc = ap.res && ap.res.measured;
    const sp = sc && sc.finding === 'BREAKS' ? ' ' + gradePill(sc.grade, sc.finding) : '';
    bits.push(`<span>Stop <b class="mono">${esc(axp(ap.stop))}</b> <span class="muted">(${spct((ap.stop - ap.entry) / ap.entry, 1)})</span>${sp}</span>`);
  }
  if (ap.target !== null) {
    const tc = ap.res && ap.res.measured_target;
    const tp = tc && tc.finding === 'DRAW' ? ' ' + gradePill(tc.grade, tc.finding) : '';
    bits.push(`<span>Target <b class="mono">${esc(axp(ap.target))}</b> <span class="muted">(${ok(ap.rr) ? num(ap.rr, 1) + 'R' : spct((ap.target - ap.entry) / ap.entry, 1)})</span>${tp}</span>`);
  }
  if (ap.res) {
    const g = ap.res.geometry || {}, be = ap.res.break_even || {}, s = ap.res.size || {};
    bits.push(`<span class="muted">Geo ${pct(g.p_target_no_lean, 0)} · BE ${pct(be.win_share, 0)}${ok(s.safe_leverage) ? ' · Safe ≤' + num(s.safe_leverage, 1) + 'x' : ''}${ok(ap.liqPx) ? ` · <span class="liq">Liq ${esc(axp(ap.liqPx))}</span>` : ''}</span>`);
  } else if (ap.validPair) {
    bits.push(`<button type="button" class="btn go" data-plancheck="1">Check odds</button>`);
  }
  const sideCls = ap.side === 'long' ? 'long' : ap.side === 'short' ? 'short' : '';
  const sideTag = ap.side ? `<b class="lean-${ap.side}">${ap.side.toUpperCase()} PLAN</b>` : `<b>DRAFT PLAN</b>`;
  const logBtn = ap.res ? `<button type="button" class="btn go" data-planlog="1">${S.levels.planLogged ? 'Logged ✓' : 'Log plan'}</button>` : '';
  return `<div class="lv-plan-rib ${sideCls}">${sideTag}${bits.join('<span class="muted">·</span>')}<span style="margin-left:auto;display:inline-flex;gap:5px">${logBtn}<button type="button" class="btn" data-planclear="1" title="Clear active trade plan">Clear</button></span></div>`;
}
function lvChartPickBar(r) {
  const pk = S.levels.pick;
  if (!pk || !ok(pk.price)) {
    return `<div class="lv-chart-bar"><span class="muted">Click any line or candle price on the chart to inspect wick risk and set <b>Stop</b>, <b>Target</b>, or <b>Entry</b> (keys: <code>Shift+S</code> / <code>Shift+T</code>).</span></div>`;
  }
  const price = r.price, atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const distSigned = (pk.price - price) / price, distFrac = Math.abs(distSigned), distAtr = Math.abs(pk.price - price) / atr;
  const side = pk.price < price ? 'long' : pk.price > price ? 'short' : (pk.side || 'long');
  const key = [r.coin, side, Number(pk.price).toPrecision(6)].join('|');
  const cachedApi = S.levels.inspectCache[key];
  const pSrc = (cachedApi && cachedApi.trade_check && cachedApi.trade_check.p_stop) || cachedStopRisk(r, distFrac, side);
  const p24 = pSrc && ok(pSrc['24']) ? pSrc['24'] : null;
  const safeLev = distFrac >= 0.0005 ? estimateSafeLev(distFrac, side, r) : null;
  const pill = pk.finding ? gradePill(pk.grade, pk.finding) : `<span class="lv-pill info">${esc(pk.kind || 'Price')}</span>`;
  return `<div class="lv-chart-bar picked">
    <b style="color:var(--strong)">${esc(pk.label || 'Selected')}</b>
    <span class="mono" style="color:var(--amber);font-weight:700">${esc(px(pk.price))}</span>
    <span class="muted mono">${spct(distSigned, 2)} (${num(distAtr, 2)} ATR)</span>
    ${pill}
    ${ok(p24) ? `<span class="muted">24h hit ~<b>${pct(p24, 0)}</b></span>` : ''}
    ${ok(safeLev) ? `<span class="muted">safe ≤<b>${num(safeLev, 1)}x</b></span>` : ''}
    <span style="margin-left:auto;display:inline-flex;gap:5px;flex-wrap:wrap">
      <button type="button" class="btn" data-lvplanpick="stop" title="Set as Stop (Shift+S)">Set Stop</button>
      <button type="button" class="btn" data-lvplanpick="target" title="Set as Target (Shift+T)">Set Target</button>
      <button type="button" class="btn" data-lvplanpick="entry" title="Set as Entry">Set Entry</button>
      <button type="button" class="btn" data-lvclear="1" title="Clear selection">✕</button>
    </span></div>`;
}
function lvActiveChartRead(o) {
  const r = o && o.result;
  if (!r) return null;
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d';
  const c = (o.candles || {})[r.coin + ':' + iv];
  const base = (c && c.chart_read) || ((r.chart_reads || {})[iv]) || ((r.chart_reads || {})['1d']) || null;
  if (!base) return null;
  const strip = Array.isArray(r.timeframe_strip) && r.timeframe_strip.length ? r.timeframe_strip : (base.timeframe_strip || []);
  return { ...base, timeframe_strip: strip };
}
function lvChartReadHtml(o) {
  const r = o && o.result;
  if (!r) return '';
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d';
  const c = (o.candles || {})[r.coin + ':' + iv];
  if (iv === '5m' && c && c.loading && !c.chart_read) {
    return `<div class="cr-panel tone-info"><div class="cr-head"><span class="cr-kicker">Chart Read</span><span class="cr-iv">5M</span><span class="cr-stance tone-info scanning">Analyzing 5M bars…</span></div><p class="muted" style="margin:0;font-size:12px">Loading 5-minute candles and recomputing microstructure, stop floor, and fee-to-stop drag…</p></div>`;
  }
  const read = lvActiveChartRead(o);
  if (!read) return '';
  const L = o.layers || {};
  const banners = [];
  const ap = activePlanState(r);
  if (ap && ap.stop !== null && ok(r.price)) {
    const brkHit = (r.levels || []).find(x => x.finding === 'BREAKS' && ok(x.price) && Math.abs(x.price - ap.stop) / r.price <= 0.0045);
    const minStop = read.personal && ok(read.personal.stop_floor_frac) ? read.personal.stop_floor_frac : null;
    const notes = [];
    if (brkHit) notes.push(`Your draft stop (${axp(ap.stop)}) sits right on ${brkHit.label} (${axp(brkHit.price)}, BREAKS +5.7pp) — step past it to avoid stop-run sweeps.`);
    if (minStop && ok(ap.stopDist) && ap.stopDist < minStop * 0.85) notes.push(`Draft stop (${pct(ap.stopDist, 2)}) is tighter than the ${read.interval_label} noise floor (${pct(minStop, 2)}).`);
    if (ap.validPair && ok(ap.rr) && ap.rr < 1.2) notes.push(`Draft R:R is only ${num(ap.rr, 2)}R — break-even requires a high win share after fees.`);
    if (notes.length) {
      banners.push(`<div class="cr-live-note"><span><b>Draft Plan Audit:</b> ${esc(notes.join(' '))}</span></div>`);
    } else if (ap.validPair) {
      banners.push(`<div class="cr-live-note good"><span><b>Draft Plan Audit:</b> ${esc(ap.side.toUpperCase())} ${num(ap.rr, 1)}R clears the ${esc(read.interval_label)} noise floor and avoids nearby PDH/PDL traps.</span></div>`);
    }
  } else {
    const layerLabels = { gex: 'GEX Walls', liqs: 'Forced closing', pain: 'Pain Zones', range24h: '24h Range', sweeps: 'Sweeps', walls: 'Book Walls', levels: 'Levels' };
    const hidden = (read.factors || []).filter(f => f.layer && f.weight >= 2 && f.layer in L && !L[f.layer]);
    if (hidden.length) {
      const f0 = hidden[0];
      banners.push(`<div class="cr-live-note info"><span><b>Hidden Layer Signal:</b> ${esc(f0.name)} (${esc(f0.metric)}) is active on this coin while <b>${esc(layerLabels[f0.layer] || f0.layer)}</b> is toggled off.</span><button type="button" class="btn" data-lvlayer="${esc(f0.layer)}">Show ${esc(layerLabels[f0.layer] || f0.layer)}</button></div>`);
    }
  }
  const setups = Array.isArray(read.quick_setups) ? read.quick_setups : [];
  const actBtns = setups.map(s =>
    `<button type="button" class="btn" data-crsetup="${esc(s.side)}" title="Stop ${esc(axp(s.stop))} (${esc(s.stop_note)}) · Target ${esc(axp(s.target))} (${esc(s.target_note)})">Load ${s.side === 'long' ? 'Long' : 'Short'} Draft (${num(s.r_multiple, 1)}R)</button>`
  );
  actBtns.push(`<button type="button" class="btn go" data-sim="${esc(r.coin)}">Trade Lab</button>`);
  return renderChartReadCard(read, {
    title: o.view === 'ladder' ? 'Ladder & Structure Read' : 'Personalized Chart Read',
    activeIv: iv,
    tfAttr: 'data-lviv',
    extraBannerHtml: banners.join(''),
    actionsHtml: actBtns.join(''),
    factorsOpen: true,
    badgeRight: read.arena ? `Arena: ${read.arena}` : '',
  });
}
function lvPlanScalePrices(r, bars, iv) {
  const ap = activePlanState(r);
  if (!ap) return [];
  const keep = S.levels.zoom === 'fit' ? bars.length : (LV_INITIAL_BARS[iv] || 96);
  const vis = bars.length > keep ? bars.slice(-keep) : bars;
  const visLo = vis.length ? Math.min(r.price, ...vis.map(b => b.l)) : r.price * 0.95;
  const visHi = vis.length ? Math.max(r.price, ...vis.map(b => b.h)) : r.price * 1.05;
  const span = Math.max(visHi - visLo, r.price * 0.01);
  const maxExt = span * 2.2;
  const pts = [];
  [ap.stop, ap.target, ap.customEntry ? ap.entry : null].forEach(p => {
    if (ok(p) && p > 0 && p >= visLo - maxExt && p <= visHi + maxExt) pts.push(p);
  });
  return pts;
}
function mountLevelsChart() {
  const o = S.levels, r = o.result;
  if (!levelsOpen() || o.view !== 'chart' || !$('lv-pc')) return;
  if (!r || r.coin.toUpperCase() !== o.coin.toUpperCase()) { mountEarlyChart(); return; }
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d', fetched = iv === '15m' || iv === '5m';
  if (fetched) loadLevelsCandles(r.coin, iv);
  const bars = lvChartBars(o).filter(b => ok(b.t) && ok(b.o) && ok(b.h) && ok(b.l) && ok(b.c));
  const lines = levelsChartLines(r, bars);
  const scalePrices = lvPlanScalePrices(r, bars, iv);
  const c = (o.candles || {})[r.coin + ':' + iv];
  pcMount('lv-pc', 'levels:' + r.coin + ':' + iv, {
    kind: 'candles', height: LV_CHART_H, intraday: iv !== '1d', fmt: axp, scalePrices, ...priceMapSpec(r, bars, iv, lines),
    initialBars: LV_INITIAL_BARS[iv] || 96, zoom: o.zoom === 'fit' ? 'fit' : 'recent', rightOffset: 10,
    loading: fetched && !(c && c.error) ? `Loading ${LV_IV_WORD[iv]} candles…` : '',
    data: bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })),
    label: r.coin + ' ' + LV_IV_WORD[iv] + ' candles with key levels',
    empty: fetched ? (c && c.error ? c.error : `Loading ${LV_IV_WORD[iv]} candles…`) : `No ${LV_IV_WORD[iv]} bars for this coin yet.`,
    onPick: (v, info) => lvChartPick(lines, v, info),
  });
}
function ladderSvg(r, layerOverride) {
  if (!r || !ok(r.price) || r.price <= 0) return '<p class="muted">No usable price for ladder.</p>';
  const L = layerOverride || S.levels.layers;
  const W = 880, H = 620, top = 28, bot = H - 18, price = r.price;
  const atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const m = r.liq && r.liq.map;
  const bins = (L.liqs && m) ? (m.bins || []) : [];
  const levels = L.levels ? (r.levels || []) : [];
  const intraLevels = L.levels ? (r.intraday_levels || []) : [];
  const walls = L.walls ? (r.walls || []) : [];
  const painZones = (L.pain && r.positioning) ? (r.positioning.pain_zones || []).filter(z => ok(z.px) && ok(z.value_usd) && z.value_usd > 0) : [];
  const plan = S.levels.showPullback && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  const ap = activePlanState(r);
  const sw0 = (L.sweeps && Array.isArray(r.sweeps) && r.sweeps.length) ? r.sweeps[0] : null;
  const io = r.intraday_odds;
  const h24 = (L.range24h && io && Array.isArray(io.horizons))
    ? (io.horizons.find(h => h.hours === 24) || io.horizons[0]) : null;
  const r24 = (h24 && Array.isArray(h24.band_50) && Array.isArray(h24.band_80) && ok(h24.band_80[0]) && ok(h24.band_80[1]))
    ? { lo50: price * (1 + h24.band_50[0]), hi50: price * (1 + h24.band_50[1]),
        lo80: price * (1 + h24.band_80[0]), hi80: price * (1 + h24.band_80[1]),
        dn20: h24.stop_20pct_dn, up20: h24.stop_20pct_up } : null;

  const gexMarkers = [];
  const gexFar = [];
  const maxGexDist = Math.max(atr * 7, price * 0.22);
  if (L.gex && r.gex) {
    const gx = r.gex, exp = gx.next_expiry || {};
    const addGex = (pxv, tag, lbl, color, usdVal) => {
      if (!ok(pxv) || pxv <= 0) return;
      const dup = gexMarkers.find(q => Math.abs(q.px - pxv) / price < 0.0015);
      if (dup) { dup.tag += ' · ' + tag; dup.lbl += ' + ' + lbl; return; }
      const entry = { px: pxv, tag, lbl, color, usd: usdVal };
      if (Math.abs(pxv - price) <= maxGexDist) gexMarkers.push(entry);
      else gexFar.push(entry);
    };
    if (gx.call_wall && ok(gx.call_wall.px)) addGex(gx.call_wall.px, 'Call Wall', 'Deribit Call Wall', 'var(--good)', gx.call_wall.call_gex_1pct_usd);
    if (gx.put_wall && ok(gx.put_wall.px)) addGex(gx.put_wall.px, 'Put Wall', 'Deribit Put Wall', 'var(--short)', gx.put_wall.put_gex_1pct_usd);
    if (ok(gx.gamma_flip)) addGex(gx.gamma_flip, 'GEX Flip', 'Est. Gamma Flip', 'var(--amber)', null);
    if (ok(exp.top_pin_strike)) addGex(exp.top_pin_strike, 'Exp Pin', 'Nearest Expiry Pin', 'var(--blue)', exp.pin_gex_1pct_usd);
  }

  const vals = [
    price,
    ...levels.map(x => x.price),
    ...intraLevels.map(x => x.price),
    ...walls.map(w => w.px),
    ...bins.flatMap(b => [b.lo_px, b.hi_px]),
    ...painZones.flatMap(z => [z.px, z.lo_px, z.hi_px]),
    ...gexMarkers.map(q => q.px),
  ];
  if (r24) vals.push(r24.lo80, r24.hi80);
  if (plan) vals.push(plan.limit, plan.stop, plan.target);
  if (ap) { vals.push(ap.entry); if (ap.stop !== null) vals.push(ap.stop); if (ap.target !== null) vals.push(ap.target); }
  if (sw0) vals.push(sw0.entry, sw0.stop, sw0.target, sw0.sweep_extreme);
  const fin = vals.filter(ok);
  let lo = Math.min(...fin), hi = Math.max(...fin);
  const minSpan = atr * 2;
  if (hi - lo < minSpan) { const mid = (hi + lo) / 2; lo = mid - minSpan / 2; hi = mid + minSpan / 2; }
  const pad = (hi - lo) * 0.05 || price * 0.01;
  lo -= pad; hi += pad;
  if (!(hi > lo)) { lo = price * 0.95; hi = price * 1.05; }
  const Y = v => top + (hi - v) / (hi - lo) * (bot - top);
  const Yc = v => Math.max(top, Math.min(bot, Y(v)));

  const X0 = 74, LX = 516, WX = 534, PX0 = 556, PBAR = 24, HX = 642, RX = W - 8, MAX_BAR = 100;
  const pickItems = [];
  const regPick = item => { const idx = pickItems.length; pickItems.push(item); return idx; };

  let g = `<text class="lv-hdr" x="${X0 + 8}" y="15">KEY LEVELS (7D TOUCH)</text>` +
    `<text class="lv-hdr" x="${LX - 14}" y="15" text-anchor="end">NOW · GEX · PLAN / SWEEP</text>` +
    `<text class="lv-hdr" x="${WX}" y="15" text-anchor="middle">WALLS</text>` +
    `<text class="lv-hdr" x="${PX0 + 2}" y="15">PAIN</text>` +
    `<text class="lv-hdr" x="${RX}" y="15" text-anchor="end">HL LIQUIDATIONS</text>` +
    `<line x1="${LX}" x2="${LX}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".4"/>` +
    `<line x1="${PX0 - 4}" x2="${PX0 - 4}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".4"/>` +
    `<line x1="${HX}" x2="${HX}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".45"/>`;

  for (let k = 0; k <= 6; k++) {
    const v = lo + (hi - lo) * k / 6;
    g += `<line x1="${X0}" x2="${RX}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)" stroke-opacity=".28"/>` +
      `<text x="${X0 - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${esc(axp(v))}</text>`;
  }

  /* 1. 24h Session-Vol Range Bracket (50% & 80% around NOW) */
  if (r24) {
    const y80t = Yc(r24.hi80), y80b = Yc(r24.lo80), y50t = Yc(r24.hi50), y50b = Yc(r24.lo50);
    const rTip = `24h session-vol range (${ioWord(r.intraday_odds)}): 50% ${axp(r24.lo50)}..${axp(r24.hi50)} · 80% ${axp(r24.lo80)}..${axp(r24.hi80)}` +
      (ok(r24.dn20) ? ` · 20%-noise stop -${pct(r24.dn20, 1)} / +${pct(r24.up20, 1)}` : '');
    g += `<rect x="${X0}" y="${y80t.toFixed(1)}" width="${LX - X0}" height="${Math.max(1, y80b - y80t).toFixed(1)}" fill="var(--blue)" fill-opacity=".06" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y50t.toFixed(1)}" width="${LX - X0}" height="${Math.max(1, y50b - y50t).toFixed(1)}" fill="var(--blue)" fill-opacity=".10" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y80t.toFixed(1)}" width="4" height="${Math.max(1, y80b - y80t).toFixed(1)}" fill="var(--blue)" fill-opacity=".45" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y50t.toFixed(1)}" width="4" height="${Math.max(1, y50b - y50t).toFixed(1)}" fill="var(--blue)" fill-opacity=".9" data-tip="${esc(rTip)}"/>` +
      `<line x1="${X0}" x2="${X0 + 10}" y1="${y80t.toFixed(1)}" y2="${y80t.toFixed(1)}" stroke="var(--blue)" stroke-opacity=".75"/>` +
      `<line x1="${X0}" x2="${X0 + 10}" y1="${y80b.toFixed(1)}" y2="${y80b.toFixed(1)}" stroke="var(--blue)" stroke-opacity=".75"/>`;
  }

  /* 2. Daily Pullback Plan risk band & lines */
  if (plan) {
    g += `<rect x="${X0}" y="${Math.min(Yc(plan.limit), Yc(plan.stop)).toFixed(1)}" width="${LX - X0}" height="${Math.abs(Yc(plan.limit) - Yc(plan.stop)).toFixed(1)}" fill="var(--risk)" fill-opacity=".45"/>`;
    [[plan.limit, 'var(--amber)', 'Pullback entry'], [plan.stop, 'var(--strong)', 'Pullback stop'], [plan.target, 'var(--good)', 'Pullback target']].forEach(([v, c, lbl]) => {
      if (!ok(v)) return;
      const y = Yc(v);
      const pid = regPick({ price: v, kind: 'Plan', label: `${lbl} (${plan.side})`, p_touch: null, usd: null });
      const tipTxt = `${lbl} (${plan.side}): ${axp(v)} (${spct((v - price) / price, 1)}) · click to inspect`;
      g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c}" stroke-dasharray="5,4" stroke-width="1.4"/>` +
        `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
    });
  }

  /* 3. Daily Key Levels + Measured Intraday DRAW Levels */
  levels.forEach(x => {
    const y = Yc(x.price), eq = (x.tags || []).includes('equal_highs') || (x.tags || []).includes('equal_lows'), brk = x.finding === 'BREAKS';
    const tipTxt = `${x.label} · ${axp(x.price)} (${spct(x.dist_frac, 1)}${ok(x.p_touch) ? ', ' + pct(x.p_touch, 0) + ' 7d touch' : ''}${x.finding ? ' · ' + x.finding : ''}) · click to inspect`;
    const pid = regPick({ price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    x._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${brk ? 'var(--warn)' : 'var(--muted)'}" stroke-width="${brk || eq ? 1.8 : 1.05}" stroke-opacity="${brk || eq ? 0.88 : 0.65}"${brk ? ' stroke-dasharray="5,3"' : x.draw ? '' : ' stroke-dasharray="2,3"'}/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });
  intraLevels.forEach(x => {
    const y = Yc(x.price), isEq = x.kind === 'equal_1h';
    const tipTxt = `${x.label} (DRAW) · ${axp(x.price)} (${spct(x.dist_frac, 1)}) · click to inspect`;
    const pid = regPick({ price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    x._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--good)" stroke-width="${isEq ? 1.9 : 1.2}" stroke-opacity=".85"${isEq ? '' : ' stroke-dasharray="4,3"'}/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });
  if (ap) {
    if (ap.stop !== null) {
      g += `<rect x="${X0}" y="${Math.min(Yc(ap.entry), Yc(ap.stop)).toFixed(1)}" width="${LX - X0}" height="${Math.abs(Yc(ap.entry) - Yc(ap.stop)).toFixed(1)}" fill="var(--risk)" fill-opacity=".35"/>`;
    }
    [[ap.entry, 'var(--amber)', 'Your entry', ''], [ap.stop, 'var(--warn)', 'Your stop', '5,3'], [ap.target, 'var(--good)', 'Your target', '']].forEach(([v, c, lbl, dash]) => {
      if (!ok(v)) return;
      const y = Yc(v);
      g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`;
    });
  }

  /* 4. Deribit GEX Walls / Flip / Pin */
  gexMarkers.forEach(q => {
    const y = Yc(q.px);
    const tipTxt = `${q.lbl}: ${axp(q.px)} (${spct((q.px - price) / price, 1)}${ok(q.usd) ? ' · ' + kbig(q.usd) + '/1%' : ''}) · click to inspect`;
    const pid = regPick({ price: q.px, kind: 'GEX', label: q.lbl, p_touch: null, usd: q.usd });
    q._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${q.color}" stroke-dasharray="4,3" stroke-width="1.5" stroke-opacity=".88"/>` +
      `<polygon class="lv-hit" points="${LX - 4},${y.toFixed(1)} ${LX},${(y - 4).toFixed(1)} ${LX + 4},${y.toFixed(1)} ${LX},${(y + 4).toFixed(1)}" fill="${q.color}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });

  /* 5. Active Intraday 15m/1h Sweep Bracket */
  if (sw0 && ok(sw0.entry) && ok(sw0.stop) && ok(sw0.target)) {
    const yE = Yc(sw0.entry), yS = Yc(sw0.stop), yT = Yc(sw0.target), bx = LX - 8;
    const swCol = sw0.side === 'long' ? 'var(--long)' : 'var(--short)';
    const swTip = `${sw0.interval} ${sw0.side.toUpperCase()} sweep (${sw0.tier || 'UNTESTED'}): swept ${sw0.level_label} (${axp(sw0.level_px)}), stop ${axp(sw0.stop)} (${pct(sw0.stop_frac, 2)}), target ${axp(sw0.target)} (${num(sw0.r_multiple, 1)}R)`;
    g += `<rect x="${bx - 3}" y="${Math.min(yE, yT).toFixed(1)}" width="6" height="${Math.max(2, Math.abs(yT - yE)).toFixed(1)}" fill="var(--good)" fill-opacity=".30" data-tip="${esc(swTip)}"/>` +
      `<rect x="${bx - 3}" y="${Math.min(yE, yS).toFixed(1)}" width="6" height="${Math.max(2, Math.abs(yS - yE)).toFixed(1)}" fill="var(--warn)" fill-opacity=".42" data-tip="${esc(swTip)}"/>` +
      `<line x1="${bx}" x2="${bx}" y1="${Math.min(yS, yT).toFixed(1)}" y2="${Math.max(yS, yT).toFixed(1)}" stroke="${swCol}" stroke-width="2"/>` +
      `<line x1="${bx - 6}" x2="${bx + 4}" y1="${yE.toFixed(1)}" y2="${yE.toFixed(1)}" stroke="var(--amber)" stroke-width="2"/>` +
      `<line x1="${X0}" x2="${bx + 4}" y1="${yS.toFixed(1)}" y2="${yS.toFixed(1)}" stroke="var(--warn)" stroke-dasharray="3,2" stroke-width="1.3"/>` +
      `<line x1="${X0}" x2="${bx + 4}" y1="${yT.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="var(--good)" stroke-dasharray="3,2" stroke-width="1.3"/>`;
  }

  /* 6. Book Walls Lane */
  walls.forEach(w => {
    const y = Yc(w.px), col = w.side === 'bid' ? 'var(--good)' : 'var(--warn)', spoof = w.classification === 'concentrated_spoofable';
    const wLbl = `Book ${w.side === 'bid' ? 'bid' : 'ask'} wall (${words(w.classification)})`;
    const tipTxt = `${wLbl}: ${kbig(w.usd)} at ${axp(w.px)} (${spct(w.dist_frac, 1)}) · click to inspect`;
    const pid = regPick({ price: w.px, kind: 'Wall', label: wLbl, p_touch: w.p_touch, usd: w.usd });
    g += `<rect class="lv-hit" x="${WX - 4.5}" y="${(y - 4.5).toFixed(1)}" width="9" height="9" rx="1.5" fill="${spoof ? 'var(--surface)' : col}" stroke="${col}" stroke-width="${spoof ? 1.8 : 1}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });

  /* 7. Underwater Pain Zones Bars */
  const painItems = [];
  if (painZones.length) {
    const maxP = Math.max(1, ...painZones.map(z => z.value_usd));
    painZones.forEach(z => {
      const y = Yc(z.px), yTop = ok(z.hi_px) ? Yc(z.hi_px) : y - 4, yBot = ok(z.lo_px) ? Yc(z.lo_px) : y + 4;
      const bw = Math.max(4, (z.value_usd / maxP) * PBAR);
      const col = z.side === 'long' ? 'var(--long)' : 'var(--short)';
      const pLbl = `Trapped ${z.side === 'long' ? 'longs' : 'shorts'} (${z.side === 'long' ? 'breakeven supply' : 'breakeven cover'})`;
      const tipTxt = `${pLbl}: ${kbig(z.value_usd)} near ${axp(z.px)} (${spct(z.dist_frac, 1)}${ok(z.p_touch) ? ', ' + pct(z.p_touch, 0) + ' 7d touch' : ''}) · click to inspect`;
      const pid = regPick({ price: z.px, kind: 'Pain', label: pLbl, p_touch: z.p_touch, usd: z.value_usd });
      g += `<rect class="lv-hit" x="${PX0}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(4, yBot - yTop).toFixed(1)}" rx="1.5" fill="${col}" fill-opacity=".68" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
      painItems.push({ z, pid, tipTxt, col, rawY: y, y, prio: z.value_usd });
    });
  }

  /* 8. HL Liquidation Histogram Bars (crimson exclusively for liquidation risk) */
  const maxV = Math.max(1, ...bins.map(b => b.value_usd));
  const barW = b => Math.max(2, b.value_usd / maxV * MAX_BAR);
  if (bins.length) {
    bins.forEach(b => {
      const y1 = Yc(b.hi_px), y2 = Yc(b.lo_px), w = barW(b);
      const lLbl = `HL ${b.side === 'long' ? 'long' : 'short'} liq${b.cluster ? ' cluster' : ''}`;
      const tipTxt = `${b.side === 'long' ? 'Longs' : 'Shorts'} liquidated: ${kbig(b.value_usd)} near ${axp(b.px)} (${spct(b.dist_frac, 1)}${b.cluster ? ', cluster' : ''}) · click to inspect`;
      const pid = regPick({ price: b.px, kind: 'HL Liq', label: lLbl, p_touch: b.p_touch, usd: b.value_usd });
      b._pid = pid; b._tip = tipTxt;
      g += `<rect class="lv-hit" x="${(RX - w).toFixed(1)}" y="${y1.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(2, y2 - y1 - 1).toFixed(1)}" fill="var(--crimson)" fill-opacity="${b.cluster ? 0.80 : 0.28}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
    });
  }

  /* 9. NOW Price Line & Selected Pick Highlight (drawn UNDER all text labels) */
  g += `<line x1="${X0}" x2="${RX}" y1="${Yc(price).toFixed(1)}" y2="${Yc(price).toFixed(1)}" stroke="var(--strong)" stroke-width="1.9"/>`;
  const sel = S.levels.pick;
  if (sel && ok(sel.price) && sel.price >= lo && sel.price <= hi) {
    const sy = Yc(sel.price);
    g += `<line x1="${X0}" x2="${RX}" y1="${sy.toFixed(1)}" y2="${sy.toFixed(1)}" stroke="var(--amber)" stroke-width="1.6" stroke-dasharray="6,3"/>` +
      `<circle cx="${X0}" cy="${sy.toFixed(1)}" r="4" fill="var(--amber)" stroke="var(--surface)" stroke-width="1.5"/>` +
      `<circle cx="${LX}" cy="${sy.toFixed(1)}" r="4" fill="var(--amber)" stroke="var(--surface)" stroke-width="1.5"/>`;
  }

  /* 10. All Collision-Free Text Labels (top Z-layer with clean surface halo) */
  if (painItems.length) {
    placeLadderLabels(painItems, top + 12, bot - 6, 15, 8).forEach(it => {
      g += `<text class="lv-hit" x="${PX0 + PBAR + 4}" y="${(it.ly + 4).toFixed(1)}" fill="${it.col}" style="font-size:10px" data-lvpick="${it.pid}" data-tip="${esc(it.tipTxt)}">${esc(kbig(it.z.value_usd))} ${it.z.side === 'long' ? 'L' : 'S'}</text>`;
    });
  }
  if (bins.length) {
    const clusterItems = bins.filter(b => b.cluster).map(b => ({ b, y: (Yc(b.hi_px) + Yc(b.lo_px)) / 2, prio: b.value_usd }));
    const CX = RX - MAX_BAR - 8;
    placeLadderLabels(clusterItems, top + 12, bot - 6, 15, 14).forEach(it => {
      const b = it.b, bx = RX - barW(b);
      if (bx - CX > 6 || Math.abs(it.ly - it.y) > 2.5) {
        g += `<line x1="${(CX + 4).toFixed(1)}" y1="${it.ly.toFixed(1)}" x2="${(bx - 2).toFixed(1)}" y2="${it.y.toFixed(1)}" stroke="var(--crimson)" stroke-opacity=".42" stroke-width="0.9"/>`;
      }
      g += `<text class="lv-hit" x="${CX.toFixed(1)}" y="${(it.ly + 4).toFixed(1)}" text-anchor="end" fill="var(--crimson)" data-lvpick="${b._pid}" data-tip="${esc(b._tip)}">${esc(kbig(b.value_usd))} ${b.side === 'long' ? 'longs' : 'shorts'}</text>`;
    });
  }

  /* 10. Left Label Lane (Key Daily + Measured Intraday Levels) */
  const levelItems = [
    ...intraLevels.map(x => ({ x, rawY: Yc(x.price), pref: x.above ? -4 : 11, y: Yc(x.price) + (x.above ? -4 : 11), prio: x.kind === 'equal_1h' ? 80 : 72, col: 'var(--good)', tag: (x.kind === 'equal_1h' ? (x.above ? 'EQ 1h H' : 'EQ 1h L') : 'Round') + ' · DRAW' })),
    ...levels.map(x => ({ x, rawY: Yc(x.price), pref: x.above ? -4 : 11, y: Yc(x.price) + (x.above ? -4 : 11), prio: x.finding === 'BREAKS' ? 70 : levelPriority(x), col: x.finding === 'BREAKS' ? 'var(--warn)' : '', tag: shortLevelTag(x.label) + (x.finding === 'BREAKS' ? ' · BREAKS' : '') })),
  ];
  placeLadderLabels(levelItems, top + 12, bot - 6, 15, 20).forEach(it => {
    const x = it.x;
    const tipTxt = `${x.label} · ${axp(x.price)} (${spct(x.dist_frac, 1)}${ok(x.p_touch) ? ', ' + pct(x.p_touch, 0) + ' 7d touch' : ''}) · click to inspect`;
    if (Math.abs(it.ly - (it.rawY + it.pref)) > 2.5) {
      g += `<line x1="${X0}" y1="${it.rawY.toFixed(1)}" x2="${X0 + 6}" y2="${(it.ly - 3).toFixed(1)}" stroke="${it.col || 'var(--muted)'}" stroke-opacity=".65" stroke-width="0.9"/>`;
    }
    g += `<text class="lv-hit" x="${X0 + 8}" y="${it.ly.toFixed(1)}"${it.col ? ` fill="${it.col}"` : ''} data-lvpick="${x._pid}" data-tip="${esc(tipTxt)}">${esc(it.tag)} ${esc(axp(x.price))}${ok(x.p_touch) ? ' · ' + pct(x.p_touch, 0) : ''}</text>`;
  });

  /* 11. Right-of-Canvas Label Lane (NOW, Your Plan, Sweeps, GEX, Pullback Plan) */
  const rightItems = [{ rawY: Yc(price), y: Yc(price) - 5, prio: 200, text: `NOW ${axp(price)}`, color: 'var(--strong)', cls: 'lv-now', pid: null, tip: '' }];
  if (ap) {
    if (ap.stop !== null) rightItems.push({ rawY: Yc(ap.stop), y: Yc(ap.stop) - 4, prio: 165, text: `STOP ${axp(ap.stop)}`, color: 'var(--warn)', cls: '', pid: null, tip: '' });
    if (ap.target !== null) rightItems.push({ rawY: Yc(ap.target), y: Yc(ap.target) - 4, prio: 160, text: `TARGET ${axp(ap.target)}`, color: 'var(--good)', cls: '', pid: null, tip: '' });
  }
  if (sw0 && ok(sw0.stop) && ok(sw0.target)) {
    const spid = regPick({ price: sw0.stop, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep stop`, p_touch: sw0.p_stop_24h, usd: null });
    const tpid = regPick({ price: sw0.target, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep target`, p_touch: null, usd: null });
    rightItems.push(
      { rawY: Yc(sw0.stop), y: Yc(sw0.stop) - 4, prio: 120, text: `${sw0.interval} swp stop ${axp(sw0.stop)}`, color: 'var(--warn)', cls: '', pid: spid, tip: `Sweep tight stop ${axp(sw0.stop)} (${pct(sw0.stop_frac, 2)}) · click to inspect` },
      { rawY: Yc(sw0.target), y: Yc(sw0.target) - 4, prio: 110, text: `${sw0.interval} swp tgt ${axp(sw0.target)}`, color: 'var(--good)', cls: '', pid: tpid, tip: `Sweep target ${axp(sw0.target)} (${num(sw0.r_multiple, 1)}R) · click to inspect` }
    );
  }
  gexMarkers.forEach(q => {
    rightItems.push({ rawY: Yc(q.px), y: Yc(q.px) - 4, prio: 95, text: `${q.tag} ${axp(q.px)}`, color: q.color, cls: '', pid: q._pid, tip: `${q.lbl} ${axp(q.px)} · click to inspect` });
  });
  if (plan) {
    const ep = regPick({ price: plan.limit, kind: 'Plan', label: `Pullback entry (${plan.side})`, p_touch: null, usd: null });
    const sp = regPick({ price: plan.stop, kind: 'Plan', label: `Pullback stop (${plan.side})`, p_touch: null, usd: null });
    const tp = regPick({ price: plan.target, kind: 'Plan', label: `Pullback target (${plan.side})`, p_touch: null, usd: null });
    rightItems.push(
      { rawY: Yc(plan.limit), y: Yc(plan.limit) - 4, prio: 70, text: `plan entry ${axp(plan.limit)}`, color: 'var(--amber)', cls: '', pid: ep, tip: `Daily pullback entry ${axp(plan.limit)} · click to inspect` },
      { rawY: Yc(plan.stop), y: Yc(plan.stop) - 4, prio: 65, text: `plan stop ${axp(plan.stop)}`, color: 'var(--strong)', cls: '', pid: sp, tip: `Daily pullback stop ${axp(plan.stop)} · click to inspect` },
      { rawY: Yc(plan.target), y: Yc(plan.target) - 4, prio: 60, text: `plan tgt ${axp(plan.target)}`, color: 'var(--good)', cls: '', pid: tp, tip: `Daily pullback target ${axp(plan.target)} · click to inspect` }
    );
  }
  const RX_LBL = LX - 16;
  placeLadderLabels(rightItems, top + 12, bot - 6, 15, 11).forEach(it => {
    if (Math.abs(it.ly - (it.rawY - 4)) > 3.5) {
      g += `<line x1="${LX - 12}" y1="${it.rawY.toFixed(1)}" x2="${RX_LBL + 2}" y2="${(it.ly - 3).toFixed(1)}" stroke="${it.color}" stroke-opacity=".65" stroke-width="0.9"/>`;
    }
    const hitAttr = it.pid !== null ? ` data-lvpick="${it.pid}" data-tip="${esc(it.tip)}"` : '';
    const cls = [it.cls, it.pid !== null ? 'lv-hit' : ''].filter(Boolean).join(' ');
    g += `<text${cls ? ` class="${cls}"` : ''} x="${RX_LBL}" y="${it.ly.toFixed(1)}" text-anchor="end" fill="${it.color}"${hitAttr}>${esc(it.text)}</text>`;
  });

  if (!layerOverride) S.levels.pickItems = pickItems;
  const farHtml = gexFar.length
    ? `<div class="lv-pills" style="margin-top:4px"><span class="muted" style="font-size:11px">Outside chart scale:</span>${gexFar.map(q =>
        `<button type="button" class="lv-pill" data-lvraw="${q.px}|GEX|${esc(q.lbl)}">${q.px > price ? '▲' : '▼'} ${esc(q.tag)} ${esc(axp(q.px))} (${spct((q.px - price) / price, 0)})</button>`
      ).join('')}</div>` : '';
  const legParts = [];
  if (L.levels) legParts.push('<span><i style="background:var(--muted)"></i>key level (thick: equal H/L)</span>');
  if (L.range24h && r24) legParts.push('<span><i style="background:var(--blue)"></i>24h 50%/80% vol range</span>');
  if (L.gex && gexMarkers.length) legParts.push('<span><i style="background:var(--good)"></i>GEX call wall</span><span><i style="background:var(--short)"></i>put wall</span><span><i style="background:var(--amber)"></i>gamma flip</span>');
  if (L.walls) legParts.push('<span><i style="background:var(--good)"></i>bid / <i style="background:var(--warn)"></i>ask wall (hollow: 1–3 orders)</span>');
  if (L.pain) legParts.push('<span><i style="background:var(--long)"></i>trapped longs / <i style="background:var(--short)"></i>shorts</span>');
  if (L.liqs) legParts.push('<span><i style="background:var(--crimson)"></i>HL liquidations (solid: cluster)</span>');
  return `<svg class="ladder" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(r.coin)} unified price ladder">${g}</svg>
    ${farHtml}
    <div class="legend" style="margin-top:6px;margin-bottom:0">${legParts.join('')}<span class="muted" style="margin-left:auto">Click any level, wall, or cluster to inspect stop risk</span></div>`;
}
function levelsBento(r) {
  const io = r.intraday_odds, gx = r.gex, pos = r.positioning, mf = r.micro_flow;
  const sws = r.sweeps || [], pl = r.plan;

  /* 1. Session & Noise Floor */
  let t1Cls = '', t1Val = '1h data needed', t1Sub = `ATR ${pct(r.atr_frac, 1)}`;
  if (io && Array.isArray(io.horizons)) {
    const sessShort = String(io.current_session || '').split(' (')[0] || 'Session';
    const h24 = io.horizons.find(h => h.hours === 24) || io.horizons[0];
    t1Cls = ok(io.next_4h_mult) ? (io.next_4h_mult >= 1.2 ? 'warn' : io.next_4h_mult <= 0.9 ? 'good' : 'blue') : 'blue';
    t1Val = `${sessShort} · ${num(io.next_4h_mult, 2)}x`;
    t1Sub = (h24 && ok(h24.stop_20pct_dn))
      ? `24h 20% stop: -${pct(h24.stop_20pct_dn, 1)} / +${pct(h24.stop_20pct_up, 1)}${io.is_weekend_now ? ' · wknd' : ''}`
      : `vol ${num(io.vol_regime_ratio, 2)}x baseline`;
  }

  /* 2. Deribit GEX Regime */
  let t2Cls = '', t2Val = 'Unavailable', t2Sub = 'BTC · ETH · SOL only';
  if (gx) {
    const exp = gx.next_expiry || {};
    const net = gx.net_gex_1pct_usd || 0;
    t2Cls = gx.regime === 'pinning' ? 'good' : gx.regime === 'accelerating' ? 'warn' : 'blue';
    t2Val = gx.regime === 'pinning' ? '+GEX Pinning' : gx.regime === 'accelerating' ? '-GEX Accelerating' : 'Neutral GEX';
    const pinTxt = ok(exp.top_pin_strike) ? ` · Pin ${axp(exp.top_pin_strike)} (${num(exp.hours_to_expiry, 0)}h)` : '';
    t2Sub = `Net ${net >= 0 ? '+' : '-'}${kbig(Math.abs(net))}/1%${pinTxt}`;
  }

  /* 3. HL Positioning */
  const st = (S.levels.status || r.liq || {}).status;
  let t3Cls = '', t3Val = st === 'reading' ? 'Sweeping 1,200…' : 'Pending map', t3Sub = 'Hyperliquid cohorts & HLP';
  if (pos) {
    const divShort = {
      whales_long_active_short: ['Whales L · Active S', 'long'],
      whales_short_active_long: ['Whales S · Active L', 'short'],
      aligned_long: ['Aligned Long', 'long'],
      aligned_short: ['Aligned Short', 'short'],
      balanced: ['Cohorts Balanced', ''],
    };
    const [dTxt, dCls] = divShort[pos.divergence] || ['Cohorts Balanced', ''];
    t3Val = dTxt; t3Cls = dCls;
    const hlp = pos.hlp;
    if (hlp && hlp.side && hlp.side !== 'flat') {
      t3Sub = `HLP ${hlp.side === 'long' ? 'L' : 'S'} ${kbig(Math.abs(hlp.net_usd || 0))}${ok(hlp.oi_share) ? ' (' + pct(hlp.oi_share, 1) + ' OI)' : ''}`;
    } else if (hlp) {
      t3Sub = 'HLP flat';
    } else {
      const wNet = (pos.cohorts && pos.cohorts.whale && pos.cohorts.whale.net_usd) || 0;
      t3Sub = `Whales net ${wNet >= 0 ? 'L' : 'S'} ${kbig(Math.abs(wNet))}`;
    }
    if (r.liq && r.liq.saved) t3Sub += ` · saved ${liqAge(r.liq.age_sec)} ago`;
  }

  /* 4. Intraday Flow */
  let t4Cls = '', t4Val = 'Unavailable', t4Sub = 'No funding snapshot';
  if (mf) {
    const flags = mf.flags || [];
    const warns = flags.filter(f => f.severity === 'warning');
    if (warns.length) {
      t4Cls = 'warn';
      t4Val = `▲ ${warns.length} Trap Flag${warns.length > 1 ? 's' : ''}`;
    } else if (flags.length) {
      t4Cls = 'amber';
      t4Val = `${flags.length} Flow Note${flags.length > 1 ? 's' : ''}`;
    } else {
      t4Cls = 'good';
      t4Val = 'Calm';
    }
    const fBits = [];
    if (ok(mf.funding_apr)) fBits.push(`Fund ${spct(mf.funding_apr, 0)}`);
    if (ok(mf.basis_bps)) fBits.push(`Basis ${mf.basis_bps >= 0 ? '+' : ''}${num(mf.basis_bps, 1)}bp`);
    t4Sub = fBits.join(' · ') || 'No acute trap flagged';
  }

  /* 5. Actionable Now */
  let t5Cls = '', t5Val = 'No Live Setup', t5Sub = 'No sweep · no pullback', simArg = esc(r.coin);
  if (sws.length) {
    const s0 = sws[0];
    t5Cls = s0.side === 'long' ? 'long' : 'short';
    t5Val = `${sws.length} Sweep${sws.length > 1 ? 's' : ''} · ${s0.interval} ${s0.side.toUpperCase()}`;
    t5Sub = `Safe ${ok(s0.max_safe_leverage) ? num(s0.max_safe_leverage, 1) + 'x' : 'n/a'} · ${s0.tier || 'UNTESTED'} 0.5%`;
    const spArg = ok(s0.stop_frac) && s0.stop_frac * 100 <= 20 ? `|${(s0.stop_frac * 100).toFixed(1)}` : '';
    simArg = `${esc(r.coin)}|${esc(s0.side)}${spArg}`;
  } else if (pl) {
    t5Cls = pl.state === 'in_zone' ? 'good' : pl.state === 'waiting' ? 'amber' : '';
    t5Val = `Pullback: ${words(pl.state)}`;
    t5Sub = `${pl.side} · ${pl.tier}${ok(pl.max_safe_leverage) ? ' · ' + num(pl.max_safe_leverage, 1) + 'x' : ''}`;
    if (['waiting', 'in_zone'].includes(pl.state)) {
      const spArg = ok(pl.stop_frac) && pl.stop_frac * 100 <= 20 ? `|${(pl.stop_frac * 100).toFixed(1)}` : '';
      simArg = `${esc(r.coin)}|${esc(pl.side)}${spArg}`;
    }
  }

  return `<div class="c12 lv-bento">
    <div class="lv-kpi ${t1Cls}"><div class="lv-kpi-k"><span>Session &amp; Noise Floor</span><span class="muted">${esc(ioTag(r.intraday_odds))}</span></div><div class="lv-kpi-v">${esc(t1Val)}</div><div class="lv-kpi-s">${esc(t1Sub)}</div></div>
    <div class="lv-kpi ${t2Cls}"><div class="lv-kpi-k"><span>Deribit GEX Regime</span><span class="muted">EST. SIGN</span></div><div class="lv-kpi-v">${esc(t2Val)}</div><div class="lv-kpi-s">${esc(t2Sub)}</div></div>
    <div class="lv-kpi ${t3Cls}"><div class="lv-kpi-k"><span>HL Positioning</span><span class="muted">UNCHECKED</span></div><div class="lv-kpi-v">${esc(t3Val)}</div><div class="lv-kpi-s">${esc(t3Sub)}</div></div>
    <div class="lv-kpi ${t4Cls}"><div class="lv-kpi-k"><span>Intraday Flow</span><span class="muted">PERP/SPOT</span></div><div class="lv-kpi-v">${esc(t4Val)}</div><div class="lv-kpi-s">${esc(t4Sub)}</div></div>
    <div class="lv-kpi ${t5Cls}"><div class="lv-kpi-k"><span>Actionable Now</span><button type="button" class="btn go" style="min-height:22px;padding:1px 8px;font-size:11px" data-sim="${simArg}">Trade Lab</button></div><div class="lv-kpi-v">${esc(t5Val)}</div><div class="lv-kpi-s">${esc(t5Sub)}</div></div>
  </div>`;
}
function levelInspectorCard(r) {
  const pick = S.levels.pick;
  if (!pick || !ok(pick.price)) {
    const qBtns = [];
    const nearLo = (r.levels || []).filter(x => !x.above && x.draw).sort((a, b) => a.dist_atr - b.dist_atr)[0];
    const nearHi = (r.levels || []).filter(x => x.above && x.draw).sort((a, b) => a.dist_atr - b.dist_atr)[0];
    const cw = r.gex && r.gex.call_wall;
    const pw = r.gex && r.gex.put_wall;
    if (nearLo) qBtns.push(`<button type="button" class="btn" data-lvraw="${nearLo.price}|Level|${esc(nearLo.label)}|${ok(nearLo.p_touch) ? nearLo.p_touch : ''}">Low ${esc(axp(nearLo.price))}</button>`);
    if (nearHi) qBtns.push(`<button type="button" class="btn" data-lvraw="${nearHi.price}|Level|${esc(nearHi.label)}|${ok(nearHi.p_touch) ? nearHi.p_touch : ''}">High ${esc(axp(nearHi.price))}</button>`);
    if (pw && ok(pw.px)) qBtns.push(`<button type="button" class="btn" data-lvraw="${pw.px}|GEX|Deribit Put Wall|">Put Wall ${esc(axp(pw.px))}</button>`);
    else if (cw && ok(cw.px)) qBtns.push(`<button type="button" class="btn" data-lvraw="${cw.px}|GEX|Deribit Call Wall|">Call Wall ${esc(axp(cw.px))}</button>`);
    return `<div class="lv-insp-head"><h2>Stop &amp; Level Inspector</h2><span class="lv-pill">click ladder</span></div>
      <p class="muted" style="margin-bottom:8px">Click any level, GEX wall, book wall, pain zone, or liquidation cluster on the price ladder to measure distance, 4h/24h wick-hit risk, and safe leverage.</p>
      ${qBtns.length ? `<div class="lv-acts">${qBtns.join('')}</div>` : ''}`;
  }
  const price = r.price, atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const distSigned = (pick.price - price) / price, distFrac = Math.abs(distSigned), distAtr = Math.abs(pick.price - price) / atr;
  const side = pick.price < price ? 'long' : pick.price > price ? 'short' : (pick.side || 'long');
  const key = [r.coin, side, Number(pick.price).toPrecision(6)].join('|');
  const cachedApi = S.levels.inspectCache[key];
  const exactP = cachedApi && cachedApi.trade_check && cachedApi.trade_check.p_stop;
  const estP = cachedStopRisk(r, distFrac, side);
  const pSrc = exactP || estP;
  const pTag = exactP ? 'exact 8k-path FHS' : S.levels.inspect.loading && S.levels.inspect.key === key ? 'checking FHS…' : estP ? 'band estimate' : 'unavailable';
  const safeLev = distFrac >= 0.0005 ? estimateSafeLev(distFrac, side, r) : null;
  const p4 = pSrc && ok(pSrc['4']) ? pSrc['4'] : null;
  const p24 = pSrc && ok(pSrc['24']) ? pSrc['24'] : null;
  const riskCls = ok(p24) ? (p24 >= 0.40 ? 'warn' : p24 <= 0.20 ? 'good' : '') : '';
  const stopPct = Math.min(20, Math.max(0.5, distFrac * 100));
  const simArg = distFrac >= 0.0005 ? `${esc(r.coin)}|${esc(side)}|${stopPct.toFixed(2)}` : esc(r.coin);
  const oddsBtn = ['BTC', 'ETH', 'SOL'].includes(r.coin) && distFrac >= 0.0005
    ? `<button type="button" class="btn" data-lvodds="${esc(r.coin)}|${esc(side)}|${pick.price}|">7d Odds</button>` : '';

  return `<div class="lv-insp-head">
      <h2>Stop &amp; Level Inspector</h2>
      <div class="lv-acts"><span class="lv-pill info">${esc(pick.kind || 'Level')}</span><button type="button" class="btn" style="min-height:24px;padding:1px 7px" data-lvclear="1" title="Clear selection">✕</button></div>
    </div>
    <div style="font-size:12.5px;margin-bottom:4px"><b style="color:var(--strong)">${esc(pick.label || 'Selected price')}</b> · <span class="mono" style="color:var(--amber);font-weight:700">${esc(px(pick.price))}</span></div>
    <div class="lv-insp-grid">
      <div class="lv-insp-cell"><span>Distance from NOW</span><b>${spct(distSigned, 2)} (${num(distAtr, 2)} ATR)</b></div>
      <div class="lv-insp-cell"><span>Stop role &amp; max safe lev</span><b class="${safeLev ? '' : 'liq'}">${esc(side)} stop · ${safeLev ? num(safeLev, 1) + 'x (3 stops)' : 'none (&lt;1x)'}</b></div>
      <div class="lv-insp-cell"><span>4h / 24h wick-hit risk</span><b class="${riskCls}">${ok(p4) ? pct(p4, 0) : na} / ${ok(p24) ? pct(p24, 0) : na}</b></div>
      <div class="lv-insp-cell"><span>${ok(pick.p_touch) ? '7d touch (Odds)' : ok(pick.usd) ? 'Size at level' : 'Risk source'}</span><b>${ok(pick.p_touch) ? pct(pick.p_touch, 0) : ok(pick.usd) ? esc(kbig(pick.usd)) : esc(pTag)}</b></div>
    </div>
    <p class="muted" style="font-size:11.5px;margin-bottom:8px">${ok(p24) ? (p24 >= 0.40 ? 'Inside ordinary 24h wick noise' : p24 <= 0.20 ? 'Outside 20%-noise 24h wick floor' : 'Moderate 24h wick-touch risk') + ` (${esc(pTag)} · ${esc(ioWord(r.intraday_odds))}).` : 'Pick a level away from NOW to inspect stop odds.'}</p>
    <div class="lv-acts"><button type="button" class="btn" data-lvplanpick="stop" title="Shift+S">Use as stop</button><button type="button" class="btn" data-lvplanpick="target" title="Shift+T">Use as target</button><button type="button" class="btn go" data-sim="${simArg}">Test in Trade Lab</button>${oddsBtn}</div>`;
}
/* ── Trade card: target before stop vs geometry and the fee break-even (paper only) ── */
/* Session odds verdict (docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md), read from the model's own evidence field */
"""
