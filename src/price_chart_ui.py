"""The price chart on every page: TradingView Lightweight Charts plus one drawing layer of our own.

`pcMount(hostId, key, spec)` draws a chart into #hostId. What a page may hand over in `spec`:

    kind, data, height, fmt, label, empty     the prices ('candles' or 'line') and how to print them
    volume    [{value}]                       one per bar, drawn in its own strip; busy bars stand out
    band      [{hi, lo}]                      one per bar: the day's high to low behind a line chart
    overlays  [{name, tone, data}]            averages; each is named at its end
    marks     [{price, label, short, tone, shape, strong, detail, prio}]   named prices, listed at the right edge
    profile   [{lo, hi, value}]               amounts by price, as bars behind the names
    ahead     [{bars, lo50, hi50, lo80, hi80, label}]   the range after the last bar; `aheadWords` says whose range it is
    zones     [{from, to, tone}]              a plan's risk and reward after the last bar
    notes     [{i, text, up}]                 a few words at one bar
    future    [{bars, label}]                 a known date after the last bar
    zoom      'recent' (the last `initialBars`) or 'fit' (all); a repaint that changes it moves the view
    lines, scalePrices, initialBars, rightOffset, onPick, loading, status

Nothing here fills a gap: a missing value stays a gap, a mark without a price is not drawn. Names, distances and test
results are words next to a shape, never colour alone. Loaded with the shared page kit (`src/web_chrome.py`).
"""
from __future__ import annotations

from src.web_vendor import LWC_URL

PRICE_CHART_CSS = r"""
/* Price charts (pcMount; TradingView Lightweight Charts, vendored) */
.pc-host { position: relative; width: 100%; min-height: 160px; }
.pc-node { position: absolute; inset: 0; display: flex; flex-direction: column; }
.pc-chart { position: relative; flex: 1 1 auto; min-height: 0; }
.pc-read {
  flex: 0 0 44px; height: 44px; overflow: hidden; padding: 0 2px 4px; display: flex; flex-direction: column; justify-content: flex-start; gap: 2px;
  font: 11.5px/19px var(--font-ui); font-variant-numeric: tabular-nums; color: var(--muted);
}
.pc-read-top, .pc-read-sub {
  display: flex; align-items: baseline; gap: 12px; height: 19px; line-height: 19px; min-width: 0; white-space: nowrap; overflow: hidden;
}
.pc-read-top > span, .pc-read-sub > span { flex: 0 0 auto; }
.pc-read-sub > .pc-near { flex: 1 1 auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; }
.pc-read b { color: var(--ink); font-weight: 600; }
.pc-read .pc-main { color: var(--strong); font-size: 12.5px; }
.pc-read .up { color: var(--good); }
.pc-read .dn { color: var(--bad); }
.pc-read .pc-near { color: var(--ink); }
.pc-read .pc-status { margin-left: auto; }
.pc-cap { margin: 8px 0 0; max-width: 92ch; font-size: 12px; line-height: 1.55; color: var(--muted); }
.pc-cap b { color: var(--ink); font-weight: 600; }
.pc-key { display: flex; flex-wrap: wrap; gap: 4px 16px; margin: 8px 0 0; padding: 0; list-style: none; font-size: 12px; color: var(--muted); }
.pc-key li { display: inline-flex; align-items: center; gap: 6px; }
.pc-key svg { flex: 0 0 12px; width: 12px; height: 12px; }
.pc-fallback { width: 100%; height: 100%; }
.pc-fallback p { margin: 4px 0 0; font-size: 11.5px; }
.pc-skel {
  position: relative; overflow: hidden; border-radius: var(--radius-sm); display: grid; place-items: center;
  color: var(--muted); font-size: 12.5px;
  background: repeating-linear-gradient(to bottom, transparent 0 calc(20% - 1px), color-mix(in srgb, var(--line) 55%, transparent) calc(20% - 1px) 20%);
}
.pc-skel::after {
  content: ""; position: absolute; inset: 0; transform: translateX(-100%);
  background: linear-gradient(90deg, transparent, color-mix(in srgb, var(--line) 50%, transparent), transparent);
  animation: pc-sweep 1.6s ease-in-out infinite;
}
.pc-skel span { position: relative; z-index: 1; padding: 4px 10px; border-radius: 999px; background: var(--surface); }
@keyframes pc-sweep { to { transform: translateX(100%); } }
@media (prefers-reduced-motion: reduce) { .pc-skel::after { animation: none; content: none; } }
"""

PRICE_CHART_JS = r"""
// ---- price charts (src/price_chart_ui.py): TradingView Lightweight Charts, vendored (src/web_vendor.py) ----
// The chart for `key` lives across repaints: a host replaced by innerHTML gets the same chart moved into it, so zoom
// and crosshair survive and data is re-sent only when it changes. The library loads once, on first use. If it cannot
// load, a plain SVG line of the closes is drawn.
const PC_LIB_URL = '__LWC_URL__';
const _PC = {};
let _pcLib = null, _pcSweepTimer = 0, _pcObserver = null;
function _pcEsc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function _pcVar(name, dflt, depth) {
  try {
    const v = (window.getComputedStyle(document.documentElement).getPropertyValue(name) || '').trim();
    const m = /^var\((--[a-z0-9-]+)\)$/i.exec(v);
    if (m && (depth || 0) < 4) return _pcVar(m[1], dflt, (depth || 0) + 1);
    return v || dflt;
  } catch { return dflt; }
}
function _pcColor(c, dflt) {
  if (!c) return dflt;
  const m = /^var\((--[a-z0-9-]+)\)$/i.exec(String(c).trim());
  return m ? _pcVar(m[1], dflt) : String(c);
}
function _pcTheme() {
  const panel = _pcVar('--panel', '#1a1f29'), accent = _pcVar('--amber', '#f5a623');
  return { bg: _pcVar('--surface', panel), ink: _pcVar('--ink', '#dce3ee'), strong: _pcVar('--strong', '#f8fafc'),
           muted: _pcVar('--muted', '#8b96a8'), line: _pcVar('--line', '#293140'), edge: _pcVar('--line-strong', '#3d485e'),
           up: _pcVar('--good', '#4fd18b'), down: _pcVar('--bad', '#f2636b'), warn: _pcVar('--warn', accent),
           forced: _pcVar('--crimson', '#f2636b'), blue: _pcVar('--blue', '#60a5fa'), accent,
           font: _pcVar('--font-mono', 'monospace'), ui: _pcVar('--font-ui', 'sans-serif') };
}
function _pcTone(t, name) {
  return ({ good: t.up, bad: t.down, warn: t.warn, forced: t.forced, accent: t.accent, blue: t.blue, ink: t.ink, strong: t.strong }[name]) || t.muted;
}
function _pcAlpha(c, a) {
  const m = /^#([0-9a-f]{6})$/i.exec(String(c || '').trim());
  if (!m) return c;
  const n = parseInt(m[1], 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
const _pcNum = v => typeof v === 'number' && isFinite(v);
const _pcPos = v => _pcNum(v) && v > 0;
function _pcBig(v) {
  const a = Math.abs(v);
  const s = (x, u) => x.toFixed(1).replace(/\.0$/, '') + u;
  return a >= 1e9 ? s(v / 1e9, 'B') : a >= 1e6 ? s(v / 1e6, 'M') : a >= 1e3 ? s(v / 1e3, 'K') : v.toFixed(a >= 10 ? 0 : 2);
}
const _pcPct = (v, d) => (v >= 0 ? '+' : '−') + Math.abs(v * 100).toFixed(d == null ? 1 : d) + '%';
const _PC_MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'];
function _pcDay(iso) { const m = /^(\d{4})-(\d{2})-(\d{2})/.exec(iso); return m ? `${_PC_MONTHS[+m[2] - 1]} ${+m[3]}` : iso; }
/* Axis dates: the library prints a lone day number where a month's name does not fit; a day here keeps its month */
function _pcTick(t, type) {
  const iso = _pcTime(t, false), hm = typeof t === 'number' ? new Date(t * 1000).toISOString().slice(11, 16) : '';
  return type === 0 ? iso.slice(0, 4) : type === 1 ? _PC_MONTHS[+iso.slice(5, 7) - 1] : type === 2 ? _pcDay(iso) : hm || _pcDay(iso);
}
function _pcAhead(spec) {
  return (spec && Array.isArray(spec.ahead) ? spec.ahead : []).filter(s => s && s.bars > 0 && [s.lo50, s.hi50, s.lo80, s.hi80].every(_pcPos));
}
function _pcChartOptions(t, spec) {
  const LC = window.LightweightCharts;
  const rightOffset = spec && typeof spec.rightOffset === 'number' ? spec.rightOffset : 3;
  return {
    layout: { background: { type: LC.ColorType.Solid, color: t.bg }, textColor: t.muted, fontFamily: t.font, fontSize: 11,
              attributionLogo: true, panes: { separatorColor: _pcAlpha(t.line, 0.7), separatorHoverColor: _pcAlpha(t.line, 0.7), enableResize: false } },
    grid: { vertLines: { visible: false }, horzLines: { color: _pcAlpha(t.line, 0.55) } },
    rightPriceScale: { borderVisible: false, entireTextOnly: true, scaleMargins: { top: 0.07, bottom: 0.07 } },
    timeScale: { borderColor: _pcAlpha(t.line, 0.9), timeVisible: !!(spec && spec.intraday), secondsVisible: false, rightOffset, tickMarkFormatter: _pcTick },
    crosshair: { mode: LC.CrosshairMode.Normal,
                 vertLine: { color: _pcAlpha(t.muted, 0.55), width: 1, style: LC.LineStyle.Solid, labelBackgroundColor: t.edge },
                 horzLine: { color: _pcAlpha(t.muted, 0.55), width: 1, style: LC.LineStyle.Solid, labelBackgroundColor: t.edge } },
  };
}
function _pcSeriesOptions(t, kind, spec, live) {
  /* Up candles hollow, down candles filled: told apart by shape, not only by colour */
  const base = kind === 'candles'
    ? { upColor: 'rgba(0,0,0,0)', downColor: t.down, borderUpColor: t.up, borderDownColor: t.down,
        wickUpColor: t.up, wickDownColor: t.down, priceLineColor: t.accent }
    : { color: t.accent, lineColor: t.accent, topColor: _pcAlpha(t.accent, 0.16), bottomColor: _pcAlpha(t.accent, 0), lineWidth: 2,
        priceLineColor: t.accent };
  if (spec && spec.fmt) {
    const z = (spec.data || []).map(b => Math.abs(b.close != null ? b.close : b.value)).filter(_pcPos).pop();
    base.priceFormat = { type: 'custom', formatter: spec.fmt, minMove: z ? Math.min(0.01, Math.pow(10, Math.floor(Math.log10(z)) - 4)) : 0.01 };
  }
  const pts = spec && Array.isArray(spec.scalePrices) ? spec.scalePrices.filter(_pcPos) : [];
  const cone = _pcAhead(spec).flatMap(s => [s.lo80, s.hi80]);
  if (pts.length || cone.length) {
    base.autoscaleInfoProvider = orig => {
      const res = orig();
      if (!res || !res.priceRange) return res;
      let lo = res.priceRange.minValue, hi = res.priceRange.maxValue;
      (live && !live() ? pts : pts.concat(cone)).forEach(p => { if (p < lo) lo = p; if (p > hi) hi = p; });
      return Object.assign({}, res, { priceRange: { minValue: lo, maxValue: hi } });
    };
  }
  return base;
}
/* Missing values stay gaps (whitespace rows); nothing is filled or bridged */
function _pcGapRows(rows) {
  return rows.map(p => (p.value == null || !isFinite(p.value)) ? { time: p.time } : { time: p.time, value: +p.value });
}
function _pcRows(spec) {
  return spec.kind === 'candles'
    ? spec.data.map(b => ({ time: b.time, open: +b.open, high: +b.high, low: +b.low, close: +b.close }))
    : _pcGapRows(spec.data);
}
function _pcSig(rows) {
  if (!rows.length) return '0';
  const a = rows[0], z = rows[rows.length - 1];
  return [rows.length, a.time, z.time, z.close != null ? z.close : z.value, z.high, z.low].join('|');
}
function _pcFmt(spec) {
  return (spec && spec.fmt) || (v => {
    const a = Math.abs(v);
    return Number(v).toLocaleString('en-US', { maximumFractionDigits: a >= 1000 ? 0 : a >= 1 ? 2 : 6 });
  });
}
function _pcTime(t, intraday) {
  if (typeof t === 'number') {
    const s = new Date(t * 1000).toISOString();
    return intraday ? s.slice(0, 16).replace('T', ' ') + ' UTC' : s.slice(0, 10);
  }
  if (t && typeof t === 'object' && t.year) return `${t.year}-${String(t.month).padStart(2, '0')}-${String(t.day).padStart(2, '0')}`;
  return String(t == null ? '' : t);
}
const _pcClose = r => r ? (r.close != null ? r.close : r.value) : null;
/* How a bar's volume compares with the 20 bars before it; null when fewer than 10 of those are known */
function _pcBusy(vol, i) {
  if (!vol || !vol[i] || !_pcNum(vol[i].value)) return null;
  const prev = vol.slice(Math.max(0, i - 20), i).map(v => v && v.value).filter(_pcPos);
  return prev.length >= 10 ? vol[i].value / (prev.reduce((a, b) => a + b, 0) / prev.length) : null;
}
/* The line above the chart: the bar under the cursor (the last bar when the cursor is away), or the range ahead */
function _pcReadout(e, param) {
  if (!e.read) return;
  const f = _pcFmt(e.spec), sd = param && param.seriesData, pt = param && param.point, bits = [];
  const at = param && _pcNum(param.logical) ? Math.round(param.logical) : null;
  const status = e.spec.status ? `<span class="pc-status">${_pcEsc(e.spec.status)}</span>` : '';
  const past = at != null && at > e.count - 1 ? at - (e.count - 1) : 0;
  const step = past ? _pcAhead(e.spec).find(s => s.bars >= past) : null;
  const near = pt ? _pcNear(e, pt) : null;
  if (step && !near) {
    bits.push(`<span class="pc-main"><b>${_pcEsc(step.label || past + ' bars ahead')}</b></span>`,
      `<span>${_pcEsc(e.spec.aheadWords || 'From usual movement alone')}: half the time <b>${f(step.lo50)}</b> to <b>${f(step.hi50)}</b></span>`, `<span>4 times in 5 <b>${f(step.lo80)}</b> to <b>${f(step.hi80)}</b></span>`);
  } else {
    let bar = sd && param.time !== undefined ? sd.get(e.series) : null;
    const hover = !!bar, i = hover && at != null ? at : e.lastI;
    const tm = hover ? param.time : (e.last && e.last.time);
    if (!bar) bar = e.last;
    if (!bar) { e.read.innerHTML = status; return; }
    const c = _pcClose(bar), now = _pcClose(e.last);
    bits.push(`<span>${_pcEsc(_pcTime(tm, e.spec.intraday))}</span>`);
    if (e.spec.kind === 'candles' && bar.open != null) {
      const ch = bar.open ? (bar.close - bar.open) / bar.open * 100 : 0;
      bits.push(`<span>O <b>${f(bar.open)}</b> H <b>${f(bar.high)}</b> L <b>${f(bar.low)}</b> C <b>${f(bar.close)}</b> ` +
                `<span class="${ch >= 0 ? 'up' : 'dn'}">${ch >= 0 ? '+' : ''}${ch.toFixed(2)}%</span></span>`);
    } else if (bar.value != null) {
      const prev = i > 0 ? _pcClose(e.rows[i - 1]) : null, ch = _pcPos(prev) ? bar.value / prev - 1 : null;
      bits.push(`<span>${_pcEsc(e.spec.name || 'Close')} <b>${f(bar.value)}</b>${ch == null ? '' : ` <span class="${ch >= 0 ? 'up' : 'dn'}">${_pcPct(ch, 2)}</span>`}</span>`);
      const bd = e.spec.band && e.spec.band[i];
      if (bd && _pcPos(bd.hi) && _pcPos(bd.lo)) bits.push(`<span>High <b>${f(bd.hi)}</b> Low <b>${f(bd.lo)}</b></span>`);
    }
    e.ov.forEach(o => {
      const d = sd ? sd.get(o.series) : null;
      if (d && d.value != null) bits.push(`<span>${_pcEsc(o.name)} <b>${f(d.value)}</b></span>`);
    });
    const v = e.spec.volume && e.spec.volume[i], busy = _pcBusy(e.spec.volume, i);
    if (v && _pcPos(v.value)) bits.push(`<span>Volume <b>${_pcBig(v.value)}</b>${busy != null && busy >= 1.5 ? ` (${busy.toFixed(1)}× usual)` : ''}</span>`);
    if (hover && i !== e.lastI && _pcPos(c) && _pcPos(now)) bits.push(`<span>Since then <span class="${now >= c ? 'up' : 'dn'}">${_pcPct(now / c - 1)}</span></span>`);
  }
  const sub = [];
  if (near) sub.push(`<span class="pc-near"><b>${_pcEsc(near.label)} ${f(near.price)}</b>${near.detail ? ': ' + _pcEsc(near.detail) : ''}</span>`);
  if (status) sub.push(status);
  const html = `<div class="pc-read-top">${bits.join('')}</div><div class="pc-read-sub">${sub.join('')}</div>`;
  if (html !== e.readHtml) { e.readHtml = html; e.read.innerHTML = html; }
}
function _pcLines(e, spec) {
  const LC = window.LightweightCharts, styles = [LC.LineStyle.Solid, LC.LineStyle.Dotted, LC.LineStyle.Dashed];
  e.lines.forEach(l => { try { e.series.removePriceLine(l); } catch {} });
  e.lines = (spec.lines || []).filter(l => l && isFinite(l.price) && l.price > 0).map(l => e.series.createPriceLine({
    price: +l.price, color: _pcColor(l.color, _pcTheme().muted), lineWidth: l.width || 1,
    lineStyle: styles[l.dash || 0] != null ? styles[l.dash || 0] : LC.LineStyle.Solid,
    axisLabelVisible: l.axisLabel !== false, title: String(l.title || ''),
  }));
}
function _pcOverlays(e, spec, t) {
  const LC = window.LightweightCharts, ovs = spec.overlays || [];
  const sig = ovs.map(o => o.name + ':' + _pcSig(o.data || [])).join(';');
  if (sig === e.ovSig) return;
  e.ov.forEach(o => { try { e.chart.removeSeries(o.series); } catch {} });
  e.ov = ovs.map(o => {
    const s = e.chart.addSeries(LC.LineSeries, { color: o.tone ? _pcTone(t, o.tone) : _pcColor(o.color, t.muted), lineWidth: o.width || 1, priceLineVisible: false,
                                                 lastValueVisible: false, crosshairMarkerVisible: false });
    s.setData(_pcGapRows(o.data || []));
    return { name: o.name, series: s };
  });
  e.ovSig = sig;
}
/* Volume in its own strip under the price, in one quiet colour; a bar at twice its usual volume or more stands out */
function _pcVolume(e, spec, t, force) {
  const LC = window.LightweightCharts, vol = Array.isArray(spec.volume) ? spec.volume : [];
  const on = !!LC.HistogramSeries && vol.some(v => v && _pcPos(v.value));
  if (!on) {
    if (e.vol) { try { e.chart.removeSeries(e.vol); } catch {} e.vol = null; e.volSig = ''; }
    return;
  }
  const last = vol[vol.length - 1] || {}, sig = [vol.length, e.sig, last.value].join('|');
  if (e.vol && sig === e.volSig && !force) return;
  if (!e.vol) {
    e.vol = e.chart.addSeries(LC.HistogramSeries, { priceLineVisible: false, lastValueVisible: false, priceFormat: { type: 'custom', minMove: 0.01, formatter: v => v > 0 ? _pcBig(v) : '0' } }, 1);
    try { e.vol.priceScale().applyOptions({ entireTextOnly: true, scaleMargins: { top: 0.22, bottom: 0 }, borderVisible: false }); } catch {}
    try { const ps = e.chart.panes(); ps[0].setStretchFactor(5.2); ps[1].setStretchFactor(1); } catch {}
    if (e.vol.attachPrimitive) e.vol.attachPrimitive(_pcLayer(null, (c, s) => { const k = _pcTheme(); c.font = `10.5px ${k.ui}`; c.fillStyle = k.muted; c.textAlign = 'left'; c.textBaseline = 'top'; c.fillText('Volume', s.height < 50 ? 50 : 2, 3); }));
  }
  e.vol.setData(e.rows.map((r, i) => {
    const v = vol[i] && vol[i].value;
    if (!_pcNum(v)) return { time: r.time };
    const busy = _pcBusy(vol, i);
    return { time: r.time, value: v, color: busy != null && busy >= 2 ? _pcAlpha(t.accent, 0.85) : _pcAlpha(t.muted, 0.42) };
  }));
  e.volSig = sig;
}

/* ── our own layer: what lies ahead, amounts by price, and named prices at the right edge ── */
function _pcLayer(under, over) {
  const view = (z, fn) => ({ zOrder: () => z, renderer: () => ({ draw: tg => tg.useMediaCoordinateSpace(s => {
    const c = s.context; c.save(); try { fn(c, s.mediaSize); } finally { c.restore(); }
  }) }) });
  const views = [under ? view('bottom', under) : null, over ? view('top', over) : null].filter(Boolean);
  return { attached(p) { this.redraw = p.requestUpdate; }, detached() { this.redraw = null; }, updateAllViews() {}, paneViews: () => views };
}
function _pcMarks(e) {
  const out = (e.spec.marks || []).filter(m => m && _pcPos(m.price)).map(m => Object.assign({ prio: 0, shape: 'ring' }, m));
  (e.spec.overlays || []).forEach(o => {
    const v = (o.data || []).filter(p => p && _pcPos(p.value)), z = v[v.length - 1];
    if (z && o.mark !== false) out.push({ price: z.value, label: o.name, tone: o.tone || 'muted', shape: 'line', prio: 60, detail: o.detail || '', line: false, tail: v.length ? (o.data || []).lastIndexOf(z) : null });
  });
  return out;
}
function _pcPlotW(e) {
  try { const w = e.chart.timeScale().width(); if (w > 0) return w; } catch {}
  return 0;
}
/* Room kept free at the right for the names of the marked prices */
function _pcGutter(e, W) {
  if (!(W > 0) || !_pcMarks(e).length) return 0;
  return W < 460 ? Math.round(Math.min(130, W * 0.42)) : Math.round(Math.min(252, W * 0.31));
}
function _pcGeom(e, size) {
  const ts = e.chart.timeScale(), x = i => ts.logicalToCoordinate(i);
  const xl = x(e.lastI), x0 = x(e.lastI - 1);
  const W = size.width, gut = _pcGutter(e, W);
  return { W, H: size.height, gut, xg: W - gut, x, xl: _pcNum(xl) ? xl : W, sp: _pcNum(xl) && _pcNum(x0) ? Math.max(0.2, xl - x0) : 6, y: p => e.series.priceToCoordinate(p) };
}
function _pcDrawUnder(e, c, size) {
  const g = _pcGeom(e, size), t = _pcTheme(), a = e.fade, sp = e.spec;
  /* each day's high to low behind a line chart */
  if (Array.isArray(sp.band) && sp.band.length) {
    const r = e.chart.timeScale().getVisibleLogicalRange() || { from: 0, to: e.count }, lo = Math.max(0, Math.floor(r.from)), hi = Math.min(sp.band.length - 1, Math.ceil(r.to));
    const w = Math.max(1, Math.min(6, g.sp * 0.55));
    c.fillStyle = _pcAlpha(t.accent, g.sp >= 3 ? 0.3 : 0.2);
    for (let i = lo; i <= hi; i++) {
      const b = sp.band[i]; if (!b || !_pcPos(b.hi) || !_pcPos(b.lo)) continue;
      const x = g.x(i), y1 = g.y(b.hi), y2 = g.y(b.lo);
      if (_pcNum(x) && _pcNum(y1) && _pcNum(y2)) c.fillRect(x - w / 2, y1, w, Math.max(1, y2 - y1));
    }
  }
  /* amounts by price, as bars from the right edge behind the names */
  const prof = (sp.profile || []).filter(b => b && _pcPos(b.lo) && _pcPos(b.hi) && _pcPos(b.value));
  if (prof.length && g.gut) {
    const max = Math.max(...prof.map(b => b.value));
    prof.forEach(b => {
      const y1 = g.y(b.hi), y2 = g.y(b.lo);
      if (!_pcNum(y1) || !_pcNum(y2) || y2 < 0 || y1 > g.H) return;
      const w = Math.max(2, b.value / max * (g.gut - 6)) * a;
      c.fillStyle = _pcAlpha(t.forced, b.value >= max * 0.5 ? 0.3 : 0.17);
      c.fillRect(g.W - w, y1 + 0.5, w, Math.max(1.5, y2 - y1 - 1));
    });
  }
  /* the range after the last bar */
  const cone = _pcAhead(sp), now = _pcClose(e.last);
  if (cone.length && _pcPos(now)) {
    const y0 = g.y(now), edge = (hi, lo) => {
      c.beginPath(); c.moveTo(g.xl, y0);
      cone.forEach(s => c.lineTo(g.x(e.lastI + s.bars), g.y(s[hi])));
      cone.slice().reverse().forEach(s => c.lineTo(g.x(e.lastI + s.bars), g.y(s[lo])));
      c.closePath();
    };
    edge('hi80', 'lo80'); c.fillStyle = _pcAlpha(t.blue, 0.13 * a); c.fill(); c.strokeStyle = _pcAlpha(t.blue, 0.4 * a); c.lineWidth = 1; c.stroke();
    edge('hi50', 'lo50'); c.fillStyle = _pcAlpha(t.blue, 0.2 * a); c.fill();
  }
  (sp.zones || []).filter(z => z && _pcPos(z.from) && _pcPos(z.to)).forEach(z => {
    const y1 = g.y(z.from), y2 = g.y(z.to), x1 = Math.min(g.xl + 2, g.xg);
    if (!_pcNum(y1) || !_pcNum(y2)) return;
    c.fillStyle = _pcAlpha(_pcTone(t, z.tone), 0.16 * a); c.fillRect(x1, Math.min(y1, y2), Math.max(0, g.xg - x1), Math.abs(y2 - y1));
  });
  (sp.future || []).filter(f => f && f.bars > 0).forEach(f => {
    const x = g.x(e.lastI + f.bars); if (!_pcNum(x) || x > g.xg - 2) return;
    c.strokeStyle = _pcAlpha(t.muted, 0.7 * a); c.lineWidth = 1; c.setLineDash([2, 3]); c.beginPath(); c.moveTo(x, 16); c.lineTo(x, g.H); c.stroke(); c.setLineDash([]);
    c.font = `10.5px ${t.ui}`; c.fillStyle = t.muted; c.textAlign = 'center'; c.textBaseline = 'top'; c.fillText(String(f.label || ''), Math.min(x, g.xg - 24), 2);
  });
  /* marked prices: a faint line under the candles, clearer after the last bar */
  _pcMarks(e).forEach(m => {
    const y = g.y(m.price); if (!_pcNum(y) || y < 0 || y > g.H) return;
    const col = _pcTone(t, m.tone), xm = Math.min(Math.max(0, g.xl), g.xg);
    if (m.line === false) {
      const xt = m.tail != null ? g.x(m.tail) : null; if (!_pcNum(xt) || xt > g.xg) return;
      c.lineWidth = 1; c.setLineDash([1.5, 3]); c.strokeStyle = _pcAlpha(col, 0.55 * a); c.beginPath(); c.moveTo(xt, y); c.lineTo(g.xg, y); c.stroke();
      return;
    }
    c.lineWidth = m.strong ? 1.6 : 1; c.setLineDash(m.shape === 'diamond' ? [5, 4] : m.shape === 'ring' ? [1.5, 3] : []);
    c.strokeStyle = _pcAlpha(col, (m.strong ? 0.6 : 0.26) * a); c.beginPath(); c.moveTo(0, y); c.lineTo(xm, y); c.stroke();
    c.strokeStyle = _pcAlpha(col, 0.9 * a); c.beginPath(); c.moveTo(xm, y); c.lineTo(g.xg, y); c.stroke();
  });
  c.setLineDash([]);
}
/* Push names apart so none overlap: each at least `gap` below the one above, all kept inside [lo, hi] */
function _pcSpread(items, lo, hi, gap) {
  const s = items.slice().sort((a, b) => a.y - b.y);
  s.forEach((it, i) => { it.ly = Math.max(lo, it.y, i ? s[i - 1].ly + gap : lo); });
  for (let i = s.length - 1, max = hi; i >= 0; i--) { if (s[i].ly > max) s[i].ly = max; max = s[i].ly - gap; }
  return s;
}
function _pcNames(e, g, gap) {
  const room = Math.max(1, Math.floor((g.H - 8) / gap)), inside = [], above = [], below = [];
  _pcMarks(e).forEach(m => {
    const y = g.y(m.price); if (!_pcNum(y)) return;
    (y < 0 ? above : y > g.H ? below : inside).push({ m, y });
  });
  /* beyond the view: the two that matter most each way, at the edge with an arrow */
  const edge = (arr, at, dir) => arr.sort((a, b) => b.m.prio - a.m.prio || Math.abs(a.y - at) - Math.abs(b.y - at)).slice(0, 2)
    .map(it => ({ m: it.m, y: it.y, off: dir }));
  const list = inside.concat(edge(above, 0, -1), edge(below, g.H, 1)).sort((a, b) => b.m.prio - a.m.prio).slice(0, room);
  return _pcSpread(list, gap / 2, g.H - gap / 2, gap);
}
function _pcShape(c, shape, x, y, col, bg) {
  c.fillStyle = col; c.strokeStyle = col; c.lineWidth = 1.6; c.setLineDash([]);
  c.beginPath();
  if (shape === 'dot') { c.arc(x, y, 3.6, 0, 7); c.fill(); }
  else if (shape === 'diamond') { c.moveTo(x, y - 4.6); c.lineTo(x + 4.6, y); c.lineTo(x, y + 4.6); c.lineTo(x - 4.6, y); c.closePath(); c.fill(); }
  else if (shape === 'bar') { c.fillRect(x - 4, y - 4, 8, 8); }
  else if (shape === 'box') { c.rect(x - 3.4, y - 3.4, 6.8, 6.8); c.fillStyle = bg; c.fill(); c.stroke(); }
  else if (shape === 'line') { c.lineWidth = 2; c.moveTo(x - 5, y); c.lineTo(x + 5, y); c.stroke(); }
  else { c.arc(x, y, 3, 0, 7); c.fillStyle = bg; c.fill(); c.stroke(); }
}
function _pcFit(c, s, w) {
  if (c.measureText(s).width <= w) return s;
  let k = s.length; while (k > 1 && c.measureText(s.slice(0, k) + '…').width > w) k--;
  return k > 1 ? s.slice(0, k).trimEnd() + '…' : '';
}
function _pcDrawOver(e, c, size) {
  const g = _pcGeom(e, size), t = _pcTheme(), f = _pcFmt(e.spec), now = _pcClose(e.last);
  c.globalAlpha = e.fade;
  /* a few words at single bars, such as the largest one-day move */
  (e.spec.notes || []).forEach(n => {
    const r = e.rows[n.i], x = g.x(n.i); if (!r || !_pcNum(x) || x < 12 || x > g.xg) return;
    c.font = `600 10.5px ${t.ui}`; c.textAlign = 'center'; c.textBaseline = 'middle'; const w = c.measureText(n.text).width + 8, by = e.spec.band || [];
    const far = k => { const q = e.rows[k], b = by[k] || {}; return n.up ? (q.high != null ? q.high : _pcPos(b.hi) ? b.hi : q.value) : (q.low != null ? q.low : _pcPos(b.lo) ? b.lo : q.value); };
    let best = null;
    [0, w / 2 - 5, 5 - w / 2].forEach(shift => {
      const at = x + shift; if (at < w / 2 + 1 || at > g.xg - w / 2 - 1) return;
      let end = null;
      for (let k = Math.max(0, n.i + Math.floor((at - w / 2 - x) / g.sp)); k <= Math.min(e.lastI, n.i + Math.ceil((at + w / 2 - x) / g.sp)); k++) {
        const v = far(k); if (_pcPos(v) && (end == null || (n.up ? v > end : v < end))) end = v;
      }
      const ye = end == null ? null : g.y(end);
      if (_pcNum(ye) && (!best || (n.up ? ye > best.y + 4 : ye < best.y - 4))) best = { y: ye, tx: at };
    });
    if (!best) return;
    const y = best.y, tx = best.tx;
    const ty = Math.max(9, Math.min(g.H - 9, y + (n.up ? -11 : 11))), own = g.y(n.up ? (r.high != null ? r.high : r.value) : (r.low != null ? r.low : r.value));
    if (_pcNum(own) && Math.abs(own - ty) > 16) {
      c.strokeStyle = _pcAlpha(n.up ? t.up : t.down, 0.75); c.lineWidth = 1; c.beginPath(); c.moveTo(x, ty + (n.up ? 7 : -7)); c.lineTo(x, own + (n.up ? -2 : 2)); c.stroke();
    }
    c.fillStyle = _pcAlpha(t.bg, 0.82); c.fillRect(tx - w / 2, ty - 7, w, 14); c.fillStyle = n.up ? t.up : t.down; c.fillText(n.text, tx, ty);
  });
  if (e.spec.kind !== 'candles' && _pcPos(now)) {
    const y = g.y(now); if (_pcNum(y) && g.xl <= g.W) { c.beginPath(); c.arc(g.xl, y, 6, 0, 7); c.fillStyle = t.bg; c.fill(); c.beginPath(); c.arc(g.xl, y, 4, 0, 7); c.fillStyle = t.accent; c.fill(); }
  }
  e.hits = [];
  if (!g.gut) return;
  const small = g.gut < 150;
  _pcNames(e, g, small ? 28 : 17).forEach(({ m, y, ly, off }) => {
    const col = _pcTone(t, m.tone), x = g.xg + (small ? 8 : 14);
    if (!off && Math.abs(ly - y) > 1) { c.strokeStyle = _pcAlpha(col, 0.6); c.lineWidth = 1; c.beginPath(); c.moveTo(g.xg, y); c.lineTo(x - 5, ly); c.stroke(); }
    c.font = `600 11px ${t.ui}`; c.textBaseline = 'middle'; c.textAlign = 'left';
    const price = f(m.price), pw = c.measureText(price).width, pct = !small && _pcPos(now) ? _pcPct(m.price / now - 1) : '';
    const left = x + 10, right = g.W - 4;
    const mark = () => {
      if (off) { c.fillStyle = col; c.beginPath(); c.moveTo(x, ly + off * 4.5); c.lineTo(x - 4.5, ly - off * 3); c.lineTo(x + 4.5, ly - off * 3); c.closePath(); c.fill(); }
      else _pcShape(c, m.shape, x, ly, col, t.bg);
      e.hits.push({ m, y: off ? null : y, ly, x: g.xg });
    };
    if (small) {   /* a narrow screen: the name above, its price and distance below */
      c.font = `${m.strong ? '600 ' : ''}10.5px ${t.ui}`; const nm = _pcFit(c, m.short || m.label.replace(/ average$/, ' avg'), right - left), wide = c.measureText(nm).width, far = _pcPos(now) ? _pcPct(m.price / now - 1, 0) : '';
      c.fillStyle = _pcAlpha(t.bg, 0.74); c.fillRect(x - 7, ly - 13, Math.min(right, left + Math.max(wide, pw + 34)) - x + 8, 26);
      c.fillStyle = t.ink; c.fillText(nm, left, ly - 6);
      c.font = `600 10.5px ${t.ui}`; c.fillStyle = t.strong; c.fillText(price, left, ly + 7); const w2 = c.measureText(price).width;
      c.font = `10.5px ${t.ui}`; if (left + w2 + 5 + c.measureText(far).width <= right) { c.fillStyle = t.muted; c.fillText(far, left + w2 + 5, ly + 7); }
      mark(); return;
    }
    c.font = `11px ${t.ui}`;
    const cw = pct ? c.measureText(pct).width + 8 : 0, name = _pcFit(c, m.label, right - left - pw - 6 - cw), nw = c.measureText(name).width;
    c.fillStyle = _pcAlpha(t.bg, 0.72); c.fillRect(x - 7, ly - 8, Math.min(right, left + pw + 6 + nw + cw) - x + 9, 16);
    mark();
    c.font = `600 11px ${t.ui}`; c.fillStyle = t.strong; c.fillText(price, left, ly);
    c.font = `${m.strong ? '600 ' : ''}11px ${t.ui}`; c.fillStyle = m.strong ? t.ink : t.muted; c.fillText(name, left + pw + 6, ly);
    if (pct) { c.fillStyle = t.muted; c.fillText(pct, left + pw + 6 + nw + 8, ly); }
  });
}
/* The named price under the cursor: its line anywhere, or its name in the right-hand list */
function _pcNear(e, pt) {
  let best = null, bd = 7;
  (e.hits || []).forEach(h => {
    const d = pt.x >= h.x ? Math.abs(h.ly - pt.y) : h.y == null ? 99 : Math.abs(h.y - pt.y);
    if (d < bd) { bd = d; best = h.m; }
  });
  return best;
}
function _pcRepaint(e) { if (e.layer && e.layer.redraw) { try { e.layer.redraw(); } catch {} } }
function _pcFadeIn(e) {
  let calm = true;
  try { calm = !window.requestAnimationFrame || window.matchMedia('(prefers-reduced-motion: reduce)').matches; } catch {}
  if (calm) { e.fade = 1; return; }
  const t0 = Date.now(), run = () => { e.fade = Math.min(1, (Date.now() - t0) / 320); _pcRepaint(e); if (e.fade < 1 && _PC[e.key] === e) window.requestAnimationFrame(run); };
  e.fade = 0; window.requestAnimationFrame(run);
}
function _pcUpdate(e, spec) {
  const wide = s => !!(s && ((s.marks || []).length || _pcAhead(s).length)), had = wide(e.spec), has = wide(spec);
  e.spec = spec;
  const spSig = (Array.isArray(spec.scalePrices) ? spec.scalePrices : []).concat(_pcAhead(spec).flatMap(s => [s.lo80, s.hi80])).join(',');
  if (spSig !== e.spSig) {
    e.spSig = spSig;
    const opts = _pcSeriesOptions(_pcTheme(), spec.kind, spec, e.live);
    if (!opts.autoscaleInfoProvider) opts.autoscaleInfoProvider = undefined;
    try { e.series.applyOptions(opts); } catch {}
  }
  const rows = _pcRows(spec), sig = _pcSig(rows);
  if (sig !== e.sig) {
    e.series.setData(rows); e.sig = sig; e.rows = rows; e.count = rows.length;
    e.lastI = rows.length - 1; while (e.lastI > 0 && _pcClose(rows[e.lastI]) == null) e.lastI--;
    e.last = rows[e.lastI];
  }
  _pcOverlays(e, spec, _pcTheme());
  _pcLines(e, spec);
  _pcVolume(e, spec, _pcTheme());
  _pcReadout(e, null);
  /* names or a range that come or go change the room needed at the right; a view the user moved is left alone */
  if (has !== had && e.mode && !e.touched) { _pcApplyRange(e, e.mode); if (has) _pcFadeIn(e); }
  /* the view follows the page's zoom button, whatever was drawn last; the same choice again leaves a moved view alone */
  if (spec.zoom && e.mode && (spec.zoom === 'fit') !== (e.mode === 'fit')) _pcApplyRange(e, spec.zoom);
  _pcRepaint(e);
}
function _pcApplyRange(e, mode) {
  if (!e || !e.chart) return;
  e.mode = mode; e.touched = false;
  const ts = e.chart.timeScale();
  const n = e.count || 0, keep = e.spec && e.spec.initialBars;
  const off = (e.spec && typeof e.spec.rightOffset === 'number') ? e.spec.rightOffset : 3;
  const recent = mode !== 'fit' && keep > 0 && n > keep, W = _pcPlotW(e), gut = _pcGutter(e, W), cone = _pcAhead(e.spec);
  if (W > 0 && ts.setVisibleLogicalRange && (gut || cone.length)) {
    const shown = recent ? Math.max(12, W < 460 ? Math.round(keep * 0.6) : keep) : n, ahead = cone.length ? cone[cone.length - 1].bars : 0;
    const sp = Math.max(0.5, (W - gut - 8) / (shown + ahead + 1)), from = n - shown - 0.5;
    ts.setVisibleLogicalRange({ from, to: from + W / sp });
  } else if (recent && ts.setVisibleLogicalRange) {
    ts.setVisibleLogicalRange({ from: Math.max(0, n - keep), to: n + off });
  } else {
    ts.fitContent();
  }
}
function pcZoom(key, mode) {
  const e = _PC[key];
  if (e && e.chart) _pcApplyRange(e, mode);
}
function _pcWatchTheme() {
  if (_pcObserver || typeof MutationObserver === 'undefined') return;
  _pcObserver = new MutationObserver(() => {
    const t = _pcTheme();
    Object.values(_PC).forEach(e => {
      if (!e.chart) return;
      try {
        const opts = _pcChartOptions(t, e.spec);
        delete opts.timeScale.rightOffset;   /* sending the margin again would scroll the chart away from its view */
        e.chart.applyOptions(opts);
        e.series.applyOptions(_pcSeriesOptions(t, e.spec.kind, e.spec, e.live));
        _pcLines(e, e.spec);
        e.ovSig = ''; _pcOverlays(e, e.spec, t);
        _pcVolume(e, e.spec, t, true);
        _pcRepaint(e);
      } catch {}
    });
  });
  _pcObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}
function _pcCreate(host, key, spec) {
  const LC = window.LightweightCharts, t = _pcTheme();
  const node = document.createElement('div'), box = document.createElement('div'), read = document.createElement('div');
  node.className = 'pc-node'; box.className = 'pc-chart'; read.className = 'pc-read'; read.setAttribute('aria-hidden', 'true'); read.setAttribute('data-raw', '1');
  node.appendChild(read); node.appendChild(box);
  host.innerHTML = ''; host.appendChild(node);
  const opts = Object.assign({ autoSize: true }, _pcChartOptions(t, spec), {});
  const chart = LC.createChart(box, opts);
  const e = { key, node, chart, series: null, read, readHtml: '', plotW: 0, lines: [], ov: [], ovSig: '', spSig: '', sig: '', spec: null, last: null, lastI: -1, rows: [], count: 0,
              vol: null, volSig: '', hits: [], fade: 1, mode: '', touched: false, layer: null };
  /* the range ahead widens the price scale only while the last bar is in view */
  e.live = () => { try { const r = chart.timeScale().getVisibleLogicalRange(); return !r || r.to >= e.lastI; } catch { return true; } };
  e.series = chart.addSeries(spec.kind === 'candles' ? LC.CandlestickSeries : (LC.AreaSeries || LC.LineSeries), _pcSeriesOptions(t, spec.kind, spec, e.live));
  e.spSig = (Array.isArray(spec.scalePrices) ? spec.scalePrices : []).concat(_pcAhead(spec).flatMap(s => [s.lo80, s.hi80])).join(',');
  if (e.series.attachPrimitive) {
    e.layer = _pcLayer((c, s) => _pcDrawUnder(e, c, s), (c, s) => _pcDrawOver(e, c, s));
    e.series.attachPrimitive(e.layer);
  }
  _PC[key] = e;
  _pcUpdate(e, spec);
  _pcApplyRange(e, spec.zoom || 'initial');
  if ((spec.marks || []).length || _pcAhead(spec).length) _pcFadeIn(e);
  /* a drag or a scroll moves the view; a plain click only picks a price */
  ['wheel', 'touchmove', 'mousemove'].forEach(ev => box.addEventListener(ev, m => { if (ev !== 'mousemove' || m.buttons) e.touched = true; }, { passive: true }));
  /* the plot has no width until its first layout, and a phone can turn: fit again only when width genuinely changes */
  const ts = chart.timeScale();
  e.plotW = _pcPlotW(e);
  if (ts.subscribeSizeChange) ts.subscribeSizeChange(() => {
    const pw = _pcPlotW(e);
    if (!e.touched && _PC[key] === e && pw > 0 && Math.abs(pw - (e.plotW || 0)) >= 2) {
      e.plotW = pw;
      _pcApplyRange(e, e.mode);
    }
  });
  chart.subscribeCrosshairMove(p => _pcReadout(e, p));
  /* spec.onPick(price, info): the page decides what a click near a price means (Levels inspects the nearest line) */
  chart.subscribeClick(p => {
    if (!e.spec.onPick || !p || !p.point) return;
    const at = y => (e.series.priceToCoordinate ? e.series.priceToCoordinate(y) : null);
    const hit = p.point.x != null && e.hits.length && p.point.x >= e.hits[0].x ? _pcNear(e, p.point) : null;
    if (hit) { e.spec.onPick(hit.price, { y: at(hit.price), priceToCoordinate: at }); return; }
    const v = e.series.coordinateToPrice(p.point.y);
    if (v != null && isFinite(v)) e.spec.onPick(+v, { y: p.point.y, priceToCoordinate: at });
  });
  _pcWatchTheme();
  return e;
}
/* The largest rise and the largest fall among the last `keep` days, each only when far outside the usual day */
function pcBigMoves(closes, times, keep) {
  const mv = []; for (let i = Math.max(1, closes.length - keep); i < closes.length; i++) if (_pcPos(closes[i]) && _pcPos(closes[i - 1])) mv.push([i, closes[i] / closes[i - 1] - 1]);
  if (mv.length < 15) return [];
  const mid = mv.map(m => Math.abs(m[1])).sort((a, b) => a - b)[mv.length >> 1], end = _pcTime(times[times.length - 1], false);
  const day = t => { const s = _pcTime(t, false); return _pcDay(s) + (new Date(end) - new Date(s) > 300 * 864e5 ? ', ' + s.slice(0, 4) : ''); };
  const pick = s => mv.filter(m => m[1] * s > 0).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))[0];
  return [pick(1), pick(-1)].filter(m => m && Math.abs(m[1]) >= Math.max(0.03, mid * 4)).map(([i, v]) => ({ i, up: v > 0, text: `${_pcPct(v, 0)} on ${day(times[i])}` }));
}
/* The key to the shapes, for the page to put under its chart */
function pcKey(items) {
  const g = { dot: '<circle cx="6" cy="6" r="3.6" fill="C"/>', diamond: '<path d="M6 1.4 10.6 6 6 10.6 1.4 6z" fill="C"/>', bar: '<rect x="2" y="2" width="8" height="8" fill="C"/>', box: '<rect x="2.6" y="2.6" width="6.8" height="6.8" fill="none" stroke="C" stroke-width="1.6"/>',
              line: '<path d="M1 6h10" stroke="C" stroke-width="2"/>', ring: '<circle cx="6" cy="6" r="3" fill="none" stroke="C" stroke-width="1.6"/>',
              shade: '<rect x="1" y="2" width="10" height="8" fill="C" opacity=".35"/>' };
  return `<ul class="pc-key">${items.map(([shape, col, text]) => `<li><svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true">${(g[shape] || g.ring).replace('C', col)}</svg>${_pcEsc(text)}</li>`).join('')}</ul>`;
}
/* What a chart's place shows while its prices are on the way: the same height, so nothing below it moves */
function pcSkeleton(height, message) {
  return `<div class="pc-skel" style="height:${height || 320}px" role="status"><span>${_pcEsc(message || 'Loading chart…')}</span></div>`;
}
function _pcFallbackSvg(spec) {
  const pts = (spec.data || []).map(b => {
    const raw = spec.kind === 'candles' ? b.close : b.value;
    return raw == null ? NaN : +raw;
  }).filter(v => isFinite(v));
  if (pts.length < 2) return `<p class="muted">${_pcEsc(spec.empty || 'No price history.')}</p>`;
  const W = 600, H = Math.max(120, (spec.height || 320) - 30), lo = Math.min(...pts), hi = Math.max(...pts), rng = (hi - lo) || 1;
  const poly = pts.map((v, i) => `${(i / (pts.length - 1) * W).toFixed(1)},${(H - 4 - (v - lo) / rng * (H - 8)).toFixed(1)}`).join(' ');
  const f = _pcFmt(spec);
  return `<div class="pc-fallback"><svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" preserveAspectRatio="none" role="img" ` +
         `aria-label="${_pcEsc(spec.label || 'price chart')}"><polyline fill="none" stroke="${_pcColor('var(--amber)', '#f5a623')}" ` +
         `stroke-width="1.5" points="${poly}"/></svg><p class="muted">Closes ${_pcEsc(f(lo))} to ${_pcEsc(f(hi))}. ` +
         `The interactive chart could not load, so this is a plain line.</p></div>`;
}
function pcLoad() {
  if (window.LightweightCharts) return Promise.resolve(true);
  if (_pcLib) return _pcLib;
  _pcLib = new Promise(resolve => {
    let settled = false;
    const done = ok => { if (settled) return; settled = true; resolve(!!ok && !!window.LightweightCharts); };
    const s = document.createElement('script');
    s.src = PC_LIB_URL; s.async = true;
    s.onload = () => done(true); s.onerror = () => done(false);
    setTimeout(() => done(false), 10000);
    document.head.appendChild(s);
  });
  return _pcLib;
}
function pcDispose(key) {
  const e = _PC[key];
  if (!e) return;
  delete _PC[key];
  if (e.chart) { try { e.chart.remove(); } catch {} }
}
/* Charts whose node is still detached a moment after a paint belong to a closed view: free them */
function _pcScheduleSweep() {
  if (_pcSweepTimer) return;
  _pcSweepTimer = setTimeout(() => {
    _pcSweepTimer = 0;
    Object.keys(_PC).forEach(k => { const e = _PC[k]; if (e.node && !e.node.isConnected) pcDispose(k); });
  }, 1500);
}
function pcMount(hostId, key, spec) {
  const host = document.getElementById(hostId);
  if (!host || !spec) return;
  host.classList.add('pc-host');
  if (spec.label) { host.setAttribute('role', 'img'); host.setAttribute('aria-label', spec.label); }
  _pcScheduleSweep();
  const data = Array.isArray(spec.data) ? spec.data : [];
  if (!data.length && spec.loading) {
    host.style.height = (spec.height || 320) + 'px';
    if (!(host.children && host.children.length && _PC[key])) host.innerHTML = pcSkeleton(spec.height, spec.loading);
    return;
  }
  if (!data.length) {
    pcDispose(key);
    host.style.height = '';
    host.innerHTML = `<p class="muted">${_pcEsc(spec.empty || 'No price history.')}</p>`;
    return;
  }
  host.style.height = (spec.height || 320) + 'px';
  const cur = _PC[key];
  if (cur && cur.chart) {
    if (cur.node.parentNode !== host) { host.innerHTML = ''; host.appendChild(cur.node); }
    _pcUpdate(cur, spec);
    return;
  }
  if (window.LightweightCharts) { _pcCreate(host, key, spec); return; }
  host.innerHTML = pcSkeleton(spec.height, 'Loading chart…');
  if (cur && cur.loading) { cur.spec = spec; cur.hostId = hostId; return; }
  _PC[key] = { loading: true, spec, hostId };
  pcLoad().then(ok => {
    const e = _PC[key];
    if (!e || !e.loading) return;
    delete _PC[key];
    const h = document.getElementById(e.hostId);
    if (!h) return;
    if (ok) _pcCreate(h, key, e.spec); else h.innerHTML = _pcFallbackSvg(e.spec);
  });
}
"""

PRICE_CHART_JS = PRICE_CHART_JS.replace("__LWC_URL__", LWC_URL)

__all__ = ["PRICE_CHART_CSS", "PRICE_CHART_JS"]
