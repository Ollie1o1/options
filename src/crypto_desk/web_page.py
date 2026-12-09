"""The `/crypto` cockpit page: one self-contained document with no external assets.

Design rule: crimson means liquidation or an account limit and nothing else. Every signal, ticket and
position is drawn on the same price rail, so the distance to liquidation is always visible to scale.
"""
from __future__ import annotations

from src.ui_fan_chart import FAN_CSS, FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js

CRYPTO_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Crypto Desk</title>
<style>
/*SHARED_CSS*/
.stat { display:inline-flex; align-items:center; gap:5px; font-size:12px; color:var(--muted); }
.stat:empty { display:none; }
.stat b { color:var(--strong); font-weight:700; }
.link { background:none; border:0; padding:0; color:var(--amber); cursor:pointer; font-weight:700; text-decoration:underline; text-underline-offset:3px; text-decoration-color:var(--line-strong); }
.link:hover { text-decoration-color:var(--amber); color:var(--strong); }
.tier { display:inline-flex; align-items:center; padding:1px 7px; border:1px solid currentColor; border-radius:4px; font-size:11px; font-weight:600; white-space:nowrap; }
.tier.LEAD,.tier.VALIDATED { color:var(--good); background:var(--good-bg); }
.tier.SPECULATIVE { color:var(--warn); background:var(--warn-bg); }
.tier.DEAD,.tier.NONE { color:var(--muted); background:var(--panel); }
.tier.DEAD { text-decoration:line-through; }
.gate { display:block; color:var(--muted); font-size:12px; max-width:46ch; } .gate.hard { color:var(--crimson); }
.meter { margin:0 0 12px; } .meter .cap { display:flex; justify-content:space-between; gap:12px; font-size:12.5px; }
.track { height:9px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:999px; overflow:hidden; margin-top:4px; }
.fill { height:100%; background:var(--amber); border-radius:999px; } .fill.over { background:var(--crimson); }
.pos { padding:12px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.pos:last-child { border-bottom:0; padding-bottom:0; }
.pos .top { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; margin-bottom:6px; }
.pos .top .btn:first-of-type { margin-left:auto; }
.name { color:var(--strong); font-weight:700; }
svg { display:block; max-width:100%; height:auto; }
svg text { font-family:var(--font-mono); fill:var(--muted); font-size:11px; }
.rail { width:100%; height:auto; overflow:visible; }
.alert { padding:9px 12px; border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; background:var(--panel); margin-bottom:8px; }
.alert:last-child { margin-bottom:0; }
.alert.CRITICAL { border-left-color:var(--crimson); background:var(--bad-bg); }
.alert.WARN { border-left-color:var(--warn); background:var(--warn-bg); }
.alert.INFO { border-left-color:var(--good); background:var(--good-bg); }
.pipes { display:flex; flex-wrap:wrap; gap:6px 20px; } .pipes span::before { content:"●"; margin-right:6px; }
.pipes .ok::before { color:var(--good); } .pipes .stale::before { color:var(--warn); content:"▲"; } .pipes .error::before { color:var(--crimson); content:"■"; } .pipes .off::before { color:var(--muted); content:"○"; }
dialog { width:min(940px,96vw); }
dl { display:grid; grid-template-columns:auto 1fr; gap:5px 18px; margin:0; font-size:12.5px; }
dt { color:var(--muted); } dd { margin:0; text-align:right; color:var(--strong); }
.check { display:flex; gap:10px; padding:4px 0; font-size:12.5px; } .check i { font-style:normal; width:1.2em; } .check span:last-child { margin-left:auto; color:var(--muted); text-align:right; }
.row2 { display:flex; flex-wrap:wrap; gap:10px; align-items:end; } .row2 > * { flex:1 1 130px; min-width:0; }
.err { color:var(--crimson); min-height:1.5em; }
#tip { position:fixed; pointer-events:none; background:var(--panel); border:1px solid var(--line-strong); padding:6px 10px; border-radius:6px; z-index:60; display:none; max-width:340px; color:var(--strong); box-shadow:var(--shadow-lg); font-size:12px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 16px; margin-bottom:6px; font-size:11.5px; color:var(--muted); }
.legend i { display:inline-block; width:14px; height:3px; margin-right:6px; vertical-align:middle; border-radius:2px; }
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }
.subpanel { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; min-width:0; }
.major-card { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; display:flex; flex-direction:column; gap:10px; min-width:0; }
.major-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 10px; }
.major-px { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 9px; }
.major-acts { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.verdict { font-weight:700; color:var(--strong); margin-bottom:4px; }
.compass { display:grid; grid-template-columns:repeat(auto-fit,minmax(205px,1fr)); gap:10px 12px; }
.pillar { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:9px 12px; min-width:0; }
.pillar.long { border-left-color:var(--long); } .pillar.short { border-left-color:var(--short); }
.pillar .ptop { display:flex; justify-content:space-between; gap:8px; align-items:baseline; margin-bottom:2px; font-size:12px; }
.pillar .pval { color:var(--strong); font-weight:700; margin:3px 0; }
.tag { display:inline-block; padding:1px 6px; border:1px solid var(--line); border-radius:4px; font-size:11px; color:var(--muted); background:var(--panel); }
.lean-long { color:var(--long); font-weight:700; } .lean-short { color:var(--short); font-weight:700; }
.mirror { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px 16px; }
@media (max-width:960px){ .mirror{grid-template-columns:1fr} }
.hm { width:100%; border-collapse:separate; border-spacing:4px; }
.hm th { border-bottom:0; text-align:center; padding:4px 6px; } .hm th:first-child { text-align:left; }
.hm td { border:1px solid var(--line); border-radius:5px; padding:7px 6px; text-align:center; cursor:pointer; transition:border-color .12s; }
.hm td:hover { border-color:var(--amber); }
.hm td.act { border-color:var(--strong); box-shadow:inset 0 0 0 1px var(--strong); }
.hm td b { display:block; color:var(--strong); font-size:13px; }
.hm td small { display:block; font-size:11px; color:var(--muted); }
.hm td.trap small { color:var(--crimson); font-weight:700; }
.tl-bar { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; margin-bottom:14px; }
.tl-ctrl { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px 14px; align-items:end; }
.ctx-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
.ctx-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); background:var(--panel); cursor:help; }
.ctx-pill.warning { color:var(--crimson); border-color:color-mix(in srgb,var(--crimson) 65%,var(--line)); background:var(--bad-bg); }
.ctx-pill.info { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
/*FAN_CSS*/
.ladder text { font-size:11px; paint-order:stroke; stroke:var(--panel); stroke-width:3px; stroke-linejoin:round; }
.ladder .lv-hdr { font-size:10px; letter-spacing:.04em; fill:var(--muted); opacity:.85; stroke:none; }
.ladder .lv-now { fill:var(--strong); font-weight:700; }
.lv-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 12px; margin-bottom:6px; }
.lv-head h2 { margin:0; }
.lv-acts { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.lv-chips { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.lv-chips .btn.on { border-color:var(--amber); color:var(--strong); }
.lv-prog { height:6px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; margin-top:6px; max-width:420px; }
.lv-prog > i { display:block; height:100%; background:var(--amber); }
.lv-lines li { margin-bottom:6px; }
.lv-pills { display:flex; flex-wrap:wrap; gap:5px; margin:6px 0; }
.lv-pill { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px; border:1px solid var(--line); color:var(--muted); background:var(--bg); }
.lv-pill.ok { color:var(--good); border-color:color-mix(in srgb,var(--good) 45%,var(--line)); background:var(--good-bg); }
.lv-pill.warn { color:var(--warn); border-color:color-mix(in srgb,var(--warn) 50%,var(--line)); background:var(--warn-bg); }
.lv-pill.bad { color:var(--crimson); border-color:color-mix(in srgb,var(--crimson) 55%,var(--line)); background:var(--bad-bg); }
.lv-sw { padding:10px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.lv-sw:last-child { border-bottom:0; padding-bottom:0; }
.lv-radar { margin-top:10px; padding:9px 12px; border:1px solid var(--line); border-radius:6px; background:var(--bg); font-size:12.5px; }
.fan-leg { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:11px; color:var(--muted); margin-top:4px; }
.fan-leg i { display:inline-block; width:12px; height:8px; border-radius:2px; margin-right:5px; vertical-align:middle; }
.slider-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; padding:8px 11px; background:var(--bg); border:1px solid var(--line); border-radius:6px; font-size:12px; }
.slider-row input[type=range] { flex:1 1 140px; }
@media (prefers-reduced-motion:no-preference){ .scanning { animation:pulse 1.4s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Crypto Desk</span>
      <span class="switch" aria-label="Desk switcher">
        <a href="/decide" title="Unified Decision Hub: Find, Evaluate &amp; Scorecard (press d)">[★] Decide</a>
        <a href="/desk" title="Wealthsimple TFSA desk (press a)">[A] TFSA</a>
        <span aria-current="page">[B] Crypto</span>
        <a href="/guide#crypto" title="Platform Guide for Decide, Stocks &amp; Crypto (press g)">[?] Guide</a>
      </span>
      <span class="right">
        <span id="h-age" class="muted" style="font-size:12px" role="status"></span>
        <button class="btn" id="b-cmd" title="Quick jump (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn go" id="b-scan">Scan now</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="desk">1 Desk</button>
      <button role="tab" data-tab="trade">2 Trade Lab</button>
      <button role="tab" data-tab="signals">3 Signals</button>
      <button role="tab" data-tab="carry">4 Carry &amp; Options</button>
      <button role="tab" data-tab="book">5 Book</button>
      <button role="tab" data-tab="lab">6 Lab</button>
      <button role="tab" data-tab="odds">7 Odds</button>
      <button role="tab" data-tab="levels">8 Levels</button>
    </nav>
  </div>
</header>
<main>
  <div class="ctx-deck" id="crypto-ctx" style="display:none">
    <div class="ctx-row" id="crypto-stats-row" style="display:none">
      <span class="stat" id="h-btc"></span>
      <span class="stat" id="h-macro"></span>
      <span class="stat" id="h-heat"></span>
      <span class="stat" id="h-day"></span>
    </div>
    <div class="ctx-row subtle muted" id="weather-bar" title="How wild the market is now against four years (the checked Odds model, never direction)"></div>
  </div>
  <div id="notices"></div>
  <section id="tab-desk" class="tab" role="tabpanel"></section>
  <section id="tab-trade" class="tab" role="tabpanel"></section>
  <section id="tab-signals" class="tab" role="tabpanel"></section>
  <section id="tab-carry" class="tab" role="tabpanel"></section>
  <section id="tab-book" class="tab" role="tabpanel"></section>
  <section id="tab-lab" class="tab" role="tabpanel"></section>
  <section id="tab-odds" class="tab" role="tabpanel"></section>
  <section id="tab-levels" class="tab" role="tabpanel"></section>
</main>
<dialog id="dlg" aria-labelledby="dlg-title"></dialog>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Quick jump palette"></dialog>
<div id="tip"></div>
<script>
'use strict';
const $ = id => document.getElementById(id);
const S = {
  data:null, tab:'desk', ticket:null, coin:null, seq:0,
  sim:{ coin:'BTC', side:'long', compare_both:true, stop_pct:5, target_r:2, leverage:'', risk_pct:null, hold_hours:72,
        order_mode:null, view_drift_pct:0, view_vol_mult:1, result:null, loading:false, error:'', seq:0 },
  odds:{ coin:'BTC', days:7, side:'', leverage:'', stop_px:'', target_px:'', result:null, loading:false, error:'', seq:0 },
  levels:{ coin:'BTC', result:null, loading:false, error:'', seq:0, poll:null, status:null,
           sweeps:{ result:null, loading:false, error:'' } }
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const big = x => !ok(x) ? na : x>=1e9 ? '$'+(x/1e9).toFixed(2)+'B' : x>=1e6 ? '$'+(x/1e6).toFixed(1)+'M' : usd(x);
const axp = x => !ok(x) ? na : Math.abs(x)>=1000 ? '$'+Math.round(x).toLocaleString('en-US') : px(x);
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
/*UI_KIT_JS*/
/*FAN_JS*/
const pct = (x,d=1) => ok(x) ? (x*100).toFixed(d)+'%' : na;
const spct = (x,d=1) => ok(x) ? (x>=0?'+':'')+pct(x,d) : na;
const num = (x,d=2) => ok(x) ? x.toFixed(d) : na;
const sgn = x => !ok(x) ? 'muted' : x>0 ? 'good' : x<0 ? 'warn' : '';
const hrs = h => !ok(h) ? na : h>=72 ? (h/24).toFixed(1)+' days' : h.toFixed(0)+'h';
const when = ms => ok(ms) ? new Date(ms).toLocaleString([], {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}) : na;
const tier = t => `<span class="tier ${esc(t||'NONE')}">${esc(t ? t.toLowerCase() : 'untested')}</span>`;
const words = s => esc(String(s??'').replace(/_/g,' '));

async function api(path, body) {
  const opt = body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-Crypto-Desk':'1'}, body:JSON.stringify(body)};
  let res;
  try { res = await fetch('/crypto/api/'+path, opt); } catch { throw new Error('The desk server is not answering. Start it with: opt web'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || 'Request failed ('+res.status+')');
  return data;
}

/* ── Liquidation rail: one price axis, drawn to scale ─────────────────── */
function rail(r, wide, full=820) {
  if (!r || !ok(r.entry) || r.entry<=0) return '';
  const W = !wide ? 240 : innerWidth<760 ? Math.max(290, innerWidth-40) : full, H = wide ? 62 : 20, y = wide ? 34 : 10, long = r.side !== 'short';
  const stopD = ok(r.stop) ? Math.abs(r.entry-r.stop) : r.entry*0.05;
  const cap = long ? r.entry-5*stopD : r.entry+5*stopD;
  const far = ok(r.liq) && (long ? r.liq<cap : r.liq>cap);
  const liq = !ok(r.liq) ? null : far ? cap : r.liq;
  const pts = [r.entry, r.stop, r.target, r.mark, liq, ...(r.rungs||[])].filter(ok);
  if (liq===null) pts.push(cap);
  let lo = Math.min(...pts), hi = Math.max(...pts); const pad = (hi-lo)*0.05 || r.entry*0.01; lo -= pad; hi += pad;
  const X = v => Math.max(0, Math.min(W, (v-lo)/(hi-lo)*W));
  const band = (a,b,fill) => `<rect x="${Math.min(X(a),X(b)).toFixed(1)}" y="${y-5}" width="${Math.abs(X(a)-X(b)).toFixed(1)}" height="10" fill="${fill}"/>`;
  const tick = (v,h,c,w=2) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${y-h}" y2="${y+h}" stroke="${c}" stroke-width="${w}"/>`;
  let g = `<line x1="0" x2="${W}" y1="${y}" y2="${y}" stroke="var(--line)"/>`;
  if (liq!==null) g += band(long?lo:liq, long?liq:hi, 'var(--crimson-fill)') + tick(liq,8,'var(--crimson)');
  if (ok(r.stop)) g += band(r.stop, r.entry, 'var(--risk)') + tick(r.stop,8,'var(--strong)');
  if (ok(r.target)) g += tick(r.target,8,'var(--good)');
  (r.rungs||[]).forEach(v => g += tick(v,5,'var(--amber)',1.5));
  g += tick(r.entry, 8, 'var(--amber)');
  if (ok(r.mark)) g += `<circle cx="${X(r.mark).toFixed(1)}" cy="${y}" r="4.5" fill="var(--strong)" stroke="var(--surface)" stroke-width="2"/>`;
  if (wide) {
    const lab = (v,t,top,c) => { const x = X(v), a = x<60?'start':x>W-60?'end':'middle'; return `<text x="${x.toFixed(1)}" y="${top?y-13:y+24}" text-anchor="${a}" style="fill:${c||'var(--muted)'}">${t}</text>`; };
    if (liq!==null) g += lab(liq, (far?(long?'◂ ':''):'')+'liq '+px(r.liq)+(far&&!long?' ▸':''), true, 'var(--crimson)');
    if (ok(r.stop)) g += lab(r.stop, 'stop '+px(r.stop), false, 'var(--ink)');
    const crowd = liq!==null && !ok(r.stop) && Math.abs(X(liq)-X(r.entry))<200 && !(ok(r.target) && Math.abs(X(r.target)-X(r.entry))<200);
    g += lab(r.entry, 'entry '+px(r.entry), !crowd, 'var(--amber)');
    if (ok(r.target)) g += lab(r.target, 'target '+px(r.target), false, 'var(--good)');
    if (ok(r.mark) && Math.abs(X(r.mark)-X(r.entry))>(crowd?150:70)) g += lab(r.mark, 'now '+px(r.mark), false, 'var(--strong)');
  }
  const d = ok(r.liq) ? `liquidation ${px(r.liq)}, ${pct(Math.abs(r.entry-r.liq)/r.entry)} from entry` : 'cannot be liquidated at entry';
  const label = `${r.side}: entry ${px(r.entry)}, stop ${ok(r.stop)?px(r.stop):'none'}, ${d}`;
  return `<svg class="rail" viewBox="0 0 ${W} ${H}" ${wide?'':'style="min-width:150px;max-width:240px"'} role="img" aria-label="${esc(label)}" data-tip="${esc(label)}">${g}</svg>`;
}

/* ── Charts ───────────────────────────────────────────────────────────── */
const CH = {};
function chart(id, o) {
  const el = $(id); if (!el) return;
  const W = Math.max(280, el.clientWidth||600), H = o.h||190, m = {l:58,r:o.endLabels?64:12,t:10,b:22};
  const all = o.series.flatMap(s => s.pts);
  if (!all.length) { el.innerHTML = `<p class="muted">${esc(o.empty||'No data yet.')}</p>`; return; }
  let x0 = Math.min(...all.map(p=>p[0])), x1 = Math.max(...all.map(p=>p[0])); if (x0===x1) { x0-=1; x1+=1; }
  let y0 = Math.min(...all.map(p=>p[1]), ...(o.zero?[0]:[])), y1 = Math.max(...all.map(p=>p[1]), ...(o.zero?[0]:[]));
  if (o.yr) [y0,y1] = o.yr; else { const p=(y1-y0)*.06||Math.abs(y1)*.05||1; y0 -= (o.zero&&y0===0)?0:p; y1 += (o.zero&&y1===0)?0:p; }
  if (o.xr) [x0,x1] = o.xr;
  const bars = o.kind==='bar', slot = bars ? (W-m.l-m.r)/o.series[0].pts.length : 0;
  const X = v => bars ? m.l+(v-x0+.5)*slot : m.l+(v-x0)/(x1-x0)*(W-m.l-m.r), Y = v => H-m.b-(v-y0)/(y1-y0)*(H-m.t-m.b);
  let g = '';
  for (let i=0;i<4;i++) { const v=y0+(y1-y0)*i/3; g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)" stroke-opacity=".45"/><text x="${m.l-8}" y="${(Y(v)+4).toFixed(1)}" text-anchor="end">${esc(o.yf(v))}</text>`; }
  if (o.xf) [0,.5,1].forEach(t => { const v=x0+(x1-x0)*t; g += `<text x="${(bars?m.l+t*(W-m.l-m.r):X(v)).toFixed(1)}" y="${H-6}" text-anchor="${t===0?'start':t===1?'end':'middle'}">${esc(o.xf(v))}</text>`; });
  if (o.zero) g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(0).toFixed(1)}" y2="${Y(0).toFixed(1)}" stroke="var(--muted)"/>`;
  if (o.diag) g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--muted)" stroke-dasharray="4 4"/>`;
  o.series.forEach(s => {
    if (bars) s.pts.forEach(p => { const w=Math.max(1,slot-2), top=Math.min(Y(0),Y(p[1])), h=Math.max(1,Math.abs(Y(0)-Y(p[1]))); g += `<rect x="${(X(p[0])-w/2).toFixed(1)}" y="${top.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${p[1]>=0?(o.pos||'var(--long)'):(o.neg||'var(--short)')}"/>`; });
    else if (o.kind==='dot') s.pts.forEach(p => g += `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${p[2]&&p[2].hot?5:3}" fill="${p[2]&&p[2].hot?'var(--good)':s.color}" fill-opacity="${p[2]&&p[2].hot?1:.5}"/>`);
    else { g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${s.pts.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')}"/>`; if (o.endLabels) { const p=s.pts[s.pts.length-1]; g += `<text x="${W-m.r+6}" y="${Y(p[1])+4}" style="fill:var(--ink)">${esc(s.name)}</text>`; } }
  });
  g += `<line class="xh" y1="${m.t}" y2="${H-m.b}" stroke="var(--muted)" stroke-dasharray="2 3" visibility="hidden"/>`;
  const leg = o.series.length>1 ? `<div class="legend">${o.series.map(s=>`<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('')}</div>` : '';
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(o.label||'chart')}">${g}</svg>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('.xh');
  svg.onmousemove = e => {
    const b = svg.getBoundingClientRect(), mx = (e.clientX-b.left)*W/b.width, my = (e.clientY-b.top)*H/b.height;
    let best=null, bd=1e9;
    o.series.forEach(s => s.pts.forEach((p,i) => { const d = o.kind==='dot' ? Math.hypot(X(p[0])-mx, Y(p[1])-my) : Math.abs(X(p[0])-mx); if (d<bd) { bd=d; best=[s,p,i]; } }));
    if (!best || (o.kind==='dot' && bd>16)) { tip(); return; }
    if (o.kind!=='dot') { xh.setAttribute('x1',X(best[1][0])); xh.setAttribute('x2',X(best[1][0])); xh.setAttribute('visibility','visible'); }
    tip(e, o.tip ? o.tip(best[1], best[2]) : esc(o.yf(best[1][1])));
  };
  svg.onmouseleave = () => { xh.setAttribute('visibility','hidden'); tip(); };
}
function tip(e, html) {
  const t = $('tip'); if (!e) { t.style.display='none'; return; }
  t.innerHTML = html; t.style.display='block';
  t.style.left = Math.min(e.clientX+14, innerWidth-t.offsetWidth-8)+'px'; t.style.top = Math.min(e.clientY+14, innerHeight-t.offsetHeight-8)+'px';
}
document.addEventListener('mousemove', e => { const n = e.target.closest && e.target.closest('[data-tip]'); if (n) tip(e, esc(n.dataset.tip)); else if (!e.target.closest || !e.target.closest('svg')) tip(); });

/* ── Page sections ────────────────────────────────────────────────────── */
const gates = list => (list||[]).map(g => `<span class="gate ${g.hard?'hard':''}">${esc(g.text)}</span>`).join('');
const coinBtn = c => `<button class="link" data-coin="${esc(c)}">${esc(c)}</button>`;
const EV = {oos_scoreboard:'from its walk-forward test', conservative_prior:'an untested prior'};

function head(d) {
  const s = d.snapshot;
  $('h-age').textContent = d.refreshing ? 'Scanning the market…' : s ? 'Scanned '+Math.max(0,Math.round((s.server_ms-s.asof_ms)/1000))+'s ago' : '';
  $('h-age').className = 'muted'+(d.refreshing?' scanning':''); $('b-scan').disabled = d.refreshing;
  let n = '';
  if (d.error) n += `<div class="notice bad"><b>${esc(d.error)}</b>${s?' Showing the last good scan.':''}</div>`;
  if (!s) { $('notices').innerHTML = n + `<div class="notice">${d.refreshing?'First scan is running. It downloads price history for each coin, which takes about a minute; later scans take seconds.':'No scan yet. Press Scan now.'}</div>`; return; }
  const bad = s.pipes.filter(x => x.status==='error');
  if (bad.length) n += `<div class="notice">Working without: ${bad.map(x=>esc(x.name)).join(', ')}. Anything that depends on them is marked unavailable.</div>`;
  $('notices').innerHTML = n;
  const m = s.market, b = s.book;
  const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = '';
  const sRow = $('crypto-stats-row'); if (sRow) sRow.style.display = '';
  $('h-btc').innerHTML = m.btc ? `Bitcoin <b>${px(m.btc.px)}</b> <span class="${sgn(m.btc.ret)}">${spct(m.btc.ret)}</span> ${esc(m.regime)} regime` : '';
  $('h-macro').innerHTML = `Macro <b class="${s.macro.posture==='DEPLOY'?'good':s.macro.posture==='HALF_SIZE'?'warn':'liq'}">${words(s.macro.posture).toLowerCase()}</b>`;
  $('h-heat').innerHTML = `Open risk <b class="${b.heat_frac>=1?'liq':''}">${usd(b.open_risk_usd)}</b> of ${usd(b.heat_limit_usd)}`;
  $('h-day').innerHTML = `Today <b class="${sgn(b.daily_pnl_usd)}">${susd(b.daily_pnl_usd,2)}</b>`;
}
const meter = (label, val, max, text) => { const f = ok(val)&&ok(max)&&max>0 ? val/max : 0; return `<div class="meter"><div class="cap"><span>${label}</span><b>${text}</b></div><div class="track"><div class="fill ${f>=1?'over':''}" style="width:${Math.min(100,Math.max(0,f*100)).toFixed(1)}%"></div></div></div>`; };

function positionBlock(p, live, full) {
  const t = live ? '' : `<button class="btn" data-close="${p.id}">${p.status==='working'?'Cancel order':'Close'}</button>`;
  const pnl = live ? p.unrealized_pnl_usd : p.net_pnl_usd;
  const flags = live ? p.flags.map(f=>`<span class="${['NO_STOP','PARTIAL_STOP','STOPS_UNKNOWN'].includes(f)?'warn':'liq'}">${words(f).toLowerCase()}</span>`).join(' ') : p.needs_rebalance ? '<span class="liq">add perp margin or cut both legs</span>' : '';
  const size = live ? `${usd(p.value_usd)} at ${num(p.leverage,1)}x ${esc(p.margin_mode)}` : p.status==='working' ? `${usd(p.planned_qty*p.mark_px)} resting, not filled yet` : `${usd(p.notional_usd)} at ${num(p.leverage,2)}x`;
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(p.coin)} ${esc(p.side)}</span><span class="muted">${live?'live account':esc(p.playbook)}</span><span>${size}</span>
    ${p.status==='working'?'':`<span class="${sgn(pnl)}">${susd(pnl,2)}${ok(p.r_now)?` (${num(p.r_now)}R)`:''}</span>`}
    ${!live&&p.status==='open'?`<span class="muted">funding ${susd(p.funding_usd,2)}</span>`:''}${live&&ok(p.hourly_carry_usd)?`<span class="muted">funding ${susd(p.hourly_carry_usd*24,2)}/day</span>`:''}
    ${p.mark_stale?'<span class="warn">no live price</span>':''}${flags}${t}</div>${rail(p.rail,true,full)}</div>`;
}
function signalCard(s) {
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(s.coin)} ${esc(s.side)} ${num(s.leverage,2)}x</span><span class="muted">${esc(s.playbook)}</span>${tier(s.tier)}
    <span>risk ${usd(s.risk_usd)}</span><span class="${sgn(s.maker_ev_usd)}" title="Expected value after costs">${susd(s.maker_ev_usd,2)} EV</span><button class="btn" data-sim="${esc(s.coin)}|${esc(s.side)}|${ok(s.stop_dist_frac)?(s.stop_dist_frac*100).toFixed(2):''}">Simulate</button><button class="btn" data-stage="${esc(s.playbook_id)}|${esc(s.coin)}|${esc(s.side)}">Stage</button></div>${rail(s.rail,true)}${gates(s.gates)}</div>`;
}
function renderDesk(s) {
  const b = s.book, m = s.market, cx = m.context||{};
  const pos = [...s.wallet.positions.map(p=>positionBlock(p,true)), ...s.paper.open.map(p=>positionBlock(p,false))].join('');
  const v = s.ideas, idea = x => signalCard(x).replace('</div>', `<span class="muted">${esc(x.evidence)}, ${susd(x.ev_per_risk,2)} per $1 risked</span></div>`);
  const hr = s.high_risk, hrList = rows => rows.map(b => `<div class="pos"><div class="top"><span class="name">${coinBtn(b.coin)} ${esc(b.side)} ${num(b.leverage,0)}x</span>
    <span class="good">win ${usd(b.win_usd)}</span><span class="liq">lose ${usd(b.loss_usd)}</span><span class="muted">${pct(b.p_liq_72h,0)} liquidated in 72h, ${pct(b.p_target_72h,0)} reach target</span>
    <span class="muted">costs ${usd(b.cost_usd,2)}</span><button class="btn" data-hr="${esc(b.coin)}|${esc(b.side)}" ${hr.open.length>=hr.max_open?'disabled':''}>Open bet</button></div>
    <p class="muted">${esc(b.why)}</p></div>`).join('') || '<p class="muted">None right now.</p>';
  const ideas = (rows, none) => rows.length ? rows.map(idea).join('') : `<p class="muted">${none}</p>`;
  const blocked = v.no_trade.map(x => `<div class="pos"><div class="top"><span class="name">${coinBtn(x.coin)} ${esc(x.side)}</span>${tier(x.tier)}<span class="muted">${esc(x.evidence)}</span></div><p class="muted">${esc(x.why)}</p></div>`).join('');
  const dec = s.decisions, decCls = {ACTIONABLE:'good',WATCH:'warn',PASS:'muted'};
  const decRow = x => `<div class="pos"><div class="top"><span class="badge ${x.verdict==='ACTIONABLE'?'b-green':x.verdict==='WATCH'?'b-amber':'b-muted'}">${esc(x.verdict)}</span><span class="name">${coinBtn(x.coin)} ${x.side==='carry'?'':esc(x.side)}</span><span class="muted">${esc(x.playbook)}, ${x.tested?esc(x.tier).toLowerCase():'untested'}</span>${x.regime_priority?'<span class="good">fits the Bitcoin regime</span>':''}</div>
    <p>${esc(x.thesis)}</p><p><span class="muted">Edge</span> ${esc(x.edge)} <span class="muted">· Out if</span> ${esc(x.invalidation)}</p>
    ${x.flags.map(f=>`<p class="${f.level==='fail'?'liq':'warn'}">${f.level==='fail'?'✗':'!'} ${esc(f.text)}</p>`).join('')}</div>`;
  const decOn = dec.rows.filter(x=>x.verdict!=='PASS'), decOff = dec.rows.filter(x=>x.verdict==='PASS');
  const al = s.alerts.map(a => `<div class="alert ${esc(a.severity)}"><b>${esc(a.title)}</b><br/>${esc(a.body)}</div>`).join('');
  const dv = cx.dvol_btc, fg = cx.fear_greed, st = cx.stablecoins;
  const majors = ['BTC','ETH','SOL'].map(sym => {
    const row = (s.coins || []).find(q => q.coin === sym);
    const sp = row && Array.isArray(row.spark) && row.spark.length >= 2 ? sparkSvg(row.spark, {w: 108, h: 28}) : '';
    return `<div class="major-card"><div class="major-top"><div class="major-px"><span class="name" style="font-size:14.5px">${esc(sym)}</span>
      ${row ? `<b class="mono" style="color:var(--strong);font-size:15px">${px(row.px)}</b><span class="mono ${sgn(row.ret)}">${spct(row.ret)}</span>` : '<span class="muted">not in universe</span>'}</div>
      ${sp}</div>
      <div class="major-acts"><button class="btn go" data-sim="${sym}">Trade Lab</button><button class="btn" data-odds="${sym}">Odds</button><button class="btn" data-levels="${sym}">Levels</button><button class="btn" data-coin="${sym}">Coin call</button>${row ? `<span class="muted mono" style="margin-left:auto;font-size:11.5px">funding ${spct(row.funding_apr,0)}/yr</span>` : ''}</div></div>`;
  }).join('');
  $('tab-desk').innerHTML = `<div class="grid">
  <div class="c8 box"><h2>Your risk right now</h2>
    ${meter('Open risk against the heat budget', b.open_risk_usd, b.heat_limit_usd, `${usd(b.open_risk_usd)} of ${usd(b.heat_limit_usd)}`)}
    ${meter('Total exposure', b.gross_usd, b.equity_usd*b.max_gross_leverage, `${num(b.gross_leverage,2)}x of ${num(b.max_gross_leverage,0)}x equity`)}
    ${meter("Today's loss against the daily limit", Math.max(0,-b.daily_pnl_usd), b.daily_limit_usd, `${susd(b.daily_pnl_usd,2)} (stops at -${usd(b.daily_limit_usd)})`)}
    ${pos || `<p class="muted">No open positions. Open <button class="link" data-tab="trade">Trade Lab</button> to model a leveraged idea, or stage one of the signals below.</p>`}</div>
  <div class="c4 box"><h2>Needs attention</h2>${al || '<p class="muted">Nothing needs you right now.</p>'}</div>
  <div class="c12 box"><h2>Majors — Coin call &amp; Trade Lab</h2><p class="muted">Open Coin call for the registered trend lean and evidence-scaled size, or Trade Lab to model Long vs Short probabilities.</p><div class="cardset">${majors}</div></div>
  <div class="c8 box"><h2>Decision board</h2>
    <p><b>${esc(dec.headline)}</b> <span class="muted">${esc(m.gate.text)}</span></p>
    ${decOn.map(decRow).join('')}
    ${(v.longs.length || v.shorts.length) ? `<div class="cardset" style="margin-top:10px"><div class="subpanel"><h3 style="margin-top:0">Clear longs</h3>${ideas(v.longs, 'None clear.')}</div><div class="subpanel"><h3 style="margin-top:0">Clear shorts</h3>${ideas(v.shorts, 'None clear.')}</div></div>` : ''}
    ${decOff.length?`<details id="dec-pass" ${$('dec-pass')&&$('dec-pass').open?'open':''} style="margin-top:10px"><summary class="muted" style="cursor:pointer">${decOff.length} passed on, with the reasons</summary>${decOff.map(decRow).join('')}</details>`:''}
    ${v.no_trade.length?`<details id="dec-blk" ${$('dec-blk')&&$('dec-blk').open?'open':''} style="margin-top:6px"><summary class="muted" style="cursor:pointer">${v.no_trade.length} blocked candidates (${esc(v.headline)})</summary>${blocked}</details>`:''}</div>
  <div class="c4 box"><h2>Conditions</h2><dl>
    <dt>Bitcoin regime</dt><dd>${esc(m.regime)}</dd>
    <dt>Macro throttle</dt><dd>${words(s.macro.posture).toLowerCase()}, ${num(s.macro.multiplier,2)}x size</dd>
    ${s.cross_asset_regime && s.cross_asset_regime.posture ? `<dt>Cross-asset posture</dt><dd><a href="/decide?tab=thesis">${esc(words(s.cross_asset_regime.posture))}</a></dd>` : ''}
    ${s.cross_asset_regime && s.cross_asset_regime.crowding_state && s.cross_asset_regime.crowding_state !== 'UNAVAILABLE' ? `<dt>Crowding timing</dt><dd>${esc(words(s.cross_asset_regime.crowding_state))}</dd>` : ''}
    <dt>Next contested event</dt><dd>${hrs(s.macro.next_contested_hours)}</dd>
    <dt>Bitcoin implied vol</dt><dd>${dv?num(dv.current_dvol_pct,0)+'%, '+num(dv.dvol_percentile_1y,0)+'th percentile':na}</dd>
    <dt>Fear and greed</dt><dd>${fg?esc(fg.value)+', '+esc(String(fg.classification||'').toLowerCase()):na}</dd>
    <dt>Stablecoin supply</dt><dd>${st?esc(String(st.regime).toLowerCase()):na}</dd>
    <dt>Weekend window</dt><dd>${m.weekend_window?'open':'closed'}</dd>
    <dt>Coins scanned</dt><dd>${m.universe_size}</dd></dl>
    <p class="muted" style="margin-top:10px">${s.macro.reasons.map(esc).join(' ')}</p></div>
  <div class="c12 box"><h2>High risk, paper only</h2><p class="warn">${esc(hr.note)}</p>
    <p class="muted">${usd(hr.stake_usd)} per bet, ${hr.open.length} of ${hr.max_open} open. Each bet closes itself after ${hr.hold_hours} hours.</p>
    <div class="cardset"><div class="subpanel"><h3 style="margin-top:0">Longs</h3>${hrList(hr.longs)}</div><div class="subpanel"><h3 style="margin-top:0">Shorts</h3>${hrList(hr.shorts)}</div>
    <div class="subpanel"><h3 style="margin-top:0">Open bets</h3>${hr.open.map(p=>positionBlock(p,false,440)).join('') || '<p class="muted">None open.</p>'}
    ${hr.summary.closed_trades ? `<p class="muted">${hr.summary.closed_trades} closed, ${susd(hr.summary.realized_pnl_usd,2)} on ${usd(hr.summary.staked_usd)} staked.</p>` : ''}</div></div></div>
  <div class="c12 box"><h2>Market</h2><div class="scroll"><table><thead><tr><th>Coin</th><th>21d</th><th class="n">Price</th><th class="n">24h</th><th class="n">Funding, yearly</th><th class="n">24h volume</th><th class="n">Open interest</th><th class="n">Max leverage</th><th>Spot hedge</th><th></th></tr></thead><tbody>
    ${s.coins.map(c=>{
      const sp = Array.isArray(c.spark) && c.spark.length >= 2 ? sparkSvg(c.spark, {w: 62, h: 18}) : '<span class="muted">—</span>';
      const rP = ok(c.ret) ? Math.min(100, Math.round(Math.abs(c.ret) * 900)) : 0;
      const rC = ok(c.ret) && c.ret >= 0 ? 'var(--good)' : 'var(--warn)';
      const fP = ok(c.funding_apr) ? Math.min(100, Math.round(Math.abs(c.funding_apr) * 140)) : 0;
      const fC = ok(c.funding_apr) && c.funding_apr >= 0 ? 'var(--amber)' : 'var(--blue)';
      return `<tr class="row"><td>${coinBtn(c.coin)}</td><td class="spark-box">${sp}</td><td class="n">${px(c.px)}</td><td class="n ${ok(c.ret)?'cbar ':''}${sgn(c.ret)}" style="--p:${rP}%;--cbar-c:${rC}">${spct(c.ret)}</td><td class="n ${ok(c.funding_apr)?'cbar':''}" style="--p:${fP}%;--cbar-c:${fC}">${spct(c.funding_apr,0)}</td><td class="n">${big(c.volume)}</td><td class="n">${big(c.oi)}</td><td class="n">${c.max_leverage}x</td><td>${c.spot?'on Hyperliquid':'<span class="muted">none</span>'}</td><td class="n"><button class="btn go" data-sim="${esc(c.coin)}">Trade Lab</button> <button class="btn" data-coin="${esc(c.coin)}">Plan</button></td></tr>`;
    }).join('')}
    </tbody></table></div></div>
  <div class="c12 box"><h2>Data feeds</h2><div class="pipes">${s.pipes.map(x=>`<span class="${esc(x.status)}" data-tip="${esc((x.detail||x.status)+(ok(x.age_sec)&&x.age_sec>1?', '+Math.round(x.age_sec)+'s old':''))}">${esc(x.name)}</span>`).join('')}</div></div></div>`;
}
const PB = [['xsect_momentum','Momentum','Buys the strongest and sells the weakest coins for their volatility, for five days.'],
  ['oi_washout_reversal','Washout reversal','Buys after forced sellers are flushed out, open interest collapses and price closes back above the break.'],
  ['neg_funding_squeeze','Short squeeze','Buys strong coins while crowded shorts pay to stay short.'],
  ['oi_compression_squeeze','OI-compression squeeze','Fades the crowded side when leverage builds inside a tight range and the order book leans against it.']];
function boardLine(r) {
  if (!r || !r.tested) return 'Not walk-forward tested yet. Expected values below use an untested prior.';
  return `Walk-forward: ${r.passing} of ${r.windows} blocks positive, Sharpe ${num(r.sharpe)}, t ${num(r.tstat)}, ${num(r.maker_bps,0)} bps per trade resting and ${num(r.taker_bps,0)} bps crossing the spread.`;
}
function renderSignals(s) {
  $('tab-signals').innerHTML = `<div class="grid">${PB.map(([id,name,what]) => {
    const rows = s.signals.filter(x=>x.playbook_id===id), bd = s.scoreboard.find(x=>x.playbook_id===id);
    return `<div class="c12 box"><h2>${name} ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>${what} <span class="muted">${boardLine(bd)}</span></p>
    ${!rows.length?'<p class="muted">No signal in this scan.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Liquidation rail</th><th class="n">Entry</th><th class="n">Stop</th><th class="n">Leverage</th><th class="n">Liquidation</th><th class="n">Size</th><th class="n">Risk</th><th class="n">EV resting / crossing</th><th class="n">Funding</th><th class="n">Slippage</th><th>Blocked by</th><th></th></tr></thead><tbody>
    ${rows.map(x=>`<tr class="row"><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td style="width:250px">${rail(x.rail)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.stop_px)}<br/><span class="muted">${pct(x.stop_dist_frac)}</span></td><td class="n">${num(x.leverage)}x<br/><span class="muted">safe ${num(x.max_safe_leverage)}x</span></td><td class="n liq">${px(x.liq_px)}<br/>${pct(x.liq_dist_frac,0)} away</td><td class="n">${usd(x.notional_usd)}</td><td class="n">${usd(x.risk_usd)}</td><td class="n"><span class="${sgn(x.maker_ev_usd)}">${susd(x.maker_ev_usd,2)}</span> / <span class="${sgn(x.taker_ev_usd)}">${susd(x.taker_ev_usd,2)}</span><br/><span class="muted">${esc(EV[x.ev_source]||'')}</span></td><td class="n">${spct(x.funding_apr,0)}</td><td class="n">${num(x.entry_slippage_bps,1)} / ${num(x.exit_slippage_bps,1)}<br/><span class="muted">${x.slippage_source==='l2_book'?'live book':'estimate'}</span></td><td>${gates(x.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="${esc(id)}|${esc(x.coin)}|${esc(x.side)}">Stage</button></td></tr>`).join('')}
    </tbody></table></div>`}</div>`; }).join('')}</div>`;
}
const VERD = {HYPERLIQUID_PERP:'Use the perp', DERIBIT_OPTION:'Use the option', PERP_IF_TIGHT_STOP:'Perp, if the stop is tight', TOSS_UP:'No clear winner'};
function renderCarry(s) {
  const d = s.divergence, bd = s.scoreboard.find(x=>x.playbook_id==='funding_carry');
  $('tab-carry').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Funding carry ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>Hold the coin, short the same amount of perp, and collect the funding. Basis moves and the short's margin are the risks that remain. <span class="muted">${boardLine(bd)}</span></p>
  ${!s.carry.length?'<p class="muted">No coin pays at least 25% a year right now.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Hedge</th><th class="n">Funding now</th><th class="n">Predicted</th><th class="n">7-day average</th><th class="n">Net on capital</th><th class="n">Above other venues</th><th class="n">Basis</th><th class="n">Breakeven</th><th class="n">Cost</th><th class="n">Perp liquidation</th><th>Blocked by</th><th></th></tr></thead><tbody>
  ${s.carry.map(o=>`<tr class="row"><td>${coinBtn(o.coin)}</td><td>${o.native_spot?esc(o.spot_pair):'<span class="muted">DEX swap</span>'}</td><td class="n">${spct(o.current_apr,0)}</td><td class="n">${spct(o.predicted_apr,0)}</td><td class="n">${spct(o.avg_7d_apr,0)}</td><td class="n ${sgn(o.net_capital_apr)}">${spct(o.net_capital_apr)}</td><td class="n">${spct(o.cex_spread_apr,0)}</td><td class="n">${ok(o.basis_bps)?num(o.basis_bps,1)+' bps':na}</td><td class="n">${hrs(o.breakeven_hours)}</td><td class="n">${num(o.cost_bps,0)} bps</td><td class="n liq">${pct(o.perp_liq_dist_frac,0)} up</td><td>${gates(o.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="funding_carry|${esc(o.coin)}|">Stage</button></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Perp or option</h2><p class="muted">The same dollars at risk, held five days, in a Hyperliquid perp and a Deribit option.</p><div class="cardset">
  ${s.vehicles.map(v=>`<div class="subpanel"><div class="verdict">${esc(v.coin)} ${esc(v.direction)}: ${esc(VERD[v.verdict]||v.verdict)}</div><p>${esc(v.reason)}</p><dl><dt>Option</dt><dd>${px(v.strike)} strike, ${num(v.dte,0)} days, ${usd(v.premium_usd)}</dd><dt>Implied / realized vol</dt><dd>${pct(v.iv,0)} / ${pct(v.rv,0)}</dd><dt>Option breakeven</dt><dd>${spct(v.option_be_frac)}</dd><dt>Perp breakeven</dt><dd>${spct(v.perp_be_frac,2)}</dd><dt>Perp at equal risk</dt><dd>${usd(v.perp_notional_usd)} at ${num(v.perp_leverage,1)}x</dd><dt>Safe perp leverage</dt><dd>${ok(v.safe_leverage)?num(v.safe_leverage,1)+'x on '+usd(v.safe_margin_usd):'none'}</dd><dt>Perp liquidation</dt><dd class="liq">${px(v.liq_px)}</dd></dl>${v.liq_trap?'<p class="liq" style="margin-top:6px">Equal-risk leverage puts liquidation too close to the stop.</p>':''}</div>`).join('') || '<p class="muted">Deribit data is unavailable.</p>'}</div></div>
  <div class="c5 box"><h2>Prediction markets against Deribit</h2><p class="muted">${d?`${d.compared} contracts compared, ${d.actionable} outside their threshold. Average gap ${num(d.mean_abs_pts,1)} points. Dots on the line agree.`:'Unavailable.'} Unchecked: a gap between two prices, not a tested signal.</p><div id="ch-div"></div></div>
  <div class="c7 box"><h2>Widest gaps</h2>${d&&d.top.length?`<div class="scroll"><table><thead><tr><th>Contract</th><th class="n">Expires</th><th class="n">Market</th><th class="n">Deribit</th><th class="n">Gap</th><th class="n">Needed</th></tr></thead><tbody>${d.top.map(x=>`<tr class="row" data-tip="${esc(x.note)}"><td>${esc(x.title)}<br/><span class="muted">${esc(x.venue)}, ${words(x.rule).toLowerCase()} ${[x.low,x.high].filter(ok).map(px).join(' to ')}${x.barrier?', approximate':''}</span></td><td class="n">${hrs(x.dte_days*24)}</td><td class="n">${pct(x.pred)}</td><td class="n">${pct(x.deribit)}</td><td class="n ${x.actionable?'good':''}">${x.gap_pts>=0?'+':''}${num(x.gap_pts,1)}</td><td class="n muted">${num(x.threshold_pts,0)}</td></tr>`).join('')}</tbody></table></div>`:'<p class="muted">No comparable contracts.</p>'}</div></div>`;
  if (d && S.tab==='carry') chart('ch-div', {kind:'dot', h:300, xr:[0,1], yr:[0,1], diag:true, series:[{name:'contracts', color:'var(--short)', pts:d.points.map(p=>[p.x,p.y,{hot:p.a,t:p.t,u:p.u,d:p.d}])}], xf:v=>'Deribit '+pct(v,0), yf:v=>pct(v,0), label:'Prediction market probability against Deribit probability', tip:p=>`${esc(p[2].t)}<br/>market ${pct(p[1])}, Deribit ${pct(p[0])}, ${hrs(p[2].d*24)}`});
}
function renderBook(s) {
  const p = s.paper, u = p.summary, w = s.wallet, tags = S.data.close_tags;
  $('tab-book').innerHTML = `<div class="grid">
  <div class="c8 box"><h2>Paper positions</h2>${p.open.map(x=>positionBlock(x,false)).join('') || '<p class="muted">No open paper positions.</p>'}</div>
  <div class="c4 box"><h2>Paper results</h2><dl><dt>Equity</dt><dd>${usd(s.book.equity_usd,2)}</dd><dt>Closed trades</dt><dd>${u.closed_trades}</dd><dt>Realized</dt><dd class="${sgn(u.realized_pnl_usd)}">${susd(u.realized_pnl_usd,2)}</dd><dt>Win rate</dt><dd>${pct(u.win_rate,0)}</dd><dt>Average result</dt><dd>${ok(u.avg_r)?num(u.avg_r)+'R':na}</dd><dt>Profit factor</dt><dd>${num(u.profit_factor)}</dd><dt>Worst drawdown</dt><dd>${pct(u.max_drawdown_frac)}</dd><dt>Resting orders filled</dt><dd>${ok(u.fill_rate)?pct(u.fill_rate,0)+' of '+u.orders_placed:na}</dd><dt>Fees</dt><dd>${usd(u.fees_usd,2)}</dd><dt>Funding</dt><dd>${susd(u.funding_usd,2)}</dd></dl><p style="margin-top:12px"><a class="btn" href="/crypto/api/paper/export">Download tax CSV</a></p></div>
  <div class="c12 box"><h2>Equity after each closed trade</h2><div id="ch-eq"></div></div>
  <div class="c12 box"><h2>Closed trades</h2>${!p.closed.length?'<p class="muted">Closed trades appear here. Tag each one with why it ended.</p>':`<div class="scroll"><table><thead><tr><th>Closed</th><th>Trade</th><th>Playbook</th><th class="n">Entry</th><th class="n">Exit</th><th>How it ended</th><th class="n">Funding</th><th class="n">Result</th><th class="n">R</th><th>Why</th></tr></thead><tbody>${p.closed.map(x=>`<tr class="row"><td>${when(x.closed_ms)}</td><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td>${esc(x.playbook)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.exit_px)}</td><td class="${x.exit_reason==='liquidation'?'liq':''}">${words(x.exit_reason)}</td><td class="n">${susd(x.funding_usd,2)}</td><td class="n ${sgn(x.realized_pnl_usd)}">${susd(x.realized_pnl_usd,2)}</td><td class="n">${num(x.r_multiple)}</td><td><select data-tag="${x.id}" aria-label="Why trade ${x.id} ended"><option value="">Choose…</option>${tags.map(t=>`<option value="${esc(t)}" ${t===x.close_tag?'selected':''}>${words(t)}</option>`).join('')}</select></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Live Hyperliquid account</h2>${w.status==='LIVE'?`<div class="two"><dl><dt>Account value</dt><dd>${usd(w.account_value_usd,2)}</dd><dt>Withdrawable</dt><dd>${usd(w.withdrawable_usd,2)}</dd><dt>Leverage</dt><dd>${num(w.account_leverage)}x</dd></dl><dl><dt>Cross margin used</dt><dd class="${w.cross_margin_ratio>0.5?'liq':''}">${pct(w.cross_margin_ratio,0)} (100% liquidates)</dd><dt>Risk to stops</dt><dd>${usd(w.open_risk_usd,2)}</dd><dt>Without a stop</dt><dd class="${w.unprotected_notional_usd>0?'warn':''}">${usd(w.unprotected_notional_usd,2)}</dd></dl></div>${w.positions.map(x=>positionBlock(x,true)).join('')||'<p class="muted">No open positions.</p>'}`:`<p class="${w.status==='ERROR'?'liq':'muted'}">${esc(w.note)}</p>`}
  <p class="muted">Read only. This desk cannot place, change or cancel an order.</p></div></div>`;
  if (S.tab==='book') chart('ch-eq', {h:180, series:[{name:'Equity', color:'var(--long)', pts:[[0,s.profile.bankroll_usd],...u.equity_curve.map((q,i)=>[i+1,q.equity_usd])].filter((_,i,a)=>a.length>1)}], yf:v=>usd(v), xf:v=>'trade '+Math.round(v), label:'Paper equity', tip:q=>`after trade ${q[0]}: ${usd(q[1],2)}`, empty:'The curve starts with your first closed trade.'});
}
const FIELDS = [['bankroll_usd','Bankroll, dollars'],['risk_per_trade_pct','Risk per trade, %'],['max_portfolio_heat_pct','Heat budget, %'],['daily_loss_limit_pct','Daily loss limit, %'],['target_annual_vol','Target volatility (0.40 = 40%)'],['max_leverage_cap','Leverage cap, x'],['liq_safety_buffer','Liquidation buffer, stops'],['hl_fee_tier','Hyperliquid fee tier, 0 to 6'],['hl_staking_discount_pct','HYPE staking discount, %'],['min_24h_volume_usd','Minimum daily volume, dollars'],['min_oi_usd','Minimum open interest, dollars']];
function renderLab(s) {
  const sh = s.shadow;
  $('tab-lab').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Walk-forward results</h2><p class="muted">Rules fixed in advance and registered before the data was read. Each bar is one untouched 20-day block, net of fees, stop slippage and hourly funding.</p>
  ${s.scoreboard.map((r,i)=>`<div class="pos"><div class="top"><span class="name">${esc(r.label)}</span>${r.tested?tier(r.status):tier('')}${r.tested?`<span>${r.passing} of ${r.windows} blocks positive</span><span>Sharpe ${num(r.sharpe)}</span><span>t ${num(r.tstat)}</span><span>${num(r.maker_bps,0)} bps resting</span><span>${num(r.taker_bps,0)} bps crossing</span><span>${num(r.stress2x_bps,0)} bps at double cost</span><span>drawdown ${num(r.max_drawdown_pct,0)}%</span><span>${r.trades} trades</span>`:'<span class="muted">not tested</span>'}</div>${r.tested?`<p class="muted">${esc(r.notes)}</p><div id="ch-b${i}"></div>`:''}</div>`).join('')}</div>
  <div class="c6 box"><h2>Forward sample</h2><p>Every signal is logged by rule, with no choice about which ones count. Results stay unread until ${esc(sh.read_date)}.</p><div class="scroll"><table><thead><tr><th>Playbook</th><th class="n">Logged</th><th class="n">Open</th><th class="n">Closed</th><th class="n">Never filled</th></tr></thead><tbody>${s.scoreboard.map(r=>{const q=(sh.by_playbook||{})[r.playbook_id]||{};return `<tr><td>${esc(r.label)}</td><td class="n">${q.total||0}</td><td class="n">${q.open||0}</td><td class="n">${q.closed||0}</td><td class="n">${q.unfilled||0}</td></tr>`;}).join('')}</tbody></table></div></div>
  <div class="c6 box"><h2>Settings</h2><form id="f-prof"><div class="two">${FIELDS.map(([k,l])=>`<label class="f">${l}<input name="${k}" type="number" step="any" value="${esc(s.profile[k])}"/></label>`).join('')}
  <label class="f">Order type<select name="default_order_mode"><option value="maker_alo" ${s.profile.default_order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${s.profile.default_order_mode==='taker'?'selected':''}>Crossing the spread</option></select></label></div>
  <label class="f" style="margin-top:10px">Hyperliquid address, public 0x only<input name="hl_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.hl_wallet_address||'')}"/></label>
  <label class="f" style="margin-top:10px">Solana address, public only<input name="solana_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.solana_wallet_address||'')}"/></label>
  <p class="muted" style="margin-top:10px">Never enter a private key or seed phrase. The desk refuses them.</p><button class="btn go">Save settings</button> <span id="prof-msg" class="muted" role="status"></span></form></div></div>`;
  if (S.tab==='lab') s.scoreboard.forEach((r,i) => r.tested && chart('ch-b'+i, {kind:'bar', h:130, zero:true, series:[{name:r.label, pts:(r.blocks||[]).map((q,j)=>[j,q[1]])}], yf:v=>num(v,1)+'%', label:r.label+' net return by test block', tip:(q,j)=>`${new Date(r.blocks[j][0]).toISOString().slice(0,10)}: ${num(q[1],2)}%`}));
}
/* ── Trade Lab: multi-model directional & leverage simulator ─────────── */
let simTimer = null;
function renderDistRail(id, plan, dist, viewTilted, ob) {
  const el = $(id); if (!el || !plan || !ok(plan.entry_px)) return;
  const W = Math.max(320, el.clientWidth || 860), H = 148, yAxis = 98, yTop = 14, long = plan.side !== 'short';
  const r = plan.rail || {};
  const stopD = ok(r.stop) ? Math.abs(r.entry - r.stop) : r.entry * 0.05;
  const cap = long ? r.entry - 5 * stopD : r.entry + 5 * stopD;
  const far = ok(r.liq) && (long ? r.liq < cap : r.liq > cap);
  const liq = !ok(r.liq) ? null : far ? cap : r.liq;
  const dpts = (dist && Array.isArray(dist.points)) ? dist.points : [];
  const xs = [r.entry, r.stop, r.target, r.mark, liq, ...dpts.map(p => p.px)].filter(ok);
  if (liq === null) xs.push(cap);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  const pad = (hi - lo) * 0.04 || r.entry * 0.01; lo -= pad; hi += pad;
  const X = v => Math.max(0, Math.min(W, (v - lo) / (hi - lo) * W));
  const Yd = h => yAxis - 10 - Math.max(0, Math.min(1, h)) * (yAxis - 10 - yTop);

  let g = '';
  // Shaded zones behind the density curve
  if (liq !== null) {
    const lx0 = long ? 0 : X(liq), lx1 = long ? X(liq) : W;
    g += `<rect x="${lx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, lx1 - lx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--crimson-fill)" fill-opacity=".28"/>`;
  }
  if (ok(r.stop)) {
    g += `<rect x="${Math.min(X(r.stop), X(r.entry)).toFixed(1)}" y="${yTop}" width="${Math.abs(X(r.stop) - X(r.entry)).toFixed(1)}" height="${yAxis - yTop}" fill="var(--risk)" fill-opacity=".55"/>`;
  }
  if (ok(r.target)) {
    const tx0 = long ? X(r.target) : 0, tx1 = long ? W : X(r.target);
    g += `<rect x="${tx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, tx1 - tx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--good)" fill-opacity=".10"/>`;
  }
  // L2 resting order book depth bars (execution overlay only — never alters model density)
  const obPts = (ob && ob.available && Array.isArray(ob.depth_profile))
    ? ob.depth_profile.filter(lv => ok(lv.px) && ok(lv.usd) && lv.px >= lo && lv.px <= hi)
    : [];
  if (obPts.length) {
    const maxUsd = Math.max(...obPts.map(lv => lv.usd), 1);
    const maxBarH = (yAxis - 10 - yTop) * 0.52;
    const barW = Math.max(2.5, Math.min(8, W / Math.max(obPts.length * 1.6, 30)));
    obPts.forEach(lv => {
      const h = Math.max(2, (lv.usd / maxUsd) * maxBarH);
      const bx = X(lv.px) - barW / 2;
      const by = (yAxis - 10) - h;
      const isSpoof = !!lv.spoof_risk || lv.classification === 'concentrated_spoofable';
      const isStruct = lv.classification === 'structural_shelf';
      const fill = isSpoof ? 'var(--crimson)' : isStruct ? (lv.side === 'bid' ? 'var(--good)' : 'var(--amber)') : 'var(--muted)';
      const op = isSpoof ? '.50' : isStruct ? '.36' : '.20';
      const stroke = isSpoof ? ' stroke="var(--crimson)" stroke-width="1" stroke-dasharray="2 2"' : '';
      g += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" fill-opacity="${op}"${stroke}/>`;
    });
  }
  // Density polygons
  if (dpts.length > 2) {
    const baseY = (yAxis - 10).toFixed(1);
    const mLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.market).toFixed(1)).join(' ');
    const mArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${mLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
    g += `<polygon points="${mArea}" fill="var(--short)" fill-opacity=".18"/><polyline fill="none" stroke="var(--short)" stroke-width="1.6" points="${mLine}"/>`;
    if (viewTilted) {
      const vLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.view).toFixed(1)).join(' ');
      const vArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${vLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
      g += `<polygon points="${vArea}" fill="var(--amber)" fill-opacity=".16"/><polyline fill="none" stroke="var(--amber)" stroke-width="2" points="${vLine}"/>`;
    }
  }
  // To-scale liquidation rail at bottom
  const band = (a, b, fill) => `<rect x="${Math.min(X(a), X(b)).toFixed(1)}" y="${yAxis - 5}" width="${Math.abs(X(a) - X(b)).toFixed(1)}" height="10" fill="${fill}"/>`;
  const tick = (v, c, w = 2) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yAxis - 9}" y2="${yAxis + 9}" stroke="${c}" stroke-width="${w}"/>`;
  const vline = (v, c) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yTop}" y2="${yAxis - 10}" stroke="${c}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
  g += `<line x1="0" x2="${W}" y1="${yAxis}" y2="${yAxis}" stroke="var(--line)"/>`;
  if (liq !== null) g += vline(liq, 'var(--crimson)') + band(long ? lo : liq, long ? liq : hi, 'var(--crimson-fill)') + tick(liq, 'var(--crimson)');
  if (ok(r.stop)) g += vline(r.stop, 'var(--strong)') + band(r.stop, r.entry, 'var(--risk)') + tick(r.stop, 'var(--strong)');
  if (ok(r.target)) g += vline(r.target, 'var(--good)') + tick(r.target, 'var(--good)');
  g += vline(r.entry, 'var(--amber)') + tick(r.entry, 'var(--amber)');
  if (ok(r.mark)) g += `<circle cx="${X(r.mark).toFixed(1)}" cy="${yAxis}" r="4.5" fill="var(--strong)" stroke="var(--surface)" stroke-width="2"/>`;

  const placed = [];
  const lab = (v, text, row, c) => {
    const x = X(v), a = x < 64 ? 'start' : x > W - 64 ? 'end' : 'middle';
    let y = row === 0 ? yAxis + 22 : yAxis + 37;
    if (placed.some(p => p.row === row && Math.abs(p.x - x) < 92)) y = row === 0 ? yAxis + 37 : yAxis + 22;
    placed.push({x, row});
    return `<text x="${x.toFixed(1)}" y="${y}" text-anchor="${a}" style="fill:${c || 'var(--muted)'}">${text}</text>`;
  };
  if (liq !== null) g += lab(liq, (far && long ? '◂ ' : '') + 'liq ' + px(r.liq) + (far && !long ? ' ▸' : ''), 0, 'var(--crimson)');
  if (ok(r.stop)) g += lab(r.stop, 'stop ' + px(r.stop), 1, 'var(--ink)');
  g += lab(r.entry, 'entry ' + px(r.entry), 0, 'var(--amber)');
  if (ok(r.target)) g += lab(r.target, 'target ' + px(r.target), 1, 'var(--good)');
  g += `<line class="xh" y1="${yTop}" y2="${yAxis + 9}" stroke="var(--strong)" stroke-dasharray="2 3" visibility="hidden"/>`;

  const srcLbl = dist && dist.source === 'deribit_svi' ? 'Deribit SVI options density' : 'Student-t fat-tail density';
  const obLeg = obPts.length ? '<span><i style="background:var(--good)"></i>L2 structural bids</span><span><i style="background:var(--crimson)"></i>L2 concentrated/spoofable (n≤3)</span>' : '';
  const leg = `<div class="legend"><span><i style="background:var(--short)"></i>${esc(srcLbl)}</span>${viewTilted ? '<span><i style="background:var(--amber)"></i>Your tilted view</span>' : ''}${obLeg}<span><i style="background:var(--crimson)"></i>Liquidation</span><span><i style="background:var(--good)"></i>Target</span></div>`;
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Price distribution, L2 depth overlay and liquidation rail">${g}</svg>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('.xh');
  svg.onmousemove = e => {
    const b = svg.getBoundingClientRect(), mx = Math.max(0, Math.min(W, (e.clientX - b.left) * W / b.width));
    const pAt = lo + (mx / W) * (hi - lo), move = (pAt - plan.entry_px) / plan.entry_px;
    const sign = long ? 1 : -1;
    let pnl = plan.notional_usd * sign * move;
    let zone = '';
    if (ok(plan.liq_px) && ((long && pAt <= plan.liq_px) || (!long && pAt >= plan.liq_px))) { pnl = -plan.margin_usd; zone = ' (past liquidation)'; }
    else if ((long && pAt <= plan.stop_px) || (!long && pAt >= plan.stop_px)) zone = ' (past stop)';
    else if (ok(plan.target_px) && ((long && pAt >= plan.target_px) || (!long && pAt <= plan.target_px))) zone = ' (past target)';
    let obTxt = '';
    if (obPts.length) {
      let bestLv = null, bestDist = Infinity;
      for (const lv of obPts) {
        const dFrac = Math.abs(lv.px - pAt) / Math.max(pAt, 1e-9);
        if (dFrac < bestDist) { bestDist = dFrac; bestLv = lv; }
      }
      if (bestLv && bestDist <= 0.008) {
        const nStr = ok(bestLv.n) ? ` · n=${bestLv.n}` : '';
        obTxt = `<br/>L2 ${esc(bestLv.side)} @ ${px(bestLv.px)}: ${usd(bestLv.usd, 0)}${esc(nStr)} (${esc(words(bestLv.classification || ''))})`;
      }
    }
    xh.setAttribute('x1', mx.toFixed(1)); xh.setAttribute('x2', mx.toFixed(1)); xh.setAttribute('visibility', 'visible');
    tip(e, `<b>${px(pAt)}</b> (${spct(move, 2)})${esc(zone)}<br/>Gross PnL ${susd(pnl, 2)} (${num(pnl / Math.max(plan.risk_usd, 1), 2)}R)${obTxt}`);
  };
  svg.onmouseleave = () => { xh.setAttribute('visibility', 'hidden'); tip(); };
}

function renderKellySvg(id, kZero, kView, viewTilted) {
  const el = $(id); if (!el) return;
  const active = viewTilted && kView && kView.available ? kView : kZero;
  if (!active || !active.available || !active.curve || !active.curve.length) {
    el.innerHTML = '<p class="muted">Kelly curve unavailable.</p>'; return;
  }
  const series = [];
  if (kZero && kZero.available && kZero.curve.length) {
    series.push({name:'Zero drift', color:'var(--muted)', pts:kZero.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  if (viewTilted && kView && kView.available && kView.curve.length) {
    series.push({name:'Your view', color:'var(--good)', pts:kView.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  chart(id, {
    h:195, zero:true, series,
    xf:v => num(v, 1) + '% risk', yf:v => (v >= 0 ? '+' : '') + num(v, 2) + '%',
    label:'Expected compound log growth per trade vs risk percent',
    tip:p => `Risk ${num(p[0], 2)}%: growth ${p[1] >= 0 ? '+' : ''}${num(p[1], 3)}%/trade<br/>P(20% drawdown in 25 trades): ${pct(p[2].p_dd_20_in_25, 0)}`
  });
}

function heatmapHtml(frontier, stopFrac, holdH) {
  if (!frontier || !frontier.rows || !frontier.rows.length) return '<p class="muted">Frontier unavailable.</p>';
  const bg = p => p < 0.35 ? 'color-mix(in srgb,var(--crimson-fill) 55%,var(--bg))'
    : p < 0.65 ? 'color-mix(in srgb,var(--amber) 24%,var(--bg))'
    : 'color-mix(in srgb,var(--good) 24%,var(--bg))';
  return `<div class="scroll"><table class="hm"><thead><tr><th>Hold \\ Stop</th>${frontier.stop_labels.map(l => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>
  ${frontier.rows.map(r => `<tr><th>${hrs(r.hold_hours)}</th>${r.cells.map(c => {
    const act = Math.abs(c.stop_dist_frac - stopFrac) < 0.008 && Math.abs(r.hold_hours - holdH) < 1;
    const tipTxt = `${c.stop_label} (${pct(c.stop_dist_frac, 1)}) over ${hrs(r.hold_hours)}: ${pct(c.p_survive_stop, 0)} survive noise, max safe ${num(c.max_safe_leverage, 1)}x${c.liq_trap ? ' — LIQ TRAP at current leverage' : ''}. Click to apply.`;
    return `<td class="${c.liq_trap ? 'trap' : ''} ${act ? 'act' : ''}" style="background:${bg(c.p_survive_stop)}" data-hm="${(c.stop_dist_frac * 100).toFixed(2)}|${r.hold_hours}" data-tip="${esc(tipTxt)}"><b>${pct(c.p_survive_stop, 0)}</b><small>${c.liq_trap ? 'trap · ' : ''}safe ${num(c.max_safe_leverage, 1)}x</small></td>`;
  }).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function mirrorCardHtml(sideData, label, active) {
  const pl = sideData.plan, rq = sideData.required_edge, mc = sideData.models.monte_carlo.zero_drift;
  const fTxt = rq.funding_is_tailwind ? `earns ${usd(Math.abs(rq.funding_cost_usd), 2)}` : `pays ${usd(rq.funding_cost_usd, 2)}`;
  return `<div class="box" style="${active ? 'border-color:var(--amber)' : ''}">
    <div class="pos" style="padding-top:0"><div class="top"><span class="name ${pl.side === 'long' ? 'lean-long' : 'lean-short'}">${esc(label)} (${esc(pl.side)})</span>
      <span>${usd(pl.notional_usd)} @ ${num(pl.leverage, 2)}x</span><span class="muted">safe max ${num(pl.max_safe_leverage, 2)}x</span>
      ${!active ? `<button class="btn" data-flip-side="${esc(pl.side)}">Switch to ${esc(pl.side)}</button>` : '<span class="tag">selected</span>'}</div>
    ${rail(pl.rail, true, 540)}</div>
    <dl style="margin-top:8px">
      <dt>Stop / Target</dt><dd>${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)}) / ${ok(pl.target_px) ? px(pl.target_px) : 'clock exit'}</dd>
      <dt>Liquidation</dt><dd class="liq">${ok(pl.liq_px) ? px(pl.liq_px) + ' (' + pct(pl.liq_dist_frac, 0) + ' away)' : 'none at entry'}${pl.liq_trap ? ' · TRAP' : ''}</dd>
      <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${fTxt} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
      <dt>Entry / stop slippage</dt><dd>${num(pl.entry_slip_bps, 1)} / ${num(pl.exit_slip_bps, 1)} bps (${esc(pl.slippage_source)})</dd>
      <dt>Zero-EV drift needed</dt><dd>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) + ' favorable' : na}</dd>
      <dt>MC zero-drift (Target / Stop / EV)</dt><dd>${pct(mc.p_target, 0)} / ${pct(mc.p_stop, 0)} / <span class="${sgn(mc.ev_usd)}">${susd(mc.ev_usd, 2)}</span></dd>
    </dl></div>`;
}

function modelsTableHtml(m, viewTilted) {
  const row = (name, sub, d, isOpt) => {
    if (!d || !d.available) return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td><td colspan="7" class="muted">${esc((d && d.reason) || 'Unavailable.')}</td></tr>`;
    if (isOpt) {
      return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
        <td class="n">${ok(d.p_touch_target) ? pct(d.p_touch_target, 0) + ' touch' : na}</td>
        <td class="n">${ok(d.p_touch_stop) ? pct(d.p_touch_stop, 0) + ' touch' : na}</td>
        <td class="n liq">${ok(d.p_touch_liq) ? pct(d.p_touch_liq, 0) + ' touch' : '0%'}</td>
        <td class="n muted">terminal</td>
        <td class="n">${pct(d.p_profit_terminal, 0)}</td>
        <td class="n muted" colspan="2">1σ move ${pct(m.deribit.one_sigma_frac, 1)} · 25Δ skew ${spct(m.deribit.skew_25d, 1)}</td></tr>`;
    }
    const q = d.quantiles_r || {};
    return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
      <td class="n good">${pct(d.p_target, 0)}</td><td class="n warn">${pct(d.p_stop, 0)}</td><td class="n liq">${pct(d.p_liq, 0)}</td>
      <td class="n muted">${pct(d.p_time_exit, 0)}</td><td class="n">${pct(d.p_profit, 0)}</td>
      <td class="n ${sgn(d.ev_usd)}">${susd(d.ev_usd, 2)}<br/><span class="muted">${num(d.ev_r, 2)}R</span></td>
      <td class="n muted">${ok(q.p05) ? num(q.p05, 2) + 'R' : na} / ${ok(q.cvar_05) ? num(q.cvar_05, 2) + 'R' : na}</td></tr>`;
  };
  const emp = m.empirical || {}, mc = m.monte_carlo || {}, der = m.deribit || {};
  const empAll = emp.all_history || {}, empVol = emp.vol_matched || {};
  let rows = row('Empirical history (all)', emp.available ? `${emp.bar_interval} bars · ${empAll.n_windows} windows` : 'historical OHLC', emp.available ? empAll : emp, false);
  if (empVol.available) rows += row('Empirical history (similar vol)', `${empVol.n_windows} windows in RV band`, empVol, false);
  rows += row('Fat-tail Student-t MC (zero drift)', `df ${num(mc.df_t, 1)} · vol ${pct(mc.sigma_base, 0)} (${mc.sigma_source})`, mc.zero_drift, false);
  if (viewTilted) rows += row('Fat-tail Student-t MC (your view)', `drift ${spct(mc.user_view.drift_horizon_pct, 1)} · vol ${pct(mc.sigma_view, 0)}`, mc.user_view, false);
  rows += row('Deribit SVI options (Market Q)', der.available ? `risk-neutral · ${der.interpolation_mode}` : 'options surface', der.available ? {...der.market_q, available:true} : der, true);
  if (der.available && viewTilted) rows += row('Deribit SVI options (your view)', 'view-tilted density', {...der.view_p, available:true}, true);
  return `<div class="scroll"><table><thead><tr><th>Model</th><th class="n">Target 1st</th><th class="n">Stop 1st</th><th class="n">Liquidated</th><th class="n">Time exit</th><th class="n">P(profit)</th><th class="n">Net EV</th><th class="n">p05 / CVaR 5%</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted">Checked on 2020 to 2026 weeks: the fat-tail model, which holds the last 20 days' volatility constant, understated big moves (its 95% range held 90% to 91% of weeks). For stop and liquidation odds that passed their check, use <button class="link" data-tab="odds">7 Odds</button>.</p>`;
}

function orderbookHtml(ob) {
  if (!ob || !ob.available) {
    return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls</h2><p class="muted">${esc((ob && ob.reason) || 'L2 order book unavailable (offline or not fetched).')}</p></div>`;
  }
  const clsBadge = w => {
    if (w.classification === 'structural_shelf') return '<span class="good">Structural shelf</span>';
    if (w.classification === 'concentrated_spoofable' || w.spoof_risk) return '<span class="liq">Concentrated / Spoofable</span>';
    if (w.classification === 'mixed_cluster') return '<span class="warn">Mixed cluster</span>';
    return '<span class="muted">n unknown</span>';
  };
  const persTxt = w => {
    if (!w.persistence_total || w.persistence_status === 'no_history') return '<span class="muted">no history</span>';
    const cls = w.persistence_status === 'persistent' ? 'good' : 'warn';
    return `<span class="${cls}">${esc(words(w.persistence_status))} (${w.persistence_hits}/${w.persistence_total})</span>`;
  };
  const wallTbl = (title, rows) => `<div><h3 style="margin:6px 0;font-size:13px">${esc(title)}</h3>${rows && rows.length ? `<div class="scroll"><table><thead><tr><th class="n">Price</th><th class="n">Dist</th><th class="n">USD</th><th class="n">Orders n</th><th class="n">Avg/Order</th><th>Class</th><th>Persistence</th></tr></thead><tbody>${rows.map(w => `<tr class="row"><td class="n">${px(w.px)}</td><td class="n">${spct(w.dist_pct, 2)}</td><td class="n">${usd(w.usd, 0)}</td><td class="n">${ok(w.n) ? w.n : na}</td><td class="n">${ok(w.avg_order_usd) ? usd(w.avg_order_usd, 0) : na}</td><td>${clsBadge(w)}</td><td>${persTxt(w)}</td></tr>`).join('')}</tbody></table></div>` : '<p class="muted">No dominant walls detected.</p>'}</div>`;
  const haz = ob.hazards || [];
  const hazHtml = haz.length
    ? `<div class="notice bad" style="margin:8px 0">${haz.map(h => `<div><b class="${h.severity === 'high' ? 'liq' : 'warn'}">[${esc(words(h.code))}]</b> <b>${esc(h.title)}:</b> ${esc(h.detail)}</div>`).join('')}</div>`
    : '<p class="good" style="margin:6px 0">No stop-sweep, target-wall stall, spoof-reliance, or stop air-pocket hazards detected on current levels.</p>';
  const alo = ob.maker_alo_suggestion;
  const aloHtml = alo ? `<div class="notice" style="margin:6px 0"><b>Maker ALO suggestion:</b> ${esc(alo.note || '')}</div>` : '';
  const bands = ob.bands || [];
  const bandTbl = bands.length ? `<div class="scroll"><table><thead><tr><th>Band</th><th class="n">Bid USD</th><th class="n">Ask USD</th><th class="n">Imbalance</th><th class="n">Bid n / Ask n</th><th>Coverage</th></tr></thead><tbody>${bands.map(b => `<tr class="row"><td><b>${esc(b.label)}</b> <span class="muted">(${esc(b.source || '')})</span></td><td class="n">${usd(b.bid_usd, 0)}</td><td class="n">${usd(b.ask_usd, 0)}</td><td class="n ${sgn(b.imbalance)}">${ok(b.imbalance) ? spct(b.imbalance, 1) : na}</td><td class="n">${ok(b.bid_orders_n) ? b.bid_orders_n : na} / ${ok(b.ask_orders_n) ? b.ask_orders_n : na}</td><td class="${b.covered ? 'good' : 'muted'}">${b.covered ? 'full' : 'partial'}</td></tr>`).join('')}</tbody></table></div>` : '';
  const spTxt = ok(ob.spread_bps) ? `${num(ob.spread_bps, 2)} bps spread` : 'spread n/a';
  const nBadge = ob.has_order_counts ? 'order counts (n) live' : 'order counts unavailable';
  return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls <span class="muted" style="font-weight:400">(${esc(spTxt)} · ${esc(nBadge)} · ${esc(ob.wall_resolution || 'fine')} book)</span></h2>
    ${hazHtml}${aloHtml}${bandTbl}
    <div class="two" style="margin-top:8px">${wallTbl('Resting Bid Walls (support)', ob.bid_walls)}${wallTbl('Resting Ask Walls (resistance)', ob.ask_walls)}</div>
    <p class="muted" style="margin-top:8px">${esc(ob.honest_note || '')}</p></div>`;
}

function paintSimOutput() {
  const out = $('tl-out'); if (!out) return;
  if (S.sim.error) { out.innerHTML = `<div class="notice bad">${esc(S.sim.error)}</div>`; return; }
  const d = S.sim.result;
  if (!d) { out.innerHTML = `<p class="muted ${S.sim.loading ? 'scanning' : ''}">${S.sim.loading ? 'Running triple-barrier models, options density and BTC stress…' : 'Choose a coin and parameters above to simulate.'}</p>`; return; }

  const p = d.primary, pl = p.plan, rq = p.required_edge, m = p.models;
  const viewTilted = Math.abs(d.view.drift_pct) > 1e-6 || Math.abs(d.view.vol_mult - 1.0) > 1e-6;
  const cmp = d.compass, cnt = cmp.counts;
  const tagLbl = t => t === 'historical_test' ? 'old history test' : t === 'structural_cost' ? 'structural cost' : 'market context';

  const chkList = Array.isArray(d.call_checks) ? d.call_checks : [];
  const chkHtml = chkList.length ? `<div style="margin-top:10px">${chkList.map(c => `<div class="${c.severity === 'warning' ? 'warn' : 'muted'}" style="margin-top:4px">${c.severity === 'warning' ? '▲ ' : '● '}${esc(c.text)}</div>`).join('')}</div>` : '';

  const compassHtml = `<div class="c12 box"><h2>Directional evidence compass <span class="muted" style="font-weight:400">(${cnt.long} long · ${cnt.short} short · ${cnt.neutral} neutral${cnt.unavailable ? ' · ' + cnt.unavailable + ' n/a' : ''})</span></h2>
    <div class="compass">${cmp.pillars.map(x => `<div class="pillar ${esc(x.lean)}" data-tip="${esc(x.detail)}"><div class="ptop"><span>${esc(x.label)}</span><span class="${x.lean === 'long' ? 'lean-long' : x.lean === 'short' ? 'lean-short' : 'muted'}">${esc(x.lean)}</span></div>
      <div class="pval">${esc(x.value)}</div><span class="tag">${esc(tagLbl(x.evidence_tag))}</span></div>`).join('')}</div>${chkHtml}</div>`;

  const gatesTxt = (pl.gates || []).length ? `<p class="liq" style="margin-top:8px">Gates: ${pl.gates.map(g => esc(words(g))).join(' · ')}</p>` : '';
  const warnTxt = (pl.warnings || []).map(w => `<p class="warn">${esc(w)}</p>`).join('');
  const mfFlags = (d.micro_flow && Array.isArray(d.micro_flow.flags)) ? d.micro_flow.flags : [];
  const mfHtml = mfFlags.length ? `<div class="lv-pills" style="margin-top:8px">${mfFlags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : ''}">${esc(f.text)}</span>`).join('')}</div>` : '';
  const ioTc = d.intraday_odds && d.intraday_odds.trade_check && d.intraday_odds.trade_check.p_stop;
  const ioHtml = ioTc ? `<p class="muted" style="margin-top:6px">Session-vol stop touch risk (${esc(d.intraday_odds.current_session)}, next 4h ${num(d.intraday_odds.next_4h_mult, 2)}x typical · unchecked): <b>4h ${pct(ioTc['4'], 0)}</b> · <b>12h ${pct(ioTc['12'], 0)}</b> · <b>24h ${pct(ioTc['24'], 0)}</b> · <b>48h ${pct(ioTc['48'], 0)}</b>.</p>` : '';
  const railHtml = `<div class="c12 box">
    <div class="pos" style="padding:0"><div class="top">
      <span class="name">${esc(d.coin)} ${esc(pl.side)} ${num(pl.leverage, 2)}x</span>
      <span>entry ${px(pl.entry_px)}</span><span>stop ${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)})</span>
      <span>${ok(pl.target_px) ? 'target ' + px(pl.target_px) + ' (' + num(pl.reward_risk_gross, 2) + 'R)' : 'clock exit ' + hrs(pl.hold_hours)}</span>
      <span class="liq">${ok(pl.liq_px) ? 'liq ' + px(pl.liq_px) + ' (' + num(pl.stop_to_liq_ratio, 1) + ' stops)' : 'unliquidatable at entry'}</span>
      <button class="btn go" id="b-tl-stage">Stage this plan</button>
    </div></div>
    <div id="tl-rail" style="margin-top:8px"></div>
    <div class="kpis">
      <div class="kpi"><span>Notional / Margin</span><b>${usd(pl.notional_usd)} / ${usd(pl.margin_usd)}</b></div>
      <div class="kpi"><span>Risk at stop</span><b>${usd(pl.risk_usd, 2)} (${num(pl.risk_pct, 2)}%)</b></div>
      <div class="kpi"><span>Max safe leverage</span><b>${num(pl.max_safe_leverage, 2)}x</b></div>
      <div class="kpi"><span>Break-even price</span><b>${px(rq.breakeven_px)} (${spct(rq.breakeven_move_frac, 2)})</b></div>
      <div class="kpi"><span>Zero-EV drift needed</span><b>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) : na}</b></div>
      <div class="kpi"><span>RV 20d / ATR 14d</span><b>${pct(d.rv20, 0)} / ${pct(d.atr_pct, 1)}</b></div>
    </div>${ioHtml}${mfHtml}${gatesTxt}${warnTxt}</div>`;

  const mirrorHtml = d.mirror ? `<div class="c12 box"><h2>Long vs Short mirror <span class="muted" style="font-weight:400">(same risk $, same stop %, same hold)</span></h2>
    ${d.mirror_summary && d.mirror_summary.highlights.length ? `<div class="notice">${d.mirror_summary.highlights.map(h => `<div>${esc(h)}</div>`).join('')}</div>` : ''}
    <div class="mirror">${mirrorCardHtml(pl.side === 'long' ? p : d.mirror, 'Long', pl.side === 'long')}${mirrorCardHtml(pl.side === 'short' ? p : d.mirror, 'Short', pl.side === 'short')}</div></div>` : '';

  const modelsHtml = `<div class="c12 box"><h2>Probability of success — 3 transparent models</h2>${modelsTableHtml(m, viewTilted)}</div>`;

  const kAct = viewTilted ? p.kelly.user_view : p.kelly.zero_drift;
  const reqKellyHtml = `<div class="c5 box"><h2>Required edge & cost inversion</h2><dl>
    <dt>Round-trip fees (${esc(words(pl.order_mode))})</dt><dd>${usd(rq.round_trip_fee_usd, 2)}</dd>
    <dt>Estimated slippage</dt><dd>${usd(rq.round_trip_slip_usd, 2)} (${esc(pl.slippage_source)})</dd>
    <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${rq.funding_is_tailwind ? 'earn ' : 'pay '}${usd(Math.abs(rq.funding_cost_usd), 2)} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
    <dt>Total friction</dt><dd>${susd(rq.total_friction_usd, 2)} (${num(rq.total_friction_bps, 1)} bps)</dd>
    <dt>Net win at target / loss at stop</dt><dd>${ok(rq.win_at_target_usd) ? usd(rq.win_at_target_usd, 2) : 'clock'} / -${usd(rq.loss_at_stop_usd, 2)}</dd>
    <dt>Break-even win rate</dt><dd>${ok(rq.breakeven_win_rate) ? pct(rq.breakeven_win_rate, 1) : na}</dd>
    <dt>Solved zero-EV horizon drift</dt><dd>${ok(rq.breakeven_drift_pct) ? spct(rq.breakeven_drift_pct, 2) + ' price move' : 'unreachable'}</dd>
  </dl></div>
  <div class="c7 box"><h2>Kelly compound growth & drawdown</h2>
    <p class="muted">${kAct && kAct.available ? `Full Kelly ${num(kAct.full_kelly_risk_pct, 2)}% · Half ${num(kAct.half_kelly_risk_pct, 2)}% · Quarter ${num(kAct.quarter_kelly_risk_pct, 2)}% risk/trade.${kAct.overbetting ? ' <b class="liq">Current risk is above Kelly for this model.</b>' : ''}` : 'Unavailable.'}</p>
    <div id="tl-kelly"></div></div>`;

  const hmHtml = `<div class="c12 box"><h2>Stop × hold-time survival frontier</h2><p class="muted">Probability of surviving normal noise without stopping out, plus max safe leverage. Click any cell to apply its stop and hold time.</p>${heatmapHtml(d.survival_frontier, pl.stop_dist_frac, pl.hold_hours)}</div>`;

  const veh = d.vehicles || {};
  const vehHtml = `<div class="c12 box"><h2>Vehicle comparison: perp vs option vs spread</h2>${veh.available ? `<p><b class="verdict">${esc(VERD[veh.verdict] || veh.verdict)}</b> — ${esc(veh.verdict_reason)}</p>
    <div class="scroll"><table><thead><tr><th>Vehicle</th><th class="n">Max loss</th><th class="n">Breakeven</th><th class="n">Carry / theta</th><th class="n">Market Q EV / PoP</th><th class="n">Your view EV / PoP</th></tr></thead><tbody>
      <tr class="row"><td><b>Hyperliquid perp (${num(veh.perp.leverage, 1)}x)</b><br/><span class="muted">${veh.perp.liq_trap ? '<span class="liq">LIQ TRAP</span>' : ok(veh.perp.liq_px) ? 'liq ' + px(veh.perp.liq_px) : 'unliquidatable at entry'}</span></td><td class="n">${usd(veh.perp.max_loss_at_stop_usd, 2)}</td><td class="n">${px(veh.perp.breakeven_px)} (${spct(veh.perp.breakeven_move_frac, 2)})</td><td class="n">${susd(veh.perp.carry_and_cost_usd, 2)}</td><td class="n">${susd(m.monte_carlo.zero_drift.ev_usd, 2)} / ${pct(m.monte_carlo.zero_drift.p_profit, 0)}</td><td class="n">${susd(m.monte_carlo.user_view.ev_usd, 2)} / ${pct(m.monte_carlo.user_view.p_profit, 0)}</td></tr>
      <tr class="row"><td><b>${esc(veh.long_option.label)}</b><br/><span class="muted">IV ${pct(veh.long_option.iv, 0)}, no stop-out wick</span></td><td class="n">${usd(veh.long_option.max_loss_usd, 2)}</td><td class="n">${px(veh.long_option.breakeven_px)} (${spct(veh.long_option.breakeven_move_frac, 1)})</td><td class="n warn">-${usd(veh.long_option.theta_drag_hold_usd, 2)} theta</td><td class="n">${susd(veh.long_option.ev_market_q_usd, 2)} / ${pct(veh.long_option.pop_market_q, 0)}</td><td class="n ${sgn(veh.long_option.ev_view_p_usd)}">${susd(veh.long_option.ev_view_p_usd, 2)} / ${pct(veh.long_option.pop_view_p, 0)}</td></tr>
      ${veh.debit_spread ? `<tr class="row"><td><b>${esc(veh.debit_spread.label)}</b><br/><span class="muted">max gain ${usd(veh.debit_spread.max_gain_usd, 0)}</span></td><td class="n">${usd(veh.debit_spread.max_loss_usd, 2)}</td><td class="n">${px(veh.debit_spread.breakeven_px)} (${spct(veh.debit_spread.breakeven_move_frac, 1)})</td><td class="n muted">capped spread</td><td class="n">${susd(veh.debit_spread.ev_market_q_usd, 2)} / ${pct(veh.debit_spread.pop_market_q, 0)}</td><td class="n ${sgn(veh.debit_spread.ev_view_p_usd)}">${susd(veh.debit_spread.ev_view_p_usd, 2)} / ${pct(veh.debit_spread.pop_view_p, 0)}</td></tr>` : ''}
    </tbody></table></div>` : `<p class="muted">${esc(veh.reason || 'Deribit options unavailable for this coin.')}</p>`}</div>`;

  const st = d.portfolio_stress || {shocks:[]};
  const eqSt = d.portfolio_equity_stress || {available:false, shocks:[]};
  const eqStressHtml = eqSt.available ? `<h3 style="margin-top:14px">Cross-asset ${esc(eqSt.benchmark || 'QQQ')} shock (30d BTC beta ${num(eqSt.btc_equity_beta, 2)}${ok(eqSt.btc_equity_corr) ? ', corr ' + num(eqSt.btc_equity_corr, 2) : ''})</h3>
    <div class="scroll"><table><thead><tr><th class="n">${esc(eqSt.benchmark || 'QQQ')} shock</th><th class="n">Implied BTC</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th>Triggered</th></tr></thead><tbody>
    ${eqSt.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.equity_shock_pct)}">${spct(r.equity_shock_pct, 0)}</td><td class="n muted">${spct(r.implied_btc_shock_pct, 1)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>` : '';
  const stressHtml = `<div class="c12 box"><h2>Portfolio correlated BTC shock</h2>
    <p class="muted">${esc(d.coin)} 30d beta to BTC: <b>${ok(st.candidate_btc_beta) ? num(st.candidate_btc_beta, 2) : na}</b> · ${st.existing_positions_count || 0} open book positions included.${st.unmodeled_coins && st.unmodeled_coins.length ? ' Unmodeled: ' + st.unmodeled_coins.map(esc).join(', ') + '.' : ''}</p>
    <div class="scroll"><table><thead><tr><th class="n">BTC shock</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th class="n">Equity impact</th><th>Triggered</th></tr></thead><tbody>
    ${st.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.btc_shock_pct)}">${spct(r.btc_shock_pct, 0)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td class="n ${sgn(r.combined_equity_pct)}">${spct(r.combined_equity_pct, 2)}</td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>${eqStressHtml}</div>`;

  const obHtml = orderbookHtml(d.orderbook);
  const notesHtml = `<div class="c12"><p class="muted">${(d.notes || []).map(esc).join(' ')}</p></div>`;

  out.innerHTML = `<div class="grid">${compassHtml}${railHtml}${obHtml}${mirrorHtml}${modelsHtml}${reqKellyHtml}${hmHtml}${vehHtml}${stressHtml}${notesHtml}</div>`;
  renderDistRail('tl-rail', pl, p.rail_distribution, viewTilted, d.orderbook);
  renderKellySvg('tl-kelly', p.kelly.zero_drift, p.kelly.user_view, viewTilted);
}

async function runSim() {
  clearTimeout(simTimer);
  const seq = ++S.sim.seq;
  S.sim.loading = true; S.sim.error = '';
  const st = $('tl-status'); if (st) { st.textContent = 'Simulating…'; st.className = 'muted scanning'; }
  const body = {
    coin: S.sim.coin, side: S.sim.side, compare_both: S.sim.compare_both,
    stop_pct: Math.max(0.25, +S.sim.stop_pct || 5) / 100,
    target_r: S.sim.target_r === '' || S.sim.target_r === null ? null : +S.sim.target_r,
    hold_hours: Math.max(1, +S.sim.hold_hours || 72),
    risk_pct: S.sim.risk_pct ? +S.sim.risk_pct : null,
    leverage: S.sim.leverage ? +S.sim.leverage : null,
    order_mode: S.sim.order_mode || null,
    view_drift_pct: (+S.sim.view_drift_pct || 0) / 100,
    view_vol_mult: +S.sim.view_vol_mult || 1.0
  };
  try {
    const res = await api('simulate', body);
    if (seq !== S.sim.seq) return;
    S.sim.result = res; S.sim.loading = false; S.sim.error = '';
    if (st) { st.textContent = `Updated ${px(res.mark_px)}`; st.className = 'muted'; }
    paintSimOutput();
  } catch (err) {
    if (seq !== S.sim.seq) return;
    S.sim.loading = false; S.sim.error = err.message;
    if (st) { st.textContent = 'Error'; st.className = 'liq'; }
    paintSimOutput();
  }
}

function scheduleSim(delay = 220) { clearTimeout(simTimer); simTimer = setTimeout(runSim, delay); }

function syncTradeControls() {
  const f = $('tl-form'); if (!f) return;
  if (f.coin) f.coin.value = S.sim.coin;
  if (f.stop_pct) f.stop_pct.value = S.sim.stop_pct;
  if (f.target_r) f.target_r.value = S.sim.target_r === null ? '' : S.sim.target_r;
  if (f.hold_hours) f.hold_hours.value = S.sim.hold_hours;
  if (f.leverage) f.leverage.value = S.sim.leverage;
  if (f.risk_pct && S.sim.risk_pct !== null) f.risk_pct.value = S.sim.risk_pct;
  if (f.order_mode && S.sim.order_mode) f.order_mode.value = S.sim.order_mode;
  if (f.view_drift_pct) f.view_drift_pct.value = S.sim.view_drift_pct;
  if (f.view_vol_mult) f.view_vol_mult.value = S.sim.view_vol_mult;
  const setTxt = (id, t) => { const e = $(id); if (e) e.textContent = t; };
  setTxt('tl-stop-v', num(+S.sim.stop_pct, 1) + '%');
  setTxt('tl-drift-v', (+S.sim.view_drift_pct >= 0 ? '+' : '') + num(+S.sim.view_drift_pct, 1) + '%');
  setTxt('tl-vol-v', num(+S.sim.view_vol_mult, 2) + 'x');
  document.querySelectorAll('[data-tl-mode]').forEach(b => {
    const m = b.dataset.tlMode;
    b.classList.toggle('on', (m === 'both' && S.sim.compare_both) || (m !== 'both' && !S.sim.compare_both && S.sim.side === m));
  });
}

function openTradeLab(coin, side, stopPct) {
  if (coin) S.sim.coin = coin;
  if (side === 'long' || side === 'short') S.sim.side = side;
  if (stopPct && isFinite(+stopPct) && +stopPct > 0) S.sim.stop_pct = +(+stopPct).toFixed(2);
  S.sim.result = null;
  if ($('dlg').open) { S.coin = null; $('dlg').close(); }
  show('trade');
  syncTradeControls();
  runSim();
}

function renderTrade(s) {
  const coins = [...new Set(['BTC', 'ETH', 'SOL', ...(s.coins || []).map(c => c.coin)])];
  if (S.sim.risk_pct === null) S.sim.risk_pct = s.profile.risk_per_trade_pct;
  if (S.sim.order_mode === null) S.sim.order_mode = s.profile.default_order_mode;
  if (!coins.includes(S.sim.coin)) coins.unshift(S.sim.coin);

  if (!$('tl-shell')) {
    $('tab-trade').innerHTML = `<div id="tl-shell">
      <div class="box" style="margin-bottom:18px">
        <div class="tl-bar">
          <b style="color:var(--strong)">Trade Lab</b>
          <div class="seg" role="group" aria-label="Direction mode">
            <button type="button" data-tl-mode="long">Long</button>
            <button type="button" data-tl-mode="short">Short</button>
            <button type="button" data-tl-mode="both">Compare Both</button>
          </div>
          ${['BTC', 'ETH', 'SOL'].map(c => `<button type="button" class="btn" data-tl-coin="${c}">${c}</button>`).join('')}
          <span id="tl-status" class="muted" style="margin-left:auto" role="status"></span>
          <button type="button" class="btn go" id="b-tl-run">Run</button>
        </div>
        <form id="tl-form" class="tl-ctrl">
          <label class="f">Coin<select name="coin">${coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select></label>
          <label class="f">Stop distance: <b id="tl-stop-v">${num(+S.sim.stop_pct, 1)}%</b><input name="stop_pct" type="range" min="1" max="20" step="0.5" value="${S.sim.stop_pct}"/></label>
          <label class="f">Target (R multiple)<select name="target_r"><option value="">None (clock exit)</option><option value="1.5">1.5R</option><option value="2">2.0R</option><option value="2.5">2.5R</option><option value="3">3.0R</option><option value="4">4.0R</option></select></label>
          <label class="f">Hold horizon<select name="hold_hours"><option value="12">12 hours</option><option value="24">24 hours</option><option value="48">2 days</option><option value="72">3 days</option><option value="120">5 days</option><option value="168">7 days</option><option value="336">14 days</option></select></label>
          <label class="f">Leverage (blank = safe auto)<input name="leverage" type="number" min="1" max="50" step="0.5" placeholder="auto" value="${esc(S.sim.leverage)}"/></label>
          <label class="f">Risk per trade, %<input name="risk_pct" type="number" min="0.25" max="10" step="0.25" value="${S.sim.risk_pct}"/></label>
          <label class="f">Order type<select name="order_mode"><option value="maker_alo">Resting, post-only</option><option value="taker">Cross the spread</option></select></label>
          <label class="f">View drift: <b id="tl-drift-v">0.0%</b><input name="view_drift_pct" type="range" min="-25" max="25" step="1" value="${S.sim.view_drift_pct}"/></label>
          <label class="f">View vol: <b id="tl-vol-v">1.00x</b><input name="view_vol_mult" type="range" min="0.5" max="2.0" step="0.05" value="${S.sim.view_vol_mult}"/></label>
        </form>
      </div>
      <div id="tl-out"></div>
    </div>`;
    syncTradeControls();
  } else {
    const sel = $('tl-form').coin;
    if (sel && sel.options.length !== coins.length) {
      sel.innerHTML = coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
      sel.value = S.sim.coin;
    }
  }
  if (!S.sim.result && !S.sim.loading) runSim();
  else paintSimOutput();
}

/* ── Odds: how far and how fast, never which way ──────────────────────── */
function cryptoFlagLabel(fl) {
  const id = String(fl.id || '');
  if (id === 'crypto_crowding') return 'CROWDING ELEVATED';
  if (id === 'thin_book') return 'THIN BOOK (±2%)';
  if (id === 'deribit_backwardation') return `DERIBIT INVERTED +${ok(fl.term_slope) ? (fl.term_slope*100).toFixed(1) : ''}vp`;
  if (id === 'deribit_put_skew') return `PUT SKEW ${ok(fl.rr_25d) ? (fl.rr_25d*100).toFixed(1) : ''}vp`;
  if (id === 'etf_flow_shock') return `ETF FLOW ${ok(fl.etf_net_flow_usd_m) ? (fl.etf_net_flow_usd_m>=0?'+':'-')+'$'+Math.abs(fl.etf_net_flow_usd_m).toFixed(0)+'M' : ''}`;
  if (id === 'coinbase_basis') return `CB BASIS ${ok(fl.coinbase_premium_bps) ? (fl.coinbase_premium_bps>=0?'+':'')+fl.coinbase_premium_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'equities_stress') return `EQUITIES STRESS${ok(fl.vix_level) ? ' · VIX ' + Number(fl.vix_level).toFixed(0) : ''}`;
  if (id === 'equities_conflict') return `EQUITIES CONFLICT (${String(fl.benchmark || 'QQQ')})`;
  if (id === 'spot_perp_flow') {
    const m = {spot_absorbing:'SPOT ABSORBING', spot_distributing:'SPOT DISTRIBUTING', spot_inflows:'5D SPOT INFLOWS', spot_outflows:'5D SPOT OUTFLOWS'};
    const lbl = m[String(fl.regime || '')] || 'SPOT FLOW';
    const amt = ok(fl.etf_5d_sum_usd_m) ? ` ${(fl.etf_5d_sum_usd_m>=0?'+':'-')}$${Math.abs(fl.etf_5d_sum_usd_m)>=1000?(Math.abs(fl.etf_5d_sum_usd_m)/1000).toFixed(1)+'B':Math.abs(fl.etf_5d_sum_usd_m).toFixed(0)+'M'}` : '';
    return lbl + amt;
  }
  if (id === 'stablecoin_depeg') return `${fl.symbol || 'STABLE'} DEPEG ${ok(fl.depeg_bps) ? fl.depeg_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'chain_congestion') return 'CHAIN CONGESTED';
  if (id === 'crypto_macro_event') return (fl.events || []).map(e => `${e.kind} ${String(e.date).slice(5)}`).join(' · ') || 'MACRO';
  if (id === 'deribit_expiry') return (fl.events || []).map(e => e.kind.replace('DERIBIT_','DERIBIT ')).join(' · ') || 'DERIBIT EXP';
  return words(id).toUpperCase();
}

function cryptoContextPills(flags) {
  if (!Array.isArray(flags) || !flags.length) return '';
  return `<div class="ctx-strip">${flags.map(fl => {
    const cls = fl.severity === 'warning' ? 'warning' : 'info';
    return `<span class="ctx-pill ${cls}" title="${esc(fl.text || '')}">${cls === 'warning' ? '▲ ' : '● '}${esc(cryptoFlagLabel(fl))}</span>`;
  }).join('')}</div>`;
}

function cryptoFanSvg(r) {
  const t = r.trade || null;
  const levels = [];
  if (t && ok(t.stop_px)) levels.push({val: t.stop_px, label: 'STOP', color: 'var(--warn)', dash: '4,3'});
  if (t && ok(t.target_px)) levels.push({val: t.target_px, label: 'TGT', color: 'var(--good)', dash: '4,3'});
  const zone = t && ok(t.liq_px) && t.liq_px > 0
    ? {val: t.liq_px, side: t.side, color: 'var(--crimson)', label: 'Liquidation zone', tag: 'LIQ'} : null;
  return fanChart({tape: r.tape, fan: r.fan, price: r.price, nowLabel: 'NOW',
    lineColor: 'var(--long)', events: (r.macro_events || []).map(ev => ({date: ev.date, label: ev.kind, color: 'var(--amber)'})),
    levels, zone, aria: String(r.coin || '') + ' price history and GARCH probability cone'});
}

function oddsOut(o) {
  if (o.loading) return '<p class="muted" role="status">Fitting four years of daily prices and running 20,000 paths…</p>';
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Choose a coin, or enter a trade, and press Show odds.</p>';
  const ev = r.evidence, badge = ev.label==='checked' ? 'good' : ev.label==='descriptive' ? 'warn' : 'liq';
  const bands = [['50','1 in 2'],['80','4 in 5'],['95','19 in 20']].map(([k,l]) => { const b = r.range.bands[k]; return `<tr class="row"><td>${l}</td><td class="n">${px(b[0])}</td><td class="n">${px(b[1])}</td><td class="n muted">${spct(b[0]/r.price-1,0)} / ${spct(b[1]/r.price-1,0)}</td></tr>`; }).join('');
  const lev = r.leverage.map(tb => `<h3 style="margin:6px 0;font-size:13px">Liquidation chance, ${esc(tb.side)}</h3><div class="scroll"><table><thead><tr><th>Leverage</th><th class="n">Liquidated after a move of</th><th class="n">Chance</th></tr></thead><tbody>${tb.rows.map(q => `<tr class="row"><td>${num(q.leverage,0)}x</td><td class="n">${ok(q.liq_dist)?pct(q.liq_dist,1):'never'}</td><td class="n ${q.p_liq>tb.limit?'liq':'good'}">${pct(q.p_liq,1)}</td></tr>`).join('')}</tbody></table></div><p class="muted">Highest leverage under 1 in 20: <b>${ok(tb.max_safe_leverage)?num(tb.max_safe_leverage,1)+'x':'none'}</b></p>`).join('');
  const t = r.trade;
  const trade = !t ? '<p class="muted">Enter a side and a stop to see your trade’s odds.</p>' : `<div class="scroll"><table><tbody>
    <tr class="row"><td>Stop touched</td><td class="n ${t.p_stop_touched>=0.4?'liq':''}">${pct(t.p_stop_touched,0)}</td></tr>
    <tr class="row"><td>Liquidated${t.liq_before_stop?' <span class="liq">before the stop</span>':''}</td><td class="n ${t.p_liq>0.05?'liq':''}">${pct(t.p_liq,1)}</td></tr>
    ${ok(t.target_px)?`<tr class="row"><td>Target first</td><td class="n">${pct(t.p_win_first,0)}</td></tr><tr class="row"><td>Stop first</td><td class="n">${pct(t.p_loss_first,0)}</td></tr><tr class="row"><td>Neither in time</td><td class="n">${pct(t.p_neither,0)}</td></tr><tr class="row"><td>Fair share with no edge</td><td class="n muted">${pct(t.fair_win_rate,0)}</td></tr>`:''}
    <tr class="row"><td>Fees and funding</td><td class="n">${pct(t.cost_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Average result, no edge</td><td class="n liq">${pct(t.ev_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Worst 1 in 20</td><td class="n">${pct(t.worst_5pct_on_margin,0)} of margin</td></tr></tbody></table></div>`;
  const levSlider = t ? `<div class="slider-row">
    <span class="muted">What-if leverage:</span>
    <input type="range" id="odds-lev-slider" min="1" max="20" step="1" value="${esc(Math.round(t.leverage || 1))}"/>
    <b class="mono" id="odds-lev-val">${num(t.leverage || 1, 0)}x</b>
    <span class="muted" style="font-size:11px">(liq ${ok(t.liq_px) ? px(t.liq_px) : 'none'})</span>
  </div>` : '';
  const rel = ev.reliability.length ? `<details><summary>When it said X, how often it happened (2020 to 2026)</summary><div class="scroll"><table><thead><tr><th>Said</th><th class="n">Happened</th></tr></thead><tbody>${ev.reliability.map(q => `<tr class="row"><td>${esc(q.said)}</td><td class="n">${pct(q.happened,0)}</td></tr>`).join('')}</tbody></table></div></details>` : '';
  return `<div class="grid">
    <div class="c12 box"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· next ${r.horizon_days} day${r.horizon_days===1?'':'s'}</span> <span class="${badge}">${esc(ev.label)}</span></h2>
      ${cryptoContextPills(r.context_flags)}
      ${cryptoFanSvg(r)}
      ${levSlider}
      <details open style="margin-top:8px"><summary class="muted" style="cursor:pointer;font-size:12px">What this means (${r.lines.length} notes)</summary>
        <ul style="margin:6px 0 0;padding-left:18px">${r.lines.map(l => `<li class="${l.startsWith('Warning')?'liq':''}" style="margin-bottom:5px">${esc(l)}</li>`).join('')}</ul>
      </details></div>
    <div class="c4 box"><h2>Where the price ends</h2><div class="scroll"><table><thead><tr><th>Range</th><th class="n">Low</th><th class="n">High</th><th class="n">Move</th></tr></thead><tbody>${bands}</tbody></table></div>
      <p class="muted" style="margin-top:6px">Chance of finishing higher: ${pct(r.range.p_up,0)}. A typical day now moves ${pct(r.regime.vol_daily,1)}; usually ${pct(r.regime.vol_daily_usual,1)}.</p></div>
    <div class="c4 box"><h2>Leverage</h2>${lev}</div>
    <div class="c4 box"><h2>Your trade</h2>${trade}</div>
    <div class="c12">${rel}<p class="muted">Paper only. The model and its check: ${esc(ev.result_doc)}.</p></div></div>`;
}
function renderOdds() {
  const o = S.odds, sel = (v, cur) => v===String(cur) ? 'selected' : '';
  $('tab-odds').innerHTML = `<div class="grid"><div class="c12 box"><h2>Odds: how far and how fast, never which way</h2>
    <p class="muted">Chances of how big the move is, from four years of daily prices and today’s volatility. Nothing here forecasts direction. Enter a trade to see its stop, liquidation and target odds.</p>
    <form id="f-odds" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px 12px;align-items:end">
      <label class="f">Coin<select name="coin">${['BTC','ETH','SOL'].map(c => `<option ${sel(c,o.coin)}>${c}</option>`).join('')}</select></label>
      <label class="f">Days<select name="days">${[1,3,7,14,30].map(d => `<option value="${d}" ${sel(String(d),o.days)}>${d}${d===7?' (checked)':''}</option>`).join('')}</select></label>
      <label class="f">Side<select name="side"><option value="" ${sel('',o.side)}>No trade</option><option value="long" ${sel('long',o.side)}>Long</option><option value="short" ${sel('short',o.side)}>Short</option></select></label>
      <label class="f">Leverage<input name="leverage" type="number" step="any" min="1" placeholder="1" value="${esc(o.leverage)}"/></label>
      <label class="f">Stop price<input name="stop_px" type="number" step="any" value="${esc(o.stop_px)}"/></label>
      <label class="f">Target price<input name="target_px" type="number" step="any" value="${esc(o.target_px)}"/></label>
      <button class="btn go" style="min-height:var(--ctrl-h)">Show odds</button>
    </form></div></div><div id="odds-out" style="margin-top:16px">${oddsOut(o)}</div>`;
}
async function runOdds() {
  const o = S.odds, seq = ++o.seq;
  const out = () => { const el = $('odds-out'); if (S.tab==='odds' && el) el.innerHTML = oddsOut(o); };
  o.loading = true; o.error = ''; out();
  const n = v => v===''||v===null||v===undefined ? null : +v;
  try {
    const res = await api('odds', {coin:o.coin, days:+o.days, side:o.side||null, leverage:n(o.leverage), stop_px:o.side?n(o.stop_px):null, target_px:o.side?n(o.target_px):null});
    if (seq !== o.seq) return; o.result = res;
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false; out();
}


/* ── Levels: key highs and lows, liquidation clusters, walls, pullback plan ── */
function placeLadderLabels(items, minY, maxY, gap, maxKeep) {
  if (!items.length) return [];
  let kept = items.slice();
  if (kept.length > maxKeep) kept = kept.sort((a, b) => (b.prio - a.prio) || (a.y - b.y)).slice(0, maxKeep);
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
  const s = String(label || 'level');
  if (s.length <= 28) return s;
  return s.replace(/yesterday's high/g, 'PDH').replace(/yesterday's low/g, 'PDL')
    .replace(/last week's high/g, 'PWH').replace(/last week's low/g, 'PWL')
    .replace(/last month's high/g, 'PMH').replace(/last month's low/g, 'PML');
}
function levelPriority(x) {
  const t = x.tags || [];
  if (t.includes('equal_highs') || t.includes('equal_lows')) return 60;
  if (t.includes('pmh') || t.includes('pml')) return 50;
  if (t.includes('pwh') || t.includes('pwl')) return 40;
  if (t.includes('pdh') || t.includes('pdl')) return 30;
  return 20 + Math.min(9, x.members || 1);
}
function ladderSvg(r) {
  const W = 840, H = 560, top = 28, bot = H - 18, price = r.price;
  const m = r.liq && r.liq.map;
  const bins = m ? (m.bins || []) : [];
  const plan = r.plan && ['waiting','in_zone'].includes(r.plan.state) ? r.plan : null;
  const vals = [price, ...(r.levels || []).map(x => x.price), ...(r.walls || []).map(w => w.px), ...bins.flatMap(b => [b.lo_px, b.hi_px])];
  if (plan) vals.push(plan.limit, plan.stop, plan.target);
  const fin = vals.filter(ok);
  let lo = Math.min(...fin), hi = Math.max(...fin);
  const span = Math.max(hi - lo, (r.atr || price * 0.02) * 2), pad = span * 0.04;
  if (hi - lo < span) { const mid = (hi + lo) / 2; lo = mid - span / 2; hi = mid + span / 2; }
  lo -= pad; hi += pad;
  const Y = v => top + (hi - v) / (hi - lo) * (bot - top);
  const X0 = 68, LX = 540, WX = 555, HX = 570, RX = W - 8, MAX_BAR = 120;
  let g = `<text class="lv-hdr" x="${X0 + 6}" y="14">KEY LEVELS (7D TOUCH ODDS)</text>` +
    `<text class="lv-hdr" x="${WX}" y="14" text-anchor="middle">WALLS</text>` +
    `<text class="lv-hdr" x="${RX}" y="14" text-anchor="end">HL LIQUIDATIONS</text>` +
    `<line x1="${HX}" x2="${HX}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".45"/>`;
  for (let k = 0; k <= 6; k++) {
    const v = lo + (hi - lo) * k / 6;
    g += `<line x1="${X0}" x2="${RX}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)" stroke-opacity=".3"/><text x="${X0 - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${esc(axp(v))}</text>`;
  }
  const maxV = Math.max(1, ...bins.map(b => b.value_usd));
  const barW = b => Math.max(2, b.value_usd / maxV * MAX_BAR);
  bins.forEach(b => {
    const y1 = Y(b.hi_px), y2 = Y(b.lo_px), w = barW(b);
    g += `<rect x="${(RX - w).toFixed(1)}" y="${y1.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(1.5, y2 - y1 - 1).toFixed(1)}" fill="var(--crimson)" fill-opacity="${b.cluster ? 0.78 : 0.28}"><title>${esc(b.side === 'long' ? 'Longs' : 'Shorts')} liquidated: ${esc(big(b.value_usd))} near ${esc(axp(b.px))}${b.cluster ? ' (cluster)' : ''}</title></rect>`;
  });
  const clusterItems = bins.filter(b => b.cluster).map(b => ({b, y: (Y(b.hi_px) + Y(b.lo_px)) / 2, prio: b.value_usd}));
  const CX = RX - MAX_BAR - 8;
  placeLadderLabels(clusterItems, top + 8, bot - 4, 14, 14).forEach(it => {
    const b = it.b, bx = RX - barW(b);
    if (bx - CX > 6 || Math.abs(it.ly - it.y) > 2.5) {
      g += `<line x1="${(CX + 4).toFixed(1)}" y1="${it.ly.toFixed(1)}" x2="${(bx - 2).toFixed(1)}" y2="${it.y.toFixed(1)}" stroke="var(--crimson)" stroke-opacity=".4" stroke-width="0.9"/>`;
    }
    g += `<text x="${CX.toFixed(1)}" y="${(it.ly + 4).toFixed(1)}" text-anchor="end" fill="var(--crimson)">${esc(big(b.value_usd))} ${b.side === 'long' ? 'longs' : 'shorts'}</text>`;
  });
  if (plan) {
    g += `<rect x="${X0}" y="${Math.min(Y(plan.limit), Y(plan.stop)).toFixed(1)}" width="${LX - X0}" height="${Math.abs(Y(plan.limit) - Y(plan.stop)).toFixed(1)}" fill="var(--risk)" fill-opacity=".55"/>`;
    [[plan.limit, 'var(--amber)'], [plan.stop, 'var(--strong)'], [plan.target, 'var(--good)']].forEach(([v, c]) => {
      g += `<line x1="${X0}" x2="${LX}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="${c}" stroke-dasharray="5,4" stroke-width="1.5"/>`;
    });
  }
  (r.levels || []).forEach(x => {
    const y = Y(x.price), eq = x.tags.includes('equal_highs') || x.tags.includes('equal_lows');
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--muted)" stroke-width="${eq ? 2.2 : 1.1}"${x.draw ? '' : ' stroke-dasharray="2,3"'}><title>${esc(x.label)} ${esc(axp(x.price))}${ok(x.p_touch) ? ' · ' + pct(x.p_touch, 0) + ' this week' : ''}</title></line>`;
  });
  (r.walls || []).forEach(w => {
    const y = Y(w.px), col = w.side === 'bid' ? 'var(--good)' : 'var(--warn)', spoof = w.classification === 'concentrated_spoofable';
    g += `<rect x="${WX - 4}" y="${(y - 4).toFixed(1)}" width="8" height="8" fill="${spoof ? 'none' : col}" stroke="${col}" stroke-width="${spoof ? 1.8 : 0.8}"><title>Book ${w.side === 'bid' ? 'bid' : 'ask'} wall ${esc(big(w.usd))} at ${esc(axp(w.px))} (${esc(words(w.classification))})</title></rect>`;
  });
  g += `<line x1="${X0}" x2="${RX}" y1="${Y(price).toFixed(1)}" y2="${Y(price).toFixed(1)}" stroke="var(--strong)" stroke-width="2"/>`;
  const levelItems = (r.levels || []).map(x => ({x, rawY: Y(x.price), pref: x.above ? -4 : 11, y: Y(x.price) + (x.above ? -4 : 11), prio: levelPriority(x)}));
  placeLadderLabels(levelItems, top + 10, bot - 4, 14, 24).forEach(it => {
    const x = it.x;
    if (Math.abs(it.ly - (it.rawY + it.pref)) > 2.5) g += `<line x1="${X0}" y1="${it.rawY.toFixed(1)}" x2="${X0 + 6}" y2="${(it.ly - 3).toFixed(1)}" stroke="var(--muted)" stroke-opacity=".65" stroke-width="0.9"/>`;
    g += `<text x="${X0 + 8}" y="${it.ly.toFixed(1)}">${esc(shortLevelTag(x.label))} ${esc(axp(x.price))}${ok(x.p_touch) ? ' · ' + pct(x.p_touch, 0) : ''}<title>${esc(x.label)} ${esc(axp(x.price))}${ok(x.p_touch) ? ' · ' + pct(x.p_touch, 0) + ' this week' : ''}</title></text>`;
  });
  const rightItems = [{rawY: Y(price), y: Y(price) - 5, prio: 100, text: `NOW ${axp(price)}`, color: 'var(--strong)', cls: 'lv-now'}];
  if (plan) {
    rightItems.push(
      {rawY: Y(plan.limit), y: Y(plan.limit) - 4, prio: 60, text: `plan entry ${axp(plan.limit)}`, color: 'var(--amber)', cls: ''},
      {rawY: Y(plan.stop), y: Y(plan.stop) - 4, prio: 55, text: `plan stop ${axp(plan.stop)}`, color: 'var(--strong)', cls: ''},
      {rawY: Y(plan.target), y: Y(plan.target) - 4, prio: 50, text: `plan target ${axp(plan.target)}`, color: 'var(--good)', cls: ''}
    );
  }
  placeLadderLabels(rightItems, top + 10, bot - 4, 14, 4).forEach(it => {
    if (Math.abs(it.ly - (it.rawY - 4)) > 3.5) g += `<line x1="${LX}" y1="${it.rawY.toFixed(1)}" x2="${LX - 4}" y2="${(it.ly - 3).toFixed(1)}" stroke="${it.color}" stroke-opacity=".7" stroke-width="1"/>`;
    g += `<text${it.cls ? ` class="${it.cls}"` : ''} x="${LX - 6}" y="${it.ly.toFixed(1)}" text-anchor="end" fill="${it.color}">${esc(it.text)}</text>`;
  });
  return `<svg class="ladder" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(r.coin)} price ladder: key levels, Hyperliquid liquidations, book walls and the pullback plan">${g}</svg>
    <div class="legend"><span><i style="background:var(--muted)"></i>key high or low (thick: equal highs/lows; dotted: very close)</span><span><i style="background:var(--crimson)"></i>others' HL liquidations (solid: cluster)</span><span><i style="background:var(--good)"></i>bid wall (hollow: 1–3 orders, easy to pull)</span><span><i style="background:var(--warn)"></i>ask wall</span><span><i style="background:var(--amber)"></i>pullback plan</span></div>`;
}
function liqStatus(r) {
  const l = r.liq || {}, st = S.levels.status || l;
  if (st.status === 'reading') {
    const [d, t] = st.progress || [0, 0];
    return `<p class="muted scanning" role="status">Reading Hyperliquid accounts for the liquidation map: ${d} of ${t || '…'} (about four minutes, at most once every 30).${l.map ? ' The map below is from the previous read.' : ''}</p>${t ? `<div class="lv-prog"><i style="width:${(d / t * 100).toFixed(0)}%"></i></div>` : ''}`;
  }
  if (st.status === 'failed' || l.status === 'failed') return `<p class="liq">The liquidation map could not be read: ${esc(st.error || l.error || 'unknown error')}. <button class="btn" data-lvmap="1">Try again</button></p>`;
  if (l.map) {
    const m = l.map, wi = m.within_usd || {};
    const sideSplit = (ok(wi.long) || ok(wi.short)) ? ` Within 6 ATR: <b>${esc(big(wi.long || 0))}</b> longs below · <b>${esc(big(wi.short || 0))}</b> shorts above.` : '';
    return `<p class="muted">Liquidation map from ${l.accounts_read} of ${l.accounts} sampled Hyperliquid accounts${ok(l.age_sec) ? ', ' + Math.round(l.age_sec / 60) + ' min old' : ''}; they hold ${pct(m.coverage, 0)} of ${esc(r.coin)}'s Hyperliquid open interest.${sideSplit} A cluster is at least ${big(m.cluster_floor_usd)} in one 0.25-ATR slice. Binance and Bybit positions are not visible. <button class="btn" data-lvmap="1">Re-read</button></p>`;
  }
  return '';
}
function planCard(r) {
  const p = r.plan, lean = r.lean || {};
  if (!lean.side) return `<p class="muted">No lean: the 28-day return and the 100-day average disagree, so there is no pullback plan.</p>`;
  if (!p) return `<p class="muted">Lean ${esc(lean.side)}, but no fresh leg of at least 3 ATR in the last 10 days.</p>`;
  const rows = [
    ['Lean', `<span class="lean-${esc(p.side)}">${esc(p.side)}</span> · 28-day ${spct(lean.ret28, 1)}`],
    ['Leg', `${axp(p.origin)} → ${axp(p.extreme)} (${num(p.height_atr, 1)} ATR)`],
    ['State', words(p.state)], ['Entry (leg midpoint)', axp(p.limit)],
    ['Stop', `${axp(p.stop)} (${pct(p.stop_frac, 1)} away)`], ['Target (leg extreme)', `${axp(p.target)} (${num(p.r_multiple, 1)}R)`]];
  if (ok(p.p_target_first)) {
    const oddsLbl = p.state === 'waiting' ? "Target first / stop first (today's vol)" : 'Target first / stop first';
    rows.push([oddsLbl, `${pct(p.p_target_first, 0)} / ${pct(p.p_stop_first, 0)} <span class="muted">(break-even ${pct(p.fair_win_rate, 0)})</span>`]);
  }
  rows.push([`Size at ${num(p.risk_pct, 2)}% risk`, `${big(p.notional_usd)} (${num(p.account_leverage, 2)}x bankroll)`]);
  rows.push(['Leverage keeping liquidation 3 stops away', ok(p.max_safe_leverage) ? `up to ${num(p.max_safe_leverage, 1)}x${p.sizable ? '' : ' <span class="liq">(too little for this size)</span>'}` : '<span class="liq">none</span>']);
  const stopArg = ok(p.stop_frac) && p.stop_frac * 100 <= 20 ? `|${(p.stop_frac * 100).toFixed(1)}` : '';
  const acts = [];
  if (['waiting','in_zone'].includes(p.state)) {
    acts.push(`<button class="btn go" data-sim="${esc(r.coin)}|${esc(p.side)}${stopArg}">Test in Trade Lab</button>`);
    if (['BTC','ETH','SOL'].includes(r.coin)) acts.push(`<button class="btn" data-lvodds="${esc(r.coin)}|${esc(p.side)}|${p.stop}|${p.target}">Odds for this plan</button>`);
  }
  return `<div style="margin-bottom:8px">${tier(p.tier)}</div><dl>${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${b}</dd>`).join('')}</dl><p class="muted" style="margin-top:8px">${esc(p.tier_text)}</p>
    ${acts.length ? `<div class="lv-acts" style="margin-top:8px">${acts.join('')}</div>` : ''}`;
}
function positioningCard(r) {
  const pos = r.positioning, st = (S.levels.status || r.liq || {}).status;
  if (!pos) {
    if (st === 'reading') return '<p class="muted scanning">Waiting for the Hyperliquid account sweep to populate cohorts, underwater entries and HLP inventory…</p>';
    return '<p class="muted">Hyperliquid positioning appears once the 1,200-account map finishes reading.</p>';
  }
  const c = pos.cohorts || {}, w = c.whale || {}, a = c.active || {}, hlp = pos.hlp;
  const divMap = {
    whales_long_active_short: ['Whales long · Active short', 'ok'],
    whales_short_active_long: ['Whales short · Active long', 'warn'],
    aligned_long: ['Whales + Active aligned long', 'ok'],
    aligned_short: ['Whales + Active aligned short', 'warn'],
    balanced: ['Cohorts balanced', ''],
  };
  const [divTxt, divCls] = divMap[pos.divergence] || ['Cohorts balanced', ''];
  const levStr = row => (ok(row.avg_leverage_long) && ok(row.avg_leverage_short))
    ? `${num(row.avg_leverage_long, 1)}x / ${num(row.avg_leverage_short, 1)}x`
    : ok(row.avg_leverage_long || row.avg_leverage_short) ? `${num(row.avg_leverage_long || row.avg_leverage_short, 1)}x` : na;
  const netCell = net => `<span class="${net >= 0 ? 'lean-long' : 'lean-short'}">${net >= 0 ? 'L' : 'S'} ${esc(big(Math.abs(net)))}</span>`;
  const rows = [];
  for (const [lbl, row] of [['Whales (top 300 eq)', w], ['Active (top 900 vol)', a]]) {
    if (!ok(row.gross_usd) || row.gross_usd <= 0) continue;
    const uw = (row.long_underwater_usd || 0) + (row.short_underwater_usd || 0);
    rows.push(`<tr><td>${esc(lbl)}</td><td class="n">${esc(big(row.long_usd))}</td><td class="n">${esc(big(row.short_usd))}</td><td class="n">${netCell(row.net_usd || 0)}</td><td class="n">${esc(levStr(row))}</td><td class="n">${esc(big(uw))}</td></tr>`);
  }
  if (hlp && ((hlp.long_usd || 0) > 0 || (hlp.short_usd || 0) > 0 || hlp.vaults_read > 0)) {
    const oiNote = ok(hlp.oi_share) ? ` (${pct(hlp.oi_share, 1)} OI)` : '';
    const pnlTxt = ok(hlp.unrealized_pnl) ? susd(hlp.unrealized_pnl, 0) : '—';
    rows.push(`<tr><td>HLP protocol vault${esc(oiNote)}</td><td class="n">${esc(big(hlp.long_usd || 0))}</td><td class="n">${esc(big(hlp.short_usd || 0))}</td><td class="n">${netCell(hlp.net_usd || 0)}</td><td class="n muted">vault</td><td class="n">${esc(pnlTxt)}</td></tr>`);
  }
  const tbl = rows.length
    ? `<table><thead><tr><th>Cohort</th><th class="n">Longs</th><th class="n">Shorts</th><th class="n">Net</th><th class="n">Avg lev (L/S)</th><th class="n">Underwater / uPnL</th></tr></thead><tbody>${rows.join('')}</tbody></table>`
    : '<p class="muted">No sampled positions in this coin.</p>';
  const pzs = pos.pain_zones || [];
  const painHtml = pzs.length
    ? `<p class="muted" style="margin:10px 0 4px"><b>Trapped underwater entries</b> (breakeven supply above / cover below):</p><ul class="lv-lines" style="margin:0;padding-left:18px">${pzs.map(z =>
        `<li><b>${esc(big(z.value_usd))}</b> of underwater ${z.side === 'long' ? 'longs' : 'shorts'} entered near <b>${esc(axp(z.px))}</b> (${spct(z.dist_frac, 1)}${ok(z.p_touch) ? `, ${pct(z.p_touch, 0)} 7d touch` : ''})</li>`
      ).join('')}</ul>`
    : '<p class="muted" style="margin-top:8px">No concentrated trapped-entry cluster within 6 ATR.</p>';
  return `<div class="lv-pills"><span class="lv-pill ${divCls}">${esc(divTxt)}</span><span class="lv-pill">unchecked positioning context</span></div>${tbl}${painHtml}`;
}
function sweepsCard(r) {
  const sws = r.sweeps || [];
  const badge = '<div class="lv-pills"><span class="tier NONE">UNTESTED</span><span class="lv-pill">tight-stop intraday · 0.5% risk cap · paper only</span></div>';
  if (!sws.length) {
    return `${badge}<p class="muted">No fresh 15m or 1h sweep &amp; reclaim setup on ${esc(r.coin)} right now. Triggers only after a closed bar wicks through an unswept daily level or Hyperliquid liquidation cluster and closes back inside within 1–3 bars.</p>`;
  }
  const items = sws.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    const confs = (item.confirmations || []).map(c => `<span class="lv-pill ok">${esc(c)}</span>`).join('');
    const cauts = (item.cautions || []).map(c => `<span class="lv-pill warn">${esc(c)}</span>`).join('');
    const levTxt = ok(item.max_safe_leverage) ? `up to ${num(item.max_safe_leverage, 1)}x` : '<span class="liq">none</span>';
    const oddsBtn = ['BTC','ETH','SOL'].includes(sym) ? `<button class="btn" data-lvodds="${esc(sym)}|${esc(sd)}|${item.stop}|${item.target}">Odds</button>` : '';
    return `<div class="lv-sw">
      <div class="lv-head"><span><b class="lean-${esc(sd)}">${esc(sd.toUpperCase())}</b> <span class="tag">${esc(item.interval)}</span> swept <b>${esc(item.level_label)}</b> ${esc(axp(item.level_px))} (wick ${esc(axp(item.sweep_extreme))})</span>
        <div class="lv-acts"><button class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Test in Trade Lab</button>${oddsBtn}</div></div>
      <dl>
        <dt>Entry now / re-test limit</dt><dd>${esc(axp(item.entry))} / ${esc(axp(item.retest_entry))}</dd>
        <dt>Tight stop (beyond sweep wick)</dt><dd>${esc(axp(item.stop))} (${pct(item.stop_frac, 2)} away${ok(item.p_stop_4h) ? ` · 4h/24h wick hit ${pct(item.p_stop_4h, 0)}/${pct(item.p_stop_24h, 0)}` : ''})</dd>
        <dt>Target (${esc(item.target_basis)})</dt><dd>${esc(axp(item.target))} (${num(item.r_multiple, 1)}R · break-even ${pct(item.fair_win_rate, 0)})</dd>
        <dt>Size at ${num(item.risk_pct, 2)}% risk · safe lev (3 stops)</dt><dd>${esc(big(item.notional_usd))} · ${levTxt}</dd>
      </dl>
      ${(confs || cauts) ? `<div class="lv-pills">${confs}${cauts}</div>` : ''}
    </div>`;
  }).join('');
  return `${badge}${items}`;
}
function sweepsRadar(o) {
  const sw = o.sweeps || {};
  if (sw.loading) return '<div class="lv-radar muted scanning" role="status">Scanning BTC, ETH, SOL, HYPE 15m/1h bars for fresh sweeps &amp; reclaims…</div>';
  if (sw.error) return `<div class="lv-radar liq">${esc(sw.error)}</div>`;
  if (!sw.result) return '';
  const list = sw.result.setups || [];
  if (!list.length) return `<div class="lv-radar muted">Scanned ${esc((sw.result.coins_scanned || []).join(', '))}: no fresh 15m/1h sweep &amp; reclaim setups right now.</div>`;
  return `<div class="lv-radar"><b style="color:var(--strong)">Live 15m/1h sweeps across majors</b> <span class="muted">(UNTESTED · 0.5% cap)</span><div class="lv-pills" style="margin-top:6px">${list.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    return `<button type="button" class="btn" data-lvcoin="${esc(sym)}"><span class="lean-${esc(sd)}">${esc(sym)} ${esc(sd)}</span> ${esc(item.interval)} · stop ${pct(item.stop_frac, 1)} · ${ok(item.max_safe_leverage) ? num(item.max_safe_leverage, 1) + 'x safe' : 'low lev'}</button><button type="button" class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Trade Lab</button>`;
  }).join('')}</div></div>`;
}
function microFlowStrip(r) {
  const mf = r.micro_flow;
  if (!mf) return '';
  const bits = [];
  if (ok(mf.funding_apr)) bits.push(`HL funding ${spct(mf.funding_apr, 0)}/yr`);
  if (ok(mf.venue_spread_apr)) bits.push(`vs CEX ${spct(mf.venue_spread_apr, 0)}`);
  if (ok(mf.basis_bps)) bits.push(`basis ${mf.basis_bps >= 0 ? '+' : ''}${num(mf.basis_bps, 1)} bps`);
  const flags = mf.flags || [];
  if (!flags.length) return bits.length ? `<div class="lv-pills"><span class="lv-pill ok">Intraday flow calm</span><span class="lv-pill">${esc(bits.join(' · '))}</span></div>` : '';
  return `<div class="lv-pills">${flags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : ''}">${esc(f.text)}</span>`).join('')}${bits.length ? `<span class="lv-pill">${esc(bits.join(' · '))}</span>` : ''}</div>`;
}
function gexCard(r) {
  const g = r.gex;
  if (!g) return `<p class="muted">Deribit option gamma walls cover BTC, ETH and SOL when the live chain is available.</p>`;
  const regMap = {
    pinning: ['Positive GEX · Pinning bias', 'ok'],
    accelerating: ['Negative GEX · Accelerating bias', 'warn'],
    neutral: ['Balanced dealer gamma', ''],
  };
  const [rTxt, rCls] = regMap[g.regime] || ['Balanced dealer gamma', ''];
  const exp = g.next_expiry || {};
  const rows = [
    ['Est. net GEX / 1% move', `<span class="${(g.net_gex_1pct_usd || 0) >= 0 ? 'lean-long' : 'lean-short'}">${(g.net_gex_1pct_usd || 0) >= 0 ? '+' : '-'}${esc(big(Math.abs(g.net_gex_1pct_usd || 0)))}</span> <span class="muted">(gross ${esc(big(g.gross_gex_1pct_usd || 0))})</span>`],
    ['Call wall (upside gamma)', g.call_wall ? `${esc(axp(g.call_wall.px))} (${spct(g.call_wall.dist_frac, 1)} · ${esc(big(g.call_wall.call_gex_1pct_usd))}/1%)` : na],
    ['Put wall (downside gamma)', g.put_wall ? `${esc(axp(g.put_wall.px))} (${spct(g.put_wall.dist_frac, 1)} · ${esc(big(g.put_wall.put_gex_1pct_usd))}/1%)` : na],
    ['Est. gamma flip', ok(g.gamma_flip) ? `${esc(axp(g.gamma_flip))} (${spct(g.gamma_flip / g.spot_px - 1, 1)})` : 'none in ±25%'],
    ['Next major expiry', exp.expiration_iso ? `${esc(exp.expiration_iso)} (${num(exp.hours_to_expiry, 0)}h · ${pct(exp.expiry_oi_share, 0)} OI)` : na],
    ['Expiry pin / max pain', `${ok(exp.top_pin_strike) ? esc(axp(exp.top_pin_strike)) : na} / ${ok(exp.max_pain_px) ? esc(axp(exp.max_pain_px)) : na}`],
  ];
  const stRows = (g.top_strikes || []).map(x => {
    const net = x.net_gex_1pct_usd || 0;
    return `<tr><td class="n">${esc(axp(x.px))}</td><td class="n muted">${spct(x.dist_frac, 1)}</td><td class="n">${esc(big(x.gross_gex_1pct_usd))}</td><td class="n ${net >= 0 ? 'lean-long' : 'lean-short'}">${net >= 0 ? '+' : '-'}${esc(big(Math.abs(net)))}</td></tr>`;
  }).join('');
  return `<div class="lv-pills"><span class="lv-pill ${rCls}">${esc(rTxt)}</span>${exp.pin_window ? '<span class="lv-pill warn">Expiry pin window (&le; 72h)</span>' : ''}<span class="lv-pill">estimated dealer sign</span></div>
    <dl>${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${b}</dd>`).join('')}</dl>
    ${stRows ? `<table style="margin-top:8px"><thead><tr><th class="n">Strike</th><th class="n">Move</th><th class="n">Gross /1%</th><th class="n">Est Net /1%</th></tr></thead><tbody>${stRows}</tbody></table>` : ''}
    <p class="muted" style="margin-top:6px">${esc(g.assumption_note || '')}</p>`;
}
function intradayOddsCard(r) {
  const io = r.intraday_odds;
  if (!io) return '<p class="muted">Short-horizon 4h–48h session-volatility odds need at least 7 days of 1h candles.</p>';
  const sessPills = (io.sessions || []).map(x => `<span class="lv-pill ${x.active ? 'ok' : ''}">${esc(x.session.split(' ')[0])} ${num(x.mult, 2)}x</span>`).join('');
  const hRows = (io.horizons || []).map(h => `<tr><td><b>${h.hours}h</b></td><td class="n muted">${num(h.session_mult, 2)}x</td><td class="n">${spct(h.band_50[0], 1)}..${spct(h.band_50[1], 1)}</td><td class="n">${spct(h.band_80[0], 1)}..${spct(h.band_80[1], 1)}</td><td class="n">${pct(h.stop_20pct_dn, 1)} / ${pct(h.stop_20pct_up, 1)}</td></tr>`).join('');
  const lRows = (io.leverage_table || []).map(row => {
    const lg = row.long, sh = row.short;
    return `<tr><td><b>${row.leverage}x</b></td><td class="n">${lg ? pct(lg.p_24h, 0) + ' / ' + pct(lg.p_48h, 0) : na}</td><td class="n">${sh ? pct(sh.p_24h, 0) + ' / ' + pct(sh.p_48h, 0) : na}</td></tr>`;
  }).join('');
  return `<div class="lv-pills"><span class="lv-pill warn">UNCHECKED</span><span class="lv-pill ok">${esc(io.current_session)}${io.is_weekend_now ? ' · weekend' : ''}</span><span class="lv-pill">next 4h ${num(io.next_4h_mult, 2)}x · vol ${num(io.vol_regime_ratio, 2)}x</span></div>
    <div class="lv-pills">${sessPills}</div>
    <table><thead><tr><th>Horizon</th><th class="n">Session</th><th class="n">50% range</th><th class="n">80% range</th><th class="n">20%-hit stop (dn/up)</th></tr></thead><tbody>${hRows}</tbody></table>
    ${lRows ? `<table style="margin-top:8px"><thead><tr><th>Leverage</th><th class="n">Long liq (24h / 48h)</th><th class="n">Short liq (24h / 48h)</th></tr></thead><tbody>${lRows}</tbody></table>` : ''}
    <p class="muted" style="margin-top:6px">${esc((io.evidence || {}).text || '')}</p>`;
}
function levelsOut(o) {
  if (o.loading && !o.result) return '<p class="muted" role="status">Placing levels, reading the book and the model…</p>';
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Pick a coin.</p>';
  const ev = r.evidence || {}, fwd = r.forward, h2 = ev.h2 || {};
  const headActs = `<div class="lv-acts"><button class="btn go" data-sim="${esc(r.coin)}">Open in Trade Lab</button>${['BTC','ETH','SOL'].includes(r.coin) ? `<button class="btn" data-odds="${esc(r.coin)}">Odds</button>` : ''}</div>`;
  return `<div class="grid">
    <div class="c12 box"><div class="lv-head"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· ATR ${axp(r.atr)} (${pct(r.atr_frac, 1)}) · touch chances: ${esc((r.odds || {}).label || 'unavailable')}</span></h2>${headActs}</div>${microFlowStrip(r)}${liqStatus(r)}</div>
    <div class="c8 box"><h2>Price ladder</h2>${ladderSvg(r)}</div>
    <div class="c4 box"><h2>What it says</h2><ul class="lv-lines" style="margin:0;padding-left:18px">${(r.lines || []).map(l => `<li>${esc(l)}</li>`).join('')}</ul></div>
    <div class="c6 box"><h2>Hyperliquid positioning &amp; pain</h2>${positioningCard(r)}</div>
    <div class="c6 box"><h2>Intraday sweeps (tight-stop leverage)</h2>${sweepsCard(r)}</div>
    <div class="c6 box"><h2>Short-horizon session Odds (4h–48h)</h2>${intradayOddsCard(r)}</div>
    <div class="c6 box"><h2>Deribit GEX &amp; expiry pin</h2>${gexCard(r)}</div>
    <div class="c6 box"><h2>Daily pullback plan (paper)</h2>${planCard(r)}</div>
    <div class="c6 box"><h2>What was tested</h2>
      <dl><dt>Key highs and lows draw price?</dt><dd>${esc(words(ev.h1 || ''))}</dd><dt>Touched levels turn price back?</dt><dd>${esc(words(ev.h1b || ''))}</dd>
      <dt>Long pullback rule</dt><dd>${tier(h2.long)}</dd><dt>Short pullback rule</dt><dd>${tier(h2.short)}</dd>
      <dt>Intraday sweep &amp; reclaim</dt><dd><span class="tier NONE">UNTESTED</span></dd>
      <dt>4h–48h session Odds &amp; Deribit GEX</dt><dd><span class="tier NONE">UNCHECKED</span></dd>
      <dt>Liquidation clusters as magnets</dt><dd>unread until 2027-06-01</dd></dl>
      <p class="muted" style="margin-top:8px">${esc(ev.h1_text || '')} ${esc(ev.h1b_text || '')}</p>
      <p class="muted">Results: ${esc(ev.result_doc || '')}. Forward study: ${esc(ev.forward_doc || '')}${fwd ? ` (${fwd.snapshots} snapshots on ${fwd.weeks} weeks so far; counts only)` : ''}.</p></div>
  </div>`;
}
function renderLevels() {
  const o = S.levels, chips = ['BTC', 'ETH', 'SOL', 'HYPE'];
  $('tab-levels').innerHTML = `<div class="grid"><div class="c12 box"><h2>Levels: key highs and lows, liquidations, positioning and sweeps</h2>
    <p class="muted">The daily chart's key highs and lows, where Hyperliquid accounts get liquidated and where underwater entries sit, HLP vault inventory, book walls, and intraday 15m/1h sweep &amp; reclaim setups. Touch chances are volatility only (BTC, ETH, SOL). Direction is never forecast.</p>
    <form id="f-levels" class="lv-chips">${chips.map(c => `<button type="button" class="btn${o.coin === c ? ' on' : ''}" data-lvcoin="${c}">${c}</button>`).join('')}
      <input name="coin" placeholder="any Hyperliquid coin" value="${chips.includes(o.coin) ? '' : esc(o.coin)}" style="max-width:180px"/><button class="btn go">Show</button>
      <button type="button" class="btn" data-lvsweeps="1" style="margin-left:auto">Scan majors for sweeps</button></form>
    <div id="levels-radar">${sweepsRadar(o)}</div>
  </div></div><div id="levels-out" style="margin-top:16px">${levelsOut(o)}</div>`;
}
function paintLevels() {
  const el = $('levels-out'); if (S.tab === 'levels' && el) el.innerHTML = levelsOut(S.levels);
  const rad = $('levels-radar'); if (S.tab === 'levels' && rad) rad.innerHTML = sweepsRadar(S.levels);
}
async function runSweeps() {
  const sw = S.levels.sweeps;
  sw.loading = true; sw.error = ''; paintLevels();
  try { sw.result = await api('sweeps'); }
  catch (err) { sw.result = null; sw.error = err.message; }
  sw.loading = false; paintLevels();
}
async function pollLevels() {
  clearTimeout(S.levels.poll);
  if (S.tab !== 'levels') return;
  try { S.levels.status = await api('levels-status'); } catch { S.levels.status = null; }
  const st = S.levels.status, res = S.levels.result;
  if (st && st.status === 'reading') { paintLevels(); S.levels.poll = setTimeout(pollLevels, 3000); return; }
  S.levels.status = null;
  if (st && st.status === 'ready' && !(res && res.liq && res.liq.status === 'ready')) { runLevels(); return; }
  if (st && st.status === 'failed') { if (res && res.liq) res.liq = {...res.liq, status:'failed', error:st.error}; }
  paintLevels();
}
async function runLevels() {
  const o = S.levels, seq = ++o.seq;
  o.loading = true; o.error = ''; paintLevels();
  let syncHeader = false;
  try {
    const res = await api('levels/' + encodeURIComponent(o.coin));
    if (seq !== o.seq) return;
    o.result = res;
    if (res && res.coin && res.coin !== o.coin) { o.coin = res.coin; syncHeader = true; }
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false;
  if (syncHeader && S.tab === 'levels') renderLevels(); else paintLevels();
  if (o.result && o.result.liq && o.result.liq.status === 'reading') pollLevels();
}
const RENDER = {desk:renderDesk, trade:renderTrade, signals:renderSignals, carry:renderCarry, book:renderBook, lab:renderLab, odds:renderOdds, levels:renderLevels};
function show(tab) {
  S.tab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id==='tab-'+tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab===tab));
  try { localStorage.setItem('crypto-desk-tab', tab); } catch {}
  paint();
  if (tab === 'odds') requestAnimationFrame(fitFans);
  if (tab === 'levels' && !S.levels.result && !S.levels.loading) runLevels();
}
function paint(force) {
  if (!S.data) return; head(S.data);
  const pane = $('tab-'+S.tab);
  /* Do not redraw under someone who is typing or choosing */
  if (!force && pane.contains(document.activeElement) && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (S.tab==='odds') { renderOdds(); return; }     /* needs no market scan */
  if (S.tab==='levels') { renderLevels(); return; }
  const s = S.data.snapshot; if (!s) return;
  RENDER[S.tab](s);
}
let timer = null;
async function load(force) {
  clearTimeout(timer); const seq = ++S.seq;
  try { const d = await api('overview'); if (seq!==S.seq) return; S.data = d; paint(force); }
  catch (e) { $('notices').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; }
  const busy = S.data && S.data.refreshing;
  timer = setTimeout(load, busy ? 2500 : document.hidden ? 60000 : 15000);
}
async function scan() { $('b-scan').disabled = true; showHudToast('Scanning crypto market…', 'info'); try { await api('refresh', {}); } catch (e) { $('notices').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; } load(); }

/* ── Ticket ───────────────────────────────────────────────────────────── */
function openDlg(html) { const d = $('dlg'); d.innerHTML = `<div class="dlg">${html}</div>`; if (!d.open) d.showModal(); }
const dlgHead = t => `<header><h2 id="dlg-title">${t}</h2><button class="btn" data-x>Close</button></header>`;
function ticketHtml(t) {
  const hard = t.gates.filter(g=>g.hard), soft = t.gates.filter(g=>!g.hard);
  const act = hard.length ? `<p class="liq">This ticket cannot be opened, even on paper: ${hard.map(g=>esc(g.text)).join(' ')}</p>` :
    `${soft.length?`<label class="f">Why trade against this? ${soft.map(g=>esc(g.text)).join(' ')}<textarea id="tk-reason" rows="2" placeholder="Required. It is stored with the trade."></textarea></label>`:''}<button class="btn go" data-open="${esc(t.ticket_id)}">Open on paper</button>`;
  const copy = `<button class="btn" data-copy="${esc(t.summary_text)}">Copy plan</button>`;
  if (t.kind==='carry') return dlgHead(`${esc(t.coin)} funding carry`)+`<div class="two"><dl><dt>Buy spot</dt><dd>${num(t.spot_qty,4)} ${t.spot_pair?esc(t.spot_pair)+' at '+px(t.spot_px):'on a DEX'}</dd><dt>Short perp</dt><dd>${num(t.perp_qty,4)} at ${px(t.perp_px)}, ${num(t.perp_leverage,1)}x</dd><dt>Capital</dt><dd>${usd(t.capital_usd,2)}</dd><dt>Perp margin</dt><dd>${usd(t.perp_margin_usd,2)}</dd></dl><dl><dt>Net yield</dt><dd>${spct(t.net_capital_apr)} a year</dd><dt>Breakeven</dt><dd>${hrs(t.breakeven_hours)}</dd><dt>Round-trip cost</dt><dd>${usd(t.round_trip_cost_usd,2)}</dd><dt>Add margin at</dt><dd class="warn">${px(t.rebalance_px)}</dd><dt>Perp liquidation</dt><dd class="liq">${px(t.perp_liq_px)}</dd></dl></div><h3>Exit rules</h3>${t.exit_rules.map(x=>`<p>${esc(x)}</p>`).join('')}${t.warnings.map(x=>`<p class="warn">${esc(x)}</p>`).join('')}<div style="margin-top:14px">${act} ${copy}</div><p class="err" id="tk-err" role="alert"></p>`;
  return dlgHead(`${esc(t.coin)} ${esc(t.side)}, ${esc(t.playbook_name)}`)+`<p class="muted">${esc(t.rationale)}</p>${rail(t.rail,true)}
  <div class="row2" style="margin:14px 0"><label class="f">Risk per trade: <b id="rk-v">${num(S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct)}%</b>${t.risk_pct < (S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct)-0.001 ? `, throttled to ${num(t.risk_pct)}%` : ''}<input type="range" id="rk" min="0.25" max="5" step="0.25" value="${S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct}"/></label><label class="f">Leverage (safe up to ${num(t.max_safe_leverage)}x)<input type="number" id="lv" min="1" step="0.1" value="${num(t.leverage)}"/></label><label class="f">Order<select id="om"><option value="maker_alo" ${t.order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${t.order_mode==='taker'?'selected':''}>Cross the spread</option></select></label></div>
  <div class="two"><div><h3>Orders</h3><table><tbody>${t.rungs.map(r=>`<tr><td>${t.side==='long'?'Buy':'Sell'} ${num(r.qty,6).replace(/\.?0+$/,'')}</td><td class="n">at ${px(r.px)}</td><td class="n muted">${usd(r.notional_usd)}</td></tr>`).join('')||'<tr><td class="muted">Too small to place.</td></tr>'}</tbody></table>
  <dl style="margin-top:8px"><dt>Position</dt><dd>${usd(t.notional_usd)} at ${num(t.leverage)}x isolated</dd><dt>Margin</dt><dd>${usd(t.margin_usd,2)}</dd><dt>Stop, market</dt><dd>${px(t.stop_px)} (${pct(t.stop_dist_frac)})</dd><dt>Take profit</dt><dd>${ok(t.target_px)?px(t.target_px):'none, exits by clock'}</dd><dt>Clock exit</dt><dd>${when(t.time_exit_ms)}</dd><dt>Liquidation</dt><dd class="liq">${t.liq_px>0?px(t.liq_px)+' ('+num(t.stop_to_liq_ratio,1)+' stops away)':'none at entry'}</dd><dt>Loss at stop, with costs</dt><dd>${usd(t.risk_usd,2)}</dd><dt>Expected value</dt><dd>${susd(t.maker_net_ev_usd,2)} resting, ${susd(t.taker_net_ev_usd,2)} crossing</dd><dt>Round-trip cost</dt><dd>${num(t.round_trip_cost_bps,1)} bps</dd><dt>Funding</dt><dd>${spct(t.funding_apr,0)} a year${ok(t.carry_breakeven_hours)?', pays the costs in '+hrs(t.carry_breakeven_hours):''}</dd></dl></div>
  <div><h3>Checks</h3>${t.checklist.map(x=>`<div class="check"><i class="${x.ok?'good':'liq'}">${x.ok?'✓':'✕'}</i><span>${esc(x.label)}</span><span>${esc(x.detail)}</span></div>`).join('')}${t.warnings.map(x=>`<p class="warn" style="margin-top:8px">${esc(x)}</p>`).join('')}</div></div>
  <div style="margin-top:16px">${act} ${copy}</div><p class="err" id="tk-err" role="alert"></p>`;
}
async function stage() {
  const q = S.ticket; const body = {coin:q.coin, side:q.side, risk_pct:q.risk_pct, leverage:q.leverage, order_mode:q.order_mode};
  try { const t = q.call ? await api('stage-call', body) : q.manual ? await api('stage-manual', {...body, stop_px:q.stop_px, target_px:q.target_px, hold_hours:q.hold_hours}) : await api('stage', {...body, playbook_id:q.playbook_id}); openDlg(ticketHtml(t)); }
  catch (e) { const el = $('tk-err') || $('cp-err'); if (el) el.textContent = e.message; else openDlg(dlgHead('Cannot stage this')+`<p class="liq">${esc(e.message)}</p>`); }
}

/* ── Coin panel ───────────────────────────────────────────────────────── */
const CALL_COINS = ['BTC','ETH','SOL'];
function callHtml(k) {
  const o = k.odds, li = (xs, cls) => xs.map(x=>`<li class="${cls}">${esc(x)}</li>`).join('');
  return `<p><b class="${k.evidence==='supported'?'good':k.evidence==='weak'?'warn':'muted'}">${esc(k.headline)}</b></p><p class="muted">${esc(k.evidence_text)}</p><dl>${k.side?`
    <dt>Size</dt><dd>${esc(k.side)} ${num(k.qty,4)} ${esc(k.coin)}, about ${usd(k.notional_usd)}</dd><dt>Risk at the stop</dt><dd>${usd(k.risk_usd,2)} (${num(k.risk_pct,2)}%)</dd>
    <dt>Exit</dt><dd>stop ${px(k.stop_px)} (${pct(k.stop_frac,1)} away), or after ${k.hold_days} days</dd><dt>Lean ends if</dt><dd>a daily close ${k.side==='long'?'below':'above'} ${px(k.flip_px)}</dd>`:''}
    <dt>Options, one week</dt><dd>${o?`${pct(o.p_below,0)} finish lower, normal move ${pct(o.sd_frac,1)}${ok(o.p_touch_stop)?`, ${pct(o.p_touch_stop,0)} touch the stop`:''}<br/><span class="muted">A price, not a checked forecast; Deribit's ranges ran too wide in the 2021 to 2026 check. Use 7 Odds for checked odds.</span>`:'unavailable'}</dd></dl>
    ${k.side?`<div class="two"><div><h3>For</h3><ul>${li(k.reasons_for,'')}</ul></div><div><h3>Against</h3><ul>${li(k.reasons_against,'')}</ul></div></div><button class="btn go" data-call="${esc(k.coin)}|${k.risk_pct}">Size this on paper</button>`:''}
    <p class="muted">${k.logged} weekly calls logged. Their results stay unread until ${esc(k.read_date)}.</p>`;
}
async function loadCall(c) {
  const put = h => { const el = $('cc-call'); if (el && S.coin===c) el.innerHTML = h; };
  try { const k = await api('call/'+encodeURIComponent(c)); put(callHtml(k)); } catch (e) { put(`<p class="liq">${esc(e.message)}</p>`); }
}
async function coinPanel(c) {
  S.coin = c; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Reading the market…</p>');
  let d; try { d = await api('coin/'+encodeURIComponent(c)); } catch (e) { openDlg(dlgHead(esc(c))+`<p class="liq">${esc(e.message)}</p>`); return; }
  if (S.coin!==c) return;
  const dp = d.atr14 ? d.atr14*2 : d.mark_px*0.05, sug = side => Number((side==='long'?d.mark_px-dp:d.mark_px+dp).toPrecision(5));
  openDlg(dlgHead(`${esc(c)} ${px(d.mark_px)} <span class="${sgn(d.return_24h)}">${spct(d.return_24h)}</span>`)+`
  ${CALL_COINS.includes(c)?'<h3>Coin call</h3><div id="cc-call"><p class="muted scanning">Reading the trend and the options…</p></div>':''}<div id="ch-px"></div>
  <div class="two" style="margin-top:12px"><dl><dt>Funding now</dt><dd>${spct(d.funding_apr)} a year</dd><dt>7-day average</dt><dd>${spct(d.funding_7d_avg_apr)}</dd><dt>Realized vol, 20 days</dt><dd>${pct(d.rv20,0)}</dd><dt>Daily range (ATR)</dt><dd>${pct(d.atr_pct)}</dd></dl><dl><dt>Open interest</dt><dd>${big(d.open_interest_usd)}</dd><dt>24h volume</dt><dd>${big(d.day_volume_usd)}</dd><dt>Spread</dt><dd>${ok(d.spread_bps)?num(d.spread_bps,1)+' bps':na}</dd><dt>Venue maximum</dt><dd>${d.max_leverage}x</dd></dl></div>
  <div class="two"><div><h3>Funding, last 7 days</h3><div id="ch-f"></div><p class="muted">Above zero, longs pay shorts.</p></div><div><h3>Highest safe leverage by stop distance</h3><div id="ch-lv"></div></div></div>
  <h3>Plan your own trade</h3><form id="f-man"><div class="row2"><label class="f">Side<select name="side"><option>long</option><option>short</option></select></label><label class="f">Stop price<input name="stop_px" type="number" step="any" required value="${sug('long')}"/></label><label class="f">Target price, optional<input name="target_px" type="number" step="any"/></label><label class="f">Hold, hours<input name="hold_hours" type="number" min="1" value="72"/></label><button class="btn go" style="margin-bottom:10px">Size it</button><button type="button" class="btn" style="margin-bottom:10px" data-sim="${esc(c)}">Open in Trade Lab</button></div></form><p class="err" id="cp-err" role="alert"></p>
  <h3>Cost to trade right now</h3>${d.slippage.length?`<table><thead><tr><th>Size</th><th class="n">Buy slippage</th><th class="n">Sell slippage</th></tr></thead><tbody>${d.slippage.map(x=>`<tr><td>${usd(x.notional)}</td><td class="n">${ok(x.entry_slippage_bps)?num(x.entry_slippage_bps,1)+' bps':na}</td><td class="n">${ok(x.exit_slippage_bps)?num(x.exit_slippage_bps,1)+' bps':na}${x.fully_filled?'':' <span class="liq">book too thin</span>'}</td></tr>`).join('')}</tbody></table>`:'<p class="muted">The order book could not be read.</p>'}`);
  const day = v => new Date(v).toLocaleDateString([], {month:'short',day:'numeric'});
  chart('ch-px', {h:210, series:[{name:c, color:'var(--long)', pts:d.candles.map(k=>[k.t,k.c])}], yf:axp, xf:day, label:c+' daily close', tip:p=>`${day(p[0])}: ${px(p[1])}`});
  chart('ch-f', {kind:'bar', h:130, zero:true, series:[{name:'Funding', pts:d.funding_7d.map((k,i)=>[i,k.apr])}], yf:v=>pct(v,0), label:'Hourly funding, yearly rate', tip:(p,i)=>`${when(d.funding_7d[i].t)}: ${spct(p[1])} a year`, empty:'No funding history.'});
  chart('ch-lv', {h:170, series:[{name:'long', color:'var(--long)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.long])},{name:'short', color:'var(--short)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.short])}], yf:v=>num(v,0)+'x', xf:v=>num(v,0)+'% stop', label:'Highest safe leverage by stop distance', tip:p=>{const k=d.leverage_curve.find(q=>q.stop_pct===p[0]); return `${p[0]}% stop: long ${num(k.long,1)}x, short ${num(k.short,1)}x`;}});
  if (CALL_COINS.includes(c)) loadCall(c);
  $('f-man').side.onchange = e => { $('f-man').stop_px.value = sug(e.target.value); };
}

/* ── Events ───────────────────────────────────────────────────────────── */
document.addEventListener('click', async e => {
  const t = e.target.closest('button,a,td[data-hm]'); if (!t) return;
  const ds = t.dataset;
  if (ds.tab) show(ds.tab);
  else if (ds.sim) { const [c, sd, sp] = ds.sim.split('|'); openTradeLab(c, sd, sp); }
  else if (ds.odds) { Object.assign(S.odds, {coin:ds.odds, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); }
  else if (ds.lvcoin || ds.levels) { S.levels.coin = ds.lvcoin || ds.levels; S.levels.result = null; show('levels'); runLevels(); }
  else if (ds.lvmap) { try { await api('levels-map', {}); } catch {} pollLevels(); }
  else if (ds.lvsweeps) { runSweeps(); }
  else if (ds.lvodds) { const [c, sd, st, tg] = ds.lvodds.split('|'); Object.assign(S.odds, {coin:c, side:sd, stop_px:st, target_px:tg, result:null}); show('odds'); runOdds(); }
  else if (ds.tlMode) {
    if (ds.tlMode === 'both') S.sim.compare_both = true;
    else { S.sim.compare_both = false; S.sim.side = ds.tlMode; }
    syncTradeControls(); runSim();
  }
  else if (ds.tlCoin) { S.sim.coin = ds.tlCoin; syncTradeControls(); runSim(); }
  else if (ds.flipSide) { S.sim.side = ds.flipSide; syncTradeControls(); runSim(); }
  else if (ds.hm) { const [sp, hh] = ds.hm.split('|'); S.sim.stop_pct = +sp; S.sim.hold_hours = +hh; syncTradeControls(); runSim(); }
  else if (t.id === 'b-tl-run') runSim();
  else if (t.id === 'b-tl-stage') {
    const r = S.sim.result; if (!r || !r.primary) return;
    const pl = r.primary.plan;
    S.coin = null;
    S.ticket = {manual:true, coin:pl.coin, side:pl.side, stop_px:pl.stop_px, target_px:ok(pl.target_px)?pl.target_px:undefined, hold_hours:pl.hold_hours, risk_pct:pl.risk_pct, leverage:pl.leverage, order_mode:pl.order_mode};
    openDlg(dlgHead(esc(pl.coin)) + '<p class="muted scanning">Pricing against the live book…</p>');
    stage();
  }
  else if (ds.coin) coinPanel(ds.coin);
  else if (ds.stage) { const [p,c,sd] = ds.stage.split('|'); S.coin=null; S.ticket={playbook_id:p, coin:c, side:sd||undefined}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.call) { const [c,rk] = ds.call.split('|'); S.ticket={call:true, coin:c, risk_pct:+rk}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.hr) { const [c,sd] = ds.hr.split('|'); if (!confirm(`Open a ${sd} paper bet on ${c}? It can lose its whole ${usd(S.data.snapshot.high_risk.stake_usd)} stake.`)) return; t.disabled = true; try { await api('high-risk/open', {coin:c, side:sd}); load(true); } catch (err) { t.disabled=false; alert(err.message); } }
  else if ('x' in ds) { S.coin=null; $('dlg').close(); }
  else if (ds.open) { t.disabled = true; try { await api('paper/open', {ticket_id:ds.open, reason:($('tk-reason')||{}).value}); $('dlg').close(); show('book'); load(true); showHudToast('Paper position opened', 'good'); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (ds.close) {
    const row = [...S.data.snapshot.paper.open, ...S.data.snapshot.high_risk.open].find(p=>p.id===+ds.close); if (!row) return;
    if (row && row.status==='working') { try { await api('paper/close', {id:+ds.close}); load(true); showHudToast('Order cancelled', 'info'); } catch (err) { alert(err.message); } return; }
    openDlg(dlgHead(`Close ${esc(row.coin)} ${esc(row.side)}`)+`<p>Closes at what the live order book pays for this size, with taker fees.</p><label class="f">Why<select id="cl-tag"><option value="">Choose…</option>${S.data.close_tags.map(x=>`<option value="${esc(x)}">${words(x)}</option>`).join('')}</select></label><label class="f">Note<input id="cl-note" maxlength="200"/></label><button class="btn go" data-doclose="${row.id}">Close on paper</button><p class="err" id="tk-err" role="alert"></p>`);
  }
  else if (ds.doclose) { t.disabled = true; try { await api('paper/close', {id:+ds.doclose, tag:$('cl-tag').value, note:$('cl-note').value}); $('dlg').close(); load(true); showHudToast('Paper position closed', 'good'); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (t.id === 'b-cmd') openCryptoCmd();
  else if (ds.cmdrun) { $('cmd-dlg').close(); runCryptoCmd(ds.cmdrun); }
  else if (ds.copy) { try { await navigator.clipboard.writeText(ds.copy); t.textContent='Copied'; showHudToast('Plan copied to clipboard', 'good'); } catch { t.textContent='Copy failed'; showHudToast('Copy blocked by browser', 'warn'); } }
});
function readTradeInput(t, immediate) {
  const nm = t.name; if (!nm) return;
  if (nm === 'coin') S.sim.coin = t.value;
  else if (nm === 'stop_pct') S.sim.stop_pct = +t.value;
  else if (nm === 'target_r') S.sim.target_r = t.value === '' ? null : +t.value;
  else if (nm === 'hold_hours') S.sim.hold_hours = +t.value;
  else if (nm === 'leverage') S.sim.leverage = t.value;
  else if (nm === 'risk_pct') S.sim.risk_pct = t.value ? +t.value : null;
  else if (nm === 'order_mode') S.sim.order_mode = t.value;
  else if (nm === 'view_drift_pct') S.sim.view_drift_pct = +t.value;
  else if (nm === 'view_vol_mult') S.sim.view_vol_mult = +t.value;
  syncTradeControls();
  if (immediate) runSim(); else scheduleSim(220);
}
document.addEventListener('change', async e => {
  const t = e.target;
  if (t.form && t.form.id === 'tl-form') { readTradeInput(t, t.tagName === 'SELECT'); return; }
  if (t.dataset && t.dataset.tag && t.value) { try { await api('paper/tag', {id:+t.dataset.tag, tag:t.value}); } catch (err) { alert(err.message); } t.blur(); load(true); }
  if (t.id==='odds-lev-slider') { S.odds.leverage = String(t.value); const f = $('f-odds'); if (f && f.leverage) f.leverage.value = String(t.value); runOdds(); return; }
  if (!S.ticket) return;
  if (t.id==='rk') { S.ticket.risk_pct = +t.value; stage(); }
  if (t.id==='lv') { S.ticket.leverage = +t.value || undefined; stage(); }
  if (t.id==='om') { S.ticket.order_mode = t.value; stage(); }
});
document.addEventListener('input', e => {
  const t = e.target;
  if (t.form && t.form.id === 'tl-form' && t.type === 'range') { readTradeInput(t, false); return; }
  if (t.id==='rk') $('rk-v').textContent = num(+t.value)+'%';
  if (t.id==='odds-lev-slider') { const el = $('odds-lev-val'); if (el) el.textContent = num(+t.value, 0)+'x'; }
  if (t.id==='cmd-input') paintCryptoCmd(t.value);
});
document.addEventListener('input', e => {
  const f = e.target.form; if (f && f.id==='f-odds' && e.target.name) S.odds[e.target.name] = e.target.value;
});
document.addEventListener('submit', async e => {
  e.preventDefault(); const f = e.target;
  if (f.id==='tl-form') { runSim(); return; }
  if (f.id==='f-levels') { const c = (new FormData(f).get('coin') || '').trim(); if (c) { S.levels.coin = c; S.levels.result = null; document.activeElement.blur(); runLevels(); } return; }
  if (f.id==='f-odds') { Object.assign(S.odds, Object.fromEntries(new FormData(f))); document.activeElement.blur(); runOdds(); return; }
  if (f.id==='f-man') { const v = Object.fromEntries(new FormData(f)); S.ticket = {manual:true, coin:S.coin, side:v.side, stop_px:v.stop_px, target_px:v.target_px, hold_hours:v.hold_hours}; $('cp-err').textContent=''; stage(); }
  if (f.id==='f-prof') { const m = $('prof-msg'); try { await api('profile', Object.fromEntries(new FormData(f))); m.className='good'; m.textContent='Saved. The next scan uses these settings.'; document.activeElement.blur(); showHudToast('Settings saved', 'good'); scan(); } catch (err) { m.className='liq'; m.textContent = err.message; } }
});
const CRYPTO_CMDS = [
  {q:'levels BTC', desc:'BTC key levels, HL liquidations, positioning & sweeps'},
  {q:'sweeps', desc:'Scan majors for fresh 15m/1h sweep & reclaim setups'},
  {q:'odds BTC', desc:'BTC 7-day calibrated odds & fan cone'},
  {q:'odds ETH', desc:'ETH 7-day calibrated odds & fan cone'},
  {q:'odds SOL', desc:'SOL 7-day odds & crowding flags'},
  {q:'trade BTC', desc:'Open BTC in Trade Lab simulator'},
  {q:'trade ETH', desc:'Open ETH in Trade Lab simulator'},
  {q:'decide', desc:'Switch to [★] Unified Decision Hub'},
  {q:'desk', desc:'Switch to [A] Wealthsimple TFSA Desk'},
  {q:'guide', desc:'Open [?] Platform Guide'},
  {q:'scan', desc:'Trigger a fresh market scan'},
  {q:'theme', desc:'Cycle Dark / Slate / Paper theme'},
  {q:'density', desc:'Toggle Comfortable / Compact density'},
];
function paintCryptoCmd(raw) {
  const box = $('cmd-list'); if (!box) return;
  const q = String(raw || '').trim(), ql = q.toLowerCase();
  const rows = [];
  if (q && !['decide','desk','guide','scan','theme','density'].includes(ql)) rows.push({q, desc:`Run "${q}"`});
  for (const c of CRYPTO_CMDS) { if (!ql || c.q.toLowerCase().includes(ql) || c.desc.toLowerCase().includes(ql)) rows.push(c); }
  box.innerHTML = rows.slice(0, 9).map(r => `<button type="button" class="cmd-item" data-cmdrun="${esc(r.q)}"><b class="mono">${esc(r.q)}</b><span class="muted" style="font-size:12px">${esc(r.desc)}</span></button>`).join('');
}
function openCryptoCmd() {
  const d = $('cmd-dlg'); if (!d) return;
  d.innerHTML = `<input id="cmd-input" class="cmd-input" placeholder="Type odds BTC, trade ETH, SOL, decide, desk, density…" autocomplete="off"/><div id="cmd-list" class="cmd-list"></div><div style="padding:6px 12px;border-top:1px solid var(--line);font-size:11px;display:flex;gap:12px" class="muted"><span><span class="kbd">Enter</span> run</span><span><span class="kbd">Esc</span> close</span></div>`;
  paintCryptoCmd(''); d.showModal();
  const inp = $('cmd-input');
  if (inp) { inp.focus(); inp.onkeydown = ev => { if (ev.key === 'Enter') { ev.preventDefault(); d.close(); runCryptoCmd(inp.value); } }; }
}
function runCryptoCmd(raw) {
  const txt = String(raw || '').trim(), low = txt.toLowerCase();
  if (!txt) return;
  if (low === 'decide') { location.href = '/decide'; return; }
  if (low === 'desk') { location.href = '/desk'; return; }
  if (low === 'guide') { location.href = '/guide#crypto'; return; }
  if (low === 'scan') { scan(); return; }
  if (low === 'theme') { theme(); return; }
  if (low === 'density') { toggleDensity(); return; }
  if (low === 'sweeps') { show('levels'); runSweeps(); return; }
  const parts = txt.split(/\s+/);
  if (parts[0].toLowerCase() === 'odds' && parts[1]) {
    Object.assign(S.odds, {coin:parts[1].toUpperCase(), side:'', stop_px:'', target_px:'', result:null});
    show('odds'); runOdds(); return;
  }
  if (parts[0].toLowerCase() === 'trade' && parts[1]) { openTradeLab(parts[1].toUpperCase()); return; }
  if (parts[0].toLowerCase() === 'levels' && parts[1]) { S.levels.coin = parts[1]; S.levels.result = null; show('levels'); runLevels(); return; }
  const sym = parts[0].toUpperCase();
  if (['BTC','ETH','SOL'].includes(sym)) { Object.assign(S.odds, {coin:sym, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); return; }
  coinPanel(sym);
}

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCryptoCmd(); return; }
  if (e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('dlg').open||($('cmd-dlg')&&$('cmd-dlg').open)) return;
  if (e.key==='/') { e.preventDefault(); openCryptoCmd(); return; }
  const tabs = ['desk','trade','signals','carry','book','lab','odds','levels'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key==='d') location.href = '/decide';
  else if (e.key==='a') location.href = '/desk';
  else if (e.key==='g') location.href = '/guide#crypto';
  else if (e.key==='s') scan();
  else if (e.key==='t') theme();
});
/*THEME_JS*/
$('b-scan').onclick = scan; $('b-theme').onclick = theme; $('b-density').onclick = toggleDensity;
if ($('cmd-dlg')) $('cmd-dlg').addEventListener('click', e => { if (e.target === $('cmd-dlg')) $('cmd-dlg').close(); });
addEventListener('resize', () => paint());
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let first = 'desk'; try { first = localStorage.getItem('crypto-desk-tab') || 'desk'; } catch {}
const hash = new URLSearchParams(location.hash.slice(1)); if (hash.get('tab')) first = hash.get('tab');
show(RENDER[first] ? first : 'desk'); load();
(async () => { try { const w = await api('weather'); if ((w.lines || []).length) { $('weather-bar').textContent = w.lines.join('  ·  '); const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = ''; } } catch {} })();
if (S.tab==='odds') { const c = (hash.get('coin')||'').toUpperCase(); if (['BTC','ETH','SOL'].includes(c)) S.odds.coin = c; runOdds(); }
else if (S.tab==='levels' && hash.get('coin')) { S.levels.coin = hash.get('coin'); S.levels.result = null; runLevels(); }
else if (hash.get('coin')) coinPanel(hash.get('coin'));
</script>
</body>
</html>
""".replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*FAN_CSS*/", FAN_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("/*FAN_JS*/", FAN_JS).replace("/*THEME_JS*/", theme_js("crypto-desk-theme"))

__all__ = ["CRYPTO_HTML"]
