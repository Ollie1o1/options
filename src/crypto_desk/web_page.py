"""The `/crypto` cockpit page: one self-contained document with no external assets.

Design rule: crimson means liquidation or an account limit and nothing else. Every signal, ticket and
position is drawn on the same price rail, so the distance to liquidation is always visible to scale.
"""
from __future__ import annotations

CRYPTO_HTML = r"""<!doctype html>
<html lang="en" data-theme="crimson">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Crypto desk</title>
<style>
:root, [data-theme="crimson"] {
  --bg:#130907; --surface:#1c0f0c; --panel:#271510; --line:#4a271d; --ink:#ecd5bd; --strong:#fff1e0; --muted:#b08f7b;
  --amber:#ffb03b; --on-amber:#1c0f0c; --crimson:#ff5a5f; --crimson-fill:#7d1f24; --good:#6ccf98; --warn:#e0b04f;
  --long:#c98500; --short:#3987e5; --risk:rgba(255,176,59,.22);
}
[data-theme="paper"] {
  --bg:#fbf7f1; --surface:#f6efe6; --panel:#ece1d3; --line:#cdbba6; --ink:#33251d; --strong:#180f0a; --muted:#75604f;
  --amber:#8f5a00; --on-amber:#fff8ee; --crimson:#a81e27; --crimson-fill:#e9b4b2; --good:#1c6b40; --warn:#85600a;
  --long:#b06f00; --short:#2a78d6; --risk:rgba(176,111,0,.18);
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:13px/1.5 "Cascadia Mono","SF Mono",Consolas,Menlo,monospace; font-variant-numeric:tabular-nums; }
button, input, select, textarea { font:inherit; color:inherit; }
a { color:var(--amber); }
:focus-visible { outline:2px solid var(--amber); outline-offset:2px; }
header { position:sticky; top:0; z-index:20; background:var(--panel); border-bottom:2px solid var(--crimson-fill); }
.bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px 18px; padding:9px 18px; }
.brand { font-weight:700; color:var(--strong); font-size:15px; }
.switch { display:inline-flex; border:1px solid var(--line); border-radius:3px; overflow:hidden; }
.switch a, .switch span { padding:3px 11px; text-decoration:none; color:var(--muted); }
.switch a:hover { color:var(--strong); }
.switch span { background:var(--amber); color:var(--on-amber); font-weight:700; }
.stat b { color:var(--strong); font-weight:700; }
.right { margin-left:auto; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
nav { display:flex; flex-wrap:wrap; gap:2px; padding:0 14px; }
nav button { background:none; border:0; border-bottom:3px solid transparent; padding:7px 13px; color:var(--muted); cursor:pointer; }
nav button:hover { color:var(--strong); }
nav button[aria-selected="true"] { color:var(--strong); border-bottom-color:var(--amber); font-weight:700; }
main { max-width:1560px; margin:0 auto; padding:18px; }
.tab { display:none; } .tab.on { display:block; }
.grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:26px 28px; }
.c12{grid-column:span 12}.c8{grid-column:span 8}.c7{grid-column:span 7}.c6{grid-column:span 6}.c5{grid-column:span 5}.c4{grid-column:span 4}
@media (max-width:760px){ header{position:static} }
@media (max-width:1020px){ .c8,.c7,.c6,.c5,.c4{grid-column:span 12} main{padding:14px} }
h2 { font-size:15px; margin:0 0 10px; color:var(--strong); font-weight:700; }
h3 { font-size:13px; margin:16px 0 6px; color:var(--strong); }
p { margin:0 0 8px; max-width:78ch; }
.muted { color:var(--muted); } .good { color:var(--good); } .warn { color:var(--warn); } .liq { color:var(--crimson); } .amber { color:var(--amber); }
.btn { background:var(--surface); border:1px solid var(--line); color:var(--amber); padding:4px 11px; border-radius:3px; cursor:pointer; white-space:nowrap; text-decoration:none; display:inline-block; }
.btn:hover:not(:disabled) { border-color:var(--amber); color:var(--strong); }
.btn.go { background:var(--amber); border-color:var(--amber); color:var(--on-amber); font-weight:700; }
.btn.go:hover:not(:disabled) { filter:brightness(1.1); color:var(--on-amber); }
.btn:disabled { opacity:.5; cursor:not-allowed; }
.scroll { overflow-x:auto; }
table { width:100%; border-collapse:collapse; }
th { text-align:left; color:var(--muted); font-weight:400; padding:4px 10px 4px 0; border-bottom:1px solid var(--line); white-space:nowrap; vertical-align:bottom; }
td { padding:6px 10px 6px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); vertical-align:middle; }
td.n, th.n { text-align:right; white-space:nowrap; }
tr.row:hover td { background:var(--surface); }
.link { background:none; border:0; padding:0; color:var(--amber); cursor:pointer; font-weight:700; text-decoration:underline; text-underline-offset:3px; text-decoration-color:var(--line); }
.link:hover { text-decoration-color:var(--amber); }
.tier { display:inline-block; padding:0 6px; border:1px solid currentColor; border-radius:2px; font-size:12px; }
.tier.LEAD,.tier.VALIDATED { color:var(--good); } .tier.SPECULATIVE { color:var(--warn); } .tier.DEAD,.tier.NONE { color:var(--muted); }
.tier.DEAD { text-decoration:line-through; }
.gate { display:block; color:var(--muted); font-size:12px; max-width:46ch; } .gate.hard { color:var(--crimson); }
.meter { margin:0 0 12px; } .meter .cap { display:flex; justify-content:space-between; gap:12px; }
.track { height:10px; background:var(--panel); border-radius:2px; overflow:hidden; margin-top:3px; }
.fill { height:100%; background:var(--amber); } .fill.over { background:var(--crimson); }
.pos { padding:12px 0; border-bottom:1px solid var(--line); }
.pos:last-child { border-bottom:0; }
.pos .top { display:flex; flex-wrap:wrap; gap:4px 16px; align-items:baseline; margin-bottom:4px; }
.pos .top .btn { margin-left:auto; }
.name { color:var(--strong); font-weight:700; }
svg { display:block; } svg text { font-family:inherit; fill:var(--muted); font-size:11px; }
.rail { width:100%; height:auto; overflow:visible; }
.alert { padding:7px 0 7px 12px; border-left:3px solid var(--line); margin-bottom:8px; }
.alert.CRITICAL { border-color:var(--crimson); } .alert.WARN { border-color:var(--warn); } .alert.INFO { border-color:var(--good); }
.pipes { display:flex; flex-wrap:wrap; gap:4px 22px; } .pipes span::before { content:"●"; margin-right:6px; }
.pipes .ok::before { color:var(--good); } .pipes .stale::before { color:var(--warn); content:"▲"; } .pipes .error::before { color:var(--crimson); content:"■"; } .pipes .off::before { color:var(--muted); content:"○"; }
.notice { padding:10px 14px; background:var(--panel); border-left:3px solid var(--warn); margin-bottom:18px; }
.notice.bad { border-color:var(--crimson); }
dialog { background:var(--surface); color:var(--ink); border:1px solid var(--amber); border-radius:4px; padding:0; width:min(940px,96vw); max-height:92vh; }
dialog::backdrop { background:rgba(0,0,0,.62); }
.dlg { padding:20px 22px; } .dlg header { position:static; background:none; border:0; display:flex; gap:12px; align-items:baseline; margin-bottom:8px; }
.dlg header h2 { margin:0; font-size:17px; } .dlg header .btn { margin-left:auto; }
.two { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:18px 30px; } @media (max-width:760px){ .two{grid-template-columns:1fr} }
dl { display:grid; grid-template-columns:auto 1fr; gap:3px 18px; margin:0; } dt { color:var(--muted); } dd { margin:0; text-align:right; color:var(--strong); }
.check { display:flex; gap:10px; padding:3px 0; } .check i { font-style:normal; width:1.2em; } .check span:last-child { margin-left:auto; color:var(--muted); text-align:right; }
label.f { display:block; color:var(--muted); margin-bottom:10px; } label.f input, label.f select, label.f textarea { display:block; width:100%; margin-top:3px; }
input, select, textarea { background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:5px 8px; color:var(--strong); }
input[type=range] { accent-color:var(--amber); padding:0; }
.row2 { display:flex; flex-wrap:wrap; gap:10px; align-items:end; } .row2 > * { flex:1 1 120px; }
.err { color:var(--crimson); min-height:1.5em; }
#tip { position:fixed; pointer-events:none; background:var(--panel); border:1px solid var(--line); padding:5px 9px; border-radius:3px; z-index:60; display:none; max-width:340px; color:var(--strong); }
.legend { display:flex; gap:18px; margin-bottom:4px; } .legend i { display:inline-block; width:14px; height:3px; margin-right:6px; vertical-align:middle; }
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:22px 28px; }
.verdict { font-weight:700; color:var(--strong); }
@media (prefers-reduced-motion:no-preference){ .scanning { animation:pulse 1.4s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
</style>
</head>
<body>
<header>
  <div class="bar">
    <span class="brand">Crypto desk</span>
    <span class="switch" aria-label="Desk switcher"><a href="/desk" title="Wealthsimple TFSA desk (press a)">[A] TFSA</a><span aria-current="page">[B] Crypto</span></span>
    <span class="stat" id="h-btc"></span><span class="stat" id="h-macro"></span><span class="stat" id="h-heat"></span><span class="stat" id="h-day"></span>
    <span class="right"><span id="h-age" class="muted" role="status"></span><button class="btn go" id="b-scan">Scan now</button><button class="btn" id="b-theme">Theme</button></span>
  </div>
  <nav role="tablist" id="tabs">
    <button role="tab" data-tab="desk">1 Desk</button><button role="tab" data-tab="signals">2 Signals</button>
    <button role="tab" data-tab="carry">3 Carry and options</button><button role="tab" data-tab="book">4 Book</button><button role="tab" data-tab="lab">5 Lab</button>
  </nav>
</header>
<main>
  <div id="notices"></div>
  <section id="tab-desk" class="tab" role="tabpanel"></section>
  <section id="tab-signals" class="tab" role="tabpanel"></section>
  <section id="tab-carry" class="tab" role="tabpanel"></section>
  <section id="tab-book" class="tab" role="tabpanel"></section>
  <section id="tab-lab" class="tab" role="tabpanel"></section>
</main>
<dialog id="dlg" aria-labelledby="dlg-title"></dialog>
<div id="tip"></div>
<script>
'use strict';
const $ = id => document.getElementById(id);
const S = { data:null, tab:'desk', ticket:null, coin:null, seq:0 };
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const big = x => !ok(x) ? na : x>=1e9 ? '$'+(x/1e9).toFixed(2)+'B' : x>=1e6 ? '$'+(x/1e6).toFixed(1)+'M' : usd(x);
const axp = x => !ok(x) ? na : Math.abs(x)>=1000 ? '$'+Math.round(x).toLocaleString('en-US') : px(x);
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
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
    <span>risk ${usd(s.risk_usd)}</span><span class="${sgn(s.maker_ev_usd)}" title="Expected value after costs">${susd(s.maker_ev_usd,2)} EV</span><button class="btn" data-stage="${esc(s.playbook_id)}|${esc(s.coin)}|${esc(s.side)}">Stage</button></div>${rail(s.rail,true)}${gates(s.gates)}</div>`;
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
  const decRow = x => `<div class="pos"><div class="top"><b class="${decCls[x.verdict]}">${esc(x.verdict)}</b><span class="name">${coinBtn(x.coin)} ${x.side==='carry'?'':esc(x.side)}</span><span class="muted">${esc(x.playbook)}, ${x.tested?esc(x.tier).toLowerCase():'untested'}</span>${x.regime_priority?'<span class="good">fits the Bitcoin regime</span>':''}</div>
    <p>${esc(x.thesis)}</p><p><span class="muted">Edge</span> ${esc(x.edge)} <span class="muted">Out if</span> ${esc(x.invalidation)}</p>
    ${x.flags.map(f=>`<p class="${f.level==='fail'?'liq':'warn'}">${f.level==='fail'?'✗':'!'} ${esc(f.text)}</p>`).join('')}</div>`;
  const decOn = dec.rows.filter(x=>x.verdict!=='PASS'), decOff = dec.rows.filter(x=>x.verdict==='PASS');
  const al = s.alerts.map(a => `<div class="alert ${esc(a.severity)}"><b>${esc(a.title)}</b><br/>${esc(a.body)}</div>`).join('');
  const dv = cx.dvol_btc, fg = cx.fear_greed, st = cx.stablecoins;
  $('tab-desk').innerHTML = `<div class="grid">
  <div class="c8"><h2>Your risk right now</h2>
    ${meter('Open risk against the heat budget', b.open_risk_usd, b.heat_limit_usd, `${usd(b.open_risk_usd)} of ${usd(b.heat_limit_usd)}`)}
    ${meter('Total exposure', b.gross_usd, b.equity_usd*b.max_gross_leverage, `${num(b.gross_leverage,2)}x of ${num(b.max_gross_leverage,0)}x equity`)}
    ${meter("Today's loss against the daily limit", Math.max(0,-b.daily_pnl_usd), b.daily_limit_usd, `${susd(b.daily_pnl_usd,2)} (stops at -${usd(b.daily_limit_usd)})`)}
    ${pos || `<p class="muted">No open positions. Stage one of the signals below, or open any coin and plan your own trade.</p>`}</div>
  <div class="c4"><h2>Needs attention</h2>${al || '<p class="muted">Nothing needs you right now.</p>'}</div>
  <div class="c12"><h2>Decision board</h2><p><b>${esc(dec.headline)}</b> <span class="muted">${esc(m.gate.text)}</span></p>${decOn.map(decRow).join('')}
    ${decOff.length?`<details id="dec-pass" ${$('dec-pass')&&$('dec-pass').open?'open':''}><summary>${decOff.length} passed on, with the reasons</summary>${decOff.map(decRow).join('')}</details>`:''}</div>
  <div class="c8"><h2>What is clear to trade</h2><p><b>${esc(v.headline)}</b></p><div class="cardset">
    <div><h3>Longs</h3>${ideas(v.longs, 'None clear.')}</div><div><h3>Shorts</h3>${ideas(v.shorts, 'None clear.')}</div>
    <div><h3>No trade</h3>${blocked || '<p class="muted">Nothing blocked.</p>'}</div></div></div>
  <div class="c4"><h2>Conditions</h2><dl>
    <dt>Bitcoin regime</dt><dd>${esc(m.regime)}</dd>
    <dt>Macro throttle</dt><dd>${words(s.macro.posture).toLowerCase()}, ${num(s.macro.multiplier,2)}x size</dd>
    <dt>Next contested event</dt><dd>${hrs(s.macro.next_contested_hours)}</dd>
    <dt>Bitcoin implied vol</dt><dd>${dv?num(dv.current_dvol_pct,0)+'%, '+num(dv.dvol_percentile_1y,0)+'th percentile':na}</dd>
    <dt>Fear and greed</dt><dd>${fg?esc(fg.value)+', '+esc(String(fg.classification||'').toLowerCase()):na}</dd>
    <dt>Stablecoin supply</dt><dd>${st?esc(String(st.regime).toLowerCase()):na}</dd>
    <dt>Weekend window</dt><dd>${m.weekend_window?'open':'closed'}</dd>
    <dt>Coins scanned</dt><dd>${m.universe_size}</dd></dl>
    <p class="muted" style="margin-top:10px">${s.macro.reasons.map(esc).join(' ')}</p></div>
  <div class="c12"><h2>Coin call</h2><p class="muted">Pick a coin for a lean, a size that matches its evidence, and an exit.</p>${['BTC','ETH','SOL'].map(c=>`<button class="btn" data-coin="${c}">${c}</button>`).join(' ')}</div>
  <div class="c12"><h2>High risk, paper only</h2><p class="warn">${esc(hr.note)}</p>
    <p class="muted">${usd(hr.stake_usd)} per bet, ${hr.open.length} of ${hr.max_open} open. Each bet closes itself after ${hr.hold_hours} hours.</p>
    <div class="cardset"><div><h3>Longs</h3>${hrList(hr.longs)}</div><div><h3>Shorts</h3>${hrList(hr.shorts)}</div>
    <div><h3>Open bets</h3>${hr.open.map(p=>positionBlock(p,false,440)).join('') || '<p class="muted">None open.</p>'}
    ${hr.summary.closed_trades ? `<p class="muted">${hr.summary.closed_trades} closed, ${susd(hr.summary.realized_pnl_usd,2)} on ${usd(hr.summary.staked_usd)} staked.</p>` : ''}</div></div></div>
  <div class="c12"><h2>Market</h2><div class="scroll"><table><thead><tr><th>Coin</th><th class="n">Price</th><th class="n">24h</th><th class="n">Funding, yearly</th><th class="n">24h volume</th><th class="n">Open interest</th><th class="n">Max leverage</th><th>Spot hedge</th><th></th></tr></thead><tbody>
    ${s.coins.map(c=>`<tr class="row"><td>${coinBtn(c.coin)}</td><td class="n">${px(c.px)}</td><td class="n ${sgn(c.ret)}">${spct(c.ret)}</td><td class="n">${spct(c.funding_apr,0)}</td><td class="n">${big(c.volume)}</td><td class="n">${big(c.oi)}</td><td class="n">${c.max_leverage}x</td><td>${c.spot?'on Hyperliquid':'<span class="muted">none</span>'}</td><td class="n"><button class="btn" data-coin="${esc(c.coin)}">Plan a trade</button></td></tr>`).join('')}
    </tbody></table></div></div>
  <div class="c12"><h2>Data feeds</h2><div class="pipes">${s.pipes.map(x=>`<span class="${esc(x.status)}" data-tip="${esc((x.detail||x.status)+(ok(x.age_sec)&&x.age_sec>1?', '+Math.round(x.age_sec)+'s old':''))}">${esc(x.name)}</span>`).join('')}</div></div></div>`;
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
    return `<div class="c12"><h2>${name} ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>${what} <span class="muted">${boardLine(bd)}</span></p>
    ${!rows.length?'<p class="muted">No signal in this scan.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Liquidation rail</th><th class="n">Entry</th><th class="n">Stop</th><th class="n">Leverage</th><th class="n">Liquidation</th><th class="n">Size</th><th class="n">Risk</th><th class="n">EV resting / crossing</th><th class="n">Funding</th><th class="n">Slippage</th><th>Blocked by</th><th></th></tr></thead><tbody>
    ${rows.map(x=>`<tr class="row"><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td style="width:250px">${rail(x.rail)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.stop_px)}<br/><span class="muted">${pct(x.stop_dist_frac)}</span></td><td class="n">${num(x.leverage)}x<br/><span class="muted">safe ${num(x.max_safe_leverage)}x</span></td><td class="n liq">${px(x.liq_px)}<br/>${pct(x.liq_dist_frac,0)} away</td><td class="n">${usd(x.notional_usd)}</td><td class="n">${usd(x.risk_usd)}</td><td class="n"><span class="${sgn(x.maker_ev_usd)}">${susd(x.maker_ev_usd,2)}</span> / <span class="${sgn(x.taker_ev_usd)}">${susd(x.taker_ev_usd,2)}</span><br/><span class="muted">${esc(EV[x.ev_source]||'')}</span></td><td class="n">${spct(x.funding_apr,0)}</td><td class="n">${num(x.entry_slippage_bps,1)} / ${num(x.exit_slippage_bps,1)}<br/><span class="muted">${x.slippage_source==='l2_book'?'live book':'estimate'}</span></td><td>${gates(x.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="${esc(id)}|${esc(x.coin)}|${esc(x.side)}">Stage</button></td></tr>`).join('')}
    </tbody></table></div>`}</div>`; }).join('')}</div>`;
}
const VERD = {HYPERLIQUID_PERP:'Use the perp', DERIBIT_OPTION:'Use the option', PERP_IF_TIGHT_STOP:'Perp, if the stop is tight', TOSS_UP:'No clear winner'};
function renderCarry(s) {
  const d = s.divergence, bd = s.scoreboard.find(x=>x.playbook_id==='funding_carry');
  $('tab-carry').innerHTML = `<div class="grid">
  <div class="c12"><h2>Funding carry ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>Hold the coin, short the same amount of perp, and collect the funding. Basis moves and the short's margin are the risks that remain. <span class="muted">${boardLine(bd)}</span></p>
  ${!s.carry.length?'<p class="muted">No coin pays at least 25% a year right now.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Hedge</th><th class="n">Funding now</th><th class="n">Predicted</th><th class="n">7-day average</th><th class="n">Net on capital</th><th class="n">Above other venues</th><th class="n">Basis</th><th class="n">Breakeven</th><th class="n">Cost</th><th class="n">Perp liquidation</th><th>Blocked by</th><th></th></tr></thead><tbody>
  ${s.carry.map(o=>`<tr class="row"><td>${coinBtn(o.coin)}</td><td>${o.native_spot?esc(o.spot_pair):'<span class="muted">DEX swap</span>'}</td><td class="n">${spct(o.current_apr,0)}</td><td class="n">${spct(o.predicted_apr,0)}</td><td class="n">${spct(o.avg_7d_apr,0)}</td><td class="n ${sgn(o.net_capital_apr)}">${spct(o.net_capital_apr)}</td><td class="n">${spct(o.cex_spread_apr,0)}</td><td class="n">${ok(o.basis_bps)?num(o.basis_bps,1)+' bps':na}</td><td class="n">${hrs(o.breakeven_hours)}</td><td class="n">${num(o.cost_bps,0)} bps</td><td class="n liq">${pct(o.perp_liq_dist_frac,0)} up</td><td>${gates(o.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="funding_carry|${esc(o.coin)}|">Stage</button></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12"><h2>Perp or option</h2><p class="muted">The same dollars at risk, held five days, in a Hyperliquid perp and a Deribit option.</p><div class="cardset">
  ${s.vehicles.map(v=>`<div><div class="verdict">${esc(v.coin)} ${esc(v.direction)}: ${esc(VERD[v.verdict]||v.verdict)}</div><p>${esc(v.reason)}</p><dl><dt>Option</dt><dd>${px(v.strike)} strike, ${num(v.dte,0)} days, ${usd(v.premium_usd)}</dd><dt>Implied / realized vol</dt><dd>${pct(v.iv,0)} / ${pct(v.rv,0)}</dd><dt>Option breakeven</dt><dd>${spct(v.option_be_frac)}</dd><dt>Perp breakeven</dt><dd>${spct(v.perp_be_frac,2)}</dd><dt>Perp at equal risk</dt><dd>${usd(v.perp_notional_usd)} at ${num(v.perp_leverage,1)}x</dd><dt>Safe perp leverage</dt><dd>${ok(v.safe_leverage)?num(v.safe_leverage,1)+'x on '+usd(v.safe_margin_usd):'none'}</dd><dt>Perp liquidation</dt><dd class="liq">${px(v.liq_px)}</dd></dl>${v.liq_trap?'<p class="liq" style="margin-top:6px">Equal-risk leverage puts liquidation too close to the stop.</p>':''}</div>`).join('') || '<p class="muted">Deribit data is unavailable.</p>'}</div></div>
  <div class="c5"><h2>Prediction markets against Deribit</h2><p class="muted">${d?`${d.compared} contracts compared, ${d.actionable} outside their threshold. Average gap ${num(d.mean_abs_pts,1)} points. Dots on the line agree.`:'Unavailable.'}</p><div id="ch-div"></div></div>
  <div class="c7"><h2>Widest gaps</h2>${d&&d.top.length?`<div class="scroll"><table><thead><tr><th>Contract</th><th class="n">Expires</th><th class="n">Market</th><th class="n">Deribit</th><th class="n">Gap</th><th class="n">Needed</th></tr></thead><tbody>${d.top.map(x=>`<tr class="row" data-tip="${esc(x.note)}"><td>${esc(x.title)}<br/><span class="muted">${esc(x.venue)}, ${words(x.rule).toLowerCase()} ${[x.low,x.high].filter(ok).map(px).join(' to ')}${x.barrier?', approximate':''}</span></td><td class="n">${hrs(x.dte_days*24)}</td><td class="n">${pct(x.pred)}</td><td class="n">${pct(x.deribit)}</td><td class="n ${x.actionable?'good':''}">${x.gap_pts>=0?'+':''}${num(x.gap_pts,1)}</td><td class="n muted">${num(x.threshold_pts,0)}</td></tr>`).join('')}</tbody></table></div>`:'<p class="muted">No comparable contracts.</p>'}</div></div>`;
  if (d && S.tab==='carry') chart('ch-div', {kind:'dot', h:300, xr:[0,1], yr:[0,1], diag:true, series:[{name:'contracts', color:'var(--short)', pts:d.points.map(p=>[p.x,p.y,{hot:p.a,t:p.t,u:p.u,d:p.d}])}], xf:v=>'Deribit '+pct(v,0), yf:v=>pct(v,0), label:'Prediction market probability against Deribit probability', tip:p=>`${esc(p[2].t)}<br/>market ${pct(p[1])}, Deribit ${pct(p[0])}, ${hrs(p[2].d*24)}`});
}
function renderBook(s) {
  const p = s.paper, u = p.summary, w = s.wallet, tags = S.data.close_tags;
  $('tab-book').innerHTML = `<div class="grid">
  <div class="c8"><h2>Paper positions</h2>${p.open.map(x=>positionBlock(x,false)).join('') || '<p class="muted">No open paper positions.</p>'}</div>
  <div class="c4"><h2>Paper results</h2><dl><dt>Equity</dt><dd>${usd(s.book.equity_usd,2)}</dd><dt>Closed trades</dt><dd>${u.closed_trades}</dd><dt>Realized</dt><dd class="${sgn(u.realized_pnl_usd)}">${susd(u.realized_pnl_usd,2)}</dd><dt>Win rate</dt><dd>${pct(u.win_rate,0)}</dd><dt>Average result</dt><dd>${ok(u.avg_r)?num(u.avg_r)+'R':na}</dd><dt>Profit factor</dt><dd>${num(u.profit_factor)}</dd><dt>Worst drawdown</dt><dd>${pct(u.max_drawdown_frac)}</dd><dt>Resting orders filled</dt><dd>${ok(u.fill_rate)?pct(u.fill_rate,0)+' of '+u.orders_placed:na}</dd><dt>Fees</dt><dd>${usd(u.fees_usd,2)}</dd><dt>Funding</dt><dd>${susd(u.funding_usd,2)}</dd></dl><p style="margin-top:10px"><a class="btn" href="/crypto/api/paper/export">Download tax CSV</a></p></div>
  <div class="c12"><h2>Equity after each closed trade</h2><div id="ch-eq"></div></div>
  <div class="c12"><h2>Closed trades</h2>${!p.closed.length?'<p class="muted">Closed trades appear here. Tag each one with why it ended.</p>':`<div class="scroll"><table><thead><tr><th>Closed</th><th>Trade</th><th>Playbook</th><th class="n">Entry</th><th class="n">Exit</th><th>How it ended</th><th class="n">Funding</th><th class="n">Result</th><th class="n">R</th><th>Why</th></tr></thead><tbody>${p.closed.map(x=>`<tr class="row"><td>${when(x.closed_ms)}</td><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td>${esc(x.playbook)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.exit_px)}</td><td class="${x.exit_reason==='liquidation'?'liq':''}">${words(x.exit_reason)}</td><td class="n">${susd(x.funding_usd,2)}</td><td class="n ${sgn(x.realized_pnl_usd)}">${susd(x.realized_pnl_usd,2)}</td><td class="n">${num(x.r_multiple)}</td><td><select data-tag="${x.id}" aria-label="Why trade ${x.id} ended"><option value="">Choose…</option>${tags.map(t=>`<option value="${esc(t)}" ${t===x.close_tag?'selected':''}>${words(t)}</option>`).join('')}</select></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12"><h2>Live Hyperliquid account</h2>${w.status==='LIVE'?`<div class="two"><dl><dt>Account value</dt><dd>${usd(w.account_value_usd,2)}</dd><dt>Withdrawable</dt><dd>${usd(w.withdrawable_usd,2)}</dd><dt>Leverage</dt><dd>${num(w.account_leverage)}x</dd></dl><dl><dt>Cross margin used</dt><dd class="${w.cross_margin_ratio>0.5?'liq':''}">${pct(w.cross_margin_ratio,0)} (100% liquidates)</dd><dt>Risk to stops</dt><dd>${usd(w.open_risk_usd,2)}</dd><dt>Without a stop</dt><dd class="${w.unprotected_notional_usd>0?'warn':''}">${usd(w.unprotected_notional_usd,2)}</dd></dl></div>${w.positions.map(x=>positionBlock(x,true)).join('')||'<p class="muted">No open positions.</p>'}`:`<p class="${w.status==='ERROR'?'liq':'muted'}">${esc(w.note)}</p>`}
  <p class="muted">Read only. This desk cannot place, change or cancel an order.</p></div></div>`;
  if (S.tab==='book') chart('ch-eq', {h:180, series:[{name:'Equity', color:'var(--long)', pts:[[0,s.profile.bankroll_usd],...u.equity_curve.map((q,i)=>[i+1,q.equity_usd])].filter((_,i,a)=>a.length>1)}], yf:v=>usd(v), xf:v=>'trade '+Math.round(v), label:'Paper equity', tip:q=>`after trade ${q[0]}: ${usd(q[1],2)}`, empty:'The curve starts with your first closed trade.'});
}
const FIELDS = [['bankroll_usd','Bankroll, dollars'],['risk_per_trade_pct','Risk per trade, %'],['max_portfolio_heat_pct','Heat budget, %'],['daily_loss_limit_pct','Daily loss limit, %'],['target_annual_vol','Target volatility (0.40 = 40%)'],['max_leverage_cap','Leverage cap, x'],['liq_safety_buffer','Liquidation buffer, stops'],['hl_fee_tier','Hyperliquid fee tier, 0 to 6'],['hl_staking_discount_pct','HYPE staking discount, %'],['min_24h_volume_usd','Minimum daily volume, dollars'],['min_oi_usd','Minimum open interest, dollars']];
function renderLab(s) {
  const sh = s.shadow;
  $('tab-lab').innerHTML = `<div class="grid">
  <div class="c12"><h2>Walk-forward results</h2><p class="muted">Rules fixed in advance and registered before the data was read. Each bar is one untouched 20-day block, net of fees, stop slippage and hourly funding.</p>
  ${s.scoreboard.map((r,i)=>`<div class="pos"><div class="top"><span class="name">${esc(r.label)}</span>${r.tested?tier(r.status):tier('')}${r.tested?`<span>${r.passing} of ${r.windows} blocks positive</span><span>Sharpe ${num(r.sharpe)}</span><span>t ${num(r.tstat)}</span><span>${num(r.maker_bps,0)} bps resting</span><span>${num(r.taker_bps,0)} bps crossing</span><span>${num(r.stress2x_bps,0)} bps at double cost</span><span>drawdown ${num(r.max_drawdown_pct,0)}%</span><span>${r.trades} trades</span>`:'<span class="muted">not tested</span>'}</div>${r.tested?`<p class="muted">${esc(r.notes)}</p><div id="ch-b${i}"></div>`:''}</div>`).join('')}</div>
  <div class="c6"><h2>Forward sample</h2><p>Every signal is logged by rule, with no choice about which ones count. Results stay unread until ${esc(sh.read_date)}.</p><div class="scroll"><table><thead><tr><th>Playbook</th><th class="n">Logged</th><th class="n">Open</th><th class="n">Closed</th><th class="n">Never filled</th></tr></thead><tbody>${s.scoreboard.map(r=>{const q=(sh.by_playbook||{})[r.playbook_id]||{};return `<tr><td>${esc(r.label)}</td><td class="n">${q.total||0}</td><td class="n">${q.open||0}</td><td class="n">${q.closed||0}</td><td class="n">${q.unfilled||0}</td></tr>`;}).join('')}</tbody></table></div></div>
  <div class="c6"><h2>Settings</h2><form id="f-prof"><div class="two">${FIELDS.map(([k,l])=>`<label class="f">${l}<input name="${k}" type="number" step="any" value="${esc(s.profile[k])}"/></label>`).join('')}
  <label class="f">Order type<select name="default_order_mode"><option value="maker_alo" ${s.profile.default_order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${s.profile.default_order_mode==='taker'?'selected':''}>Crossing the spread</option></select></label></div>
  <label class="f">Hyperliquid address, public 0x only<input name="hl_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.hl_wallet_address||'')}"/></label>
  <label class="f">Solana address, public only<input name="solana_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.solana_wallet_address||'')}"/></label>
  <p class="muted">Never enter a private key or seed phrase. The desk refuses them.</p><button class="btn go">Save settings</button> <span id="prof-msg" class="muted" role="status"></span></form></div></div>`;
  if (S.tab==='lab') s.scoreboard.forEach((r,i) => r.tested && chart('ch-b'+i, {kind:'bar', h:130, zero:true, series:[{name:r.label, pts:(r.blocks||[]).map((q,j)=>[j,q[1]])}], yf:v=>num(v,1)+'%', label:r.label+' net return by test block', tip:(q,j)=>`${new Date(r.blocks[j][0]).toISOString().slice(0,10)}: ${num(q[1],2)}%`}));
}
const RENDER = {desk:renderDesk, signals:renderSignals, carry:renderCarry, book:renderBook, lab:renderLab};
function show(tab) {
  S.tab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id==='tab-'+tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab===tab));
  try { localStorage.setItem('crypto-desk-tab', tab); } catch {}
  paint();
}
function paint(force) {
  if (!S.data) return; head(S.data);
  const s = S.data.snapshot; if (!s) return;
  const pane = $('tab-'+S.tab);
  /* Do not redraw under someone who is typing or choosing */
  if (!force && pane.contains(document.activeElement) && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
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
async function scan() { $('b-scan').disabled = true; try { await api('refresh', {}); } catch (e) { $('notices').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; } load(); }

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
    <dt>Options, one week</dt><dd>${o?`${pct(o.p_below,0)} finish lower, normal move ${pct(o.sd_frac,1)}${ok(o.p_touch_stop)?`, ${pct(o.p_touch_stop,0)} touch the stop`:''}`:'unavailable'}</dd></dl>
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
  <h3>Plan your own trade</h3><form id="f-man"><div class="row2"><label class="f">Side<select name="side"><option>long</option><option>short</option></select></label><label class="f">Stop price<input name="stop_px" type="number" step="any" required value="${sug('long')}"/></label><label class="f">Target price, optional<input name="target_px" type="number" step="any"/></label><label class="f">Hold, hours<input name="hold_hours" type="number" min="1" value="72"/></label><button class="btn go" style="margin-bottom:10px">Size it</button></div></form><p class="err" id="cp-err" role="alert"></p>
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
  const t = e.target.closest('button,a'); if (!t) return;
  const ds = t.dataset;
  if (ds.tab) show(ds.tab);
  else if (ds.coin) coinPanel(ds.coin);
  else if (ds.stage) { const [p,c,sd] = ds.stage.split('|'); S.coin=null; S.ticket={playbook_id:p, coin:c, side:sd||undefined}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.call) { const [c,rk] = ds.call.split('|'); S.ticket={call:true, coin:c, risk_pct:+rk}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.hr) { const [c,sd] = ds.hr.split('|'); if (!confirm(`Open a ${sd} paper bet on ${c}? It can lose its whole ${usd(S.data.snapshot.high_risk.stake_usd)} stake.`)) return; t.disabled = true; try { await api('high-risk/open', {coin:c, side:sd}); load(true); } catch (err) { t.disabled=false; alert(err.message); } }
  else if ('x' in ds) { S.coin=null; $('dlg').close(); }
  else if (ds.open) { t.disabled = true; try { await api('paper/open', {ticket_id:ds.open, reason:($('tk-reason')||{}).value}); $('dlg').close(); show('book'); load(true); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (ds.close) {
    const row = [...S.data.snapshot.paper.open, ...S.data.snapshot.high_risk.open].find(p=>p.id===+ds.close); if (!row) return;
    if (row && row.status==='working') { try { await api('paper/close', {id:+ds.close}); load(true); } catch (err) { alert(err.message); } return; }
    openDlg(dlgHead(`Close ${esc(row.coin)} ${esc(row.side)}`)+`<p>Closes at what the live order book pays for this size, with taker fees.</p><label class="f">Why<select id="cl-tag"><option value="">Choose…</option>${S.data.close_tags.map(x=>`<option value="${esc(x)}">${words(x)}</option>`).join('')}</select></label><label class="f">Note<input id="cl-note" maxlength="200"/></label><button class="btn go" data-doclose="${row.id}">Close on paper</button><p class="err" id="tk-err" role="alert"></p>`);
  }
  else if (ds.doclose) { t.disabled = true; try { await api('paper/close', {id:+ds.doclose, tag:$('cl-tag').value, note:$('cl-note').value}); $('dlg').close(); load(true); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (ds.copy) { try { await navigator.clipboard.writeText(ds.copy); t.textContent='Copied'; } catch { t.textContent='Copy failed'; } }
});
document.addEventListener('change', async e => {
  const t = e.target;
  if (t.dataset && t.dataset.tag && t.value) { try { await api('paper/tag', {id:+t.dataset.tag, tag:t.value}); } catch (err) { alert(err.message); } t.blur(); load(true); }
  if (!S.ticket) return;
  if (t.id==='rk') { S.ticket.risk_pct = +t.value; stage(); }
  if (t.id==='lv') { S.ticket.leverage = +t.value || undefined; stage(); }
  if (t.id==='om') { S.ticket.order_mode = t.value; stage(); }
});
document.addEventListener('input', e => { if (e.target.id==='rk') $('rk-v').textContent = num(+e.target.value)+'%'; });
document.addEventListener('submit', async e => {
  e.preventDefault(); const f = e.target;
  if (f.id==='f-man') { const v = Object.fromEntries(new FormData(f)); S.ticket = {manual:true, coin:S.coin, side:v.side, stop_px:v.stop_px, target_px:v.target_px, hold_hours:v.hold_hours}; $('cp-err').textContent=''; stage(); }
  if (f.id==='f-prof') { const m = $('prof-msg'); try { await api('profile', Object.fromEntries(new FormData(f))); m.className='good'; m.textContent='Saved. The next scan uses these settings.'; document.activeElement.blur(); scan(); } catch (err) { m.className='liq'; m.textContent = err.message; } }
});
document.addEventListener('keydown', e => {
  if (e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('dlg').open) return;
  const tabs = ['desk','signals','carry','book','lab'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key==='a') location.href = '/desk';
  else if (e.key==='s') scan();
  else if (e.key==='t') theme();
});
const THEMES = ['crimson','paper'];
function theme() { const r = document.documentElement, n = THEMES[(THEMES.indexOf(r.dataset.theme)+1)%THEMES.length]; r.dataset.theme = n; try { localStorage.setItem('crypto-desk-theme', n); } catch {} }
try { const t = localStorage.getItem('crypto-desk-theme'); if (THEMES.includes(t)) document.documentElement.dataset.theme = t; } catch {}
$('b-scan').onclick = scan; $('b-theme').onclick = theme;
addEventListener('resize', () => paint());
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let first = 'desk'; try { first = localStorage.getItem('crypto-desk-tab') || 'desk'; } catch {}
const hash = new URLSearchParams(location.hash.slice(1)); if (hash.get('tab')) first = hash.get('tab');
show(RENDER[first] ? first : 'desk'); load(); if (hash.get('coin')) coinPanel(hash.get('coin'));
</script>
</body>
</html>
"""

__all__ = ["CRYPTO_HTML"]
