"""The `/decide` Unified Decision Hub page: one self-contained document with zero external assets.

Three calm, focused tabs built over Option A (`/desk`) and Option B (`/crypto`):
  1. Find for Me        — 3-tier cross-asset Opportunity Finder (Proven / Confluence / On Deck)
  2. Evaluate My Idea   — 4-part Conviction Sheet (Pre-Buy Gate, Steelman vs Red-Team, 5x3 Payoff Matrix, Analogues)
  3. My Scorecard       — Personal Process Score (0-100%) & Brier Calibration Journal
"""
from __future__ import annotations

DECIDE_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Decision Hub</title>
<style>
:root, [data-theme="dark"] {
  --bg:#0e0c0a; --surface:#171411; --panel:#211c17; --line:#3a3027; --ink:#e8dfd3; --strong:#fff8ef; --muted:#a69788;
  --amber:#ffb03b; --on-amber:#1a140d; --good:#6ccf98; --warn:#e6b655; --bad:#ff5a5f; --bad-fill:#6e1d22;
  --blue:#58a6ff; --long:#d99416; --short:#4d96eb;
  --font-ui:"Segoe UI",-apple-system,BlinkMacSystemFont,Inter,system-ui,sans-serif;
  --font-mono:"Cascadia Mono","SF Mono",Consolas,Menlo,monospace;
}
[data-theme="paper"] {
  --bg:#fbf8f3; --surface:#f3ece1; --panel:#e8decb; --line:#c9baa4; --ink:#2e241b; --strong:#140e09; --muted:#6f5d4c;
  --amber:#8f5a00; --on-amber:#fff9f0; --good:#1b6e42; --warn:#8a5e00; --bad:#b01e26; --bad-fill:#f0c2c0;
  --blue:#1e66b8; --long:#a86a00; --short:#236ec7;
  --font-ui:"Segoe UI",-apple-system,BlinkMacSystemFont,Inter,system-ui,sans-serif;
  --font-mono:"Cascadia Mono","SF Mono",Consolas,Menlo,monospace;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:13.5px/1.55 var(--font-ui); }
table, .kpi b, .badge, .pill, .ctx-pill, .cal-pill, .ticket, .mono, input, select, svg text { font-family:var(--font-mono); font-variant-numeric:tabular-nums; }
button, input, select, textarea { font-size:13px; color:inherit; }
button { font-family:var(--font-ui); }
a { color:var(--amber); }
:focus-visible { outline:2px solid var(--amber); outline-offset:2px; }
header { position:sticky; top:0; z-index:20; background:var(--panel); border-bottom:2px solid var(--line); }
.bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; padding:9px 18px; }
.brand { font-weight:700; color:var(--strong); font-size:15px; }
.switch { display:inline-flex; border:1px solid var(--line); border-radius:3px; overflow:hidden; }
.switch a, .switch span { padding:3px 10px; text-decoration:none; color:var(--muted); }
.switch a:hover { color:var(--strong); }
.switch span { background:var(--amber); color:var(--on-amber); font-weight:700; }
.right { margin-left:auto; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
nav { display:flex; flex-wrap:wrap; gap:2px; padding:0 14px; }
nav button { background:none; border:0; border-bottom:3px solid transparent; padding:7px 14px; color:var(--muted); cursor:pointer; }
nav button:hover { color:var(--strong); }
nav button[aria-selected="true"] { color:var(--strong); border-bottom-color:var(--amber); font-weight:700; }
main { max-width:1480px; margin:0 auto; padding:18px; }
.tab { display:none; } .tab.on { display:block; }
.grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:20px 22px; }
.c12{grid-column:span 12}.c8{grid-column:span 8}.c7{grid-column:span 7}.c6{grid-column:span 6}.c5{grid-column:span 5}.c4{grid-column:span 4}
@media (max-width:960px){ .c8,.c7,.c6,.c5,.c4{grid-column:span 12} main{padding:12px} }
h2 { font-size:15px; margin:0 0 8px; color:var(--strong); }
h3 { font-size:13px; margin:12px 0 6px; color:var(--strong); }
p { margin:0 0 8px; max-width:82ch; }
.muted { color:var(--muted); } .good { color:var(--good); } .warn { color:var(--warn); } .bad { color:var(--bad); } .amber { color:var(--amber); } .blue { color:var(--blue); }
.box { background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:15px 17px; box-shadow:0 1px 0 rgba(255,255,255,.025) inset; }
.btn { background:var(--surface); border:1px solid var(--line); color:var(--amber); padding:4px 11px; border-radius:3px; cursor:pointer; white-space:nowrap; text-decoration:none; display:inline-block; }
.btn:hover:not(:disabled) { border-color:var(--amber); color:var(--strong); }
.btn.go { background:var(--amber); border-color:var(--amber); color:var(--on-amber); font-weight:700; }
.btn.go:hover:not(:disabled) { filter:brightness(1.08); }
.btn:disabled { opacity:.5; cursor:not-allowed; }
.seg { display:inline-flex; border:1px solid var(--line); border-radius:3px; overflow:hidden; }
.seg button { background:var(--bg); border:0; border-right:1px solid var(--line); padding:4px 11px; color:var(--muted); cursor:pointer; }
.seg button:last-child { border-right:0; }
.seg button.on { background:var(--amber); color:var(--on-amber); font-weight:700; }
.badge { display:inline-block; padding:1px 6px; border:1px solid currentColor; border-radius:2px; font-size:11px; font-weight:700; }
.b-green { color:var(--good); } .b-amber { color:var(--warn); } .b-red { color:var(--bad); } .b-blue { color:var(--blue); } .b-muted { color:var(--muted); }
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(310px,1fr)); gap:14px 18px; }
.item { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:3px; padding:10px 13px; display:flex; flex-direction:column; gap:5px; }
.item.t1 { border-left-color:var(--good); } .item.t2 { border-left-color:var(--amber); } .item.t3 { border-left-color:var(--blue); }
.item .top { display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; }
.item .top .btn { margin-left:auto; }
.kpis { display:grid; grid-template-columns:repeat(auto-fit,minmax(135px,1fr)); gap:10px 12px; margin:10px 0; }
.kpi { background:var(--panel); border-radius:3px; padding:8px 10px; }
.kpi span { display:block; font-size:11px; color:var(--muted); }
.kpi b { font-size:14px; color:var(--strong); }
.checks { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:10px 14px; margin:12px 0; }
.chk { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:3px; padding:8px 10px; }
.chk.green { border-left-color:var(--good); } .chk.amber { border-left-color:var(--warn); } .chk.red { border-left-color:var(--bad); }
.vbanner { padding:12px 15px; border-radius:4px; border-left:4px solid var(--line); background:var(--panel); display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; }
.vbanner.PROCEED { border-left-color:var(--good); } .vbanner.WAIT { border-left-color:var(--warn); }
.vbanner.RESIZE_OR_SWITCH { border-left-color:var(--amber); } .vbanner.PASS { border-left-color:var(--bad); }
.vbanner.PAPER_ONLY { border-left-color:var(--amber); border-left-style:dashed; }
.vtabs { display:grid; grid-template-columns:repeat(auto-fit,minmax(230px,1fr)); gap:10px 14px; margin:10px 0 14px; }
.vcard { background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:9px 11px; cursor:pointer; }
.vcard:hover { border-color:var(--amber); }
.vcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); }
.vcard.blk { opacity:.68; }
.rcards { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:12px 14px; margin:10px 0 12px; }
.rcard { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:3px; padding:10px 12px; cursor:pointer; display:flex; flex-direction:column; gap:5px; }
.rcard:hover { border-color:var(--amber); }
.rcard.rank1 { border-left-color:var(--good); }
.rcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); }
.rcard.unavail { opacity:.62; cursor:default; }
.rcard.unavail:hover { border-color:var(--line); }
.score-pill { margin-left:auto; padding:1px 7px; border-radius:2px; font-size:11px; font-weight:700; background:var(--panel); border:1px solid var(--line); color:var(--strong); }
.score-line { font-size:11px; color:var(--muted); display:flex; flex-wrap:wrap; gap:4px 9px; }
.why-box { background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:10px 12px; }
.why-box ul { margin:4px 0 0; padding-left:18px; }
.why-box li { margin:3px 0; }
.honest-bar { padding:7px 11px; background:var(--panel); border-left:3px solid var(--blue); border-radius:3px; font-size:12px; margin-bottom:10px; }
.scroll { overflow-x:auto; }
table { width:100%; border-collapse:collapse; }
th { text-align:left; color:var(--muted); font-weight:400; padding:5px 10px 5px 0; border-bottom:1px solid var(--line); white-space:nowrap; }
td { padding:6px 10px 6px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); vertical-align:middle; }
td.n, th.n { text-align:right; white-space:nowrap; }
.mx th { text-align:center; padding:5px 6px; } .mx th:first-child { text-align:left; }
.mx td { text-align:right; padding:7px 8px; border:1px solid var(--line); }
.mx td:first-child { text-align:left; border:0; border-bottom:1px solid var(--line); color:var(--muted); }
.form-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(125px,1fr)); gap:10px 12px; align-items:end; }
label.f { display:block; color:var(--muted); font-size:12px; }
label.f input, label.f select, label.f textarea { display:block; width:100%; margin-top:3px; background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:5px 8px; color:var(--strong); }
.fact { padding:7px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); }
.fact:last-child { border-bottom:0; }
dialog { background:var(--surface); color:var(--ink); border:1px solid var(--amber); border-radius:4px; padding:0; width:min(680px,96vw); max-height:92vh; }
dialog::backdrop { background:rgba(0,0,0,.64); }
.dlg { padding:18px 20px; }
.dlg header { position:static; background:none; border:0; display:flex; align-items:baseline; gap:10px; margin-bottom:10px; }
.dlg header h2 { margin:0; } .dlg header .btn { margin-left:auto; }
.two { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px 16px; }
@media (max-width:680px){ .two{grid-template-columns:1fr} }
.err { color:var(--bad); min-height:1.4em; }
.notice { padding:10px 14px; background:var(--panel); border-left:3px solid var(--warn); margin-bottom:14px; }
.notice.bad { border-left-color:var(--bad); }
.freshbar { display:flex; flex-wrap:wrap; align-items:center; gap:6px 14px; padding:5px 18px; background:var(--surface); border-top:1px solid var(--line); font-size:12px; }
.fdot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align:middle; }
.f-ok { background:var(--good); } .f-stale { background:var(--warn); } .f-empty { background:var(--bad); } .f-refreshing { background:var(--blue); }
.action-banner { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:10px 14px; background:color-mix(in srgb,var(--bad-fill) 45%,var(--panel)); border:1px solid var(--bad); border-left:4px solid var(--bad); border-radius:4px; margin-bottom:14px; }
.action-banner.warn-only { background:color-mix(in srgb,var(--warn) 14%,var(--panel)); border-color:var(--warn); border-left-color:var(--warn); }
.pill { display:inline-block; padding:1px 6px; border-radius:2px; font-size:11px; font-weight:700; margin:1px 3px 1px 0; border:1px solid currentColor; }
.pill-CRITICAL { color:var(--bad); background:color-mix(in srgb,var(--bad-fill) 35%,transparent); }
.pill-WARN { color:var(--warn); }
.pill-INFO { color:var(--good); }
.ladder { background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:10px 12px; margin-top:10px; }
.ladder div { padding:2px 0; }
.ticket { background:var(--bg); border:1px solid var(--line); border-radius:3px; padding:10px 12px; margin:8px 0 0; overflow-x:auto; font-size:12px; line-height:1.45; white-space:pre; }
.pbar { height:10px; background:var(--bg); border:1px solid var(--line); border-radius:5px; overflow:hidden; margin:8px 0; }
.pfill { height:100%; background:var(--amber); transition:width .25s ease; }
.pfill.done { background:var(--good); }
.chk-inline { display:inline-flex; align-items:center; gap:6px; color:var(--muted); font-size:12px; cursor:pointer; }
.calbar { display:flex; flex-wrap:wrap; align-items:center; gap:6px 8px; padding:6px 18px; background:color-mix(in srgb,var(--bg) 75%,var(--surface)); border-top:1px solid var(--line); font-size:11.5px; }
.cal-pill { display:inline-flex; align-items:center; gap:5px; padding:2px 8px; border-radius:999px; border:1px solid var(--line); background:var(--surface); color:var(--ink); font-size:11px; white-space:nowrap; }
.cal-pill.macro { border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); color:var(--amber); background:color-mix(in srgb,var(--amber) 9%,var(--surface)); }
.cal-pill.stress { border-color:color-mix(in srgb,var(--bad) 65%,var(--line)); color:var(--bad); background:color-mix(in srgb,var(--bad-fill) 32%,var(--surface)); }
.cal-pill.struct { color:var(--blue); border-color:color-mix(in srgb,var(--blue) 45%,var(--line)); }
.ctx-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
.ctx-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); background:var(--panel); cursor:help; }
.ctx-pill.warning { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 70%,var(--line)); background:color-mix(in srgb,var(--bad-fill) 38%,var(--surface)); }
.ctx-pill.info { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
.ctx-pill.muted { color:var(--muted); }
.fan-wrap { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 10px 6px; margin:10px 0; }
.fan-wrap svg { display:block; width:100%; height:auto; }
.fan-leg { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:11px; color:var(--muted); margin-top:4px; }
.fan-leg i { display:inline-block; width:12px; height:8px; border-radius:2px; margin-right:5px; vertical-align:middle; }
.eval-strip { display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; padding:9px 14px; border-radius:6px; background:linear-gradient(90deg,color-mix(in srgb,var(--amber) 11%,var(--panel)),var(--surface)); border:1px solid var(--line); margin-bottom:14px; }
.slider-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; padding:8px 10px; background:var(--bg); border:1px solid var(--line); border-radius:4px; font-size:12px; }
.slider-row input[type=range] { flex:1 1 140px; accent-color:var(--amber); cursor:pointer; }
.trust-drawer { background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:10px 14px; }
.trust-drawer summary { cursor:pointer; display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-weight:700; color:var(--strong); list-style:none; }
.trust-drawer summary::-webkit-details-marker { display:none; }
.book-bars { display:grid; gap:9px; margin:12px 0; }
.bbar-row { display:grid; grid-template-columns:155px 1fr 115px; gap:10px; align-items:center; font-size:12px; }
@media (max-width:680px){ .bbar-row{grid-template-columns:1fr; gap:4px} }
.bbar-track { height:12px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; }
.bbar-fill { height:100%; border-radius:999px; transition:width .3s ease; }
.bstack { display:flex; height:12px; border-radius:999px; overflow:hidden; border:1px solid var(--line); background:var(--bg); margin:8px 0 6px; }
.cmd-dlg { width:min(560px,94vw); border-radius:8px; overflow:hidden; }
.cmd-input { width:100%; padding:13px 16px; border:0; border-bottom:1px solid var(--line); background:var(--bg); color:var(--strong); font-size:14px; outline:none; }
.cmd-list { max-height:320px; overflow-y:auto; padding:6px; }
.cmd-item { width:100%; text-align:left; background:none; border:1px solid transparent; border-radius:4px; padding:8px 11px; display:flex; justify-content:space-between; gap:10px; cursor:pointer; color:var(--ink); }
.cmd-item:hover, .cmd-item:focus { background:var(--panel); border-color:var(--amber); color:var(--strong); outline:none; }
.kbd { display:inline-block; padding:1px 5px; border:1px solid var(--line); border-radius:3px; background:var(--bg); color:var(--muted); font:11px var(--font-mono); }
@media (prefers-reduced-motion:no-preference){ .busy { animation:pulse 1.3s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
</style>
</head>
<body>
<header>
  <div class="bar">
    <span class="brand">Decision Hub</span>
    <span class="switch" aria-label="Desk switcher">
      <span aria-current="page">[★] Decide</span>
      <a href="/desk" title="Stocks & Options TFSA desk (press a)">[A] TFSA</a>
      <a href="/crypto" title="Crypto & Leverage desk (press b)">[B] Crypto</a>
      <a href="/guide#decide" title="Platform Guide for Decide, Stocks & Crypto (press g)">[?] Guide</a>
    </span>
    <span id="h-win" class="muted"></span>
    <span class="right">
      <button class="btn" id="b-cmd" title="Quick jump command palette (Ctrl+K or /)">⌘K Jump</button>
      <button class="btn" id="b-refresh">Refresh</button>
      <button class="btn" id="b-theme">Theme</button>
    </span>
  </div>
  <nav role="tablist" id="tabs">
    <button role="tab" data-tab="finder">1 Find for Me</button>
    <button role="tab" data-tab="evaluate">2 Evaluate My Idea</button>
    <button role="tab" data-tab="scorecard">3 My Scorecard</button>
  </nav>
  <div class="freshbar" id="freshness-bar"><span class="muted">Checking data freshness…</span></div>
  <div class="freshbar muted" id="weather-bar" title="How wild markets are now against four years (history odds, never direction)"></div>
  <div class="calbar" id="cal-bar" aria-label="Upcoming 14-day macro and expiry calendar"></div>
</header>
<main>
  <div id="action-banner"></div>
  <div id="notices"></div>
  <section id="tab-finder" class="tab" role="tabpanel"></section>
  <section id="tab-evaluate" class="tab" role="tabpanel"></section>
  <section id="tab-scorecard" class="tab" role="tabpanel"></section>
</main>
<dialog id="dlg" aria-labelledby="dlg-title"></dialog>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Quick jump palette"></dialog>
<script>
'use strict';
const $ = id => document.getElementById(id);
const S = {
  tab: 'finder',
  assetFilter: 'all',
  finder: null,
  freshness: null,
  actionAlerts: [],
  refreshingData: false,
  evalReq: { symbol:'SPY', asset_class:'auto', direction:'bull', horizon_days:14, risk_usd:150, stop_pct:5, target_pct:'', leverage:'', account_type:'tfsa', vehicle_id:null, source:'my_idea', signal_id:null, refresh_live_quotes:false },
  evalRes: null,
  evalBusy: false,
  evalErr: '',
  evalSeq: 0,
  journal: null,
  calendar: null,
  bookRisk: null,
  bookInput: '',
  bookBusy: false
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
const pct = (x,d=1) => ok(x) ? (x*100).toFixed(d)+'%' : na;
const spct = (x,d=1) => ok(x) ? (x>=0?'+':'')+pct(x,d) : na;
const num = (x,d=2) => ok(x) ? x.toFixed(d) : na;
const sgn = x => !ok(x) ? 'muted' : x>0 ? 'good' : x<0 ? 'bad' : '';
const words = s => esc(String(s??'').replace(/_/g,' '));

async function api(path, body) {
  const opt = body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-Decision-Hub':'1'}, body:JSON.stringify(body)};
  let res;
  try { res = await fetch('/decide/api/' + path, opt); } catch { throw new Error('Server is not answering. Start it with: opt web'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || 'Request failed (' + res.status + ')');
  return data;
}

/* ── Unified Freshness Bar & Urgent Action Banner ─────────────────────── */
function renderFreshness() {
  const el = $('freshness-bar'); if (!el) return;
  const f = S.freshness;
  if (!f) { el.innerHTML = '<span class="muted">Checking data freshness…</span>'; return; }
  const eq = f.equity_ohlcv || {}, ch = f.chain_archive || {}, cr = f.crypto_snapshot || {};
  const dot = st => `<span class="fdot f-${esc(st || 'empty')}"></span>`;
  const eqTxt = eq.last_date ? `${eq.last_date} (${eq.symbols || 0} sym)` : 'empty';
  const chTxt = ch.last_date ? `${ch.last_date} (${ch.symbols || 0} sym)` : 'empty';
  let crTxt = 'not scanned yet';
  if (cr.status === 'refreshing') crTxt = 'refreshing…';
  else if (cr.asof_ms) {
    const mins = ok(cr.age_sec) ? Math.round(cr.age_sec / 60) : 0;
    crTxt = `${mins < 1 ? 'live' : mins + 'm ago'} (${cr.universe_count || 0} coins)`;
  }
  const dis = S.refreshingData ? 'disabled' : '';
  el.innerHTML = `
    <span>${dot(eq.status)}<b>OHLCV:</b> ${esc(eqTxt)}</span>
    <span>${dot(ch.status)}<b>Chains:</b> ${esc(chTxt)}</span>
    <span>${dot(cr.status)}<b>Crypto:</b> ${esc(crTxt)}</span>
    <span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">
      <button type="button" class="btn" data-dref="crypto" ${dis}>${S.refreshingData ? 'Refreshing…' : 'Refresh Crypto'}</button>
      <button type="button" class="btn" data-dref="all" ${dis}>Refresh All</button>
    </span>`;
}

async function loadFreshness() {
  try { S.freshness = await api('freshness'); renderFreshness(); } catch {}
}

async function triggerDataRefresh(target) {
  if (S.refreshingData) return;
  S.refreshingData = true; renderFreshness();
  try {
    const res = await api('refresh', {target});
    if (res && res.freshness) S.freshness = res.freshness;
    $('notices').innerHTML = '';
    if (S.tab === 'finder') await loadFinder();
    else if (S.tab === 'scorecard') await loadJournal();
    else if (S.tab === 'evaluate' && S.evalReq.symbol) await runEvaluate();
  } catch (err) {
    $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`;
  } finally {
    S.refreshingData = false; renderFreshness();
  }
}

function renderActionBanner() {
  const el = $('action-banner'); if (!el) return;
  const urgent = (S.actionAlerts || []).filter(a => a.severity === 'CRITICAL' || a.severity === 'WARN');
  if (!urgent.length) { el.innerHTML = ''; return; }
  const hasCrit = urgent.some(a => a.severity === 'CRITICAL');
  const pills = urgent.slice(0, 5).map(a => `<span class="pill pill-${esc(a.severity)}">${esc(a.symbol)}: ${esc(a.title)}</span>`).join('');
  const extra = urgent.length > 5 ? `<span class="muted">+${urgent.length - 5} more</span>` : '';
  el.innerHTML = `<div class="action-banner ${hasCrit ? '' : 'warn-only'}">
    <b style="color:var(--strong)">Action Required (${urgent.length})</b>
    <span>${pills}${extra}</span>
    <button type="button" class="btn go" style="margin-left:auto" data-tab="scorecard">Manage open positions →</button>
  </div>`;
}

/* ── 14-Day Macro/Expiry Timeline & Cross-Asset Book Risk ─────────────── */
function renderCalendar() {
  const el = $('cal-bar'); if (!el) return;
  const c = S.calendar;
  if (!c) { el.innerHTML = ''; return; }
  const evs = (c.events || []).slice(0, 7);
  const mkt = c.market_vol || null;
  const pills = evs.map(e => {
    const d = Number(e.days_away);
    const when = d <= 0 ? 'TODAY' : `T-${d}d`;
    let extra = '';
    if (e.kind === 'FOMC' && mkt && ok(mkt.fomc_max_prob)) extra = ` · ${Math.round(mkt.fomc_max_prob * 100)}%`;
    const cls = e.category === 'macro' ? 'macro' : 'struct';
    return `<span class="cal-pill ${cls}" title="${esc(e.label)} on ${esc(e.date)}"><b>${esc(when)}</b> ${esc(e.kind)} ${esc(String(e.date).slice(5))}${esc(extra)}</span>`;
  }).join('');
  const chips = [];
  if (mkt && ok(mkt.vix9d) && ok(mkt.vix3m)) {
    const inv = mkt.vix9d > mkt.vix3m;
    chips.push(`<span class="cal-pill ${inv ? 'stress' : ''}" title="CBOE VIX term structure (VIX9D / VIX / VIX3M)">VIX9D/3M ${num(mkt.vix9d,1)}/${num(mkt.vix3m,1)}${inv ? ' INV' : ''}</span>`);
  }
  if (mkt && ok(mkt.hy_oas)) {
    chips.push(`<span class="cal-pill ${mkt.hy_oas >= 5 ? 'stress' : ''}" title="ICE BofA US High Yield OAS">HY OAS ${num(mkt.hy_oas,2)}%</span>`);
  }
  el.innerHTML = `<span class="muted" style="font-weight:700">14d Calendar:</span> ${pills || '<span class="muted">No major macro/expiry prints in next 14d</span>'}${chips.length ? `<span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">${chips.join('')}</span>` : ''}`;
}

async function loadCalendar() {
  try { S.calendar = await api('calendar'); renderCalendar(); } catch {}
}

function parseHoldingsInput(raw) {
  const out = {};
  for (const part of String(raw || '').split(/[,\n;]+/)) {
    const m = part.trim().match(/^([A-Za-z0-9._-]+)\s*[:=]\s*\$?([0-9]+(?:\.[0-9]+)?)$/);
    if (m) out[m[1].toUpperCase()] = +m[2];
  }
  return out;
}

function bookRiskCardHtml() {
  const b = S.bookRisk;
  const presets = `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:10px">
    <form id="f-book-risk" style="display:flex;gap:6px;flex:1 1 260px;flex-wrap:wrap">
      <input name="holdings" value="${esc(S.bookInput)}" placeholder="SPY=5000, QQQ=3000, BTC=2000" style="flex:1 1 210px;padding:4px 8px;background:var(--bg);border:1px solid var(--line);border-radius:3px"/>
      <button type="submit" class="btn go" ${S.bookBusy ? 'disabled' : ''}>${S.bookBusy ? 'Simulating…' : 'Simulate Book'}</button>
    </form>
    <button type="button" class="btn" data-bpreset="SPY=5000, QQQ=3000, BTC=2000">SPY+QQQ+BTC</button>
    <button type="button" class="btn" data-bpreset="SPY=6000, QQQ=4000">ETF Core</button>
    <button type="button" class="btn" data-bpreset="">Desk Default</button>
  </div>`;
  if (!b) return `<div class="c12 box" id="book-risk-card"><h2>Cross-Asset Whole-Book 1-in-20 Bad Week <span class="badge b-muted">DESCRIPTIVE</span></h2>${presets}<p class="muted busy">Loading joint bad-week risk…</p></div>`;
  if (!b.available) return `<div class="c12 box" id="book-risk-card"><h2>Cross-Asset Whole-Book 1-in-20 Bad Week <span class="badge b-muted">DESCRIPTIVE</span></h2>${presets}<p class="muted">${esc(b.reason || 'Unavailable.')}</p></div>`;
  const maxVal = Math.max(b.sum_of_own_usd || 1, b.joint_bad_week_usd || 1, b.stress_bad_week_usd || 1);
  const wPct = v => Math.max(4, Math.min(100, (v / maxVal) * 100)).toFixed(1);
  const palette = ['#58a6ff', '#ffb03b', '#6ccf98', '#ff5a5f', '#c792ea', '#7fdbca'];
  const ownEntries = Object.entries(b.own_bad_week_usd || {}).sort((a, z) => z[1] - a[1]);
  const ownSum = ownEntries.reduce((acc, [, v]) => acc + v, 0) || 1;
  const stackSegs = ownEntries.map(([tk, v], i) => `<div style="width:${(v / ownSum * 100).toFixed(1)}%;background:${palette[i % palette.length]}" title="${esc(tk)}: own bad week ${usd(v)} (${Math.round(v / ownSum * 100)}% of risk sum)"></div>`).join('');
  const leg = ownEntries.map(([tk, v], i) => `<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px"><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${palette[i % palette.length]}"></i><b class="mono">${esc(tk)}</b> <span class="muted">${usd(b.holdings[tk])} (own -${usd(v)})</span></span>`).join('');
  return `<div class="c12 box" id="book-risk-card">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <h2 style="margin:0">Cross-Asset Whole-Book 1-in-20 Bad Week</h2>
      <span class="badge b-muted">DESCRIPTIVE</span>
      <span class="muted mono" style="margin-left:auto;font-size:12px">Total ${usd(b.total_usd)} · as of ${esc(b.asof)} (${b.common_sessions || ''} common sessions)</span>
    </div>
    ${presets}
    <div class="book-bars">
      <div class="bbar-row"><span class="muted">Joint 1-in-20 week</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.joint_bad_week_usd)}%;background:var(--amber)"></div></div><b class="mono" style="text-align:right">-${usd(b.joint_bad_week_usd)} (${pct(b.joint_bad_week_pct,1)})</b></div>
      <div class="bbar-row"><span class="muted">Naive sum of own</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.sum_of_own_usd)}%;background:var(--blue)"></div></div><b class="mono muted" style="text-align:right">-${usd(b.sum_of_own_usd)} (${pct(b.sum_of_own_usd / b.total_usd,1)})</b></div>
      ${ok(b.stress_bad_week_usd) ? `<div class="bbar-row"><span class="bad">Stressed (top 25% vol)</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.stress_bad_week_usd)}%;background:var(--bad)"></div></div><b class="mono bad" style="text-align:right">-${usd(b.stress_bad_week_usd)} (${pct(b.stress_bad_week_pct,1)})</b></div>` : ''}
    </div>
    <div class="bstack">${stackSegs}</div>
    <div style="display:flex;flex-wrap:wrap;gap:6px 14px;margin-bottom:8px">${leg}</div>
    <p class="muted" style="font-size:12px;margin:0">${esc(b.text)}${b.stress_text ? ' ' + esc(b.stress_text) : ''}</p>
  </div>`;
}

async function loadBookRisk(customHoldings) {
  S.bookBusy = true;
  if (S.tab === 'finder' && $('book-risk-card')) { const c = $('book-risk-card'); if (c) c.outerHTML = bookRiskCardHtml(); }
  try {
    S.bookRisk = customHoldings && Object.keys(customHoldings).length
      ? await api('book-risk', {holdings: customHoldings})
      : await api('book-risk');
    if (S.bookRisk && S.bookRisk.available && !S.bookInput && S.bookRisk.holdings) {
      S.bookInput = Object.entries(S.bookRisk.holdings).map(([k, v]) => `${k}=${Math.round(v)}`).join(', ');
    }
  } catch (err) {
    S.bookRisk = {available: false, reason: err.message};
  } finally {
    S.bookBusy = false;
    if (S.tab === 'finder') { const c = $('book-risk-card'); if (c) c.outerHTML = bookRiskCardHtml(); }
  }
}

/* ── Tab 1: Find for Me ───────────────────────────────────────────────── */
function finderCard(it, tierCls) {
  const bCls = tierCls === 't1' ? 'b-green' : tierCls === 't2' ? 'b-amber' : 'b-blue';
  const ep = it.evaluate_params || {};
  const payload = [ep.symbol||it.symbol, ep.asset_class||it.asset_class, ep.direction||it.direction, ep.horizon_days||14, ((ep.stop_pct||0.05)*100).toFixed(1), ep.source||'tier2_confluence', ep.signal_id||it.signal_id||'', ep.account_type||'', ep.vehicle_id||''].join('|');
  return `<div class="item ${tierCls}">
    <div class="top">
      <b style="color:var(--strong)">${esc(it.symbol)}</b>
      <span class="badge ${bCls}">${esc(it.badge)}</span>
      <span class="muted">${esc(it.asset_class)} · ${esc(it.direction)}</span>
      <button class="btn go" data-eval="${esc(payload)}">Evaluate →</button>
    </div>
    <div><b>${esc(it.headline)}</b></div>
    <div class="muted">${esc(it.why)}</div>
    <div class="muted" style="font-size:12px">${esc(it.friction_note)}${it.trigger_note ? ' · <span class="blue">' + esc(it.trigger_note) + '</span>' : ''}</div>
  </div>`;
}

function renderFinder() {
  const d = S.finder;
  const filtBar = `<div class="bar" style="padding:0 0 14px">
    <div class="seg" role="group" aria-label="Asset filter">
      ${[['all','All assets'],['equity','Stocks & Options'],['crypto','Crypto']].map(([k,l]) => `<button type="button" class="${S.assetFilter===k?'on':''}" data-af="${k}">${l}</button>`).join('')}
    </div>
    <span class="muted" style="margin-left:auto">${d ? `Tier 1: ${d.counts.tier1} · Tier 2: ${d.counts.tier2} · On Deck: ${d.counts.tier3}` : 'Loading opportunities…'}</span>
  </div>`;
  if (!d) { $('tab-finder').innerHTML = filtBar + '<p class="muted busy">Scanning cached equity lenses and crypto desk…</p>'; return; }
  const w = d.execution_window || {};
  if (w.window) $('h-win').textContent = 'Options window: ' + String(w.window).replace(/_/g, ' ').toLowerCase();
  const sec = (title, sub, rows, cls, empty) => `<div class="c12"><h2>${title}</h2><p class="muted">${sub}</p>${rows.length ? `<div class="cardset">${rows.map(r => finderCard(r, cls)).join('')}</div>` : `<p class="muted">${empty}</p>`}</div>`;
  $('tab-finder').innerHTML = filtBar + `<div class="grid">
    ${sec('Tier 1 — Tested', 'Only sources whose registered test is VALIDATED or LEAD in the research ledger, on fresh data.', d.tier1_proven, 't1', 'No Tier 1 setups active right now (normal outside rebalance / trend windows).')}
    ${sec('Tier 2 — Unproven', 'Multi-lens or multi-pillar confluence, or a source whose registered test failed. No measured edge — the Pre-Buy Gate keeps these PAPER ONLY.', d.tier2_confluence, 't2', 'No multi-lens confluence setups right now.')}
    ${sec('Tier 3 — On deck (1 trigger away)', 'Wait for timing, liquidity, or confirmation instead of forcing an entry.', d.tier3_on_deck, 't3', 'Nothing on deck right now.')}
    ${bookRiskCardHtml()}
    <div class="c12"><p class="muted">${esc(d.honest_note)}</p></div>
  </div>`;
}

async function loadFinder() {
  try {
    S.finder = await api('finder?asset=' + encodeURIComponent(S.assetFilter));
    if (S.finder.freshness) { S.freshness = S.finder.freshness; renderFreshness(); }
    if (Array.isArray(S.finder.action_alerts)) { S.actionAlerts = S.finder.action_alerts; renderActionBanner(); }
    renderFinder();
  }
  catch (err) { $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`; }
}

/* ── Tab 2: Evaluate My Idea ──────────────────────────────────────────── */
function quoteBadge(src) {
  if (!src) return '';
  if (src === 'live_cboe') return '<span class="badge b-green">LIVE CBOE</span> ';
  if (src === 'archived_chain') return '<span class="badge b-blue">ARCHIVED CHAIN</span> ';
  if (src === 'theoretical_bs') return '<span class="badge b-amber">THEORETICAL BS</span> ';
  return '';
}

function flagShortLabel(fl) {
  const id = String(fl.id || '');
  if (id === 'macro_event') return (fl.events || []).map(e => `${e.kind} ${String(e.date).slice(5)}`).join(' · ') || 'MACRO EVENT';
  if (id === 'structure_event') return (fl.events || []).map(e => e.kind.replace(/_/g, ' ')).join(' · ') || 'OPEX';
  if (id === 'earnings_implied_vs_past') {
    const d = fl.data || {};
    return ok(d.implied_move_pct) ? `EARNINGS ±${(d.implied_move_pct*100).toFixed(1)}% vs ${(d.hist_median_pct*100).toFixed(1)}% med` : 'EARNINGS PRICING';
  }
  if (id === 'news_volume') return `NEWS SPIKE ${ok(fl.data && fl.data.ratio) ? num(fl.data.ratio,1)+'x' : ''}`;
  if (id === 'ex_dividend') return `EX-DIV ${String(fl.date || '').slice(5)}`;
  if (id === 'pdufa') return `PDUFA ${(fl.events && fl.events[0] && fl.events[0].date) ? String(fl.events[0].date).slice(5) : ''}`;
  if (id === 'material_sec_filing') return `SEC ${(fl.filing && fl.filing.kind) || '8-K'}`;
  if (id === 'bellwether_earnings') return `PEER ${(fl.events || []).map(e => e.bellwether).join('/')}`;
  if (id === 'unexplained_event_vol') return `IV INVERTED ${ok(fl.iv_term_ratio) ? num(fl.iv_term_ratio,2)+'x' : ''}`;
  if (id === 'hard_to_borrow') return `HTB ${ok(fl.implied_borrow_ann) ? Math.round(fl.implied_borrow_ann*100)+'%/yr' : ''}`;
  if (id === 'dealer_gex') return ok(fl.net_gex_usd) && fl.net_gex_usd < 0 ? 'NEG GEX (AMPLIFY)' : 'POS GEX (PIN)';
  if (id === 'vix_backwardation') return `VIX INVERTED ${ok(fl.vix_term_ratio) ? num(fl.vix_term_ratio,2)+'x' : ''}`;
  if (id === 'credit_stress') return `HY OAS ${ok(fl.hy_oas) ? num(fl.hy_oas,2)+'%' : ''}`;
  return words(id).toUpperCase();
}

function contextPillsHtml(flags) {
  if (!Array.isArray(flags) || !flags.length) return '';
  return `<div class="ctx-strip">${flags.map(fl => {
    const sev = fl.severity === 'warning' ? 'warning' : (fl.id === 'dealer_gex' || fl.id === 'structure_event' ? 'muted' : 'info');
    return `<span class="ctx-pill ${sev}" title="${esc(fl.text || '')}">${sev === 'warning' ? '▲ ' : '● '}${esc(flagShortLabel(fl))}</span>`;
  }).join('')}</div>`;
}

function renderFanChartSvg(ho) {
  const tape = Array.isArray(ho.tape) ? ho.tape : [];
  const fan = Array.isArray(ho.fan) ? ho.fan : [];
  if (fan.length < 2) return '';
  const W = 640, H = 236, padL = 56, padR = 72, padT = 22, padB = 26;
  const plotW = W - padL - padR, plotH = H - padT - padB;
  const histN = Math.max(0, tape.length - 1);
  const totalSlots = Math.max(2, histN + (fan.length - 1));
  const splitX = padL + (histN / totalSlots) * plotW;
  const xHist = i => padL + (i / totalSlots) * plotW;
  const xFan = i => padL + ((histN + i) / totalSlots) * plotW;

  const vals = [...tape.map(t => t.close), ...fan.flatMap(f => [f.p025, f.p975]), ho.price];
  const tr = ho.trade || null, sp = ho.spread || null;
  if (tr && ok(tr.stop_px)) vals.push(tr.stop_px);
  if (tr && ok(tr.target_px)) vals.push(tr.target_px);
  if (sp && ok(sp.short)) vals.push(sp.short, sp.long);
  const loRaw = Math.min(...vals), hiRaw = Math.max(...vals);
  const margin = Math.max((hiRaw - loRaw) * 0.08, ho.price * 0.01);
  const yMin = loRaw - margin, yMax = hiRaw + margin;
  const yOf = v => padT + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  const poly = (loK, hiK) => {
    const top = fan.map((f, i) => `${xFan(i).toFixed(1)},${yOf(f[hiK]).toFixed(1)}`);
    const bot = fan.slice().reverse().map((f, ri) => `${xFan(fan.length - 1 - ri).toFixed(1)},${yOf(f[loK]).toFixed(1)}`);
    return `${top.join(' ')} ${bot.join(' ')}`;
  };
  const histPath = tape.map((t, i) => `${i === 0 ? 'M' : 'L'}${xHist(i).toFixed(1)},${yOf(t.close).toFixed(1)}`).join(' ');
  const medPath = fan.map((f, i) => `${i === 0 ? 'M' : 'L'}${xFan(i).toFixed(1)},${yOf(f.p50).toFixed(1)}`).join(' ');

  // Horizontal grid + y-axis labels
  const gridTicks = [0, 0.25, 0.5, 0.75, 1].map(frac => {
    const v = yMin + frac * (yMax - yMin), y = yOf(v);
    return `<line x1="${padL}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="var(--line)" stroke-opacity="0.38" stroke-dasharray="2,3"/>` +
           `<text x="${padL - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end">${esc(px(v))}</text>`;
  }).join('');

  // Event vertical ticks inside future horizon (macro + earnings)
  const evDates = [];
  for (const me of (ho.macro_events || [])) evDates.push({date: me.date, label: me.kind, color: 'var(--amber)'});
  if (ho.earnings && ho.earnings.date) evDates.push({date: ho.earnings.date, label: 'EARN', color: 'var(--bad)'});
  const fanStartMs = Date.parse(fan[0].date + 'T00:00:00Z'), fanEndMs = Date.parse(fan[fan.length - 1].date + 'T00:00:00Z');
  const evSvg = evDates.map((ev, idx) => {
    const ms = Date.parse(ev.date + 'T00:00:00Z');
    if (!isFinite(ms) || ms <= fanStartMs || ms > fanEndMs || fanEndMs <= fanStartMs) return '';
    const x = splitX + ((ms - fanStartMs) / (fanEndMs - fanStartMs)) * (W - padR - splitX);
    return `<line x1="${x.toFixed(1)}" y1="${padT}" x2="${x.toFixed(1)}" y2="${H - padB}" stroke="${ev.color}" stroke-dasharray="3,3" stroke-opacity="0.75"/>` +
           `<text x="${x.toFixed(1)}" y="${padT - 5 - (idx % 2) * 9}" text-anchor="middle" fill="${ev.color}" font-size="9.5">${esc(ev.label)}</text>`;
  }).join('');

  // Spread max-loss shading + stop/target/short lines
  let levelsSvg = '';
  const hLine = (val, label, color, dash) => {
    const y = yOf(val);
    return `<line x1="${splitX.toFixed(1)}" y1="${y.toFixed(1)}" x2="${W - padR}" y2="${y.toFixed(1)}" stroke="${color}" stroke-width="1.3" ${dash ? `stroke-dasharray="${dash}"` : ''}/>` +
           `<text x="${W - padR + 5}" y="${(y + 3.5).toFixed(1)}" fill="${color}" font-size="10">${esc(label)}</text>`;
  };
  if (sp && ok(sp.short) && ok(sp.long)) {
    const yS = yOf(sp.short), yL = yOf(sp.long);
    const rectY = sp.kind === 'bull_put' ? yL : padT;
    const rectH = sp.kind === 'bull_put' ? Math.max(0, (H - padB) - yL) : Math.max(0, yL - padT);
    levelsSvg += `<rect x="${splitX.toFixed(1)}" y="${rectY.toFixed(1)}" width="${(W - padR - splitX).toFixed(1)}" height="${rectH.toFixed(1)}" fill="var(--bad)" fill-opacity="0.11"/>`;
    levelsSvg += hLine(sp.short, `SHORT ${sp.short}`, 'var(--amber)', '4,3');
    levelsSvg += hLine(sp.long, `LONG ${sp.long}`, 'var(--bad)', '2,2');
  }
  if (tr && ok(tr.stop_px)) levelsSvg += hLine(tr.stop_px, `STOP ${px(tr.stop_px)}`, 'var(--bad)', '4,3');
  if (tr && ok(tr.target_px)) levelsSvg += hLine(tr.target_px, `TGT ${px(tr.target_px)}`, 'var(--good)', '4,3');

  const lastFan = fan[fan.length - 1];
  const endLabels = `<text x="${W - padR + 5}" y="${(yOf(lastFan.p90) + 3).toFixed(1)}" fill="var(--amber)" font-size="9.5">80% ${esc(px(lastFan.p90))}</text>` +
                    `<text x="${W - padR + 5}" y="${(yOf(lastFan.p10) + 3).toFixed(1)}" fill="var(--amber)" font-size="9.5">80% ${esc(px(lastFan.p10))}</text>`;

  return `<div class="fan-wrap">
    <svg viewBox="0 0 ${W} ${H}" role="img" aria-label="Historical price tape flowing into GARCH probability cone">
      ${gridTicks}
      <polygon points="${poly('p025', 'p975')}" fill="var(--amber)" fill-opacity="0.11"/>
      <polygon points="${poly('p10', 'p90')}" fill="var(--amber)" fill-opacity="0.20"/>
      <polygon points="${poly('p25', 'p75')}" fill="var(--good)" fill-opacity="0.22"/>
      ${evSvg}
      <line x1="${splitX.toFixed(1)}" y1="${padT}" x2="${splitX.toFixed(1)}" y2="${H - padB}" stroke="var(--line)" stroke-width="1.2"/>
      ${histPath ? `<path d="${histPath}" fill="none" stroke="var(--blue)" stroke-width="1.8"/>` : ''}
      <path d="${medPath}" fill="none" stroke="var(--strong)" stroke-width="1.3" stroke-dasharray="4,3"/>
      ${levelsSvg}
      ${endLabels}
      <circle cx="${splitX.toFixed(1)}" cy="${yOf(ho.price).toFixed(1)}" r="3.6" fill="var(--amber)" stroke="var(--bg)" stroke-width="1.3"/>
      <text x="${padL}" y="${H - 6}" font-size="10">${esc(tape.length ? tape[0].date : '')}</text>
      <text x="${splitX.toFixed(1)}" y="${H - 6}" text-anchor="middle" fill="var(--strong)" font-size="10">TODAY ${esc(px(ho.price))}</text>
      <text x="${W - padR}" y="${H - 6}" text-anchor="end" font-size="10">${esc(ho.end_date)}</text>
    </svg>
    <div class="fan-leg">
      <span><i style="background:var(--blue);height:2px"></i>Last ${tape.length}d price</span>
      <span><i style="background:rgba(108,207,152,.42)"></i>50% core</span>
      <span><i style="background:rgba(255,176,59,.36)"></i>80% range</span>
      <span><i style="background:rgba(255,176,59,.18)"></i>95% outer tail</span>
    </div>
  </div>`;
}

function renderIvTermSvg(exps) {
  const pts = (exps || []).filter(r => ok(r.dte) && ok(r.atm_iv) && r.atm_iv > 0).slice(0, 8);
  if (pts.length < 2) return '';
  const W = 280, H = 58, pL = 34, pR = 14, pT = 10, pB = 16;
  const xMin = pts[0].dte, xMax = Math.max(pts[pts.length - 1].dte, xMin + 1);
  const ivs = pts.map(p => p.atm_iv);
  const yMin = Math.min(...ivs) * 0.92, yMax = Math.max(...ivs) * 1.08 + 1e-4;
  const xOf = d => pL + ((d - xMin) / (xMax - xMin)) * (W - pL - pR);
  const yOf = v => pT + (1 - (v - yMin) / (yMax - yMin)) * (H - pT - pB);
  const inverted = pts[0].atm_iv > pts[pts.length - 1].atm_iv * 1.05;
  const col = inverted ? 'var(--bad)' : 'var(--good)';
  const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.dte).toFixed(1)},${yOf(p.atm_iv).toFixed(1)}`).join(' ');
  const dots = pts.map(p => `<circle cx="${xOf(p.dte).toFixed(1)}" cy="${yOf(p.atm_iv).toFixed(1)}" r="2.6" fill="${col}"/>`).join('');
  return `<div style="display:flex;align-items:center;gap:10px;margin:6px 0 8px;padding:6px 10px;background:var(--bg);border:1px solid var(--line);border-radius:4px">
    <svg viewBox="0 0 ${W} ${H}" style="width:240px;max-width:100%;height:auto;flex-shrink:0" role="img" aria-label="ATM IV term structure sparkline">
      <path d="${path}" fill="none" stroke="${col}" stroke-width="1.8"/>
      ${dots}
      <text x="2" y="${pT + 6}" font-size="9">${(yMax * 100).toFixed(0)}%</text>
      <text x="2" y="${H - pB}" font-size="9">${(yMin * 100).toFixed(0)}%</text>
      <text x="${pL}" y="${H - 3}" font-size="9">${pts[0].dte}d</text>
      <text x="${W - pR}" y="${H - 3}" text-anchor="end" font-size="9">${pts[pts.length - 1].dte}d</text>
    </svg>
    <div style="font-size:11.5px"><b style="color:${col}">${inverted ? 'Inverted Term Structure' : 'Normal Term Structure'}</b><div class="muted">${pts[0].dte}d ATM ${(pts[0].atm_iv*100).toFixed(1)}% → ${pts[pts.length-1].dte}d ${(pts[pts.length-1].atm_iv*100).toFixed(1)}%</div></div>
  </div>`;
}

function historyOddsHtml(ho) {
  if (!ho) return '';
  if (!ho.available) return `<div class="c6 box"><h2>History odds <span class="badge b-muted">UNAVAILABLE</span></h2><p class="muted">${esc(ho.reason || '')}</p></div>`;
  const ev = ho.evidence || {}, b = ev.label === 'checked' ? 'b-green' : ev.label === 'failed' ? 'b-amber' : 'b-muted';
  const rows = [['1 in 2', ho.range['50']], ['4 in 5', ho.range['80']], ['19 in 20', ho.range['95']]]
    .map(([l, r]) => `<tr><td>${l}</td><td class="n">${px(r[0])}</td><td class="n">${px(r[1])}</td></tr>`).join('');
  const sp = ho.spread, tr = ho.trade;
  const kp = [];
  if (tr) kp.push(['Stop touched', pct(tr.p_stop_touched,0)], ['Target first', ok(tr.p_target_first) ? pct(tr.p_target_first,0) : na]);
  if (sp) kp.push(['Short strike touched', pct(sp.p_touch_short,0)], ['Spread loses (past breakeven)', ok(sp.p_loss) ? pct(sp.p_loss,0) : na], ['Maximum loss', pct(sp.p_max_loss,1)]);
  kp.push(['1-in-20 bad week', pct(ho.bad_week.long,1)]);
  if (ho.sizing && ok(ho.sizing.max_position_usd)) kp.push(['Position for your budget', usd(ho.sizing.max_position_usd)]);
  const stopVal = S.evalReq.stop_pct || 5;
  const sliderHtml = `<div class="slider-row">
    <span class="muted">What-if stop distance:</span>
    <input type="range" id="ev-stop-slider" min="1" max="25" step="0.5" value="${esc(stopVal)}"/>
    <b class="mono" id="ev-stop-val">${num(stopVal,1)}%</b>
    <span class="muted" style="font-size:11px">(noise floor ${ho.noise_stop ? pct(ho.noise_stop.long,1) : na})</span>
  </div>`;
  const linesHtml = (ho.lines || []).map(l => `<li class="${String(l).startsWith('Warning') ? 'bad' : ''}" style="margin-bottom:5px">${esc(l)}</li>`).join('');
  return `<div class="c6 box">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">History odds: how far and how fast</h2>
      <span class="badge ${b}">${esc((ev.label || '').toUpperCase())}</span>
    </div>
    ${contextPillsHtml(ho.context_flags)}
    ${renderFanChartSvg(ho)}
    ${sliderHtml}
    <div class="kpis">${kp.map(([k, v]) => `<div class="kpi"><span>${esc(k)}</span><b>${v}</b></div>`).join('')}</div>
    <div class="scroll"><table><thead><tr><th>Ends ${esc(ho.end_date)}</th><th class="n">Low</th><th class="n">High</th></tr></thead><tbody>${rows}</tbody></table></div>
    <details style="margin-top:8px"><summary class="muted" style="cursor:pointer;font-size:12px">Plain-English read (${(ho.lines || []).length} notes)</summary>
      <ul style="margin:6px 0;padding-left:18px;font-size:12.5px">${linesHtml}</ul>
    </details>
    <p class="muted" style="font-size:11.5px;margin-top:8px">Paper only. ${esc(ho.price_note || '')} ${esc(ev.result_doc || '')}${ho.earnings_problem ? ' · ' + esc(ho.earnings_problem) : ''}</p></div>`;
}
function marketOddsHtml(mo) {
  if (!mo) return '';
  const iv = mo.iv_surface || {};
  const exps = mo.expirations || [];
  const expTbl = exps.length
    ? `<div class="scroll" style="margin-top:10px"><table><thead><tr><th>Expiry</th><th class="n">DTE</th><th class="n">ATM IV</th><th class="n">25Δ Skew</th><th class="n">Med Spread</th><th>SVI Fit</th><th>Event / Earnings</th></tr></thead><tbody>
      ${exps.map(r => {
        const isTgt = mo.target_expiration && r.expiration === mo.target_expiration;
        const evCell = r.earnings_inflated
          ? `<span class="badge b-amber">INFLATED</span> <span class="muted" style="font-size:11px">${esc(r.inflation_reason || '')}</span>`
          : (r.contains_earnings ? '<span class="muted">Post-earnings</span>' : '<span class="muted">clean</span>');
        const sviCell = r.svi_available
          ? `<span class="good">SVI ${ok(r.svi_fit_quality) ? num(r.svi_fit_quality,2) : ''}</span>`
          : '<span class="muted">unavail</span>';
        return `<tr${isTgt ? ' style="background:color-mix(in srgb,var(--amber) 9%,transparent)"' : ''}>
          <td><b>${esc(r.expiration)}</b>${isTgt ? ' <span class="badge b-blue">horizon</span>' : ''}</td>
          <td class="n">${r.dte}d</td>
          <td class="n">${ok(r.atm_iv) ? pct(r.atm_iv,1) : na}</td>
          <td class="n">${ok(r.skew_25d_vp) ? (r.skew_25d_vp >= 0 ? '+' : '') + num(r.skew_25d_vp,1) + ' vp' : na}</td>
          <td class="n">${ok(r.median_spread_bps) ? num(r.median_spread_bps,0) + ' bps' : na}</td>
          <td>${sviCell}</td>
          <td>${evCell}</td>
        </tr>`;
      }).join('')}
      </tbody></table></div>`
    : '';

  if (!mo.available) {
    return `<div class="c6 box">
      <h2>Market-Implied Outcome Distribution (SVI) <span class="badge b-muted">UNAVAILABLE</span></h2>
      <div class="honest-bar">${esc(mo.honest_label || '')}</div>
      <p class="warn">${esc(mo.unavailable_reason || 'Real two-sided quotes do not support SVI fitting (never fabricated).')}</p>
      ${renderIvTermSvg(exps)}
      ${iv.term_structure_read ? `<p class="muted">${esc(iv.term_structure_read)}</p>` : ''}
      ${expTbl}
    </div>`;
  }

  const od = mo.odds || {};
  const ivCls = iv.iv_regime === 'RICH' ? 'b-amber' : iv.iv_regime === 'CHEAP' ? 'b-green' : 'b-blue';
  const r50 = Array.isArray(mo.range_50) ? `${px(mo.range_50[0])} – ${px(mo.range_50[1])}` : na;
  const c1s = Array.isArray(mo.cone_1sigma) ? `${px(mo.cone_1sigma[0])} – ${px(mo.cone_1sigma[1])}` : na;
  const skewTxt = ok(iv.skew_25d_vp) ? `${iv.skew_25d_vp >= 0 ? '+' : ''}${num(iv.skew_25d_vp,1)} vp` : na;
  const ivRvTxt = ok(iv.atm_iv) && ok(iv.rv20) ? `${pct(iv.atm_iv,1)} / ${pct(iv.rv20,1)} (${ok(iv.iv_rv_ratio) ? num(iv.iv_rv_ratio,2) + 'x' : na})` : na;
  return `<div class="c6 box">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <h2 style="margin:0">Market-Implied Outcome Distribution (SVI)</h2>
      <span class="badge b-blue">${esc(mo.target_expiration)} (${mo.target_dte} DTE)</span>
      <span class="badge ${ivCls}">IV ${esc(iv.iv_regime || 'N/A')}</span>
      <span class="muted" style="margin-left:auto;font-size:12px">SVI fit ${ok(mo.fit_quality) ? num(mo.fit_quality,2) : na} · ${mo.smile_strikes_used || 0} OTM strikes · ${esc(words(mo.quote_source || ''))}</span>
    </div>
    <div class="honest-bar"><b>Honest label:</b> ${esc(mo.honest_label || '')}</div>
    ${renderIvTermSvg(exps)}
    <div class="kpis">
      <div class="kpi"><span>Most probable price (mode)</span><b>${px(mo.mode_px)}</b></div>
      <div class="kpi"><span>Median implied price</span><b>${px(mo.median_px)}</b></div>
      <div class="kpi"><span>50% probability range</span><b>${esc(r50)}</b></div>
      <div class="kpi"><span>1σ cone (68% range)</span><b>${esc(c1s)}</b></div>
      <div class="kpi"><span>Breakeven odds (SVI)</span><b class="${ok(od.p_breakeven) && od.p_breakeven >= 0.45 ? 'good' : 'amber'}">${pct(od.p_breakeven,1)}</b></div>
      <div class="kpi"><span>Target / Stop odds (exp)</span><b>${ok(od.p_target) ? pct(od.p_target,1) : na} / ${ok(od.p_stop) ? pct(od.p_stop,1) : na}</b></div>
      <div class="kpi"><span>IV vs RV20</span><b>${esc(ivRvTxt)}</b></div>
      <div class="kpi"><span>25Δ Put−Call Skew</span><b>${esc(skewTxt)}</b></div>
    </div>
    <div class="muted" style="font-size:12px;display:grid;gap:3px">
      ${mo.horizon_match_note ? `<div>• ${esc(mo.horizon_match_note)}</div>` : ''}
      ${iv.iv_read ? `<div>• <b>IV vs RV20:</b> ${esc(iv.iv_read)}</div>` : ''}
      ${iv.skew_read ? `<div>• <b>Skew:</b> ${esc(iv.skew_read)}</div>` : ''}
      ${iv.term_structure_read ? `<div>• <b>Term structure:</b> ${esc(iv.term_structure_read)}</div>` : ''}
      ${od.stop_note ? `<div>• ${esc(od.stop_note)}</div>` : ''}
    </div>
    ${expTbl}
  </div>`;
}

function chainRankingHtml(cr, selectedId) {
  if (!cr || !cr.available) return '';
  const sw = cr.scan_window || {};
  const cards = (cr.ranked || []).map(r => {
    const on = r.vehicle_id === selectedId;
    const isTop = r.rank === 1;
    const sb = r.score_breakdown || {};
    const sviP = sb.svi_breakeven_odds && ok(sb.svi_breakeven_odds.points)
      ? `${num(sb.svi_breakeven_odds.points,1)}/20`
      : 'n/a (re-norm)';
    const metaParts = [];
    if (ok(r.delta)) metaParts.push(`Δ ${num(r.delta,2)}`);
    if (ok(r.spread_bps)) metaParts.push(`spread ${num(r.spread_bps,0)} bps`);
    if (ok(r.open_interest)) metaParts.push(`OI ${Math.round(r.open_interest).toLocaleString('en-US')}`);
    if (ok(r.svi_breakeven_prob)) metaParts.push(`SVI BE ${pct(r.svi_breakeven_prob,1)}`);
    const warnTag = r.over_budget ? '<span class="badge b-red">OVER BUDGET</span> ' : r.earnings_inflated ? '<span class="badge b-amber">EVENT IV</span> ' : '';
    return `<div class="rcard ${isTop ? 'rank1' : ''} ${on ? 'on' : ''}" data-veh="${esc(r.vehicle_id)}">
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        <span class="badge ${isTop ? 'b-green' : 'b-blue'}">${esc(r.role)}</span>
        ${warnTag}${quoteBadge(r.quote_source)}
        <span class="score-pill">${num(r.score_total,1)} / 100</span>
      </div>
      <div><b style="color:var(--strong)">${esc(r.name)}</b></div>
      <div class="muted" style="font-size:12px">Max loss ${usd(r.max_loss_usd,0)} · Drag ${num(r.cost_drag_pct,1)}% · Chop ${susd(r.chop_loss_usd,0)} · +1σ/Tgt ${susd(r.target_or_1sd_pnl_usd,0)} · BE ${px(r.breakeven_px)}</div>
      ${metaParts.length ? `<div class="muted" style="font-size:11px">${esc(metaParts.join(' · '))}</div>` : ''}
      <div class="score-line">
        <span>Exec ${sb.execution_friction ? num(sb.execution_friction.points,1) : na}/25</span>
        <span>Payoff ${sb.payoff_efficiency ? num(sb.payoff_efficiency.points,1) : na}/25</span>
        <span>IV ${sb.iv_term_value ? num(sb.iv_term_value.points,1) : na}/20</span>
        <span>SVI ${esc(sviP)}</span>
        <span>Fit ${sb.budget_account_fit ? num(sb.budget_account_fit.points,1) : na}/10</span>
      </div>
    </div>`;
  }).join('');

  const whyHtml = (cr.why_winner_won || []).length
    ? `<div class="why-box"><b style="color:var(--strong)">Why #1 won</b><ul>${cr.why_winner_won.map(w => `<li>${esc(w)}</li>`).join('')}</ul></div>`
    : '';
  const rejHtml = (cr.rejections || []).length
    ? `<div class="why-box"><b style="color:var(--strong)">Why rejected expiries &amp; strikes were skipped</b><ul>${cr.rejections.map(r => `<li><b>${esc(r.label)} (${r.count}):</b> ${esc(r.detail)}</li>`).join('')}</ul></div>`
    : '<div class="why-box"><b style="color:var(--strong)">Rejections</b><p class="muted" style="margin-top:4px">No contracts rejected.</p></div>';

  return `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Contracts Ranked by Structure Score (untested)</h2>
      <span class="muted" style="font-size:12px">Scanned ${sw.single_scanned || 0} single-leg + ${sw.spreads_scanned || 0} spreads (${sw.min_dte || 21}–${sw.max_dte || 180} DTE, ${num(sw.min_abs_delta||0.2,2)}–${num(sw.max_abs_delta||0.8,2)}Δ) · Click any card to update Payoff Matrix, Gate, Ladder &amp; Ticket</span>
    </div>
    <div class="rcards">${cards}</div>
    <div class="two">${whyHtml}${rejHtml}</div>
    <p class="muted" style="margin-top:8px;font-size:12px">${esc(cr.honest_note || '')}</p>
  </div>`;
}

function cryptoRankingHtml(crk, selectedId) {
  if (!crk || !crk.ranked) return '';
  const why = crk.best_structure_why || {};
  const cards = (crk.ranked || []).map(r => {
    const on = r.available && r.vehicle_id === selectedId;
    const isTop = r.rank === 1;
    const cls = !r.available ? 'unavail' : (isTop ? 'rank1' : '');
    const badge = !r.available
      ? '<span class="badge b-muted">UNAVAILABLE</span>'
      : (isTop ? '<span class="badge b-green">#1 BEST STRUCTURE</span>' : `<span class="badge b-blue">RANK #${r.rank}</span>`);
    const body = !r.available
      ? `<div class="muted" style="font-size:12px">${esc(r.unavailable_reason || 'Unavailable.')}</div>`
      : `<div class="muted" style="font-size:12px">Capital ${usd(r.capital_required_usd,0)} · Max loss ${usd(r.max_loss_usd,0)} · BE ${px(r.breakeven_px)} (${spct(r.breakeven_move_frac,2)})</div>
         ${r.vehicle_id === 'hl_perp' ? `<div class="muted" style="font-size:11px">Liq ${ok(r.liq_px) ? px(r.liq_px) : 'none'} (${ok(r.stop_to_liq_ratio) ? num(r.stop_to_liq_ratio,1) + 'x stop' : na}) · Funding ${r.funding_is_tailwind ? 'earns +' : 'costs -'}${usd(Math.abs(r.funding_usd || 0),2)}</div>` : ''}
         ${(r.pros || []).slice(0,2).map(p => `<div class="good" style="font-size:11px">+ ${esc(p)}</div>`).join('')}
         ${(r.cons || []).slice(0,1).map(c => `<div class="warn" style="font-size:11px">− ${esc(c)}</div>`).join('')}`;
    return `<div class="rcard ${cls} ${on ? 'on' : ''}" ${r.available ? `data-veh="${esc(r.vehicle_id)}"` : ''}>
      <div style="display:flex;align-items:center;gap:6px;flex-wrap:wrap">
        ${badge}
        ${ok(r.score_total) ? `<span class="score-pill">${num(r.score_total,1)} / 100</span>` : ''}
      </div>
      <div><b style="color:var(--strong)">${esc(r.name)}</b></div>
      ${body}
    </div>`;
  }).join('');

  return `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Best Structure &amp; Why (${esc(crk.venue || 'Hyperliquid')} · Paper-Only)</h2>
      <span class="muted" style="font-size:12px">Click any available structure card to switch the Payoff Matrix, Gate &amp; Ticket</span>
    </div>
    <div class="rcards">${cards}</div>
    <div class="why-box">
      <b style="color:var(--strong)">${esc(why.headline || 'Best Structure & Why')}</b>
      <ul>
        <li><b>Maker ALO limit placement:</b> ${esc(why.maker_alo_placement || '')}</li>
        <li><b>L2 wall / stop-sweep clearance:</b> ${esc(why.l2_clearance || '')}</li>
        <li><b>Funding drag (exact hold window):</b> ${esc(why.funding_drag || '')}</li>
        <li><b>Exact breakeven move hurdle:</b> ${esc(why.breakeven_hurdle || '')}</li>
      </ul>
    </div>
    <p class="muted" style="margin-top:8px;font-size:12px">${esc(crk.paper_only_note || '')}</p>
  </div>`;
}

function scenarioMatrixHtml(sc, selectedId) {
  const v = (sc.vehicles || []).find(x => x.id === selectedId) || (sc.vehicles || [])[0];
  if (!v) return '<p class="muted">No vehicles available.</p>';
  const cards = (sc.vehicles || []).map(x => {
    const on = x.id === v.id;
    const rec = x.id === sc.recommended_id ? '<span class="badge b-green">recommended</span> ' : '';
    const blk = x.tfsa_blocked ? '<span class="badge b-red">TAXABLE ONLY</span> ' : x.liq_trap ? '<span class="badge b-red">LIQ TRAP</span> ' : '';
    const qb = quoteBadge(x.quote_source);
    let qMeta = '';
    if (ok(x.bid) && ok(x.ask)) {
      const oiTxt = ok(x.open_interest) ? ` · OI ${Math.round(x.open_interest).toLocaleString('en-US')}` : '';
      const spTxt = ok(x.spread_bps) ? ` · ${num(x.spread_bps,0)} bps` : '';
      qMeta = `<div class="muted" style="font-size:11px;margin-top:2px">Quote ${px(x.bid)} / ${px(x.ask)}${esc(spTxt)}${esc(oiTxt)}</div>`;
    }
    return `<div class="vcard ${on?'on':''} ${x.tfsa_blocked?'blk':''}" data-veh="${esc(x.id)}">
      <div>${rec}${blk}${qb}<b style="color:var(--strong)">${esc(x.name)}</b></div>
      <div class="muted" style="margin-top:4px">Max loss ${usd(x.max_loss_usd,0)} · Cost drag ${num(x.cost_drag_pct,1)}% · Chop ${susd(x.chop_loss_usd,0)} · +1σ ${susd(x.right_1sd_usd,0)}</div>
      ${qMeta}
      <div class="muted" style="font-size:12px;margin-top:3px">${esc(x.tfsa_note || x.summary)}</div>
    </div>`;
  }).join('');

  const cellBg = val => {
    const ref = Math.max(v.max_loss_usd || 100, 1);
    const ratio = Math.max(-1, Math.min(1, val / ref));
    if (ratio >= 0.05) return `color-mix(in srgb,var(--good) ${(10 + ratio * 30).toFixed(0)}%,var(--bg))`;
    if (ratio <= -0.05) return `color-mix(in srgb,var(--bad-fill) ${(18 + Math.abs(ratio) * 55).toFixed(0)}%,var(--bg))`;
    return 'var(--bg)';
  };

  const thead = `<tr><th>Time \\ Path</th>${sc.columns.map(c => `<th>${esc(c.label)}<br/><span class="muted">${px(c.price)} (${spct(c.move_frac,1)})</span></th>`).join('')}</tr>`;
  const tbody = sc.checkpoints.map((ck, ri) => `<tr><td><b>${esc(ck.label)}</b></td>${v.grid[ri].map(val => `<td style="background:${cellBg(val)}" class="${sgn(val)}"><b>${susd(val,0)}</b></td>`).join('')}</tr>`).join('');
  return `<div class="vtabs">${cards}</div><div class="scroll"><table class="mx"><thead>${thead}</thead><tbody>${tbody}</tbody></table></div>
    <p class="muted" style="margin-top:8px">Selected: <b>${esc(v.name)}</b> · Capital needed ${usd(v.capital_required_usd,0)} · Breakeven ${px(v.breakeven_px)} (${spct(v.breakeven_move_frac,2)}). Click another vehicle card above to compare its chop vs move payoff.</p>`;
}

function paintEvalResult() {
  const el = $('ev-out'); if (!el) return;
  if (S.evalErr) { el.innerHTML = `<div class="notice bad">${esc(S.evalErr)}</div>`; return; }
  const d = S.evalRes;
  if (!d) { el.innerHTML = `<p class="muted ${S.evalBusy?'busy':''}">${S.evalBusy ? 'Building Steelman/Red-Team, 5x3 Payoff Matrix, Historical Analogues and Pre-Buy Gate…' : 'Enter any stock ticker or crypto coin above and press Evaluate.'}</p>`; return; }

  const g = d.gate, wp = g.walk_away_plan, sr = d.steelman_redteam, an = d.analogues;
  const lad = g.walk_away_ladder || null, tkt = g.order_ticket || null, heat = g.portfolio_heat || null, tilt = g.tilt_status || null;
  const ps = d.portfolio_stress || null;
  const vBadge = g.verdict === 'PROCEED' ? 'b-green' : g.verdict === 'PASS' ? 'b-red' : 'b-amber';

  const tiltHtml = (tilt && tilt.triggered)
    ? `<div class="notice bad" style="margin:10px 0 0"><b>TILT / COOLDOWN CIRCUIT BREAKER (${esc(tilt.severity || 'WARN')}):</b> ${esc(tilt.reason || 'Recent discipline or drawdown breached cooldown threshold.')} Paper practice remains open; pause real-money scaling until process stabilizes.</div>`
    : '';

  const stageBtn = d.asset_class === 'crypto'
    ? '<button type="button" class="btn" id="b-stage-crypto">Stage on Crypto Paper Book</button>'
    : '';

  const heatKpi = heat && ok(heat.projected_heat_pct)
    ? `<div class="kpi"><span>Total portfolio heat</span><b class="${heat.projected_heat_pct > (heat.max_heat_pct || 0.08) ? 'bad' : ''}">${pct(heat.projected_heat_pct,1)} / ${pct(heat.max_heat_pct,0)}</b></div>`
    : '';
  const shockVal = ps && ok(ps.shock_m10_equity_pct) ? ps.shock_m10_equity_pct : null;
  const shockKpi = shockVal !== null
    ? `<div class="kpi"><span>${d.asset_class === 'crypto' ? 'BTC -10% shock' : 'SPY -10% shock'}</span><b class="${shockVal <= -0.10 ? 'bad' : 'warn'}">${spct(shockVal,1)}</b></div>`
    : '';
  const brokerKpi = d.asset_class === 'equity' && d.broker
    ? `<div class="kpi"><span>Broker / Option fee</span><b>${esc(d.broker)} (${usd(d.commission_per_contract,2)}/ct)</b></div>`
    : '';

  const ladderHtml = (lad && lad.available)
    ? `<div class="ladder">
        <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;margin-bottom:4px">
          <b style="color:var(--strong)">3-Step Walk-Away Limit Ladder</b>
          <span class="muted">calibrated k=${ok(lad.calibrated_k) ? num(lad.calibrated_k,2) : na} · ${esc(words(lad.quote_source || ''))}</span>
        </div>
        <div class="good">1. ${esc(lad.step1_label || '')}</div>
        <div class="warn">2. ${esc(lad.step2_label || '')}</div>
        <div class="bad">3. ${esc(lad.abort_label || '')}</div>
      </div>`
    : '';

  const ticketHtml = (tkt && tkt.plain_text)
    ? `<div style="margin-top:10px">
        <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
          <b style="color:var(--strong)">${tkt.mode === 'PAPER' ? 'Paper Ticket — not for real money' : 'Copyable Broker Order Ticket'} (${esc(tkt.venue || '')})</b>
          <button type="button" class="btn" id="b-copy-ticket">Copy ticket</button>
          <span id="copy-msg" class="muted" role="status"></span>
        </div>
        <pre class="ticket" id="ticket-pre">${esc(tkt.plain_text)}</pre>
      </div>`
    : '';

  const gateHtml = `<div class="c12 box">
    <div class="vbanner ${esc(g.verdict)}">
      <span class="badge ${vBadge}">${esc(words(g.verdict))}</span>
      <b style="color:var(--strong)">${esc(g.headline)}</b>
      <span style="margin-left:auto;display:flex;gap:8px;flex-wrap:wrap">
        <a class="btn" href="${esc(d.deep_link)}">Open deep desk</a>
        ${stageBtn}
        <button class="btn go" id="b-log-decision">Log decision to journal</button>
      </span>
    </div>
    ${tiltHtml}
    <div class="checks">${g.checks.map(c => `<div class="chk ${esc(c.status)}">
      <div style="display:flex;justify-content:space-between;gap:8px"><b>${esc(c.label)}</b><span class="badge b-${esc(c.status)}">${esc(c.status)}</span></div>
      <div style="color:var(--strong);margin:3px 0">${esc(c.headline)}</div>
      <div class="muted" style="font-size:12px">${esc(c.detail)}</div>
    </div>`).join('')}</div>
    <div class="kpis">
      <div class="kpi"><span>Spot / Entry ref</span><b>${px(d.spot_px)}</b></div>
      <div class="kpi"><span>Walk-away limit</span><b>${px(wp.walk_away_limit_px)}</b></div>
      <div class="kpi"><span>Invalidation stop</span><b class="warn">${px(wp.invalidation_stop_px)}</b></div>
      <div class="kpi"><span>Exit date</span><b>${esc(wp.exit_date)}</b></div>
      <div class="kpi"><span>Pre-accepted max loss</span><b class="bad">${usd(wp.max_loss_usd,0)}</b></div>
      <div class="kpi"><span>20d realized vol</span><b>${pct(d.rv20,0)}</b></div>
      ${heatKpi}${shockKpi}${brokerKpi}
    </div>
    <p class="muted">${esc(wp.rule)}</p>
    ${ladderHtml}
    ${ticketHtml}
  </div>`;

  const srHtml = `<div class="c6 box"><h2>Steelman — strongest case FOR ${esc(d.direction)}</h2>
    ${(sr.for_side||[]).map(f => `<div class="fact"><div>${esc(f.text)}</div><span class="muted" style="font-size:11px">${esc(f.source)} · ${words(f.tag)}</span></div>`).join('')}</div>
    <div class="c6 box"><h2>Red-Team — strongest case AGAINST ${esc(d.direction)}</h2>
    ${(sr.against_side||[]).map(f => `<div class="fact"><div>${esc(f.text)}</div><span class="muted" style="font-size:11px">${esc(f.source)} · ${words(f.tag)}</span></div>`).join('')}</div>`;

  const qNote = d.asset_class === 'equity' && d.quote_source
    ? ` <span class="muted" style="font-weight:400">(${esc(words(d.quote_source))}${d.quote_as_of ? ' · ' + esc(d.quote_as_of) : ''})</span>`
    : '';
  const scHtml = `<div class="c12 box"><h2>5-Scenario × 3-Timeframe Dollar Payoff Matrix${qNote}</h2>${scenarioMatrixHtml(d.scenarios, d.selected_vehicle_id)}</div>`;

  let anHtml = '';
  if (an && an.available) {
    const sm = an.summary;
    anHtml = `<div class="c12 box"><h2>Historical analogues — closest ${an.n_found} past regimes</h2>
      <div class="kpis">
        <div class="kpi"><span>Directional hit rate</span><b>${pct(sm.favorable_hit_rate,0)}</b></div>
        <div class="kpi"><span>Median favorable return</span><b class="${sgn(sm.median_favorable_ret)}">${spct(sm.median_favorable_ret,1)}</b></div>
        <div class="kpi"><span>10th / 90th return</span><b>${spct(sm.p10_ret,1)} / ${spct(sm.p90_ret,1)}</b></div>
        <div class="kpi"><span>Stop-wick rate</span><b class="${ok(sm.stop_wick_rate)&&sm.stop_wick_rate>=0.45?'warn':''}">${pct(sm.stop_wick_rate,0)}</b></div>
        <div class="kpi"><span>Median MFE / MAE</span><b>${pct(sm.median_mfe,1)} / -${pct(sm.median_mae,1)}</b></div>
      </div>
      <div class="scroll"><table><thead><tr><th>Past date</th><th class="n">Similarity</th><th class="n">20d ret then</th><th class="n">Vol then</th><th class="n">Forward ret</th><th class="n">MFE</th><th class="n">MAE</th><th>Stop wicked?</th></tr></thead><tbody>
      ${an.analogues.map(a => `<tr><td>${esc(a.date)}</td><td class="n">${pct(a.similarity,0)}</td><td class="n">${spct(a.state.ret20,1)}</td><td class="n">${pct(a.state.rv20,0)}</td><td class="n ${sgn(a.favorable_ret)}"><b>${spct(a.horizon_ret,1)}</b></td><td class="n good">${pct(a.mfe_frac,1)}</td><td class="n warn">-${pct(a.mae_frac,1)}</td><td>${a.stop_hit===null?na:a.stop_hit?'<span class="warn">yes</span>':'<span class="good">no</span>'}</td></tr>`).join('')}
      </tbody></table></div><p class="muted" style="margin-top:8px">${esc(an.honest_note)}</p></div>`;
  } else {
    anHtml = `<div class="c12 box"><h2>Historical analogues</h2><p class="muted">${esc((an && an.reason) || 'Unavailable.')}</p></div>`;
  }

  let crHtml = '';
  if (d.crypto_summary) {
    const cs = d.crypto_summary, mc = cs.mc_zero_drift, rq = cs.required_edge;
    const ob = d.orderbook || null;
    let obSub = '';
    if (ob && ob.available) {
      const haz = ob.hazards || [];
      const hazBox = haz.length
        ? `<div class="notice bad" style="margin:8px 0">${haz.map(h => `<div><b>[${esc(words(h.code))}] ${esc(h.title)}:</b> ${esc(h.detail)}</div>`).join('')}</div>`
        : '<p class="good" style="margin:6px 0">L2 book check: no stop-sweep, target-stall, spoof-wall, or air-pocket hazards detected.</p>';
      const aloBox = ob.maker_alo_suggestion
        ? `<div class="notice" style="margin:6px 0"><b>Maker ALO placement:</b> ${esc(ob.maker_alo_suggestion.note || '')}</div>`
        : '';
      obSub = `${hazBox}${aloBox}<p class="muted" style="font-size:12px">${esc(ob.honest_note || '')}</p>`;
    }
    crHtml = `<div class="c12 box"><h2>Crypto Trade Lab &amp; L2 Order Book snapshot</h2>
      <div class="kpis">
        <div class="kpi"><span>MC zero-drift Target / Stop</span><b>${pct(mc.p_target,0)} / ${pct(mc.p_stop,0)}</b></div>
        <div class="kpi"><span>MC zero-drift EV</span><b class="${sgn(mc.ev_usd)}">${susd(mc.ev_usd,2)}</b></div>
        <div class="kpi"><span>Zero-EV drift hurdle</span><b>${ok(rq.breakeven_favorable_drift_pct)?spct(rq.breakeven_favorable_drift_pct,2):na}</b></div>
        <div class="kpi"><span>30d beta to BTC</span><b>${ok(cs.btc_beta)?num(cs.btc_beta,2):na}</b></div>
      </div>
      ${obSub}
      ${(cs.mirror_highlights||[]).map(h => `<p class="muted">• ${esc(h)}</p>`).join('')}
      <p style="margin-top:6px"><a class="btn" href="/crypto#tab=trade">Open full Crypto Trade Lab →</a></p></div>`;
  }

  const ho = d.history_odds || {};
  const warnCount = Array.isArray(ho.context_flags) ? ho.context_flags.filter(x => x.severity === 'warning').length : 0;
  const stripHtml = `<div class="c12 eval-strip">
    <b class="mono" style="font-size:15px;color:var(--strong)">${esc(d.symbol)} ${px(d.spot_px)}</b>
    <span class="badge ${vBadge}">${esc(words(g.verdict))}</span>
    <span class="muted">${esc(d.direction)} · ${esc(d.horizon_days)}d · ${esc(d.account_type || 'tfsa').toUpperCase()}</span>
    ${ho.bad_week ? `<span class="mono muted">1-in-20 week: <b class="warn">-${pct(ho.bad_week.long,1)}</b></span>` : ''}
    ${warnCount ? `<span class="badge b-red">${warnCount} alert${warnCount === 1 ? '' : 's'}</span>` : '<span class="badge b-green">0 alerts</span>'}
    <span class="muted" style="margin-left:auto;font-size:11.5px">Press <span class="kbd">Ctrl+K</span> to switch symbol</span>
  </div>`;

  const labs = d.labels || [];
  const cntChecked = labs.filter(l => l.status === 'checked').length;
  const cntFailed = labs.filter(l => l.status === 'failed').length;
  const cntUnchk = labs.filter(l => l.status === 'unchecked').length;
  const trustHtml = d.asset_class === 'equity' && labs.length ? `<div class="c12"><details class="trust-drawer"><summary>
    <span>How far to trust these numbers</span>
    <span class="badge b-green">${cntChecked} CHECKED</span>
    <span class="badge b-amber">${cntFailed} FAILED</span>
    <span class="badge b-muted">${cntUnchk} UNCHECKED</span>
    <span class="muted" style="margin-left:auto;font-weight:400;font-size:12px">Click to expand full audit table</span>
  </summary>
    <div class="scroll" style="margin-top:10px"><table><thead><tr><th>Number</th><th>Status</th><th>Why</th></tr></thead><tbody>${labs.map(l => `<tr><td>${esc(l.name)}</td><td><span class="badge ${l.status==='checked'?'b-green':l.status==='failed'?'b-amber':'b-muted'}">${esc(l.badge)}</span></td><td class="muted">${esc(l.text)}</td></tr>`).join('')}</tbody></table></div></details></div>` : '';
  const moHtml = d.asset_class === 'equity' ? historyOddsHtml(d.history_odds) + marketOddsHtml(d.market_odds) + trustHtml : '';
  const rkHtml = d.asset_class === 'equity' ? chainRankingHtml(d.chain_ranking, d.selected_vehicle_id) : cryptoRankingHtml(d.crypto_structure_ranking, d.selected_vehicle_id);
  el.innerHTML = `<div class="grid">${stripHtml}${gateHtml}${moHtml}${rkHtml}${srHtml}${scHtml}${anHtml}${crHtml}</div>`;
}

function renderEvaluate() {
  if (!$('ev-shell')) {
    const r = S.evalReq;
    $('tab-evaluate').innerHTML = `<div id="ev-shell">
      <div class="box" style="margin-bottom:18px">
        <div style="display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;margin-bottom:10px">
          <b style="color:var(--strong)">Evaluate My Idea</b>
          ${['SPY','QQQ','NVDA','AMD','BTC','ETH','SOL','HYPE'].map(s => `<button type="button" class="btn" data-qsym="${s}">${s}</button>`).join('')}
          <span id="ev-status" class="muted" style="margin-left:auto" role="status"></span>
        </div>
        <form id="ev-form" class="form-row">
          <label class="f">Symbol<input name="symbol" value="${esc(r.symbol)}" required placeholder="SPY, NVDA, BTC…"/></label>
          <label class="f">Asset<select name="asset_class"><option value="auto">Auto-detect</option><option value="equity">Stock / Options</option><option value="crypto">Crypto</option></select></label>
          <label class="f">Direction<select name="direction"><option value="bull">Bull / Long</option><option value="bear">Bear / Short</option></select></label>
          <label class="f">Horizon (days)<input name="horizon_days" type="number" min="1" max="365" step="1" value="${r.horizon_days}"/></label>
          <label class="f">Max Risk ($)<input name="risk_usd" type="number" min="25" step="25" value="${r.risk_usd}"/></label>
          <label class="f">Stop (%)<input name="stop_pct" type="number" min="0.5" max="50" step="0.5" value="${r.stop_pct}"/></label>
          <label class="f">Target (%, opt)<input name="target_pct" type="number" min="1" max="200" step="1" placeholder="auto" value="${esc(r.target_pct)}"/></label>
          <label class="f">Account<select name="account_type"><option value="tfsa">TFSA (no spreads/short)</option><option value="taxable">Taxable</option></select></label>
          <label class="chk-inline" style="height:31px"><input type="checkbox" name="refresh_live_quotes" ${r.refresh_live_quotes ? 'checked' : ''}/> Live CBOE quotes</label>
          <button class="btn go" style="height:31px">Evaluate</button>
        </form>
      </div>
      <div id="ev-out"></div>
    </div>`;
  }
  syncEvalForm();
  paintEvalResult();
}

function syncEvalForm() {
  const f = $('ev-form'); if (!f) return;
  const r = S.evalReq;
  f.symbol.value = r.symbol; f.asset_class.value = r.asset_class; f.direction.value = r.direction;
  f.horizon_days.value = r.horizon_days; f.risk_usd.value = r.risk_usd; f.stop_pct.value = r.stop_pct;
  f.target_pct.value = r.target_pct; f.account_type.value = r.account_type;
  if (f.refresh_live_quotes) f.refresh_live_quotes.checked = !!r.refresh_live_quotes;
}

async function runEvaluate() {
  const seq = ++S.evalSeq;
  S.evalBusy = true; S.evalErr = '';
  const st = $('ev-status'); if (st) { st.textContent = 'Evaluating…'; st.className = 'muted busy'; }
  paintEvalResult();
  const r = S.evalReq;
  try {
    const res = await api('evaluate', {
      symbol: r.symbol, asset_class: r.asset_class, direction: r.direction,
      horizon_days: +r.horizon_days || 14, risk_usd: +r.risk_usd || 150,
      stop_pct: (+r.stop_pct || 5) / 100,
      target_pct: r.target_pct ? (+r.target_pct / 100) : null,
      leverage: r.leverage ? +r.leverage : null,
      account_type: r.account_type,
      vehicle_id: r.vehicle_id,
      refresh_live_quotes: !!r.refresh_live_quotes,
      signal_id: r.signal_id || null
    });
    if (seq !== S.evalSeq) return;
    S.evalRes = res; S.evalBusy = false; S.evalErr = '';
    if (st) { st.textContent = `${res.symbol} @ ${px(res.spot_px)}`; st.className = 'muted'; }
    paintEvalResult();
  } catch (err) {
    if (seq !== S.evalSeq) return;
    S.evalBusy = false; S.evalErr = err.message; S.evalRes = null;
    if (st) { st.textContent = 'Error'; st.className = 'bad'; }
    paintEvalResult();
  }
}

/* ── Tab 3: My Scorecard & Journal ────────────────────────────────────── */
function breakdownTable(title, rows) {
  if (!rows || !rows.length) return `<div class="c6 box"><h3>${esc(title)}</h3><p class="muted">No closed decisions yet.</p></div>`;
  return `<div class="c6 box"><h3>${esc(title)}</h3><div class="scroll"><table><thead><tr><th>Bucket</th><th class="n">N</th><th class="n">Win %</th><th class="n">Avg R</th><th class="n">PF</th><th class="n">PnL</th><th class="n">Process</th></tr></thead><tbody>
  ${rows.map(r => `<tr><td>${words(r.key)}</td><td class="n">${r.n}</td><td class="n">${pct(r.win_rate,0)}</td><td class="n ${sgn(r.avg_r)}">${ok(r.avg_r)?num(r.avg_r,2)+'R':na}</td><td class="n">${num(r.profit_factor,2)}</td><td class="n ${sgn(r.total_pnl_usd)}">${susd(r.total_pnl_usd,0)}</td><td class="n">${ok(r.avg_process_pct)?num(r.avg_process_pct,0)+'%':na}</td></tr>`).join('')}
  </tbody></table></div></div>`;
}

function renderScorecard() {
  const j = S.journal;
  if (!j) { $('tab-scorecard').innerHTML = '<p class="muted busy">Loading personal scorecard…</p>'; return; }
  const sc = j.scorecard, ov = sc.overall, pr = sc.process, cal = sc.calibration;
  const ps = sc.proof_sprint || null, tilt = sc.tilt_status || null;

  const tiltCard = (tilt && tilt.triggered)
    ? `<div class="c12"><div class="notice bad"><b>TILT / COOLDOWN CIRCUIT BREAKER (${esc(tilt.severity || 'WARN')}):</b> ${esc(tilt.reason || '')}</div></div>`
    : '';

  let sprintCard = '';
  if (ps) {
    const sbCls = ps.status === 'READY_TO_SCALE' ? 'b-green' : ps.status === 'PROCESS_REPAIR' ? 'b-red' : 'b-amber';
    const bestSrc = ps.best_source ? `${words(ps.best_source.key)} (${num(ps.best_source.avg_r,2)}R, n=${ps.best_source.n}${ps.best_source.provisional ? ', prov.' : ''})` : 'need closed trades';
    const bestVeh = ps.best_vehicle ? `${words(ps.best_vehicle.key)} (${num(ps.best_vehicle.avg_r,2)}R, n=${ps.best_vehicle.n}${ps.best_vehicle.provisional ? ', prov.' : ''})` : 'need closed trades';
    sprintCard = `<div class="c12 box">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
        <h2 style="margin:0">30-Trade Paper Proof Sprint</h2>
        <span class="badge ${sbCls}">${esc(words(ps.status))}</span>
        <span class="muted" style="margin-left:auto">${ps.closed_trades} / ${ps.target_trades} closed (${ps.paper_closed_trades || 0} paper · ${ps.live_closed_trades || 0} live)</span>
      </div>
      <div class="pbar"><div class="pfill ${ps.ready_to_scale ? 'done' : ''}" style="width:${Math.min(100, Math.max(0, ps.progress_pct || 0)).toFixed(1)}%"></div></div>
      <div class="kpis">
        <div class="kpi"><span>Sprint progress</span><b>${ps.closed_trades} / ${ps.target_trades}</b></div>
        <div class="kpi"><span>Avg Process vs ${num(ps.target_process_pct,0)}%</span><b class="${ps.process_ready ? 'good' : 'amber'}">${ok(ps.avg_process_pct) ? num(ps.avg_process_pct,0) + '%' : na}</b></div>
        <div class="kpi"><span>Net realized R</span><b class="${sgn(ps.net_realized_r)}">${ok(ps.net_realized_r) ? (ps.net_realized_r>=0?'+':'') + num(ps.net_realized_r,2) + 'R' : na}</b></div>
        <div class="kpi"><span>Best Source</span><b>${esc(bestSrc)}</b></div>
        <div class="kpi"><span>Best Vehicle</span><b>${esc(bestVeh)}</b></div>
      </div>
      <p class="muted">${esc(ps.summary || '')}</p>
    </div>`;
  }

  const openAlerts = j.action_alerts || [];
  const openRowsHtml = !j.open.length
    ? '<p class="muted">No open journal entries. Evaluate an idea and click "Log decision to journal" before buying.</p>'
    : `<div class="scroll"><table><thead><tr><th>Symbol</th><th>Vehicle</th><th class="n">Entry</th><th class="n">Live Mark</th><th class="n">Unrealized $</th><th class="n">Live R</th><th class="n">% to Stop</th><th class="n">Days Left</th><th>Action Required</th><th></th></tr></thead><tbody>
      ${j.open.map(r => {
        const pills = (r.alerts || []).map(a => `<span class="pill pill-${esc(a.severity)}" title="${esc(a.detail || '')}">${esc(a.title)}</span>`).join('') || '<span class="muted">ok</span>';
        const dStop = ok(r.dist_to_stop_pct) ? spct(r.dist_to_stop_pct, 1) : na;
        const dCls = ok(r.dist_to_stop_pct) && r.dist_to_stop_pct <= 0.015 ? 'bad' : '';
        const dExit = ok(r.days_to_exit) ? `${r.days_to_exit}d` : na;
        const closeMarkBtn = ok(r.mark_px) && ok(r.unrealized_usd)
          ? `<button class="btn go" data-jclose-mark="${r.id}">Close at Mark</button> `
          : '';
        return `<tr>
          <td><b>${esc(r.symbol)}</b> <span class="muted">${esc(r.direction)} · ${esc(r.mode || 'paper')}</span><br/><span class="muted" style="font-size:11px">${esc(r.thesis)}</span></td>
          <td>${words(r.vehicle)}<br/><span class="muted" style="font-size:11px">risk ${usd(r.max_risk_usd,0)}</span></td>
          <td class="n">${px(r.entry_px)}</td>
          <td class="n">${ok(r.mark_px) ? px(r.mark_px) : na}<br/><span class="muted" style="font-size:11px">${esc(r.mark_as_of || '')}</span></td>
          <td class="n ${sgn(r.unrealized_usd)}"><b>${ok(r.unrealized_usd) ? susd(r.unrealized_usd, 2) : na}</b></td>
          <td class="n ${sgn(r.live_r)}">${ok(r.live_r) ? (r.live_r>=0?'+':'') + num(r.live_r, 2) + 'R' : na}</td>
          <td class="n ${dCls}">${dStop}</td>
          <td class="n ${ok(r.days_to_exit) && r.days_to_exit <= 0 ? 'warn' : ''}">${dExit}</td>
          <td>${pills}</td>
          <td class="n" style="white-space:nowrap">${closeMarkBtn}<button class="btn" data-jclose="${r.id}">Close</button></td>
        </tr>`;
      }).join('')}
      </tbody></table></div>`;

  $('tab-scorecard').innerHTML = `<div class="grid">
    ${tiltCard}
    ${sprintCard}
    <div class="c12 box">
      <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:8px">
        <h2 style="margin:0">Manage what I own — Open decisions (${j.open.length})</h2>
        <span class="muted">${openAlerts.length ? openAlerts.length + ' active alert(s)' : 'No urgent alerts'}</span>
        <button type="button" class="btn" id="b-notify-preview" style="margin-left:auto">Preview / Send Alerts</button>
      </div>
      ${openRowsHtml}
    </div>
    <div class="c12 box"><h2>Personal process &amp; edge scorecard</h2>
      <div class="kpis">
        <div class="kpi"><span>Open / Closed</span><b>${sc.open_count} / ${sc.closed_count}</b></div>
        <div class="kpi"><span>Avg Process Score</span><b class="${ok(pr.avg_all_pct)&&pr.avg_all_pct>=75?'good':'amber'}">${ok(pr.avg_all_pct)?num(pr.avg_all_pct,0)+'%':na}</b></div>
        <div class="kpi"><span>Disciplined losses</span><b>${pr.disciplined_losses}</b></div>
        <div class="kpi"><span>Win rate / Avg R</span><b>${pct(ov.win_rate,0)} / ${ok(ov.avg_r)?num(ov.avg_r,2)+'R':na}</b></div>
        <div class="kpi"><span>Total PnL</span><b class="${sgn(ov.total_pnl_usd)}">${susd(ov.total_pnl_usd,2)}</b></div>
        <div class="kpi"><span>Your Brier / Market</span><b>${ok(cal.user_brier)?num(cal.user_brier,3):na} / ${ok(cal.market_brier)?num(cal.market_brier,3):'0.250'}</b></div>
      </div>
      <p class="muted">${esc(cal.note)} (${cal.n_calibrated}/${cal.min_n} calibrated predictions logged.)</p>
    </div>
    ${breakdownTable('By Source (System vs Your Idea)', sc.by_source)}
    ${breakdownTable('By Conviction (1 / 2 / 3)', sc.by_conviction)}
    ${breakdownTable('By Thesis Tag', sc.by_thesis_tag)}
    ${breakdownTable('By Vehicle', sc.by_vehicle)}
    <div class="c12 box"><h2>Closed decisions (${j.closed.length})</h2>${!j.closed.length ? '<p class="muted">Closed decisions and lessons appear here.</p>' : `<div class="scroll"><table><thead><tr><th>Symbol</th><th>Vehicle</th><th>Source</th><th class="n">PnL</th><th class="n">R</th><th class="n">Process</th><th>Lesson</th></tr></thead><tbody>
      ${j.closed.map(r => `<tr><td><b>${esc(r.symbol)}</b> <span class="muted">${esc(r.direction)}</span></td><td>${words(r.vehicle)}</td><td>${words(r.source)}</td><td class="n ${sgn(r.pnl_usd)}">${susd(r.pnl_usd,2)}</td><td class="n ${sgn(r.r_multiple)}">${ok(r.r_multiple)?num(r.r_multiple,2)+'R':na}</td><td class="n"><b>${ok(r.process_score_pct)?num(r.process_score_pct,0)+'%':na}</b></td><td>${esc(r.lesson || r.thesis)}</td></tr>`).join('')}
      </tbody></table></div>`}</div>
  </div>`;
}

async function loadJournal() {
  try {
    S.journal = await api('journal');
    if (Array.isArray(S.journal.action_alerts)) { S.actionAlerts = S.journal.action_alerts; renderActionBanner(); }
    renderScorecard();
  }
  catch (err) { $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`; }
}

/* ── Modals (Log, Close, Stage Crypto, Alert Preview) ─────────────────── */
function openDlg(html) { const d = $('dlg'); d.innerHTML = `<div class="dlg">${html}</div>`; if (!d.open) d.showModal(); }

function openLogModal() {
  const d = S.evalRes; if (!d) return;
  const g = d.gate, wp = g.walk_away_plan;
  openDlg(`<header><h2 id="dlg-title">Log ${esc(d.symbol)} ${esc(d.direction)} decision</h2><button class="btn" data-x>Close</button></header>
    <p class="muted">Pre-commit your thesis, conviction, and optional probability estimate before placing the order.</p>
    <form id="f-jlog">
      <label class="f" style="margin-bottom:10px">One-sentence thesis (required)<textarea name="thesis" rows="2" required placeholder="Why this direction and why now?"></textarea></label>
      <div class="two">
        <label class="f">Source<select name="source"><option value="my_idea" ${S.evalReq.source==='my_idea'?'selected':''}>My own idea</option><option value="tier1_proven" ${S.evalReq.source==='tier1_proven'?'selected':''}>System Tier 1 (Proven)</option><option value="tier2_confluence" ${S.evalReq.source==='tier2_confluence'?'selected':''}>System Tier 2 (Confluence)</option></select></label>
        <label class="f">Thesis tag<select name="thesis_tag"><option value="trend">Trend</option><option value="pullback">Pullback</option><option value="catalyst">Catalyst</option><option value="carry">Carry</option><option value="skew_vol">Skew / Vol</option><option value="mean_reversion">Mean reversion</option><option value="value">Value</option><option value="hedge">Hedge</option><option value="other">Other</option></select></label>
        <label class="f">Conviction<select name="conviction"><option value="1">1 — Exploratory</option><option value="2" selected>2 — Solid setup</option><option value="3">3 — High conviction</option></select></label>
        <label class="f">Mode<select name="mode"><option value="paper">Paper</option><option value="live">Live</option></select></label>
        <label class="f">Your win prob % (optional, for Brier score)<input name="user_win_pct" type="number" min="1" max="99" step="1" placeholder="${ok(d.market_win_prob_ref)?Math.round(d.market_win_prob_ref*100):'50'}" title="${esc(d.market_win_prob_note||'')}"/><span class="muted" style="font-size:11px">${esc(d.market_win_prob_note||'')}</span></label>
        <label class="f">Max risk ($)<input name="max_risk_usd" type="number" step="any" required value="${num(wp.max_loss_usd,2)}"/></label>
      </div>
      <div style="margin-top:14px"><button class="btn go">Commit to journal</button></div>
      <p class="err" id="dlg-err" role="alert"></p>
    </form>`);
}

function openCloseModal(id, useMark) {
  const row = (S.journal && S.journal.open || []).find(r => r.id === id); if (!row) return;
  const prePnl = useMark && ok(row.unrealized_usd) ? row.unrealized_usd.toFixed(2) : '';
  const prePx = useMark && ok(row.mark_px) ? String(row.mark_px) : '';
  const markHint = useMark && ok(row.mark_px)
    ? `<p class="good">Pre-filled from live mark ${px(row.mark_px)} (${susd(row.unrealized_usd,2)}). Check your 4 process boxes and add a 1-line lesson.</p>`
    : '';
  openDlg(`<header><h2 id="dlg-title">Close &amp; grade ${esc(row.symbol)} ${esc(row.direction)}</h2><button class="btn" data-x>Close</button></header>
    <p class="muted">Thesis: ${esc(row.thesis)}</p>
    ${markHint}
    <form id="f-jclose" data-id="${row.id}">
      <div class="two">
        <label class="f">Realized PnL ($)<input name="pnl_usd" type="number" step="any" required value="${esc(prePnl)}" placeholder="+120 or -95"/></label>
        <label class="f">Exit price (optional)<input name="exit_px" type="number" step="any" value="${esc(prePx)}"/></label>
      </div>
      <div style="margin:10px 0;display:grid;gap:6px">
        <label><input type="checkbox" name="used_limit" checked/> Used a disciplined limit order (+20 process)</label>
        <label><input type="checkbox" name="honored_stop" checked/> Honored my pre-committed stop / max loss (+20 process)</label>
        <label><input type="checkbox" name="honored_time" checked/> Honored my exit date / clock (+20 process)</label>
        <label><input type="checkbox" name="chased_fomo"/> Chased price or entered on FOMO (-25 process)</label>
      </div>
      <label class="f">One-line lesson<input name="lesson" maxlength="300" placeholder="What would you repeat or change next time?"/></label>
      <div style="margin-top:14px"><button class="btn go">Save close &amp; score</button></div>
      <p class="err" id="dlg-err" role="alert"></p>
    </form>`);
}

async function stageCryptoFromEval() {
  const d = S.evalRes; if (!d || d.asset_class !== 'crypto') return;
  const wp = d.gate.walk_away_plan;
  const veh = (d.scenarios && d.scenarios.vehicles || []).find(v => v.id === d.selected_vehicle_id) || {};
  openDlg('<header><h2 id="dlg-title">Staging on Crypto Paper Book…</h2><button class="btn" data-x>Close</button></header><p class="muted busy">Running Crypto Desk sizing &amp; risk gates…</p>');
  try {
    const res = await api('stage-crypto', {
      symbol: d.symbol,
      direction: d.direction,
      stop_px: wp.invalidation_stop_px,
      target_px: wp.target_px,
      horizon_days: S.evalReq.horizon_days || 3,
      leverage: ok(veh.leverage) ? veh.leverage : (S.evalReq.leverage || null),
      order_mode: 'maker_alo'
    });
    const t = res.ticket || {};
    const gates = t.gates || [];
    const gatesHtml = gates.length
      ? `<div class="notice bad"><b>Crypto Desk gates:</b> ${gates.map(x => esc(words(x))).join(' · ')}</div>`
      : '<p class="good">All Crypto Desk sizing &amp; risk gates passed.</p>';
    openDlg(`<header><h2 id="dlg-title">Staged ${esc(t.coin || d.symbol)} ${esc(t.side || '')} on Crypto Paper Book</h2><button class="btn" data-x>Close</button></header>
      ${gatesHtml}
      <div class="kpis">
        <div class="kpi"><span>Entry / Stop</span><b>${px(t.entry_px)} / ${px(t.stop_px)}</b></div>
        <div class="kpi"><span>Notional / Lev</span><b>${usd(t.notional_usd,0)} @ ${num(t.leverage,2)}x</b></div>
        <div class="kpi"><span>Risk USD</span><b>${usd(t.risk_usd,2)}</b></div>
        <div class="kpi"><span>Liquidation</span><b class="bad">${ok(t.liq_px) ? px(t.liq_px) : 'none'}</b></div>
      </div>
      <p class="muted">Writes only to the Desk paper book (never touches locked shadow/call research books).</p>
      <form id="f-stage-open" data-tid="${esc(t.ticket_id || '')}">
        ${gates.length ? '<label class="f" style="margin-bottom:10px">Override reason (required when a gate triggered)<input name="reason" required minlength="4" placeholder="Why open despite gate warning?"/></label>' : ''}
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
          <button class="btn go">Open on Crypto Paper Book</button>
          <a class="btn" href="/crypto#tab=book">View Crypto Paper Book</a>
        </div>
        <p class="err" id="dlg-err" role="alert"></p>
      </form>`);
  } catch (err) {
    openDlg(`<header><h2 id="dlg-title">Stage failed</h2><button class="btn" data-x>Close</button></header><p class="err">${esc(err.message)}</p>`);
  }
}

async function openAlertPreviewModal() {
  openDlg('<header><h2 id="dlg-title">Open-Position Alerts</h2><button class="btn" data-x>Close</button></header><p class="muted busy">Formatting alerts…</p>');
  try {
    const res = await api('journal/notify', {dry_run: true});
    const chans = res.channels || [];
    const chanTxt = chans.length ? `Configured channels: ${chans.join(', ')}` : 'No Discord/Telegram webhooks configured in .env yet.';
    openDlg(`<header><h2 id="dlg-title">Open-Position Alerts Preview (${res.alert_count || 0})</h2><button class="btn" data-x>Close</button></header>
      <p class="muted">${esc(chanTxt)}</p>
      ${res.message ? `<pre class="ticket">${esc(res.message)}</pre>` : '<p class="muted">No active open-position alerts to send.</p>'}
      <div style="display:flex;gap:8px;margin-top:12px">
        <button type="button" class="btn go" id="b-notify-send" ${(!res.alert_count || !chans.length) ? 'disabled' : ''}>Send to Webhook now</button>
        <span id="notify-res" class="muted" role="status"></span>
      </div>
      <p class="err" id="dlg-err" role="alert"></p>`);
  } catch (err) {
    openDlg(`<header><h2 id="dlg-title">Alert preview failed</h2><button class="btn" data-x>Close</button></header><p class="err">${esc(err.message)}</p>`);
  }
}

/* ── Navigation & Events ──────────────────────────────────────────────── */
function show(tab) {
  S.tab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === tab));
  try { localStorage.setItem('decision-hub-tab', tab); } catch {}
  if (tab === 'finder') { renderFinder(); if (!S.finder) loadFinder(); }
  else if (tab === 'evaluate') renderEvaluate();
  else if (tab === 'scorecard') { renderScorecard(); loadJournal(); }
}

document.addEventListener('click', async e => {
  const t = e.target.closest('button,a,.vcard,.rcard'); if (!t) return;
  const ds = t.dataset;
  if (ds.tab) show(ds.tab);
  else if (ds.dref) triggerDataRefresh(ds.dref);
  else if (ds.af) { S.assetFilter = ds.af; S.finder = null; renderFinder(); loadFinder(); }
  else if (ds.eval) {
    const [sym, ac, dir, hd, sp, src, sig, acct, vid] = ds.eval.split('|');
    S.evalReq = {...S.evalReq, symbol:sym, asset_class:ac||'auto', direction:dir||'bull', horizon_days:+hd||14, stop_pct:+sp||5, account_type:acct||S.evalReq.account_type, vehicle_id:vid||null, source:src||'tier2_confluence', signal_id:sig||null};
    show('evaluate'); runEvaluate();
  }
  else if (ds.qsym) { S.evalReq = {...S.evalReq, symbol:ds.qsym, asset_class:'auto', vehicle_id:null, source:'my_idea', signal_id:null}; syncEvalForm(); runEvaluate(); }
  else if (ds.veh) { S.evalReq.vehicle_id = ds.veh; runEvaluate(); }
  else if (t.id === 'b-log-decision') openLogModal();
  else if (t.id === 'b-stage-crypto') stageCryptoFromEval();
  else if (t.id === 'b-copy-ticket') {
    const pre = $('ticket-pre');
    if (pre && navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(pre.textContent || ''); const m = $('copy-msg'); if (m) m.textContent = 'Copied!'; }
      catch { const m = $('copy-msg'); if (m) m.textContent = 'Select & copy manually.'; }
    }
  }
  else if (t.id === 'b-notify-preview') openAlertPreviewModal();
  else if (t.id === 'b-notify-send') {
    t.disabled = true;
    try {
      const r = await api('journal/notify', {dry_run: false});
      const m = $('notify-res'); if (m) m.textContent = r.sent ? `Sent to ${(r.sent_channels || []).join(', ')}` : (r.reason || 'Not sent');
    } catch (err) { const er = $('dlg-err'); if (er) er.textContent = err.message; }
  }
  else if (ds.jcloseMark) openCloseModal(+ds.jcloseMark, true);
  else if (ds.jclose) openCloseModal(+ds.jclose, false);
  else if ('x' in ds) $('dlg').close();
  else if (t.id === 'b-cmd') openCmdPalette();
  else if (ds.bpreset !== undefined) {
    S.bookInput = ds.bpreset;
    loadBookRisk(parseHoldingsInput(ds.bpreset));
  }
  else if (ds.cmdrun) { $('cmd-dlg').close(); executeCommand(ds.cmdrun); }
  else if (t.id === 'b-refresh') { loadFreshness(); loadCalendar(); if (S.tab==='finder') { loadFinder(); loadBookRisk(parseHoldingsInput(S.bookInput)); } else if (S.tab==='evaluate' && S.evalReq.symbol) runEvaluate(); else loadJournal(); }
});

document.addEventListener('input', e => {
  if (e.target && e.target.id === 'ev-stop-slider') {
    const v = $('ev-stop-val'); if (v) v.textContent = num(+e.target.value, 1) + '%';
  } else if (e.target && e.target.id === 'cmd-input') {
    paintCmdList(e.target.value);
  }
});

document.addEventListener('change', e => {
  if (e.target && e.target.id === 'ev-stop-slider') {
    S.evalReq.stop_pct = +e.target.value || 5;
    syncEvalForm();
    runEvaluate();
  }
});

document.addEventListener('submit', async e => {
  e.preventDefault(); const f = e.target;
  if (f.id === 'f-book-risk') {
    const raw = String(new FormData(f).get('holdings') || '').trim();
    S.bookInput = raw;
    loadBookRisk(parseHoldingsInput(raw));
  } else if (f.id === 'ev-form') {
    const fd = new FormData(f), v = Object.fromEntries(fd);
    const sym = v.symbol.trim().toUpperCase();
    const changedIdea = sym !== S.evalReq.symbol || v.asset_class !== S.evalReq.asset_class || v.direction !== S.evalReq.direction;
    S.evalReq = {...S.evalReq, symbol:sym, asset_class:v.asset_class, direction:v.direction, horizon_days:+v.horizon_days||14, risk_usd:+v.risk_usd||150, stop_pct:+v.stop_pct||5, target_pct:v.target_pct||'', account_type:v.account_type, refresh_live_quotes:fd.has('refresh_live_quotes'), vehicle_id:null, ...(changedIdea ? {signal_id:null, source:'my_idea'} : {})};
    runEvaluate();
  } else if (f.id === 'f-jlog') {
    const d = S.evalRes; if (!d) return;
    const v = Object.fromEntries(new FormData(f)), wp = d.gate.walk_away_plan;
    try {
      await api('journal/log', {
        asset_class:d.asset_class, symbol:d.symbol, direction:d.direction, vehicle:d.selected_vehicle_id,
        source:v.source, thesis_tag:v.thesis_tag, conviction:+v.conviction, thesis:v.thesis,
        entry_px:d.spot_px, stop_px:wp.invalidation_stop_px, target_px:wp.target_px, exit_date:wp.exit_date,
        max_risk_usd:+v.max_risk_usd, mode:v.mode, gate_verdict:d.gate.verdict, gate_pass_count:d.gate.pass_count,
        user_win_prob:v.user_win_pct ? (+v.user_win_pct / 100) : null, market_win_prob:d.market_win_prob_ref
      });
      $('dlg').close(); show('scorecard');
    } catch (err) { $('dlg-err').textContent = err.message; }
  } else if (f.id === 'f-jclose') {
    const fd = new FormData(f);
    try {
      await api('journal/close', {
        id:+f.dataset.id, pnl_usd:+fd.get('pnl_usd'), exit_px:fd.get('exit_px') ? +fd.get('exit_px') : null,
        used_limit:fd.has('used_limit'), honored_stop:fd.has('honored_stop'), honored_time:fd.has('honored_time'),
        chased_fomo:fd.has('chased_fomo'), lesson:String(fd.get('lesson') || '')
      });
      $('dlg').close(); loadJournal();
    } catch (err) { $('dlg-err').textContent = err.message; }
  } else if (f.id === 'f-stage-open') {
    const fd = new FormData(f);
    try {
      const r = await api('stage-crypto/open', {ticket_id:f.dataset.tid, reason:String(fd.get('reason') || '')});
      openDlg(`<header><h2 id="dlg-title">Opened on Crypto Paper Book</h2><button class="btn" data-x>Close</button></header>
        <p class="good">Paper position #${esc(r.position_id)} is now open on the Crypto Desk paper book.</p>
        <p style="margin-top:10px"><a class="btn go" href="/crypto#tab=book">Open Crypto Paper Book →</a></p>`);
    } catch (err) { $('dlg-err').textContent = err.message; }
  }
});

/* ── Global Ctrl+K Command Palette ────────────────────────────────────── */
const CMD_DEFAULTS = [
  {q:'NVDA 30d', desc:'Evaluate NVDA bull 30-day odds & contracts'},
  {q:'SPY 30d', desc:'Evaluate SPY broader-market odds & spreads'},
  {q:'QQQ 14d', desc:'Evaluate QQQ 2-week odds & SVI surface'},
  {q:'BTC 7d', desc:'Evaluate Bitcoin 7-day odds & L2 hazards'},
  {q:'ETH 7d', desc:'Evaluate Ethereum 7-day odds & leverage'},
  {q:'book', desc:'Jump to Cross-Asset Whole-Book 1-in-20 Bad Week'},
  {q:'desk', desc:'Switch to [A] Wealthsimple TFSA Desk'},
  {q:'crypto', desc:'Switch to [B] Crypto & Leverage Desk'},
  {q:'theme', desc:'Toggle Dark / Warm Paper theme'},
];

function paintCmdList(raw) {
  const box = $('cmd-list'); if (!box) return;
  const q = String(raw || '').trim();
  const ql = q.toLowerCase();
  const rows = [];
  if (q && !['book','desk','crypto','guide','theme','finder','scorecard'].includes(ql)) {
    rows.push({q, desc: `Evaluate "${q.toUpperCase()}" now (supports e.g. "NVDA bear 30d")`});
  }
  for (const item of CMD_DEFAULTS) {
    if (!ql || item.q.toLowerCase().includes(ql) || item.desc.toLowerCase().includes(ql)) rows.push(item);
  }
  box.innerHTML = rows.slice(0, 9).map(r => `<button type="button" class="cmd-item" data-cmdrun="${esc(r.q)}"><b class="mono">${esc(r.q)}</b><span class="muted" style="font-size:12px">${esc(r.desc)}</span></button>`).join('');
}

function openCmdPalette() {
  const d = $('cmd-dlg'); if (!d) return;
  d.innerHTML = `<input id="cmd-input" class="cmd-input" placeholder="Type ticker + horizon (e.g. NVDA 30d, SPY bear 14d, BTC, book, crypto)…" autocomplete="off"/>
    <div id="cmd-list" class="cmd-list"></div>
    <div style="padding:6px 12px;border-top:1px solid var(--line);font-size:11px;display:flex;gap:12px" class="muted">
      <span><span class="kbd">Enter</span> run</span><span><span class="kbd">Esc</span> close</span>
    </div>`;
  paintCmdList('');
  d.showModal();
  const inp = $('cmd-input');
  if (inp) {
    inp.focus();
    inp.onkeydown = ev => {
      if (ev.key === 'Enter') { ev.preventDefault(); d.close(); executeCommand(inp.value); }
    };
  }
}

function executeCommand(raw) {
  const txt = String(raw || '').trim();
  if (!txt) return;
  const low = txt.toLowerCase();
  if (low === 'desk') { location.href = '/desk'; return; }
  if (low === 'crypto') { location.href = '/crypto'; return; }
  if (low === 'guide') { location.href = '/guide#decide'; return; }
  if (low === 'theme') { theme(); return; }
  if (low === 'finder') { show('finder'); return; }
  if (low === 'scorecard') { show('scorecard'); return; }
  if (low === 'book') {
    show('finder');
    setTimeout(() => { const el = $('book-risk-card'); if (el) el.scrollIntoView({behavior:'smooth', block:'center'}); }, 60);
    return;
  }
  const tokens = txt.split(/\s+/);
  const sym = tokens[0].toUpperCase();
  let dir = S.evalReq.direction, hd = S.evalReq.horizon_days;
  for (const tok of tokens.slice(1)) {
    const tl = tok.toLowerCase();
    if (tl === 'bear' || tl === 'short' || tl === 'put') dir = 'bear';
    else if (tl === 'bull' || tl === 'long' || tl === 'call') dir = 'bull';
    else if (/^\d+d?$/.test(tl)) hd = Math.max(1, Math.min(365, parseInt(tl, 10)));
  }
  S.evalReq = {...S.evalReq, symbol:sym, asset_class:'auto', direction:dir, horizon_days:hd, vehicle_id:null, source:'my_idea', signal_id:null};
  show('evaluate'); syncEvalForm(); runEvaluate();
}

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCmdPalette(); return; }
  if (e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('dlg').open||($('cmd-dlg')&&$('cmd-dlg').open)) return;
  if (e.key === '/') { e.preventDefault(); openCmdPalette(); return; }
  const tabs = ['finder','evaluate','scorecard'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#decide';
  else if (e.key === 't') theme();
});

const THEMES = ['dark','paper'];
function theme() { const r = document.documentElement, n = THEMES[(THEMES.indexOf(r.dataset.theme)+1)%THEMES.length]; r.dataset.theme = n; try { localStorage.setItem('decision-hub-theme', n); } catch {} }
try { const t = localStorage.getItem('decision-hub-theme'); if (THEMES.includes(t)) document.documentElement.dataset.theme = t; } catch {}
$('b-theme').onclick = theme;
loadFreshness();
loadCalendar();
loadBookRisk(null);
(async () => { try { const w = await api('weather'); if ((w.lines || []).length) $('weather-bar').innerHTML = w.lines.map(esc).join('<br/>'); } catch {} })();
let first = 'finder'; try { first = localStorage.getItem('decision-hub-tab') || 'finder'; } catch {}
show(['finder','evaluate','scorecard'].includes(first) ? first : 'finder');
</script>
</body>
</html>
"""

__all__ = ["DECIDE_HTML"]
