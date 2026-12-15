"""The `/decide` Unified Decision Hub page: one self-contained document with zero external assets.

Three calm, focused tabs built over Option A (`/desk`) and Option B (`/crypto`):
  1. Find for Me        — 3-tier cross-asset Opportunity Finder (Proven / Confluence / On Deck)
  2. Evaluate My Idea   — 4-part Conviction Sheet (Pre-Buy Gate, Steelman vs Red-Team, 5x3 Payoff Matrix, Analogues)
  3. My Scorecard       — Personal Process Score (0-100%) & Brier Calibration Journal
"""
from __future__ import annotations

from src.ui_fan_chart import FAN_CSS, FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js

DECIDE_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Decision Hub</title>
<style>
/*SHARED_CSS*/
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
.item { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:var(--radius); padding:13px 15px; display:flex; flex-direction:column; gap:6px; box-shadow:var(--shadow); min-width:0; }
.item.t1 { border-left-color:var(--good); } .item.t2 { border-left-color:var(--amber); } .item.t3 { border-left-color:var(--blue); }
.item .top { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; flex-wrap:nowrap; }
.item-meta { display:flex; flex-wrap:wrap; align-items:center; gap:5px 8px; flex:1 1 0; min-width:0; }
.item .top .btn { flex-shrink:0; margin-left:0; }
.item-tape { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:6px 9px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 65%,transparent); border-radius:5px; }
.item-px { display:flex; align-items:baseline; gap:7px; font-family:var(--font-mono); font-size:12.5px; }
.checks { display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:10px; margin:12px 0; }
.chk { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:10px 12px; min-width:0; }
.chk.green { border-left-color:var(--good); } .chk.amber { border-left-color:var(--warn); } .chk.red { border-left-color:var(--bad); }
.vbanner { padding:12px 15px; border-radius:6px; border:1px solid var(--line); border-left:4px solid var(--line); background:var(--panel); display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; }
.vbanner.PROCEED { border-left-color:var(--good); } .vbanner.WAIT { border-left-color:var(--warn); }
.vbanner.RESIZE_OR_SWITCH { border-left-color:var(--amber); } .vbanner.PASS { border-left-color:var(--bad); }
.vbanner.PAPER_ONLY { border-left-color:var(--amber); border-left-style:dashed; }
.vbanner-head { flex:1 1 300px; min-width:0; color:var(--strong); }
.vbanner-acts { display:flex; gap:8px; flex-wrap:wrap; flex-shrink:0; margin-left:auto; }
.vtabs { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px 12px; margin:10px 0 14px; }
.vcard { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; cursor:pointer; transition:border-color .12s ease; min-width:0; }
.vcard:hover { border-color:var(--amber); }
.vcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); background:color-mix(in srgb,var(--amber) 6%,var(--bg)); }
.vcard.blk { opacity:.68; }
.rcards { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:12px; margin:10px 0 12px; }
.rcard { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:11px 13px; cursor:pointer; display:flex; flex-direction:column; gap:5px; transition:border-color .12s ease; min-width:0; }
.rcard:hover { border-color:var(--amber); }
.rcard.rank1 { border-left-color:var(--good); }
.rcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); background:color-mix(in srgb,var(--amber) 6%,var(--bg)); }
.rcard.unavail { opacity:.62; cursor:default; }
.rcard.unavail:hover { border-color:var(--line); }
.score-pill { margin-left:auto; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; background:var(--panel); border:1px solid var(--line); color:var(--strong); white-space:nowrap; }
.score-line { font-size:11px; color:var(--muted); display:flex; flex-wrap:wrap; gap:4px 9px; }
.why-box { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:11px 13px; min-width:0; }
.why-box ul { margin:4px 0 0; padding-left:18px; }
.why-box li { margin:3px 0; }
.honest-bar { padding:8px 12px; background:var(--panel); border:1px solid color-mix(in srgb,var(--blue) 35%,var(--line)); border-left:3px solid var(--blue); border-radius:6px; font-size:12px; margin-bottom:10px; }
.mx th { text-align:center; padding:6px; } .mx th:first-child { text-align:left; }
.mx td { text-align:right; padding:7px 9px; border:1px solid var(--line); }
.mx td:first-child { text-align:left; border:0; border-bottom:1px solid var(--line); color:var(--muted); }
.form-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(122px,1fr)); gap:10px 10px; align-items:end; }
.fact { padding:8px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); }
.fact:last-child { border-bottom:0; }
.err { color:var(--bad); min-height:1.4em; }
.fdot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align:middle; }
.f-ok { background:var(--good); } .f-stale { background:var(--warn); } .f-empty { background:var(--bad); } .f-refreshing { background:var(--blue); }
.action-banner { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:10px 14px; background:color-mix(in srgb,var(--bad-fill) 42%,var(--panel)); border:1px solid var(--bad); border-left:4px solid var(--bad); border-radius:var(--radius); margin-bottom:14px; }
.action-banner.warn-only { background:color-mix(in srgb,var(--warn) 14%,var(--panel)); border-color:var(--warn); border-left-color:var(--warn); }
.brakes { display:grid; gap:7px; margin:10px 0 0; }
.brake-item { padding:9px 12px; border-radius:6px; border:1px solid var(--line); border-left:4px solid var(--warn); background:color-mix(in srgb,var(--warn) 10%,var(--bg)); font-size:12.5px; }
.brake-item.red { border-left-color:var(--bad); background:color-mix(in srgb,var(--bad-fill) 32%,var(--bg)); }
.book-impact { margin:10px 0; padding:10px 13px; border-radius:6px; border:1px solid var(--line); border-left:3px solid var(--blue); background:var(--bg); }
.o1-strip { margin-top:10px; padding:10px 12px; border-radius:6px; border:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; gap:8px; }
.o1-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:12px; }
.o1-row input { width:74px; padding:3px 6px; background:var(--bg); border:1px solid var(--line); border-radius:4px; }
.ladder { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; margin-top:10px; }
.ladder div { padding:2px 0; }
.ticket { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; margin:8px 0 0; overflow-x:auto; font-size:12px; line-height:1.45; white-space:pre; }
.pbar { height:10px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; margin:8px 0; }
.pfill { height:100%; background:var(--amber); transition:width .25s ease; }
.pfill.done { background:var(--good); }
.chk-inline { display:inline-flex; align-items:center; gap:6px; color:var(--muted); font-size:12px; cursor:pointer; min-height:var(--ctrl-h); }
.cal-pill { display:inline-flex; align-items:center; gap:5px; padding:2px 9px; border-radius:999px; border:1px solid var(--line); background:var(--panel); color:var(--ink); font-size:11px; white-space:nowrap; }
.cal-pill.macro { border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); color:var(--amber); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
.cal-pill.stress { border-color:color-mix(in srgb,var(--bad) 65%,var(--line)); color:var(--bad); background:var(--bad-bg); }
.cal-pill.struct { color:var(--blue); border-color:color-mix(in srgb,var(--blue) 45%,var(--line)); background:var(--blue-bg); }
.ctx-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
.ctx-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); background:var(--panel); cursor:help; }
.ctx-pill.warning { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 65%,var(--line)); background:var(--bad-bg); }
.ctx-pill.info { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
.ctx-pill.muted { color:var(--muted); }
/*FAN_CSS*/
.fan-leg { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:11px; color:var(--muted); margin-top:4px; }
.fan-leg i { display:inline-block; width:12px; height:8px; border-radius:2px; margin-right:5px; vertical-align:middle; }
.eval-strip { display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; padding:10px 15px; border-radius:var(--radius); background:linear-gradient(90deg,color-mix(in srgb,var(--amber) 11%,var(--panel)),var(--surface)); border:1px solid var(--line); box-shadow:var(--shadow); }
.slider-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; padding:8px 11px; background:var(--bg); border:1px solid var(--line); border-radius:6px; font-size:12px; }
.slider-row input[type=range] { flex:1 1 140px; }
.trust-drawer { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius); padding:11px 15px; box-shadow:var(--shadow); }
.trust-drawer summary { cursor:pointer; display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-weight:700; color:var(--strong); list-style:none; }
.trust-drawer summary::-webkit-details-marker { display:none; }
.book-bars { display:grid; gap:9px; margin:12px 0; }
.bbar-row { display:grid; grid-template-columns:165px 1fr minmax(145px,auto); gap:10px; align-items:center; font-size:12px; }
.bbar-row b { white-space:nowrap; }
@media (max-width:680px){ .bbar-row{grid-template-columns:1fr; gap:4px} }
.bbar-track { height:12px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; }
.bbar-fill { height:100%; border-radius:999px; transition:width .3s ease; }
.bstack { display:flex; height:12px; border-radius:999px; overflow:hidden; border:1px solid var(--line); background:var(--bg); margin:8px 0 6px; }
.finder-bar { display:flex; flex-wrap:wrap; align-items:center; gap:10px 14px; margin-bottom:14px; }
.regime-strip { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:10px; margin:10px 0 12px; }
.regime-col { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; font-size:12px; }
.regime-col ul { margin:5px 0 0; padding-left:17px; }
.regime-col li { margin:3px 0; }
.thesis-form { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:10px 0 12px; padding:10px 12px; background:var(--bg); border:1px solid var(--line); border-radius:6px; }
.thesis-form input[name=prompt] { flex:2 1 260px; padding:6px 9px; background:var(--surface); border:1px solid var(--line); border-radius:4px; }
.thesis-form input[name=symbol] { width:86px; padding:6px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; text-transform:uppercase; }
.thesis-form select { padding:6px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; }
.thesis-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }
@media (max-width:560px){ .thesis-grid{grid-template-columns:1fr} }
.regime-mini { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:10px 14px; border-radius:var(--radius); background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--blue); margin-bottom:14px; box-shadow:var(--shadow); }
.regime-mini.bad { border-left-color:var(--bad); } .regime-mini.good { border-left-color:var(--good); } .regime-mini.warn { border-left-color:var(--amber); }
.prompt-chips { display:flex; flex-wrap:wrap; gap:6px; margin:0 0 10px; }
.prompt-chip { padding:3px 9px; border-radius:999px; border:1px solid var(--line); background:var(--panel); color:var(--muted); font-size:11.5px; cursor:pointer; }
.prompt-chip:hover { border-color:var(--amber); color:var(--strong); }
.thesis-ctx-bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:9px 13px; border-radius:6px; background:color-mix(in srgb,var(--blue) 10%,var(--surface)); border:1px solid color-mix(in srgb,var(--blue) 45%,var(--line)); border-left:4px solid var(--blue); margin-bottom:12px; font-size:12.5px; }
.tcard { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--amber); border-radius:var(--radius); padding:14px 16px; display:flex; flex-direction:column; gap:8px; box-shadow:var(--shadow); min-width:0; }
.tcard.custom { border-left-color:var(--blue); background:color-mix(in srgb,var(--blue) 4%,var(--surface)); }
.coa-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:8px; font-size:11.5px; }
.coa-box { background:var(--surface); border:1px solid var(--line); border-radius:5px; padding:7px 9px; }
.ripple-list { display:grid; gap:5px; margin:3px 0; }
.ripple-row { display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; padding:5px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; font-size:11.5px; }
.branch-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:8px; margin-top:6px; font-size:11.5px; }
.branch-box { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:5px; padding:7px 9px; }
.branch-box.b-neg { border-left-color:var(--bad); } .branch-box.b-mid { border-left-color:var(--amber); } .branch-box.b-pos { border-left-color:var(--good); }
.vg-pill { display:inline-block; padding:2px 7px; border-radius:4px; font-size:10.5px; font-weight:700; border:1px solid var(--line); background:var(--panel); }
.vg-good { color:var(--good); border-color:color-mix(in srgb,var(--good) 55%,var(--line)); }
.vg-bad { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 55%,var(--line)); }
.vg-warn { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); }
@media (prefers-reduced-motion:no-preference){ .busy { animation:pulse 1.3s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Decision Hub</span>
      <span class="switch" aria-label="Desk switcher">
        <span aria-current="page">[★] Decide</span>
        <a href="/desk" title="Stocks &amp; Options TFSA desk (press a)">[A] TFSA</a>
        <a href="/crypto" title="Crypto &amp; Leverage desk (press b)">[B] Crypto</a>
        <a href="/guide#decide" title="Platform Guide for Decide, Stocks &amp; Crypto (press g)">[?] Guide</a>
      </span>
      <span id="h-win" class="muted" style="font-size:12px"></span>
      <span id="h-xheat" class="up-badge tone-cool" title="Combined Cross-Desk Risk Heat (click to jump to Unified Portfolio)">X-HEAT —</span>
      <span class="right">
        <button class="btn" id="b-cmd" title="Quick jump command palette (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" id="b-refresh">Refresh</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="finder">1 Find for Me</button>
      <button role="tab" data-tab="thesis">2 Catalyst &amp; Thesis</button>
      <button role="tab" data-tab="evaluate">3 Evaluate My Idea</button>
      <button role="tab" data-tab="scorecard">4 My Scorecard</button>
    </nav>
  </div>
</header>
<main>
  <div class="ctx-deck">
    <div class="ctx-row" id="freshness-bar"><span class="muted">Checking data freshness…</span></div>
    <div class="ctx-row muted" id="weather-bar" title="How wild markets are now against four years (history odds, never direction)"></div>
    <div class="ctx-row subtle" id="cal-bar" aria-label="Upcoming 14-day macro and expiry calendar"></div>
  </div>
  <div id="action-banner"></div>
  <div id="notices"></div>
  <section id="tab-finder" class="tab" role="tabpanel"></section>
  <section id="tab-thesis" class="tab" role="tabpanel"></section>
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
  evalThesisCtx: null,
  evalRes: null,
  evalBusy: false,
  evalErr: '',
  evalSeq: 0,
  journal: null,
  calendar: null,
  theses: null,
  thesisFilter: 'all',
  customThesis: null,
  thesisBusy: false,
  thesisErr: '',
  thesisPrompt: '',
  thesisSym: '',
  thesisDir: '',
  thesisAi: false,
  bookRisk: null,
  bookInput: '',
  bookBusy: false,
  unifiedPortfolio: null,
  unifiedBusy: false,
  weeklyReview: null,
  weeklyDays: 7,
  weeklyBusy: false
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
/*UI_KIT_JS*/
/*FAN_JS*/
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
    showHudToast('Data refreshed (' + target + ')', 'good');
  } catch (err) {
    $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`;
    showHudToast('Refresh failed', 'bad');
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

/* ── Unified Cross-Desk Portfolio Greeks & Joint Crisis Stress Test ───── */
function unifiedPortfolioCardHtml() {
  const u = S.unifiedPortfolio;
  const meta = u && u.asof
    ? `${u.total_positions || 0} open · as of ${esc(u.asof)}`
    : (S.unifiedBusy ? 'Aggregating across desks…' : 'Pending');
  const body = u && u.error
    ? `<p class="err" style="margin:0">${esc(u.error)}</p>`
    : (typeof renderUnifiedPortfolioHtml === 'function' ? renderUnifiedPortfolioHtml(u) : '<p class="muted">Loading…</p>');
  return `<div class="c12 box" id="unified-portfolio-card">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <h2 style="margin:0">Unified Cross-Desk Portfolio Greeks &amp; Joint Crisis Stress Test</h2>
      <span class="badge b-blue">TFSA + PICKS + OPTIONS + CRYPTO</span>
      <span class="muted mono" style="margin-left:auto;font-size:12px">${meta}</span>
    </div>
    ${body}
  </div>`;
}

async function loadUnifiedPortfolio() {
  S.unifiedBusy = true;
  try {
    S.unifiedPortfolio = await api('unified-portfolio');
    if (typeof paintUnifiedHeatBadge === 'function') paintUnifiedHeatBadge($('h-xheat'), S.unifiedPortfolio);
  } catch (err) {
    S.unifiedPortfolio = {error: err.message};
  } finally {
    S.unifiedBusy = false;
    const card = $('unified-portfolio-card');
    if (S.tab === 'finder' && card) card.outerHTML = unifiedPortfolioCardHtml();
  }
}

/* ── Macro Regime Router & Catalyst Thesis Radar ──────────────────────── */
function _postureBadgeClass(p) {
  const s = String(p || '');
  if (s === 'RISK_ON_QUIET') return 'b-green';
  if (s === 'EVENT_SHOCK_BACKWARDATION' || s === 'MACRO_HEADWIND_DEFENSIVE') return 'b-red';
  if (s === 'TREND_ELEVATED_VOL') return 'b-amber';
  return 'b-blue';
}

function ifThenTreeHtml(tree) {
  if (!tree || !Array.isArray(tree.branches) || !tree.branches.length) return '';
  const bCls = id => id === 'shock_negative' ? 'b-neg' : (id === 'relief_positive' ? 'b-pos' : 'b-mid');
  return `<div style="margin-top:6px">
    <div style="font-size:11.5px;margin-bottom:4px"><b style="color:var(--strong)">${esc(tree.event_name || '')}</b> ${tree.event_date ? `<span class="badge b-blue">${esc(tree.event_date)}${ok(tree.days_away) ? ' · ' + tree.days_away + 'd' : ''}</span>` : ''} <span class="muted">${esc(tree.pre_event_rule || '')}</span></div>
    <div class="branch-grid">${tree.branches.map(br => `<div class="branch-box ${bCls(br.id)}">
      <b>${esc(br.label || '')}</b>
      <div class="muted" style="margin:3px 0">${esc(br.trigger || '')}</div>
      <div><b>TFSA:</b> ${esc(br.tfsa_action || '')}</div>
      <div><b>Options:</b> ${esc(br.taxable_options_action || '')}</div>
      <div><b>Crypto:</b> ${esc(br.crypto_action || '')}</div>
    </div>`).join('')}</div>
  </div>`;
}

function thesisCardHtml(tc, idx, isCustom) {
  const pi = tc.priced_in_check || {};
  const coa = tc.course_of_action || {};
  const tr = tc.transmission || {};
  const stance = String(pi.vol_stance || 'UNAVAILABLE');
  const stanceCls = stance === 'OVERPRICED_PANIC' || stance === 'CROWDED_PRICED_IN' || stance === 'INVERTED_EVENT_VOL' ? 'b-red' : (stance === 'CHEAP_CONVEXITY' || stance === 'FLUSHED_ATTRACTIVE' ? 'b-green' : 'b-muted');
  const mvmTxt = ok(pi.market_vs_model) ? `IV/GARCH ${num(pi.market_vs_model,2)}x` : (ok(pi.funding_apr) ? `Funding ${pi.funding_apr>=0?'+':''}${num(pi.funding_apr,1)}%/yr` : '');
  const bene = (tr.beneficiaries || []).map(x => `<span class="good mono">${esc(x)}</span>`).join(' ');
  const pres = (tr.pressured || []).map(x => `<span class="bad mono">${esc(x)}</span>`).join(' ');
  const tKey = isCustom ? 'custom' : String(idx);
  const rips = Array.isArray(tc.ripple_opportunities) ? tc.ripple_opportunities : [];
  const ripplesHtml = rips.length ? `<div class="ripple-list">
    <div class="muted" style="font-size:11px;font-weight:700">UNPRICED 2ND-ORDER RIPPLE EXPRESSIONS (ranked by cheap IV/RV + clean trend)</div>
    ${rips.map(rp => {
      const rPayload = [rp.symbol, rp.asset_class, rp.direction, tc.horizon_days || 21].join('|');
      const ivTxt = ok(rp.iv_vs_rv) ? `IV/RV ${num(rp.iv_vs_rv,2)}x` : 'no chain';
      return `<div class="ripple-row">
        <b class="mono">${esc(rp.symbol)}</b>
        <span class="${rp.direction === 'bull' ? 'good' : 'bad'}">${esc(String(rp.direction || '').toUpperCase())}</span>
        <span class="badge ${rp.unpriced_label === 'CHEAP VOL / UNPRICED' ? 'b-green' : 'b-muted'}">${esc(rp.unpriced_label || '')} · ${esc(ivTxt)}</span>
        <span class="muted mono">${ok(rp.ret_5d_pct) ? (rp.ret_5d_pct >= 0 ? '+' : '') + num(rp.ret_5d_pct,1) + '% 5d' : ''}</span>
        <span class="muted" style="flex:1 1 160px">${esc(rp.rationale || '')}${rp.flow_note ? ' · ' + esc(rp.flow_note) : ''}</span>
        <button type="button" class="btn" data-reval="${esc(rPayload)}">Evaluate →</button>
      </div>`;
    }).join('')}
  </div>` : '';
  const ifThenHtml = tc.if_then_playbook
    ? `<details style="font-size:12px"><summary class="muted" style="cursor:pointer">3-Branch If-Then Conditional Playbook</summary>${ifThenTreeHtml(tc.if_then_playbook)}</details>`
    : '';
  return `<div class="tcard ${isCustom ? 'custom' : ''}">
    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px;flex-wrap:wrap">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;min-width:0;flex:1 1 220px">
        <b class="mono" style="color:var(--strong);font-size:14px">${esc(tc.primary_symbol)}</b>
        <span class="badge b-amber">${esc(tc.evidence_badge || 'UNTESTED · PAPER ONLY')}</span>
        <span class="badge b-blue">${esc(words(tc.trigger_type || ''))}</span>
        <span class="badge ${stanceCls}">${esc(words(stance))}${mvmTxt ? ' · ' + esc(mvmTxt) : ''}</span>
      </div>
      <button type="button" class="btn go" data-teval="${esc(tKey)}">Evaluate &amp; Gate →</button>
    </div>
    <div style="font-weight:700;color:var(--strong)">${esc(tc.title)} <span class="muted mono" style="font-weight:400;font-size:11.5px">${ok(tc.ref_px) ? px(tc.ref_px) + ' · ' : ''}${esc(tc.direction)} · ${tc.horizon_days || 14}d${tc.narrative_source === 'ai' ? ' · AI polished' : ''}</span></div>
    <div style="font-size:12.5px">${esc(tc.what_changed)}</div>
    <div class="honest-bar" style="margin:2px 0"><b>What's Priced In:</b> ${esc(pi.note || 'Check Evaluate for live chain pricing.')}</div>
    <div style="font-size:11.5px;display:flex;flex-wrap:wrap;gap:6px 14px" class="muted">
      ${bene ? `<span>Tailwinds: ${bene}</span>` : ''}
      ${pres ? `<span>Headwinds: ${pres}</span>` : ''}
      <span>Noise-safe stop: <b class="mono">${ok(coa.suggested_stop_pct) ? pct(coa.suggested_stop_pct,1) : na}</b></span>
    </div>
    ${ripplesHtml}
    <div class="coa-grid">
      <div class="coa-box"><b>TFSA Plan</b><div class="muted" style="margin-top:3px">${esc(coa.tfsa_action || '')}</div></div>
      <div class="coa-box"><b>Taxable Options Plan</b><div class="muted" style="margin-top:3px">${esc(coa.taxable_options_action || '')}</div></div>
      <div class="coa-box"><b>Crypto Plan</b><div class="muted" style="margin-top:3px">${esc(coa.crypto_action || '')}</div></div>
    </div>
    ${ifThenHtml}
    <details style="font-size:12px">
      <summary class="muted" style="cursor:pointer">Steelman vs. Devil's Advocate &amp; Kill Criteria</summary>
      <div class="two" style="margin-top:6px">
        <div class="why-box"><b class="good">For thesis</b><ul>${(tc.steelman_for || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>
        <div class="why-box"><b class="bad">Devil's advocate (against)</b><ul>${(tc.devil_advocate_against || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>
      </div>
      <p class="muted" style="margin:6px 0 0"><b>Kill switch:</b> ${esc(tc.kill_criteria || '')} · ${esc(coa.execution_timing || '')}</p>
    </details>
  </div>`;
}

function _thesisMatchesFilter(tc, filt) {
  if (!filt || filt === 'all') return true;
  const tr = String(tc.trigger_type || '').toUpperCase();
  if (filt === 'policy') return tr === 'POLICY_ODDS_SHOCK' || tr === 'ACTIVE_POLICY_EVENT' || tr === 'FEDERAL_REGISTER_POLICY';
  if (filt === 'flow') return tr === 'FORCED_FLOW_CONVERGENCE' || tr === 'NEWS_VOLUME_SPIKE';
  if (filt === 'vol') return tr === 'VOL_DISLOCATION';
  if (filt === 'drift') return tr === 'POST_CATALYST_DRIFT';
  if (filt === 'crypto') return String(tc.asset_class || '').toLowerCase() === 'crypto' || tr === 'CRYPTO_UNLOCK_EVENT' || tr === 'CRYPTO_CROWDING_TIMING' || tr === 'PREDMARKET_RND_GAP';
  return true;
}

function regimeMiniStripHtml() {
  const th = S.theses, reg = (th && th.regime) || null;
  if (!reg) return '';
  const p = String(reg.posture || 'MIXED_NEUTRAL');
  const cls = p === 'RISK_ON_QUIET' ? 'good' : (p === 'EVENT_SHOCK_BACKWARDATION' || p === 'MACRO_HEADWIND_DEFENSIVE' ? 'bad' : 'warn');
  const optPb = reg.options_playbook || {}, crPb = reg.crypto_playbook || {};
  const nTh = (th.theses || []).length;
  const nPb = (th.upcoming_event_playbooks || []).length;
  return `<div class="regime-mini ${cls}">
    <span class="badge ${_postureBadgeClass(p)}">${esc(words(p))}</span>
    <b style="color:var(--strong);font-size:12.5px">${esc(reg.headline || '')}</b>
    <span class="muted" style="font-size:12px">Options ${ok(optPb.size_multiplier) ? num(optPb.size_multiplier,2) + 'x' : ''} · Crypto ${ok(crPb.size_multiplier) ? num(crPb.size_multiplier,2) + 'x' : ''} · ${nTh} thesis card${nTh === 1 ? '' : 's'} · ${nPb} event playbook${nPb === 1 ? '' : 's'}</span>
    <button type="button" class="btn go" data-tab="thesis" style="margin-left:auto">Open Catalyst &amp; Thesis Desk →</button>
  </div>`;
}

function renderThesisTab() {
  const el = $('tab-thesis'); if (!el) return;
  const th = S.theses;
  const reg = (th && th.regime) || null;
  const examples = [
    'US raises tariffs on China semiconductors',
    'Fed cuts 25bps and guides dovish',
    'SEC approves spot Solana ETF',
    'OPEC cuts crude oil supply',
    'Hot CPI delays rate cuts',
  ];
  const formBox = `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Plan Any News, Political or Macro Thesis</h2>
      <span class="badge b-amber">UNTESTED · PAPER ONLY</span>
      <span class="muted" style="font-size:12px">Maps transmission, checks what options/funding already priced in, finds unpriced 2nd-order ripples &amp; builds a 3-branch If-Then plan.</span>
    </div>
    <form id="f-thesis-plan" class="thesis-form" style="margin-bottom:8px">
      <input name="prompt" value="${esc(S.thesisPrompt)}" placeholder="Type any political, macro, regulatory, or ticker catalyst…" required/>
      <input name="symbol" value="${esc(S.thesisSym)}" placeholder="Ticker?" title="Optional ticker/coin override"/>
      <select name="direction" title="Optional direction override">
        <option value="" ${!S.thesisDir ? 'selected' : ''}>Auto dir</option>
        <option value="bull" ${S.thesisDir === 'bull' ? 'selected' : ''}>Bull / Long</option>
        <option value="bear" ${S.thesisDir === 'bear' ? 'selected' : ''}>Bear / Short</option>
        <option value="neutral_vol" ${S.thesisDir === 'neutral_vol' ? 'selected' : ''}>Harvest Vol</option>
      </select>
      <label class="chk-inline" title="Optional OpenRouter AI narrative polish on top of verified numbers"><input type="checkbox" name="use_ai" ${S.thesisAi ? 'checked' : ''}/> AI polish</label>
      <button type="submit" class="btn go" ${S.thesisBusy ? 'disabled' : ''}>${S.thesisBusy ? 'Planning…' : 'Plan Thesis'}</button>
    </form>
    <div class="prompt-chips">
      <span class="muted" style="font-size:11px;align-self:center">Try:</span>
      ${examples.map(q => `<button type="button" class="prompt-chip" data-tprompt="${esc(q)}">${esc(q)}</button>`).join('')}
    </div>
    ${S.thesisErr ? `<p class="err">${esc(S.thesisErr)}</p>` : ''}
    ${S.customThesis && S.customThesis.card ? `<div style="margin-top:10px">${thesisCardHtml(S.customThesis.card, 0, true)}</div>` : ''}
  </div>`;

  if (!th || !reg) {
    el.innerHTML = `<div class="grid">${formBox}<div class="c12 box"><p class="muted busy">Loading Cross-Asset Regime Router, Forced Flows, Crypto Unlocks &amp; Catalyst Theses…</p></div></div>`;
    return;
  }

  const mac = reg.macro || {}, eq = reg.equity || {}, cr = reg.crypto || {};
  const optPb = reg.options_playbook || {}, crPb = reg.crypto_playbook || {};
  const chips = [
    ok(mac.vix) ? `VIX ${num(mac.vix,1)} (${esc(mac.vix_term_label || 'n/a')})` : null,
    ok(mac.hy_oas) ? `HY OAS ${num(mac.hy_oas,2)}%` : null,
    ok(mac.fed_liq_chg_4w_b) ? `Fed Liq 4w ${mac.fed_liq_chg_4w_b >= 0 ? '+' : ''}${num(mac.fed_liq_chg_4w_b,0)}B` : null,
    eq.spy_above_200 !== null && eq.spy_above_200 !== undefined ? `SPY ${eq.spy_above_200 ? '> 200d' : '< 200d'}` : null,
    cr.btc_lean && cr.btc_lean !== 'unavailable' ? `BTC lean ${esc(String(cr.btc_lean).toUpperCase())}` : null,
    cr.crowding_state && cr.crowding_state !== 'UNAVAILABLE' ? `Crypto ${esc(words(cr.crowding_state))}` : null,
  ].filter(Boolean).map(c => `<span class="cal-pill">${c}</span>`).join('');

  const allList = th.theses || [];
  const filtered = allList.filter(c => _thesisMatchesFilter(c, S.thesisFilter));
  const fCounts = k => allList.filter(c => _thesisMatchesFilter(c, k)).length;
  const fBtns = [
    ['all', 'All'], ['policy', 'Policy'], ['flow', 'Forced Flow'], ['vol', 'Vol Edge'], ['drift', 'Post-Drift'], ['crypto', 'Crypto'],
  ].map(([k, lbl]) => `<button type="button" class="${S.thesisFilter === k ? 'on' : ''}" data-tf="${k}">${lbl} (${fCounts(k)})</button>`).join('');

  const cardsHtml = filtered.length
    ? `<div class="thesis-grid">${filtered.map(c => thesisCardHtml(c, allList.indexOf(c), false)).join('')}</div>`
    : '<p class="muted">No active cards in this filter right now. Switch filter to All or plan any custom catalyst above.</p>';

  const playbooks = Array.isArray(th.upcoming_event_playbooks) ? th.upcoming_event_playbooks : [];
  const hasImminent = playbooks.some(p => ok(p.days_away) && p.days_away <= 7);
  const fflows = Array.isArray(th.forced_flows) ? th.forced_flows : [];
  const unlocks = Array.isArray(th.crypto_unlocks) ? th.crypto_unlocks : [];
  const audit = th.forward_audit || null;
  const logMeta = th.forward_log || {};
  const logTxt = logMeta.total_logged ? `Forward log: ${logMeta.total_logged} snapshots across ${logMeta.unique_days || 1}d` : 'Forward log ready';

  el.innerHTML = `<div class="grid">
    <div class="c12 box" id="thesis-radar-card">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
        <h2 style="margin:0">Cross-Asset Regime Posture &amp; Direction Playbook</h2>
        <span class="badge ${_postureBadgeClass(reg.posture)}">${esc(words(reg.posture))}</span>
        <span class="badge b-muted">CONTEXT · UNCHECKED</span>
        <span class="muted mono" style="margin-left:auto;font-size:11.5px">As of ${esc(reg.as_of || '')} · ${esc(logTxt)}</span>
      </div>
      <p style="margin:2px 0 8px"><b style="color:var(--strong)">${esc(reg.headline || '')}</b></p>
      ${chips ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px">${chips}</div>` : ''}
      <div class="regime-strip">
        <div class="regime-col">
          <div style="display:flex;align-items:center;gap:6px"><b>Options &amp; Equities Playbook</b><span class="badge b-blue">${esc(optPb.bias || '')}</span><span class="muted mono" style="margin-left:auto">${ok(optPb.size_multiplier) ? num(optPb.size_multiplier,2) + 'x size' : ''}</span></div>
          <ul>${(optPb.do || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
          ${(optPb.avoid || []).length ? `<div class="bad" style="margin-top:5px;font-size:11.5px"><b>Avoid:</b> ${esc((optPb.avoid || []).join(' · '))}</div>` : ''}
        </div>
        <div class="regime-col">
          <div style="display:flex;align-items:center;gap:6px"><b>Crypto Playbook (Option B / Spot ETF)</b><span class="badge b-blue">${esc(crPb.bias || '')}</span><span class="muted mono" style="margin-left:auto">${ok(crPb.size_multiplier) ? num(crPb.size_multiplier,2) + 'x size' : ''}</span></div>
          <ul>${(crPb.do || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
          ${cr.crowding_note ? `<div class="muted" style="margin-top:5px;font-size:11.5px"><b>Crowding:</b> ${esc(cr.crowding_note)}</div>` : ''}
          ${cr.etf_execution_note ? `<div class="good" style="margin-top:4px;font-size:11.5px"><b>TFSA Spot ETF route:</b> ${esc(cr.etf_execution_note)}</div>` : ''}
        </div>
      </div>
    </div>
    ${formBox}
    <div class="c12">
      <div class="finder-bar" style="margin-bottom:10px">
        <h2 style="margin:0">Active Catalyst Theses (${filtered.length})</h2>
        <div class="seg" role="group" aria-label="Catalyst trigger filter">${fBtns}</div>
      </div>
      ${cardsHtml}
    </div>
    ${playbooks.length ? `<div class="c12 box">
      <details ${hasImminent ? 'open' : ''}>
        <summary style="cursor:pointer;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <h2 style="margin:0;display:inline">Upcoming Binary Event If-Then Playbooks (${playbooks.length})</h2>
          ${hasImminent ? '<span class="badge b-amber">IMMINENT &lt;= 7D</span>' : '<span class="badge b-muted">NEXT 14D</span>'}
          <span class="muted" style="font-size:12px;margin-left:auto">Pre-commit all 3 branches calmly before the release</span>
        </summary>
        ${playbooks.map(ifThenTreeHtml).join('')}
      </details>
    </div>` : ''}
    <div class="c6 box">
      <h2>Forced-Flow Convergence &amp; Crypto Unlocks</h2>
      ${(fflows.length || unlocks.length) ? `<div class="ripple-list">
        ${fflows.slice(0, 6).map(ff => `<div class="ripple-row"><b class="mono">${esc(ff.symbol)}</b><span class="${ff.direction==='bull'?'good':'bad'}">${esc(String(ff.direction||'').toUpperCase())}</span><span class="badge b-blue">${ff.convergence_count || 1} src</span><span class="muted" style="flex:1 1 170px">${esc((ff.signals || []).join(' · '))}</span><button type="button" class="btn" data-reval="${esc(ff.symbol + '|equity|' + (ff.direction || 'bull') + '|21')}">Evaluate →</button></div>`).join('')}
        ${unlocks.slice(0, 5).map(ul => `<div class="ripple-row"><b class="mono">${esc(ul.coin)}</b><span class="badge ${ul.phase==='POST_UNLOCK_RELIEF'?'b-green':'b-amber'}">${esc(words(ul.phase))}</span><span class="muted mono">${esc(ul.unlock_date || '')} (${ul.days_away >= 0 ? '+' : ''}${ul.days_away}d)</span><span class="muted" style="flex:1 1 160px">${esc(ul.summary || '')}</span><button type="button" class="btn" data-reval="${esc(ul.coin + '|crypto|' + (ul.direction || 'bull') + '|14')}">Evaluate →</button></div>`).join('')}
      </div>` : '<p class="muted">No active EDGAR 13D/spinoff, OCC UOA, FINRA block, or discrete crypto cliff unlock in the current window.</p>'}
    </div>
    <div class="c6 box">
      <h2>Forward-Log Accountability (${audit ? (audit.graded_count || 0) : 0} matured · ${audit ? (audit.pending_count || 0) : 0} pending)</h2>
      <p class="muted" style="font-size:12px;margin-top:0">${esc((audit && audit.diagnostic) || 'Auto-logs every generated thesis snapshot for honest post-horizon grading.')}</p>
      ${audit && (audit.by_trigger || []).length ? `<div class="scroll"><table><thead><tr><th>Trigger Type</th><th class="n">Matured</th><th class="n">Hit Rate</th><th class="n">Avg Move</th><th>Verdict</th></tr></thead><tbody>
        ${audit.by_trigger.map(b => `<tr><td>${esc(words(b.key))}</td><td class="n">${b.n}</td><td class="n">${pct(b.hit_rate,0)}</td><td class="n ${sgn(b.avg_ret_pct)}">${b.avg_ret_pct >= 0 ? '+' : ''}${num(b.avg_ret_pct,2)}%</td><td><span class="badge ${b.verdict.startsWith('KEEP')?'b-green':(b.verdict.startsWith('REVIEW')?'b-red':'b-muted')}">${esc(b.verdict)}</span></td></tr>`).join('')}
      </tbody></table></div>` : ''}
    </div>
    <div class="c12"><p class="muted" style="font-size:11.5px;margin:0">${esc(th.honest_note || '')}</p></div>
  </div>`;
}

async function loadTheses(refresh) {
  try {
    S.theses = await api('theses' + (refresh ? '?refresh=1' : ''));
    if (S.tab === 'thesis') renderThesisTab();
    else if (S.tab === 'finder' && S.finder) renderFinder();
  } catch (err) {
    S.thesisErr = err.message;
    if (S.tab === 'thesis') renderThesisTab();
  }
}

async function runThesisPlan(prompt, symbol, direction, useAi) {
  S.thesisBusy = true; S.thesisErr = '';
  S.thesisPrompt = prompt; S.thesisSym = symbol; S.thesisDir = direction; S.thesisAi = !!useAi;
  renderThesisTab();
  try {
    S.customThesis = await api('thesis/plan', { prompt, symbol: symbol || null, direction: direction || null, account_type: S.evalReq.account_type || 'tfsa', use_ai: !!useAi });
    showHudToast('Thesis plan generated (PAPER ONLY)', 'good');
  } catch (err) {
    S.thesisErr = err.message;
  } finally {
    S.thesisBusy = false;
    renderThesisTab();
  }
}

/* ── Tab 1: Find for Me ───────────────────────────────────────────────── */
function finderCard(it, tierCls) {
  const bCls = tierCls === 't1' ? 'b-green' : tierCls === 't2' ? 'b-amber' : 'b-blue';
  const ep = it.evaluate_params || {};
  const payload = [ep.symbol||it.symbol, ep.asset_class||it.asset_class, ep.direction||it.direction, ep.horizon_days||14, ((ep.stop_pct||0.05)*100).toFixed(1), ep.source||'tier2_confluence', ep.signal_id||it.signal_id||'', ep.account_type||'', ep.vehicle_id||''].join('|');
  const spSvg = Array.isArray(it.spark) && it.spark.length >= 2 ? sparkSvg(it.spark, {w: 92, h: 24}) : '';
  const r20 = ok(it.ret_20d_pct) ? `<span class="${sgn(it.ret_20d_pct)}" style="font-size:11.5px;font-weight:600">${it.ret_20d_pct>=0?'+':''}${num(it.ret_20d_pct,1)}% 20d</span>` : '';
  const tapeHtml = (spSvg || ok(it.ref_px))
    ? `<div class="item-tape"><div class="item-px">${ok(it.ref_px) ? `<b style="color:var(--strong)">${px(it.ref_px)}</b>` : ''}${r20}</div>${spSvg}</div>`
    : '';
  const chips = metricChipsHtml(String(it.headline || '') + ' ' + String(it.why || ''));
  return `<div class="item ${tierCls}">
    <div class="top">
      <div class="item-meta">
        <b class="mono" style="color:var(--strong);font-size:14.5px">${esc(it.symbol)}</b>
        <span class="badge ${bCls}">${esc(it.badge)}</span>
        <span class="muted" style="font-size:12px">${esc(it.asset_class)} · ${esc(it.direction)}</span>
      </div>
      <button class="btn go" data-eval="${esc(payload)}">Evaluate →</button>
    </div>
    ${tapeHtml}
    <div><b style="color:var(--strong)">${esc(it.headline)}</b></div>
    ${chips}
    <div class="muted">${esc(it.why)}</div>
    <div class="muted" style="font-size:12px">${esc(it.friction_note)}${it.trigger_note ? ' · <span class="blue">' + esc(it.trigger_note) + '</span>' : ''}</div>
  </div>`;
}

function renderFinder() {
  const d = S.finder;
  const filtBar = `<div class="finder-bar">
    <div class="seg" role="group" aria-label="Asset filter">
      ${[['all','All assets'],['equity','Stocks & Options'],['crypto','Crypto']].map(([k,l]) => `<button type="button" class="${S.assetFilter===k?'on':''}" data-af="${k}">${l}</button>`).join('')}
    </div>
    <span class="muted mono" style="margin-left:auto;font-size:12px">${d ? `Tier 1: ${d.counts.tier1} · Tier 2: ${d.counts.tier2} · On Deck: ${d.counts.tier3}` : 'Loading opportunities…'}</span>
  </div>`;
  if (!d) { $('tab-finder').innerHTML = filtBar + '<p class="muted busy">Scanning cached equity lenses and crypto desk…</p>'; return; }
  const w = d.execution_window || {};
  if (w.window) $('h-win').textContent = 'Options window: ' + String(w.window).replace(/_/g, ' ').toLowerCase();
  const sec = (title, sub, rows, cls, empty) => `<div class="c12"><h2>${title}</h2><p class="muted">${sub}</p>${rows.length ? `<div class="cardset">${rows.map(r => finderCard(r, cls)).join('')}</div>` : `<p class="muted">${empty}</p>`}</div>`;
  $('tab-finder').innerHTML = regimeMiniStripHtml() + filtBar + `<div class="grid">
    ${sec('Tier 1 — Tested', 'Only sources whose registered test is VALIDATED or LEAD in the research ledger, on fresh data.', d.tier1_proven, 't1', 'No Tier 1 setups active right now (normal outside rebalance / trend windows).')}
    ${sec('Tier 2 — Unproven', 'Multi-lens or multi-pillar confluence, or a source whose registered test failed. No measured edge — the Pre-Buy Gate keeps these PAPER ONLY.', d.tier2_confluence, 't2', 'No multi-lens confluence setups right now.')}
    ${sec('Tier 3 — On deck (1 trigger away)', 'Wait for timing, liquidity, or confirmation instead of forcing an entry.', d.tier3_on_deck, 't3', 'Nothing on deck right now.')}
    ${unifiedPortfolioCardHtml()}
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
  const tr = ho.trade || null, sp = ho.spread || null;
  const events = (ho.macro_events || []).map(me => ({date: me.date, label: me.kind, color: 'var(--amber)'}));
  if (ho.earnings && ho.earnings.date) events.push({date: ho.earnings.date, label: 'EARN', color: 'var(--bad)'});
  const levels = [];
  let zone = null;
  if (sp && ok(sp.short) && ok(sp.long)) {
    levels.push({val: sp.short, label: 'SHORT', color: 'var(--amber)', dash: '4,3'});
    zone = {val: sp.long, side: sp.kind === 'bull_put' ? 'long' : 'short', color: 'var(--bad)', label: 'Spread max-loss zone', tag: 'LONG'};
  }
  if (tr && ok(tr.stop_px)) levels.push({val: tr.stop_px, label: 'STOP', color: 'var(--bad)', dash: '4,3'});
  if (tr && ok(tr.target_px)) levels.push({val: tr.target_px, label: 'TGT', color: 'var(--good)', dash: '4,3'});
  const tapeN = Array.isArray(ho.tape) ? ho.tape.length : 0;
  return fanChart({tape: ho.tape, fan: ho.fan, price: ho.price, nowLabel: 'TODAY', endDate: ho.end_date,
    lineColor: 'var(--blue)', lineLabel: `Last ${tapeN}d price`, events, levels, zone,
    aria: 'Historical price tape flowing into GARCH probability cone'});
}

function ivTermTip(e, exp, dte, ivPct) {
  hudTip(e, `<div class="ht-h"><span>${esc(exp)}</span><b>${dte} DTE</b></div><div class="ht-r"><span>ATM IV</span><b>${num(ivPct,1)}%</b></div>`);
}
function renderIvTermSvg(exps) {
  const pts = (exps || []).filter(r => ok(r.dte) && ok(r.atm_iv) && r.atm_iv > 0).slice(0, 8);
  if (pts.length < 2) return '';
  const W = 290, H = 68, pL = 36, pR = 14, pT = 12, pB = 18;
  const xMin = pts[0].dte, xMax = Math.max(pts[pts.length - 1].dte, xMin + 1);
  const ivs = pts.map(p => p.atm_iv);
  const yMin = Math.min(...ivs) * 0.92, yMax = Math.max(...ivs) * 1.08 + 1e-4;
  const xOf = d => pL + ((d - xMin) / (xMax - xMin)) * (W - pL - pR);
  const yOf = v => pT + (1 - (v - yMin) / (yMax - yMin)) * (H - pT - pB);
  const inverted = pts[0].atm_iv > pts[pts.length - 1].atm_iv * 1.05;
  const col = inverted ? 'var(--bad)' : 'var(--good)';
  const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.dte).toFixed(1)},${yOf(p.atm_iv).toFixed(1)}`).join(' ');
  const area = `M${xOf(pts[0].dte).toFixed(1)},${(H - pB).toFixed(1)} ` + pts.map(p => `L${xOf(p.dte).toFixed(1)},${yOf(p.atm_iv).toFixed(1)}`).join(' ') + ` L${xOf(pts[pts.length - 1].dte).toFixed(1)},${(H - pB).toFixed(1)} Z`;
  const dots = pts.map(p => `<circle cx="${xOf(p.dte).toFixed(1)}" cy="${yOf(p.atm_iv).toFixed(1)}" r="3.4" fill="${col}" stroke="var(--bg)" stroke-width="1.2" style="cursor:pointer" onmousemove="ivTermTip(event,'${esc(p.expiration || '')}',${p.dte},${(p.atm_iv*100).toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('');
  return `<div style="display:flex;align-items:center;gap:12px;margin:6px 0 8px;padding:7px 11px;background:var(--bg);border:1px solid var(--line);border-radius:6px">
    <svg viewBox="0 0 ${W} ${H}" style="width:250px;max-width:100%;height:auto;flex-shrink:0" role="img" aria-label="ATM IV term structure sparkline">
      <line x1="${pL}" y1="${pT}" x2="${W - pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
      <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="var(--line)" stroke-opacity=".55"/>
      <path d="${area}" fill="${col}" fill-opacity="0.14"/>
      <path d="${path}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>
      ${dots}
      <text x="${pL - 5}" y="${pT + 4}" text-anchor="end" font-size="9">${(yMax * 100).toFixed(0)}%</text>
      <text x="${pL - 5}" y="${H - pB}" text-anchor="end" font-size="9">${(yMin * 100).toFixed(0)}%</text>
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
    <div class="kpis kpis-4">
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

function cryptoOddsHtml(ho) {
  if (!ho) return '';
  if (!ho.available) return `<div class="c12 box"><h2>Calibrated Crypto Odds <span class="badge b-muted">UNAVAILABLE</span></h2><p class="muted">${esc(ho.reason || '')}</p></div>`;
  const ev = ho.evidence || {}, b = ev.label === 'checked' ? 'b-green' : ev.label === 'failed' ? 'b-amber' : 'b-muted';
  const tr = ho.trade || null;
  const bands = (ho.range && ho.range.bands) || {};
  const b80 = bands['80'] ? `${px(bands['80'][0])} – ${px(bands['80'][1])}` : na;
  const levTbl = Array.isArray(ho.leverage) && ho.leverage.length ? ho.leverage[0] : null;
  const maxSafe = levTbl && ok(levTbl.max_safe_leverage) ? `${num(levTbl.max_safe_leverage,1)}x` : '1x (spot)';
  const pStop = tr && ok(tr.p_stop_touched) ? pct(tr.p_stop_touched, 0) : na;
  const pLiq = tr && ok(tr.p_liq) ? pct(tr.p_liq, 1) : '0.0%';
  const liqWarn = tr && (tr.liq_before_stop || (ok(tr.p_liq) && tr.p_liq > 0.05));
  const stopWarn = tr && ok(tr.p_stop_touched) && tr.p_stop_touched >= 0.40;
  return `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Calibrated Crypto Odds (${esc(ho.horizon_days)}d GARCH)</h2>
      <span class="badge ${b}">${esc((ev.label || '').toUpperCase())}</span>
    </div>
    <div class="kpis kpis-4">
      <div class="kpi"><span>4-in-5 price range</span><b>${esc(b80)}</b></div>
      <div class="kpi"><span>Stop touch odds</span><b class="${stopWarn ? 'bad' : ''}">${esc(pStop)}</b></div>
      <div class="kpi"><span>Liquidation odds</span><b class="${liqWarn ? 'bad' : 'good'}">${esc(pLiq)}${tr && tr.liq_before_stop ? ' (BEFORE STOP)' : ''}</b></div>
      <div class="kpi"><span>Max safe lev (&lt;5% liq)</span><b>${esc(maxSafe)}</b></div>
    </div>
    <p class="muted" style="font-size:12px;margin:6px 0 0">${esc((ho.lines || [])[0] || '')} ${esc(ev.text || '')}</p>
  </div>`;
}

function bookImpactHtml(bi) {
  if (!bi || !bi.available) return '';
  const dUsd = Number(bi.marginal_bad_week_usd || 0);
  const cls = bi.hedging ? 'good' : (dUsd > 0 ? 'warn' : '');
  const cryptoTag = (bi.cross_asset_crypto || []).length
    ? `<span class="badge b-blue">Cross-Asset (+${esc(bi.cross_asset_crypto.join('/'))})</span>`
    : '<span class="badge b-muted">Equity Book</span>';
  const stressPart = ok(bi.after_stress_usd)
    ? `<div class="kpi"><span>Stressed 1-in-20 (top 25% vol)</span><b class="bad">-${usd(bi.before_stress_usd || 0,0)} → -${usd(bi.after_stress_usd,0)}</b></div>`
    : '';
  return `<div class="book-impact">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
      <b style="color:var(--strong)">Marginal Whole-Book 1-in-20 Bad Week (Before → After)</b>
      <span class="badge b-muted">DESCRIPTIVE</span>
      ${cryptoTag}
      <span class="muted mono" style="margin-left:auto;font-size:11.5px">${bi.holdings_count_before || 0} → ${bi.holdings_count_after || 0} holdings · ${bi.common_sessions || 0}d overlap</span>
    </div>
    <div class="kpis kpis-4">
      <div class="kpi"><span>Before adding trade</span><b>-${usd(bi.before_bad_week_usd,0)} (${pct(bi.before_bad_week_pct,1)})</b></div>
      <div class="kpi"><span>After adding trade</span><b class="warn">-${usd(bi.after_bad_week_usd,0)} (${pct(bi.after_bad_week_pct,1)})</b></div>
      <div class="kpi"><span>Marginal 1-in-20 impact</span><b class="${cls}">${susd(dUsd,0)} (${bi.hedging ? 'diversifies' : 'adds tail risk'})</b></div>
      ${stressPart}
    </div>
    <div class="muted" style="font-size:11.5px;margin-top:4px">${esc(bi.summary || '')}</div>
  </div>`;
}

function o1ReadoutText(o1) {
  if (!o1) return 'O1 Fill Experiment: 0 attempts · 0/20 filled · med k — vs 0.35 · COLLECTING';
  const att = Number(o1.attempts || 0), fil = Number(o1.filled || 0), need = Number(o1.needed || 20);
  const rate = ok(o1.fill_rate) ? pct(o1.fill_rate, 0) : '—';
  const medK = ok(o1.median_k) ? num(o1.median_k, 2) : '—';
  const tgt = ok(o1.target_k) ? num(o1.target_k, 2) : '0.35';
  const verd = String(o1.verdict || 'COLLECTING');
  return `O1 Fill Experiment: ${att} attempt(s) · ${fil}/${need} filled (${rate}) · median k ${medK} vs ${tgt} · ${verd}`;
}

function paintEvalResult() {
  const el = $('ev-out'); if (!el) return;
  if (S.evalErr) { el.innerHTML = `<div class="notice bad">${esc(S.evalErr)}</div>`; return; }
  const d = S.evalRes;
  if (!d) { el.innerHTML = `<p class="muted ${S.evalBusy?'busy':''}">${S.evalBusy ? 'Building Steelman/Red-Team, 5x3 Payoff Matrix, Historical Analogues and Pre-Buy Gate…' : 'Enter any stock ticker or crypto coin above and press Evaluate.'}</p>`; return; }

  const g = d.gate, wp = g.walk_away_plan, sr = d.steelman_redteam, an = d.analogues;
  const lad = g.walk_away_ladder || null, tkt = g.order_ticket || null, heat = g.portfolio_heat || null, tilt = g.tilt_status || null;
  const ps = d.portfolio_stress || null;
  const bi = d.book_impact || g.book_impact || null;
  const brakes = g.odds_brakes || [];
  const vBadge = g.verdict === 'PROCEED' ? 'b-green' : g.verdict === 'PASS' ? 'b-red' : 'b-amber';

  const tiltReasons = tilt ? ((tilt.reasons || []).join(' ') || tilt.note || tilt.reason || 'Recent discipline or drawdown breached cooldown threshold.') : '';
  const tiltHtml = (tilt && tilt.triggered)
    ? `<div class="notice bad" style="margin:10px 0 0"><b>TILT / COOLDOWN CIRCUIT BREAKER (${esc(tilt.severity || 'WARN')}):</b> ${esc(tiltReasons)} Paper practice remains open; pause real-money scaling until process stabilizes.</div>`
    : '';

  const brakesHtml = brakes.length
    ? `<div class="brakes">${brakes.map(bk => `<div class="brake-item ${bk.level === 'red' ? 'red' : ''}">
        <span class="badge ${bk.level === 'red' ? 'b-red' : 'b-amber'}">${esc(words(bk.code))}</span>
        <b style="color:var(--strong);margin-left:6px">${esc(bk.headline)}</b>
        <div class="muted" style="font-size:12px;margin-top:3px">${esc(bk.detail)}</div>
      </div>`).join('')}</div>`
    : '';

  const stageBtn = d.asset_class === 'crypto'
    ? '<button type="button" class="btn" id="b-stage-crypto">Stage on Crypto Paper Book</button>'
    : '';

  const heatKpi = heat && ok(heat.total_heat_pct)
    ? `<div class="kpi"><span>Total portfolio heat</span><b class="${heat.breached ? 'bad' : ''}">${num(heat.total_heat_pct,1)}%${ok(heat.max_portfolio_heat_pct) ? ' / ' + num(heat.max_portfolio_heat_pct,0) + '%' : ''}</b></div>`
    : '';
  const shockVal = ps && ok(ps.shock_m10_equity_pct) ? ps.shock_m10_equity_pct : null;
  const shockKpi = shockVal !== null
    ? `<div class="kpi"><span>${d.asset_class === 'crypto' ? 'BTC -10% shock' : 'SPY -10% shock'}</span><b class="${shockVal <= -0.10 ? 'bad' : 'warn'}">${spct(shockVal,1)}</b></div>`
    : '';
  const brokerKpi = d.asset_class === 'equity' && d.broker
    ? `<div class="kpi"><span>Broker / Option fee</span><b>${words(d.broker)} (${usd(d.commission_per_contract,2)}/ct)</b></div>`
    : '';
  const tpKpi = tkt && ok(tkt.gtc_tp50_limit_px)
    ? `<div class="kpi"><span>GTC 50% TP Limit</span><b class="good">${px(tkt.gtc_tp50_limit_px)}</b></div>`
    : '';
  const slKpi = tkt && ok(tkt.stop_limit_trigger_px) && ok(tkt.stop_limit_px)
    ? `<div class="kpi"><span>Stop-Limit (Trig/Lim)</span><b class="warn">${px(tkt.stop_limit_trigger_px)} / ${px(tkt.stop_limit_px)}</b></div>`
    : '';
  const mvmKpi = ok(d.market_vs_model)
    ? `<div class="kpi"><span>Options vs GARCH vol</span><b class="${d.market_vs_model < 1.15 ? 'warn' : 'good'}">${num(d.market_vs_model,2)}x</b></div>`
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

  const selVeh = (d.scenarios && d.scenarios.vehicles || []).find(v => v.id === d.selected_vehicle_id) || {};
  const isO1Rule = d.symbol === 'SPY' && (d.selected_vehicle_id === 'bull_put_spread' || selVeh.is_o1_rule);
  const defStruct = isO1Rule
    ? `O1 Bull Put ${selVeh.short_strike || ''}/${selVeh.long_strike || ''} ${selVeh.expiration || ''}`.trim()
    : `${selVeh.name || d.selected_vehicle_id || 'Trade'}`;
  const defBid = ok(selVeh.credit_cross) ? selVeh.credit_cross : (ok(selVeh.bid) ? selVeh.bid : (lad && ok(lad.p_mid) ? Math.max(0.01, lad.p_mid - 0.05) : d.spot_px));
  const defAsk = ok(selVeh.credit_mid) && ok(selVeh.credit_cross) ? (2 * selVeh.credit_mid - selVeh.credit_cross) : (ok(selVeh.ask) ? selVeh.ask : (lad && ok(lad.p_mid) ? lad.p_mid + 0.05 : d.spot_px * 1.001));
  const defLim = lad && ok(lad.p_mid) ? lad.p_mid : ((defBid + defAsk) / 2);
  const fillLoggerHtml = d.asset_class === 'equity'
    ? `<div class="o1-strip" id="ev-o1-box">
        <div class="o1-row" style="justify-content:space-between">
          <b style="color:var(--strong)" id="ev-o1-readout">${esc(o1ReadoutText(d.o1_fill_progress))}</b>
          <span id="ev-fill-msg" class="muted" role="status"></span>
        </div>
        <div class="o1-row">
          <span class="muted">Structure:</span><input id="ev-lf-struct" style="width:190px" value="${esc(defStruct.slice(0,56))}"/>
          <span class="muted">Bid</span><input id="ev-lf-bid" type="number" step="0.01" value="${ok(defBid)?num(defBid,2):''}"/>
          <span class="muted">Ask</span><input id="ev-lf-ask" type="number" step="0.01" value="${ok(defAsk)?num(defAsk,2):''}"/>
          <span class="muted">Limit</span><input id="ev-lf-lim" type="number" step="0.01" value="${ok(defLim)?num(defLim,2):''}"/>
          <button type="button" class="btn go" data-ev-fill="1">✓ Log Limit Filled</button>
          <button type="button" class="btn" data-ev-fill="0">✕ Log Limit Aborted</button>
        </div>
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
        ${fillLoggerHtml}
      </div>`
    : '';

  const gateHtml = `<div class="c12 box">
    <div class="vbanner ${esc(g.verdict)}">
      <span class="badge ${vBadge}">${esc(words(g.verdict))}</span>
      <b class="vbanner-head">${esc(g.headline)}</b>
      <span class="vbanner-acts">
        <a class="btn" href="${esc(d.deep_link)}">Open deep desk</a>
        ${stageBtn}
        <button class="btn go" id="b-log-decision">Log decision to journal</button>
      </span>
    </div>
    ${tiltHtml}
    ${brakesHtml}
    <div class="checks">${g.checks.map(c => `<div class="chk ${esc(c.status)}">
      <div style="display:flex;justify-content:space-between;gap:8px"><b>${esc(c.label)}</b><span class="badge b-${esc(c.status)}">${esc(c.status)}</span></div>
      <div style="color:var(--strong);margin:3px 0">${esc(c.headline)}</div>
      <div class="muted" style="font-size:12px">${esc(c.detail)}</div>
    </div>`).join('')}</div>
    ${bookImpactHtml(bi)}
    <div class="kpis kpis-4">
      <div class="kpi"><span>Spot / Entry ref</span><b>${px(d.spot_px)}</b></div>
      <div class="kpi"><span>Walk-away limit</span><b>${px(wp.walk_away_limit_px)}</b></div>
      <div class="kpi"><span>Invalidation stop</span><b class="warn">${px(wp.invalidation_stop_px)}</b></div>
      <div class="kpi"><span>Exit date</span><b>${esc(wp.exit_date)}</b></div>
      <div class="kpi"><span>Pre-accepted max loss</span><b class="bad">${usd(wp.max_loss_usd,0)}</b></div>
      <div class="kpi"><span>20d realized vol</span><b>${pct(d.rv20,0)}</b></div>
      ${tpKpi}${slKpi}${mvmKpi}${heatKpi}${shockKpi}${brokerKpi}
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
      ${an.analogues.map(a => `<tr><td>${esc(a.date)}</td><td class="n cbar" style="--p:${Math.min(100,Math.round((a.similarity||0)*100))}%;--cbar-c:var(--blue)">${pct(a.similarity,0)}</td><td class="n">${spct(a.state.ret20,1)}</td><td class="n">${pct(a.state.rv20,0)}</td><td class="n cbar ${sgn(a.favorable_ret)}" style="--p:${Math.min(100,Math.round(Math.abs(a.horizon_ret||0)*450))}%;--cbar-c:${(a.favorable_ret||0)>=0?'var(--good)':'var(--bad)'}"><b>${spct(a.horizon_ret,1)}</b></td><td class="n good">${pct(a.mfe_frac,1)}</td><td class="n warn">-${pct(a.mae_frac,1)}</td><td>${a.stop_hit===null?na:a.stop_hit?'<span class="warn">yes</span>':'<span class="good">no</span>'}</td></tr>`).join('')}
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
  const trustHtml = labs.length ? `<div class="c12"><details class="trust-drawer"><summary>
    <span>How far to trust these numbers</span>
    <span class="badge b-green">${cntChecked} CHECKED</span>
    <span class="badge b-amber">${cntFailed} FAILED</span>
    <span class="badge b-muted">${cntUnchk} UNCHECKED</span>
    <span class="muted" style="margin-left:auto;font-weight:400;font-size:12px">Click to expand full audit table</span>
  </summary>
    <div class="scroll" style="margin-top:10px"><table><thead><tr><th>Number</th><th>Status</th><th>Why</th></tr></thead><tbody>${labs.map(l => `<tr><td>${esc(l.name)}</td><td><span class="badge ${l.status==='checked'?'b-green':l.status==='failed'?'b-amber':'b-muted'}">${esc(l.badge)}</span></td><td class="muted">${esc(l.text)}</td></tr>`).join('')}</tbody></table></div></details></div>` : '';
  const moHtml = d.asset_class === 'equity'
    ? historyOddsHtml(d.history_odds) + marketOddsHtml(d.market_odds) + trustHtml
    : cryptoOddsHtml(d.history_odds) + trustHtml;
  const rkHtml = d.asset_class === 'equity' ? chainRankingHtml(d.chain_ranking, d.selected_vehicle_id) : cryptoRankingHtml(d.crypto_structure_ranking, d.selected_vehicle_id);
  const tctx = S.evalThesisCtx;
  const ctxBar = (tctx && tctx.catalyst_trigger)
    ? `<div class="c12 thesis-ctx-bar"><span class="badge b-blue">CATALYST THESIS</span><b>${esc(tctx.catalyst_trigger)}</b>${tctx.invalidation_note ? `<span class="muted">Kill switch pre-loaded for Journal</span>` : ''}<button type="button" class="btn" id="b-clear-tctx" style="margin-left:auto">Clear</button></div>`
    : '';
  el.innerHTML = `<div class="grid">${ctxBar}${stripHtml}${gateHtml}${moHtml}${rkHtml}${srHtml}${scHtml}${anHtml}${crHtml}</div>`;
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
          <label class="f">Asset<select name="asset_class"><option value="auto">Auto</option><option value="equity">Stock / Opt</option><option value="crypto">Crypto</option></select></label>
          <label class="f">Direction<select name="direction"><option value="bull">Bull / Long</option><option value="bear">Bear / Short</option></select></label>
          <label class="f">Horizon (days)<input name="horizon_days" type="number" min="1" max="365" step="1" value="${r.horizon_days}"/></label>
          <label class="f">Max Risk ($)<input name="risk_usd" type="number" min="25" step="25" value="${r.risk_usd}"/></label>
          <label class="f">Stop (%)<input name="stop_pct" type="number" min="0.5" max="50" step="0.5" value="${r.stop_pct}"/></label>
          <label class="f">Target (%, opt)<input name="target_pct" type="number" min="1" max="200" step="1" placeholder="auto" value="${esc(r.target_pct)}"/></label>
          <label class="f">Account<select name="account_type" title="TFSA blocks spreads &amp; shorting"><option value="tfsa">TFSA</option><option value="taxable">Taxable</option></select></label>
          <label class="chk-inline"><input type="checkbox" name="refresh_live_quotes" ${r.refresh_live_quotes ? 'checked' : ''}/> Live CBOE</label>
          <button class="btn go" style="min-height:var(--ctrl-h)">Evaluate</button>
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
  ${rows.map(r => `<tr><td>${words(r.key)}</td><td class="n">${r.n}</td><td class="n cbar" style="--p:${Math.min(100,Math.round((r.win_rate||0)*100))}%;--cbar-c:var(--good)">${pct(r.win_rate,0)}</td><td class="n ${sgn(r.avg_r)}">${ok(r.avg_r)?num(r.avg_r,2)+'R':na}</td><td class="n">${num(r.profit_factor,2)}</td><td class="n ${sgn(r.total_pnl_usd)}">${susd(r.total_pnl_usd,0)}</td><td class="n cbar" style="--p:${ok(r.avg_process_pct)?Math.min(100,Math.round(r.avg_process_pct)):0}%;--cbar-c:var(--amber)">${ok(r.avg_process_pct)?num(r.avg_process_pct,0)+'%':na}</td></tr>`).join('')}
  </tbody></table></div></div>`;
}

function flywheelHtml(fw) {
  if (!fw) return '';
  const o1 = fw.o1_fills || {}, rp = fw.replay_reps || {}, tg = fw.thesis_tags || {};
  const bar = p => `<div class="fly-bar"><span style="width:${Math.max(0, Math.min(100, Number(p) || 0))}%"></span></div>`;
  const pc = v => (v == null || !isFinite(Number(v))) ? '—' : Math.round(Number(v)) + '%';
  const winDays = Number(fw.window_days || 7);
  const win = winDays && winDays !== 7 ? `in ${winDays}d` : 'this week';
  return `<div class="fly-strip">
    <div class="fly-head"><b>Mastery Flywheel</b><span class="muted">personal calibration milestones · counts only</span></div>
    <div class="fly-grid">
      <div class="fly-cell"><span>O1 real fills</span><b class="mono">${o1.total || 0} / ${o1.target || 20}</b>${bar(o1.pct)}<small>+${o1.week || 0} ${win}</small></div>
      <div class="fly-cell"><span>Blind replay reps</span><b class="mono">${rp.total || 0} / ${rp.target || 50}</b>${bar(rp.pct)}<small>+${rp.week || 0} ${win} · ${rp.crypto_total || 0} crypto · ${rp.options_total || 0} options</small></div>
      <div class="fly-cell"><span>Thesis-tagged plans</span><b class="mono">${pc(tg.pct)}</b>${bar(tg.pct)}<small>${tg.tagged || 0} of ${tg.total || 0} · ${tg.week_pct == null ? 'none logged ' + win : pc(tg.week_pct) + ' ' + win}</small></div>
    </div>
  </div>`;
}

function weeklyReviewCardHtml() {
  const wr = S.weeklyReview;
  const days = S.weeklyDays;
  const seg = `<div class="seg" role="group" aria-label="Review window">${[[7,'7d'],[30,'30d'],[0,'All']].map(([d,l]) => `<button type="button" class="${days===d?'on':''}" data-wrdays="${d}">${l}</button>`).join('')}</div>`;
  if (!wr) {
    return `<div class="c12 box" id="weekly-review-card"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h2 style="margin:0">Weekly Automated Quant Review &amp; Behavioral Tilt Guard</h2>${seg}</div><p class="muted busy" style="margin:8px 0 0">Analyzing closed trades &amp; plans across both desks…</p></div>`;
  }
  if (wr.error) {
    return `<div class="c12 box" id="weekly-review-card"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h2 style="margin:0">Weekly Automated Quant Review &amp; Behavioral Tilt Guard</h2>${seg}</div><p class="err">${esc(wr.error)}</p></div>`;
  }
  const m = wr.matrix_2x2 || {};
  const dw = m.deserved_win || {}, dl = m.disciplined_loss || {}, lw = m.lucky_win || {}, sl = m.self_inflicted_loss || {};
  const plt = wr.post_loss_tilt || {}, te = plt.tilt_entries || {}, ce = plt.calm_entries || {};
  const cr = wr.chart_read_adherence || {}, adh = cr.adhered || {}, ovr = cr.overridden || {};
  const brk = wr.breaks_stop_traps || {};
  const br = wr.broke_rules || {};
  const tg = wr.tilt_guard || {};

  const cdBanner = tg.triggered
    ? `<div class="tilt-banner${tg.severity==='high_tilt'?' high':''}" style="margin-top:8px">
        <div class="ec-banner-head"><span>BEHAVIORAL TILT GUARD ACTIVE (${esc(String(tg.severity||'soft_cooldown').replace(/_/g,' ').toUpperCase())})</span><span class="badge ${tg.severity==='high_tilt'?'b-red':'b-amber'}">${tg.consecutive_losses||0} consec. losses · ${num(tg.daily_loss_util_pct,0)}% daily cap</span></div>
        <div>${esc((tg.reasons||[]).join(' '))}</div>
        <div class="muted" style="font-size:11.5px;margin-top:3px">${esc(tg.prompt||'')}</div>
      </div>`
    : `<div class="muted" style="font-size:12px;margin:6px 0">Tilt Guard: <span class="good">CLEAR</span> (${tg.consecutive_losses||0} consecutive losses · ${num(tg.daily_loss_util_pct,0)}% of $${Math.round(tg.daily_loss_limit_usd||0).toLocaleString()} daily loss cap used).</div>`;

  const cell = (cls, title, sub, c) => `<div class="wr-cell ${cls}">
    <div class="wr-cell-head"><b>${title}</b><span class="mono">${c.count||0} (${num(c.pct,0)}%)</span></div>
    <div class="mono"><span class="${sgn(c.total_pnl_usd)}">${susd(c.total_pnl_usd,0)}</span>${ok(c.avg_r)?' · '+(c.avg_r>=0?'+':'')+num(c.avg_r,2)+'R avg':''}</div>
    <div class="muted" style="font-size:11px;margin-top:2px">${sub}</div>
  </div>`;

  const tiltEx = (plt.examples || []).length
    ? `<div class="muted" style="font-size:11.5px;margin-top:6px">Recent &lt;4h post-loss entries: ${(plt.examples||[]).map(x => `<span class="mono">${esc(x.symbol)} (${x.gap_min}m after loss, ${susd(x.pnl_usd,0)})</span>`).join(' · ')}</div>`
    : '';
  const takes = (wr.takeaways || []).map(t => `<li>${esc(t)}</li>`).join('');

  return `<div class="c12 box" id="weekly-review-card">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Weekly Automated Quant Review &amp; Behavioral Tilt Guard</h2>
      <span class="badge b-blue">${esc(wr.window_label || '')} · ${wr.total_closed || 0} closed</span>
      <span style="margin-left:auto">${seg}</span>
    </div>
    ${cdBanner}
    <div class="pf-kpis" style="margin-top:8px">
      <div class="pf-kpi"><span>Good Process Rate</span><b class="${ok(m.good_process_rate)&&m.good_process_rate>=75?'good':'warn'}">${ok(m.good_process_rate)?num(m.good_process_rate,0)+'%':na}</b><small>${wr.total_closed||0} trades/plans · net ${susd(wr.total_pnl_usd,0)}</small></div>
      <div class="pf-kpi"><span>Post-Loss Tilt (&lt;4h)</span><b class="${(te.count||0)>0?'bad':'good'}">${te.count||0} entries</b><small>Tilt ${susd(te.total_pnl_usd,0)} vs Calm ${susd(ce.total_pnl_usd,0)} (${ce.count||0})</small></div>
      <div class="pf-kpi"><span>Chart Read Adhere vs Override</span><b class="${sgn(cr.adherence_pnl_edge_usd)}">${susd(adh.total_pnl_usd,0)} vs ${susd(ovr.total_pnl_usd,0)}</b><small>Adhered n=${adh.count||0} · Overrode n=${ovr.count||0} · Untagged ${cr.untagged_count||0}</small></div>
      <div class="pf-kpi"><span>BREAKS Stop Traps</span><b class="${(brk.total_violations||0)>0?'bad':'good'}">${brk.total_violations||0}</b><small>${brk.plan_violations||0} plans · ${brk.replay_violations||0} replay reps</small></div>
      <div class="pf-kpi"><span>BROKE_RULES Cost</span><b class="${(br.dollar_cost_usd||0)>0?'bad':'good'}">-${usd(br.dollar_cost_usd||0,0)}</b><small>${br.count||0} trades (${num(br.pct_of_trades,0)}%) · net ${susd(br.net_pnl_usd,0)}</small></div>
    </div>
    ${flywheelHtml(wr.mastery_flywheel)}
    <div class="wr-matrix">
      ${cell('good-good', 'Deserved Win (Good Process × Win)', 'Repeat this exact setup, timing, and sizing.', dw)}
      ${cell('good-bad', 'Disciplined Loss (Good Process × Loss)', 'Cost of doing business — keep honoring stops.', dl)}
      ${cell('bad-good', 'Lucky Win (Bad Process × Win)', 'Dangerous reinforcement — review before sizing up.', lw)}
      ${cell('bad-bad', 'Self-Inflicted Loss (Bad Process × Loss)', 'Eliminate via pre-trade checklist & cooldown.', sl)}
    </div>
    ${tiltEx}
    ${takes ? `<ul style="margin:6px 0 0;padding-left:18px;font-size:12px" class="muted">${takes}</ul>` : ''}
  </div>`;
}

async function loadWeeklyReview(days) {
  if (days !== undefined) S.weeklyDays = +days;
  S.weeklyBusy = true;
  try {
    S.weeklyReview = await api('weekly-review?days=' + encodeURIComponent(S.weeklyDays));
  } catch (err) {
    S.weeklyReview = {error: err.message};
  } finally {
    S.weeklyBusy = false;
    const card = $('weekly-review-card');
    if (S.tab === 'scorecard' && card) card.outerHTML = weeklyReviewCardHtml();
  }
}

function renderScorecard() {
  const j = S.journal;
  if (!j) { $('tab-scorecard').innerHTML = '<p class="muted busy">Loading personal scorecard…</p>'; return; }
  const sc = j.scorecard, ov = sc.overall, pr = sc.process, cal = sc.calibration;
  const ps = sc.proof_sprint || null, tilt = sc.tilt_status || null;

  const tiltCard = (tilt && tilt.triggered)
    ? `<div class="c12"><div class="notice bad"><b>TILT / COOLDOWN CIRCUIT BREAKER (${esc(tilt.severity || 'WARN')}):</b> ${esc((tilt.reasons || []).join(' ') || tilt.note || tilt.reason || '')}</div></div>`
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
        const pills = (r.alerts || []).map(a => `<span class="pill pill-${esc(a.severity)}" title="${esc(a.detail || '')}">${esc(a.title || a.label || a.code)}</span>`).join('') || '<span class="muted">ok</span>';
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

  const tv = sc.thesis_vs_vehicle || null;
  const vgCls = g => g === 'CAPTURED_EDGE' || g === 'VOL_CARRY_WIN' ? 'vg-good' : (g === 'VEHICLE_LEAK' || g === 'RISK_OVERSHOOT' ? 'vg-bad' : 'vg-warn');
  const tvCard = tv ? `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
      <h2 style="margin:0">Thesis Accuracy vs. Vehicle Execution (Two-Layer Grading)</h2>
      <span class="badge ${tv.vehicle_leak_count > 0 ? 'b-red' : 'b-blue'}">${tv.n_graded || 0} graded · ${tv.vehicle_leak_count || 0} vehicle leak(s)</span>
    </div>
    <div class="kpis">
      <div class="kpi"><span>Direction hit rate</span><b>${ok(tv.thesis_hit_rate) ? pct(tv.thesis_hit_rate,0) + ' (' + (tv.n_right || 0) + '/' + (tv.n_directional || 0) + ')' : na}</b></div>
      <div class="kpi"><span>Capture when right</span><b class="${ok(tv.capture_rate_when_right) && tv.capture_rate_when_right >= 0.75 ? 'good' : 'amber'}">${ok(tv.capture_rate_when_right) ? pct(tv.capture_rate_when_right,0) : na}</b></div>
      <div class="kpi"><span>Vehicle leaks (right dir, lost $)</span><b class="${tv.vehicle_leak_count > 0 ? 'bad' : 'good'}">${tv.vehicle_leak_count || 0} (${susd(tv.vehicle_leak_usd || 0, 0)})</b></div>
      <div class="kpi"><span>Risk overshoots (&gt; 1R loss)</span><b class="${tv.risk_overshoot_count > 0 ? 'bad' : 'good'}">${tv.risk_overshoot_count || 0}</b></div>
    </div>
    <p class="muted">${esc(tv.diagnostic || '')}</p>
    <p class="muted" style="font-size:11.5px;margin-top:4px"><b>Vehicle Leak</b> = underlying moved in your direction, but IV crush, DTE decay, tight noise stop, or perp funding turned it into a loss.</p>
  </div>` : '';

  $('tab-scorecard').innerHTML = `<div class="grid">
    ${weeklyReviewCardHtml()}
    ${tiltCard}
    ${sprintCard}
    ${tvCard}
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
    ${breakdownTable('By Thesis Type (Policy / Vol / Drift / Trend)', sc.by_thesis_type || [])}
    ${breakdownTable('By Conviction (1 / 2 / 3)', sc.by_conviction)}
    ${breakdownTable('By Thesis Tag', sc.by_thesis_tag)}
    ${breakdownTable('By Vehicle', sc.by_vehicle)}
    <div class="c12 box"><h2>Closed decisions (${j.closed.length})</h2>${!j.closed.length ? '<p class="muted">Closed decisions and lessons appear here.</p>' : `<div class="scroll"><table><thead><tr><th>Symbol</th><th>Vehicle</th><th>Source</th><th class="n">PnL</th><th class="n">R</th><th class="n">Process</th><th>Thesis vs. Vehicle</th><th>Lesson</th></tr></thead><tbody>
      ${j.closed.map(r => {
        const vg = r.vehicle_grade && r.vehicle_grade !== 'UNGRADED' ? `<span class="vg-pill ${vgCls(r.vehicle_grade)}">${esc(words(r.vehicle_grade))}</span>` : '<span class="muted">ungraded</span>';
        return `<tr><td><b>${esc(r.symbol)}</b> <span class="muted">${esc(r.direction)}</span></td><td>${words(r.vehicle)}</td><td>${words(r.source)}</td><td class="n ${sgn(r.pnl_usd)}">${susd(r.pnl_usd,2)}</td><td class="n ${sgn(r.r_multiple)}">${ok(r.r_multiple)?num(r.r_multiple,2)+'R':na}</td><td class="n"><b>${ok(r.process_score_pct)?num(r.process_score_pct,0)+'%':na}</b></td><td>${vg}</td><td>${esc(r.lesson || r.thesis)}</td></tr>`;
      }).join('')}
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

function _defaultThesisTag(d) {
  const sig = String(S.evalReq.signal_id || '').toLowerCase();
  const vid = String(d.selected_vehicle_id || '').toLowerCase();
  if (sig.includes('pullback')) return 'pullback';
  if (sig.includes('bull_put') || vid.includes('bull_put') || vid.includes('credit')) return 'skew_vol';
  if (sig.includes('core_sleeve') || sig.includes('trend')) return 'trend';
  if (d.asset_class === 'crypto') return 'carry';
  return 'trend';
}

function _oddsSnapshot(d) {
  const ho = (d.history_odds && d.history_odds.available) ? d.history_odds : null;
  const tr = ho && ho.trade ? ho.trade : null;
  const bi = (d.book_impact && d.book_impact.available) ? d.book_impact : null;
  const pStop = tr && ok(tr.p_stop_touched) ? tr.p_stop_touched : null;
  const pTgt = tr && ok(tr.p_target_first) ? tr.p_target_first : (tr && ok(tr.p_win_first) ? tr.p_win_first : null);
  const bw = ho && ho.bad_week ? (d.direction === 'bear' ? ho.bad_week.short : ho.bad_week.long) : null;
  const mBook = bi && ok(bi.marginal_bad_week_usd) ? bi.marginal_bad_week_usd : null;
  const mvm = ok(d.market_vs_model) ? d.market_vs_model : (ho && ok(ho.market_vs_model) ? ho.market_vs_model : null);
  return { pStop, pTgt, bw, mBook, mvm };
}

function openLogModal() {
  const d = S.evalRes; if (!d) return;
  const g = d.gate, wp = g.walk_away_plan;
  const os = _oddsSnapshot(d);
  const tctx = S.evalThesisCtx || {};
  const defTag = tctx.thesis_type === 'policy_macro' ? 'policy_macro' : (tctx.thesis_type === 'post_catalyst_drift' ? 'post_catalyst_drift' : _defaultThesisTag(d));
  const defMode = g.verdict === 'PROCEED' ? 'live' : 'paper';
  const topPro = ((d.steelman_redteam && d.steelman_redteam.for_side) || [])[0];
  const topCon = ((d.steelman_redteam && d.steelman_redteam.against_side) || [])[0];
  const defThesis = (tctx.catalyst_trigger ? String(tctx.catalyst_trigger) + ' — ' : '') + [d.symbol, d.direction, 'via', words(d.selected_vehicle_id), '(stop ' + px(wp.invalidation_stop_px) + ', exit ' + (wp.exit_date || '') + ')'].join(' ') + (topPro && topPro.text ? ' — ' + String(topPro.text).slice(0, 120) : '');
  const defInv = tctx.invalidation_note || (`Close past ${px(wp.invalidation_stop_px)} or exit by ${wp.exit_date || 'time stop'}`);
  const defCounter = tctx.counter_thesis || (topCon && topCon.text ? String(topCon.text).slice(0, 180) : '');
  const defType = tctx.thesis_type || (defTag === 'skew_vol' ? 'vol_mispricing' : (defTag === 'trend' || defTag === 'pullback' ? 'trend_pullback' : (defTag === 'catalyst' ? 'earnings_catalyst' : 'custom')));
  const probRef = ok(os.pTgt) ? os.pTgt : d.market_win_prob_ref;
  const oddsChips = [
    ok(os.pStop) ? `P(stop) ${pct(os.pStop,0)}` : null,
    ok(os.pTgt) ? `P(target first) ${pct(os.pTgt,0)}` : null,
    ok(os.bw) ? `1-in-20 wk -${pct(os.bw,1)}` : null,
    ok(os.mBook) ? `Book Δ ${susd(os.mBook,0)}` : null,
    ok(os.mvm) ? `IV/GARCH ${num(os.mvm,2)}x` : null,
  ].filter(Boolean).join(' · ');
  openDlg(`<header><h2 id="dlg-title">Log ${esc(d.symbol)} ${esc(d.direction)} decision (Proof Sprint)</h2><button class="btn" data-x>Close</button></header>
    <p class="muted">Pre-filled from Evaluate (${esc(g.verdict)} · ${g.pass_count}/4 checks). Review and commit in 1 click.</p>
    ${oddsChips ? `<div class="honest-bar" style="margin-bottom:10px"><b>Captured Odds Snapshot:</b> ${esc(oddsChips)}</div>` : ''}
    <form id="f-jlog">
      <label class="f" style="margin-bottom:10px">One-sentence thesis (required)<textarea name="thesis" rows="2" required>${esc(defThesis)}</textarea></label>
      <div class="two">
        <label class="f">Source<select name="source"><option value="my_idea" ${S.evalReq.source==='my_idea'?'selected':''}>My own idea</option><option value="tier1_proven" ${S.evalReq.source==='tier1_proven'?'selected':''}>System Tier 1 (Proven)</option><option value="tier2_confluence" ${S.evalReq.source==='tier2_confluence'?'selected':''}>System Tier 2 (Confluence)</option></select></label>
        <label class="f">Thesis tag<select name="thesis_tag">${['trend','pullback','catalyst','policy_macro','post_catalyst_drift','carry','skew_vol','mean_reversion','value','hedge','other'].map(t => `<option value="${t}" ${defTag===t?'selected':''}>${esc(words(t))}</option>`).join('')}</select></label>
        <label class="f">Thesis type<select name="thesis_type">${['policy_macro','vol_mispricing','post_catalyst_drift','crypto_crowding','trend_pullback','earnings_catalyst','custom'].map(t => `<option value="${t}" ${defType===t?'selected':''}>${esc(words(t))}</option>`).join('')}</select></label>
        <label class="f">Conviction<select name="conviction"><option value="1">1 — Exploratory</option><option value="2" selected>2 — Solid setup</option><option value="3">3 — High conviction</option></select></label>
        <label class="f">Mode<select name="mode"><option value="paper" ${defMode==='paper'?'selected':''}>Paper</option><option value="live" ${defMode==='live'?'selected':''}>Live</option></select></label>
        <label class="f">Entry ref ($)<input name="entry_px" type="number" step="any" required value="${ok(d.spot_px)?Number(d.spot_px.toPrecision(6)):''}"/></label>
        <label class="f">Stop ($)<input name="stop_px" type="number" step="any" value="${ok(wp.invalidation_stop_px)?Number(wp.invalidation_stop_px.toPrecision(6)):''}"/></label>
        <label class="f">Target ($, opt)<input name="target_px" type="number" step="any" value="${ok(wp.target_px)?Number(wp.target_px.toPrecision(6)):''}"/></label>
        <label class="f">Exit date<input name="exit_date" type="date" value="${esc(wp.exit_date || '')}"/></label>
        <label class="f">Your win prob % (for Brier score)<input name="user_win_pct" type="number" min="1" max="99" step="1" value="${ok(probRef)?Math.round(probRef*100):''}" placeholder="${ok(probRef)?Math.round(probRef*100):'50'}" title="${esc(d.market_win_prob_note||'')}"/></label>
        <label class="f">Max risk ($)<input name="max_risk_usd" type="number" step="any" required value="${num(wp.max_loss_usd,2)}"/></label>
      </div>
      <div class="two" style="margin-top:8px">
        <label class="f">Kill criteria (what proves this wrong)<input name="invalidation_note" maxlength="280" value="${esc(defInv)}"/></label>
        <label class="f">Devil's advocate / pre-mortem<input name="counter_thesis" maxlength="280" value="${esc(defCounter)}"/></label>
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
        <label class="f">Underlying spot at exit ($, grades Thesis vs Vehicle)<input name="underlying_exit_px" type="number" step="any" value="${ok(row.mark_px) ? esc(String(row.mark_px)) : ''}" placeholder="Underlying stock/coin price"/></label>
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
  else if (tab === 'thesis') { renderThesisTab(); if (!S.theses) loadTheses(false); }
  else if (tab === 'evaluate') { renderEvaluate(); requestAnimationFrame(fitFans); }
  else if (tab === 'scorecard') { renderScorecard(); loadJournal(); loadWeeklyReview(); }
}

document.addEventListener('click', async e => {
  const t = e.target.closest('button,a,.vcard,.rcard'); if (!t) return;
  const ds = t.dataset;
  if (ds.tab) show(ds.tab);
  else if (ds.dref) triggerDataRefresh(ds.dref);
  else if (ds.wrdays !== undefined) { loadWeeklyReview(+ds.wrdays); }
  else if (ds.af) { S.assetFilter = ds.af; S.finder = null; renderFinder(); loadFinder(); }
  else if (ds.tf) { S.thesisFilter = ds.tf; renderThesisTab(); }
  else if (ds.tprompt) { runThesisPlan(ds.tprompt, '', '', S.thesisAi); }
  else if (t.id === 'b-clear-tctx') { S.evalThesisCtx = null; paintEvalResult(); }
  else if (ds.eval) {
    const [sym, ac, dir, hd, sp, src, sig, acct, vid] = ds.eval.split('|');
    S.evalThesisCtx = null;
    S.evalReq = {...S.evalReq, symbol:sym, asset_class:ac||'auto', direction:dir||'bull', horizon_days:+hd||14, stop_pct:+sp||5, account_type:acct||S.evalReq.account_type, vehicle_id:vid||null, source:src||'tier2_confluence', signal_id:sig||null};
    show('evaluate'); runEvaluate();
  }
  else if (ds.teval !== undefined) {
    const tc = ds.teval === 'custom' ? (S.customThesis && S.customThesis.card) : ((S.theses && S.theses.theses) || [])[+ds.teval];
    if (tc && tc.evaluate_params) {
      const ep = tc.evaluate_params;
      S.evalThesisCtx = {
        thesis_type: ep.thesis_type || tc.thesis_type || 'policy_macro',
        catalyst_trigger: ep.catalyst_trigger || tc.title || '',
        invalidation_note: ep.invalidation_note || tc.kill_criteria || '',
        counter_thesis: ep.counter_thesis || '',
        regime_at_entry: ep.regime_at_entry || tc.regime_posture || ''
      };
      S.evalReq = {
        ...S.evalReq,
        symbol: ep.symbol || tc.primary_symbol,
        asset_class: ep.asset_class || tc.asset_class || 'auto',
        direction: ep.direction || 'bull',
        horizon_days: +ep.horizon_days || 14,
        stop_pct: ok(ep.stop_pct) ? +(ep.stop_pct * 100).toFixed(1) : 5,
        target_pct: ok(ep.target_pct) ? +(ep.target_pct * 100).toFixed(1) : '',
        account_type: ep.account_type || S.evalReq.account_type,
        vehicle_id: ep.vehicle_id || null,
        source: 'my_idea',
        signal_id: null
      };
      show('evaluate'); runEvaluate();
    }
  }
  else if (ds.reval) {
    const [sym, ac, dir, hd] = ds.reval.split('|');
    S.evalThesisCtx = { thesis_type: 'policy_macro', catalyst_trigger: `RIPPLE/FLOW: ${sym} ${dir}`, regime_at_entry: (S.theses && S.theses.regime && S.theses.regime.posture) || '' };
    S.evalReq = {...S.evalReq, symbol: sym, asset_class: ac || 'auto', direction: dir || 'bull', horizon_days: +hd || 21, vehicle_id: null, source: 'my_idea', signal_id: null};
    show('evaluate'); runEvaluate();
  }
  else if (ds.qsym) { S.evalReq = {...S.evalReq, symbol:ds.qsym, asset_class:'auto', vehicle_id:null, source:'my_idea', signal_id:null}; syncEvalForm(); runEvaluate(); }
  else if (ds.veh) { S.evalReq.vehicle_id = ds.veh; runEvaluate(); }
  else if (t.id === 'b-log-decision') openLogModal();
  else if (t.id === 'b-stage-crypto') stageCryptoFromEval();
  else if (t.id === 'b-copy-ticket') {
    const pre = $('ticket-pre');
    if (pre && navigator.clipboard && navigator.clipboard.writeText) {
      try { await navigator.clipboard.writeText(pre.textContent || ''); const m = $('copy-msg'); if (m) m.textContent = 'Copied!'; showHudToast('Ticket copied to clipboard', 'good'); }
      catch { const m = $('copy-msg'); if (m) m.textContent = 'Select & copy manually.'; showHudToast('Copy blocked by browser', 'warn'); }
    }
  }
  else if (ds.evFill !== undefined) {
    const d = S.evalRes; if (!d) return;
    const filled = ds.evFill === '1';
    const selVeh = (d.scenarios && d.scenarios.vehicles || []).find(v => v.id === d.selected_vehicle_id) || {};
    const side = selVeh.is_credit ? 'SELL' : 'BUY';
    const broker = String(d.broker || '').toLowerCase().includes('ibkr') || selVeh.is_credit ? 'ibkr' : 'wealthsimple';
    const bid = parseFloat(($('ev-lf-bid') && $('ev-lf-bid').value) || '');
    const ask = parseFloat(($('ev-lf-ask') && $('ev-lf-ask').value) || '');
    const lim = parseFloat(($('ev-lf-lim') && $('ev-lf-lim').value) || '');
    const struct = String(($('ev-lf-struct') && $('ev-lf-struct').value) || selVeh.name || d.selected_vehicle_id || 'Trade').trim();
    const msg = $('ev-fill-msg');
    if (!isFinite(bid) || !isFinite(ask) || !isFinite(lim) || ask < bid) {
      if (msg) msg.textContent = 'Enter valid Bid <= Ask and Limit.';
      return;
    }
    try {
      const r = await api('log-fill', {
        broker, ticker: d.symbol, structure: struct, side,
        bid, ask, limit_posted: lim, filled, fill_price: filled ? lim : null,
        notes: filled ? '1-click filled from /decide' : '1-click aborted from /decide'
      });
      if (r && r.o1_verdict) {
        d.o1_fill_progress = {...r.o1_verdict, progress_line: r.o1_progress_line};
        const ro = $('ev-o1-readout'); if (ro) ro.textContent = o1ReadoutText(d.o1_fill_progress);
      }
      if (msg) msg.textContent = `Logged #${r.fill_id} (${filled ? 'FILLED' : 'ABORTED'}, k=${num(r.realized_k,2)})`;
      showHudToast(`Fill attempt #${r.fill_id} logged (k=${num(r.realized_k,2)})`, filled ? 'good' : 'warn');
    } catch (err) {
      if (msg) msg.textContent = err.message;
      showHudToast('Log fill failed', 'bad');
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
  else if (t.id === 'h-xheat') {
    show('finder');
    setTimeout(() => { const el = $('unified-portfolio-card'); if (el) el.scrollIntoView({behavior:'smooth', block:'center'}); }, 60);
  }
  else if (ds.bpreset !== undefined) {
    S.bookInput = ds.bpreset;
    loadBookRisk(parseHoldingsInput(ds.bpreset));
  }
  else if (ds.cmdrun) { $('cmd-dlg').close(); executeCommand(ds.cmdrun); }
  else if (t.id === 'b-refresh') { loadFreshness(); loadCalendar(); loadUnifiedPortfolio(); if (S.tab==='finder') { loadFinder(); loadTheses(true); loadBookRisk(parseHoldingsInput(S.bookInput)); } else if (S.tab==='thesis') { loadTheses(true); } else if (S.tab==='evaluate' && S.evalReq.symbol) runEvaluate(); else loadJournal(); }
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
  } else if (f.id === 'f-thesis-plan') {
    const fd = new FormData(f);
    runThesisPlan(String(fd.get('prompt') || '').trim(), String(fd.get('symbol') || '').trim().toUpperCase(), String(fd.get('direction') || '').trim(), fd.has('use_ai'));
  } else if (f.id === 'ev-form') {
    const fd = new FormData(f), v = Object.fromEntries(fd);
    const sym = v.symbol.trim().toUpperCase();
    const changedIdea = sym !== S.evalReq.symbol || v.asset_class !== S.evalReq.asset_class || v.direction !== S.evalReq.direction;
    S.evalReq = {...S.evalReq, symbol:sym, asset_class:v.asset_class, direction:v.direction, horizon_days:+v.horizon_days||14, risk_usd:+v.risk_usd||150, stop_pct:+v.stop_pct||5, target_pct:v.target_pct||'', account_type:v.account_type, refresh_live_quotes:fd.has('refresh_live_quotes'), vehicle_id:null, ...(changedIdea ? {signal_id:null, source:'my_idea'} : {})};
    runEvaluate();
  } else if (f.id === 'f-jlog') {
    const d = S.evalRes; if (!d) return;
    const v = Object.fromEntries(new FormData(f)), wp = d.gate.walk_away_plan;
    const os = _oddsSnapshot(d);
    const tctx = S.evalThesisCtx || {};
    const regPosture = tctx.regime_at_entry || (S.theses && S.theses.regime && S.theses.regime.posture) || '';
    try {
      await api('journal/log', {
        asset_class:d.asset_class, symbol:d.symbol, direction:d.direction, vehicle:d.selected_vehicle_id,
        source:v.source, thesis_tag:v.thesis_tag, thesis_type:v.thesis_type || tctx.thesis_type || null,
        conviction:+v.conviction, thesis:v.thesis,
        invalidation_note:v.invalidation_note || tctx.invalidation_note || null,
        counter_thesis:v.counter_thesis || tctx.counter_thesis || null,
        regime_at_entry:regPosture || null,
        catalyst_trigger:tctx.catalyst_trigger || null,
        entry_px:v.entry_px ? +v.entry_px : d.spot_px,
        stop_px:v.stop_px ? +v.stop_px : wp.invalidation_stop_px,
        target_px:v.target_px ? +v.target_px : wp.target_px,
        exit_date:v.exit_date || wp.exit_date,
        max_risk_usd:+v.max_risk_usd, mode:v.mode, gate_verdict:d.gate.verdict, gate_pass_count:d.gate.pass_count,
        user_win_prob:v.user_win_pct ? (+v.user_win_pct / 100) : null, market_win_prob:d.market_win_prob_ref,
        odds_p_stop:os.pStop, odds_p_target_first:os.pTgt, odds_bad_week_pct:os.bw,
        odds_book_marginal_usd:os.mBook, odds_market_vs_model:os.mvm
      });
      $('dlg').close(); show('scorecard'); showHudToast('Decision logged to journal', 'good');
    } catch (err) { $('dlg-err').textContent = err.message; }
  } else if (f.id === 'f-jclose') {
    const fd = new FormData(f);
    try {
      await api('journal/close', {
        id:+f.dataset.id, pnl_usd:+fd.get('pnl_usd'), exit_px:fd.get('exit_px') ? +fd.get('exit_px') : null,
        underlying_exit_px:fd.get('underlying_exit_px') ? +fd.get('underlying_exit_px') : null,
        used_limit:fd.has('used_limit'), honored_stop:fd.has('honored_stop'), honored_time:fd.has('honored_time'),
        chased_fomo:fd.has('chased_fomo'), lesson:String(fd.get('lesson') || '')
      });
      $('dlg').close(); loadJournal(); showHudToast('Decision closed & scored', 'good');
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
  {q:'stress', desc:'Jump to Unified Cross-Desk Portfolio Greeks & Joint Crisis Stress Test'},
  {q:'thesis', desc:'Jump to Macro Regime Router & Catalyst Thesis Planner'},
  {q:'desk', desc:'Switch to [A] Wealthsimple TFSA Desk'},
  {q:'crypto', desc:'Switch to [B] Crypto & Leverage Desk'},
  {q:'theme', desc:'Cycle Dark / Slate / Paper theme'},
  {q:'density', desc:'Toggle Comfortable / Compact density'},
];

function paintCmdList(raw) {
  const box = $('cmd-list'); if (!box) return;
  const q = String(raw || '').trim();
  const ql = q.toLowerCase();
  const rows = [];
  if (q && !['book','desk','crypto','guide','theme','density','finder','scorecard'].includes(ql)) {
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
  if (low === 'density') { toggleDensity(); return; }
  if (low === 'finder') { show('finder'); return; }
  if (low === 'scorecard') { show('scorecard'); return; }
  if (low === 'thesis') {
    show('thesis');
    return;
  }
  if (low === 'stress' || low === 'unified') {
    show('finder');
    setTimeout(() => { const el = $('unified-portfolio-card'); if (el) el.scrollIntoView({behavior:'smooth', block:'center'}); }, 60);
    return;
  }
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
  const tabs = ['finder','thesis','evaluate','scorecard'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#decide';
  else if (e.key === 't') theme();
});

/*THEME_JS*/
$('b-theme').onclick = theme;
$('b-density').onclick = toggleDensity;
if ($('cmd-dlg')) $('cmd-dlg').addEventListener('click', e => { if (e.target === $('cmd-dlg')) $('cmd-dlg').close(); });
loadFreshness();
loadCalendar();
loadTheses(false);
loadUnifiedPortfolio();
loadBookRisk(null);
(async () => { try { const w = await api('weather'); if ((w.lines || []).length) $('weather-bar').innerHTML = w.lines.map(esc).join('<br/>'); } catch {} })();
let first = 'finder';
try {
  const qpTab = new URLSearchParams(location.search).get('tab');
  const hTab = (location.hash || '').replace(/^#(?:tab=)?/, '');
  first = qpTab || hTab || localStorage.getItem('decision-hub-tab') || 'finder';
} catch {}
show(['finder','thesis','evaluate','scorecard'].includes(first) ? first : 'finder');
</script>
</body>
</html>
""".replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*FAN_CSS*/", FAN_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("/*FAN_JS*/", FAN_JS).replace("/*THEME_JS*/", theme_js("decision-hub-theme"))

__all__ = ["DECIDE_HTML"]
