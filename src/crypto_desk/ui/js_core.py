"""State, formatters, `api`, the price rail and chart helpers, tab switching, events and the boot code.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_CORE = r"""'use strict';
const $ = id => document.getElementById(id);
const S = {
  data:null, tab:'desk', ticket:null, coin:null, seq:0,
  sim:{ coin:'BTC', side:'long', compare_both:true, stop_pct:5, target_r:2, leverage:'', risk_pct:null, hold_hours:72,
        order_mode:null, view_drift_pct:0, view_vol_mult:1, result:null, loading:false, error:'', seq:0 },
  odds:{ coin:'BTC', days:7, side:'', leverage:'', stop_px:'', target_px:'', result:null, loading:false, error:'', seq:0 },
  levels:{ coin:'BTC', result:null, loading:false, error:'', seq:0, poll:null, status:null,
           view:(() => { try { return localStorage.getItem('crypto-levels-view') === 'ladder' ? 'ladder' : 'chart'; } catch { return 'chart'; } })(), iv:'1d', zoom:'recent', showPullback:false,
           layers:{ levels:true, liqs:true, avg:true, ahead:true, gex:false, pain:false, range24h:false, sweeps:true, walls:false },
           plan:{ coin:'', entry:'', stop:'', target:'', hold:'', risk:'', ctx:'', tctx:'', thesis:'', setup:'' }, candles:{}, planRes:null, planErr:'', planLoading:false, planSeq:0, planLogged:false, suggest:{ coin:'', result:null, loading:false, error:'' },
           pick:null, pickItems:[], inspect:{ key:'', loading:false, data:null, error:'', seq:0 }, inspectCache:{},
           drawers:{ says:false, tested:false },
           sweeps:{ result:null, loading:false, error:'', autoRan:false, open:false } },
  plans:{ data:null, loading:false, error:'', seq:0, at:0, filter:'all' },
  execCoach:{ data:null, loading:false, error:'', at:0 },
  replay:{ interval:'1h', session:null, bars:[], committed:null, cursor:0, filled:false, liveMae:null, liveMfe:null,
           resolved:false, grading:null, reveal:null, stats:null, loading:false, error:'',
           form:{ side:'long', entry:'', stop:'', target:'', hold:'', mode:'maker_alo' } }
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const big = x => !ok(x) ? na : Math.abs(x)>=1e9 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e9).toFixed(2)+'B' : Math.abs(x)>=1e6 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e6).toFixed(1)+'M' : usd(x);
const kbig = x => !ok(x) ? na : Math.abs(x)>=1e9 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e9).toFixed(2)+'B' : Math.abs(x)>=1e6 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e6).toFixed(1)+'M' : Math.abs(x)>=1e4 ? (x<0?'-':'')+'$'+Math.round(Math.abs(x)/1e3)+'k' : usd(x);
const axp = x => !ok(x) ? na : Math.abs(x)>=1000 ? '$'+Math.round(x).toLocaleString('en-US') : px(x);
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
/*UI_KIT_JS*/
/*FAN_JS*/
const fix = (x,d) => { const s = x.toFixed(d); return /^-0\.?0*$/.test(s) ? s.slice(1) : s; };      // no "-0.00"
const pct = (x,d=1) => ok(x) ? fix(x*100,d)+'%' : na;
const spct = (x,d=1) => ok(x) ? (x>=0?'+':'')+pct(x,d) : na;
/* A break-even arrives as the move the trade needs in its favour. A put's was shown as +6.4% beside a lower price. */
const evTxt = m => {        // a simulated average within two standard errors of zero is chance, so it gets no colour
  if (!ok(m.ev_usd)) return na;
  const se = ok(m.ev_se_usd) ? m.ev_se_usd : 0, x = Math.abs(m.ev_usd) < 0.005 ? 0 : m.ev_usd;
  return `<span class="${Math.abs(x) > 2 * se ? sgn(x) : ''}"${se ? ` title="Average of ${m.n_paths} simulated paths. Chance alone moves it by about ${usd(se, 0)} either way."` : ''}>${susd(x, 2)}${se ? ` <span class="muted">± ${usd(2 * se, 0)}</span>` : ''}</span>`;
};
const beMove = (x,down,d=1) => ok(x) ? spct(down ? -x : x, d) : na;
const num = (x,d=2) => ok(x) ? fix(x,d) : na;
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
// Called on every mouse move: re-parse and measure only when the text changes; move by transform (no layout).
let tipHtml = null, tipW = 0, tipH = 0;
function tip(e, html) {
  const t = $('tip'); if (!e) { if (tipHtml !== null) { t.style.display='none'; tipHtml = null; } return; }
  if (html !== tipHtml) { t.innerHTML = html; t.style.display='block'; tipHtml = html; tipW = t.offsetWidth; tipH = t.offsetHeight; }
  t.style.transform = `translate3d(${Math.min(e.clientX+14, innerWidth-tipW-8)}px,${Math.min(e.clientY+14, innerHeight-tipH-8)}px,0)`;
}
document.addEventListener('mousemove', e => { const n = e.target.closest && e.target.closest('[data-tip]'); if (n) tip(e, esc(n.dataset.tip)); else if (!e.target.closest || !e.target.closest('svg:not(.ladder):not(.lv-svg)')) tip(); });

/* ── Page sections ────────────────────────────────────────────────────── */
const gates = list => (list||[]).map(g => `<span class="gate ${g.hard?'hard':''}">${esc(g.text)}</span>`).join('');
const coinBtn = c => `<button class="link" data-coin="${esc(c)}">${esc(c)}</button>`;
const EV = {oos_scoreboard:'from its walk-forward test', conservative_prior:'an untested prior'};

"""

JS_TABS_EVENTS = r"""const RENDER = {desk:renderDesk, trade:renderTrade, signals:renderSignals, carry:renderCarry, book:renderBook, lab:renderLab, odds:renderOdds, levels:renderLevels, coin:renderCoin, replay:renderReplay};
function show(tab) {
  S.tab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id==='tab-'+tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab===tab));
  syncNav(tab); rememberTab(tab);
  paint();
  if (tab === 'odds') requestAnimationFrame(fitFans);
  if (tab === 'book') {
    if (!S.plans.loading && (!S.plans.data || (Date.now() - (S.plans.at || 0)) > 30000)) loadPlans(false);
  }
  if (tab === 'coin' && !S.levels.loading && (!S.levels.result || S.levels.result.coin !== S.levels.coin)) runLevels();
  if (tab === 'levels') {
    if (!S.levels.result && !S.levels.loading) runLevels();
    if (!S.levels.sweeps.autoRan && !S.levels.sweeps.loading) { S.levels.sweeps.autoRan = true; runSweeps(false); }
  }
  if (tab === 'replay') {
    if (!S.replay.stats) loadReplayStats();
  }
}
function paint(force) {
  if (!S.data) return; head(S.data);
  const pane = $('tab-'+S.tab);
  /* Do not redraw under someone who is typing or choosing */
  if (!force && pane.contains(document.activeElement) && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (S.tab==='odds') { renderOdds(); return; }     /* needs no market scan */
  if (S.tab==='levels') { renderLevels(); return; }
  if (S.tab==='coin') { renderCoin(); return; }
  if (S.tab==='replay') { renderReplay(); return; }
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
function ticketCooldownBanner(t) {
  const tg = t && t.tilt_guard ? t.tilt_guard : null;
  if (!tg || !tg.triggered) return '';
  const hi = tg.severity === 'high_tilt';
  const rTxt = (tg.reasons || []).map(x => esc(x)).join(' ');
  return `<div class="tilt-banner${hi ? ' high' : ''}">
    <div class="ec-banner-head"><span>SOFT COOLDOWN GUARD (${hi ? 'HIGH TILT' : 'SOFT COOLDOWN'})</span><span class="tier SPECULATIVE">${tg.consecutive_losses || 0} loss streak · ${ok(tg.daily_loss_util_pct) ? num(tg.daily_loss_util_pct, 0) : 0}% daily cap</span></div>
    <div>${rTxt}</div>
    <div class="muted" style="font-size:11.5px;margin-top:3px">${esc(tg.prompt || '')}</div>
    <label class="tilt-ack"><input type="checkbox" id="tk-tilt-ack"/> I paused and confirm this trade still passes my written rules (optional soft check)</label>
  </div>`;
}
function ticketHtml(t) {
  const hard = t.gates.filter(g=>g.hard), soft = t.gates.filter(g=>!g.hard);
  const act = hard.length ? `<p class="liq">This ticket cannot be opened, even on paper: ${hard.map(g=>esc(g.text)).join(' ')}</p>` :
    `${soft.length?`<label class="f">Why trade against this? ${soft.map(g=>esc(g.text)).join(' ')}<textarea id="tk-reason" rows="2" placeholder="Required. It is stored with the trade."></textarea></label>`:''}<button class="btn go" data-open="${esc(t.ticket_id)}">Open on paper</button>`;
  const copy = `<button class="btn" data-copy="${esc(t.summary_text)}">Copy plan</button>`;
  const cdHtml = ticketCooldownBanner(t);
  if (t.kind==='carry') return dlgHead(`${esc(t.coin)} funding carry`)+cdHtml+`<div class="two"><dl><dt>Buy spot</dt><dd>${num(t.spot_qty,4)} ${t.spot_pair?esc(t.spot_pair)+' at '+px(t.spot_px):'on a DEX'}</dd><dt>Short perp</dt><dd>${num(t.perp_qty,4)} at ${px(t.perp_px)}, ${num(t.perp_leverage,1)}x</dd><dt>Capital</dt><dd>${usd(t.capital_usd,2)}</dd><dt>Perp margin</dt><dd>${usd(t.perp_margin_usd,2)}</dd></dl><dl><dt>Net yield</dt><dd>${spct(t.net_capital_apr)} a year</dd><dt>Breakeven</dt><dd>${hrs(t.breakeven_hours)}</dd><dt>Round-trip cost</dt><dd>${usd(t.round_trip_cost_usd,2)}</dd><dt>Add margin at</dt><dd class="warn">${px(t.rebalance_px)}</dd><dt>Perp liquidation</dt><dd class="liq">${px(t.perp_liq_px)}</dd></dl></div><h3>Exit rules</h3>${t.exit_rules.map(x=>`<p>${esc(x)}</p>`).join('')}${t.warnings.map(x=>`<p class="warn">${esc(x)}</p>`).join('')}<div style="margin-top:14px">${act} ${copy}</div><p class="err" id="tk-err" role="alert"></p>`;
  return dlgHead(`${esc(t.coin)} ${esc(t.side)}, ${esc(t.playbook_name)}`)+cdHtml+`<p class="muted">${esc(t.rationale)}</p>${rail(t.rail,true)}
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
  // Shorts did not pass a test, so a short lean is shown as "stay in cash", with no size and nothing to stage
  const noTrade = k.side==='short';
  return `<p><b class="${k.evidence==='supported'?'good':k.evidence==='weak'?'warn':'muted'}">${noTrade?`${esc(k.coin)}: no tested trade, stay in cash`:esc(k.headline)}</b></p><p class="muted">${noTrade?'The trend is down. ':''}${esc(k.evidence_text)}</p><dl>${noTrade?`
    <dt>Downtrend ends if</dt><dd>a daily close above ${px(k.flip_px)}</dd>`:k.side?`
    <dt>Size</dt><dd>${esc(k.side)} ${num(k.qty,4)} ${esc(k.coin)}, about ${usd(k.notional_usd)}</dd><dt>Risk at the stop</dt><dd>${usd(k.risk_usd,2)} (${num(k.risk_pct,2)}%)</dd>
    <dt>Exit</dt><dd>stop ${px(k.stop_px)} (${pct(k.stop_frac,1)} away), or after ${k.hold_days} days</dd><dt>Lean ends if</dt><dd>a daily close ${k.side==='long'?'below':'above'} ${px(k.flip_px)}</dd>`:''}
    <dt>Options, one week</dt><dd>${o?`${pct(o.p_below,0)} finish lower, normal move ${pct(o.sd_frac,1)}${ok(o.p_touch_stop)?`, ${pct(o.p_touch_stop,0)} touch the stop`:''}<br/><span class="muted">A price, not a checked forecast; Deribit's ranges ran too wide in the 2021 to 2026 check. Use 7 Odds for checked odds.</span>`:'unavailable'}</dd></dl>
    ${k.side&&!noTrade?`<div class="two"><div><h3>For</h3><ul>${li(k.reasons_for,'')}</ul></div><div><h3>Against</h3><ul>${li(k.reasons_against,'')}</ul></div></div><button class="btn go" data-call="${esc(k.coin)}|${k.risk_pct}">Size this on paper</button>`:''}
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
  ${d.chart_read ? renderChartReadCard(d.chart_read, { compact: true, title: 'Daily Chart Read', actionsHtml: `<button type="button" class="btn go" data-levels="${esc(c)}">Open Full Levels &amp; Timeframes</button>` }) : ''}
  <div class="two" style="margin-top:12px"><dl><dt>Funding now</dt><dd>${spct(d.funding_apr)} a year</dd><dt>7-day average</dt><dd>${spct(d.funding_7d_avg_apr)}</dd><dt>Realized vol, 20 days</dt><dd>${pct(d.rv20,0)}</dd><dt>Daily range (ATR)</dt><dd>${pct(d.atr_pct)}</dd></dl><dl><dt>Open interest</dt><dd>${big(d.open_interest_usd)}</dd><dt>24h volume</dt><dd>${big(d.day_volume_usd)}</dd><dt>Spread</dt><dd>${ok(d.spread_bps)?num(d.spread_bps,1)+' bps':na}</dd><dt>Venue maximum</dt><dd>${d.max_leverage}x</dd></dl></div>
  <div class="two"><div><h3>Funding, last 7 days</h3><div id="ch-f"></div><p class="muted">Above zero, longs pay shorts.</p></div><div><h3>Highest safe leverage by stop distance</h3><div id="ch-lv"></div></div></div>
  <h3>Plan your own trade</h3><form id="f-man"><div class="row2"><label class="f">Side<select name="side"><option>long</option><option>short</option></select></label><label class="f">Stop price<input name="stop_px" type="number" step="any" required value="${sug('long')}"/></label><label class="f">Target price, optional<input name="target_px" type="number" step="any"/></label><label class="f">Hold, hours<input name="hold_hours" type="number" min="1" value="72"/></label><button class="btn go" style="margin-bottom:10px">Size it</button><button type="button" class="btn" style="margin-bottom:10px" data-sim="${esc(c)}">Open in Trade lab</button></div></form><p class="err" id="cp-err" role="alert"></p>
  <h3>Cost to trade right now</h3>${d.slippage.length?`<table><thead><tr><th>Size</th><th class="n">Buy slippage</th><th class="n">Sell slippage</th></tr></thead><tbody>${d.slippage.map(x=>`<tr><td>${usd(x.notional)}</td><td class="n">${ok(x.entry_slippage_bps)?num(x.entry_slippage_bps,1)+' bps':na}</td><td class="n">${ok(x.exit_slippage_bps)?num(x.exit_slippage_bps,1)+' bps':na}${x.fully_filled?'':' <span class="liq">book too thin</span>'}</td></tr>`).join('')}</tbody></table>`:'<p class="muted">The order book could not be read.</p>'}`);
  mountCoinPeek(c, d.candles);
  chart('ch-f', {kind:'bar', h:130, zero:true, series:[{name:'Funding', pts:d.funding_7d.map((k,i)=>[i,k.apr])}], yf:v=>pct(v,0), label:'Hourly funding, yearly rate', tip:(p,i)=>`${when(d.funding_7d[i].t)}: ${spct(p[1])} a year`, empty:'No funding history.'});
  chart('ch-lv', {h:170, series:[{name:'long', color:'var(--long)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.long])},{name:'short', color:'var(--short)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.short])}], yf:v=>num(v,0)+'x', xf:v=>num(v,0)+'% stop', label:'Highest safe leverage by stop distance', tip:p=>{const k=d.leverage_curve.find(q=>q.stop_pct===p[0]); return `${p[0]}% stop: long ${num(k.long,1)}x, short ${num(k.short,1)}x`;}});
  if (CALL_COINS.includes(c)) loadCall(c);
  $('f-man').side.onchange = e => { $('f-man').stop_px.value = sug(e.target.value); };
}

/* ── Events ───────────────────────────────────────────────────────────── */
document.addEventListener('toggle', e => {
  const t = e.target;
  if (t && t.id === 'lv-dr-says') S.levels.drawers.says = !!t.open;
  else if (t && t.id === 'lv-dr-tested') S.levels.drawers.tested = !!t.open;
}, true);
document.addEventListener('click', async e => {
  const t = e.target.closest('button,a,td[data-hm],[data-lvpick],[data-lvraw],[data-lvlayer],[data-lvclear],[data-lvradar]'); if (!t) return;
  const ds = t.dataset || {};
  const lvPickAttr = t.getAttribute('data-lvpick');
  const lvRawAttr = t.getAttribute('data-lvraw');
  if (lvPickAttr !== null) {
    const item = S.levels.pickItems[+lvPickAttr];
    if (item) selectLadderLevel(item);
  }
  else if (lvRawAttr !== null) {
    const [p, k, lbl, pt, u] = lvRawAttr.split('|');
    selectLadderLevel({ price: +p, kind: k || 'Level', label: lbl || 'Level', p_touch: pt ? +pt : null, usd: u ? +u : null });
  }
  else if (ds.lvview) {
    S.levels.view = ds.lvview === 'ladder' ? 'ladder' : 'chart';
    try { localStorage.setItem('crypto-levels-view', S.levels.view); } catch {}
    paintLevels();
  }
  else if (ds.lviv) {
    S.levels.iv = LV_IV_WORD[ds.lviv] ? ds.lviv : '1d';
    if (S.levels.view !== 'chart') S.levels.view = 'chart';
    paintLevels();
  }
  else if (ds.crsetup) {
    const read = lvActiveChartRead(S.levels);
    const s = read && Array.isArray(read.quick_setups) ? read.quick_setups.find(x => x.side === ds.crsetup) : null;
    if (s) {
      Object.assign(S.levels.plan, { entry: '', stop: String(s.stop), target: String(s.target), ctx: s.stop_key || '', tctx: s.target_key || '' });
      S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
      paintPlan();
      autoCheckPlanIfReady();
    }
  }
  else if (ds.lvzoom) {
    S.levels.zoom = ds.lvzoom === 'fit' ? 'fit' : 'recent';
    if (S.levels.result) pcZoom('levels:' + S.levels.result.coin + ':' + (S.levels.iv || '1d'), S.levels.zoom);
    paintLevels();
  }
  else if (ds.lvpullback) { S.levels.showPullback = !S.levels.showPullback; paintLevels(); }
  else if (ds.lvlayer) {
    if (ds.lvlayer in S.levels.layers) { S.levels.layers[ds.lvlayer] = !S.levels.layers[ds.lvlayer]; paintLevels(); }
  }
  else if (ds.lvclear) { S.levels.pick = null; syncChartOverlays(); const el = $('lv-inspector'); if (el && S.levels.result) el.innerHTML = levelInspectorCard(S.levels.result); }
  else if (ds.lvplan) { const [role, p, key] = ds.lvplan.split('|'); setPlanLine(role, +p, key); autoCheckPlanIfReady(); }
  else if (ds.lvplanpick) { const pk = S.levels.pick; if (pk) { setPlanLine(ds.lvplanpick, pk.price, pk.card_key || ''); autoCheckPlanIfReady(); } }
  else if (ds.planclear) { clearPlan(); }
  else if (ds.plancheck) { runPlanCard(); }
  else if (ds.planexport) { planExport(ds.planexport); }
  else if (ds.plansuggest) { runSuggest(); }
  else if (ds.planuse) { useSuggested(ds.planuse); }
  else if (ds.planlog) { planLog(); }
  else if (ds.openjournal) {
    show('book');
    loadPlans(false);
    requestAnimationFrame(() => { const el = $('book-plans-wrap'); if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
  }
  else if (ds.plansrefresh) { loadPlans(true); }
  else if (ds.plansfilter) { S.plans.filter = ds.plansfilter; paintPlanJournal(); }
  else if (ds.riv) { S.replay.interval = ds.riv; renderReplay(); }
  else if (ds.rnew) { startReplayNew(); }
  else if (ds.rside) { S.replay.form.side = ds.rside; renderReplay(); }
  else if (ds.rpass) { commitReplay('pass'); }
  else if (ds.rstep !== undefined) { stepReplay(+ds.rstep); }
  else if (ds.rset) { const [role, p] = ds.rset.split('|'); S.replay.form[role] = String(p); renderReplay(); }
  else if (ds.lvradar) {
    S.levels.sweeps.open = !S.levels.sweeps.open;
    const rad = $('levels-radar');
    if (rad) { rad.innerHTML = sweepsRadar(S.levels); if (rad.scrollIntoView) rad.scrollIntoView({behavior:'smooth', block:'nearest'}); }
  }
  else if (ds.tab) show(ds.tab);
  else if (ds.coinpage) openCoin(ds.coinpage);
  else if (ds.sim) { const [c, sd, sp] = ds.sim.split('|'); openTradeLab(c, sd, sp); }
  else if (ds.odds) { Object.assign(S.odds, {coin:ds.odds, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); }
  else if (ds.lvcoin || ds.levels) { if ($('dlg') && $('dlg').open) $('dlg').close(); S.levels.coin = ds.lvcoin || ds.levels; S.levels.result = null; S.levels.pick = null; show('levels'); syncLevelsHeader(); runLevels(); }
  else if (ds.lvmap) { try { await api('levels-map', {}); } catch {} pollLevels(); }
  else if (ds.lvsweeps) { runSweeps(true); }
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
  if (t.dataset && t.dataset.planmeta) { S.levels.plan[t.dataset.planmeta] = t.value; return; }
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
  const t = e.target;
  if (t.dataset && t.dataset.planmeta) { S.levels.plan[t.dataset.planmeta] = t.value; return; }
  const f = t.form; if (f && f.id==='f-odds' && t.name) S.odds[t.name] = t.value;
  if (f && f.id==='f-plan' && t.name in S.levels.plan) { S.levels.plan[t.name] = t.value.trim(); S.levels.planRes = null; syncChartOverlays(); }
  if (f && f.id==='f-replay' && t.name in S.replay.form) { S.replay.form[t.name] = t.value.trim(); mountReplayChart(); }
});
document.addEventListener('submit', async e => {
  e.preventDefault(); const f = e.target;
  if (f.id==='tl-form') { runSim(); return; }
  if (f.id==='f-replay') { const v = Object.fromEntries(new FormData(f)); ['entry','stop','target','hold','mode'].forEach(k => { S.replay.form[k] = String(v[k] ?? '').trim(); }); commitReplay(); return; }
  if (f.id==='f-coin') { const c = (new FormData(f).get('coin') || '').trim(); if (c) { document.activeElement.blur(); openCoin(/^k[A-Z]/.test(c) ? c : c.toUpperCase()); } return; }
  if (f.id==='f-levels') { const c = (new FormData(f).get('coin') || '').trim(); if (c) { S.levels.coin = c; S.levels.result = null; S.levels.pick = null; document.activeElement.blur(); syncLevelsHeader(); runLevels(); } return; }
  if (f.id==='f-odds') { Object.assign(S.odds, Object.fromEntries(new FormData(f))); document.activeElement.blur(); runOdds(); return; }
  if (f.id==='f-plan') { const v = Object.fromEntries(new FormData(f)); ['entry','stop','target','hold','risk'].forEach(k => { S.levels.plan[k] = String(v[k] ?? '').trim(); }); document.activeElement.blur(); runPlanCard(); return; }
  if (f.id==='f-man') { const v = Object.fromEntries(new FormData(f)); S.ticket = {manual:true, coin:S.coin, side:v.side, stop_px:v.stop_px, target_px:v.target_px, hold_hours:v.hold_hours}; $('cp-err').textContent=''; stage(); }
  if (f.id==='f-prof') { const m = $('prof-msg'); try { await api('profile', Object.fromEntries(new FormData(f))); m.className='good'; m.textContent='Saved. The next scan uses these settings.'; document.activeElement.blur(); showHudToast('Settings saved', 'good'); scan(); } catch (err) { m.className='liq'; m.textContent = err.message; } }
});
"""

JS_BOOT = r"""/*THEME_JS*/
$('b-scan').onclick = scan; $('b-theme').onclick = theme; $('b-density').onclick = toggleDensity;
if ($('cmd-dlg')) $('cmd-dlg').addEventListener('click', e => { if (e.target === $('cmd-dlg')) $('cmd-dlg').close(); });
addEventListener('resize', () => paint());
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
function routeHash() {
  const p = navParams(), tab = RENDER[p.get('tab')] ? p.get('tab') : 'desk', coin = (p.get('coin') || '').replace(/[^A-Za-z0-9]/g, '');
  if (tab === 'odds') { if (['BTC','ETH','SOL'].includes(coin.toUpperCase())) S.odds.coin = coin.toUpperCase(); show(tab); runOdds(); }
  else if (tab === 'coin') openCoin(coin || S.levels.coin);
  else if (tab === 'levels' && coin) { S.levels.coin = coin; S.levels.result = null; show(tab); }
  else { show(tab); if (coin) coinPanel(coin); }
}
window.addEventListener('hashchange', routeHash);
routeHash(); load();
(async () => { try { const w = await api('weather'); if ((w.lines || []).length) { $('weather-bar').textContent = w.lines.join('  ·  '); const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = ''; } } catch {} })();
"""
