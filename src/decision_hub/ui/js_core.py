"""State, formatters, `api`, tab switching, delegated events and the boot code.

Fragments of the one compiled `DECIDE_HTML` (`src/decision_hub/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_CORE = r"""'use strict';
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
"""

JS_TABS_EVENTS = r"""function show(tab) {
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
        source:v.source, signal_id:S.evalReq.signal_id || null, thesis_tag:v.thesis_tag, thesis_type:v.thesis_type || tctx.thesis_type || null,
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
"""

JS_BOOT = r"""$('b-theme').onclick = theme;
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
"""
