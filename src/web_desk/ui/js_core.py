"""State, fetch helpers, toasts, tabs, modals, the command palette, `loadAll` and the boot call.

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_CORE = """/*THEME_JS*/
/*UI_KIT_JS*/
let STATE = null;
let LIVE_TAPE_TIMER = null;
let CLOSING_PICK_ID = null;
let CLOSING_OPT_ID = null;
let LAST_TICKET_TEXT = '';
let LAST_STAGED_TICKET = '';
let LAST_STAGED_OBJ = null;
let LAST_SCAN_READ = null;
let RADAR_DIVERSIFY = false;
let SB_INIT_DONE = false;
let OH_INTEL_LOADED = false;
const BUSY_OPS = {};

async function apiFetch(url, opts = {}) {
  const resp = await fetch(url, opts);
  let data = null;
  try {
    data = await resp.json();
  } catch {
    data = { error: `HTTP ${resp.status} ${resp.statusText || 'Invalid response'}` };
  }
  if (!resp.ok) {
    throw new Error(data?.detail || data?.error || `HTTP ${resp.status}`);
  }
  if (data && typeof data === 'object' && data.error && data.ok === false) {
    throw new Error(data.error);
  }
  return data;
}

/* What went wrong, in words: a browser says "Failed to fetch" when the desk is not running. */
const whyText = err => /Failed to fetch|NetworkError|Load failed/i.test(String((err && err.message) || err)) ? 'the desk did not answer. Is `opt web` still running?' : String((err && err.message) || err || 'no reason given');
function setToast(msg, popTone) {
  const el = document.getElementById('status-toast');
  if (!popTone && /^Could not /.test(msg)) popTone = 'bad';
  if (el) { el.textContent = msg; el.title = msg; }
  if (popTone && typeof showHudToast === 'function') showHudToast(msg, popTone);
}

function showTab(id) {
  document.querySelectorAll('.tab').forEach(el => el.classList.remove('active'));
  document.querySelectorAll('#tabs button').forEach(el => {
    const on = el.dataset.tab === id;
    el.classList.toggle('active', on);
    el.setAttribute('aria-selected', on ? 'true' : 'false');
  });
  const pane = document.getElementById('tab-' + id);
  if (pane) pane.classList.add('active');
  syncNav(id);
  rememberTab(id);
  if (id === 'book') loadOptionsForensics(false);
}
/* A tab opened from the navigation also loads what it needs; code that opens one itself loads its own. */
function openTab(id) {
  showTab(id);
  if (id === 'sandbox') runSandbox();
  else if (id === 'options') loadOptionsScan(false);
  else if (id === 'discover') loadDiscover(false);
  else if (id === 'costs') loadCostBoard(false);
  else if (id === 'card' && !_CARD_DATA) openCard('SPY');
}
function routeHash() {
  const p = navParams(), tab = p.get('tab') || new URLSearchParams(location.search).get('tab') || 'today';
  const tk = (p.get('ticker') || '').toUpperCase().replace(/[^A-Z0-9.\\-]/g, '');
  if (tab === 'card' && tk) { openCard(tk); return; }
  if (tab === 'sandbox' && tk) document.getElementById('sb-tk').value = tk;
  openTab(document.getElementById('tab-' + tab) ? tab : 'today');
}
window.addEventListener('hashchange', routeHash);

let _OF_LOADING = false;
async function loadOptionsForensics(force=false) {
  if (!STATE) return;
  if (!force && STATE.options_forensics && !STATE.options_forensics.lazy) return;
  if (_OF_LOADING) return;
  _OF_LOADING = true;
  const ofEl = document.getElementById('b-opt-forensics');
  const ofMeta = document.getElementById('b-of-meta');
  if (ofEl && (!STATE.options_forensics || STATE.options_forensics.lazy)) {
    ofEl.innerHTML = '<p class="muted">Loading closed-trade options forensics…</p>';
  }
  try {
    const data = await apiFetch('/desk/api/options/forensics?limit=100');
    STATE.options_forensics = data;
    if (ofEl) ofEl.innerHTML = renderOptionsForensicsHtml(data);
    if (ofMeta && data) {
      const rng = Array.isArray(data.chain_archive_range) ? ` · archive ${data.chain_archive_range[0]}..${data.chain_archive_range[1]}` : '';
      ofMeta.textContent = `${data.reconstructed_count || 0}/${data.total_closed || 0} closed with archived paths${rng}`;
    }
  } catch (err) {
    if (ofEl) ofEl.innerHTML = `<p class="muted">Options forensics unavailable (${esc(err.message || String(err))}).</p>`;
  } finally {
    _OF_LOADING = false;
  }
}

function _anyModalOpen() {
  return !!document.querySelector('.modal-bg.open');
}
function _closeOpenModals() {
  document.querySelectorAll('.modal-bg.open').forEach(el => el.classList.remove('open'));
}
document.addEventListener('click', e => {
  if (e.target && e.target.classList && e.target.classList.contains('modal-bg')) _closeOpenModals();
});

const DESK_CMDS = [
  ['TODAY', 'Stocks today: the core sleeve and its orders'],
  ['SECTORS', 'Sector funds, ranked and rotating'],
  ['ALPHA', 'Skew, filings and other background'],
  ['BOOK', 'Your stock and option positions'],
  ['LAB', 'Studies, and whether the recordings ran'],
  ['SANDBOX', 'Payoff: shares against options'],
  ['OPTIONS', 'Option scans'],
  ['DISCOVER', 'Discover: screen 800 stocks'],
  ['RITUAL', 'Morning check'],
  ['SPY', 'Ticker card: SPY'],
  ['QQQ', 'Ticker card: QQQ'],
  ['NVDA', 'Ticker card: NVDA'],
  ['CHAIN SPY', 'Option chain for SPY'],
  ['SPY WB', 'Payoff for SPY'],
  ['SCAN bull_put', 'Scan bull puts, 60 to 120 days'],
  ['SCAN covered_call', 'Scan covered calls'],
  ['DECIDE', 'Find an idea or check one (/decide)'],
  ['CRYPTO', 'Crypto today (/crypto)'],
  ['GUIDE', 'How each screen works (/guide)'],
  ['THEME', 'Change colours: Dark, Slate or Paper'],
  ['DENSITY', 'More or less space between rows'],
];
function openDeskCmd() {
  const dlg = document.getElementById('cmd-dlg');
  const inp = document.getElementById('cmd-dlg-in');
  if (!dlg || !inp) return;
  inp.value = '';
  renderDeskCmd('');
  if (!dlg.open) dlg.showModal();
  inp.focus();
}
function renderDeskCmd(q) {
  const list = document.getElementById('cmd-dlg-list');
  if (!list) return;
  const s = String(q || '').trim().toLowerCase();
  const hits = DESK_CMDS.filter(([k, d]) => !s || k.toLowerCase().includes(s) || d.toLowerCase().includes(s))
    .concat(navMatches(s).map(n => [n.name, n.hint])).slice(0, 12);
  let html = hits.map(([k, d]) =>
    `<button class="cmd-item" type="button" onclick="pickDeskCmd('${esc(k)}')"><b>${esc(k)}</b><span class="muted">${esc(d)}</span></button>`
  ).join('');
  if (s && !hits.some(([k]) => k.toLowerCase() === s)) {
    html = `<button class="cmd-item" type="button" onclick="pickDeskCmd('${esc(q.trim())}')"><b>Run “${esc(q.trim().toUpperCase())}”</b><span class="muted">Ticker card or desk command</span></button>` + html;
  }
  list.innerHTML = html;
}
function pickDeskCmd(raw) {
  const dlg = document.getElementById('cmd-dlg');
  if (dlg && dlg.open) dlg.close();
  runCmdText(raw);
}
(function wireDeskCmd() {
  const dlg = document.getElementById('cmd-dlg');
  const inp = document.getElementById('cmd-dlg-in');
  if (!dlg || !inp) return;
  inp.addEventListener('input', () => renderDeskCmd(inp.value));
  inp.addEventListener('keydown', e => {
    if (e.key === 'Enter') { e.preventDefault(); pickDeskCmd(inp.value); }
  });
  dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
})();

document.addEventListener('keydown', e => {
  const cmdDlg = document.getElementById('cmd-dlg');
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') {
    e.preventDefault();
    openDeskCmd();
    return;
  }
  if (cmdDlg && cmdDlg.open) return;
  if (e.key === 'Escape' && _anyModalOpen()) { _closeOpenModals(); return; }
  if (document.activeElement && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) {
    if (e.key === 'Enter' && document.activeElement.id === 'cmd-in') runCmd();
    if (e.key === 'Escape') document.activeElement.blur();
    return;
  }
  if (_anyModalOpen() || e.ctrlKey || e.metaKey || e.altKey) return;
  if (navKey(e)) return;
  if (e.key === '/') { e.preventDefault(); openDeskCmd(); }
  else if (e.key === ':') { e.preventDefault(); document.getElementById('cmd-in').focus(); }
  else if (e.key === 't' || e.key === 'T') cycleTheme();
  else if (e.key === 'r') loadAll(true);
  else if (e.key === 'd') location.href = '/decide';
  else if (e.key === 'b' || e.key === 'B') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#stocks';
});

/* Days from today to an expiry. A stored row counts them from the evening its quote was taken. */
function daysLeft(day, fallback) {
  const t = Date.parse(String(day || '').slice(0, 10) + 'T00:00:00Z'), n = new Date();
  return isFinite(t) ? Math.max(0, Math.round((t - Date.UTC(n.getFullYear(), n.getMonth(), n.getDate())) / 864e5)) : fallback;
}
/* An option row's expiry and the days it has left. A calendar is named by two short dates and its first one comes from the legs. */
function expiryCell(r) {
  const name = String(r.expiration || ''), two = name.includes('/');
  const first = two ? (r.legs || []).map(l => String(l.expiration || '').slice(0, 10)).filter(Boolean).sort()[0] : name;
  return [two ? name : name.slice(5), daysLeft(first, r.dte)];
}
/* A credit spread's own quote: the bid is what crossing brings in, the ask is as far on the other side of the middle.
   Blank when the crossing price is not known. A limit is not a quote, and Test O1 measures fills from these two. */
function creditQuote(mid, cross) {
  const m = Number(mid || 0), c = Number(cross || 0), real = m > 0 && c > 0 && c <= m;
  return {mid_price: m, bid: real ? Number(c.toFixed(2)) : null, ask: real ? Number((2 * m - c).toFixed(2)) : null};
}
/* Dollars with the sign first: -$1,623, never $-1,623. `plus` also marks gains with a +. */
/* "2026-12-27T23:13" as a person writes it. A stamp with no zone is this computer's own time. */
function stampText(s) {
  const d = new Date(String(s || ''));
  return !s || isNaN(d) ? String(s || '') : d.toLocaleString([], { month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' });
}

function usd(v, d = 0, plus = false) {
  if (v == null || v === '' || !isFinite(Number(v))) return '—';
  const n = Number(v), t = Math.abs(n).toLocaleString('en-US', {minimumFractionDigits: d, maximumFractionDigits: d});
  return (n < 0 && /[1-9]/.test(t) ? '-' : plus ? '+' : '') + '$' + t;
}
function esc(s) {
  return String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
}

async function runCmd() {
  await runCmdText(document.getElementById('cmd-in').value);
}

async function runCmdText(input) {
  const raw = String(input || '').trim();
  if (!raw) {
    const box = document.getElementById('cmd-in');
    if (box) box.focus();
    setToast('Type a ticker or the name of a screen first');
    return;
  }
  if (navOpen(raw)) return;
  const parts = raw.split(/\\s+/);
  const cmd = parts[0].toUpperCase();
  const arg = (parts[1] || '').toUpperCase();
  if (cmd === 'DECIDE') { location.href = '/decide'; return; }
  if (cmd === 'CRYPTO') { location.href = '/crypto'; return; }
  if (cmd === 'GUIDE') { location.href = '/guide#stocks'; return; }
  if (cmd === 'THEME') { cycleTheme(); return; }
  if (cmd === 'DENSITY') { toggleDensity(); return; }
  if (['RITUAL','MORNING'].includes(cmd)) { showTab('ritual'); return; }
  if (['TODAY','SECTORS','ALPHA','BOOK','LAB'].includes(cmd)) { showTab(cmd.toLowerCase()); return; }
  if (cmd === 'SANDBOX') { showTab('sandbox'); await runSandbox(); return; }
  if (['DISCOVER','DISCOVERY','SCREEN','SCREENER','LENSES'].includes(cmd)) { showTab('discover'); await loadDiscover(false); return; }
  if (['OPTIONS','OPT','SCAN'].includes(cmd)) {
    showTab('options'); showOptSub('scan');
    if (arg) document.getElementById('oh-strat').value = arg.toLowerCase();
    await loadOptionsScan(false); return;
  }
  if (cmd === 'CHAIN') {
    if (arg) document.getElementById('oh-ch-tk').value = arg;
    showTab('options'); showOptSub('chain'); await loadWebChain(false); return;
  }
  if (arg === 'CHAIN') {
    document.getElementById('oh-ch-tk').value = cmd;
    showTab('options'); showOptSub('chain'); await loadWebChain(false); return;
  }
  if (['SKEW','GEX','EDGAR','MACRO','OCC'].includes(cmd)) { showTab('alpha'); return; }
  if (['REB','REBAL'].includes(cmd)) { showTab('book'); return; }
  if (arg === 'WB' || arg === 'SANDBOX') {
    document.getElementById('sb-tk').value = cmd;
    showTab('sandbox');
    await runSandbox();
    return;
  }
  await openCard(cmd);
}

"""

JS_LOAD_ALL = """function _ritualStoreKey() {
  const d = new Date();
  return 'ritual-done-' + d.getFullYear() + '-' + String(d.getMonth() + 1).padStart(2, '0') + '-' + String(d.getDate()).padStart(2, '0');
}
function _getRitualChecks() {
  try { return new Set(JSON.parse(sessionStorage.getItem(_ritualStoreKey()) || '[]')); } catch { return new Set(); }
}
function _saveRitualChecks(set) {
  try { sessionStorage.setItem(_ritualStoreKey(), JSON.stringify(Array.from(set))); } catch {}
}
function toggleRitualStep(stepNum) {
  const s = _getRitualChecks();
  if (s.has(stepNum)) s.delete(stepNum); else s.add(stepNum);
  _saveRitualChecks(s);
  renderMorningRitual();
}
function resetRitualChecklist() {
  _saveRitualChecks(new Set());
  renderMorningRitual();
  setToast('Morning checklist reset');
}
function _ritualTone(st) {
  const u = String(st || '').toUpperCase();
  if (['ALERT', 'RISK_OFF', 'ACTION_REQUIRED', 'STALE', 'STALE_DATA', 'OVER_CAP', 'PAUSE'].includes(u)) return 'bad';
  if (['DUE', 'REBALANCE_DUE', 'NEUTRAL', 'ELEVATED', 'REVIEW', 'NONE'].includes(u)) return 'warn';
  if (['CLEAR', 'ON_TARGET', 'RISK_ON', 'OPPORTUNITY', 'DO_NOTHING_DAY', 'OK', 'READY', 'FRESH'].includes(u) || u.includes('CLEAN')) return 'good';
  return 'info';
}

/* Older saved boards kept the name of the file here instead of the curve's shape. */
const vixTerm = (s, none) => ['CONTANGO', 'BACKWARDATION'].includes(s.vix_term) ? s.vix_term : none;
/* The curve is saved less often than the VIX beside it, so it says which close it is from. */
function vixCurveBlock(mp, s, none) {
  const svg = typeof vixCurveSvg === 'function' ? vixCurveSvg(mp.vix_curve || {}, mp.vix_term_label || s.vix_term) : '';
  if (!svg) return none;
  const day = mp.vix_curve_as_of || '', old = day && s.vix_as_of && day < s.vix_as_of;
  return svg + `<div class="${old ? 'warn' : 'muted'}" style="font-size:10.5px;text-align:right">Curve ${day ? 'from the ' + esc(day) + ' close' : 'has no date saved'}</div>`;
}
function renderMorningRitual() {
  if (!STATE) return;
  const mr = STATE.morning_ritual || {};
  const s = STATE.snapshot || {};
  const mp = STATE.alpha?.macro_plumbing || {};
  const vc = mp.vix_curve || {};
  const ht = STATE.portfolio_heat || {};
  const ew = STATE.execution_window || {};
  const fb = STATE.freshness_banner || {};
  const sg = STATE.sleeve_guard || STATE.rebalance?.sleeve_guard || {};
  const sf = mr.tfsa_safety || STATE.tfsa_safety || {};
  const reb = STATE.rebalance || {};
  const xr = STATE.cross_asset_regime || {};
  const steps = mr.steps || [];
  const checked = _getRitualChecks();
  const doneCnt = steps.filter(st => checked.has(st.step)).length;
  const totalSteps = Math.max(1, steps.length || 5);
  const progPct = Math.round((doneCnt / totalSteps) * 100);
  const grade = mr.status_grade || 'READY';
  const heroTone = _ritualTone(grade);

  // Hero Verdict Banner
  const heroEl = document.getElementById('r-hero');
  if (heroEl) {
    const clean0 = (mr.clean_setups || [])[0];
    const quickCtas = [
      (fb.prices_need_update || grade === 'STALE_DATA') ? `<button class="btn go" onclick="updatePricesLive(false)">Update prices Now</button>` : '',
      grade === 'ACTION_REQUIRED' ? `<button class="btn go" onclick="location.href='/now#tab=positions'">See the open exits</button>` : '',
      grade === 'REBALANCE_DUE' ? `<button class="btn go" onclick="showTab('book')">Review TFSA Rebalance →</button>` : '',
      clean0 ? `<button class="btn good-btn" onclick="openCard('${esc(clean0.ticker)}')">Inspect ${esc(clean0.ticker)}</button>` : '',
      `<button class="btn" onclick="scanLiveEtfs('bull_put')">Scan ETF spreads</button>`,
      `<button class="btn" onclick="showTab('discover');loadDiscover(false)">Discover 800+</button>`,
    ].filter(Boolean).join('');
    heroEl.innerHTML = `<div class="ritual-hero tone-${heroTone}">
      <div class="ritual-hero-top">
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <span class="muted" style="font-size:11px;font-weight:700;">Morning check</span>
          <span id="r-grade" class="pill ${heroTone}">${esc(grade.replace(/_/g, ' '))}</span>
          ${s.next_macro_event ? `<span class="mtag info">Next: ${esc(plainEvent(s.next_macro_event))}</span>` : ''}
        </div>
        <div class="btn-pair">${quickCtas}</div>
      </div>
      <div class="ritual-verdict">${esc(mr.next_action || 'Review the 5 pre-flight checks below before placing any order.')}</div>
      <div class="ritual-prog-wrap">
        <span class="muted" style="font-size:11.5px;white-space:nowrap"><b>${doneCnt} / ${totalSteps}</b> steps checked (${progPct}%)</span>
        <div class="ritual-prog-bar"><div class="ritual-prog-fill" style="width:${progPct}%"></div></div>
        <span class="muted" style="font-size:11px">${doneCnt === totalSteps ? '✓ Pre-flight complete' : 'Click step circles as you review'}</span>
      </div>
    </div>`;
  }
  const progTxt = document.getElementById('r-prog-txt');
  if (progTxt) progTxt.textContent = `${doneCnt} / ${totalSteps} reviewed`;
  const asofEl = document.getElementById('r-asof');
  if (asofEl) asofEl.textContent = mr.generated_at ? `Worked out ${stampText(mr.generated_at)}` : '';

  // 4-Tile Pre-Flight Telemetry Strip
  const kpiEl = document.getElementById('r-kpis');
  if (kpiEl) {
    const spyChg = Number(s.spy_chg_1d_pct || 0);
    const spyCol = spyChg >= 0 ? 'var(--good)' : 'var(--bad)';
    const spySpark = typeof sparkSvg === 'function' ? sparkSvg(STATE.spy_spark || [], {w: 108, h: 30}) : '';
    const vixTermLbl = mp.vix_term_label || vixTerm(s, '—');
    const vixCls = String(vixTermLbl).toUpperCase().includes('BACKWARD') ? 'bad' : (String(vixTermLbl).toUpperCase().includes('CONTANGO') ? 'good' : 'warn');
    const liqB = mp.fed_net_liquidity_b != null ? `$${(Number(mp.fed_net_liquidity_b)/1000).toFixed(2)}T` : '—';
    const liq4w = mp.fed_liq_chg_4w_b != null ? `${Number(mp.fed_liq_chg_4w_b)>=0?'+':''}${Number(mp.fed_liq_chg_4w_b).toFixed(0)}B` : '';
    const hPct = Math.min(100, Math.round((Number(ht.heat_pct||0) / Math.max(1, Number(ht.heat_cap_pct||10))) * 100));
    const openEqCnt = (STATE.book?.equity_picks || []).filter(p => String(p.status||'').toUpperCase() === 'OPEN').length;
    const openOptCnt = (ht.open_options || []).length;
    const fCls = fb.level === 'FRESH' ? 'good' : (fb.level === 'STALE' ? 'bad' : 'warn');
    const sgSt = String(sg.state || 'WAITING').toUpperCase();
    const sgCls = _ritualTone(sgSt);
    const o1Line = STATE.best_action?.o1_fill_meter || STATE.attribution?.execution_slippage?.o1_progress_line || '';
    kpiEl.innerHTML = `<div class="ritual-kpis">
      <div class="pulse-tile">
        <div class="pulse-head"><span>SPY, last 30 days</span><span class="pill ${_ritualTone(s.regime_posture)}">${esc(s.regime_posture || '—')}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.spy_last != null ? '$' + Number(s.spy_last).toFixed(2) : '—'}</div>
            <div class="pulse-sub"><span style="color:${spyCol};font-weight:700">${spyChg>=0?'+':''}${spyChg.toFixed(2)}% 1d</span><span>${esc(s.ohlcv_as_of || '')}</span></div>
          </div>
          <div>${spySpark}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span>VIX by time ahead</span><span class="pill ${vixCls}">${esc(vixTermLbl)}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.vix != null ? Number(s.vix).toFixed(1) : '—'}</div>
            <div class="pulse-sub"><span>Fed Liq ${esc(liqB)}</span>${liq4w ? `<span class="${Number(mp.fed_liq_chg_4w_b)>=0?'good':'bad'}">${esc(liq4w)}</span>` : ''}</div>
          </div>
          <div style="flex:1;max-width:160px">${vixCurveBlock(mp, s, '<span class="muted" style="font-size:10.5px">No curve</span>')}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span title="Risk in your open stock picks and paper options. All risk, at the top of the page, counts every book.">Stock risk, and the options market</span><span class="pill ${ew.flag ? 'bad' : (ew.window === 'OPTIMAL' ? 'good' : 'info')}">${esc(ew.flag || ew.window || 'OK')}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${Number(ht.heat_pct||0).toFixed(1)}% <span class="muted" style="font-size:12px">/ ${Number(ht.heat_cap_pct||10)}%</span></div>
            <div class="pulse-sub"><span>${openEqCnt} eq · ${openOptCnt} opt open</span><span>$${Number(ht.remaining_heat_usd||0).toFixed(0)} room</span></div>
          </div>
        </div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${hPct}%;background:${ht.status==='OVER_CAP'?'var(--bad)':ht.status==='ELEVATED'?'var(--warn)':'var(--good)'}"></div></div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span>Safety checks and data</span><span class="pill ${fCls}">${esc(fb.level === 'FRESH' ? 'Prices current' : (fb.level || 'CHECK'))}</span></div>
        <div class="pulse-main">
          <div>
            <div style="display:flex;gap:5px;flex-wrap:wrap;margin:2px 0 4px">
              <span class="pill ${sgCls}">Core sleeve: ${esc(plainWord(sgSt))}</span>
              <span class="pill ${_ritualTone(sf.cra_status === 'SAFE_INVESTOR' ? 'OK' : 'WARN')}">${esc(sf.cra_status || 'SAFE')}</span>
            </div>
            <div class="pulse-sub"><span>${esc(o1Line || fb.badge || 'All systems nominal')}</span></div>
          </div>
        </div>
      </div>
    </div>`;
  }

  // Enriched Step Payloads
  const sectors = STATE.sector_board || [];
  const favorSecs = sectors.filter(r => r.posture === 'FAVOR').slice(0, 4);
  const avoidSecs = sectors.filter(r => r.posture === 'AVOID').slice(0, 3);
  const openPicks = (STATE.book?.equity_picks || []).filter(p => String(p.status || '').toUpperCase() === 'OPEN');
  const openOpts = ht.open_options || [];
  const coreAlloc = s.core_allocation || [];
  const allocPalette = ['var(--good)', 'var(--blue)', 'var(--amber)', 'var(--muted)'];

  function _stepExtraHtml(st) {
    if (st.step === 1) {
      const favHtml = favorSecs.map(r => `<span class="mtag good" style="cursor:pointer" onclick="openCard('${esc(r.etf)}')">${esc(r.etf)} ${r.rs_63d_pct!=null?(r.rs_63d_pct>=0?'+':'')+Number(r.rs_63d_pct).toFixed(1)+'%':''}</span>`).join('');
      const avHtml = avoidSecs.map(r => `<span class="mtag bad" style="cursor:pointer" onclick="openCard('${esc(r.etf)}')">${esc(r.etf)} ${r.rs_63d_pct!=null?Number(r.rs_63d_pct).toFixed(1)+'%':''}</span>`).join('');
      return `<div class="ritual-step-body">
        <div class="mchips">
          ${xr.posture ? `<span class="mchip"><span>Backdrop</span><b>${esc(plainWord(xr.posture))}</b></span>` : ''}
          ${vc.vix9d != null ? `<span class="mchip"><span>VIX9D</span><b>${Number(vc.vix9d).toFixed(1)}</b></span>` : ''}
          ${vc.vix3m != null ? `<span class="mchip"><span>VIX3M</span><b>${Number(vc.vix3m).toFixed(1)}</b></span>` : ''}
          ${s.next_macro_event ? `<span class="mchip warn"><span>Next event</span><b>${esc(plainEvent(s.next_macro_event))}</b></span>` : ''}
        </div>
        ${(favHtml || avHtml) ? `<div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:6px;font-size:11.5px">
          ${favHtml ? `<span class="muted">Strong sectors</span><span class="tag-wrap">${favHtml}</span>` : ''}
          ${avHtml ? `<span class="muted" style="margin-left:4px">Weak sectors</span><span class="tag-wrap">${avHtml}</span>` : ''}
          <button class="btn" style="margin-left:auto" onclick="showTab('sectors')">Open Sectors</button>
        </div>` : ''}
      </div>`;
    }
    if (st.step === 2) {
      const alertsHtml = (mr.exit_alerts || []).length
        ? `<div style="display:flex;flex-wrap:wrap;gap:5px;margin-bottom:6px">${(mr.exit_alerts || []).map(a => `<span class="pill bad">${esc(a)}</span>`).join('')}</div>`
        : '';
      const rowsHtml = [
        ...openPicks.slice(0, 5).map(p => `<tr class="clickable" onclick="openCard('${esc(p.ticker)}')">
          <td><span class="tk-sym">${esc(p.ticker)}</span> <span class="mtag info">EQ</span></td>
          <td>${esc(p.playbook_id || '')}</td>
          <td class="num">$${Number(p.entry_price||0).toFixed(2)} → ${p.current_price!=null?'$'+Number(p.current_price).toFixed(2):'—'}</td>
          <td class="num ${(p.unrealized_pct||0)>=0?'good':'bad'}">${p.unrealized_pct!=null?(p.unrealized_pct>=0?'+':'')+Number(p.unrealized_pct).toFixed(1)+'%':'—'}</td>
          <td class="${p.exit_signal?'bad':'muted'}">${esc(p.exit_signal || 'OK')}</td></tr>`),
        ...openOpts.slice(0, 5).map(o => `<tr>
          <td><span class="tk-sym">${esc(o.ticker)}</span> <span class="mtag">OPT</span></td>
          <td>${esc(o.strategy_name || '')} (${o.dte!=null?o.dte+'d':'—'})</td>
          <td class="num">$${Number(o.net_credit||o.entry_price||0).toFixed(2)} · Risk $${Number(o.risk_usd||0).toLocaleString()}</td>
          <td class="num muted">Qty ${o.quantity ?? 1}</td>
          <td class="${o.exit_alert?'bad':'muted'}">${esc(o.exit_alert || 'HOLD')}</td></tr>`),
      ].join('');
      return `<div class="ritual-step-body">
        ${alertsHtml}
        ${rowsHtml ? `<div class="scroll"><table class="no-sort"><thead><tr><th>Position</th><th>Playbook</th><th class="num">Entry / Risk</th><th class="num">P&amp;L / Qty</th><th>Status</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>` : ''}
        <div style="display:flex;justify-content:flex-end;margin-top:6px"><button class="btn" onclick="location.href='/now#tab=positions'">Open All positions</button></div>
      </div>`;
    }
    if (st.step === 3) {
      const segs = coreAlloc.map((c, idx) => {
        const w = Math.max(0, Number(c.target_weight || 0) * 100);
        const tk = c.ticker === 'CASH' ? (STATE.profile?.cash_etf || 'SGOV') : c.ticker;
        return `<div style="width:${w.toFixed(1)}%;background:${allocPalette[idx % allocPalette.length]}" title="${esc(tk)}: ${w.toFixed(1)}%"></div>`;
      }).join('');
      const leg = coreAlloc.map((c, idx) => {
        const w = (Number(c.target_weight || 0) * 100).toFixed(1);
        const tk = c.ticker === 'CASH' ? (STATE.profile?.cash_etf || 'SGOV') + ' (Cash)' : c.ticker;
        return `<span class="mchip"><i style="display:inline-block;width:8px;height:8px;border-radius:2px;background:${allocPalette[idx % allocPalette.length]}"></i><span>${esc(tk)}</span><b>${w}%</b></span>`;
      }).join('');
      const actOrders = (reb.orders || []).filter(o => o.action === 'BUY' || o.action === 'SELL');
      const ordHtml = actOrders.length
        ? `<div class="tag-wrap" style="margin-top:6px"><span class="muted" style="font-size:11px">Pending orders:</span>${actOrders.map(o => `<span class="mtag ${o.action==='BUY'?'good':'bad'}">${esc(o.action)} ${o.delta_shares} ${esc(o.ticker)} (${usd(Math.abs(Number(o.delta_usd||0)))})</span>`).join('')}</div>`
        : '';
      return `<div class="ritual-step-body">
        ${segs ? `<div class="ritual-alloc-bar">${segs}</div><div class="mchips">${leg}</div>` : ''}
        ${ordHtml}
        <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-top:6px">
          <span class="mchip"><span>YTD Trades</span><b>${sf.trades_ytd ?? 0}</b></span>
          <span class="mchip"><span>15% Div Drag</span><b>$${Number(sf.total_tax_drag_usd_yr||0).toFixed(0)}/yr</b></span>
          ${sf.room_remaining_cad != null ? `<span class="mchip good"><span>TFSA Room</span><b>$${Number(sf.room_remaining_cad).toLocaleString()} CAD</b></span>` : ''}
          <button class="btn" style="margin-left:auto" onclick="showTab('book')">Open the core sleeve</button>
        </div>
      </div>`;
    }
    if (st.step === 4) {
      const setups = mr.clean_setups || [];
      if (!setups.length) {
        return `<div class="ritual-step-body" style="display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap">
          <span class="muted" style="font-size:12px">No zero-flag PROVEN/LEAD setups right now — patience is an edge.</span>
          <span class="btn-pair">
            <button class="btn" onclick="showTab('discover');loadDiscover(false)">Browse Discover 800+</button>
            <button class="btn" onclick="showTab('options');loadOptionsScan(false)">Options Hub</button>
          </span>
        </div>`;
      }
      return `<div class="ritual-step-body"><div class="ritual-setup-grid">${setups.map(x => `<div class="ritual-setup-card">
        <div style="display:flex;align-items:center;justify-content:space-between;gap:6px">
          <span><span class="tk-sym">${esc(x.ticker)}</span> <span class="mtag ${x.direction==='LONG'?'good':'bad'}">${esc(x.direction)}</span></span>
          <span class="pill ${x.tier==='VALIDATED'?'good':'info'}">${esc(x.tier)}</span>
        </div>
        <div style="font-size:12px;font-weight:600;color:var(--ink)">${esc(x.playbook)}</div>
        <div class="muted" style="font-size:11.5px;flex:1">${esc(x.summary || '')}</div>
        <div class="btn-pair" style="margin-top:4px">
          <button class="btn good-btn" onclick="openCard('${esc(x.ticker)}')">Ticker card</button>
          <button class="btn" onclick="document.getElementById('sb-tk').value='${esc(x.ticker)}';showTab('sandbox');runSandbox()">Payoff</button>
        </div>
      </div>`).join('')}</div></div>`;
    }
    if (st.step === 5) {
      const defTk = (mr.clean_setups && mr.clean_setups[0]?.ticker) || 'SPY';
      return `<div class="ritual-step-body" style="display:flex;align-items:center;gap:8px;flex-wrap:wrap">
        <input id="r-pm-tk" class="inp" style="width:110px" value="${esc(defTk)}" placeholder="Ticker" onkeydown="if(event.key==='Enter')openCard(this.value.trim().toUpperCase())"/>
        <button class="btn good-btn" onclick="openCard((document.getElementById('r-pm-tk')?.value||'SPY').trim().toUpperCase())">Check the evidence</button>
        <button class="btn" onclick="openQuickFillLog()">Log a fill</button>
        <button class="btn" style="margin-left:auto" onclick="showTab('lab')">Open Studies</button>
      </div>`;
    }
    return '';
  }

  const stepsEl = document.getElementById('r-steps');
  if (stepsEl) {
    stepsEl.innerHTML = steps.map(st => {
      const tone = _ritualTone(st.status);
      const isDone = checked.has(st.step);
      return `<div class="ritual-step tone-${tone}${isDone ? ' done' : ''}">
        <div class="ritual-step-head">
          <div class="ritual-step-left">
            <button type="button" class="ritual-check" onclick="toggleRitualStep(${st.step})" title="${isDone ? 'Mark unchecked' : 'Mark step reviewed'}">${isDone ? '✓' : st.step}</button>
            <span class="ritual-step-title">${esc(st.title)}</span>
          </div>
          <span class="pill ${tone}">${esc(st.status)}</span>
        </div>
        <div class="ritual-step-hl">${esc(st.headline)}</div>
        <div class="muted" style="font-size:12px">${esc(st.detail)}</div>
        ${_stepExtraHtml(st)}
      </div>`;
    }).join('') || '<div class="muted">No morning ritual steps returned.</div>';
  }
}

async function loadAll(refresh = false) {
  const url = '/desk/api/overview' + (refresh ? '?refresh=1' : '');
  try {
    STATE = await apiFetch(url);
  } catch (err) {
    const msg = err?.message || String(err);
    setToast('The desk did not answer. Press Refresh to try again (' + msg + ')');
    const tp = document.getElementById('t-plan');
    if (tp) tp.innerHTML = `<p class="bad">Desk backend unreachable (${esc(msg)}). Make sure <code>Launch_Options_Desk.bat</code> or <code>.venv\\Scripts\\opt.exe web</code> is running, then <button class="btn" onclick="loadAll(false)">Retry</button>.</p>`;
    return;
  }
  const s = STATE.snapshot || {};
  // The header comes from the last saved radar scan; say which session its numbers are from, and flag it when the
  // price database already holds a newer session than the scan used.
  const latestBar = STATE.health?.pipes?.ohlcv?.as_of || '';
  const older = (d) => !!(d && latestBar && d < latestBar);
  const from = (d) => older(d) ? `, ${plainDay(d)}` : '';
  const chg = Number(s.spy_chg_1d_pct || 0);
  setFact('tb-spy', s.spy_last != null ? `$${Number(s.spy_last).toFixed(2)} ${chg >= 0 ? '+' : ''}${chg.toFixed(1)}%${from(s.ohlcv_as_of)}` : 'not available',
    older(s.ohlcv_as_of) ? 'warn' : chg >= 0 ? 'good' : 'bad',
    older(s.ohlcv_as_of) ? `From the last saved scan (${s.ohlcv_as_of}); prices through ${latestBar} are stored. Press Refresh to rescan.` : `Close of ${s.ohlcv_as_of || 'an unknown session'}`);
  setFact('tb-vix', s.vix != null ? `${Number(s.vix).toFixed(1)} ${vixTerm(s, '')}`.trim() + from(s.vix_as_of) : 'not available', older(s.vix_as_of) ? 'warn' : '',
    older(s.vix_as_of) ? `VIX reading from ${s.vix_as_of}; newer prices are stored.` : `VIX, the expected swing in the S&P 500, as of ${s.vix_as_of || 'an unknown day'}`);
  setFact('tb-regime', plainWord(s.regime_posture || '—'), s.regime_posture === 'RISK_ON' ? 'good' : s.regime_posture === 'RISK_OFF' ? 'bad' : 'warn');

  const ew = STATE.execution_window || {};
  setFact('tb-exec', plainWord(ew.flag || ew.window || 'UNKNOWN'), ew.window === 'OPTIMAL_OPRA_WINDOW' ? 'good' : /OPEN_WIDE|1400/.test(ew.flag || '') ? 'warn' : '', ew.note || '');
  const ht = STATE.portfolio_heat || {};
  if (ht.heat_cap_usd != null) {
    setFact('tb-heat', `${Number(ht.heat_pct || 0).toFixed(1)}%, limit ${Number(ht.heat_cap_pct || 10).toFixed(0)}% (${usd(ht.total_heat_usd || 0)} of ${usd(ht.heat_cap_usd || 0)})`,
      ht.status === 'OVER_CAP' ? 'bad' : ht.status === 'ELEVATED' ? 'warn' : '');
  }
  const sg = STATE.sleeve_guard || STATE.rebalance?.sleeve_guard || {};
  const sgSt = String(sg.state || 'WAITING').toUpperCase();
  const sgCls = sgSt === 'OK' ? 'good' : (sgSt === 'PAUSE' ? 'bad' : (sgSt === 'REVIEW' ? 'warn' : 'info'));
  const sgTip = `The core sleeve's stop rule: ${plainWord(sgSt)} (${sg.sessions || 0} sessions${sg.as_of ? ' as of ' + sg.as_of : ''}). ${sg.rules || 'docs/CORE_SLEEVE_STOP_RULES.md'}`;
  setFact('tb-guard', plainWord(sgSt), sgCls === 'info' ? '' : sgCls, sgTip);
  const gel = document.getElementById('t-guard');
  if (gel) { gel.textContent = 'Stop rule: ' + plainWord(sgSt); gel.className = 'pill ' + sgCls; gel.title = sgTip; }
  const xr = STATE.cross_asset_regime || {};
  if (xr.posture) {
    const xp = String(xr.posture);
    setFact('tb-xregime', plainWord(xp), xp === 'RISK_ON_QUIET' ? 'good' : (xp === 'EVENT_SHOCK_BACKWARDATION' || xp === 'MACRO_HEADWIND_DEFENSIVE' ? 'bad' : 'warn'),
      `${xr.headline || ''} Press to open Theses.`);
  }
  setFact('tb-macro', plainEvent(s.next_macro_event) || 'nothing dated');
  document.getElementById('t-asof').textContent = stampText(s.generated_at);

  // Said here only when prices and option quotes are current; any stale side panel is shown in the notice above.
  const fb = STATE.freshness_banner || {}, tbFresh = document.getElementById('tb-fresh');
  if (tbFresh) {
    setFact('tb-fresh', 'Prices & chains current', 'good', fb.detail || '');
    if (tbFresh.parentElement) tbFresh.parentElement.hidden = fb.level !== 'FRESH';
  }
  const btnPx = document.getElementById('btn-upd-prices'), btnAl = document.getElementById('btn-upd-alpha');
  if (btnPx) btnPx.title = fb.prices_need_update ? 'Stored prices are behind the latest session' : 'Prices are up to date';
  if (btnAl) btnAl.title = fb.alpha_need_update ? 'Stored option quotes are behind the latest session' : 'Option quotes are up to date';

  // [0] Morning Ritual
  renderMorningRitual();

  renderTodayAnswer(STATE.today_answer);

  // [1] Profit Loop Summary Strip (Core TFSA, O1 SPY, Crypto Trend, Next Unlock & Server)
  const plEl = document.getElementById('t-profit-loop');
  const plCards = STATE.profit_loop?.cards || [];
  if (plEl && plCards.length) {
    plEl.innerHTML = plCards.map(c => {
      const cls = c.status === 'OK' ? 'good' : (c.status === 'WARN' ? 'warn' : 'info');
      return `<div class="subcard" style="padding:8px 10px">
        <div class="subcard-head" style="margin-bottom:2px"><span class="muted" style="font-size:11px;font-weight:700">${esc(c.title)}</span>${c.status === 'INFO' ? '' : `<span class="pill ${cls}">${c.status === 'WARN' ? 'Look' : 'OK'}</span>`}</div>
        <div style="font-weight:700;font-size:13px;color:var(--ink-strong)">${esc(c.headline)}</div>
        <div class="muted" style="font-size:11px;margin-top:2px">${esc(c.subline)}</div>
      </div>`;
    }).join('');
  } else if (plEl) {
    const plc = document.getElementById('t-profit-loop-card');
    if (plc) plc.style.display = 'none';
  }

  // [1] Market & Vol Telemetry Strip (SPY 30d tape, CBOE VIX Term Structure, Liquidity & Heat)
  const mp = STATE.alpha?.macro_plumbing || {};
  const vc = mp.vix_curve || {};
  const spyChg = Number(s.spy_chg_1d_pct || 0);
  const spyCol = spyChg >= 0 ? 'var(--good)' : 'var(--bad)';
  const spySpark = typeof sparkSvg === 'function' ? sparkSvg(STATE.spy_spark || [], {w: 138, h: 36}) : '';
  const vixTermLbl = mp.vix_term_label || vixTerm(s, '—');
  const vixTermCls = String(vixTermLbl).toUpperCase().includes('BACKWARD') ? 'bad' : (String(vixTermLbl).toUpperCase().includes('CONTANGO') ? 'good' : 'warn');
  const hPctMini = Math.min(100, Math.round((Number(ht.heat_pct||0) / Math.max(1, Number(ht.heat_cap_pct||10))) * 100));
  const liqB = mp.fed_net_liquidity_b != null ? `$${(Number(mp.fed_net_liquidity_b)/1000).toFixed(2)}T` : null;
  const liq4w = mp.fed_liq_chg_4w_b != null ? `${Number(mp.fed_liq_chg_4w_b)>=0?'+':''}${Number(mp.fed_liq_chg_4w_b).toFixed(0)}B` : null;
  const pulseEl = document.getElementById('t-pulse');
  if (pulseEl) {
    pulseEl.innerHTML = `
      <div class="pulse-tile">
        <div class="pulse-head"><span>SPY, last 30 days</span><span class="pill ${s.regime_posture==='RISK_ON'?'good':s.regime_posture==='RISK_OFF'?'bad':'warn'}">${esc(s.regime_posture || '—')}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.spy_last != null ? '$' + Number(s.spy_last).toFixed(2) : '—'}</div>
            <div class="pulse-sub"><span style="color:${spyCol};font-weight:700">${spyChg>=0?'+':''}${spyChg.toFixed(2)}% on the day</span><span>${esc(s.ohlcv_as_of || '—')}</span></div>
          </div>
          <div>${spySpark}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span>VIX by time ahead</span><span class="pill ${vixTermCls}">${esc(vixTermLbl)}</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${s.vix != null ? Number(s.vix).toFixed(1) : '—'}</div>
            <div class="pulse-sub"><span>30-day VIX</span><span>${esc(s.vix_as_of || '')}</span></div>
          </div>
          <div style="flex:1;max-width:210px">${vixCurveBlock(mp, s, '<span class="muted" style="font-size:11px">Press Update options data for the other dates</span>')}</div>
        </div>
      </div>
      <div class="pulse-tile">
        <div class="pulse-head"><span title="Risk in your open stock picks and paper options. All risk, at the top of the page, counts every book.">Money in the system, and stock risk</span><span class="pill ${ht.status==='OVER_CAP'?'bad':ht.status==='ELEVATED'?'warn':'good'}">${Number(ht.heat_pct||0).toFixed(1)}% / ${Number(ht.heat_cap_pct||10)}%</span></div>
        <div class="pulse-main">
          <div>
            <div class="pulse-val">${liqB ? esc(liqB) : ('$' + Number(ht.remaining_heat_usd||0).toFixed(0))}</div>
            <div class="pulse-sub">${liqB ? `<span>Fed net liquidity</span>${liq4w ? `<span class="${Number(mp.fed_liq_chg_4w_b)>=0?'good':'bad'}">4w ${esc(liq4w)}</span>` : ''}` : `<span>Risk you can still add</span><span>${esc(STATE.profile?.cash_etf||'SGOV')} ${esc(STATE.cash_yield_label||'')}</span>`}</div>
          </div>
        </div>
        <div class="bar-wrap"><div class="bar-fill" style="width:${hPctMini}%;background:${ht.status==='OVER_CAP'?'var(--bad)':ht.status==='ELEVATED'?'var(--warn)':'var(--good)'}"></div></div>
      </div>`;
  }

  // [1] Other ideas and the 0 to 240 day evidence strip
  const ba = STATE.best_action || {};
  document.getElementById('t-o1-meter').textContent = ba.o1_fill_meter || STATE.attribution?.execution_slippage?.o1_progress_line || '';
  const o1Paper = !!STATE.today_answer?.o1?.paper_only, o1Why = STATE.today_answer?.o1?.text || '';
  document.getElementById('t-best-actions').innerHTML = (ba.actions || []).map(a => {
    const paper = o1Paper && a.slot === 'TAXABLE_OPTIONS' ? `<span class="pill warn" title="${esc(o1Why)}">PAPER ONLY</span> ` : '';
    const cls = ['PROVEN','PROMISING'].includes(a.evidence_label) ? 'good' : (a.evidence_label === 'WAIT' ? 'info' : 'warn');
    const tk0 = (a.tickers || [])[0] || '';
    const stageBtn = tk0 ? `<button class="btn" onclick="openCard('${esc(tk0)}')">Inspect ${esc(tk0)}</button>` : '';
    const chips = typeof metricChipsHtml === 'function' ? metricChipsHtml(`${a.prob_text || ''} ${a.why || ''}`) : '';
    return `<div class="subcard">
      <div class="subcard-head"><span>${paper}<span class="pill ${cls}">${esc(a.evidence_label)}</span> <span class="pill info">${esc(a.account)}</span></span>${stageBtn}</div>
      <div style="font-weight:700;color:var(--ink-strong)">${esc(a.headline)}</div>
      ${chips}
      <div style="font-size:12px;margin-top:4px" class="good">${esc(a.prob_text)}</div>
      ${a.sizing_text ? `<div style="font-size:12px;margin-top:4px"><b>Sizing:</b> ${esc(a.sizing_text)}</div>` : ''}
      <div class="muted" style="font-size:11.5px;margin-top:4px">${esc(a.why)}</div>
    </div>`;
  }).join('') || '<div class="muted">Best-action summary unavailable until OHLCV cache loads.</div>';

  document.querySelector('#t-dte-strip tbody').innerHTML = (ba.dte_rows || []).map((r, idx) => {
    const bCls = r.evidence_label === 'PROMISING' ? 'good' : (r.evidence_label === 'CLOSED' ? 'bad' : 'warn');
    const pwin = r.p_win != null ? `${(r.p_win*100).toFixed(0)}% (n=${r.n_backtest||0})` : '—';
    const pfTail = r.pf != null ? `PF ${Number(r.pf).toFixed(2)}${r.avg_loss!=null ? ' · Tail '+(Number(r.avg_loss)*100).toFixed(0)+'%' : ''}` : '—';
    const exTxt = r.ticker ? `<b>${esc(r.ticker)}</b> ${esc(r.strikes||'')} <span class="muted">${r.expiration ? daysLeft(r.expiration, r.dte) : r.dte ?? '—'} days${/^archive:/.test(r.quote_source || '') ? ', price of ' + esc(plainDay(r.quote_source.slice(8))) : ''}</span>` : '<span class="muted">No live quote</span>';
    const midTxt = r.credit_mid != null ? `$${Number(r.credit_mid).toFixed(2)}${r.limit_k035!=null ? ' / <b>$'+Number(r.limit_k035).toFixed(2)+'</b>' : ''}` : '—';
    const fricVal = r.friction_pct != null ? Number(r.friction_pct) * 100 : null;
    const fricTxt = fricVal != null ? `${fricVal.toFixed(1)}%` : '—';
    const fricPct = fricVal != null ? Math.min(100, Math.round(fricVal * 2.5)) : 0;
    const fricCol = fricVal == null ? 'var(--line)' : (fricVal <= 12 ? 'var(--good)' : fricVal <= 22 ? 'var(--warn)' : 'var(--bad)');
    return `<tr>
      <td><b>${esc(r.bucket_label)}</b></td>
      <td><span class="pill ${bCls}">${esc(r.evidence_label)}</span></td>
      <td>${exTxt}</td>
      <td class="num">${midTxt}</td>
      <td class="num ${fricVal!=null?'cbar':''}" style="--p:${fricPct}%;--cbar-c:${fricCol}">${fricTxt}</td>
      <td class="num">${esc(pwin)}</td>
      <td class="num">${esc(pfTail)}</td>
      <td>${r.evidence_label === 'CLOSED' ? '<span class="muted">Failed its test</span>' : (o1Paper && r.ticker ? `<span class="pill warn" title="${esc(o1Why)}">Paper only</span>` : r.ticker ? `<button class="btn good-btn" onclick="stageBestActionDte(${idx})">Stage</button>` : '<span class="muted">—</span>')}</td></tr>`;
  }).join('') || '<tr><td colspan="8" class="muted">No DTE calibration buckets loaded.</td></tr>';

  // [1] Today plan, Core & Radar
  document.getElementById('t-plan').innerHTML = (STATE.action_plan || []).map(x => `<p style="margin:6px 0">${esc(x)}</p>`).join('');
  document.getElementById('t-sgov').textContent = `${STATE.profile?.cash_etf || 'SGOV'} @ ${STATE.cash_yield_label || ''}`;
  document.getElementById('t-core').innerHTML = (s.core_allocation || []).map(c => {
    const pct = (Number(c.target_weight||0)*100).toFixed(1);
    const tk = c.ticker === 'CASH' ? (STATE.profile?.cash_etf || 'SGOV') + ' (Cash)' : c.ticker;
    return `<div class="core-row"><div class="core-top"><b>${esc(tk)}</b><span class="mono">${pct}%</span></div><div class="bar-wrap"><div class="bar-fill" style="width:${pct}%"></div></div></div>`;
  }).join('');
  renderRadarTable();

  // [2] Sectors + RRG
  const rows = STATE.sector_board || [];
  document.getElementById('s-rrg').innerHTML = renderRRG(rows);
  const rrgReadEl = document.getElementById('s-rrg-read');
  if (rrgReadEl) rrgReadEl.innerHTML = STATE.rrg_read ? renderChartReadCard(STATE.rrg_read, { title: 'Sector Rotation Read', factorsOpen: false }) : '';
  const maxRs63 = Math.max(8, ...rows.map(r => Math.abs(Number(r.rs_63d_pct || 0))));
  document.querySelector('#s-board tbody').innerHTML = rows.map(r => {
    const rs63 = r.rs_63d_pct != null ? Number(r.rs_63d_pct) : null;
    const barP = rs63 != null ? Math.min(100, Math.round((Math.abs(rs63) / maxRs63) * 100)) : 0;
    const barC = rs63 != null && rs63 >= 0 ? 'var(--good)' : 'var(--bad)';
    const sp = typeof sparkSvg === 'function' ? sparkSvg(r.spark_21d || [], {w: 58, h: 18}) : '';
    return `<tr class="clickable" onclick="openCard('${esc(r.etf)}')">
    <td>${r.rank}</td><td><b>${esc(r.etf)}</b></td><td class="spark-box">${sp || '—'}</td><td>${esc(r.name)}</td>
    <td class="${r.posture==='FAVOR'?'good':r.posture==='AVOID'?'bad':'muted'}">${esc({FAVOR: 'Strong', AVOID: 'Weak', NEUTRAL: 'Neutral'}[r.posture] || r.posture)}</td>
    <td class="num">${(Number(r.weight||0)*100).toFixed(0)}%</td>
    <td class="num ${r.rs_21d_pct>=0?'good':'bad'}">${r.rs_21d_pct!=null?Number(r.rs_21d_pct).toFixed(1)+'%':'—'}</td>
    <td class="num ${rs63!=null?(rs63>=0?'good cbar':'bad cbar'):''}" style="--p:${barP}%;--cbar-c:${barC}">${rs63!=null?rs63.toFixed(1)+'%':'—'}</td>
    <td class="num">${r.pct_above_200d!=null?Number(r.pct_above_200d).toFixed(0)+'%':'—'}</td></tr>`;
  }).join('');

  // [3] Alpha Labs
  const alpha = STATE.alpha || {};
  const skNew = (alpha.skew_signals || []).reduce((m, x) => (x.snap_date || '') > m ? x.snap_date : m, '');
  document.querySelector('#a-skew tbody').innerHTML = (alpha.skew_signals || []).slice(0, 12).map(x => `<tr class="clickable" onclick="openCard('${esc(x.ticker)}')">
    <td><b>${esc(x.ticker)}</b></td><td class="num ${x.snap_date && x.snap_date < skNew ? 'warn' : 'muted'}">${esc(x.snap_date||'—')}</td><td class="num">$${Number(x.spot||0).toFixed(2)}</td>
    <td class="num ${x.cw_iv_spread_vp>=0?'good':'bad'}">${x.cw_iv_spread_vp!=null?x.cw_iv_spread_vp.toFixed(2)+'vp':'—'}</td>
    <td class="num">${x.put_smirk_vp!=null?x.put_smirk_vp.toFixed(2)+'vp':'—'}</td>
    <td class="num ${x.net_gex_m>=0?'good':'bad'}">${x.net_gex_m!=null?x.net_gex_m.toFixed(1):'—'}</td>
    <td>${esc(x.signal_label)}</td></tr>`).join('') || '<tr><td colspan="7" class="muted">Click Update options data above to archive live option chains.</td></tr>';
  const curveBlock = vixCurveBlock(mp, s, '');
  const macroVisual = curveBlock ? `<div style="display:flex;align-items:center;gap:14px;flex-wrap:wrap;margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--line)"><div style="flex:1;min-width:210px">${curveBlock}</div><div class="mchips">${liqB?`<span class="mchip"><span>Fed net liquidity</span><b>${esc(liqB)}</b></span>`:''}${liq4w?`<span class="mchip ${Number(mp.fed_liq_chg_4w_b)>=0?'good':'bad'}"><span>4w Δ</span><b>${esc(liq4w)}</b></span>`:''}<span class="mchip ${vixTermCls}"><span>VIX Curve</span><b>${esc(vixTermLbl)}</b></span></div></div>` : '';
  document.getElementById('a-macro').innerHTML = macroVisual + `<pre class="mono-pre">${esc(alpha.macro_text || 'Click Update options data to populate macro plumbing.')}</pre>`;
  document.querySelector('#a-occ tbody').innerHTML = (alpha.occ_uoa || []).slice(0, 12).map(u => `<tr class="clickable" onclick="openCard('${esc(u.symbol)}')">
    <td><b>${esc(u.symbol)}</b></td><td class="num">${Number(u.total_vol||0).toLocaleString()}</td>
    <td class="num">${Number(u.total_oi||0).toLocaleString()}</td>
    <td class="num">${u.vol_to_oi!=null?u.vol_to_oi.toFixed(2)+'x':'—'}</td>
    <td class="num">${u.oi_delta_pct!=null?(u.oi_delta_pct>=0?'+':'')+u.oi_delta_pct.toFixed(1)+'%':'—'}</td>
    <td>${esc(u.signal_label)}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">Click Update options data or run `opt alpha archive-occ`.</td></tr>';
  document.querySelector('#a-cal tbody').innerHTML = (alpha.calendar_spreads || []).slice(0, 10).map(c => `<tr class="clickable" onclick="openCard('${esc(c.ticker)}')">
    <td><b>${esc(c.ticker)}</b></td><td>${c.front_dte}d / ${c.back_dte}d</td>
    <td class="num">$${c.strike} ${esc(c.opt_type[0].toUpperCase())}</td>
    <td class="num good">+${Number(c.iv_diff_vp).toFixed(1)}vp</td>
    <td class="num">$${Number(c.net_debit_mid).toFixed(2)}</td>
    <td class="num">${(Number(c.friction_pct)*100).toFixed(1)}%</td></tr>`).join('') || '<tr><td colspan="6" class="muted">No front-rich ETF calendars right now.</td></tr>';
  document.querySelector('#a-finra tbody').innerHTML = (alpha.finra_flow || []).slice(0, 15).map(f => `<tr class="clickable" onclick="openCard('${esc(f.symbol)}')">
    <td><b>${esc(f.symbol)}</b></td><td>${esc(f.trade_date||'')}</td>
    <td class="num">${(Number(f.short_ratio||0)*100).toFixed(1)}%</td>
    <td class="num">${f.avg_20d_ratio!=null?(Number(f.avg_20d_ratio)*100).toFixed(1)+'%':'—'}</td>
    <td class="num ${(f.ratio_z||0)>=1.5?'warn':(f.ratio_z||0)<=-1.5?'good':''}">${f.ratio_z!=null?Number(f.ratio_z).toFixed(2):'—'}</td>
    <td class="num">${f.ats_avg_block!=null?Math.round(f.ats_avg_block).toLocaleString():'—'}</td>
    <td><span class="pill ${f.signal_label==='LOW_SHORT_VOL_ACCUM'?'good':f.signal_label==='HIGH_SHORT_VOL'?'warn':'info'}">${esc(f.signal_label||'')}</span></td></tr>`).join('') || '<tr><td colspan="7" class="muted">No FINRA Reg SHO cache yet — click Update options data or run `opt alpha finra-flow --refresh`.</td></tr>';
  document.querySelector('#a-edgar tbody').innerHTML = (alpha.edgar_events || []).slice(0, 20).map(e => `<tr class="clickable" onclick="openCard('${esc(e.ticker)}')">
    <td><span class="pill warn">${esc(e.event_type)}</span></td><td><b>${esc(e.ticker)}</b></td>
    <td>${esc(e.filed_date)}</td><td>${esc(e.summary)}</td><td class="muted">${esc(e.source)}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Click Update options data to fetch SEC EDGAR filings.</td></tr>';

  // Collapse 0-row Alpha Labs tables into compact 1-line toggles so populated panels stay prominent
  [
    ['a-skew', (alpha.skew_signals || []).length, '0 skew/GEX signals cached — click Update options data to archive chains.'],
    ['a-occ', (alpha.occ_uoa || []).length, '0 OCC volume/OI surges cached — click Update options data or run `opt alpha archive-occ`.'],
    ['a-cal', (alpha.calendar_spreads || []).length, '0 front-rich ETF calendars right now.'],
    ['a-finra', (alpha.finra_flow || []).length, '0 FINRA Reg SHO rows cached — click Update options data to refresh.'],
    ['a-edgar', (alpha.edgar_events || []).length, '0 SEC EDGAR events cached — click Update options data to refresh.'],
  ].forEach(([tid, cnt, hint]) => {
    const tbl = document.getElementById(tid);
    const wrap = (tbl && typeof tbl.closest === 'function') ? tbl.closest('.scroll') : null;
    if (!wrap || !wrap.parentElement || typeof wrap.parentElement.querySelector !== 'function') return;
    let note = wrap.parentElement?.querySelector(`.empty-toggle[data-for="${tid}"]`);
    if (cnt === 0) {
      wrap.style.display = 'none';
      if (!note) {
        note = document.createElement('details');
        note.className = 'empty-toggle muted';
        note.setAttribute('data-for', tid);
        note.style.cssText = 'font-size:12px;margin-top:4px';
        wrap.parentElement.appendChild(note);
      }
      note.innerHTML = `<summary style="cursor:pointer">${esc(hint)} (show empty table)</summary>`;
      note.ontoggle = () => { wrap.style.display = note.open ? '' : 'none'; };
    } else {
      wrap.style.display = '';
      if (note) note.remove();
    }
  });

  // [4] Portfolio Heat, 3-Bucket Attribution, Open Paper Options, Ghost Race & Book
  const hPctBar = Math.min(100, Math.round((Number(ht.heat_pct||0) / Math.max(1, Number(ht.heat_cap_pct||10))) * 100));
  const fxTxt = ht.usdcad ? ` · USDCAD ${ht.usdcad} (TFSA ≈ $${Number(ht.tfsa_est_cad||0).toLocaleString()} CAD)` : '';
  const noStopWarn = (ht.no_stop_tickers || []).length ? ` · <span class="bad">NO STOP: ${esc(ht.no_stop_tickers.join(', '))}</span>` : '';
  document.getElementById('b-heat-strip').innerHTML =
    `<div style="font-size:12px"><b>Open Heat:</b> $${Number(ht.total_heat_usd||0).toFixed(0)} / $${Number(ht.heat_cap_usd||0).toFixed(0)} (${Number(ht.heat_pct||0).toFixed(1)}% of $${Number(ht.account_total_usd||0).toLocaleString()} · Equities $${Number(ht.equity_risk_usd||0).toFixed(0)} + Options $${Number(ht.option_risk_usd||0).toFixed(0)} · Remaining $${Number(ht.remaining_heat_usd||0).toFixed(0)})${fxTxt}${noStopWarn}</div>` +
    `<div class="bar-wrap" style="height:9px"><div class="bar-fill" style="width:${hPctBar}%;background:${ht.status==='OVER_CAP'?'var(--bad)':ht.status==='ELEVATED'?'var(--warn)':'var(--good)'}"></div></div>`;

  const attr = STATE.attribution || {};
  const bEdge = attr.strategy_edge || {}, bSlip = attr.execution_slippage || {}, bDisc = attr.discipline_leaks || {};
  document.getElementById('b-attr-strip').innerHTML = `
    <div class="subcard">
      <div class="muted" style="font-size:11px">From the ideas themselves (stocks and closed options)</div>
      <div style="font-size:15px;font-weight:700" class="${(bEdge.pnl_usd||0)>=0?'good':'bad'}">${usd(bEdge.pnl_usd||0)} <span class="muted" style="font-size:11px">(${bEdge.trades||0} trades${bEdge.win_rate_pct!=null?' · '+bEdge.win_rate_pct+'% win':''})</span></div>
      <div class="muted" style="font-size:11px">Closed Paper Opts: ${attr.closed_options_count||0} (${usd(attr.closed_options_pnl_usd||0)})</div>
    </div>
    <div class="subcard">
      <div class="muted" style="font-size:11px">Lost to poor fills</div>
      <div style="font-size:15px;font-weight:700" class="${(bSlip.pnl_usd||0)>=0?'good':'bad'}">${usd(bSlip.pnl_usd||0)} <span class="muted" style="font-size:11px">(${bSlip.fill_attempts||0} fills logged)</span></div>
      <div class="muted" style="font-size:11px">${esc(bSlip.o1_progress_line || 'Log real limit fills to calibrate k <= 0.35')}</div>
    </div>
    <div class="subcard">
      <div class="muted" style="font-size:11px">Lost to broken rules</div>
      <div style="font-size:15px;font-weight:700" class="${(bDisc.pnl_usd||0)>=0?'good':'bad'}">${usd(bDisc.pnl_usd||0)} <span class="muted" style="font-size:11px">(${bDisc.trades||0} trades)</span></div>
      <div class="muted" style="font-size:11px">Target: $0 unforced rule-break drag</div>
    </div>`;

  function _thesisMetaHtml(obj) {
    const bits = [];
    if (obj.setup_tag) bits.push(`<span class="pf-tag setup">${esc(obj.setup_tag)}</span>`);
    if (obj.chart_read_stance) {
      const iv = obj.chart_read_interval ? esc(obj.chart_read_interval) + ' · ' : '';
      bits.push(`<span class="pf-tag stance">${iv}${esc(obj.chart_read_stance)}</span>`);
    }
    if (obj.thesis_note) bits.push(`<span class="pf-note">${esc(obj.thesis_note)}</span>`);
    return bits.length ? `<div style="margin-top:3px;display:flex;flex-wrap:wrap;gap:3px">${bits.join('')}</div>` : '';
  }

  document.querySelector('#b-open-opts tbody').innerHTML = (ht.open_options || []).map(o => `<tr>
    <td>#${o.entry_id}</td><td><b>${esc(o.ticker)}</b></td><td>${esc(o.strategy_name)}${_thesisMetaHtml(o)}</td>
    <td>${esc((o.expiration||'').slice(0,10))} (${o.dte!=null?o.dte+'d':'—'})</td>
    <td>${o.strike ?? '—'}${o.long_strike!=null ? ' / '+o.long_strike : ''}</td>
    <td class="num">$${Number(o.net_credit || o.entry_price || 0).toFixed(2)}</td>
    <td class="num">${o.quantity ?? 1}</td>
    <td class="num">$${Number(o.risk_usd || 0).toLocaleString()}</td>
    <td class="${o.exit_alert?'bad':'muted'}">${esc(o.exit_alert || 'HOLD')}</td>
    <td><button class="btn" onclick="openCloseOptModal(${o.entry_id},'${esc(o.ticker)}','${esc(o.strategy_name)}',${Number(o.net_credit || o.entry_price || 0)})">Close</button></td></tr>`).join('') || '<tr><td colspan="10" class="muted">No open paper option positions in paper_trades.db.</td></tr>';

  const ofEl = document.getElementById('b-opt-forensics');
  const ofMeta = document.getElementById('b-of-meta');
  if (STATE.options_forensics && STATE.options_forensics.lazy) {
    if (ofEl) ofEl.innerHTML = '<p class="muted">Opens automatically when viewing the Book tab…</p>';
    if (ofMeta) ofMeta.textContent = 'Lazy-loaded on Book tab';
    if (document.getElementById('tab-book')?.classList.contains('active')) loadOptionsForensics(false);
  } else {
    if (ofEl) ofEl.innerHTML = renderOptionsForensicsHtml(STATE.options_forensics);
    if (ofMeta && STATE.options_forensics) {
      const of = STATE.options_forensics;
      const rng = Array.isArray(of.chain_archive_range) ? ` · archive ${of.chain_archive_range[0]}..${of.chain_archive_range[1]}` : '';
      ofMeta.textContent = `${of.reconstructed_count || 0}/${of.total_closed || 0} closed with archived paths${rng}`;
    }
  }

  const race = STATE.ghost_race || {};
  document.getElementById('b-race-meta').textContent = `${(race.dates||[])[0]||''} .. ${(race.dates||[]).slice(-1)[0]||''}`;
  document.getElementById('b-race-svg').innerHTML = renderGhostSVG(race);
  const raceReadEl = document.getElementById('b-race-read');
  if (raceReadEl) raceReadEl.innerHTML = STATE.ghost_race_read ? renderChartReadCard(STATE.ghost_race_read, { title: 'Portfolio Curve & Heat Read', factorsOpen: false }) : '';
  document.querySelector('#b-picks tbody').innerHTML = (STATE.book?.equity_picks || []).map(p => `<tr>
    <td>#${p.pick_id}</td><td>${esc((p.date||'').slice(0,10))}</td><td><b>${esc(p.ticker)}</b></td>
    <td>${esc(p.playbook_id)}${_thesisMetaHtml(p)}</td><td class="num">$${Number(p.entry_price||0).toFixed(2)}</td>
    <td class="num">${p.current_price!=null?'$'+Number(p.current_price).toFixed(2):'—'}</td>
    <td class="num ${(p.unrealized_pct||0)>=0?'good':'bad'}">${p.unrealized_pct!=null?Number(p.unrealized_pct).toFixed(1)+'%':'—'}</td>
    <td>${p.status === 'OPEN'
      ? `<button class="btn" onclick="openCloseModal(${p.pick_id},'${esc(p.ticker)}',${p.current_price ?? p.entry_price})">Close</button> <span class="warn">${esc(p.exit_signal||'')}</span>`
      : `<span class="muted">CLOSED ${p.close_tag ? '['+esc(p.close_tag)+']' : ''}</span>`}</td></tr>`).join('') || '<tr><td colspan="8" class="muted">No stock/ETF picks logged yet.</td></tr>';

  const sf = STATE.tfsa_safety || {};
  const craCls = sf.cra_status === 'SAFE_INVESTOR' ? 'good' : (sf.cra_status === 'WATCH_CADENCE' ? 'warn' : 'bad');
  document.getElementById('b-safety').innerHTML =
    `<p><span class="pill ${craCls}">${esc(sf.cra_status || 'SAFE_INVESTOR')}</span> ` +
    `<b>${sf.trades_ytd ?? 0}</b> YTD trades · 15% US Div Drag: <b>$${Number(sf.total_tax_drag_usd_yr||0).toFixed(2)}/yr</b> (${Number(sf.weighted_tax_drag_bps||0).toFixed(0)} bps)` +
    (sf.room_remaining_cad != null ? ` · TFSA Room Left: <b>$${Number(sf.room_remaining_cad).toLocaleString()} CAD</b>` : '') +
    `</p>` + (sf.cra_notes || []).map(n => `<div class="muted" style="font-size:11px;margin-bottom:3px">• ${esc(n)}</div>`).join('');

  const pf = STATE.profile || {};
  document.getElementById('pf-tfsa').value = pf.tfsa_usd ?? '';
  document.getElementById('pf-risk').value = pf.risk_budget_usd ?? '';
  document.getElementById('pf-cash').value = pf.cash_etf ?? 'SGOV';
  document.getElementById('pf-room').value = pf.tfsa_room_cad ?? '';
  document.getElementById('pf-ytd').value = pf.tfsa_contributed_ytd_cad ?? '';
  const coreEl = document.getElementById('b-core-holdings');
  if (coreEl) coreEl.innerHTML = coreHoldingsEditorHtml(pf.core_holdings || {});
  if (!SB_INIT_DONE) {
    const sbRisk = document.getElementById('sb-risk'), sbAcct = document.getElementById('sb-acct'), before = sbRisk.value + sbAcct.value;
    if (pf.risk_budget_usd) sbRisk.value = String(pf.risk_budget_usd);
    if (pf.account_type) sbAcct.value = String(pf.account_type).toLowerCase();
    SB_INIT_DONE = true;
    // Payoff opened from a link runs before the profile arrives; run it again so the figures match the boxes.
    if (typeof SB_RUN !== 'undefined' && SB_RUN > 0 && sbRisk.value + sbAcct.value !== before) runSandbox();
  }

  const reb = STATE.rebalance || {};
  const rebSg = reb.sleeve_guard || STATE.sleeve_guard || {};
  const rebSgSt = String(rebSg.state || 'WAITING').toUpperCase();
  const rebSgCls = rebSgSt === 'OK' ? 'good' : (rebSgSt === 'PAUSE' ? 'bad' : (rebSgSt === 'REVIEW' ? 'warn' : 'info'));
  const rebSgNote = rebSgSt === 'PAUSE' ? ' · PAUSE: drawdown limit exceeded' : (rebSgSt === 'REVIEW' ? ' · REVIEW: no new capital until reviewed' : '');
  document.getElementById('b-rebal').innerHTML = `<div class="rebal-head"><div><span class="pill ${rebSgCls}" style="margin-right:6px">SLEEVE: ${esc(rebSgSt)}</span><b>${esc(reb.due_message||'')}</b><div class="muted" style="font-size:12px">Account $${Number(reb.account_usd||0).toLocaleString()} USD · ${esc(STATE.profile?.cash_etf||'SGOV')} reserve $${Number(reb.estimated_cash_after_usd||0).toLocaleString()}${esc(rebSgNote)}</div></div><button class="btn good-btn" onclick="applyRebalanceWeb()">Save the rebalance</button></div>` +
    `<div class="scroll"><table><thead><tr><th>Action</th><th>ETF</th><th class="num">Order Sh</th><th class="num">Delta $</th></tr></thead><tbody>` +
    (reb.orders||[]).map(o => `<tr><td class="${o.action==='BUY'?'good':o.action==='SELL'?'bad':'muted'}">${esc(o.action)}</td><td><b>${esc(o.ticker)}</b></td><td class="num">${o.delta_shares||0}</td><td class="num">${usd(o.delta_usd||0)}</td></tr>`).join('') + '</tbody></table></div>';

  // [5] Lab LEDs, Capture Health, Mistakes & Playbooks
  const pipes = STATE.health?.pipes || {};
  document.getElementById('l-leds').innerHTML = Object.entries(pipes).map(([k, v]) =>
    `<div class="led"><span class="dot ${esc(v.status)}"></span><b>${esc(k.toUpperCase())}</b> <span class="muted">${esc(v.detail)}</span></div>`).join('');

  const ch = STATE.capture_health || {};
  const chSess = ch.sessions || [];
  const verN = (ch.verified_sessions || []).length;
  const chHtml = `<p style="margin:4px 0"><b>Verified Sessions: ${verN} / ${chSess.length}</b> · ${esc(bSlip.o1_progress_line || '')}</p>` +
    (chSess.length ? `<div class="scroll"><table><thead><tr><th>Session</th><th>State</th><th>Chain Job</th><th>Research Job</th><th>Issues</th></tr></thead><tbody>` +
    chSess.map(sr => {
      const iss = Object.entries(sr.issues || {}).map(([k, v]) => `${k}: ${(v||[]).join('; ')}`).join(' · ');
      return `<tr><td><b>${esc(sr.session)}</b></td><td><span class="pill ${sr.state==='verified'?'good':sr.state==='pending'?'info':'warn'}">${esc(sr.state)}</span></td><td>${esc(sr.chain_job)}</td><td>${esc(sr.research_job)}</td><td class="muted">${esc(iss || 'Clean')}</td></tr>`;
    }).join('') + '</tbody></table></div>' : '<span class="muted">No session receipts yet — install Windows scheduled task via scripts/install_archive_task.ps1.</span>');
  document.getElementById('l-capture').innerHTML = chHtml;

  const mrows = STATE.book?.mistake_costs?.by_tag || [];
  document.querySelector('#l-mistakes tbody').innerHTML = mrows.map(m => `<tr>
    <td><b>${esc(m.tag)}</b></td><td class="num">${m.count}</td>
    <td class="num">${Number(m.win_rate_pct||0).toFixed(0)}%</td>
    <td class="num ${m.avg_ret_pct>=0?'good':'bad'}">${m.avg_ret_pct>=0?'+':''}${Number(m.avg_ret_pct||0).toFixed(1)}%</td>
    <td class="num ${m.pnl_usd>=0?'good':'bad'}">${usd(m.pnl_usd||0)}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Close picks with Post-Mortem tags to measure mistake costs.</td></tr>';
  document.getElementById('l-clocks').innerHTML = (STATE.health?.readouts || []).map(r => `<p style="margin:6px 0">⏱ ${esc(String(r).replace(/([a-z0-9])-(?=[a-z])/g, '$1 '))}</p>`).join('');
  document.querySelector('#l-playbooks tbody').innerHTML = (STATE.playbooks || []).map(p => `<tr>
    <td><span class="pill ${p.evidence_tier==='VALIDATED'?'good':p.evidence_tier==='LEAD'?'info':'warn'}">${esc(p.evidence_tier)}</span></td>
    <td title="${esc(p.id)}"><b>${esc(p.label || p.id)}</b></td><td>${esc((p.accounts||[]).map(a => a === 'tfsa' ? 'TFSA' : a).join(', '))}</td><td>${esc(p.horizon_label || '—')}</td></tr>`).join('');
  loadUnifiedPortfolio();
  loadExecutionCoach();
  loadMissionControl(false);
}

"""

JS_BOOT = """routeHash();
loadAll(false);
"""
