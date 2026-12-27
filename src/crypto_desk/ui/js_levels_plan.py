"""The Levels tab, part 2: plan box, suggestions, positioning, sweeps, GEX, intraday odds and the Levels render/run loop.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_LEVELS_PLAN = r"""const ioGrade = io => (io && io.evidence && io.evidence.grade) || 'UNCHECKED';
const ioWord = io => ioGrade(io) === 'FAILED' ? 'failed check: too narrow' : ioGrade(io).toLowerCase();
const ioTag = io => ioGrade(io) === 'FAILED' ? 'FAILED · TOO NARROW' : ioGrade(io);
/* The 15m sweep-and-reclaim rule's measured grade: from the sweep rows, else the screen's report cards */
const swTier = list => (Array.isArray(list) && list[0] && list[0].tier) || (S.levels.result && S.levels.result.cards && S.levels.result.cards.sweep_reclaim && S.levels.result.cards.sweep_reclaim.grade) || 'UNTESTED';
/* A line's pill says what was found: DRAW (reached more often: green), BREAKS (a warning for stops), or the grade */
const gradePill = (g, f) => f === 'BREAKS' ? `<span class="tier SPECULATIVE" title="${esc(g || '')}: breaks through more often than other prices">BREAKS</span>`
  : f === 'DRAW' ? `<span class="tier LEAD" title="${esc(g || '')}: reached more often than other prices">DRAW</span>`
  : `<span class="tier ${['LEAD', 'VALIDATED'].includes(g) ? 'LEAD' : 'NONE'}">${esc(g || 'UNTESTED')}</span>`;
const gradeRank = (g, f) => f === 'DRAW' ? 0 : f === 'BREAKS' ? 1 : ({ VALIDATED: 0, LEAD: 1, 'NO DIFFERENCE': 2, FAILED: 3 })[g] ?? 4;
function planLines(r) {
  const out = [
    ...(r.intraday_levels || []).filter(x => ok(x.price)).map(x => ({ price: x.price, label: x.label || 'level', grade: x.grade || 'LEAD', finding: x.finding || 'DRAW', key: x.card_key || '', dist: Math.abs(x.price - r.price) / r.price })),
    ...(r.levels || []).filter(x => ok(x.price)).map(x => ({ price: x.price, label: x.label || 'level', grade: x.grade || 'UNTESTED', finding: x.finding || '', key: x.card_key || '', dist: Math.abs(x.price - r.price) / r.price })),
  ];
  const m = r.liq && r.liq.map;
  if (m && Array.isArray(m.clusters)) m.clusters.filter(c => ok(c.px)).forEach(c => out.push({ price: c.px, label: `HL ${c.side} liqs ${kbig(c.value_usd)}`, grade: 'UNTESTED', finding: '', key: 'line:hl_liq', dist: Math.abs(c.px - r.price) / r.price }));
  return out.sort((a, b) => gradeRank(a.grade, a.finding) - gradeRank(b.grade, b.finding) || a.dist - b.dist).slice(0, 12);
}
function syncChartOverlays() {
  const r = S.levels.result;
  if (!levelsOpen() || !r) return;
  const rib = $('lv-plan-rib'); if (rib) rib.innerHTML = lvChartPlanRibbon(r);
  const bar = $('lv-pick-bar'); if (bar) bar.innerHTML = lvChartPickBar(r);
  const leg = $('lv-chart-leg'); if (leg) leg.innerHTML = lvChartLegend(r);
  const cr = $('lv-chart-read'); if (cr) cr.innerHTML = lvChartReadHtml(S.levels);
  if (S.levels.view === 'chart') mountLevelsChart();
  else { const lw = $('lv-ladder-wrap'); if (lw) lw.innerHTML = ladderSvg(r); }
}
function setPlanLine(role, price, cardKey) {
  const p = S.levels.plan;
  if (!['entry', 'stop', 'target'].includes(role) || !ok(+price)) return;
  p[role] = String(price);
  if (role === 'stop') p.ctx = cardKey || '';
  else if (role === 'target') p.tctx = cardKey || '';
  S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function clearPlan() {
  const p = S.levels.plan;
  Object.assign(p, { entry: '', stop: '', target: '', ctx: '', tctx: '' });
  S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function autoCheckPlanIfReady() {
  const ap = activePlanState(S.levels.result);
  if (ap && ap.validPair) runPlanCard();
}
function planKey(e) {
  const pick = S.levels.pick;
  if (!pick || !ok(pick.price)) return;
  e.preventDefault();
  setPlanLine(e.key === 'S' ? 'stop' : 'target', pick.price, pick.card_key || '');
}
function planResultHtml(c) {
  const g = c.geometry || {}, nl = c.no_lean || {}, be = c.break_even || {}, m = c.measured || {}, s = c.size || {}, i = c.inputs || {}, pv = c.provenance || {};
  const nlTxt = nl.available ? `target ${pct(nl.p_target, 0)} · stop ${pct(nl.p_stop, 0)} · neither ${pct(nl.p_neither, 0)}` : esc(nl.reason || 'unavailable');
  const ev = nl.available && ok(nl.expected_r) ? `<span class="${nl.expected_r >= 0 ? 'good' : 'bad'}">${nl.expected_r >= 0 ? '+' : ''}${num(nl.expected_r, 2)}R</span>` : na;
  const liq = ok(s.safe_leverage) && s.safe_leverage >= 1 ? `up to ${num(s.safe_leverage, 1)}x isolated keeps liquidation 3 stops away${ok(s.liq_px_at_safe) ? ' (' + axp(s.liq_px_at_safe) + ')' : ''}` : 'stop too wide for a 3-stop liquidation buffer at 1x';
  const when = ok(pv.as_of_ms) ? new Date(pv.as_of_ms).toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : '';
  const stopPct = ok(g.stop_dist) ? (g.stop_dist * 100).toFixed(2) : '';
  const activeRead = lvActiveChartRead(S.levels);
  const stanceTxt = activeRead && activeRead.stance ? `${activeRead.interval_label || (S.levels.iv || '1d').toUpperCase()} · ${activeRead.stance}` : '';
  const stanceTone = activeRead && activeRead.stance_tone ? String(activeRead.stance_tone).replace(/[^a-z]/g, '') : 'info';
  const thesisVal = S.levels.plan.thesis || '';
  const setupVal = S.levels.plan.setup || '';
  const thesisBox = `<div class="thesis-lock">
      <div class="thesis-lock-head">
        <span>Pre-Trade Thesis Lock (optional)</span>
        <span class="thesis-lock-meta">${stanceTxt ? `<span class="cr-stance tone-${stanceTone}" title="Auto-attached from active Chart Read">${esc(stanceTxt)}</span>` : '<span class="muted">Chart Read stance attaches when loaded</span>'}</span>
      </div>
      <div class="thesis-lock-row">
        <input id="pl-thesis" data-planmeta="thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (e.g. reclaim PDL into equal-1h highs draw)" value="${esc(thesisVal)}"/>
        <select id="pl-setup" data-planmeta="setup" aria-label="Setup tag">${PLAN_SETUP_TAGS.map(([k, lbl]) => `<option value="${esc(k)}" ${setupVal === k ? 'selected' : ''}>${esc(lbl)}</option>`).join('')}</select>
      </div>
    </div>`;
  return `<div class="lv-insp-grid">
      <div class="lv-insp-cell"><span>Geometry (no lean)</span><b>${pct(g.p_target_no_lean, 0)} target first</b></div>
      <div class="lv-insp-cell"><span>Break-even after fees</span><b>${pct(be.win_share, 0)} (fees ${num(be.cost_r, 2)}R)</b></div>
      <div class="lv-insp-cell"><span>No-lean odds${nl.available ? ' · ' + esc(nl.hours) + 'h · ' + esc(nl.grade || '') : ''}</span><b>${nlTxt}</b></div>
      <div class="lv-insp-cell"><span>Expected R with no edge</span><b>${ev}</b></div>
    </div>
    <p style="font-size:12px;margin:6px 0"><span class="muted">Stop line:</span> ${gradePill(m.grade, m.finding)} <span class="muted">${esc(m.sentence || '')}</span></p>
    ${c.measured_target ? `<p style="font-size:12px;margin:0 0 6px"><span class="muted">Target line:</span> ${gradePill(c.measured_target.grade, c.measured_target.finding)} <span class="muted">${esc(c.measured_target.label || '')}</span></p>` : ''}
    <p style="font-size:12px;margin:0 0 6px">Size: risk <b>${usd(s.risk_usd)}</b> (${num(s.risk_pct, 2)}%${s.risk_capped ? ', capped: untested' : ''}) · position <b>${usd(s.notional_usd)}</b> = ${num(s.account_multiple, 2)}x account · ${esc(liq)}.</p>
    <p style="font-size:12.5px;margin:0 0 6px"><b>${esc(c.verdict || '')}</b></p>
    <p class="muted" style="font-size:11px;margin:0 0 6px">${esc(pv.fees || '')}; excludes ${esc(pv.excluded || '')}. Seed ${esc(pv.seed)} · ${esc(pv.n_paths)} paths · ${esc(when)}. Paper only.</p>
    ${thesisBox}
    <div class="lv-acts"><button type="button" class="btn go" data-planlog="1">${S.levels.planLogged ? 'Logged ✓' : 'Log paper plan'}</button>${S.levels.planLogged ? '<button type="button" class="btn" data-openjournal="1">View in Book →</button>' : ''}<button type="button" class="btn" data-planexport="json">Export JSON</button><button type="button" class="btn" data-planexport="csv">Export CSV</button><button type="button" class="btn" data-sim="${esc(i.coin)}|${esc(i.side)}|${stopPct}">Open in Trade lab</button></div>`;
}
function planBox(r) {
  const p = S.levels.plan;
  if (p.coin !== r.coin) { Object.assign(p, { coin: r.coin, entry: '', stop: '', target: '', ctx: '', tctx: '', thesis: '', setup: '' }); S.levels.planRes = null; S.levels.planErr = ''; }
  if (S.levels.suggest.coin && S.levels.suggest.coin !== r.coin) S.levels.suggest = { coin: '', result: null, loading: false, error: '' };
  const rows = planLines(r).map(x => `<div class="lv-pl-row"><span class="mono">${esc(axp(x.price))}</span><span class="lv-pl-lbl" title="${esc(x.label)}">${esc(x.label)}</span>${gradePill(x.grade, x.finding)}<span class="muted">${pct(x.dist, 1)}</span><button type="button" class="btn" data-lvplan="stop|${x.price}|${esc(x.key)}">Stop</button><button type="button" class="btn" data-lvplan="target|${x.price}|${esc(x.key)}">Target</button></div>`).join('');
  const field = (name, label, ph) => `<label>${label}<input name="${name}" inputmode="decimal" autocomplete="off" value="${esc(p[name] ?? '')}" placeholder="${esc(ph)}"/></label>`;
  const res = S.levels.planRes;
  const pTot = S.plans && S.plans.data && Array.isArray(S.plans.data.plans) ? S.plans.data.plans.length : null;
  const jLbl = pTot !== null ? `Journal (${pTot}) →` : 'Your plans';
  return `<div class="lv-insp-head"><h2>Target before stop: the odds</h2><div class="lv-acts"><button type="button" class="btn" data-plansuggest="1" title="Place a long and a short plan by what history measured about lines">Suggest plans</button><button type="button" class="btn" data-openjournal="1" title="View logged paper plans, calibration &amp; MAE/MFE forensics in Tab 5 Book">${jLbl}</button><span class="lv-pill">paper only</span></div></div>
    ${suggestHtml()}
    <p class="muted" style="font-size:11.5px;margin:0 0 6px">Set a stop and a target from the lines (or type them; Shift+S / Shift+T use the clicked ladder line). The card shows the no-edge odds, the fee break-even and what history measured for this kind of line.</p>
    <div class="lv-pl-h">Lines by evidence</div><div class="lv-pl-list">${rows || '<p class="muted">No lines within reach.</p>'}</div>
    <form id="f-plan" class="lv-pl-form">${field('entry', 'Entry', 'live ' + axp(r.price))}${field('stop', 'Stop', 'price')}${field('target', 'Target', 'price')}${field('hold', 'Hold (h)', '72')}${field('risk', 'Risk %', 'profile')}<button class="btn go">Check odds</button></form>
    ${S.levels.planErr ? `<div class="notice bad">${esc(S.levels.planErr)}</div>` : ''}
    ${S.levels.planLoading ? '<p class="muted" role="status">Simulating paths…</p>' : res ? planResultHtml(res) : ''}`;
}
/* Suggested plans: placement from measured line behaviour (both sides; never a forecast) */
function suggestHtml() {
  const sg = S.levels.suggest;
  if (sg.loading) return '<p class="muted" role="status">Placing plans from the measured lines…</p>';
  if (sg.error) return `<div class="notice bad">${esc(sg.error)}</div>`;
  const res = sg.result; if (!res) return '';
  const row = side => {
    const g = res[side] || {};
    if (!g.card) return `<div class="lv-sg-row"><b>${side === 'long' ? 'Long' : 'Short'}</b> <span class="muted">${esc(g.reason || 'No plan.')}</span></div>`;
    const sgg = g.suggestion, c = g.card, be = c.break_even || {}, geo = c.geometry || {};
    const moved = ok(sgg.stop_moved_past) ? ` <span class="muted">(past yesterday's ${side === 'long' ? 'low' : 'high'})</span>` : '';
    return `<div class="lv-sg-row"><b>${side === 'long' ? 'Long' : 'Short'}</b> <span class="mono">stop ${esc(axp(sgg.stop))}${moved} · target ${esc(axp(sgg.target))}</span> ${gradePill('LEAD', 'DRAW')} <span class="muted">${esc(sgg.target_label)} · ${num(sgg.reward_r, 1)}R · geometry ${pct(geo.p_target_no_lean, 0)} · break-even ${pct(be.win_share, 0)}</span> <button type="button" class="btn go" data-planuse="${side}">Use</button></div>`;
  };
  return `<div class="lv-sg"><div class="lv-pl-h">Suggested plans</div>${row('long')}${row('short')}
    <details class="lv-sg-rules"><summary class="muted">How they were placed</summary><ul>${(res.rules || []).map(t => `<li>${esc(t)}</li>`).join('')}</ul></details></div>`;
}
async function runSuggest() {
  const o = S.levels, r = o.result; if (!r) return;
  o.suggest = { coin: r.coin, result: null, loading: true, error: '' }; paintPlan();
  const hold = o.plan.hold !== '' && ok(+o.plan.hold) ? o.plan.hold : '72';
  try { const res = await api('suggest/' + encodeURIComponent(r.coin) + '?hold=' + encodeURIComponent(hold)); if (o.suggest.coin === r.coin) o.suggest = { coin: r.coin, result: res, loading: false, error: '' }; }
  catch (err) { o.suggest = { coin: r.coin, result: null, loading: false, error: err.message }; }
  paintPlan();
}
function useSuggested(side) {
  const g = ((S.levels.suggest || {}).result || {})[side];
  if (!g || !g.card) return;
  const sgg = g.suggestion;
  Object.assign(S.levels.plan, { entry: '', stop: String(sgg.stop), target: String(sgg.target), ctx: sgg.stop_key || '', tctx: sgg.target_key || '' });
  S.levels.planRes = g.card; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function planCsv(c) {
  const i = c.inputs || {}, g = c.geometry || {}, nl = c.no_lean || {}, be = c.break_even || {}, s = c.size || {}, m = c.measured || {}, pv = c.provenance || {};
  const cols = [['coin', i.coin], ['side', i.side], ['entry', i.entry], ['stop', i.stop], ['target', i.target], ['hold_hours', i.hold_hours],
    ['reward_r', g.reward_r], ['p_target_geometry', g.p_target_no_lean], ['p_target_no_lean', nl.p_target], ['p_stop_no_lean', nl.p_stop],
    ['p_neither_no_lean', nl.p_neither], ['break_even_win_share', be.win_share], ['cost_r', be.cost_r], ['expected_r_no_edge', nl.expected_r],
    ['measured_grade', m.grade], ['measured_study', m.study], ['risk_usd', s.risk_usd], ['notional_usd', s.notional_usd],
    ['account_multiple', s.account_multiple], ['safe_leverage', s.safe_leverage], ['seed', pv.seed], ['as_of_ms', pv.as_of_ms]];
  const cell = v => v === null || v === undefined ? '' : /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : String(v);
  return cols.map(x => x[0]).join(',') + '\n' + cols.map(x => cell(x[1])).join(',');
}
function planExport(kind) {
  const c = S.levels.planRes; if (!c) return;
  const body = kind === 'csv' ? planCsv(c) : JSON.stringify(c, null, 2);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([body], { type: kind === 'csv' ? 'text/csv' : 'application/json' }));
  a.download = `plan_${(c.inputs || {}).coin || 'coin'}_${(c.provenance || {}).as_of_ms || ''}.${kind === 'csv' ? 'csv' : 'json'}`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function paintPlan() {
  const el = $('lv-plan');
  if (levelsOpen() && el && S.levels.result) el.innerHTML = planBox(S.levels.result);
  syncChartOverlays();
}
async function runPlanCard() {
  const o = S.levels, p = o.plan, r = o.result; if (!r) return;
  if (p.stop === '' || p.target === '' || !ok(+p.stop) || !ok(+p.target)) { o.planErr = 'Pick a stop and a target (click a line or type a price).'; o.planRes = null; paintPlan(); return; }
  const entry = p.entry !== '' && ok(+p.entry) ? +p.entry : r.price;
  const qs = new URLSearchParams({ side: +p.stop < entry ? 'long' : 'short', stop: p.stop, target: p.target });
  if (p.entry !== '') qs.set('entry', p.entry);
  if (p.hold !== '') qs.set('hold', p.hold);
  if (p.risk !== '') qs.set('risk', p.risk);
  if (p.ctx) qs.set('context', p.ctx);
  if (p.tctx) qs.set('target_context', p.tctx);
  const seq = ++o.planSeq; o.planLoading = true; o.planErr = ''; o.planLogged = false; paintPlan();
  try { const res = await api('plan-card/' + encodeURIComponent(r.coin) + '?' + qs.toString()); if (seq !== o.planSeq) return; o.planRes = res; }
  catch (err) { if (seq !== o.planSeq) return; o.planRes = null; o.planErr = err.message; }
  o.planLoading = false; paintPlan();
}
async function planLog() {
  const c = S.levels.planRes; if (!c || S.levels.planLogged) return;
  const activeRead = lvActiveChartRead(S.levels);
  const body = {
    card: c,
    thesis_note: String(S.levels.plan.thesis || '').trim(),
    setup_tag: String(S.levels.plan.setup || '').trim(),
    chart_read_stance: activeRead && activeRead.stance ? String(activeRead.stance) : '',
    chart_read_interval: activeRead && activeRead.interval ? String(activeRead.interval) : String(S.levels.iv || ''),
  };
  try {
    await api('plans/log', body);
    S.levels.planLogged = true;
    showHudToast('Paper plan logged to journal', 'good');
    loadPlans(true);
  } catch (err) { S.levels.planErr = err.message; }
  paintPlan();
}
async function fetchInspectOdds(coin, side, stopPx) {
  const r = S.levels.result;
  if (!r || !ok(stopPx) || !ok(r.price) || Math.abs(stopPx - r.price) / r.price < 0.0005) return;
  const key = `${coin}|${side}|${Number(stopPx).toPrecision(6)}`;
  if (S.levels.inspectCache[key]) return;
  const seq = ++S.levels.inspect.seq;
  S.levels.inspect = { key, loading: true, data: null, error: '', seq };
  const upd = () => {
    const el = $('lv-inspector'); if (S.tab === 'levels' && el && S.levels.result) el.innerHTML = levelInspectorCard(S.levels.result);
    const bar = $('lv-pick-bar'); if (levelsOpen() && bar && S.levels.result) bar.innerHTML = lvChartPickBar(S.levels.result);
  };
  upd();
  try {
    const res = await api('intraday-odds/' + encodeURIComponent(coin) + '?side=' + encodeURIComponent(side) + '&stop_px=' + encodeURIComponent(stopPx));
    if (seq !== S.levels.inspect.seq) return;
    S.levels.inspectCache[key] = res;
    S.levels.inspect = { key, loading: false, data: res, error: '', seq };
  } catch (err) {
    if (seq !== S.levels.inspect.seq) return;
    S.levels.inspect = { key, loading: false, data: null, error: err.message, seq };
  }
  upd();
}
function selectLadderLevel(item) {
  const r = S.levels.result;
  if (!r || !item || !ok(item.price) || item.price <= 0) return;
  const side = item.price < r.price ? 'long' : item.price > r.price ? 'short' : (item.side || 'long');
  S.levels.pick = { ...item, side };
  syncChartOverlays();
  const el = $('lv-inspector'); if (S.tab === 'levels' && el) el.innerHTML = levelInspectorCard(r);
  fetchInspectOdds(r.coin, side, item.price);
}
/* Age of the held account read, e.g. "45m" or "3.2h" */
function liqAge(sec) { return !ok(sec) ? '' : sec < 3600 ? Math.max(1, Math.round(sec / 60)) + 'm' : (sec / 3600).toFixed(1) + 'h'; }
/* A read loaded from disk after a restart: shown with its age until a fresh read replaces it */
function liqSavedNote(l) { return l && l.map && l.saved ? ` Showing the saved read from ${liqAge(l.age_sec)} ago.` : ''; }
function liqStatus(r) {
  const l = r.liq || {}, st = S.levels.status || l;
  if (st.status === 'reading') {
    const [d, t] = st.progress || [0, 0];
    return `<p class="muted scanning" style="margin:6px 0 0;font-size:12px" role="status">Reading Hyperliquid accounts for the liquidation map: ${d} of ${t || '…'} (about four minutes, at most once every 30).${l.map ? (l.saved ? liqSavedNote(l) : ' Showing previous read.') : ''}</p>${t ? `<div class="lv-prog"><i style="width:${(d / t * 100).toFixed(0)}%"></i></div>` : ''}`;
  }
  if (st.status === 'failed' || l.status === 'failed') return `<p class="liq" style="margin:6px 0 0;font-size:12px">Liquidation map unavailable: ${esc(st.error || l.error || 'unknown error')}.${liqSavedNote(l)} <button class="btn" data-lvmap="1">Try again</button></p>`;
  if (l.map) {
    const m = l.map, wi = m.within_usd || {};
    const sideSplit = (ok(wi.long) || ok(wi.short)) ? ` Within 6 ATR: <b>${esc(kbig(wi.long || 0))}</b> longs below · <b>${esc(kbig(wi.short || 0))}</b> shorts above.` : '';
    return `<p class="muted" style="margin:6px 0 0;font-size:12px">HL map: ${l.accounts_read}/${l.accounts} accounts${ok(l.age_sec) ? ' (' + (l.saved ? 'saved, ' : '') + liqAge(l.age_sec) + ' old)' : ''},${pct(m.coverage, 0)} of ${esc(r.coin)} OI.${sideSplit} Cluster &ge; ${esc(kbig(m.cluster_floor_usd))}. CEX invisible. <button class="btn" style="min-height:24px;padding:1px 8px;font-size:11.5px" data-lvmap="1">Re-read</button></p>`;
  }
  return '';
}
function planCard(r) {
  const p = r.plan, lean = r.lean || {};
  if (!lean.side) return `<p class="muted">No lean: 28-day return and 100-day average disagree, so there is no daily pullback plan.</p>`;
  if (!p) return `<p class="muted">Lean <span class="lean-${esc(lean.side)}">${esc(lean.side)}</span>, but no fresh leg &ge; 3 ATR in the last 10 days.</p>`;
  const rows = [
    ['Lean / Leg', `<span class="lean-${esc(p.side)}">${esc(p.side)}</span> (${spct(lean.ret28, 1)}) · ${num(p.height_atr, 1)} ATR`],
    ['State', words(p.state)],
    ['Entry / Stop', `${axp(p.limit)} / ${axp(p.stop)} (${pct(p.stop_frac, 1)})`],
    ['Target', `${axp(p.target)} (${num(p.r_multiple, 1)}R)`],
  ];
  if (ok(p.p_target_first)) {
    rows.push(['Target / Stop 1st', `${pct(p.p_target_first, 0)} / ${pct(p.p_stop_first, 0)} <span class="muted">(BE ${pct(p.fair_win_rate, 0)})</span>`]);
  }
  rows.push([`Size (${num(p.risk_pct, 2)}% risk)`, `${kbig(p.notional_usd)} · ${num(p.account_leverage, 2)}x eq`]);
  rows.push(['Max safe lev (3 stops)', ok(p.max_safe_leverage) ? `up to ${num(p.max_safe_leverage, 1)}x${p.sizable ? '' : ' <span class="liq">(cut risk)</span>'}` : '<span class="liq">none</span>']);
  const stopArg = ok(p.stop_frac) && p.stop_frac * 100 <= 20 ? `|${(p.stop_frac * 100).toFixed(1)}` : '';
  const acts = [];
  if (['waiting', 'in_zone'].includes(p.state)) {
    acts.push(`<button class="btn go" data-sim="${esc(r.coin)}|${esc(p.side)}${stopArg}">Test in Trade lab</button>`);
    if (['BTC', 'ETH', 'SOL'].includes(r.coin)) acts.push(`<button class="btn" data-lvodds="${esc(r.coin)}|${esc(p.side)}|${p.stop}|${p.target}">7d Odds</button>`);
  }
  return `<div class="lv-pills" style="margin-top:0">${tier(p.tier)}<span class="lv-pill">${esc(words(p.state))}</span></div>
    <dl>${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${b}</dd>`).join('')}</dl>
    <p class="muted" style="margin-top:6px;font-size:11.5px">${esc(p.tier_text)}</p>
    ${acts.length ? `<div class="lv-acts" style="margin-top:8px">${acts.join('')}</div>` : ''}`;
}
function positioningBarsSvg(pos) {
  const c = pos.cohorts || {}, w = c.whale || {}, a = c.active || {}, hlp = pos.hlp;
  const rows = [];
  const levStr = row => (ok(row.avg_leverage_long) && ok(row.avg_leverage_short))
    ? `lev ${num(row.avg_leverage_long, 1)}x/${num(row.avg_leverage_short, 1)}x`
    : ok(row.avg_leverage_long || row.avg_leverage_short) ? `lev ${num(row.avg_leverage_long || row.avg_leverage_short, 1)}x` : '';
  for (const [lbl, row] of [['Whales (top 300 eq)', w], ['Active (top 900 vol)', a]]) {
    if (!ok(row.gross_usd) || row.gross_usd <= 0) continue;
    const uw = (row.long_underwater_usd || 0) + (row.short_underwater_usd || 0);
    rows.push({
      lbl, longUsd: row.long_usd || 0, shortUsd: row.short_usd || 0, gross: row.gross_usd,
      net: row.net_usd || 0, metaR: levStr(row), subR: uw > 0 ? `underwater ${kbig(uw)}` : 'underwater $0',
      tip: `${lbl}: Long ${kbig(row.long_usd || 0)} (${pct((row.long_usd || 0) / row.gross_usd, 0)}) vs Short ${kbig(row.short_usd || 0)} · Net ${(row.net_usd || 0) >= 0 ? 'L' : 'S'} ${kbig(Math.abs(row.net_usd || 0))} · Underwater ${kbig(uw)}`
    });
  }
  if (hlp && ((hlp.long_usd || 0) > 0 || (hlp.short_usd || 0) > 0 || hlp.vaults_read > 0)) {
    const gr = (hlp.long_usd || 0) + (hlp.short_usd || 0);
    if (gr > 0) {
      const oiNote = ok(hlp.oi_share) ? `${pct(hlp.oi_share, 1)} OI` : 'vault';
      const pnlTxt = ok(hlp.unrealized_pnl) ? `uPnL ${susd(hlp.unrealized_pnl, 0)}` : 'protocol vault';
      rows.push({
        lbl: 'HLP Protocol Vault', longUsd: hlp.long_usd || 0, shortUsd: hlp.short_usd || 0, gross: gr,
        net: hlp.net_usd || 0, metaR: oiNote, subR: pnlTxt,
        tip: `HLP Vault (${hlp.vaults_read || 0} sub-vaults): Long ${kbig(hlp.long_usd || 0)} vs Short ${kbig(hlp.short_usd || 0)} · Net ${(hlp.net_usd || 0) >= 0 ? 'L' : 'S'} ${kbig(Math.abs(hlp.net_usd || 0))} · ${pnlTxt}`
      });
    }
  }
  if (!rows.length) return '<p class="muted">No sampled positions in this coin.</p>';
  const W = 420, rowH = 54, H = rows.length * rowH + 6, bx = 2, bw = W - 4, bh = 12;
  let g = '';
  rows.forEach((row, idx) => {
    const y0 = idx * rowH + 4;
    const lFrac = Math.max(0, Math.min(1, row.longUsd / row.gross));
    const lW = lFrac * bw, sW = bw - lW;
    const netCol = row.net >= 0 ? 'var(--long)' : 'var(--short)';
    const netTxt = `Net ${row.net >= 0 ? 'L' : 'S'} ${kbig(Math.abs(row.net))}`;
    g += `<g data-tip="${esc(row.tip)}">` +
      `<text x="${bx}" y="${y0 + 11}" style="fill:var(--strong);font-weight:700">${esc(row.lbl)}</text>` +
      `<text x="${W - 2}" y="${y0 + 11}" text-anchor="end" style="fill:${netCol};font-weight:700">${esc(netTxt)}${row.metaR ? ' · ' + esc(row.metaR) : ''}</text>` +
      `<rect x="${bx}" y="${y0 + 17}" width="${bw}" height="${bh}" rx="3" fill="var(--bg)" stroke="var(--line)" stroke-width="0.8"/>` +
      (lW > 0.5 ? `<rect x="${bx}" y="${y0 + 17}" width="${lW.toFixed(1)}" height="${bh}" rx="3" fill="var(--long)" fill-opacity=".86"/>` : '') +
      (sW > 0.5 ? `<rect x="${(bx + lW).toFixed(1)}" y="${y0 + 17}" width="${sW.toFixed(1)}" height="${bh}" rx="2" fill="var(--short)" fill-opacity=".86"/>` : '') +
      `<line x1="${(bx + bw / 2).toFixed(1)}" x2="${(bx + bw / 2).toFixed(1)}" y1="${y0 + 15}" y2="${y0 + 17 + bh + 2}" stroke="var(--strong)" stroke-opacity=".75" stroke-width="1.2"/>` +
      `<text x="${bx}" y="${y0 + 42}" style="fill:var(--long)">L ${pct(lFrac, 0)} (${esc(kbig(row.longUsd))})</text>` +
      `<text x="${(bx + bw / 2).toFixed(1)}" y="${y0 + 42}" text-anchor="middle" style="fill:var(--short)">S ${pct(1 - lFrac, 0)} (${esc(kbig(row.shortUsd))})</text>` +
      `<text x="${W - 2}" y="${y0 + 42}" text-anchor="end" style="fill:var(--muted)">${esc(row.subR)}</text>` +
      `<rect x="0" y="${y0}" width="${W}" height="${rowH - 2}" fill="transparent"/></g>`;
  });
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Hyperliquid cohort long versus short tug of war">${g}</svg>`;
}
function positioningCard(r) {
  const pos = r.positioning, st = (S.levels.status || r.liq || {}).status;
  if (!pos) {
    if (st === 'reading') return '<p class="muted scanning">Waiting for the Hyperliquid account sweep to populate cohorts, underwater entries and HLP inventory…</p>';
    return '<p class="muted">Hyperliquid positioning appears once the 1,200-account map finishes reading.</p>';
  }
  const savedNote = r.liq && r.liq.saved ? `<p class="muted" style="margin:0 0 6px;font-size:12px">Saved read from ${esc(liqAge(r.liq.age_sec))} ago${st === 'reading' ? '; a fresh read is running' : ''}. Positions may have moved since.</p>` : '';
  const divMap = {
    whales_long_active_short: ['Whales long · Active short', 'ok'],
    whales_short_active_long: ['Whales short · Active long', 'warn'],
    aligned_long: ['Whales + Active aligned long', 'ok'],
    aligned_short: ['Whales + Active aligned short', 'warn'],
    balanced: ['Cohorts balanced', ''],
  };
  const [divTxt, divCls] = divMap[pos.divergence] || ['Cohorts balanced', ''];
  const pzs = pos.pain_zones || [];
  const painHtml = pzs.length
    ? `<div style="margin-top:8px"><div class="muted" style="font-size:11px;font-weight:600;letter-spacing:.03em">Trapped underwater entries (click to inspect)</div><div class="lv-pain-chips">${pzs.map(z => {
        const col = z.side === 'long' ? 'var(--long)' : 'var(--short)';
        const lbl = `Trapped ${z.side === 'long' ? 'longs' : 'shorts'}`;
        const tipTxt = `${kbig(z.value_usd)} underwater ${z.side === 'long' ? 'longs (breakeven supply above)' : 'shorts (breakeven cover below)'} near ${axp(z.px)} (${spct(z.dist_frac, 1)}${ok(z.p_touch) ? ', ' + pct(z.p_touch, 0) + ' 7d touch' : ''})`;
        return `<button type="button" class="lv-pain-chip" data-lvraw="${z.px}|Pain|${esc(lbl)}|${ok(z.p_touch) ? z.p_touch : ''}|${z.value_usd}" data-tip="${esc(tipTxt)}"><i class="lv-pain-dot" style="background:${col}"></i><b>${esc(kbig(z.value_usd))}</b><span>${z.side === 'long' ? 'L' : 'S'} @ ${esc(axp(z.px))}</span><span class="muted">${spct(z.dist_frac, 1)}</span></button>`;
      }).join('')}</div></div>`
    : '<p class="muted" style="margin-top:8px;font-size:12px">No concentrated trapped-entry cluster within 6 ATR.</p>';
  return `${savedNote}<div class="lv-pills" style="margin-top:0"><span class="lv-pill ${divCls}">${esc(divTxt)}</span><span class="lv-pill">UNCHECKED</span></div>${positioningBarsSvg(pos)}${painHtml}`;
}
function sweepsCard(r) {
  const sws = r.sweeps || [];
  const swCard = (r.cards || {}).sweep_reclaim || {};
  const badge = `<div class="lv-pills" style="margin-top:0"><span class="tier NONE" title="${esc(swCard.sentence || '')}">${esc(swTier(sws))}</span><span class="lv-pill">context only · 0.5% risk cap · paper only</span></div>`;
  if (!sws.length) {
    return `${badge}<p class="muted" style="font-size:12px;margin-bottom:0">No fresh 15m/1h sweep &amp; reclaim setup on ${esc(r.coin)} right now. Triggers only after a closed bar wicks past an unswept level or HL liq cluster and reclaims within 1–3 bars.</p>`;
  }
  const items = sws.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    const confs = (item.confirmations || []).map(c => `<span class="lv-pill ok">${esc(c)}</span>`).join('');
    const cauts = (item.cautions || []).map(c => `<span class="lv-pill warn">${esc(c)}</span>`).join('');
    const levTxt = ok(item.max_safe_leverage) ? `up to ${num(item.max_safe_leverage, 1)}x` : '<span class="liq">none</span>';
    const oddsBtn = ['BTC', 'ETH', 'SOL'].includes(sym) ? `<button class="btn" data-lvodds="${esc(sym)}|${esc(sd)}|${item.stop}|${item.target}">7d Odds</button>` : '';
    return `<div class="lv-sw">
      <div class="lv-head" style="margin-bottom:4px"><span><b class="lean-${esc(sd)}">${esc(sd.toUpperCase())}</b> <span class="tag">${esc(item.interval)}</span> <b>${esc(item.level_label)}</b> ${esc(axp(item.level_px))}</span></div>
      <dl>
        <dt>Entry / Re-test</dt><dd>${esc(axp(item.entry))} / ${esc(axp(item.retest_entry))}</dd>
        <dt>Tight stop (wick ${esc(axp(item.sweep_extreme))})</dt><dd>${esc(axp(item.stop))} (${pct(item.stop_frac, 2)}${ok(item.p_stop_4h) ? ` · 4h/24h ${pct(item.p_stop_4h, 0)}/${pct(item.p_stop_24h, 0)}` : ''})</dd>
        <dt>Target (${esc(item.target_basis)})</dt><dd>${esc(axp(item.target))} (${num(item.r_multiple, 1)}R · BE ${pct(item.fair_win_rate, 0)})</dd>
        <dt>Size (${num(item.risk_pct, 2)}%) · safe lev</dt><dd>${esc(kbig(item.notional_usd))} · ${levTxt}</dd>
      </dl>
      ${(confs || cauts) ? `<div class="lv-pills">${confs}${cauts}</div>` : ''}
      <div class="lv-acts" style="margin-top:6px"><button class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Test in Trade lab</button>${oddsBtn}</div>
    </div>`;
  }).join('');
  return `${badge}${items}`;
}
function sweepRadarPill(o) {
  const sw = o.sweeps || {};
  if (sw.loading) return '<span class="lv-pill scanning" role="status">Sweep Radar: scanning…</span>';
  if (sw.error) return `<span class="lv-pill warn" title="${esc(sw.error)}">Sweep Radar: error</span>`;
  if (!sw.result) return '<span class="lv-pill">Sweep Radar: ready</span>';
  const list = sw.result.setups || [], n = list.length;
  if (n > 0) return `<button type="button" class="lv-pill warn" data-lvradar="1">⚡ ${n} live sweep${n > 1 ? 's' : ''} (${esc(swTier(list))})</button>`;
  return `<span class="lv-pill ok">Sweep Radar: 0 active (${(sw.result.coins_scanned || []).length} scanned)</span>`;
}
function sweepsRadar(o) {
  const sw = o.sweeps || {};
  if (sw.loading) return '<div class="lv-radar muted scanning" role="status">Scanning BTC, ETH, SOL, HYPE 15m/1h bars for fresh sweeps &amp; reclaims…</div>';
  if (sw.error) return `<div class="lv-radar warn">${esc(sw.error)}</div>`;
  if (!sw.result) return '';
  const list = sw.result.setups || [];
  if (!list.length) return sw.open ? `<div class="lv-radar muted">Scanned ${esc((sw.result.coins_scanned || []).join(', '))}: no fresh 15m/1h sweep &amp; reclaim setups right now.</div>` : '';
  return `<div class="lv-radar"><b style="color:var(--strong)">Live 15m/1h sweeps across majors</b> <span class="muted">(${esc(swTier(list))} · 0.5% cap)</span><div class="lv-pills" style="margin-top:6px">${list.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    return `<button type="button" class="btn" data-lvcoin="${esc(sym)}"><span class="lean-${esc(sd)}">${esc(sym)} ${esc(sd)}</span> ${esc(item.interval)} · stop ${pct(item.stop_frac, 1)} · ${ok(item.max_safe_leverage) ? num(item.max_safe_leverage, 1) + 'x safe' : 'low lev'}</button><button type="button" class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Trade lab</button>`;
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
  return `<div class="lv-pills">${flags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : 'info'}">${esc(f.text)}</span>`).join('')}${bits.length ? `<span class="lv-pill">${esc(bits.join(' · '))}</span>` : ''}</div>`;
}
function gexProfileSvg(g) {
  const strikes = Array.isArray(g.top_strikes) ? g.top_strikes.filter(s => ok(s.px)) : [];
  if (!strikes.length) return '';
  const W = 420, rowH = 27, top = 22, H = top + strikes.length * rowH + 14;
  const xLab = 88, xBar0 = 94, xBar1 = 342, cx = (xBar0 + xBar1) / 2, hw = (xBar1 - xBar0) / 2 - 4;
  const maxAbs = Math.max(1, ...strikes.map(s => Math.abs(s.net_gex_1pct_usd || 0)));
  const exp = g.next_expiry || {};
  const cwPx = g.call_wall && ok(g.call_wall.px) ? g.call_wall.px : null;
  const pwPx = g.put_wall && ok(g.put_wall.px) ? g.put_wall.px : null;
  const pinPx = ok(exp.top_pin_strike) ? exp.top_pin_strike : null;

  let svg = `<text x="${xLab - 4}" y="13" text-anchor="end" style="fill:var(--muted);font-size:9.5px">STRIKE</text>` +
    `<text x="${cx - 6}" y="13" text-anchor="end" style="fill:var(--short);font-size:9.5px">← PUT -GEX</text>` +
    `<text x="${cx + 6}" y="13" text-anchor="start" style="fill:var(--good);font-size:9.5px">+GEX CALL →</text>` +
    `<text x="${W - 2}" y="13" text-anchor="end" style="fill:var(--muted);font-size:9.5px">NET /1%</text>` +
    `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${top - 2}" y2="${H - 6}" stroke="var(--line-strong)" stroke-width="1"/>`;

  const rowY = i => top + i * rowH + rowH / 2;
  strikes.forEach((s, i) => {
    const cy = rowY(i), net = s.net_gex_1pct_usd || 0, barW = Math.max(2, Math.abs(net) / maxAbs * hw);
    const isPos = net >= 0, col = isPos ? 'var(--good)' : 'var(--short)';
    const bx = isPos ? cx : cx - barW;
    const tags = [];
    if (cwPx && Math.abs(s.px - cwPx) / cwPx < 0.001) tags.push('CW');
    if (pwPx && Math.abs(s.px - pwPx) / pwPx < 0.001) tags.push('PW');
    if (pinPx && Math.abs(s.px - pinPx) / pinPx < 0.001) tags.push('PIN');
    const tagTxt = tags.length ? ' ' + tags.join('/') : '';
    const tipTxt = `Strike ${axp(s.px)} (${spct(s.dist_frac, 1)}${tagTxt}): Net ${net >= 0 ? '+' : '-'}${kbig(Math.abs(net))}/1% · Gross ${kbig(s.gross_gex_1pct_usd)}/1% · Call OI ${num(s.call_oi, 0)} / Put OI ${num(s.put_oi, 0)} · click to inspect`;
    svg += `<g class="lv-hit" data-lvraw="${s.px}|GEX|Deribit ${esc(axp(s.px))} strike${esc(tagTxt)}||${s.gross_gex_1pct_usd || 0}" data-tip="${esc(tipTxt)}">` +
      `<line x1="${xBar0}" x2="${xBar1}" y1="${cy.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="var(--line)" stroke-opacity=".35"/>` +
      `<text x="${xLab - 4}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:${tags.length ? 'var(--strong)' : 'var(--ink)'};font-weight:${tags.length ? '700' : '400'}">${esc(axp(s.px))}${tagTxt ? ' ' + esc(tags[0]) : ''}</text>` +
      `<rect x="${bx.toFixed(1)}" y="${(cy - 7.5).toFixed(1)}" width="${barW.toFixed(1)}" height="15" rx="2" fill="${col}" fill-opacity=".84"/>` +
      `<text x="${W - 2}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:${col};font-weight:700">${net >= 0 ? '+' : '-'}${esc(kbig(Math.abs(net)))}</text>` +
      `<rect x="0" y="${(cy - rowH / 2).toFixed(1)}" width="${W}" height="${rowH}" fill="transparent"/></g>`;
  });

  const interpY = val => {
    if (!ok(val)) return null;
    if (strikes.length === 1) return val >= strikes[0].px ? top + 2 : H - 10;
    if (val >= strikes[0].px) return top + 2;
    const last = strikes.length - 1;
    if (val <= strikes[last].px) return H - 10;
    for (let i = 0; i < last; i++) {
      const hiP = strikes[i].px, loP = strikes[i + 1].px;
      if (val <= hiP && val >= loP) {
        const t = hiP > loP ? (hiP - val) / (hiP - loP) : 0.5;
        return rowY(i) + t * (rowY(i + 1) - rowY(i));
      }
    }
    return null;
  };
  const yNow = interpY(g.spot_px), yFlip = interpY(g.gamma_flip);
  if (ok(yNow)) {
    const ny = yNow < top + 12 ? yNow + 10 : yNow - 3;
    svg += `<line x1="${xBar0}" x2="${xBar1}" y1="${yNow.toFixed(1)}" y2="${yNow.toFixed(1)}" stroke="var(--strong)" stroke-dasharray="4,3" stroke-width="1.4"/>` +
      `<text x="${xBar0 + 4}" y="${ny.toFixed(1)}" style="fill:var(--strong);font-weight:700;font-size:9.5px">NOW ${esc(axp(g.spot_px))}</text>`;
  }
  if (ok(yFlip)) {
    const fy = yFlip < top + 12 ? yFlip + 10 : yFlip - 3;
    svg += `<line x1="${xBar0}" x2="${xBar1}" y1="${yFlip.toFixed(1)}" y2="${yFlip.toFixed(1)}" stroke="var(--amber)" stroke-dasharray="3,2" stroke-width="1.4"/>` +
      `<text x="${xBar1 - 2}" y="${fy.toFixed(1)}" text-anchor="end" style="fill:var(--amber);font-weight:700;font-size:9.5px">FLIP ${esc(axp(g.gamma_flip))}</text>`;
  }
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(g.coin || '')} Deribit strike gamma exposure profile">${svg}</svg>`;
}
function gexCard(r) {
  const g = r.gex;
  if (!g) return `<p class="muted">Deribit option gamma walls cover BTC, ETH and SOL when the live chain is available.</p>`;
  const regMap = {
    pinning: ['+GEX Pinning', 'ok'],
    accelerating: ['-GEX Accelerating', 'warn'],
    neutral: ['Balanced GEX', ''],
  };
  const [rTxt, rCls] = regMap[g.regime] || ['Balanced GEX', ''];
  const exp = g.next_expiry || {};
  const net = g.net_gex_1pct_usd || 0;
  return `<div class="lv-pills" style="margin-top:0"><span class="lv-pill ${rCls}">${esc(rTxt)}</span>${exp.pin_window ? '<span class="lv-pill warn">Pin window (&le;72h)</span>' : ''}<span class="lv-pill">UNCHECKED · est. sign</span></div>
    ${gexProfileSvg(g)}
    <div class="lv-metrics">
      <div class="lv-met"><span>Est. Net / Gross GEX (1%)</span><b class="${net >= 0 ? 'good' : 'blue'}">${net >= 0 ? '+' : '-'}${esc(kbig(Math.abs(net)))} <span class="muted">(${esc(kbig(g.gross_gex_1pct_usd || 0))})</span></b></div>
      <div class="lv-met"><span>Call Wall / Put Wall</span><b>${g.call_wall ? esc(axp(g.call_wall.px)) : na} / ${g.put_wall ? esc(axp(g.put_wall.px)) : na}</b></div>
      <div class="lv-met"><span>Est. Gamma Flip</span><b>${ok(g.gamma_flip) ? `${esc(axp(g.gamma_flip))} (${spct(g.gamma_flip / g.spot_px - 1, 1)})` : 'none in ±25%'}</b></div>
      <div class="lv-met"><span>Next Expiry (${ok(exp.hours_to_expiry) ? num(exp.hours_to_expiry, 0) + 'h' : na})</span><b>Pin ${ok(exp.top_pin_strike) ? esc(axp(exp.top_pin_strike)) : na} · MP ${ok(exp.max_pain_px) ? esc(axp(exp.max_pain_px)) : na}</b></div>
    </div>
    <p class="muted" style="margin-top:6px;font-size:11.5px">${esc(g.assumption_note || '')}</p>`;
}
function sessionClockHtml(io) {
  const sess = Array.isArray(io.sessions) ? io.sessions : [];
  if (!sess.length) return '';
  return `<div class="lv-clock" aria-label="24-hour UTC session volatility clock">${sess.map(s => {
    const raw = String(s.session || '');
    const m = raw.match(/^([^(]+)\(([^)]+)\)/);
    const name = (m ? m[1] : raw.split(' ')[0]).trim();
    const hrsTxt = m ? m[2].replace(/\s*UTC/i, '').trim() : '';
    const mult = ok(s.mult) ? s.mult : 1;
    const barPct = Math.max(12, Math.min(100, ((mult - 0.55) / 1.05) * 100));
    const col = mult >= 1.15 ? 'var(--warn)' : mult <= 0.92 ? 'var(--good)' : 'var(--amber)';
    const tipTxt = `${raw}: ${num(mult, 2)}x typical hourly volatility${s.active ? ' (ACTIVE NOW)' : ''}`;
    return `<div class="lv-sess${s.active ? ' on' : ''}" data-tip="${esc(tipTxt)}">
      <span class="lv-sess-n">${esc(name)}</span>
      <span class="lv-sess-h">${esc(hrsTxt)}</span>
      <span class="lv-sess-m" style="color:${col}">${num(mult, 2)}x</span>
      <div class="lv-sess-bar"><i style="width:${barPct.toFixed(0)}%;background:${col}"></i></div>
    </div>`;
  }).join('')}</div>`;
}
function intradayWhiskerSvg(io, price) {
  const hs = Array.isArray(io.horizons) ? io.horizons.filter(h => Array.isArray(h.band_50) && Array.isArray(h.band_80)) : [];
  if (!hs.length) return '';
  const W = 420, rowH = 26, top = 20, H = top + hs.length * rowH + 8;
  const xL = 70, xR = 326, cx = (xL + xR) / 2, hw = (xR - xL) / 2 - 4;
  const maxAbs = Math.max(0.02, ...hs.flatMap(h => [
    Math.abs(h.band_80[0] || 0), Math.abs(h.band_80[1] || 0), h.stop_20pct_dn || 0, h.stop_20pct_up || 0
  ])) * 1.1;
  const X = f => cx + (f / maxAbs) * hw;
  let svg = `<text x="2" y="12" style="fill:var(--muted);font-size:9.5px">HORIZON</text>` +
    `<text x="${cx.toFixed(1)}" y="12" text-anchor="middle" style="fill:var(--muted);font-size:9.5px">50% / 80% RANGE · 20% STOP</text>` +
    `<text x="${W - 2}" y="12" text-anchor="end" style="fill:var(--muted);font-size:9.5px">20% STOP</text>` +
    `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${top - 2}" y2="${H - 4}" stroke="var(--line-strong)" stroke-dasharray="2,2"/>`;
  hs.forEach((h, i) => {
    const cy = top + i * rowH + rowH / 2;
    const x80a = X(h.band_80[0]), x80b = X(h.band_80[1]), x50a = X(h.band_50[0]), x50b = X(h.band_50[1]);
    const xDn = X(-(h.stop_20pct_dn || 0)), xUp = X(h.stop_20pct_up || 0);
    const pLo = ok(price) ? ` (${axp(price * (1 - h.stop_20pct_dn))} / ${axp(price * (1 + h.stop_20pct_up))})` : '';
    const tipTxt = `${h.hours}h (${num(h.session_mult, 2)}x session): 50% ${spct(h.band_50[0], 1)}..${spct(h.band_50[1], 1)} · 80% ${spct(h.band_80[0], 1)}..${spct(h.band_80[1], 1)} · 20%-hit stop -${pct(h.stop_20pct_dn, 1)} / +${pct(h.stop_20pct_up, 1)}${pLo}`;
    svg += `<g data-tip="${esc(tipTxt)}">` +
      `<text x="2" y="${(cy + 3.5).toFixed(1)}" style="fill:var(--strong);font-weight:700">${h.hours}h</text>` +
      `<text x="32" y="${(cy + 3.5).toFixed(1)}" style="fill:var(--muted);font-size:9.5px">${num(h.session_mult, 2)}x</text>` +
      `<line x1="${xL}" x2="${xR}" y1="${cy.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="var(--line)" stroke-opacity=".45"/>` +
      `<rect x="${Math.min(x80a, x80b).toFixed(1)}" y="${(cy - 2).toFixed(1)}" width="${Math.max(2, Math.abs(x80b - x80a)).toFixed(1)}" height="4" rx="2" fill="var(--blue)" fill-opacity=".38"/>` +
      `<rect x="${Math.min(x50a, x50b).toFixed(1)}" y="${(cy - 5).toFixed(1)}" width="${Math.max(2, Math.abs(x50b - x50a)).toFixed(1)}" height="10" rx="2" fill="var(--blue)" fill-opacity=".80"/>` +
      `<line x1="${xDn.toFixed(1)}" x2="${xDn.toFixed(1)}" y1="${(cy - 7).toFixed(1)}" y2="${(cy + 7).toFixed(1)}" stroke="var(--warn)" stroke-width="2"/>` +
      `<line x1="${xUp.toFixed(1)}" x2="${xUp.toFixed(1)}" y1="${(cy - 7).toFixed(1)}" y2="${(cy + 7).toFixed(1)}" stroke="var(--warn)" stroke-width="2"/>` +
      `<text x="${W - 2}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:var(--ink)">${pct(h.stop_20pct_dn, 1)} / ${pct(h.stop_20pct_up, 1)}</text>` +
      `<rect x="0" y="${(cy - rowH / 2).toFixed(1)}" width="${W}" height="${rowH}" fill="transparent"/></g>`;
  });
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Short-horizon 4h to 48h session volatility range whiskers">${svg}</svg>`;
}
function liqSurvivalMeterHtml(io) {
  const rows = Array.isArray(io.leverage_table) ? io.leverage_table : [];
  if (!rows.length) return '';
  const sideBar = (lbl, obj) => {
    if (!obj) return `<div class="lv-liq-side"><div class="lv-liq-top"><span class="muted">${lbl}</span><span class="muted">n/a</span></div><div class="lv-liq-track"></div></div>`;
    const p24 = Math.max(0, Math.min(1, obj.p_24h || 0)), p48 = Math.max(p24, Math.min(1, obj.p_48h || 0));
    const hot = p24 >= 0.05 || p48 >= 0.15;
    const tipTxt = `${lbl} liquidation @ ${axp(obj.liq_px)} (${pct(obj.dist_frac, 1)} away): ${pct(p24, 1)} in 24h · ${pct(p48, 1)} in 48h (${ioWord(io)}; small chances ran 2-3x higher on history)`;
    return `<div class="lv-liq-side" data-tip="${esc(tipTxt)}">
      <div class="lv-liq-top"><span class="muted">${lbl}</span><span class="${hot ? 'liq' : 'good'}">${pct(p24, 0)} / ${pct(p48, 0)}</span></div>
      <div class="lv-liq-track"><i class="lv-liq-48" style="width:${(p48 * 100).toFixed(1)}%"></i><i class="lv-liq-24" style="width:${(p24 * 100).toFixed(1)}%"></i></div>
    </div>`;
  };
  return `<div class="lv-liq-wrap">
    <div class="lv-liq-hdr"><span>Liquidation touch risk (24h / 48h)</span><span class="liq">crimson = liq risk</span></div>
    ${rows.map(row => `<div class="lv-liq-row"><b style="color:var(--strong)">${row.leverage}x</b>${sideBar('L', row.long)}${sideBar('S', row.short)}</div>`).join('')}
  </div>`;
}
function intradayOddsCard(r) {
  const io = r.intraday_odds;
  if (!io) return '<p class="muted">Short-horizon 4h–48h session-volatility odds need at least 7 days of 1h candles.</p>';
  return `<div class="lv-pills" style="margin-top:0"><span class="lv-pill warn" title="${esc((io.evidence || {}).text || '')}">${esc(ioTag(io))}</span><span class="lv-pill ok">${esc(io.current_session)}${io.is_weekend_now ? ' · weekend' : ''}</span><span class="lv-pill">next 4h ${num(io.next_4h_mult, 2)}x · vol ${num(io.vol_regime_ratio, 2)}x</span></div>
    ${sessionClockHtml(io)}
    ${intradayWhiskerSvg(io, r.price)}
    ${liqSurvivalMeterHtml(io)}
    <p class="muted" style="margin-top:8px;font-size:11.5px">${esc((io.evidence || {}).text || '')}</p>`;
}
function levelsOut(o) {
  if (o.loading && !o.result) return levelsWaiting(o, 'Price Chart');
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Pick a coin.</p>';
  const ev = r.evidence || {}, fwd = r.forward, h2 = ev.h2 || {};
  const headActs = `<div class="lv-acts"><button class="btn go" data-sim="${esc(r.coin)}">Open in Trade lab</button>${['BTC', 'ETH', 'SOL'].includes(r.coin) ? `<button class="btn" data-odds="${esc(r.coin)}">7d Odds</button>` : ''}</div>`;
  const saysOpen = S.levels.drawers.says ? ' open' : '';
  const testedOpen = S.levels.drawers.tested ? ' open' : '';
  return `<div class="grid">
    <div class="c12 box">
      <div class="lv-head"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· ATR ${axp(r.atr)} (${pct(r.atr_frac, 1)}) · touch odds: ${esc((r.odds || {}).label || 'unavailable')}</span></h2>${headActs}</div>
      ${microFlowStrip(r)}${liqStatus(r)}
    </div>
    ${levelsBento(r)}
    <div class="c8 lv-stack">
      <div class="box lv-ladder-box">
        <div class="lv-head"><h2>${o.view === 'chart' ? 'Price Chart' : 'Unified Price Ladder'}</h2>${lvViewSwitch(o)}</div>
        ${ladderToggleBar(r)}
        <div id="lv-plan-rib">${lvChartPlanRibbon(r)}</div>
        ${o.view === 'chart' ? `<div id="lv-pc"></div><div id="lv-chart-leg">${lvChartLegend(r)}</div><div id="lv-pick-bar">${lvChartPickBar(r)}</div><div id="lv-chart-read">${lvChartReadHtml(o)}</div>` : `<div id="lv-ladder-wrap">${ladderSvg(r)}</div><div id="lv-pick-bar">${lvChartPickBar(r)}</div><div id="lv-chart-read">${lvChartReadHtml(o)}</div>`}
      </div>
      <div class="lv-subgrid">
        <div class="box" id="lv-inspector">${levelInspectorCard(r)}</div>
        <div class="box"><h2>Live 15m/1h Sweeps</h2>${sweepsCard(r)}</div>
      </div>
    </div>
    <div class="c4 lv-stack">
      <div class="box" id="lv-plan">${planBox(r)}</div>
      <div class="box"><h2>Daily pullback plan</h2>${planCard(r)}</div>
    </div>
    <div class="c4 box"><h2>Moves and leverage, next 4 to 48 hours</h2>${intradayOddsCard(r)}</div>
    <div class="c4 box"><h2>Deribit GEX Profile</h2>${gexCard(r)}</div>
    <div class="c4 box"><h2>Who is positioned where on Hyperliquid</h2>${positioningCard(r)}</div>
    <details class="c12 box lv-drawer" id="lv-dr-says"${saysOpen}>
      <summary><span class="lv-drawer-t"><b>What it says</b> <span class="muted" style="font-weight:400;font-size:12px">(${(r.lines || []).length} notes · plain-language digest)</span></span>
        <span class="lv-dr-badges"><span class="lv-pill">touch odds: ${esc((r.odds || {}).label || 'unavailable')}</span><span class="lv-pill">no direction forecast</span><span class="lv-pill">paper only</span></span></summary>
      <div class="lv-drawer-body"><ul class="lv-lines" style="margin:0;padding-left:18px">${(r.lines || []).map(l => `<li>${esc(l)}</li>`).join('')}</ul></div>
    </details>
    <details class="c12 box lv-drawer" id="lv-dr-tested"${testedOpen}>
      <summary><span class="lv-drawer-t"><b>What was tested</b> <span class="muted" style="font-weight:400;font-size:12px">(preregistration &amp; evidence ledger)</span></span>
        <span class="lv-dr-badges"><span class="muted" style="font-size:11px">long:</span>${tier(h2.long)}<span class="muted" style="font-size:11px">short:</span>${tier(h2.short)}<span class="tier NONE">sweeps ${esc(swTier(r.sweeps))}</span><span class="lv-pill warn">session odds ${esc(ioTag(r.intraday_odds))}</span><span class="lv-pill">liqs unread 2027-06-01</span></span></summary>
      <div class="lv-drawer-body">
        <dl><dt>Key highs and lows draw price?</dt><dd>${esc(words(ev.h1 || ''))}</dd><dt>Touched levels turn price back?</dt><dd>${esc(words(ev.h1b || ''))}</dd>
        <dt>Long pullback rule</dt><dd>${tier(h2.long)}</dd><dt>Short pullback rule</dt><dd>${tier(h2.short)}</dd>
        <dt>Intraday sweep &amp; reclaim</dt><dd><span class="tier NONE">${esc(swTier(r.sweeps))}</span> ${esc(((r.cards || {}).sweep_reclaim || {}).sentence || '')}</dd>
        ${(((r.cards || {}).all) || []).filter(c => String(c.key).startsWith('line:')).map(c => `<dt>${esc(c.label)}</dt><dd>${gradePill(c.grade, c.finding)} ${esc(c.sentence || '')}</dd>`).join('')}
        <dt>After liquidation cascades</dt><dd>${gradePill(((r.cards || {}).cascade || {}).grade)} ${esc(((r.cards || {}).cascade || {}).sentence || '')}</dd>
        <dt>4h–7d session Odds</dt><dd><span class="tier NONE">${esc(ioTag(r.intraday_odds))}</span> ${esc(((r.intraday_odds || {}).evidence || {}).text || '')}</dd>
        <dt>Deribit GEX</dt><dd><span class="tier NONE">UNCHECKED</span></dd>
        <dt>Liquidation clusters as magnets</dt><dd>unread until 2027-06-01</dd></dl>
        <p class="muted" style="margin-top:8px">${esc(ev.h1_text || '')} ${esc(ev.h1b_text || '')}</p>
        <p class="muted" style="margin-bottom:0">Results: ${esc(ev.result_doc || '')}. Forward study: ${esc(ev.forward_doc || '')}${fwd ? ` (${fwd.snapshots} snapshots on ${fwd.weeks} weeks so far; counts only)` : ''}.</p>
      </div>
    </details>
  </div>`;
}
function syncLevelsHeader() {
  const o = S.levels, chips = ['BTC', 'ETH', 'SOL', 'HYPE'];
  document.querySelectorAll('#f-levels [data-lvcoin]').forEach(b => b.classList.toggle('on', b.dataset.lvcoin === o.coin));
  const f = $('f-levels');
  if (f && f.coin && document.activeElement !== f.coin) f.coin.value = chips.includes(o.coin) ? '' : o.coin;
  const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(o);
}
function renderLevels() {
  const o = S.levels, chips = ['BTC', 'ETH', 'SOL', 'HYPE'];
  if (!$('f-levels')) {
    $('tab-coin').innerHTML = '';
    $('tab-levels').innerHTML = `<div class="grid"><div class="c12 box" style="padding:10px 14px">
      <div class="lv-head" style="margin-bottom:6px"><h2>Price levels and plans</h2><span id="levels-radar-pill">${sweepRadarPill(o)}</span></div>
      <form id="f-levels" class="lv-chips">${chips.map(c => `<button type="button" class="btn${o.coin === c ? ' on' : ''}" data-lvcoin="${c}">${c}</button>`).join('')}
        <input name="coin" placeholder="Any Hyperliquid coin" aria-label="Coin" autocomplete="off" required value="${chips.includes(o.coin) ? '' : esc(o.coin)}" style="max-width:170px"/><button class="btn go">Show</button>
        <span class="muted" style="font-size:11.5px;margin-left:6px">Measured lines, HL liquidations &amp; paper trade cards · never forecasts direction</span>
        <button type="button" class="btn" data-lvsweeps="1" style="margin-left:auto">Scan majors for sweeps</button></form>
      <div id="levels-radar">${sweepsRadar(o)}</div>
    </div></div><div id="levels-out" style="margin-top:12px">${levelsOut(o)}</div>`;
    mountLevelsChart();
  } else {
    syncLevelsHeader();
    paintLevels();
  }
}
function paintLevels() {
  if (S.tab === 'coin') { if (!$('coin-out')) return; const act = document.activeElement; if (!(act && act.form && act.form.id === 'f-plan')) renderCoin(); return; }
  if (S.tab !== 'levels') return;
  if (!$('f-levels')) { renderLevels(); return; }
  const act = document.activeElement;
  if (act && act.form && act.form.id === 'f-plan') { const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(S.levels); return; }
  const el = $('levels-out'); if (el) el.innerHTML = levelsOut(S.levels);
  const rad = $('levels-radar'); if (rad) rad.innerHTML = sweepsRadar(S.levels);
  const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(S.levels);
  mountLevelsChart();
}
async function runSweeps(explicit) {
  const sw = S.levels.sweeps;
  if (explicit) sw.open = true;
  sw.loading = true; sw.error = ''; paintLevels();
  try { sw.result = await api('sweeps'); }
  catch (err) { sw.result = null; sw.error = err.message; }
  sw.loading = false; paintLevels();
}
async function pollLevels() {
  clearTimeout(S.levels.poll);
  if (!levelsOpen()) return;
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
  if (!o.result || o.result.coin !== o.coin) loadEarlyCandles(o.coin);
  let syncHeader = false;
  try {
    const res = await api('levels/' + encodeURIComponent(o.coin));
    if (seq !== o.seq) return;
    o.result = res;
    if (res && res.coin && res.coin !== o.coin) { o.coin = res.coin; syncHeader = true; }
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false;
  if (syncHeader && S.tab === 'levels') syncLevelsHeader();
  paintLevels();
  if (o.result && o.result.liq && o.result.liq.status === 'reading') pollLevels();
}
/* ── Tab 9: Practise on past charts ───────────────────────────── */
"""
