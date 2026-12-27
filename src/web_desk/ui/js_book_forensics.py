"""Tab 4 Book: profile, picks, close modals, Wealthsimple import, staging banners, Execution Coach, O1 sprint and markouts, Core holdings, Unified Portfolio, Options Forensics SVGs, and the staging ticket / real-fill logger.

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_BOOK_ENTRY = """async function saveProfileWeb() {
  const body = {
    tfsa_usd: document.getElementById('pf-tfsa').value,
    risk_budget_usd: document.getElementById('pf-risk').value,
    cash_etf: document.getElementById('pf-cash').value,
    tfsa_room_cad: document.getElementById('pf-room').value,
    tfsa_contributed_ytd_cad: document.getElementById('pf-ytd').value,
  };
  const resp = await fetch('/desk/api/profile', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  if (d.ok) { setToast('Profile saved', 'good'); await loadAll(false); }
  else setToast('Could not save the profile: ' + whyText(d.error));
}

function autoSizePickShares() {
  const px = parseFloat(document.getElementById('lg-px').value);
  const st = parseFloat(document.getElementById('lg-st').value);
  const hint = document.getElementById('lg-size-hint');
  if (!(px > 0)) { if (hint) hint.textContent = ''; return; }
  const pf = STATE?.profile || {};
  const heat = STATE?.portfolio_heat || {};
  const riskBudget = Math.min(Number(pf.risk_budget_usd || 300), Number(heat.remaining_heat_usd ?? pf.risk_budget_usd ?? 300));
  const effStop = (st > 0 && st !== px) ? st : (px * 0.93);
  const riskPerSh = Math.max(0.01, Math.abs(px - effStop));
  const maxNotional = Number(pf.tfsa_usd || 15000) * 0.20;
  const rawSh = Math.min(riskBudget / riskPerSh, maxNotional / px);
  const sh = pf.fractional_shares !== false ? Math.max(0, Math.round(rawSh * 100) / 100) : Math.max(0, Math.floor(rawSh));
  document.getElementById('lg-sh').value = sh > 0 ? String(sh) : '0';
  if (hint) hint.textContent = `Auto: ${sh} sh ($${Math.round(sh*px).toLocaleString()} · risk $${Math.round(sh*riskPerSh)} @ $${effStop.toFixed(2)} stop)`;
}

async function applyRebalanceWeb() {
  const resp = await fetch('/desk/api/rebalance-apply', { method: 'POST' });
  const d = await resp.json();
  if (d.ok) { setToast(`Rebalance saved (${d.last_rebalance_date})`, 'good'); await loadAll(false); }
  else setToast('Could not save the rebalance: ' + whyText(d.error));
}

function activePickChartRead(ticker) {
  const tk = String(ticker || '').trim().toUpperCase();
  if (tk && _CARD_DATA && String(_CARD_DATA.ticker || '').toUpperCase() === tk) {
    const r = (_CARD_DATA.chart_reads || {})[_CARD_TF] || (_CARD_DATA.chart_reads || {})['1Y'] || null;
    if (r && r.stance) return { stance: r.stance, interval: r.interval_label || _CARD_TF || '1Y', tone: r.stance_tone || 'info' };
  }
  return null;
}
function syncPickChartReadBadge() {
  const badge = document.getElementById('lg-cr-badge');
  if (!badge) return;
  const tk = (document.getElementById('lg-tk')?.value || '').trim().toUpperCase();
  const cr = activePickChartRead(tk);
  if (cr) {
    const tone = String(cr.tone || 'info').replace(/[^a-z]/g, '') || 'info';
    badge.innerHTML = `<span class="cr-stance tone-${tone}" title="Attached from the Ticker card">${esc(cr.interval)} · ${esc(cr.stance)}</span>`;
  } else {
    badge.innerHTML = '<span class="muted">The chart read attaches itself from the Ticker card</span>';
  }
}

async function submitLogPick() {
  if (!document.getElementById('lg-sh').value) autoSizePickShares();
  const tk = document.getElementById('lg-tk').value.trim().toUpperCase();
  const cr = activePickChartRead(tk);
  const body = {
    ticker: tk,
    price: Number(document.getElementById('lg-px').value),
    shares: Number(document.getElementById('lg-sh').value || 1),
    stop_price: document.getElementById('lg-st').value || null,
    target_price: document.getElementById('lg-tg').value || null,
    playbook_id: document.getElementById('lg-pb').value,
    thesis_note: (document.getElementById('lg-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('lg-setup')?.value || '').trim(),
    chart_read_stance: cr ? cr.stance : '',
    chart_read_interval: cr ? cr.interval : '',
  };
  if (body.ticker && body.price > 0 && document.getElementById('lg-sh').value.trim() === '0') {
    setToast('Auto-size gives 0 shares: open trades already use the risk budget. Type a share count to log it anyway.', 'warn'); return;
  }
  if (!body.ticker || !(body.price > 0) || !(body.shares > 0)) { setToast('Type a ticker, a price and a number of shares', 'warn'); return; }
  const resp = await fetch('/desk/api/log-pick', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  if (d.ok) {
    setToast(`Logged pick #${d.pick_id} (${body.ticker})`, 'good');
    document.getElementById('lg-tk').value = '';
    document.getElementById('lg-px').value = '';
    document.getElementById('lg-sh').value = '';
    if (document.getElementById('lg-thesis')) document.getElementById('lg-thesis').value = '';
    if (document.getElementById('lg-setup')) document.getElementById('lg-setup').value = '';
    syncPickChartReadBadge();
    await loadAll(false);
  } else setToast('Could not log the trade: ' + whyText(d.error));
}

function openCloseModal(pid, ticker, curPx) {
  CLOSING_PICK_ID = pid;
  document.getElementById('cm-label').textContent = `Closing Pick #${pid} — ${ticker}`;
  document.getElementById('cm-px').value = curPx != null ? Number(curPx).toFixed(2) : '';
  document.getElementById('cm-note').value = '';
  document.getElementById('close-modal').classList.add('open');
}
function hideCloseModal() { document.getElementById('close-modal').classList.remove('open'); }
async function confirmClosePick() {
  const px = Number(document.getElementById('cm-px').value);
  if (!(px > 0) || !CLOSING_PICK_ID) { setToast('Type the exit price', 'warn'); return; }
  const body = {
    pick_id: CLOSING_PICK_ID,
    exit_price: px,
    close_tag: document.getElementById('cm-tag').value,
    notes: document.getElementById('cm-note').value.trim(),
  };
  const resp = await fetch('/desk/api/close-pick', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body) });
  const d = await resp.json();
  hideCloseModal();
  if (d.ok) { setToast(`Closed #${d.pick_id} [${d.close_tag}]`, 'good'); await loadAll(false); }
  else setToast('Could not close the trade: ' + whyText(d.error));
}

function openCloseOptModal(eid, ticker, strat, entryPx) {
  CLOSING_OPT_ID = eid;
  document.getElementById('co-label').textContent = `Closing Option #${eid} — ${ticker} ${strat} (Entry $${Number(entryPx||0).toFixed(2)})`;
  document.getElementById('co-px').value = '';      // no current price is stored for it, so the exit is typed in
  document.getElementById('close-opt-modal').classList.add('open');
}
function hideCloseOptModal() { document.getElementById('close-opt-modal').classList.remove('open'); }
async function confirmCloseOption() {
  const raw = document.getElementById('co-px').value.trim(), px = Number(raw);
  if (!raw || isNaN(px) || px < 0 || !CLOSING_OPT_ID) { setToast('Type the exit price. Use 0 if it expired worthless.', 'warn'); return; }
  const resp = await fetch('/desk/api/close-option', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ entry_id: CLOSING_OPT_ID, exit_price: px, close_tag: document.getElementById('co-tag').value }),
  });
  const d = await resp.json();
  hideCloseOptModal();
  if (d.ok) {
    setToast(`Closed #${d.entry_id} ${d.ticker}: P&L ${usd(d.pnl_usd||0, 2)} (${Number(d.pnl_pct||0).toFixed(1)}%)`, 'good');
    await loadAll(false);
  } else setToast('Could not close the option trade: ' + whyText(d.error));
}

async function handleWsFile(file) {
  if (!file) return;
  const text = await file.text();
  setToast(`Importing ${file.name}…`);
  const resp = await fetch('/desk/api/import-ws-csv', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ filename: file.name, csv_text: text }),
  });
  const d = await resp.json();
  if (d.ok) {
    setToast(`Imported ${file.name}: ${d.core_updates} core, ${d.picks_logged} logged, ${d.picks_closed || 0} closed (${d.skipped_duplicates} dupes)`, 'good');
    await loadAll(false);
  } else setToast('Could not import the file: ' + whyText(d.error));
}
(function wireDrop() {
  const dz = document.getElementById('ws-drop');
  if (!dz) return;
  dz.addEventListener('dragover', e => { e.preventDefault(); dz.classList.add('over'); });
  dz.addEventListener('dragleave', () => dz.classList.remove('over'));
  dz.addEventListener('drop', e => {
    e.preventDefault(); dz.classList.remove('over');
    if (e.dataTransfer.files && e.dataTransfer.files[0]) handleWsFile(e.dataTransfer.files[0]);
  });
})();

let _cardSeq = 0;
"""

JS_BOOK_EXEC_FORENSICS = """function renderTicketCooldownBanner(tk) {
  const el = document.getElementById('tm-cooldown-banner');
  if (!el) return;
  const tg = tk && tk.tilt_guard ? tk.tilt_guard : null;
  if (!tg || !tg.triggered) {
    el.style.display = 'none';
    el.innerHTML = '';
    return;
  }
  const hi = tg.severity === 'high_tilt';
  const rTxt = (tg.reasons || []).map(r => esc(r)).join(' ');
  el.style.display = 'block';
  el.className = 'tilt-banner' + (hi ? ' high' : '');
  el.innerHTML = `<div class="ec-banner-head"><span>SOFT COOLDOWN GUARD (${hi ? 'HIGH TILT' : 'SOFT COOLDOWN'})</span><span class="pill ${hi ? 'bad' : 'warn'}">${tg.consecutive_losses || 0} loss streak · ${Number(tg.daily_loss_util_pct || 0).toFixed(0)}% daily cap</span></div>` +
    `<div>${rTxt}</div>` +
    `<div class="muted" style="font-size:11.5px;margin-top:3px">${esc(tg.prompt || '')}</div>` +
    `<label class="tilt-ack"><input type="checkbox" id="tm-tilt-ack"/> I paused and confirm this trade still passes my written rules (optional soft check)</label>`;
}

function renderTicketH4Banner(tk) {
  const el = document.getElementById('tm-h4-banner');
  if (!el) return;
  const ec = tk && tk.execution_coach ? tk.execution_coach : null;
  const h4 = ec && ec.h4_timing ? ec.h4_timing : null;
  const okA = ec && ec.options_k ? ec.options_k : null;
  if (!h4 || (tk && tk.asset_type === 'stock')) {
    el.style.display = 'none';
    el.innerHTML = '';
    return;
  }
  const sev = 'sev-' + String(h4.severity || 'info').replace(/[^a-z]/g, '');
  const kLine = okA && okA.median_realized_k != null
    ? `Your realized median k: <b>${Number(okA.median_realized_k).toFixed(2)}</b> vs ${Number(okA.hurdle_k || 0.35).toFixed(2)} O1 hurdle (${okA.n_filled || 0}/${okA.n_attempts || 0} filled)`
    : `O1 hurdle: work limits inside k <= ${Number((okA && okA.hurdle_k) || 0.35).toFixed(2)} (${(okA && okA.n_filled) || 0} fills logged)`;
  el.style.display = 'block';
  el.className = 'ec-banner ' + sev;
  el.innerHTML = `<div class="ec-banner-head"><span>${esc(h4.headline || '')}</span><span class="pill ${h4.severity==='danger'?'bad':h4.severity==='warn'?'warn':h4.severity==='optimal'?'good':'info'}">${esc(h4.et_time || '')}</span></div>` +
    `<div>${esc(h4.detail || '')}</div>` +
    `<div class="ec-banner-meta"><span>Spread regime: <b>${esc(h4.spread_hint || '')}</b></span><span>Optimal: <b>${esc(h4.next_optimal_window || '')}</b></span><span>${kLine}</span></div>`;
}

function renderDeskExecutionCoach(ec) {
  const box = document.getElementById('b-exec-coach');
  if (!box) return;
  if (!ec || !ec.h4_timing || !ec.options_k) {
    box.innerHTML = '<p class="muted">Execution coach unavailable.</p>';
    return;
  }
  const h4 = ec.h4_timing;
  const okA = ec.options_k;
  const cm = ec.crypto_maker || {};
  const meta = document.getElementById('b-ec-meta');
  if (meta) meta.textContent = `${h4.et_time || ''} · ${okA.n_attempts || 0} option fill attempts logged`;
  const sev = 'sev-' + String(h4.severity || 'info').replace(/[^a-z]/g, '');
  const medK = okA.median_realized_k != null ? Number(okA.median_realized_k).toFixed(2) : '—';
  const meanK = okA.mean_realized_k != null ? Number(okA.mean_realized_k).toFixed(2) : '—';
  const fr = okA.fill_rate != null ? Math.round(okA.fill_rate * 100) + '%' : '—';
  const inH = okA.pct_within_hurdle != null ? Math.round(okA.pct_within_hurdle * 100) + '%' : '—';
  const kCls = okA.status === 'BEAT_HURDLE' ? 'good' : okA.status === 'OVER_HURDLE' ? 'bad' : okA.status === 'AT_HURDLE' ? 'warn' : '';
  const winRows = (okA.by_window_et || []).map(w => `<tr><td>${esc(w.window)}</td><td class="num">${w.filled}/${w.attempts}</td><td class="num">${w.fill_rate!=null?Math.round(w.fill_rate*100)+'%':'—'}</td><td class="num ${w.median_k!=null?(w.median_k<=0.35?'good':'bad'):''}">${w.median_k!=null?Number(w.median_k).toFixed(2):'—'}</td></tr>`).join('');
  const winTbl = winRows ? `<div class="scroll" style="margin-top:8px"><table><thead><tr><th>Time of day (ET)</th><th class="num">Filled / tried</th><th class="num">Filled</th><th class="num">Typical k</th></tr></thead><tbody>${winRows}</tbody></table></div>` : '';
  const crFr = cm.maker_fill_rate != null ? Math.round(cm.maker_fill_rate * 100) + '%' : '—';
  box.innerHTML = `<div class="ec-banner ${sev}">
      <div class="ec-banner-head"><span>${esc(h4.headline || '')}</span><span class="pill ${h4.severity==='danger'?'bad':h4.severity==='warn'?'warn':h4.severity==='optimal'?'good':'info'}">${esc(h4.spread_hint || '')}</span></div>
      <div>${esc(h4.detail || '')}</div>
    </div>
    <div class="pf-kpis">
      <div class="pf-kpi"><span title="0 is a fill at the middle price, 1 is a fill at the market price">Price given up, typical fill (k)</span><b class="${kCls}">${medK}</b><small>Average ${meanK}. Aim for ${Number(okA.hurdle_k || 0.35).toFixed(2)} or less</small></div>
      <div class="pf-kpi"><span>Option limit orders filled</span><b>${fr}</b><small>${okA.n_filled || 0} of ${okA.n_attempts || 0} tries</small></div>
      <div class="pf-kpi"><span>Fills at k ${Number(okA.hurdle_k || 0.35).toFixed(2)} or better</span><b class="${kCls}">${inH}</b><small>${esc(okA.status || 'COLLECTING')}</small></div>
      <div class="pf-kpi"><span>Resting crypto orders filled</span><b>${crFr}</b><small>${cm.maker_orders_filled || 0} filled · ${cm.maker_orders_missed || 0} missed · saved $${Number(cm.estimated_fee_saved_usd || 0).toFixed(2)}</small></div>
    </div>
    <p class="muted" style="font-size:12px;margin:4px 0">${esc(okA.coaching_note || '')}</p>
    ${winTbl}`;
  renderO1SprintTargets(ec.o1_sprint);
}

function o1SprintBarHtml(sp) {
  if (!sp) return '';
  const n = Number(sp.filled || 0), tgt = Number(sp.target || 20) || 20;
  const left = sp.remaining != null ? Number(sp.remaining) : Math.max(0, tgt - n);
  const pct = Math.max(0, Math.min(100, Math.round(100 * n / tgt)));
  const pend = Number(sp.pending_markouts || 0);
  return `<div class="o1-sprint">
    <div class="o1-sprint-head"><b>O1 20-Fill Sprint</b><span class="mono">${n} / ${tgt} fills</span>
      <span class="muted">${left} to go · ${Number(sp.attempts || 0)} attempts</span>
      <span class="o1-sprint-actions">
        <button type="button" class="btn" onclick="openMarkoutModal()"><span class="pill ${pend ? 'warn' : 'good'}">${pend} pending markout${pend === 1 ? '' : 's'}</span></button>
        <button type="button" class="btn" onclick="openQuickFillLog()">Log a fill</button>
      </span></div>
    <div class="o1-bar" role="progressbar" aria-valuemin="0" aria-valuemax="${tgt}" aria-valuenow="${n}"><span style="width:${pct}%"></span></div>
    <div class="muted" style="font-size:11px">${esc(sp.note || '')}</div>
  </div>`;
}

function renderO1SprintTargets(sp) {
  if (!sp) return;
  for (const id of ['b-o1-sprint', 'tm-o1-sprint']) {
    const el = document.getElementById(id);
    if (el) el.innerHTML = o1SprintBarHtml(sp);
  }
}

function renderMarkoutList(data) {
  const box = document.getElementById('markout-list');
  if (!box) return;
  const rows = data && Array.isArray(data.pending) ? data.pending : [];
  if (!rows.length) {
    box.innerHTML = '<p class="muted">No filled orders are waiting for a markout.</p>';
    return;
  }
  box.innerHTML = rows.map(p => {
    const id = Number(p.fill_id);
    const mins = Number(p.age_minutes);
    const age = isFinite(mins) ? (mins >= 120 ? (mins / 60).toFixed(1) + 'h' : Math.round(mins) + 'm') : '—';
    const live = p.has_legs
      ? `<button type="button" class="btn" onclick="saveMarkout(${id}, true)">Fetch live mid</button>`
      : `<span class="muted" title="Log fills with legs (opt desk log-fill --legs) to fetch a live mid">no legs: type the mid</span>`;
    return `<div class="markout-row"><b class="mono">#${id}</b><span>${esc(p.ticker || '')}</span><span>${esc(p.structure || '')}</span>` +
      `<span class="pill info">${esc(p.side || '')}</span><span class="muted mono">${esc(age)} ago</span>` +
      `<input id="mo-mid-${id}" class="inp" style="width:84px" placeholder="combo mid" inputmode="decimal" aria-label="Combo mid for fill ${id}"/>` +
      `${live}<button type="button" class="btn good-btn" onclick="saveMarkout(${id}, false)">Save markout</button></div>`;
  }).join('');
}

async function openMarkoutModal() {
  const modal = document.getElementById('markout-modal');
  if (modal) modal.classList.add('open');
  const box = document.getElementById('markout-list');
  if (box) box.innerHTML = '<p class="muted">Loading fills waiting for a markout…</p>';
  try {
    const d = await apiFetch('/desk/api/pending-markouts');
    renderMarkoutList(d);
    renderO1SprintTargets(d.o1_sprint);
  } catch (err) {
    if (box) box.innerHTML = `<p class="muted">Pending markouts unavailable (${esc(whyText(err))}).</p>`;
  }
}

function hideMarkoutModal() {
  const modal = document.getElementById('markout-modal');
  if (modal) modal.classList.remove('open');
}

async function saveMarkout(id, live) {
  const body = { fill_id: id };
  if (live) {
    body.live = true;
  } else {
    const inp = document.getElementById('mo-mid-' + id);
    const v = parseFloat(inp ? String(inp.value || '').trim() : '');
    if (!isFinite(v) || v < 0) { setToast('Type the combo mid first, or fetch a live one', 'warn'); return; }
    body.mark_after_mid = v;
  }
  try {
    const d = await apiFetch('/desk/api/fill-markout', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body),
    });
    setToast(`Markout saved for #${id} (${d.source}, ${Math.round(Number(d.mark_after_minutes || 0))}m after the fill)`, 'good');
    renderO1SprintTargets(d.o1_sprint);
    renderMarkoutList(await apiFetch('/desk/api/pending-markouts'));
  } catch (err) {
    setToast('Markout not saved: ' + (err?.message || err), 'bad');
  }
}

function openQuickFillLog() {
  hideMarkoutModal();
  // A quick-logged fill is its own order: drop the last staged ticket so its Chart Read and thesis are not attached.
  LAST_STAGED_OBJ = null;
  const title = document.getElementById('tm-title');
  if (title) title.textContent = 'Log a real fill';
  for (const id of ['tm-gates', 'tm-sizing', 'tm-ladder', 'tm-o1-status']) {
    const el = document.getElementById(id);
    if (el) { el.innerHTML = ''; el.textContent = ''; }
  }
  for (const id of ['tm-book-impact', 'tm-h4-banner', 'tm-cooldown-banner', 'tm-log-paper-btn']) {
    const el = document.getElementById(id);
    if (el) el.style.display = 'none';
  }
  const crBadge = document.getElementById('tm-cr-badge');
  if (crBadge) crBadge.innerHTML = '<span class="muted">No cached Chart Read</span>';
  for (const id of ['lf-tk', 'lf-bid', 'lf-ask', 'lf-lim', 'lf-fill', 'lf-wait', 'lf-notes', 'tm-thesis', 'tm-setup']) {
    const el = document.getElementById(id);
    if (el) el.value = '';
  }
  const filledCb = document.getElementById('lf-filled');
  if (filledCb) filledCb.checked = true;
  const st = document.getElementById('lf-struct');
  if (st) st.value = 'O1 ';
  const sd = document.getElementById('lf-side');
  if (sd) sd.value = 'SELL';            // an O1 entry sells the spread; pick BUY when logging an exit
  if (typeof updateLiveFillK === 'function') updateLiveFillK();
  const modal = document.getElementById('ticket-modal');
  if (modal) modal.classList.add('open');
  const tk = document.getElementById('lf-tk');
  if (tk) tk.focus();
}

function coreRowHtml(tk, sh) {
  return `<tr class="core-row"><td><input class="inp core-tk" value="${esc(tk)}" maxlength="10" placeholder="VTI" aria-label="Ticker"/></td>` +
    `<td class="num"><input class="inp core-sh" value="${esc(String(sh))}" inputmode="decimal" placeholder="0" aria-label="Shares"/></td>` +
    `<td><button type="button" class="btn" onclick="this.closest('tr').remove()" aria-label="Remove row">✕</button></td></tr>`;
}

function coreHoldingsEditorHtml(h) {
  const rows = Object.entries(h || {}).sort((a, b) => a[0].localeCompare(b[0]));
  return `<div class="core-hold">
    <div class="core-hold-head"><b>Core Holdings</b><span class="muted">60-second sync · powers the SPY-beta Δ$ in Unified Portfolio</span></div>
    ${rows.length ? '' : '<p class="muted" style="margin:4px 0">No Core holdings saved yet. Add each ETF and its share count.</p>'}
    <table class="core-tbl"><thead><tr><th>Ticker</th><th class="num">Shares</th><th></th></tr></thead>
      <tbody id="core-rows">${rows.map(([tk, sh]) => coreRowHtml(tk, sh)).join('')}</tbody></table>
    <div class="form-row" style="margin-top:6px">
      <button type="button" class="btn" onclick="addCoreRow()">+ Add row</button>
      <button type="button" class="btn go" onclick="saveCoreHoldings()">Save core holdings</button>
    </div>
  </div>`;
}

function addCoreRow() {
  const body = document.getElementById('core-rows');
  if (body) body.insertAdjacentHTML('beforeend', coreRowHtml('', ''));
}

async function saveCoreHoldings() {
  const holdings = [];
  document.querySelectorAll('#core-rows tr.core-row').forEach(tr => {
    const tk = String((tr.querySelector('.core-tk') || {}).value || '').trim();
    const sh = String((tr.querySelector('.core-sh') || {}).value || '').trim();
    if (tk) holdings.push({ ticker: tk, shares: sh === '' ? 0 : sh });
  });
  try {
    const d = await apiFetch('/desk/api/core-holdings', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({ holdings }),
    });
    if (STATE.profile) STATE.profile.core_holdings = d.core_holdings;
    const el = document.getElementById('b-core-holdings');
    if (el) el.innerHTML = coreHoldingsEditorHtml(d.core_holdings || {});
    setToast(`Saved ${d.count} Core holding(s)`, 'good');
    if (typeof loadUnifiedPortfolio === 'function') loadUnifiedPortfolio();
  } catch (err) {
    setToast('Core holdings not saved: ' + (err?.message || err), 'bad');
  }
}

async function loadExecutionCoach() {
  try {
    const ec = await apiFetch('/desk/api/execution-coach');
    renderDeskExecutionCoach(ec);
  } catch (err) {
    const box = document.getElementById('b-exec-coach');
    if (box) box.innerHTML = `<p class="muted">Execution coach unavailable (${esc(whyText(err))}).</p>`;
  }
}

let UNIFIED_PORTFOLIO = null;
function scrollToUnifiedPortfolio() {
  setTimeout(() => {
    const el = document.getElementById('b-unified-card');
    if (el) el.scrollIntoView({ behavior: 'smooth', block: 'center' });
  }, 40);
}
function renderDeskUnifiedPortfolio(u) {
  UNIFIED_PORTFOLIO = u;
  const hBadge = document.getElementById('h-xheat');
  if (hBadge && typeof paintUnifiedHeatBadge === 'function') paintUnifiedHeatBadge(hBadge, u);
  const meta = document.getElementById('b-unified-meta');
  if (meta && u && u.asof) {
    meta.textContent = `${u.total_positions || 0} open across desks · as of ${u.asof}`;
  }
  const box = document.getElementById('b-unified');
  if (box && typeof renderUnifiedPortfolioHtml === 'function') {
    box.innerHTML = renderUnifiedPortfolioHtml(u);
  }
}
async function loadUnifiedPortfolio() {
  try {
    const u = await apiFetch('/desk/api/unified-portfolio');
    renderDeskUnifiedPortfolio(u);
  } catch (err) {
    const box = document.getElementById('b-unified');
    if (box) box.innerHTML = `<p class="muted">Unified cross-desk portfolio unavailable (${esc(whyText(err))}).</p>`;
  }
}

// ── Options Path Forensics Renderer (Tab 4 Book) ──
/* Share of the best open profit that was kept. A loss after a tiny gain divides to numbers like -1988%. */
function edgeEff(v) {
  return v == null ? '—' : Number(v) < -1 ? 'below -100%' : Math.round(Number(v) * 100) + '%';
}
function _fmtSignedUsd(v) {
  if (v == null || !isFinite(Number(v))) return '—';
  const n = Number(v);
  return (n >= 0 ? '+$' : '-$') + Math.abs(Math.round(n)).toLocaleString();
}
function renderOptionsGreeksSvg(sum) {
  if (!sum || !(sum.greeks_count > 0)) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">Step-by-step Δ / Θ / Vega P&amp;L split requires at least 2 archived quote days per closed trade.</p>';
  }
  const items = [
    { label: 'Delta', val: Number(sum.total_delta_usd || 0) },
    { label: 'Gamma', val: Number(sum.total_gamma_usd || 0) },
    { label: 'Theta', val: Number(sum.total_theta_usd || 0) },
    { label: 'Vega', val: Number(sum.total_vega_usd || 0) },
    { label: 'Resid', val: Number(sum.total_residual_usd || 0) },
  ];
  const maxAbs = Math.max(10, ...items.map(x => Math.abs(x.val)));
  const W = 360, rowH = 28, H = items.length * rowH + 16, xMid = 195, halfW = 100;
  let g = `<line x1="${xMid}" x2="${xMid}" y1="6" y2="${H - 8}" stroke="var(--line-strong)"/>`;
  items.forEach((it, idx) => {
    const cy = 18 + idx * rowH;
    const bw = Math.max(2, (Math.abs(it.val) / maxAbs) * halfW);
    const bx = it.val >= 0 ? xMid : xMid - bw;
    const col = it.label === 'Resid' ? 'var(--muted)' : (it.val >= 0 ? 'var(--good)' : 'var(--bad)');
    g += `<text x="6" y="${cy + 3.5}" style="fill:var(--ink);font-weight:600">${it.label}</text>`;
    g += `<rect x="${bx.toFixed(1)}" y="${cy - 7}" width="${bw.toFixed(1)}" height="14" rx="2" fill="${col}" fill-opacity=".85"/>`;
    g += `<text x="${W - 4}" y="${cy + 3.5}" text-anchor="end" style="fill:${col};font-weight:700">${_fmtSignedUsd(it.val)}</text>`;
  });
  return `<svg class="pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Approximate Greek P&amp;L attribution">${g}</svg>
    <p class="muted" style="font-size:11px;margin:4px 0 0">Approximate Taylor decomposition across ${sum.greeks_count} reconstructed closed trade(s); Residual = higher-order / spread / unobserved gaps.</p>`;
}
function renderOptionsMaeMfeSvg(trades) {
  const pts = (trades || []).filter(t => t.path_available && t.mae_usd != null && t.mfe_usd != null);
  if (!pts.length) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">MAE vs MFE plot starts once closed paper options overlap archived chain snapshots.</p>';
  }
  const maxMae = Math.max(50, ...pts.map(t => Math.abs(Number(t.mae_usd)))) * 1.1;
  const maxMfe = Math.max(50, ...pts.map(t => Math.max(0, Number(t.mfe_usd)))) * 1.1;
  const W = 360, H = 170, m = { l: 48, r: 16, t: 12, b: 26 };
  const X = v => m.l + (Math.max(0, v) / maxMae) * (W - m.l - m.r);
  const Y = v => H - m.b - (Math.max(0, v) / maxMfe) * (H - m.t - m.b);
  let g = '';
  for (let i = 0; i <= 3; i++) {
    const yv = maxMfe * i / 3, xv = maxMae * i / 3;
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(yv).toFixed(1)}" y2="${Y(yv).toFixed(1)}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<text x="${m.l - 6}" y="${(Y(yv) + 3.5).toFixed(1)}" text-anchor="end">+$${Math.round(yv)}</text>`;
    g += `<text x="${X(xv).toFixed(1)}" y="${H - 8}" text-anchor="middle">-$${Math.round(xv)}</text>`;
  }
  const diag = Math.min(maxMae, maxMfe);
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(diag).toFixed(1)}" y2="${Y(diag).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="4 3" stroke-opacity=".5"/>`;
  pts.forEach(t => {
    const ax = Math.abs(Number(t.mae_usd)), ay = Math.max(0, Number(t.mfe_usd));
    const col = Number(t.realized_pnl_usd || 0) >= 0 ? 'var(--good)' : 'var(--bad)';
    const title = `#${t.entry_id} ${t.ticker} ${t.strategy_name}: Realized ${_fmtSignedUsd(t.realized_pnl_usd)} · MAE ${_fmtSignedUsd(t.mae_usd)} · MFE ${_fmtSignedUsd(t.mfe_usd)}`;
    g += `<circle cx="${X(ax).toFixed(1)}" cy="${Y(ay).toFixed(1)}" r="4.5" fill="${col}" fill-opacity=".85" stroke="var(--surface)" stroke-width="1.3"><title>${esc(title)}</title></circle>`;
  });
  return `<svg class="pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Options MAE vs MFE scatter">${g}</svg>
    <p class="muted" style="font-size:11px;margin:4px 0 0">|MAE| drawdown ($) vs MFE peak ($) across ${pts.length} reconstructed trade(s).</p>`;
}
function renderOptionsForensicsHtml(of) {
  if (!of || !(of.total_closed > 0)) {
    return '<p class="muted">No closed paper option trades in <code>paper_trades.db</code> yet. Close an open paper option to see MAE/MFE, 50%-TP/21-DTE counterfactual, and Δ/Θ/Vega attribution.</p>';
  }
  const sum = of.summary || {};
  const trades = Array.isArray(of.trades) ? of.trades : [];
  const cfTr = sum.cf_triggers || {};
  const rng = Array.isArray(of.chain_archive_range) ? `${of.chain_archive_range[0]} .. ${of.chain_archive_range[1]}` : 'none';
  const covNote = of.missing_quotes_count > 0
    ? `<p class="muted" style="font-size:11.5px;margin:0 0 10px"><b>Quote coverage:</b> ${of.reconstructed_count} of ${of.total_closed} closed trades overlap archived chains (${esc(rng)}). Missing dates are never fabricated or interpolated.</p>`
    : '';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Closed Options</span><b>${of.total_closed}</b><small>${of.reconstructed_count || 0} with archived paths</small></div>
    <div class="pf-kpi"><span>Realized P&amp;L</span><b class="${Number(sum.realized_pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(sum.realized_pnl_usd)}</b><small>ledger closed total</small></div>
    <div class="pf-kpi"><span>Median MFE / MAE</span><b><span class="good">${_fmtSignedUsd(sum.median_mfe_usd)}</span> / <span class="bad">${_fmtSignedUsd(sum.median_mae_usd)}</span></b><small>giveback ${sum.giveback_total_usd!=null?'$'+Math.round(sum.giveback_total_usd).toLocaleString():'—'}</small></div>
    <div class="pf-kpi"><span>Share of the best point kept</span><b>${edgeEff(sum.median_edge_efficiency)}</b><small>realized / peak MFE</small></div>
    <div class="pf-kpi"><span>50%TP / 21DTE CF Δ</span><b class="${Number(sum.cf_delta_total_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(sum.cf_delta_total_usd)}</b><small>${sum.cf_count||0} trades (${cfTr['50% TP']||0} TP · ${cfTr['21 DTE']||0} 21d)</small></div>
    <div class="pf-kpi"><span>Price, time, volatility</span><b>${sum.greeks_count>0?`${_fmtSignedUsd(sum.total_delta_usd)} / ${_fmtSignedUsd(sum.total_theta_usd)} / ${_fmtSignedUsd(sum.total_vega_usd)}`:'—'}</b><small>${sum.greeks_count||0} attributed trades</small></div>
  </div>`;
  const charts = `<div class="pf-charts">
    <div class="pf-chart-box"><h3><span>Where the money came from: price, time, volatility</span><span class="muted" style="font-size:11px">USD</span></h3>${renderOptionsGreeksSvg(sum)}</div>
    <div class="pf-chart-box"><h3><span>Worst and best point of each closed trade</span><span class="muted" style="font-size:11px">drawdown vs peak</span></h3>${renderOptionsMaeMfeSvg(trades)}</div>
  </div>`;
  const rowsHtml = trades.slice(0, 40).map(t => {
    const cf = t.counterfactual || {};
    const gk = t.greeks_pnl || {};
    const cfTxt = cf.available
      ? `<span class="pill ${Number(cf.delta_vs_actual_usd||0)>0?'warn':'good'}">${esc(cf.trigger || '')}</span> <span class="${Number(cf.delta_vs_actual_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(cf.delta_vs_actual_usd)}</span>`
      : '<span class="muted">—</span>';
    const gkTxt = gk.available
      ? `<span class="mono" style="font-size:11px">Δ${_fmtSignedUsd(gk.delta_usd)} · Θ${_fmtSignedUsd(gk.theta_usd)} · V${_fmtSignedUsd(gk.vega_usd)}</span>`
      : '<span class="muted">—</span>';
    const pathVals = Array.isArray(t.path_points) ? t.path_points.map(p => Number(p.pnl_usd)) : [];
    const spark = pathVals.length >= 2 && typeof sparkSvg === 'function' ? sparkSvg(pathVals, { w: 72, h: 20 }) : '';
    const metaBits = [];
    if (t.setup_tag) metaBits.push(`<span class="pf-tag setup">${esc(t.setup_tag)}</span>`);
    if (t.chart_read_stance) metaBits.push(`<span class="pf-tag stance">${esc(t.chart_read_stance)}</span>`);
    if (t.thesis_note) metaBits.push(`<span class="pf-note">${esc(t.thesis_note)}</span>`);
    const pathCell = t.path_available
      ? `${spark} <span class="muted" style="font-size:10.5px">${t.quote_days}d</span>${metaBits.length ? ' ' + metaBits.join(' ') : ''}`
      : `<span class="muted" style="font-size:11px">${esc(t.note || 'No archived quotes')}</span>${metaBits.length ? ' ' + metaBits.join(' ') : ''}`;
    return `<tr>
      <td>#${t.entry_id}</td>
      <td><b>${esc(t.ticker)}</b> ${esc(t.strategy_name)}<br/><span class="muted" style="font-size:10.5px">${esc(t.strikes_label)}</span></td>
      <td>${esc(t.entry_date)} → ${esc(t.exit_date)}<br/><span class="muted" style="font-size:10.5px">exp ${esc(t.expiration)}</span></td>
      <td class="num ${Number(t.realized_pnl_usd||0)>=0?'good':'bad'}"><b>${_fmtSignedUsd(t.realized_pnl_usd)}</b></td>
      <td class="num">${t.path_available ? `<span class="bad">${_fmtSignedUsd(t.mae_usd)}</span> / <span class="good">${_fmtSignedUsd(t.mfe_usd)}</span>` : '<span class="muted">—</span>'}</td>
      <td class="num">${edgeEff(t.edge_efficiency)}</td>
      <td>${cfTxt}</td>
      <td>${gkTxt}</td>
      <td>${pathCell}</td>
    </tr>`;
  }).join('');
  return `${covNote}${kpis}${charts}
    <div class="scroll"><table id="b-opt-forensics-tbl"><thead><tr><th>ID</th><th>Trade</th><th>Window</th><th class="num">Realized</th><th class="num">MAE / MFE</th><th class="num">Eff</th><th>50%TP / 21DTE CF</th><th>Δ / Θ / Vega</th><th>Path and idea</th></tr></thead><tbody>${rowsHtml}</tbody></table></div>`;
}

// ── Unified Trade Staging Modal & Real Fill Logger ──
async function openStageTicket(payload, focusFill = false) {
  setToast(`Preparing the order for ${payload.ticker || ''}…`);
  try {
    const resp = await fetch('/desk/api/stage-ticket', {
      method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(payload),
    });
    const d = await resp.json();
    if (!d.ok || !d.ticket) { setToast('Could not prepare the order: ' + whyText(d.error)); return; }
    const tk = d.ticket;
    LAST_STAGED_OBJ = { ticket: tk, request: payload };
    document.getElementById('tm-title').textContent = `Stage Ticket // ${tk.ticker} ${tk.strategy} (${tk.tfsa_legal ? 'TFSA OK' : 'TAXABLE ONLY'})`;
    renderTicketH4Banner(tk);
    renderTicketCooldownBanner(tk);
    document.getElementById('tm-gates').innerHTML = (tk.gates || []).map(g => {
      const cls = g.level === 'GREEN' ? 'good' : (g.level === 'RED' ? 'bad' : 'warn');
      return `<div class="gate-row"><span class="pill ${cls}">${esc(g.code)}</span><span>${esc(g.msg)}</span></div>`;
    }).join('');
    const sz = tk.sizing || {};
    document.getElementById('tm-sizing').innerHTML =
      `<b>Auto-Size (${esc(tk.heat_status || 'OK')}):</b> <span class="${sz.fits_cap?'good':'bad'}">${esc(sz.note || '')}</span>` +
      (tk.market_vs_model != null ? ` · <span class="${tk.market_vs_model < 1.15 ? 'warn' : 'good'}">IV/GARCH ${Number(tk.market_vs_model).toFixed(2)}x</span>` : '');
    const tl = tk.thesis_lock || {};
    const thEl = document.getElementById('tm-thesis');
    if (thEl) thEl.value = tl.thesis_note || '';
    const suEl = document.getElementById('tm-setup');
    if (suEl) suEl.value = tl.setup_tag || '';
    const crBadge = document.getElementById('tm-cr-badge');
    if (crBadge) {
      if (tl.chart_read_stance) {
        const tCls = String(tl.chart_read_tone || 'info').replace(/[^a-z]/g, '') || 'info';
        const ivP = tl.chart_read_interval ? `${esc(tl.chart_read_interval)} · ` : '';
        crBadge.innerHTML = `<span class="cr-stance tone-${tCls}" title="Auto-attached Chart Read stance">${ivP}${esc(tl.chart_read_stance)}</span>`;
      } else {
        crBadge.innerHTML = '<span class="muted">No cached Chart Read</span>';
      }
    }
    const logBtn = document.getElementById('tm-log-paper-btn');
    if (logBtn) {
      const canOptLog = tk.asset_type === 'option' && tk.strike != null && tk.expiration;
      const canStockLog = tk.asset_type === 'stock' && (Number(tk.spot || tk.mid || 0) > 0);
      logBtn.style.display = (canOptLog || canStockLog) ? '' : 'none';
      logBtn.textContent = tk.asset_type === 'stock' ? '+ Log Stock Pick' : '+ Paper Log Option';
    }
    const bi = tk.book_impact || null;
    const biEl = document.getElementById('tm-book-impact');
    if (biEl) {
      if (bi && bi.available) {
        const dUsd = Number(bi.marginal_bad_week_usd || 0);
        const dCls = bi.hedging ? 'good' : (dUsd > 0 ? 'warn' : '');
        const strPart = bi.after_stress_usd != null ? ` · Stressed -$${Number(bi.before_stress_usd||0).toFixed(0)} → -$${Number(bi.after_stress_usd).toFixed(0)}` : '';
        const crTag = (bi.cross_asset_crypto || []).length ? ` [Equity+${bi.cross_asset_crypto.join('/')}]` : '';
        biEl.style.display = 'block';
        biEl.innerHTML = `<b>Whole-Book 1-in-20 Bad Week${esc(crTag)} <span class="pill info">DESCRIPTIVE</span>:</b> ` +
          `-$${Number(bi.before_bad_week_usd||0).toFixed(0)} (${(Number(bi.before_bad_week_pct||0)*100).toFixed(1)}%) → ` +
          `<b>-$${Number(bi.after_bad_week_usd||0).toFixed(0)} (${(Number(bi.after_bad_week_pct||0)*100).toFixed(1)}%)</b> ` +
          `<span class="${dCls}">(${usd(dUsd, 0, true)} marginal)</span>${esc(strPart)}`;
      } else {
        biEl.style.display = 'none';
      }
    }
    const lad = tk.ladder || {};
    LAST_STAGED_TICKET = `${tk.broker_ticket}\\n${lad.step1_label || ''}\\n${lad.step2_label || ''}\\n${lad.abort_label || ''}`;
    document.getElementById('tm-ladder').textContent = LAST_STAGED_TICKET;
    renderModalO1Readout(tk.o1_verdict, tk.o1_fill_meter);
    const tmSprint = document.getElementById('tm-o1-sprint');
    if (tmSprint) tmSprint.innerHTML = o1SprintBarHtml(tk.execution_coach && tk.execution_coach.o1_sprint);
    const stEl = document.getElementById('tm-o1-status');
    if (stEl) stEl.textContent = '';

    // Pre-fill Real Fill Logger inputs cleanly
    document.getElementById('lf-broker').value = tk.tfsa_legal ? 'wealthsimple' : 'ibkr';
    document.getElementById('lf-tk').value = tk.ticker || '';
    document.getElementById('lf-struct').value = tk.default_fill_structure || tk.strategy || '';
    document.getElementById('lf-side').value = tk.side || 'BUY';
    document.getElementById('lf-bid').value = tk.bid != null ? Number(tk.bid).toFixed(2) : '';
    document.getElementById('lf-ask').value = tk.ask != null ? Number(tk.ask).toFixed(2) : '';
    document.getElementById('lf-lim').value = lad.p_mid != null ? Number(lad.p_mid).toFixed(2) : '';
    document.getElementById('lf-fill').value = '';
    document.getElementById('lf-wait').value = '';
    document.getElementById('lf-notes').value = '';
    document.getElementById('lf-filled').checked = true;
    updateLiveFillK();
    document.getElementById('ticket-modal').classList.add('open');
    if (focusFill) document.getElementById('lf-fill').focus();
    setToast(`Order for ${tk.ticker} is ready to copy`);
  } catch (err) {
    setToast('Could not prepare the order: ' + whyText(err));
  }
}

function currentStagedThesisMeta() {
  const tl = (LAST_STAGED_OBJ && LAST_STAGED_OBJ.ticket && LAST_STAGED_OBJ.ticket.thesis_lock) || {};
  return {
    thesis_note: (document.getElementById('tm-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('tm-setup')?.value || '').trim(),
    chart_read_stance: tl.chart_read_stance || '',
    chart_read_interval: tl.chart_read_interval || '',
  };
}

async function logStagedWithThesis() {
  if (!LAST_STAGED_OBJ || !LAST_STAGED_OBJ.ticket) return;
  const tk = LAST_STAGED_OBJ.ticket;
  const meta = currentStagedThesisMeta();
  if (tk.asset_type === 'stock') {
    const px = Number(tk.spot || tk.mid || 0);
    const sh = Math.max(0.01, Number((tk.sizing || {}).qty || 1));
    const stopPx = (tk.sizing || {}).stop_price ?? null;
    const pb = String(tk.strategy || '').toLowerCase().includes('pullback') ? 'equity_pullback' : 'discretionary';
    const resp = await fetch('/desk/api/log-pick', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ ticker: tk.ticker, price: px, shares: sh, stop_price: stopPx, playbook_id: pb, ...meta }),
    });
    const d = await resp.json();
    setToast(d.ok ? `Trade #${d.pick_id} logged: ${tk.ticker}` : ('Not logged. ' + whyText(d.error)), d.ok ? 'good' : 'bad');
    if (d.ok) { hideTicketModal(); await loadAll(false); }
  } else {
    if (!(Number(tk.mid) > 0)) { setToast('No price is stored for this trade, so it cannot be logged. Get a live quote first.', 'warn'); return; }
    if (tk.strike == null || !tk.expiration) { setToast('This order has no strike or date, so it cannot be logged', 'warn'); return; }
    const qty = Math.max(1, Number((tk.sizing || {}).qty || 1));
    const resp = await fetch('/desk/api/options/paper-log', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({
        ticker: tk.ticker, strategy_name: tk.strategy, expiration: tk.expiration,
        strike: tk.strike, long_strike: tk.long_strike ?? null, opt_type: tk.opt_type || 'put',
        entry_price: tk.mid, quantity: qty, max_loss_usd: (tk.sizing || {}).risk_per_contract_usd ?? null,
        entry_iv: tk.entry_iv ?? null, entry_delta: tk.entry_delta ?? null, ...meta,
        stored_quote: !!(LAST_STAGED_OBJ?.request || {}).stored_quote, quote_spot: tk.spot ?? null, quote_day: (LAST_STAGED_OBJ?.request || {}).quote_day ?? null,
      }),
    });
    const d = await resp.json();
    setToast(d.ok ? `Paper trade logged: ${tk.ticker} ${tk.strategy}` : ('Not logged. ' + whyText(d.error)), d.ok ? 'good' : 'bad');
    if (d.ok) { hideTicketModal(); await loadAll(false); }
  }
}

function hideTicketModal() { document.getElementById('ticket-modal').classList.remove('open'); }
function copyStagedTicket() {
  if (!LAST_STAGED_TICKET) return;
  navigator.clipboard?.writeText(LAST_STAGED_TICKET).then(() => setToast('Order copied', 'good')).catch(() => setToast('The browser blocked the copy. Select the text and press Ctrl+C.', 'warn'));
}
function updateLiveFillK() {
  const side = document.getElementById('lf-side').value;
  const bid = parseFloat(document.getElementById('lf-bid').value);
  const ask = parseFloat(document.getElementById('lf-ask').value);
  const lim = parseFloat(document.getElementById('lf-lim').value);
  const fp = parseFloat(document.getElementById('lf-fill').value);
  const eff = !isNaN(fp) ? fp : lim;
  const badge = document.getElementById('lf-k-badge');
  if (!badge) return;
  if (isNaN(bid) || isNaN(ask) || isNaN(eff) || ask <= bid) {
    badge.textContent = 'k = —'; badge.className = 'pill info'; return;
  }
  const mid = (bid + ask) / 2.0, half = (ask - bid) / 2.0;
  const k = side === 'SELL' ? (mid - eff) / half : (eff - mid) / half;
  badge.textContent = `k = ${k.toFixed(2)} (${k <= 0.35 ? 'PASS <=0.35' : 'OVER 0.35'})`;
  badge.className = 'pill ' + (k <= 0.35 ? 'good' : 'bad');
}
function renderModalO1Readout(o1, fallbackLine) {
  const el = document.getElementById('tm-o1');
  if (!el) return;
  if (o1 && typeof o1 === 'object' && o1.needed != null) {
    const att = Number(o1.attempts || 0), fil = Number(o1.filled || 0), need = Number(o1.needed || 20);
    const rate = o1.fill_rate != null ? `${Math.round(Number(o1.fill_rate) * 100)}%` : '—';
    const medK = o1.median_k != null ? Number(o1.median_k).toFixed(2) : '—';
    const tgt = o1.target_k != null ? Number(o1.target_k).toFixed(2) : '0.35';
    el.textContent = `O1 Fills: ${att} att · ${fil}/${need} filled (${rate}) · med k ${medK} vs ${tgt} · ${o1.verdict || 'COLLECTING'}`;
  } else {
    el.textContent = fallbackLine || '';
  }
}

async function quickLogFill(filled) {
  document.getElementById('lf-filled').checked = !!filled;
  const lim = parseFloat(document.getElementById('lf-lim').value);
  if (filled && !document.getElementById('lf-fill').value && !isNaN(lim)) {
    document.getElementById('lf-fill').value = lim.toFixed(2);
  }
  if (!filled) document.getElementById('lf-fill').value = '';
  const body = {
    broker: document.getElementById('lf-broker').value,
    ticker: document.getElementById('lf-tk').value.trim().toUpperCase(),
    structure: document.getElementById('lf-struct').value.trim(),
    side: document.getElementById('lf-side').value,
    bid: parseFloat(document.getElementById('lf-bid').value),
    ask: parseFloat(document.getElementById('lf-ask').value),
    limit_posted: lim,
    fill_price: filled ? (document.getElementById('lf-fill').value !== '' ? parseFloat(document.getElementById('lf-fill').value) : lim) : null,
    wait_seconds: document.getElementById('lf-wait').value !== '' ? parseInt(document.getElementById('lf-wait').value, 10) : null,
    filled: !!filled,
    notes: document.getElementById('lf-notes').value.trim() || (filled ? '1-click filled' : '1-click aborted'),
    ...currentStagedThesisMeta(),
  };
  if (!body.ticker || isNaN(body.bid) || isNaN(body.ask) || isNaN(body.limit_posted)) {
    setToast('Type the ticker, bid, ask and limit price', 'warn'); return;
  }
  const resp = await fetch('/desk/api/log-fill', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
  });
  const d = await resp.json();
  if (d.ok) {
    renderModalO1Readout(d.o1_verdict, d.o1_progress_line);
    const stEl = document.getElementById('tm-o1-status');
    if (stEl) stEl.textContent = `Logged #${d.fill_id} (${filled ? 'FILLED' : 'ABORTED'}, k=${Number(d.realized_k||0).toFixed(2)})`;
    setToast(`Fill #${d.fill_id} saved (${filled ? 'FILLED' : 'ABORTED'}, k=${Number(d.realized_k||0).toFixed(2)})`, filled ? 'good' : 'warn');
    await loadAll(false);
  } else setToast('Could not log the fill: ' + whyText(d.error));
}

async function submitRealFill() {
  const body = {
    broker: document.getElementById('lf-broker').value,
    ticker: document.getElementById('lf-tk').value.trim().toUpperCase(),
    structure: document.getElementById('lf-struct').value.trim(),
    side: document.getElementById('lf-side').value,
    bid: parseFloat(document.getElementById('lf-bid').value),
    ask: parseFloat(document.getElementById('lf-ask').value),
    limit_posted: parseFloat(document.getElementById('lf-lim').value),
    fill_price: document.getElementById('lf-fill').value !== '' ? parseFloat(document.getElementById('lf-fill').value) : null,
    wait_seconds: document.getElementById('lf-wait').value !== '' ? parseInt(document.getElementById('lf-wait').value, 10) : null,
    filled: document.getElementById('lf-filled').checked,
    notes: document.getElementById('lf-notes').value.trim(),
    ...currentStagedThesisMeta(),
  };
  if (!body.ticker || isNaN(body.bid) || isNaN(body.ask) || isNaN(body.limit_posted)) {
    setToast('Type the ticker, bid, ask and limit price', 'warn'); return;
  }
  const resp = await fetch('/desk/api/log-fill', {
    method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(body),
  });
  const d = await resp.json();
  if (d.ok) {
    hideTicketModal();
    setToast(`Fill #${d.fill_id} saved (k=${Number(d.realized_k||0).toFixed(2)}) · ${d.o1_progress_line || ''}`, 'good');
    await loadAll(false);
  } else setToast('Could not log the fill: ' + whyText(d.error));
}

"""
