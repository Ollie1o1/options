"""Options Hub: scanner, chain inspector, GEX / smile / term SVGs, heatmap and the Options Replay Gym.

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_OPTIONS_HUB = """// ── [8] OPTIONS HUB (Scanner + T-Shaped Chain Matrix + Flow & Vol Intel) ──
let OH_SCAN_ROWS = [], OH_SCAN_LIVE = false;
let OH_CHAIN = null;
let OH_CHAIN_READ = null;
let OH_LEGS = [];
let OR_SESSION = null;
let OR_SELECTED_VEH = 'bull_put';
let OR_RESOLUTION = null;
let OR_STATS = null;

function showOptSub(sub) {
  document.getElementById('oh-pane-scan').style.display = sub === 'scan' ? 'block' : 'none';
  document.getElementById('oh-pane-chain').style.display = sub === 'chain' ? 'block' : 'none';
  document.getElementById('oh-pane-intel').style.display = sub === 'intel' ? 'block' : 'none';
  const rpPane = document.getElementById('oh-pane-replay');
  if (rpPane) rpPane.style.display = sub === 'replay' ? 'block' : 'none';
  document.getElementById('oh-btn-scan').classList.toggle('active', sub === 'scan');
  document.getElementById('oh-btn-chain').classList.toggle('active', sub === 'chain');
  document.getElementById('oh-btn-intel').classList.toggle('active', sub === 'intel');
  const rpBtn = document.getElementById('oh-btn-replay');
  if (rpBtn) rpBtn.classList.toggle('active', sub === 'replay');
  if (sub === 'chain' && !OH_CHAIN) loadWebChain(false);
  if (sub === 'intel' && !OH_INTEL_LOADED) loadOptionsIntel();
  if (sub === 'replay' && !OR_STATS) loadOptionsReplayStats();
}

function updateOptReplayK() {
  const k = parseFloat(document.getElementById('or-k')?.value || '0.25');
  const vEl = document.getElementById('or-k-v');
  if (vEl) vEl.textContent = k.toFixed(2);
  const bEl = document.getElementById('or-k-badge');
  if (bEl) {
    bEl.textContent = k <= 0.35 ? 'O1 ≤0.35' : 'OVER 0.35';
    bEl.className = 'pill ' + (k <= 0.35 ? 'good' : 'bad');
  }
}

function renderOptionsReplayStatsHtml(st) {
  if (!st || !(st.total_reps > 0)) {
    return '<p class="muted" style="font-size:12px">No options replay reps logged yet. Resolve your first blind chain to track win rate, RoR, and limit k discipline.</p>';
  }
  const r20 = st.rolling_20 || {}, r50 = st.rolling_50 || {};
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Total Reps</span><b>${st.total_reps}</b><small>${st.trade_reps || 0} trades · ${st.pass_reps || 0} pass</small></div>
    <div class="pf-kpi"><span>Total P&amp;L</span><b class="${Number(st.total_pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(st.total_pnl_usd)}</b><small>Win rate ${st.win_rate!=null?Math.round(st.win_rate*100)+'%':'—'}</small></div>
    <div class="pf-kpi"><span>Mean RoR / k</span><b>${st.mean_ror_pct!=null?(st.mean_ror_pct>=0?'+':'')+Number(st.mean_ror_pct).toFixed(1)+'%':'—'}</b><small>Mean k ${st.mean_k!=null?Number(st.mean_k).toFixed(2):'—'} · O1 pass ${st.o1_k_pass_rate!=null?Math.round(st.o1_k_pass_rate*100)+'%':'—'}</small></div>
    <div class="pf-kpi"><span>Rolling 20 / 50</span><b>${r20.mean_ror_pct!=null?(r20.mean_ror_pct>=0?'+':'')+Number(r20.mean_ror_pct).toFixed(1)+'%':'—'} / ${r50.mean_ror_pct!=null?(r50.mean_ror_pct>=0?'+':'')+Number(r50.mean_ror_pct).toFixed(1)+'%':'—'}</b><small>${r20.n||0}/20 · ${r50.n||0}/50</small></div>
  </div>`;
  const rows = (st.recent_reps || []).slice(0, 15).map(r => `<tr>
    <td>#${r.id}</td><td><b>${esc(r.ticker)}</b> <span class="muted">${esc(r.entry_date)}→${esc(r.followup_date)}</span></td>
    <td>${esc(r.vehicle)}</td><td class="num">${Number(r.limit_k||0).toFixed(2)}</td>
    <td class="num ${Number(r.spot_ret_pct||0)>=0?'good':'bad'}">${Number(r.spot_ret_pct||0)>=0?'+':''}${Number(r.spot_ret_pct||0).toFixed(1)}%</td>
    <td class="num ${Number(r.pnl_usd||0)>=0?'good':'bad'}"><b>${_fmtSignedUsd(r.pnl_usd)}</b></td>
    <td class="num">${r.ror_pct!=null?(r.ror_pct>=0?'+':'')+Number(r.ror_pct).toFixed(1)+'%':'—'}</td>
    <td class="muted">${esc(r.best_vehicle || '—')}</td></tr>`).join('');
  return `<div class="subcard"><h4>Options Replay Gym History</h4>${kpis}
    <div class="scroll"><table><thead><tr><th>#</th><th>Revealed Window</th><th>Vehicle</th><th class="num">k</th><th class="num">Spot Δ</th><th class="num">P&amp;L $</th><th class="num">RoR%</th><th>Best</th></tr></thead><tbody>${rows}</tbody></table></div></div>`;
}

function renderOptionsReplayHtml(sess, selVeh, res) {
  if (!sess) {
    return '<p class="muted">Press <b>New hidden chain</b> to practise on a real past option chain without knowing which one it is.</p>';
  }
  const sf = sess.surface || {};
  const mchips = `<div class="mchips" style="margin-bottom:8px">
    <span class="mchip"><span>Masked</span><b>${esc(sess.alias)}</b></span>
    <span class="mchip"><span>Spot</span><b>$${sf.spot ?? '—'}</b></span>
    <span class="mchip"><span>DTE</span><b>${sf.dte ?? '—'}d</b></span>
    <span class="mchip"><span>ATM IV</span><b>${sf.atm_iv_pct!=null?sf.atm_iv_pct+'%':'—'}</b></span>
    <span class="mchip"><span>IV/RV</span><b>${sf.iv_vs_rv!=null?sf.iv_vs_rv+'x':'—'}</b></span>
    <span class="mchip"><span>25d Skew</span><b>${sf.skew_25d_vp!=null?sf.skew_25d_vp+'vp':'—'}</b></span>
    <span class="mchip ${sf.gex_regime==='PINNING'?'good':sf.gex_regime==='AMPLIFYING'?'bad':''}"><span>GEX</span><b>${sf.net_gex_m!=null?(sf.net_gex_m>=0?'+':'')+sf.net_gex_m+'M':'—'} (${esc(sf.gex_regime||'?')})</b></span>
    <span class="mchip good"><span>Call Wall</span><b>$${sf.call_wall ?? '—'}</b></span>
    <span class="mchip bad"><span>Put Wall</span><b>$${sf.put_wall ?? '—'}</b></span>
  </div>`;
  const surfCol = `<div class="c7">
    ${mchips}
    ${typeof renderGexSvg === 'function' ? renderGexSvg(sf) : ''}
    ${typeof renderIvSmileSvg === 'function' ? renderIvSmileSvg(sf) : ''}
    ${typeof renderChainTermSvg === 'function' ? renderChainTermSvg(sf.term_points) : ''}
    ${sess.chart_read ? renderChartReadCard(sess.chart_read, { compact: true, title: 'As-Of Chain Surface Read (Masked)', factorsOpen: false }) : ''}
  </div>`;

  let rightCol = '';
  if (res && res.reveal) {
    const rev = res.reveal, ch = res.chosen || {};
    const cmpRows = (res.comparison || []).map(c => `<tr class="${c.chosen?'active-row':''}">
      <td><b>${esc(c.label)}</b> ${c.chosen?'<span class="pill info">YOUR PICK</span>':''} ${c.key===res.best_vehicle?'<span class="pill good">BEST</span>':''}</td>
      <td>${c.tfsa_legal?'<span class="good">TFSA</span>':'<span class="warn">TAX</span>'}</td>
      <td class="num ${Number(c.pnl_usd||0)>=0?'good':'bad'}"><b>${c.available?_fmtSignedUsd(c.pnl_usd):'n/a'}</b></td>
      <td class="num muted">${c.available?_fmtSignedUsd(c.pnl_cross_usd):'n/a'}</td>
      <td class="num">${c.ror_pct!=null?(c.ror_pct>=0?'+':'')+Number(c.ror_pct).toFixed(1)+'%':'—'}</td></tr>`).join('');
    rightCol = `<div class="c5"><div class="subcard">
      <h4>Revealed · ${esc(rev.ticker)} (${esc(rev.entry_date)} → ${esc(rev.followup_date)})</h4>
      <p style="font-size:12px">Spot <b>$${rev.spot_entry} → $${rev.spot_followup}</b> (<span class="${rev.spot_ret_pct>=0?'good':'bad'}">${rev.spot_ret_pct>=0?'+':''}${rev.spot_ret_pct}%</span>) · Exp ${esc(rev.expiration)} (${rev.dte_entry}d → ${rev.dte_followup}d)${rev.atm_iv_entry!=null&&rev.atm_iv_followup!=null?` · ATM IV ${rev.atm_iv_entry}% → ${rev.atm_iv_followup}%`:''}</p>
      <div class="pf-kpis">
        <div class="pf-kpi"><span>Chosen P&amp;L (k=${Number(res.limit_k).toFixed(2)})</span><b class="${Number(ch.pnl_usd||0)>=0?'good':'bad'}">${_fmtSignedUsd(ch.pnl_usd)}</b><small>Crossed ${_fmtSignedUsd(ch.pnl_cross_usd)} · Slip $${Math.round(ch.slip_usd||0)}</small></div>
        <div class="pf-kpi"><span>Return on Risk</span><b class="${Number(ch.ror_pct||0)>=0?'good':'bad'}">${ch.ror_pct!=null?(ch.ror_pct>=0?'+':'')+Number(ch.ror_pct).toFixed(1)+'%':'—'}</b><small>${res.within_o1_k?'✓ k ≤ 0.35 O1 pass':'⚠ k > 0.35 wide fill'}</small></div>
      </div>
      <div class="scroll"><table><thead><tr><th>Vehicle</th><th>Acct</th><th class="num">P&amp;L (k)</th><th class="num">Crossed</th><th class="num">RoR%</th></tr></thead><tbody>${cmpRows}</tbody></table></div>
      <div style="margin-top:10px"><button class="btn good-btn" onclick="startOptionsReplay()">Next Blind Chain →</button></div>
    </div></div>`;
  } else {
    const cards = (sess.vehicles || []).map(v => {
      const sel = v.key === selVeh;
      const dis = !v.available;
      return `<div class="subcard" style="margin-bottom:7px;cursor:${dis?'not-allowed':'pointer'};opacity:${dis?0.5:1};border-color:${sel?'var(--amber)':'var(--line)'}" onclick="${dis?'':`selectOptReplayVeh('${esc(v.key)}')`}">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
          <b>${esc(v.label)}</b>
          <span>${v.tfsa_legal?'<span class="pill good">TFSA</span>':'<span class="pill warn">TAXABLE</span>'} ${sel?'<span class="pill info">SELECTED</span>':''}</span>
        </div>
        <div class="muted" style="font-size:11.5px;margin-top:3px">${esc(v.summary)}</div>
        ${v.available && v.key !== 'pass' ? `<div class="mono" style="font-size:11px;margin-top:3px">Bid/Ask $${v.bid}/${v.ask} · Mid $${v.mid} · Fric ${(Number(v.friction_pct||0)*100).toFixed(1)}% · Risk $${Math.round(v.max_risk_usd||0).toLocaleString()}</div>` : ''}
      </div>`;
    }).join('');
    rightCol = `<div class="c5"><div class="subcard">
      <h4>Choose Vehicle (${sess.hold_days || '?'}d archived follow-up)</h4>
      ${cards}
      <button class="btn good-btn" style="width:100%;margin-top:6px" onclick="resolveOptionsReplay()">Resolve vs Archived Follow-Up →</button>
    </div></div>`;
  }
  return `<div class="grid">${surfCol}${rightCol}</div>`;
}

function selectOptReplayVeh(key) {
  OR_SELECTED_VEH = key;
  const el = document.getElementById('or-body');
  if (el) el.innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, OR_RESOLUTION);
}

async function loadOptionsReplayStats() {
  try {
    const resp = await fetch('/desk/api/options/replay/stats');
    OR_STATS = await resp.json();
    const el = document.getElementById('or-stats');
    if (el) el.innerHTML = renderOptionsReplayStatsHtml(OR_STATS);
  } catch {}
}

async function startOptionsReplay() {
  setToast('Picking a past option chain with its name hidden…');
  try {
    const resp = await fetch('/desk/api/options/replay/new', { method: 'POST', headers: {'Content-Type':'application/json'}, body: '{}' });
    const d = await resp.json();
    if (!d.ok || !d.session) { setToast('Replay error: ' + (d.error || 'failed'), 'bad'); return; }
    OR_SESSION = d.session;
    OR_RESOLUTION = null;
    const avail = (OR_SESSION.vehicles || []).find(v => v.available && v.key !== 'pass');
    OR_SELECTED_VEH = avail ? avail.key : 'pass';
    document.getElementById('or-body').innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, null);
    setToast(`Loaded blind ${OR_SESSION.alias} (${OR_SESSION.dte_entry} DTE)`);
  } catch (err) { setToast('Replay error: ' + err, 'bad'); }
}

async function resolveOptionsReplay() {
  if (!OR_SESSION) return;
  const k = parseFloat(document.getElementById('or-k')?.value || '0.25');
  try {
    const resp = await fetch('/desk/api/options/replay/resolve', {
      method: 'POST', headers: {'Content-Type':'application/json'},
      body: JSON.stringify({ session_id: OR_SESSION.session_id, vehicle: OR_SELECTED_VEH, limit_k: k }),
    });
    const d = await resp.json();
    if (!d.ok) { setToast('Resolve error: ' + (d.error || 'failed'), 'bad'); return; }
    OR_RESOLUTION = d;
    if (d.stats) OR_STATS = d.stats;
    document.getElementById('or-body').innerHTML = renderOptionsReplayHtml(OR_SESSION, OR_SELECTED_VEH, OR_RESOLUTION);
    document.getElementById('or-stats').innerHTML = renderOptionsReplayStatsHtml(OR_STATS);
    setToast(`Revealed ${d.reveal?.ticker}: ${_fmtSignedUsd(d.chosen?.pnl_usd)}`, Number(d.chosen?.pnl_usd||0)>=0?'good':'warn');
  } catch (err) { setToast('Resolve error: ' + err, 'bad'); }
}

async function loadOptionsIntel() {
  setToast('Loading flow and volatility…');
  const metaEl = document.getElementById('oh-intel-meta');
  if (metaEl) metaEl.textContent = 'Reading stored flow, short volume, skew and volatility…';
  for (const [id, cols] of [['oi-vol', 6], ['oi-uoa', 5], ['oi-finra', 5], ['oi-skew', 6]]) {
    const tb = document.querySelector(`#${id} tbody`);
    if (tb && !tb.rows.length) tb.innerHTML = `<tr><td colspan="${cols}" class="muted">Loading stored data…</td></tr>`;
  }
  try {
    const resp = await fetch('/desk/api/options/intel');
    const d = await resp.json();
    OH_INTEL_LOADED = true;
    document.getElementById('oh-intel-meta').textContent = `As of ${d.as_of || 'local cache'} · ${(d.vol_rows||[]).length} VRP · ${(d.uoa_rows||[]).length} UOA · ${(d.finra_rows||[]).length} FINRA`;
    document.querySelector('#oi-vol tbody').innerHTML = (d.vol_rows || []).slice(0, 15).map(v => `<tr class="clickable" onclick="openCard('${esc(v.symbol)}')">
      <td><b>${esc(v.symbol)}</b></td><td class="num">${v.iv_pct!=null?v.iv_pct+'%':'—'}</td>
      <td class="num">${v.rv_pct!=null?v.rv_pct+'%':'—'}</td>
      <td class="num ${(v.vrp_vp||0)>=0?'good':'bad'}">${v.vrp_vp!=null?(v.vrp_vp>=0?'+':'')+v.vrp_vp+'vp':'—'}</td>
      <td class="num">${v.iv_rv_ratio!=null?Number(v.iv_rv_ratio).toFixed(2)+'x':'—'}</td>
      <td class="num">${v.iv_chg_vp!=null?(v.iv_chg_vp>=0?'+':'')+v.iv_chg_vp+'vp':'—'}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">No archived VRP rows yet.</td></tr>';
    document.querySelector('#oi-uoa tbody').innerHTML = (d.uoa_rows || []).slice(0, 15).map(u => `<tr class="clickable" onclick="openCard('${esc(u.symbol||u.ticker)}')">
      <td><b>${esc(u.symbol||u.ticker||'')}</b></td><td class="num">${Number(u.total_volume||u.volume||0).toLocaleString()}</td>
      <td class="num">${Number(u.total_oi||u.open_interest||0).toLocaleString()}</td>
      <td class="num">${u.vol_oi_ratio!=null?Number(u.vol_oi_ratio).toFixed(2)+'x':'—'}</td>
      <td>${esc((u.flags||[]).join(', ') || u.signal || 'ACTIVE')}</td></tr>`).join('') || '<tr><td colspan="5" class="muted">Need >=2 archived sessions for day-over-day UOA.</td></tr>';
    document.querySelector('#oi-finra tbody').innerHTML = (d.finra_rows || []).slice(0, 15).map(f => `<tr class="clickable" onclick="openCard('${esc(f.symbol)}')">
      <td><b>${esc(f.symbol)}</b></td><td class="num">${(Number(f.short_ratio||0)*100).toFixed(1)}%</td>
      <td class="num">${f.avg_20d_ratio!=null?(Number(f.avg_20d_ratio)*100).toFixed(1)+'%':'—'}</td>
      <td class="num">${f.ratio_z!=null?Number(f.ratio_z).toFixed(2):'—'}</td>
      <td><span class="pill ${f.signal_label==='LOW_SHORT_VOL_ACCUM'?'good':'warn'}">${esc(f.signal_label||'')}</span></td></tr>`).join('') || '<tr><td colspan="5" class="muted">No FINRA Reg SHO cache yet.</td></tr>';
    const skNew = (d.skew_rows || []).reduce((m, x) => (x.snap_date || '') > m ? x.snap_date : m, '');
    document.querySelector('#oi-skew tbody').innerHTML = (d.skew_rows || []).slice(0, 15).map(x => `<tr class="clickable" onclick="openCard('${esc(x.ticker)}')">
      <td><b>${esc(x.ticker)}</b></td><td class="num ${x.snap_date && x.snap_date < skNew ? 'warn' : 'muted'}">${esc(x.snap_date||'—')}</td><td class="num">$${Number(x.spot||0).toFixed(2)}</td>
      <td class="num ${(x.cw_iv_spread_vp||0)>=0?'good':'bad'}">${x.cw_iv_spread_vp!=null?Number(x.cw_iv_spread_vp).toFixed(2)+'vp':'—'}</td>
      <td class="num ${(x.net_gex_m||0)>=0?'good':'bad'}">${x.net_gex_m!=null?Number(x.net_gex_m).toFixed(1):'—'}</td>
      <td>${esc(x.signal_label||'')}</td></tr>`).join('') || '<tr><td colspan="6" class="muted">No Skew/GEX rows yet.</td></tr>';
    setToast('Flow and volatility ready');
  } catch (err) {
    setToast('Could not load flow and volatility: ' + whyText(err));
  }
}

let OH_SCAN_TOTAL = 0;
async function loadOptionsScan(live = false) {
  if (BUSY_OPS.optScan) { setToast('A scan is already running'); return; }
  BUSY_OPS.optScan = true;
  const strat = document.getElementById('oh-strat').value || 'all';
  const customTk = (document.getElementById('oh-tickers')?.value || '').trim();
  const scope = customTk ? 'custom' : (document.getElementById('oh-scope')?.value || 'auto');
  setToast(live ? 'Scanning live option prices. Up to half a minute…' : 'Scanning the stored option prices…');
  try {
    const url = `/desk/api/options/scan?strategy=${encodeURIComponent(strat)}&live=${live ? 1 : 0}&scope=${encodeURIComponent(scope)}&tickers=${encodeURIComponent(customTk)}`;
    const d = await apiFetch(url);
    OH_SCAN_ROWS = d.rows || [];
    OH_SCAN_TOTAL = Number(d.total || OH_SCAN_ROWS.length);
    OH_SCAN_LIVE = !!live;
    const capNote = OH_SCAN_TOTAL > OH_SCAN_ROWS.length ? ` (top ${OH_SCAN_ROWS.length} of ${OH_SCAN_TOTAL} returned)` : '';
    document.getElementById('oh-scan-note').textContent = (d.note || '') + capNote;
    renderOptScanRows();
    setToast(`${OH_SCAN_ROWS.length} option trades loaded${OH_SCAN_TOTAL > OH_SCAN_ROWS.length ? ' (of ' + OH_SCAN_TOTAL + ' scanned)' : ''}`);
  } catch (err) {
    setToast('Could not scan: ' + whyText(err));
  } finally {
    BUSY_OPS.optScan = false;
  }
}

let OH_SELECTED_IDX = 0;

function renderOptScanRows() {
  const q = (document.getElementById('oh-q').value || '').trim().toLowerCase();
  const toks = q ? q.split(/\\s+/) : [];
  const filtered = OH_SCAN_ROWS.filter(r => toks.every(t => {
    if (['bull_put','bear_call','long_call','long_put','iron_condor','calendar','short_put','covered_call'].includes(t)) return r.strategy_key === t;
    if (t === 'cc') return r.strategy_key === 'covered_call';
    if (t === 'tfsa') return !!r.tfsa_legal;
    if (t === 'taxable') return !r.tfsa_legal;
    if (t === 'clean') return !(r.risk_flags||[]).some(f => (f.startsWith('EARN_') && f !== 'EARN_UNKNOWN') || f === 'WIDE_SPREAD' || f === 'HIST_WEAK_EDGE' || f === 'DIV_ASSIGN_RISK');
    if (t.startsWith('fric<')) { const lim = parseFloat(t.slice(5)) / (t.includes('%') ? 100 : 1); return r.friction_pct <= lim; }
    if (t.startsWith('dte>=')) return r.dte >= parseInt(t.slice(5), 10);
    if (t.startsWith('risk<')) return r.max_risk_usd <= parseFloat(t.slice(5));
    return `${r.ticker} ${r.strategy} ${r.strikes_label} ${r.expiration} ${(r.risk_flags||[]).join(' ')}`.toLowerCase().includes(t);
  }));
  window._OH_VIEW_ROWS = filtered;
  OH_SELECTED_IDX = 0;
  document.querySelector('#oh-scan-tbl tbody').innerHTML = filtered.map((r, i) => {
    const fVal = Number(r.friction_pct || 0) * 100;
    const fCol = fVal <= 12 ? 'var(--good)' : fVal <= 22 ? 'var(--warn)' : 'var(--bad)';
    const mid = Number(r.mid_price || 0);
    const risk = Number(r.max_risk_usd || 0);
    const ror = (r.is_credit && mid > 0 && risk > 0) ? ((mid * 100) / risk) * 100 : null;
    const dteCls = (r.dte >= 60 && r.dte <= 120) ? 'dte-sweet' : 'muted';
    return `<tr class="clickable ${i === OH_SELECTED_IDX ? 'selected' : ''}" data-oh-idx="${i}" onclick="inspectOptRow(${i})">
    <td><span class="pill ${r.evidence_badge==='PROMISING'?'good':r.evidence_badge==='CAUTION'?'bad':'warn'}">${esc(r.evidence_badge)}</span></td>
    <td><span class="tk-sym">${esc(r.ticker)}</span></td>
    <td>${esc(r.strategy)}</td>
    <td data-sort="${r.dte ?? ''}"><span class="mono">${esc(expiryCell(r)[0])}</span> <span class="${dteCls}">(${expiryCell(r)[1]}d)</span></td>
    <td class="mono">${esc(r.strikes_label)}</td>
    <td class="num ${r.is_credit?'good':''}" data-sort="${r.is_credit ? mid : -mid}">${r.is_credit?'+':'-'}$${mid.toFixed(2)}${ror != null ? `<span class="sub-num">${ror.toFixed(1)}% RoR</span>` : ''}</td>
    <td class="num">$${Number(r.walk_away_limit||0).toFixed(2)}</td>
    <td class="num cbar ${fVal<=12?'good':fVal<=22?'warn':'bad'}" data-sort="${fVal.toFixed(2)}" style="--p:${Math.min(100,Math.round(fVal*2.5))}%;--cbar-c:${fCol}">${fVal.toFixed(1)}%</td>
    <td class="num" data-sort="${risk}">$${risk.toLocaleString()}</td>
    <td class="${r.tfsa_legal?'good':'warn'}">${r.tfsa_legal?'OK':'TAX'}</td></tr>`;
  }).join('') || '<tr><td colspan="10" class="muted">No candidates matched.</td></tr>';
  if (filtered.length) inspectOptRow(0);
}

function hmTip(e, pxPct, ivPct, pnl, riskUsd) {
  const col = pnl >= 0 ? 'var(--good)' : 'var(--bad)';
  const rPct = riskUsd > 0 ? ` (${pnl >= 0 ? '+' : ''}${((pnl / riskUsd) * 100).toFixed(1)}% of risk)` : '';
  hudTip(e, `<div class="ht-h"><span>Spot ${pxPct >= 0 ? '+' : ''}${pxPct}% · IV ${ivPct >= 0 ? '+' : ''}${ivPct}%</span></div>` +
    `<div class="ht-r"><span>Est. P&amp;L</span><b style="color:${col}">${usd(pnl, 0, true)}${esc(rPct)}</b></div>`);
}

function renderHeatmapHTML(an, maxRiskUsd = 0) {
  const ps = an.grid_price_shocks || [], ivs = an.grid_iv_shocks || [], grid = an.grid_pnl || [];
  if (!grid.length) return '';
  const flat = grid.flat().map(Math.abs);
  const mx = Math.max(1, ...flat);
  const risk = Number(maxRiskUsd || 0);
  let h = '<div class="scroll"><table class="no-sort"><thead><tr><th>IV\\Px</th>' + ps.map(p => `<th class="num">${p>=0?'+':''}${Math.round(p*100)}%</th>`).join('') + '</tr></thead><tbody>';
  ivs.forEach((iv, ri) => {
    const ivP = Math.round(iv * 100);
    h += `<tr><td class="muted">${ivP>=0?'+':''}${ivP}%</td>`;
    (grid[ri] || []).forEach((v, ci) => {
      const pxP = Math.round((ps[ci] || 0) * 100);
      const f = v / mx;
      const cls = f > 0.08 ? 'good' : (f < -0.08 ? 'bad' : 'muted');
      const isZero = pxP === 0 && ivP === 0;
      const bg = f > 0.08 ? `color-mix(in srgb,var(--good) ${Math.round(Math.min(28, f*28))}%,transparent)` : (f < -0.08 ? `color-mix(in srgb,var(--bad) ${Math.round(Math.min(28, -f*28))}%,transparent)` : 'transparent');
      h += `<td class="num ${cls}${isZero?' hm-zero':''}" style="background:${bg}" onmousemove="hmTip(event,${pxP},${ivP},${Number(v)},${risk})" onmouseleave="hudTip(null)">${v>=0?'+':''}${Math.round(v)}</td>`;
    });
    h += '</tr>';
  });
  return h + '</tbody></table></div>';
}

function stageOptScanRow(idx, focusFill = false) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  const mid = Number(r.mid_price || 0);
  const legs = r.legs || [];
  const primary = legs.find(l => l.side === 'SELL') || legs[0] || null;
  const wing = legs.find(l => l !== primary) || null;
  const cr = LAST_SCAN_READ && LAST_SCAN_READ.ticker === r.ticker ? LAST_SCAN_READ.read : null;
  openStageTicket({
    asset_type: 'option',
    ticker: r.ticker,
    strategy: r.strategy,
    spot: Number(r.spot || 0),
    stored_quote: !OH_SCAN_LIVE,
    is_credit: !!r.is_credit,
    tfsa_legal: !!r.tfsa_legal,
    mid_price: mid,
    legs: legs.map(l => ({side: l.side, bid: l.bid, ask: l.ask, qty: l.qty})),
    max_risk_usd: Number(r.max_risk_usd || 0),
    expiration: (r.expiration || '').slice(0, 10),
    strike: primary ? primary.strike : null,
    long_strike: wing ? wing.strike : null,
    opt_type: primary ? primary.opt_type : 'put',
    entry_delta: r.short_delta ?? null,
    strikes_label: r.strikes_label || '',
    iv_pct: r.iv_pct ?? null,
    thesis_note: (document.getElementById('oh-scan-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('oh-scan-setup')?.value || '').trim(),
    chart_read_stance: cr ? (cr.stance || '') : '',
    chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'SURFACE') : '',
    chart_read_tone: cr ? (cr.stance_tone || 'info') : 'info',
  }, focusFill);
}

async function inspectOptRow(idx) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  OH_SELECTED_IDX = idx;
  document.querySelectorAll('#oh-scan-tbl tbody tr').forEach(tr => {
    tr.classList.toggle('selected', Number(tr.dataset.ohIdx) === idx);
  });
  const box = document.getElementById('oh-scan-insp');
  let heatHtml = '', ladHtml = '', greekHtml = '', readHtml = '';
  LAST_SCAN_READ = null;
  if (r.legs && r.legs.length) {
    try {
      const resp = await fetch('/desk/api/options/analyze', {
        method: 'POST', headers: {'Content-Type':'application/json'},
        body: JSON.stringify({ ticker: r.ticker, spot: r.spot, legs: r.legs, days_elapsed: 0, iv_shock_pct: 0 }),
      });
      const d = await resp.json();
      if (d.ok && d.analysis) {
        const an = d.analysis;
        const dd = Number(an.delta_dollars || 0);
        const th = Number(an.theta_per_day_usd || 0);
        const vg = Number(an.vega_per_1pct_usd || 0);
        const pop = Math.round(Number(an.pop_mkt || 0) * 100);
        const spot = Number(r.spot || 0);
        const beTxt = (an.breakevens || []).map(b => {
          const dist = spot > 0 ? ` (${b >= spot ? '+' : ''}${(((b / spot) - 1) * 100).toFixed(1)}%)` : '';
          return `$${b}${dist}`;
        }).join(', ') || '—';
        greekHtml = `<div class="mchips" style="margin:6px 0 8px">
          <span class="mchip ${dd>=0?'good':'bad'}"><span>Δ$</span><b>${usd(dd, 0, true)}</b></span>
          <span class="mchip ${th>=0?'good':'bad'}"><span>Θ/d</span><b>${usd(th, 2, true)}</b></span>
          <span class="mchip"><span>Vega</span><b>${usd(vg, 2, true)}</b></span>
          <span class="mchip ${pop>=65?'good':pop>=45?'warn':'bad'}"><span>Mkt Δ-PoP</span><b>${pop}%</b></span>
          <span class="mchip"><span>Breakeven</span><b>${esc(beTxt)}</b></span>
        </div>`;
        heatHtml = `<h4 style="margin:8px 0 4px;color:var(--primary)">Result by price and volatility, $</h4>` + renderHeatmapHTML(an, r.max_risk_usd);
        ladHtml = `<pre class="mono-pre" style="margin-top:8px;font-size:11px">${esc(an.ladder.step1_label)}\\n${esc(an.ladder.step2_label)}\\n${esc(an.ladder.abort_label)}</pre>`;
        if (d.chart_read) {
          LAST_SCAN_READ = { ticker: r.ticker, read: d.chart_read };
          readHtml = renderChartReadCard(d.chart_read, { compact: true, title: 'Candidate Risk Surface Read', factorsOpen: false });
        }
      }
    } catch {}
  }
  const calHtml = r.cal_pop_note ? `<p class="good" style="font-size:12px">${esc(r.cal_pop_note)}</p>` : '';
  const crSt = LAST_SCAN_READ?.read?.stance ? `<span class="cr-stance tone-${String(LAST_SCAN_READ.read.stance_tone||'info').replace(/[^a-z]/g,'')}">${esc(LAST_SCAN_READ.read.stance)}</span>` : '<span class="muted">Chart Read auto-attaches</span>';
  const thesisLockHtml = `<div class="thesis-lock">
    <div class="thesis-lock-head"><span>Pre-Trade Thesis Lock (optional)</span><span class="thesis-lock-meta">${crSt}</span></div>
    <div class="thesis-lock-row">
      <input id="oh-scan-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis for Paper / Stage"/>
      <select id="oh-scan-setup" aria-label="Scanner setup tag"><option value="">Setup tag</option><option value="O1_BULL_PUT">O1 Bull Put</option><option value="VOL_VRP">Rich Vol / VRP</option><option value="COVERED_CALL">Covered Call</option><option value="DEBIT_VERTICAL">Debit Vertical</option><option value="DISCRETIONARY">Discretionary</option></select>
    </div>
  </div>`;
  box.innerHTML = `
    <div class="form-row" style="justify-content:space-between">
      <b>${esc(r.ticker)} ${esc(r.strategy)} ${esc(r.strikes_label)}</b>
      <span>
        <button class="btn good-btn" onclick="stageOptScanRow(${idx}, false)">Stage Ticket</button>
        <button class="btn" onclick="stageOptScanRow(${idx}, true)">Log a fill</button>
        <button class="btn" onclick="openWebChainFromScan('${esc(r.ticker)}','${esc((r.expiration||'').slice(0,10))}')">Chain</button>
        <button class="btn" onclick="paperLogWebScan(${idx})">Paper</button>
      </span>
    </div>
    <p class="muted">Quoted with the stock at $${r.spot} · Expires ${esc(r.expiration)}, ${expiryCell(r)[1]} days · ${r.tfsa_legal?'<span class="good">TFSA OK</span>':'<span class="warn">Taxable account only</span>'} · Flags: ${esc((r.risk_flags||[]).join(', ')||'Clean')}</p>
    ${thesisLockHtml}${calHtml}${greekHtml}${heatHtml}${ladHtml}${readHtml}`;
}

function openWebChainFromScan(tk, exp) {
  document.getElementById('oh-ch-tk').value = tk;
  showOptSub('chain');
  loadWebChain(false, exp);
}

async function paperLogWebScan(idx) {
  const r = (window._OH_VIEW_ROWS || [])[idx];
  if (!r) return;
  const legs = r.legs || [];
  const primary = legs.find(l => l.side === 'SELL') || legs[0] || { strike: r.spot, opt_type: 'put' };
  const wing = legs.find(l => l !== primary) || null;
  const cr = LAST_SCAN_READ && LAST_SCAN_READ.ticker === r.ticker ? LAST_SCAN_READ.read : null;
  const resp = await fetch('/desk/api/options/paper-log', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      ticker: r.ticker, strategy_name: r.strategy, expiration: (r.expiration||'').slice(0,10),
      strike: primary.strike, long_strike: wing ? wing.strike : null, opt_type: primary.opt_type,
      entry_price: r.mid_price, quantity: 1, max_loss_usd: r.max_risk_usd,
      entry_iv: r.iv_pct ? r.iv_pct/100 : null, entry_delta: r.short_delta,
      stored_quote: !OH_SCAN_LIVE, quote_spot: r.spot,
      thesis_note: (document.getElementById('oh-scan-thesis')?.value || '').trim(),
      setup_tag: (document.getElementById('oh-scan-setup')?.value || '').trim(),
      chart_read_stance: cr ? (cr.stance || '') : '',
      chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'SURFACE') : '',
    }),
  });
  const d = await resp.json();
  setToast(d.ok ? `Paper trade logged: ${r.ticker} ${r.strategy}` : ('Not logged. ' + whyText(d.error)), d.ok ? 'good' : 'bad');
  if (d.ok) await loadAll(false);
}

let OH_CHAIN_LIVE = false;
async function loadWebChain(live = false, forceExp = null) {
  const tk = (document.getElementById('oh-ch-tk').value || 'SPY').trim().toUpperCase();
  const exp = forceExp != null ? forceExp : (document.getElementById('oh-ch-exp').value || '');
  const band = document.getElementById('oh-ch-band').value || '0.12';
  setToast(`Loading ${live ? 'live' : 'stored'} options on ${tk}…`);
  try {
    const url = `/desk/api/options/chain?ticker=${encodeURIComponent(tk)}&exp=${encodeURIComponent(exp)}&band=${band}&live=${live?1:0}`;
    const resp = await fetch(url);
    const d = await resp.json();
    if (!d.found) {
      document.getElementById('oh-ch-meta').textContent = d.error || 'Chain unavailable';
      document.querySelector('#oh-ch-tbl tbody').innerHTML = '<tr><td colspan="11" class="muted">No stored quotes for this one. Press Live quotes.</td></tr>';
      return;
    }
    OH_CHAIN = d.chain;
    OH_CHAIN_LIVE = !!live;
    OH_CHAIN_READ = d.chart_read || null;
    OH_LEGS = [];
    const expSel = document.getElementById('oh-ch-exp');
    expSel.innerHTML = (OH_CHAIN.available_expirations || []).map(([e, dt]) =>
      `<option value="${esc(e)}" ${e === OH_CHAIN.expiration ? 'selected' : ''}>${esc(e)} (${daysLeft(e, dt)}d)</option>`
    ).join('');
    document.getElementById('oh-ch-meta').textContent =
      `${OH_CHAIN.ticker} $${OH_CHAIN.spot} · ATM IV ${OH_CHAIN.atm_iv_pct ?? '—'}% · 1σ ±${OH_CHAIN.expected_move_pct ?? '—'}% · Net GEX ${OH_CHAIN.net_gex_m == null ? '—' : usd(OH_CHAIN.net_gex_m, 1) + 'M'} [${OH_CHAIN.source}]`;
    const chRows = OH_CHAIN.rows || [];
    const spotPx = Number(OH_CHAIN.spot || 0);
    const maxOi = Math.max(1, ...chRows.flatMap(row => [Number(row.call?.open_interest || 0), Number(row.put?.open_interest || 0)]));
    document.querySelector('#oh-ch-tbl tbody').innerHTML = chRows.map((row, ri) => {
      const c = row.call, p = row.put;
      const tags = (row.tags || []).join('·');
      const isSpot = (row.tags || []).includes('SPOT');
      const k = Number(row.strike || 0);
      const cItm = spotPx > 0 && k < spotPx ? ' itm-c' : '';
      const pItm = spotPx > 0 && k > spotPx ? ' itm-p' : '';
      const cOiP = c ? Math.min(100, Math.round((Number(c.open_interest || 0) / maxOi) * 100)) : 0;
      const pOiP = p ? Math.min(100, Math.round((Number(p.open_interest || 0) / maxOi) * 100)) : 0;
      return `<tr style="${isSpot ? 'background:var(--panel);font-weight:700' : ''}">
        <td class="${cItm.trim()}">${c ? `<span class="btn-pair"><button class="btn" onclick="stageWebLeg(${ri},'call','BUY')">+B</button><button class="btn" onclick="stageWebLeg(${ri},'call','SELL')">-S</button></span>` : ''}</td>
        <td class="num oi-c${cItm}" style="--p:${cOiP}%">${c ? c.open_interest.toLocaleString() : '—'}</td>
        <td class="num${cItm}">${c && c.iv!=null ? Math.round(c.iv*100)+'%' : '—'}</td>
        <td class="num${cItm}">${c && c.delta!=null ? c.delta.toFixed(2) : '—'}</td>
        <td class="num${cItm}">${c ? c.bid.toFixed(2)+'/'+c.ask.toFixed(2) : '—'}</td>
        <td class="mono" style="text-align:center;color:${isSpot?'var(--primary)':'var(--ink-strong)'}"><b>${row.strike}</b> ${tags ? `<span class="muted" style="font-size:10px">${esc(tags)}</span>` : ''}</td>
        <td class="num${pItm}">${p ? p.bid.toFixed(2)+'/'+p.ask.toFixed(2) : '—'}</td>
        <td class="num${pItm}">${p && p.delta!=null ? p.delta.toFixed(2) : '—'}</td>
        <td class="num${pItm}">${p && p.iv!=null ? Math.round(p.iv*100)+'%' : '—'}</td>
        <td class="num oi-p${pItm}" style="--p:${pOiP}%">${p ? p.open_interest.toLocaleString() : '—'}</td>
        <td class="${pItm.trim()}">${p ? `<span class="btn-pair"><button class="btn" onclick="stageWebLeg(${ri},'put','BUY')">+B</button><button class="btn" onclick="stageWebLeg(${ri},'put','SELL')">-S</button></span>` : ''}</td></tr>`;
    }).join('');
    renderWebChainDefaultInspector();
    setToast(`${OH_CHAIN.ticker}: ${(OH_CHAIN.rows||[]).length} strikes`);
  } catch (err) {
    setToast('Could not load the chain: ' + whyText(err));
  }
}

function gexTip(e, strike, val) {
  const col = val >= 0 ? 'var(--good)' : 'var(--bad)';
  const lbl = `${usd(val, 1, true)}M`;
  hudTip(e, `<div class="ht-h"><span>Strike $${strike}</span><span style="color:${col}">${lbl}</span></div>` +
    `<div class="ht-r"><span>Dealer Gamma</span><b>${val >= 0 ? 'Stabilizing (+)' : 'Amplifying (-)'}</b></div>`);
}
function smileTip(e, strike, side, iv) {
  hudTip(e, `<div class="ht-h"><span>$${strike} ${esc(side)}</span><b>${Number(iv).toFixed(1)}% IV</b></div>`);
}
function termTip(e, dte, iv) {
  hudTip(e, `<div class="ht-h"><span>${dte} DTE</span><b>${Number(iv).toFixed(1)}% ATM IV</b></div>`);
}

function renderGexSvg(chain) {
  const gex = (chain.gex_by_strike || []).slice(0, 10).slice().sort((a, b) => Number(b.strike) - Number(a.strike));
  if (!gex.length) return '<div class="muted" style="font-size:11.5px">GEX profile unavailable for this chain.</div>';
  const W = 400, rowH = 18, pL = 52, pR = 54, pT = 14, pB = 10;
  const H = pT + pB + gex.length * rowH;
  const mx = Math.max(0.1, ...gex.map(g => Math.abs(Number(g.gex_m || 0))));
  const midX = pL + (W - pL - pR) / 2;
  const halfW = (W - pL - pR) / 2 - 4;
  const bars = gex.map((g, i) => {
    const val = Number(g.gex_m || 0);
    const y = pT + i * rowH;
    const bw = Math.max(2, (Math.abs(val) / mx) * halfW);
    const bx = val >= 0 ? midX : midX - bw;
    const col = val >= 0 ? 'var(--good)' : 'var(--bad)';
    const lbl = `${usd(val, 1, true)}M`;
    const isSpot = chain.spot && Math.abs(Number(g.strike) - Number(chain.spot)) <= Math.max(1, Number(chain.spot) * 0.005);
    return `<g onmousemove="gexTip(event,${Number(g.strike)},${val})" onmouseleave="hudTip(null)">
      <text x="${pL-6}" y="${y+12}" text-anchor="end" font-size="9.5" fill="${isSpot?'var(--amber)':'var(--ink)'}" font-weight="${isSpot?700:400}">$${g.strike}</text>
      <rect x="${bx.toFixed(1)}" y="${y+3}" width="${bw.toFixed(1)}" height="${rowH-6}" rx="2" fill="${col}" fill-opacity="0.82"/>
      <text x="${W-pR+4}" y="${y+12}" text-anchor="start" font-size="9" fill="${col}">${lbl}</text>
    </g>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${midX.toFixed(1)}" y1="${pT-2}" x2="${midX.toFixed(1)}" y2="${H-pB+2}" stroke="var(--line-strong)" stroke-dasharray="2,2"/>
    <text x="${midX-6}" y="9" text-anchor="end" font-size="8.5" fill="var(--bad)">-GEX (Put)</text>
    <text x="${midX+6}" y="9" text-anchor="start" font-size="8.5" fill="var(--good)">+GEX (Call)</text>
    ${bars}
  </svg>`;
}

function renderIvSmileSvg(chain) {
  const rows = chain.rows || [];
  const cPts = rows.filter(r => r.call && r.call.iv > 0.01 && r.call.iv < 3.0).map(r => [Number(r.strike), Number(r.call.iv) * 100]);
  const pPts = rows.filter(r => r.put && r.put.iv > 0.01 && r.put.iv < 3.0).map(r => [Number(r.strike), Number(r.put.iv) * 100]);
  const all = [...cPts, ...pPts];
  if (all.length < 3) return '';
  const W = 400, H = 124, pL = 38, pR = 14, pT = 16, pB = 22;
  const xs = all.map(p => p[0]), ys = all.map(p => p[1]);
  const xMin = Math.min(...xs), xMax = Math.max(...xs);
  const yMin = Math.max(0, Math.min(...ys) * 0.90), yMax = Math.max(...ys) * 1.08 + 1;
  const sx = x => pL + ((x - xMin) / Math.max(1e-6, xMax - xMin)) * (W - pL - pR);
  const sy = y => pT + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pT - pB);
  const poly = pts => pts.map(([x, y]) => `${sx(x).toFixed(1)},${sy(y).toFixed(1)}`).join(' ');
  const spotX = chain.spot >= xMin && chain.spot <= xMax ? sx(chain.spot) : null;
  return `<div class="svg-legend" style="margin-top:8px"><span style="color:var(--blue)"><i style="background:var(--blue)"></i>Call IV</span><span style="color:var(--amber)"><i style="background:var(--amber)"></i>Put IV</span><span class="muted" style="margin-left:auto">Strike Smile</span></div>
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${pL}" y1="${pT}" x2="${W-pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".6"/>
    ${spotX != null ? `<line x1="${spotX.toFixed(1)}" y1="${pT}" x2="${spotX.toFixed(1)}" y2="${H-pB}" stroke="var(--muted)" stroke-dasharray="3,3"/><text x="${spotX.toFixed(1)}" y="${pT-4}" text-anchor="middle" font-size="8.5" fill="var(--muted)">Spot $${chain.spot}</text>` : ''}
    ${cPts.length >= 2 ? `<polyline fill="none" stroke="var(--blue)" stroke-width="1.8" points="${poly(cPts)}"/>` : ''}
    ${pPts.length >= 2 ? `<polyline fill="none" stroke="var(--amber)" stroke-width="1.8" points="${poly(pPts)}"/>` : ''}
    ${cPts.map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2.8" fill="var(--blue)" onmousemove="smileTip(event,${x},'Call',${y.toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('')}
    ${pPts.map(([x, y]) => `<circle cx="${sx(x).toFixed(1)}" cy="${sy(y).toFixed(1)}" r="2.8" fill="var(--amber)" onmousemove="smileTip(event,${x},'Put',${y.toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('')}
    <text x="${pL-5}" y="${pT+4}" text-anchor="end" font-size="9" fill="var(--muted)">${yMax.toFixed(0)}%</text>
    <text x="${pL-5}" y="${H-pB}" text-anchor="end" font-size="9" fill="var(--muted)">${yMin.toFixed(0)}%</text>
    <text x="${pL}" y="${H-5}" text-anchor="start" font-size="9" fill="var(--muted)">$${xMin}</text>
    <text x="${W-pR}" y="${H-5}" text-anchor="end" font-size="9" fill="var(--muted)">$${xMax}</text>
  </svg>`;
}

function renderChainTermSvg(termPts) {
  const pts = (termPts || []).filter(p => Array.isArray(p) && p.length >= 2 && Number(p[1]) > 0).map(p => [Number(p[0]), Number(p[1])]);
  if (pts.length < 2) return '';
  const W = 400, H = 92, pL = 38, pR = 16, pT = 14, pB = 20;
  const ys = pts.map(p => p[1]);
  const yMin = Math.max(0, Math.min(...ys) * 0.90), yMax = Math.max(...ys) * 1.08 + 1;
  const sx = i => pL + (i / Math.max(1, pts.length - 1)) * (W - pL - pR);
  const sy = y => pT + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * (H - pT - pB);
  const inv = pts[0][1] > pts[pts.length - 1][1] * 1.04;
  const col = inv ? 'var(--bad)' : 'var(--good)';
  const path = pts.map(([d, iv], i) => (i ? 'L' : 'M') + sx(i).toFixed(1) + ',' + sy(iv).toFixed(1)).join(' ');
  return `<div class="muted" style="font-size:11px;margin-top:6px">IV Term Structure (${inv ? 'Backwardation' : 'Contango'})</div>
  <svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".5"/>
    <path d="${path}" fill="none" stroke="${col}" stroke-width="2"/>
    ${pts.map(([d, iv], i) => `<circle cx="${sx(i).toFixed(1)}" cy="${sy(iv).toFixed(1)}" r="3.2" fill="${col}" onmousemove="termTip(event,${d},${iv.toFixed(2)})" onmouseleave="hudTip(null)"/><text x="${sx(i).toFixed(1)}" y="${H-5}" text-anchor="middle" font-size="8.5" fill="var(--muted)">${d}d</text><text x="${sx(i).toFixed(1)}" y="${(sy(iv)-6).toFixed(1)}" text-anchor="middle" font-size="8.5" fill="var(--strong)">${iv.toFixed(0)}%</text>`).join('')}
  </svg>`;
}

function renderWebChainDefaultInspector() {
  if (!OH_CHAIN) return;
  const term = (OH_CHAIN.term_points || []).map(([d, iv]) => `${d}d: <b>${iv}%</b>`).join(' · ');
  document.getElementById('oh-ch-insp').innerHTML = `
    <b>${esc(OH_CHAIN.ticker)} Dealer GEX, IV Smile &amp; Term Structure</b>
    <div class="mchips" style="margin:6px 0 8px">
      <span class="mchip"><span>Flip</span><b>$${OH_CHAIN.gamma_flip ?? '—'}</b></span>
      <span class="mchip good"><span>Call Wall</span><b>$${OH_CHAIN.call_wall ?? '—'}</b></span>
      <span class="mchip bad"><span>Put Wall</span><b>$${OH_CHAIN.put_wall ?? '—'}</b></span>
    </div>
    ${renderGexSvg(OH_CHAIN)}
    ${renderIvSmileSvg(OH_CHAIN)}
    ${renderChainTermSvg(OH_CHAIN.term_points) || `<p style="font-size:11px;margin-top:6px">Term IV: ${term || '—'}</p>`}
    ${OH_CHAIN_READ ? renderChartReadCard(OH_CHAIN_READ, { compact: true, title: 'Chain Surface Read & Playbook', factorsOpen: false }) : ''}
    <p class="muted" style="margin-top:8px;font-size:11px">Click +B / -S on any strike row to stage 1–4 legs and simulate live T+Nd &amp; IV-shocked 2D Risk Surface.</p>`;
}

function clearWebLegs() { OH_LEGS = []; renderWebChainDefaultInspector(); setToast('Legs cleared'); }

function stageWebLeg(rowIdx, optType, side) {
  if (!OH_CHAIN || OH_LEGS.length >= 4) return;
  const row = OH_CHAIN.rows[rowIdx];
  const c = optType === 'call' ? row.call : row.put;
  if (!c) return;
  OH_LEGS.push({
    opt_type: optType, side, strike: c.strike, expiration: OH_CHAIN.expiration, dte: OH_CHAIN.dte,
    bid: c.bid, ask: c.ask, mid: c.mid, iv: c.iv || (OH_CHAIN.atm_iv_pct ? OH_CHAIN.atm_iv_pct/100 : 0.25),
    delta: c.delta || 0, theta: c.theta || 0, open_interest: c.open_interest || 0, volume: c.volume || 0, qty: 1,
  });
  analyzeWebLegs();
}

function stageWebChainLegs() {
  const an = window._OH_LAST_ANALYSIS;
  if (!an || !OH_CHAIN) return;
  const primary = OH_LEGS.find(l => l.side === 'SELL') || OH_LEGS[0] || null;
  const wing = OH_LEGS.find(l => l !== primary) || null;
  const cr = window._OH_LAST_READ || OH_CHAIN_READ || null;
  openStageTicket({
    asset_type: 'option',
    ticker: OH_CHAIN.ticker,
    strategy: an.structure_name,
    spot: OH_CHAIN.spot,
    stored_quote: !OH_CHAIN_LIVE,
    is_credit: !!an.is_credit,
    tfsa_legal: !!an.tfsa_legal,
    mid_price: Number(an.net_mid || 0),
    legs: OH_LEGS.map(l => ({side: l.side, bid: l.bid, ask: l.ask, qty: l.qty})),
    max_risk_usd: Number(an.max_risk_usd || 0),
    expiration: (OH_CHAIN.expiration || '').slice(0, 10),
    strike: primary ? primary.strike : null,
    long_strike: wing ? wing.strike : null,
    opt_type: primary ? primary.opt_type : 'put',
    entry_delta: primary ? primary.delta : null,
    strikes_label: OH_LEGS.map(l => `${l.strike}${l.opt_type[0].toUpperCase()}`).join('/'),
    iv_pct: OH_CHAIN.atm_iv_pct ?? null,
    thesis_note: (document.getElementById('oh-ch-thesis')?.value || '').trim(),
    setup_tag: (document.getElementById('oh-ch-setup')?.value || '').trim(),
    chart_read_stance: cr ? (cr.stance || '') : '',
    chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'CHAIN') : '',
    chart_read_tone: cr ? (cr.stance_tone || 'info') : 'info',
  });
}

async function paperLogWebChainLegs() {
  const an = window._OH_LAST_ANALYSIS;
  if (!an || !OH_CHAIN || !OH_LEGS.length) return;
  const primary = OH_LEGS.find(l => l.side === 'SELL') || OH_LEGS[0];
  const wing = OH_LEGS.find(l => l !== primary) || null;
  const cr = window._OH_LAST_READ || OH_CHAIN_READ || null;
  const resp = await fetch('/desk/api/options/paper-log', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({
      ticker: OH_CHAIN.ticker, strategy_name: an.structure_name, expiration: (OH_CHAIN.expiration||'').slice(0,10),
      strike: primary.strike, long_strike: wing ? wing.strike : null, opt_type: primary.opt_type,
      entry_price: an.net_mid, quantity: 1, max_loss_usd: an.max_risk_usd,
      entry_iv: primary.iv || null, entry_delta: primary.delta || null,
      stored_quote: !OH_CHAIN_LIVE, quote_spot: OH_CHAIN.spot,
      thesis_note: (document.getElementById('oh-ch-thesis')?.value || '').trim(),
      setup_tag: (document.getElementById('oh-ch-setup')?.value || '').trim(),
      chart_read_stance: cr ? (cr.stance || '') : '',
      chart_read_interval: cr ? (cr.context_label || cr.interval_label || 'CHAIN') : '',
    }),
  });
  const d = await resp.json();
  setToast(d.ok ? `Paper trade logged: ${OH_CHAIN.ticker} ${an.structure_name}` : ('Not logged. ' + whyText(d.error)), d.ok ? 'good' : 'bad');
  if (d.ok) await loadAll(false);
}

async function analyzeWebLegs() {
  if (!OH_CHAIN || !OH_LEGS.length) { renderWebChainDefaultInspector(); return; }
  const days = parseInt(document.getElementById('oh-t-sl').value || '0', 10);
  const ivShk = parseFloat(document.getElementById('oh-iv-sl').value || '0');
  const prevThesis = document.getElementById('oh-ch-thesis')?.value || '';
  const prevSetup = document.getElementById('oh-ch-setup')?.value || '';
  const resp = await fetch('/desk/api/options/analyze', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({ ticker: OH_CHAIN.ticker, spot: OH_CHAIN.spot, legs: OH_LEGS, days_elapsed: days, iv_shock_pct: ivShk }),
  });
  const d = await resp.json();
  if (!d.ok || !d.analysis) return;
  const an = d.analysis;
  window._OH_LAST_ANALYSIS = an;
  window._OH_LAST_READ = d.chart_read || OH_CHAIN_READ || null;
  const cr = window._OH_LAST_READ;
  const crSt = cr && cr.stance ? `<span class="cr-stance tone-${String(cr.stance_tone||'info').replace(/[^a-z]/g,'')}">${esc(cr.stance)}</span>` : '<span class="muted">Chart Read auto-attaches</span>';
  const legLines = OH_LEGS.map(l => `<span class="pill ${l.side==='BUY'?'good':'bad'}">${l.side} ${l.strike}${l.opt_type[0].toUpperCase()}</span>`).join(' ');
  const chThesisHtml = `<div class="thesis-lock">
    <div class="thesis-lock-head"><span>Pre-Trade Thesis Lock (optional)</span><span class="thesis-lock-meta">${crSt}</span></div>
    <div class="thesis-lock-row">
      <input id="oh-ch-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis for Stage / Paper Log" value="${esc(prevThesis)}"/>
      <select id="oh-ch-setup" aria-label="Chain setup tag"><option value="">Setup tag</option><option value="O1_BULL_PUT" ${prevSetup==='O1_BULL_PUT'?'selected':''}>O1 Bull Put</option><option value="VOL_VRP" ${prevSetup==='VOL_VRP'?'selected':''}>Rich Vol / VRP</option><option value="COVERED_CALL" ${prevSetup==='COVERED_CALL'?'selected':''}>Covered Call</option><option value="DEBIT_VERTICAL" ${prevSetup==='DEBIT_VERTICAL'?'selected':''}>Debit Vertical</option><option value="DISCRETIONARY" ${prevSetup==='DISCRETIONARY'?'selected':''}>Discretionary</option></select>
    </div>
  </div>`;
  document.getElementById('oh-ch-insp').innerHTML = `
    <div class="form-row" style="justify-content:space-between">
      <span><b>${esc(an.structure_name)}</b> ${an.tfsa_legal?'<span class="pill good">TFSA OK</span>':'<span class="pill warn">TAXABLE</span>'}</span>
      <span>
        <button class="btn good-btn" onclick="stageWebChainLegs()">Stage Ticket</button>
        <button class="btn" onclick="paperLogWebChainLegs()">Paper Log</button>
      </span>
    </div>
    <div style="margin:6px 0">${legLines}</div>
    <p class="muted" style="font-size:12px">Net ${an.is_credit?'Credit':'Debit'} <b>${usd(an.net_mid, 2)}</b> · Fric ${(an.friction_pct*100).toFixed(1)}% · Risk $${Number(an.max_risk_usd).toLocaleString()} · BE ${(an.breakevens||[]).map(b=>'$'+b).join(', ')||'—'}<br>
    Δ$ ${usd(an.delta_dollars)} · Θ/d ${usd(an.theta_per_day_usd, 2)} · Vega ${usd(an.vega_per_1pct_usd, 2)} · Mkt Δ-PoP ${Math.round(an.pop_mkt*100)}%</p>
    ${chThesisHtml}
    ${renderHeatmapHTML(an)}
    <pre class="mono-pre" style="margin-top:6px;font-size:11px">${esc(an.ladder.step1_label)}\\n${esc(an.ladder.abort_label)}</pre>
    ${d.chart_read ? renderChartReadCard(d.chart_read, { compact: true, title: '2D Risk Surface & Greek Read', factorsOpen: false }) : ''}`;
}
"""
