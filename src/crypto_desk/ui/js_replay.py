"""The blind Replay Gym and the command palette.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_REPLAY = r"""function replayChartLines(sess, form, committed) {
  const lines = [];
  if (!sess) return lines;
  (sess.levels || []).forEach(lv => {
    const isDraw = lv.finding === 'DRAW';
    const isBrk = lv.finding === 'BREAKS';
    if (!isDraw && !isBrk) return;
    lines.push({
      price: lv.price,
      color: isDraw ? 'var(--good)' : 'var(--warn)',
      style: isDraw ? 2 : 3,
      width: isDraw ? 1.5 : 1.2,
      title: (isDraw ? 'DRAW ' : 'BREAKS ') + String(lv.label || ''),
    });
  });
  const ePx = committed && ok(committed.entry) ? committed.entry : (form.entry !== '' && ok(+form.entry) ? +form.entry : sess.price);
  const sPx = committed && ok(committed.stop) ? committed.stop : (form.stop !== '' && ok(+form.stop) ? +form.stop : null);
  const tPx = committed && ok(committed.target) ? committed.target : (form.target !== '' && ok(+form.target) ? +form.target : null);
  if (ok(ePx)) lines.push({ price: ePx, color: 'var(--amber)', style: 0, width: 1.5, title: 'ENTRY ' + axp(ePx) });
  if (ok(sPx)) lines.push({ price: sPx, color: 'var(--bad)', style: 0, width: 2, title: 'STOP ' + axp(sPx) });
  if (ok(tPx)) lines.push({ price: tPx, color: 'var(--good)', style: 0, width: 2, title: 'TARGET ' + axp(tPx) });
  return lines;
}
function mountReplayChart() {
  if (S.tab !== 'replay') return;
  const rp = S.replay, sess = rp.session;
  if (!sess || !rp.bars.length) return;
  const host = $('rp-pc'); if (!host) return;
  const lines = replayChartLines(sess, rp.form, rp.committed);
  pcMount('rp-pc', 'replay:' + sess.session_id, {
    kind: 'candles',
    height: 360,
    fmt: axp,
    label: 'Masked blind replay chart (' + sess.interval + ')',
    data: rp.bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })),
    lines,
    scalePrices: lines.map(l => l.price).filter(ok),
  });
}
function replayStatsHtml(st) {
  if (!st) return '<p class="muted" style="font-size:12px">Loading replay gym statistics…</p>';
  const r20 = st.rolling_20 || {}, r50 = st.rolling_50 || {};
  const spark = Array.isArray(st.alpha_curve) && st.alpha_curve.length >= 2 && typeof sparkSvg === 'function'
    ? sparkSvg(st.alpha_curve, { w: 180, h: 28 }) : '';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Total Reps</span><b>${st.total_reps || 0}</b><small>${st.trade_reps || 0} trades · ${st.pass_reps || 0} pass</small></div>
    <div class="pf-kpi"><span>Win Rate</span><b>${pct(st.win_rate, 0)}</b><small>Mean R ${fmtSignedR(st.mean_realized_r)}</small></div>
    <div class="pf-kpi"><span>Skill Alpha (All)</span><b class="${sgn(st.mean_skill_alpha_r)}">${fmtSignedR(st.mean_skill_alpha_r)}</b><small>realized − zero-edge E[R]</small></div>
    <div class="pf-kpi"><span>Rolling 20 Reps</span><b class="${sgn(r20.mean_skill_alpha_r)}">${fmtSignedR(r20.mean_skill_alpha_r)}</b><small>${r20.n || 0}/20${r20.ready ? ' · ' + pct(r20.win_rate, 0) + ' win' : ' building'}</small></div>
    <div class="pf-kpi"><span>Rolling 50 Reps</span><b class="${sgn(r50.mean_skill_alpha_r)}">${fmtSignedR(r50.mean_skill_alpha_r)}</b><small>${r50.n || 0}/50${r50.ready ? ' · ' + pct(r50.win_rate, 0) + ' win' : ' building'}</small></div>
    <div class="pf-kpi"><span>BREAKS Stop Traps</span><b class="${(st.breaks_trap_rate || 0) > 0.2 ? 'bad' : 'good'}">${pct(st.breaks_trap_rate, 0)}</b><small>Med MAE ${fmtSignedR(st.median_mae_r)} · MFE ${fmtSignedR(st.median_mfe_r)}</small></div>
  </div>`;
  const rows = Array.isArray(st.recent_reps) ? st.recent_reps : [];
  const tbl = !rows.length
    ? '<p class="muted">Complete your first blind rep above to start tracking Rolling 20/50 Skill Alpha.</p>'
    : `<div class="scroll"><table><thead><tr><th>#</th><th>Revealed</th><th>Action</th><th>Status</th><th class="n">Net R</th><th class="n">0-Edge E[R]</th><th class="n">Skill α</th><th class="n">MAE / MFE</th><th class="n">Fee R</th><th>Trap</th></tr></thead><tbody>${rows.slice(0, 20).map(r => `<tr>
        <td>#${r.id}</td>
        <td><b>${esc(r.coin)}</b> <span class="muted">${esc(r.interval)}</span></td>
        <td>${esc(r.action)}</td>
        <td><span class="pill ${r.status === 'target' ? 'good' : (r.status === 'stop' ? 'bad' : 'info')}">${esc(r.status)}</span></td>
        <td class="n ${sgn(r.realized_r)}"><b>${fmtSignedR(r.realized_r)}</b></td>
        <td class="n muted">${fmtSignedR(r.zero_edge_expected_r)}</td>
        <td class="n ${sgn(r.skill_alpha_r)}"><b>${fmtSignedR(r.skill_alpha_r)}</b></td>
        <td class="n"><span class="bad">${fmtSignedR(r.mae_r)}</span> / <span class="good">${fmtSignedR(r.mfe_r)}</span></td>
        <td class="n muted">${ok(r.fee_drag_r) ? num(r.fee_drag_r, 2) + 'R' : na}</td>
        <td>${r.breaks_stop_trap ? '<span class="pill bad">BREAKS TRAP</span>' : '<span class="muted">Clean</span>'}</td></tr>`).join('')}</tbody></table></div>`;
  return `<div class="lv-head" style="margin-bottom:8px"><h2>Rolling Skill Alpha &amp; Gym History</h2>${spark ? `<span title="Cumulative Skill Alpha (R)">${spark}</span>` : ''}</div>${kpis}${tbl}`;
}
function replayControlHtml(rp) {
  const sess = rp.session;
  if (!sess) return '<p class="muted">Click <b>New Blind Rep</b> to load a masked historical window (zero lookahead).</p>';
  if (rp.resolved && rp.grading) {
    const g = rp.grading, rev = rp.reveal || {};
    const passHtml = g.status === 'pass'
      ? `<p style="font-size:12.5px"><b>PASS graded:</b> Over ${g.bars_held} bars price reached <b>+${num(g.pass_max_up_atr, 2)} ATR</b> up and <b>-${num(g.pass_max_dn_atr, 2)} ATR</b> down (end ${g.pass_end_ret_pct >= 0 ? '+' : ''}${num(g.pass_end_ret_pct, 1)}%).</p>`
      : `<div class="pf-kpis">
          <div class="pf-kpi"><span>Outcome</span><b>${esc(String(g.status || '').toUpperCase())}</b><small>${g.bars_held || 0} bars held</small></div>
          <div class="pf-kpi"><span>Realized Net R</span><b class="${sgn(g.realized_r)}">${fmtSignedR(g.realized_r)}</b><small>Gross ${fmtSignedR(g.gross_r)} · Fee -${num(g.fee_drag_r, 2)}R</small></div>
          <div class="pf-kpi"><span>Zero-Edge E[R]</span><b>${fmtSignedR(g.zero_edge_expected_r)}</b><small>as-of no-lean baseline</small></div>
          <div class="pf-kpi"><span>Skill Alpha</span><b class="${sgn(g.skill_alpha_r)}">${fmtSignedR(g.skill_alpha_r)}</b><small>Realized − Zero-Edge</small></div>
          <div class="pf-kpi"><span>MAE / MFE</span><b><span class="bad">${fmtSignedR(g.mae_r)}</span> / <span class="good">${fmtSignedR(g.mfe_r)}</span></b><small>Eff ${pct(g.edge_efficiency, 0)}</small></div>
        </div>
        ${g.breaks_stop_trap ? `<div class="notice bad" style="margin:6px 0"><b>BREAKS Stop-Trap:</b> ${esc(g.breaks_trap_note)}</div>` : '<p class="good" style="font-size:11.5px;margin:4px 0">✓ Stop cleared nearby BREAKS (PDH/PDL) traps.</p>'}`;
    return `<div class="lv-head"><h2>Rep Graded · Revealed</h2><span class="pill good">${esc(rev.coin || '')} · ${esc(rev.asof_utc || '')}</span></div>
      ${passHtml}
      <div class="lv-acts" style="margin-top:10px"><button type="button" class="btn go" data-rnew="1">Next Blind Rep →</button></div>`;
  }
  if (rp.committed) {
    const c = rp.committed;
    return `<div class="lv-head"><h2>Committed · ${esc(String(c.action || '').toUpperCase())}</h2><span class="pill info">Bar ${rp.cursor} / ${c.hold_bars}</span></div>
      ${c.action !== 'pass' ? `<p style="font-size:12px">Entry <b>${axp(c.entry)}</b> · Stop <b class="bad">${axp(c.stop)}</b> · Target <b class="good">${axp(c.target)}</b> (${num(c.reward_r, 1)}R)<br/>
        Zero-Edge E[R]: <b>${fmtSignedR(c.zero_edge_expected_r)}</b> · Fee drag: <b>${num(c.fee_drag_r, 2)}R</b> · ${rp.filled ? `Live MAE <b class="bad">${fmtSignedR(rp.liveMae)}</b> / MFE <b class="good">${fmtSignedR(rp.liveMfe)}</b>` : 'Waiting for limit fill…'}</p>
        ${c.breaks_stop_trap ? `<div class="notice warn" style="margin:6px 0"><b>BREAKS Warning:</b> ${esc(c.breaks_trap_note)}</div>` : ''}` : '<p class="muted" style="font-size:12px">Stepping forward to observe what you passed on…</p>'}
      <div class="lv-acts" style="margin-top:10px">
        <button type="button" class="btn go" data-rstep="1">+1 Bar</button>
        <button type="button" class="btn" data-rstep="5">+5 Bars</button>
        <button type="button" class="btn" data-rstep="0">Resolve All →</button>
      </div>`;
  }
  const f = rp.form;
  const lvRows = (sess.levels || []).slice(0, 10).map(lv => `<div class="lv-pl-row">
    <span class="mono">${esc(axp(lv.price))}</span>
    <span class="lv-pl-lbl">${esc(lv.label)}</span>
    ${gradePill(lv.grade, lv.finding)}
    <button type="button" class="btn" data-rset="stop|${lv.price}">Stop</button>
    <button type="button" class="btn" data-rset="target|${lv.price}">Target</button>
  </div>`).join('');
  return `<div class="lv-head"><h2>Your Decision (${esc(sess.alias)})</h2><span class="lv-pill">last ${esc(axp(sess.price))} · ATR ${pct(sess.atr_frac, 1)}</span></div>
    <div class="lv-acts" style="margin:6px 0">
      <button type="button" class="btn${f.side === 'long' ? ' active' : ''}" data-rside="long">Long</button>
      <button type="button" class="btn${f.side === 'short' ? ' active' : ''}" data-rside="short">Short</button>
      <button type="button" class="btn" data-rpass="1">Pass (Sit Out)</button>
    </div>
    <form id="f-replay" class="lv-pl-form">
      <label>Entry<input name="entry" inputmode="decimal" value="${esc(f.entry)}" placeholder="${esc(axp(sess.price))}"/></label>
      <label>Stop<input name="stop" inputmode="decimal" value="${esc(f.stop)}" placeholder="price"/></label>
      <label>Target<input name="target" inputmode="decimal" value="${esc(f.target)}" placeholder="price"/></label>
      <label>Hold bars<input name="hold" inputmode="numeric" value="${esc(f.hold)}" placeholder="${sess.default_hold_bars}"/></label>
      <label>Order<select name="mode"><option value="maker_alo" ${f.mode === 'maker_alo' ? 'selected' : ''}>Maker</option><option value="taker" ${f.mode === 'taker' ? 'selected' : ''}>Taker</option></select></label>
      <button class="btn go">Commit ${esc(f.side.toUpperCase())}</button>
    </form>
    <div class="lv-pl-h" style="margin-top:8px">As-Of Levels (Zero Lookahead)</div>
    <div class="lv-pl-list">${lvRows || '<p class="muted">No nearby levels.</p>'}</div>`;
}
function renderReplay() {
  const rp = S.replay, sess = rp.session;
  const ivBtns = ['15m', '1h', '1d'].map(iv => `<button type="button" class="btn${rp.interval === iv ? ' active' : ''}" data-riv="${iv}">${iv.toUpperCase()}</button>`).join('');
  $('tab-replay').innerHTML = `<div class="grid">
    <div class="c12 box" style="padding:10px 14px">
      <div class="lv-head">
        <h2>Blind Historical Bar-Replay Gym <span class="muted" style="font-weight:400;font-size:12px">· non-locked Binance intraday windows · zero lookahead</span></h2>
        <div class="lv-acts">${ivBtns}<button type="button" class="btn go" data-rnew="1">${rp.loading ? 'Sampling…' : 'New Blind Rep'}</button></div>
      </div>
      ${rp.error ? `<div class="notice bad" style="margin-top:6px">${esc(rp.error)}</div>` : ''}
    </div>
    <div class="c8 lv-stack">
      <div class="box">
        <div class="lv-head"><h2>${sess ? `${esc(sess.alias)} · ${esc(sess.interval.toUpperCase())} (Masked Clock)` : 'Masked Price Chart'}</h2><span class="lv-pill">${rp.resolved && rp.reveal ? esc(rp.reveal.coin + ' · ' + rp.reveal.asof_utc) : 'future bars hidden'}</span></div>
        <div id="rp-pc">${sess ? '' : '<p class="muted">Click <b>New Blind Rep</b> to sample a masked historical setup.</p>'}</div>
      </div>
      ${sess && sess.chart_read ? `<div class="box">${renderChartReadCard(sess.chart_read, { title: 'As-Of Chart Read (Zero Lookahead)', factorsOpen: false })}</div>` : ''}
    </div>
    <div class="c4 box">${replayControlHtml(rp)}</div>
    <div class="c12 box" id="rp-stats-box">${replayStatsHtml(rp.stats)}</div>
  </div>`;
  mountReplayChart();
}
async function loadReplayStats() {
  try { S.replay.stats = await api('replay/stats'); if (S.tab === 'replay') { const el = $('rp-stats-box'); if (el) el.innerHTML = replayStatsHtml(S.replay.stats); } } catch {}
}
async function startReplayNew() {
  const rp = S.replay;
  rp.loading = true; rp.error = ''; renderReplay();
  try {
    const res = await api('replay/new', { interval: rp.interval });
    rp.session = res;
    rp.bars = Array.isArray(res.visible_bars) ? res.visible_bars.slice() : [];
    rp.committed = null; rp.cursor = 0; rp.filled = false; rp.liveMae = null; rp.liveMfe = null;
    rp.resolved = false; rp.grading = null; rp.reveal = null;
    rp.form = { side: 'long', entry: '', stop: '', target: '', hold: String(res.default_hold_bars || ''), mode: 'maker_alo' };
  } catch (err) { rp.error = err.message; }
  rp.loading = false; renderReplay();
}
async function commitReplay(forceAction) {
  const rp = S.replay, sess = rp.session; if (!sess) return;
  const act = forceAction || rp.form.side || 'long';
  rp.error = '';
  const body = act === 'pass'
    ? { session_id: sess.session_id, action: 'pass', hold_bars: rp.form.hold ? +rp.form.hold : sess.default_hold_bars }
    : { session_id: sess.session_id, action: act, entry: rp.form.entry !== '' ? +rp.form.entry : sess.price,
        stop: +rp.form.stop, target: +rp.form.target, hold_bars: rp.form.hold ? +rp.form.hold : sess.default_hold_bars,
        order_mode: rp.form.mode || 'maker_alo' };
  try {
    rp.committed = await api('replay/commit', body);
    renderReplay();
  } catch (err) { rp.error = err.message; renderReplay(); }
}
async function stepReplay(steps) {
  const rp = S.replay, sess = rp.session; if (!sess || !rp.committed) return;
  rp.error = '';
  try {
    const res = await api('replay/step', { session_id: sess.session_id, steps });
    if (Array.isArray(res.new_bars) && res.new_bars.length) rp.bars = rp.bars.concat(res.new_bars);
    rp.cursor = res.cursor || rp.cursor;
    rp.filled = !!res.filled;
    rp.liveMae = res.live_mae_r; rp.liveMfe = res.live_mfe_r;
    if (res.resolved) {
      rp.resolved = true; rp.grading = res.grading || null; rp.reveal = res.reveal || null;
      if (res.stats) rp.stats = res.stats;
    }
    renderReplay();
  } catch (err) { rp.error = err.message; renderReplay(); }
}
"""

JS_COMMAND_PALETTE = r"""const CRYPTO_CMDS = [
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
  if (low === 'sweeps') { show('levels'); runSweeps(true); return; }
  const parts = txt.split(/\s+/);
  if (parts[0].toLowerCase() === 'odds' && parts[1]) {
    Object.assign(S.odds, {coin:parts[1].toUpperCase(), side:'', stop_px:'', target_px:'', result:null});
    show('odds'); runOdds(); return;
  }
  if (parts[0].toLowerCase() === 'trade' && parts[1]) { openTradeLab(parts[1].toUpperCase()); return; }
  if (parts[0].toLowerCase() === 'levels' && parts[1]) { S.levels.coin = parts[1]; S.levels.result = null; S.levels.pick = null; show('levels'); syncLevelsHeader(); runLevels(); return; }
  const sym = parts[0].toUpperCase();
  if (['BTC','ETH','SOL'].includes(sym)) { Object.assign(S.odds, {coin:sym, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); return; }
  coinPanel(sym);
}

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCryptoCmd(); return; }
  if (e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('dlg').open||($('cmd-dlg')&&$('cmd-dlg').open)) return;
  if (e.key==='/') { e.preventDefault(); openCryptoCmd(); return; }
  if (S.tab === 'levels' && e.shiftKey && (e.key === 'S' || e.key === 'T')) { planKey(e); return; }
  const tabs = ['desk','trade','signals','carry','book','lab','odds','levels','replay'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key==='d') location.href = '/decide';
  else if (e.key==='a') location.href = '/desk';
  else if (e.key==='g') location.href = '/guide#crypto';
  else if (e.key==='s') scan();
  else if (e.key==='t') theme();
});
"""
