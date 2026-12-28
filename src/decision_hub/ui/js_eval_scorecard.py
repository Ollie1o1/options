"""Evaluate (odds, rankings, scenario matrix, book impact), the Scorecard, the Weekly Review with the Mastery Flywheel, the log/close/alert modals and the command palette.

Fragments of the one compiled `DECIDE_HTML` (`src/decision_hub/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_EVAL_SCORECARD = r"""function historyOddsHtml(ho) {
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
    ? `<div class="scroll" style="margin-top:10px"><table><thead><tr><th>Expiry</th><th class="n">Days left</th><th class="n">ATM IV</th><th class="n">25Δ Skew</th><th class="n">Med Spread</th><th>SVI Fit</th><th>Event / Earnings</th></tr></thead><tbody>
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
          <td class="n">${ok(r.days_left) ? r.days_left : r.dte}</td>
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
      <span class="badge b-blue">${esc(mo.target_expiration)} (${(exps.find(r => r.expiration === mo.target_expiration) || {}).days_left ?? mo.target_dte} days left)</span>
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

function executionGuardsHtml(d) {
  const items = [];
  const eg = d && d.execution_guards;
  if (eg && Array.isArray(eg.warnings)) {
    eg.warnings.forEach(w => items.push({
      level: w.severity === 'WARN' ? 'amber' : 'blue',
      code: w.code || 'EXEC_GUARD',
      headline: w.title || w.headline || '',
      detail: w.detail || '',
    }));
  }
  const lg = d && d.line_geometry;
  if (lg) {
    (lg.warnings || []).forEach(w => items.push({
      level: w.severity === 'WARN' ? 'amber' : 'blue',
      code: w.code || 'LINE_GEOMETRY',
      headline: w.title || w.headline || '',
      detail: w.detail || '',
    }));
    if (ok(lg.breakeven_maker_p) && ok(lg.breakeven_taker_p)) {
      const mDrag = ok(lg.maker_fee_r) ? `${num(lg.maker_fee_r * 100, 1)}% of 1R` : na;
      const tDrag = ok(lg.taker_fee_r) ? `${num(lg.taker_fee_r * 100, 1)}% of 1R` : na;
      items.push({
        level: (ok(lg.taker_fee_r) && lg.taker_fee_r >= 0.06) ? 'amber' : 'blue',
        code: 'MAKER_VS_TAKER',
        headline: `Maker limit (${mDrag}) vs Taker market (${tDrag}) — saves ${ok(lg.maker_vs_taker_bps_saved) ? num(lg.maker_vs_taker_bps_saved, 1) : '6.0'} bps RT`,
        detail: `Fee-adjusted target-first breakeven: Maker ${pct(lg.breakeven_maker_p, 1)} vs Taker ${pct(lg.breakeven_taker_p, 1)}`
          + (ok(lg.breakeven_geometry_p) ? ` (zero-fee geometry ${pct(lg.breakeven_geometry_p, 1)})` : '') + '.',
      });
    }
  }
  if (!items.length) return '';
  return `<div class="brakes" style="margin-top:8px">${items.map(it => `<div class="brake-item">
    <span class="badge b-${esc(it.level)}">${esc(words(it.code))}</span>
    <b style="color:var(--strong);margin-left:6px">${esc(it.headline)}</b>
    <div class="muted" style="font-size:12px;margin-top:3px">${esc(it.detail)}</div>
  </div>`).join('')}</div>`;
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
  if (!d) { el.innerHTML = `<p class="muted ${S.evalBusy?'busy':''}">${S.evalBusy ? 'Working out the cost, the move needed and the checks…' : 'Type a stock or coin above and press Check.'}</p>`; return; }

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
      </span>
    </div>
    ${tiltHtml}
    ${brakesHtml}
    ${executionGuardsHtml(d)}
    <div class="checks">${g.checks.map(c => `<div class="chk ${esc(c.status)}">
      <div style="display:flex;justify-content:space-between;gap:8px"><b>${esc(c.label)}</b><span class="badge b-${esc(c.status)}">${esc(c.status)}</span></div>
      <div style="color:var(--strong);margin:3px 0">${esc(c.headline)}</div>
      <div class="muted" style="font-size:12px">${esc(c.detail)}</div>
    </div>`).join('')}</div>
    ${bookImpactHtml(bi)}
    <div class="kpis kpis-4">
      <div class="kpi" title="The price every figure on this page is worked out from"><span>Price used${d.spot_as_of ? ' · ' + esc(d.spot_source || '') + ' ' + esc(d.spot_as_of) : ''}</span><b>${px(d.spot_px)}</b></div>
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
    crHtml = `<div class="c12 box"><h2>Crypto Trade lab &amp; L2 Order Book snapshot</h2>
      <div class="kpis">
        <div class="kpi"><span>MC zero-drift Target / Stop</span><b>${pct(mc.p_target,0)} / ${pct(mc.p_stop,0)}</b></div>
        <div class="kpi"><span>MC zero-drift EV</span><b class="${sgn(mc.ev_usd)}">${susd(mc.ev_usd,2)}</b></div>
        <div class="kpi"><span>Zero-EV drift hurdle</span><b>${ok(rq.breakeven_favorable_drift_pct)?spct(rq.breakeven_favorable_drift_pct,2):na}</b></div>
        <div class="kpi"><span>30d beta to BTC</span><b>${ok(cs.btc_beta)?num(cs.btc_beta,2):na}</b></div>
      </div>
      ${obSub}
      ${(cs.mirror_highlights||[]).map(h => `<p class="muted">• ${esc(h)}</p>`).join('')}
      <p style="margin-top:6px"><a class="btn" href="/crypto#tab=trade">Open full Crypto Trade lab →</a></p></div>`;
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
  el.innerHTML = `<div class="grid">${ctxBar}${evalAnswerHtml(d)}
    <div class="c12 box" id="ev-sides"></div>
    ${evalFold('cost', 'Cost, day by day', 'spread, time decay and the same trade in shares', d.asset_class === 'equity' ? costCheckHtml(d.cost_check) : '')}
    ${evalFold('gate', 'Checks, size and order ticket', `${g.pass_count} of ${g.total_checks} checks passed`, stripHtml + gateHtml)}
    ${evalFold('odds', 'How far it could move', 'past prices, option prices, and how far to trust them', moHtml)}
    ${evalFold('rank', d.asset_class === 'equity' ? 'Other contracts' : 'Other ways to trade it', 'ranked by cost and fit, not by direction', rkHtml)}
    ${evalFold('sides', 'For and against', 'the strongest case each way', srHtml)}
    ${evalFold('payoff', 'Profit and loss at each price', 'five outcomes at three dates', scHtml)}
    ${evalFold('past', 'Similar days in the past', an && an.available ? `${an.n_found} closest matches` : 'not available', anHtml)}
    ${evalFold('crypto', 'Order book and trade lab', 'crypto only', crHtml)}</div>`;
  sidesLoad($('ev-sides'), d.asset_class, d.symbol, d.direction);
}

function renderEvaluate() {
  if (!$('ev-shell')) {
    const r = S.evalReq;
    $('tab-evaluate').innerHTML = `<div id="ev-shell">
      <div class="box" style="margin-bottom:18px">
        <div style="display:flex;flex-wrap:wrap;gap:8px 10px;align-items:center;margin-bottom:10px">
          <b style="color:var(--strong)">Check an idea</b>
          ${['SPY','QQQ','NVDA','AMD','BTC','ETH','SOL','HYPE'].map(s => `<button type="button" class="btn" data-qsym="${s}">${s}</button>`).join('')}
          <span id="ev-status" class="muted" style="margin-left:auto" role="status"></span>
        </div>
        <form id="ev-form" class="form-row">
          <label class="f">Symbol<input name="symbol" value="${esc(r.symbol)}" required placeholder="SPY, NVDA, BTC…"/></label>
          <label class="f">Asset<select name="asset_class"><option value="auto">Auto</option><option value="equity">Stock / Opt</option><option value="crypto">Crypto</option></select></label>
          <label class="f">Direction<select name="direction"><option value="bull">Bull / Long</option><option value="bear">Bear / Short</option></select></label>
          <label class="f">Hold (days)<input name="horizon_days" type="number" min="1" max="365" step="1" value="${r.horizon_days}"/></label>
          <label class="f">Max Risk ($)<input name="risk_usd" type="number" min="25" step="25" placeholder="from your profile" value="${r.risk_usd}"/></label>
          <label class="f">Stop (%)<input name="stop_pct" type="number" min="0.5" max="50" step="0.5" value="${r.stop_pct}"/></label>
          <label class="f">Target (%, opt)<input name="target_pct" type="number" min="1" max="200" step="1" placeholder="auto" value="${esc(r.target_pct)}"/></label>
          <label class="f">Account<select name="account_type" title="TFSA blocks spreads &amp; shorting"><option value="tfsa">TFSA</option><option value="taxable">Taxable</option></select></label>
          <label class="chk-inline"><input type="checkbox" name="refresh_live_quotes" ${r.refresh_live_quotes ? 'checked' : ''}/> Live CBOE</label>
          <button class="btn go" style="min-height:var(--ctrl-h)">Check</button>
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
      horizon_days: +r.horizon_days || 3, risk_usd: +r.risk_usd || null,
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
    if (S.tab === 'evaluate') setMarket(res.asset_class === 'crypto' ? 'crypto' : 'stocks');
    if (!r.risk_usd && ok(res.risk_usd)) { r.risk_usd = Math.round(res.risk_usd); syncEvalForm(); }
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
    return `<div class="c12 box" id="weekly-review-card"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h2 style="margin:0">Your week, and habits to watch</h2>${seg}</div><p class="muted busy" style="margin:8px 0 0">Analyzing closed trades &amp; plans across both desks…</p></div>`;
  }
  if (wr.error) {
    return `<div class="c12 box" id="weekly-review-card"><div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap"><h2 style="margin:0">Your week, and habits to watch</h2>${seg}</div><p class="err">${esc(wr.error)}</p></div>`;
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
      <h2 style="margin:0">Your week, and habits to watch</h2>
      <span class="badge b-blue">${esc(wr.window_label || '')} · ${wr.total_closed || 0} closed</span>
      <span style="margin-left:auto">${seg}</span>
    </div>
    ${cdBanner}
    <div class="pf-kpis" style="margin-top:8px">
      <div class="pf-kpi"><span>Trades that followed the plan</span><b class="${ok(m.good_process_rate)&&m.good_process_rate>=75?'good':'warn'}">${ok(m.good_process_rate)?num(m.good_process_rate,0)+'%':na}</b><small>${wr.total_closed||0} trades/plans · net ${susd(wr.total_pnl_usd,0)}</small></div>
      <div class="pf-kpi"><span>New trades within 4 hours of a loss</span><b class="${(te.count||0)>0?'bad':'good'}">${te.count||0} entries</b><small>Tilt ${susd(te.total_pnl_usd,0)} vs Calm ${susd(ce.total_pnl_usd,0)} (${ce.count||0})</small></div>
      <div class="pf-kpi"><span>Followed the chart read, or not</span><b class="${sgn(cr.adherence_pnl_edge_usd)}">${susd(adh.total_pnl_usd,0)} vs ${susd(ovr.total_pnl_usd,0)}</b><small>Adhered n=${adh.count||0} · Overrode n=${ovr.count||0} · Untagged ${cr.untagged_count||0}</small></div>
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
        <h2 style="margin:0">30 paper trades before real money</h2>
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
          <td class="n ${sgn(r.unrealized_usd)}"${r.mark_basis === 'option_not_priced' ? ' title="The journal has no live price for this option. Check your broker, or Close and type what you made or lost."' : ''}><b>${ok(r.unrealized_usd) ? susd(r.unrealized_usd, 2) : na}</b></td>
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
      <h2 style="margin:0">Was the idea right, and was the trade right?</h2>
      <span class="badge ${tv.vehicle_leak_count > 0 ? 'b-red' : 'b-blue'}">${tv.n_graded || 0} graded · ${tv.vehicle_leak_count || 0} vehicle leak(s)</span>
    </div>
    <div class="kpis">
      <div class="kpi"><span>Direction hit rate</span><b>${ok(tv.thesis_hit_rate) ? pct(tv.thesis_hit_rate,0) + ' (' + (tv.n_right || 0) + '/' + (tv.n_directional || 0) + ')' : na}</b></div>
      <div class="kpi"><span>Capture when right</span><b class="${ok(tv.capture_rate_when_right) && tv.capture_rate_when_right >= 0.75 ? 'good' : 'amber'}">${ok(tv.capture_rate_when_right) ? pct(tv.capture_rate_when_right,0) : na}</b></div>
      <div class="kpi"><span>Right idea, lost money</span><b class="${tv.vehicle_leak_count > 0 ? 'bad' : 'good'}">${tv.vehicle_leak_count || 0} (${susd(tv.vehicle_leak_usd || 0, 0)})</b></div>
      <div class="kpi"><span>Lost more than planned</span><b class="${tv.risk_overshoot_count > 0 ? 'bad' : 'good'}">${tv.risk_overshoot_count || 0}</b></div>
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
        <h2 style="margin:0">Open decisions (${j.open.length})</h2>
        <span class="muted">${openAlerts.length ? openAlerts.length + ' active alert(s)' : 'No urgent alerts'}</span>
        <button type="button" class="btn" id="b-notify-preview" style="margin-left:auto">Preview / Send Alerts</button>
      </div>
      ${openRowsHtml}
    </div>
    <div class="c12 box"><h2>Your score</h2>
      <div class="kpis">
        <div class="kpi"><span>Open / Closed</span><b>${sc.open_count} / ${sc.closed_count}</b></div>
        <div class="kpi"><span>Average plan score</span><b class="${ok(pr.avg_all_pct)&&pr.avg_all_pct>=75?'good':'amber'}">${ok(pr.avg_all_pct)?num(pr.avg_all_pct,0)+'%':na}</b></div>
        <div class="kpi"><span>Disciplined losses</span><b>${pr.disciplined_losses}</b></div>
        <div class="kpi"><span>Win rate / Avg R</span><b>${pct(ov.win_rate,0)} / ${ok(ov.avg_r)?num(ov.avg_r,2)+'R':na}</b></div>
        <div class="kpi"><span>Total PnL</span><b class="${sgn(ov.total_pnl_usd)}">${susd(ov.total_pnl_usd,2)}</b></div>
        <div class="kpi"><span>Your Brier / Market</span><b>${ok(cal.user_brier)?num(cal.user_brier,3):na} / ${ok(cal.market_brier)?num(cal.market_brier,3):'0.250'}</b></div>
      </div>
      <p class="muted">${esc(cal.note)} (${cal.n_calibrated}/${cal.min_n} calibrated predictions logged.)</p>
    </div>
    ${breakdownTable('System ideas against yours', sc.by_source)}
    ${breakdownTable('By kind of idea', sc.by_thesis_type || [])}
    ${breakdownTable('By how sure you were', sc.by_conviction)}
    ${breakdownTable('By tag', sc.by_thesis_tag)}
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
  if (sig.includes('carry')) return 'carry';
  if (d.asset_class === 'crypto') return 'other';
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
  S.evalLogFor = d;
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
    const gates = t.gates || [], barred = gates.some(g => g.hard);     // a hard gate has no override
    const gatesHtml = gates.length
      ? `<div class="notice bad"><b>Crypto Desk gates:</b> ${gates.map(g => esc(g.text || g.code)).join(' ')}${barred ? ' This one cannot be opened, even on paper.' : ''}</div>`
      : '<p class="good">All Crypto Desk sizing &amp; risk gates passed.</p>';
    openDlg(`<header><h2 id="dlg-title">Staged ${esc(t.coin || d.symbol)} ${esc(t.side || '')} on Crypto Paper Book</h2><button class="btn" data-x>Close</button></header>
      ${gatesHtml}
      <div class="kpis">
        <div class="kpi"><span>Entry / Stop</span><b>${px(t.avg_entry_px)} / ${px(t.stop_px)}</b></div>
        <div class="kpi"><span>Notional / Lev</span><b>${usd(t.notional_usd,0)} @ ${num(t.leverage,2)}x</b></div>
        <div class="kpi"><span>Risk USD</span><b>${usd(t.risk_usd,2)}</b></div>
        <div class="kpi"><span>Liquidation</span><b class="bad">${ok(t.liq_px) ? px(t.liq_px) : 'none'}</b></div>
      </div>
      <p class="muted">Writes only to the Desk paper book (never touches locked shadow/call research books).</p>
      <form id="f-stage-open" data-tid="${esc(t.ticket_id || '')}">
        ${gates.length && !barred ? '<label class="f" style="margin-bottom:10px">Override reason (required when a gate triggered)<input name="reason" required minlength="4" placeholder="Why open despite gate warning?"/></label>' : ''}
        <div style="display:flex;gap:8px;flex-wrap:wrap;margin-top:10px">
          ${barred ? '' : '<button class="btn go">Open on Crypto Paper Book</button>'}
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
"""

JS_COMMAND_PALETTE = r"""const CMD_DEFAULTS = [
  {q:'NVDA 30d', desc:'Evaluate NVDA bull 30-day odds & contracts'},
  {q:'SPY 30d', desc:'Evaluate SPY broader-market odds & spreads'},
  {q:'QQQ 14d', desc:'Evaluate QQQ 2-week odds & SVI surface'},
  {q:'BTC 7d', desc:'Evaluate Bitcoin 7-day odds & L2 hazards'},
  {q:'ETH 7d', desc:'Evaluate Ethereum 7-day odds & leverage'},
  {q:'book', desc:'Jump to Cross-Asset Whole-Book 1-in-20 Bad Week'},
  {q:'stress', desc:'What a crash would do to everything you hold'},
  {q:'thesis', desc:'Jump to Macro Regime Router & Catalyst Thesis Planner'},
  {q:'desk', desc:'Stocks today'},
  {q:'crypto', desc:'Crypto today'},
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
  navMatches(q).forEach(n => rows.push({q:n.name, desc:n.hint}));
  box.innerHTML = rows.slice(0, 12).map(r => `<button type="button" class="cmd-item" data-cmdrun="${esc(r.q)}"><b class="mono">${esc(r.q)}</b><span class="muted" style="font-size:12px">${esc(r.desc)}</span></button>`).join('');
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
  if (!txt || navOpen(txt)) return;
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
  if (navKey(e)) return;
  if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#decide';
  else if (e.key === 't') theme();
});

/*THEME_JS*/
"""
