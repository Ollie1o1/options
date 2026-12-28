"""The Odds tab: context pills, the fan chart and the odds readout.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_ODDS = r"""function cryptoFlagLabel(fl) {
  const id = String(fl.id || '');
  if (id === 'crypto_crowding') return 'CROWDING ELEVATED';
  if (id === 'thin_book') return 'THIN BOOK (±2%)';
  if (id === 'deribit_backwardation') return `DERIBIT INVERTED +${ok(fl.term_slope) ? (fl.term_slope*100).toFixed(1) : ''}vp`;
  if (id === 'deribit_put_skew') return `PUT SKEW ${ok(fl.rr_25d) ? (fl.rr_25d*100).toFixed(1) : ''}vp`;
  if (id === 'etf_flow_shock') return `ETF FLOW ${ok(fl.etf_net_flow_usd_m) ? (fl.etf_net_flow_usd_m>=0?'+':'-')+'$'+Math.abs(fl.etf_net_flow_usd_m).toFixed(0)+'M' : ''}`;
  if (id === 'coinbase_basis') return `CB BASIS ${ok(fl.coinbase_premium_bps) ? (fl.coinbase_premium_bps>=0?'+':'')+fl.coinbase_premium_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'equities_stress') return `EQUITIES STRESS${ok(fl.vix_level) ? ' · VIX ' + Number(fl.vix_level).toFixed(0) : ''}`;
  if (id === 'equities_conflict') return `EQUITIES CONFLICT (${String(fl.benchmark || 'QQQ')})`;
  if (id === 'spot_perp_flow') {
    const m = {spot_absorbing:'SPOT ABSORBING', spot_distributing:'SPOT DISTRIBUTING', spot_inflows:'5D SPOT INFLOWS', spot_outflows:'5D SPOT OUTFLOWS'};
    const fundsIn = ok(fl.etf_5d_sum_usd_m) ? fl.etf_5d_sum_usd_m > 0 : null;      // the Coinbase price alone can set the regime
    if (fl.regime === 'spot_outflows' && fundsIn !== false) return 'COINBASE BELOW OTHER EXCHANGES';
    if (fl.regime === 'spot_inflows' && fundsIn !== true) return 'COINBASE ABOVE OTHER EXCHANGES';
    const lbl = m[String(fl.regime || '')] || 'SPOT FLOW';
    const amt = ok(fl.etf_5d_sum_usd_m) ? ` ${(fl.etf_5d_sum_usd_m>=0?'+':'-')}$${Math.abs(fl.etf_5d_sum_usd_m)>=1000?(Math.abs(fl.etf_5d_sum_usd_m)/1000).toFixed(1)+'B':Math.abs(fl.etf_5d_sum_usd_m).toFixed(0)+'M'}` : '';
    return lbl + amt;
  }
  if (id === 'stablecoin_depeg') return `${fl.symbol || 'STABLE'} DEPEG ${ok(fl.depeg_bps) ? fl.depeg_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'chain_congestion') return 'CHAIN CONGESTED';
  if (id === 'crypto_macro_event') return (fl.events || []).map(e => `${e.kind} ${String(e.date).slice(5)}`).join(' · ') || 'MACRO';
  if (id === 'deribit_expiry') return (fl.events || []).map(e => e.kind.replace('DERIBIT_','DERIBIT ')).join(' · ') || 'DERIBIT EXP';
  return words(id).toUpperCase();
}

function cryptoContextPills(flags) {
  if (!Array.isArray(flags) || !flags.length) return '';
  return `<div class="ctx-strip">${flags.map(fl => {
    const cls = fl.severity === 'warning' ? 'warning' : 'info';
    return `<span class="ctx-pill ${cls}" title="${esc(fl.text || '')}">${cls === 'warning' ? '▲ ' : '● '}${esc(cryptoFlagLabel(fl))}</span>`;
  }).join('')}</div>`;
}

function cryptoFanSvg(r) {
  const t = r.trade || null;
  const levels = [];
  if (t && ok(t.stop_px)) levels.push({val: t.stop_px, label: 'STOP', color: 'var(--warn)', dash: '4,3'});
  if (t && ok(t.target_px)) levels.push({val: t.target_px, label: 'TGT', color: 'var(--good)', dash: '4,3'});
  const zone = t && ok(t.liq_px) && t.liq_px > 0
    ? {val: t.liq_px, side: t.side, color: 'var(--crimson)', label: 'Liquidation zone', tag: 'LIQ'} : null;
  return fanChart({tape: r.tape, fan: r.fan, price: r.price, nowLabel: 'NOW',
    lineColor: 'var(--long)', events: (r.macro_events || []).map(ev => ({date: ev.date, label: ev.kind, color: 'var(--amber)'})),
    levels, zone, aria: String(r.coin || '') + ' price history and GARCH probability cone'});
}

function oddsOut(o) {
  if (o.loading) return '<p class="muted" role="status">Fitting four years of daily prices and running 20,000 paths…</p>';
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Choose a coin, or enter a trade, and press Show odds.</p>';
  const ev = r.evidence, badge = ev.label==='checked' ? 'good' : ev.label==='descriptive' ? 'warn' : 'liq';
  const bands = [['50','1 in 2'],['80','4 in 5'],['95','19 in 20']].map(([k,l]) => { const b = r.range.bands[k]; return `<tr class="row"><td>${l}</td><td class="n">${px(b[0])}</td><td class="n">${px(b[1])}</td><td class="n muted">${spct(b[0]/r.price-1,0)} / ${spct(b[1]/r.price-1,0)}</td></tr>`; }).join('');
  const lev = r.leverage.map(tb => `<h3 style="margin:6px 0;font-size:13px">Liquidation chance, ${esc(tb.side)}</h3><div class="scroll"><table><thead><tr><th>Leverage</th><th class="n">Liquidated after a move of</th><th class="n">Chance</th></tr></thead><tbody>${tb.rows.map(q => `<tr class="row"><td>${num(q.leverage,0)}x</td><td class="n">${ok(q.liq_dist)?pct(q.liq_dist,1):'never'}</td><td class="n ${q.p_liq>tb.limit?'liq':'good'}">${pct(q.p_liq,1)}</td></tr>`).join('')}</tbody></table></div><p class="muted">Highest leverage under 1 in 20: <b>${ok(tb.max_safe_leverage)?num(tb.max_safe_leverage,1)+'x':'none'}</b></p>`).join('');
  const t = r.trade;
  const trade = !t ? '<p class="muted">Enter a side and a stop to see your trade’s odds.</p>' : `<div class="scroll"><table><tbody>
    <tr class="row"><td>Stop touched</td><td class="n ${t.p_stop_touched>=0.4?'liq':''}">${pct(t.p_stop_touched,0)}</td></tr>
    <tr class="row"><td>Liquidated${t.liq_before_stop?' <span class="liq">before the stop</span>':''}</td><td class="n ${t.p_liq>0.05?'liq':''}">${pct(t.p_liq,1)}</td></tr>
    ${ok(t.target_px)?`<tr class="row"><td>Target first</td><td class="n">${pct(t.p_win_first,0)}</td></tr><tr class="row"><td>Stop first</td><td class="n">${pct(t.p_loss_first,0)}</td></tr><tr class="row"><td>Neither in time</td><td class="n">${pct(t.p_neither,0)}</td></tr><tr class="row"><td>Fair share with no edge</td><td class="n muted">${pct(t.fair_win_rate,0)}</td></tr>`:''}
    <tr class="row"><td>Fees and funding</td><td class="n">${pct(t.cost_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Average result, no edge</td><td class="n liq">${pct(t.ev_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Worst 1 in 20</td><td class="n">${pct(t.worst_5pct_on_margin,0)} of margin</td></tr></tbody></table></div>`;
  const levSlider = t ? `<div class="slider-row">
    <span class="muted">What-if leverage:</span>
    <input type="range" id="odds-lev-slider" min="1" max="20" step="1" value="${esc(Math.round(t.leverage || 1))}"/>
    <b class="mono" id="odds-lev-val">${num(t.leverage || 1, 0)}x</b>
    <span class="muted" style="font-size:11px">(liq ${ok(t.liq_px) ? px(t.liq_px) : 'none'})</span>
  </div>` : '';
  const rel = ev.reliability.length ? `<details><summary>When it said X, how often it happened (2020 to 2026)</summary><div class="scroll"><table><thead><tr><th>Said</th><th class="n">Happened</th></tr></thead><tbody>${ev.reliability.map(q => `<tr class="row"><td>${esc(q.said)}</td><td class="n">${pct(q.happened,0)}</td></tr>`).join('')}</tbody></table></div></details>` : '';
  return `<div class="grid">
    <div class="c12 box"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· next ${r.horizon_days} day${r.horizon_days===1?'':'s'}</span> <span class="${badge}">${esc(ev.label)}</span></h2>
      ${cryptoContextPills(r.context_flags)}
      ${cryptoFanSvg(r)}
      ${levSlider}
      ${r.chart_read ? renderChartReadCard(r.chart_read, { title: 'Probability Cone Read', factorsOpen: false }) : ''}
      <details style="margin-top:8px"><summary class="muted" style="cursor:pointer;font-size:12px">Raw model notes (${r.lines.length} notes)</summary>
        <ul style="margin:6px 0 0;padding-left:18px">${r.lines.map(l => `<li class="${l.startsWith('Warning')?'liq':''}" style="margin-bottom:5px">${esc(l)}</li>`).join('')}</ul>
      </details></div>
    <div class="c4 box"><h2>Where the price ends</h2><div class="scroll"><table><thead><tr><th>Range</th><th class="n">Low</th><th class="n">High</th><th class="n">Move</th></tr></thead><tbody>${bands}</tbody></table></div>
      <p class="muted" style="margin-top:6px">Chance of finishing higher: ${pct(r.range.p_up,0)}. A typical day now moves ${pct(r.regime.vol_daily,1)}; usually ${pct(r.regime.vol_daily_usual,1)}.</p></div>
    <div class="c4 box"><h2>Leverage</h2>${lev}</div>
    <div class="c4 box"><h2>Your trade</h2>${trade}</div>
    <div class="c12">${rel}<p class="muted">Paper only. The model and its check: ${esc(ev.result_doc)}.</p></div></div>`;
}
function renderOdds() {
  const o = S.odds, sel = (v, cur) => v===String(cur) ? 'selected' : '';
  $('tab-odds').innerHTML = `<div class="grid"><div class="c12 box"><h2>Odds: how far and how fast, never which way</h2>
    <p class="muted">Chances of how big the move is, from four years of daily prices and today’s volatility. Nothing here forecasts direction. Enter a trade to see its stop, liquidation and target odds.</p>
    <form id="f-odds" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px 12px;align-items:end">
      <label class="f">Coin<select name="coin">${['BTC','ETH','SOL'].map(c => `<option ${sel(c,o.coin)}>${c}</option>`).join('')}</select></label>
      <label class="f">Days<select name="days">${[1,3,7,14,30].map(d => `<option value="${d}" ${sel(String(d),o.days)}>${d}${d===7?' (checked)':''}</option>`).join('')}</select></label>
      <label class="f">Side<select name="side"><option value="" ${sel('',o.side)}>No trade</option><option value="long" ${sel('long',o.side)}>Long</option><option value="short" ${sel('short',o.side)}>Short</option></select></label>
      <label class="f">Leverage<input name="leverage" type="number" step="any" min="1" placeholder="1" value="${esc(o.leverage)}"/></label>
      <label class="f">Stop price<input name="stop_px" type="number" step="any" value="${esc(o.stop_px)}"/></label>
      <label class="f">Target price<input name="target_px" type="number" step="any" value="${esc(o.target_px)}"/></label>
      <button class="btn go" style="min-height:var(--ctrl-h)">Show odds</button>
    </form></div></div><div id="odds-out" style="margin-top:16px">${oddsOut(o)}</div>`;
}
async function runOdds() {
  const o = S.odds, seq = ++o.seq;
  const out = () => { const el = $('odds-out'); if (S.tab==='odds' && el) el.innerHTML = oddsOut(o); };
  o.loading = true; o.error = ''; out();
  const n = v => v===''||v===null||v===undefined ? null : +v;
  try {
    const res = await api('odds', {coin:o.coin, days:+o.days, side:o.side||null, leverage:n(o.leverage), stop_px:o.side?n(o.stop_px):null, target_px:o.side?n(o.target_px):null});
    if (seq !== o.seq) return; o.result = res;
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false; out();
}


/* ── Levels: unified cockpit, interactive ladder, GEX/session/positioning visuals ── */
"""
