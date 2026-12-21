"""Evaluate's cost check: what an option trade needs to pay for itself in 1 to 3 days (`src/decision_hub/cost_check.py`)."""
from __future__ import annotations

JS_COST_CHECK = r"""
function costCheckHtml(c) {
  if (!c) return '';
  const title = 'What this trade needs to pay for itself in 1 to 3 days';
  if (!c.available) return `<div class="c12 box"><h2>${title}</h2><p class="muted">${esc(c.reason || 'Not available.')}</p></div>`;
  const ev = c.evidence || {}, badge = {checked: ['b-green', 'CHECKED'], failed: ['b-amber', 'ODDS FAILED CHECK']}[ev.label] || ['b-muted', 'ODDS UNCHECKED'];
  const up = c.direction === 'bull', sh = c.shares || {}, last = c.rows[c.rows.length - 1] || {};
  const rows = c.rows.map(r => `<tr><td>${r.sessions} trading day${r.sessions === 1 ? '' : 's'} <span class="muted">(${esc(r.date)})</span></td>
    <td class="n">${ok(r.move_frac) ? `<b>${spct(r.move_frac, 2)}</b>` : 'Cannot pay in this time'}</td><td class="n">${ok(r.price) ? px(r.price) : na}</td>
    <td class="n">${ok(r.p_reach) ? pct(r.p_reach, 0) : r.reach_untrusted ? '<span class="muted" title="Chances of 40% and up came true less often than stated in the check, so they are not shown">Not reliable</span>' : na}</td><td class="n">${ok(r.p_close) ? pct(r.p_close, 0) : na}</td>
    <td class="n ${sgn(r.flat_usd)}">${susd(r.flat_usd, 0)}</td></tr>`).join('');
  return `<div class="c12 box" id="cost-check">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap"><h2 style="margin:0">${title}</h2><span class="badge ${badge[0]}">${badge[1]}</span></div>
    <p style="margin:6px 0"><b>${esc(c.vehicle)}</b>${c.is_comparison ? ' <span class="muted">(you picked shares; this is the option to compare)</span>' : ''}. One contract, bought at the ask and sold at the bid, implied volatility unchanged.</p>
    <div class="kpis">
      <div class="kpi"><span>Cost to buy and sell one contract</span><b class="warn">${usd(c.trade_cost_usd, 0)}</b><small class="muted">${ok(c.trade_cost_pct) ? num(c.trade_cost_pct, 1) + '% of the ' + usd(c.at_risk_usd, 0) + ' at risk' : ''}</small></div>
      <div class="kpi"><span>Same exposure in shares</span><b>${num(sh.count, 0)} shares</b><small class="muted">${usd(sh.capital_usd, 0)} of stock, about ${usd(sh.trade_cost_usd, 0)} to trade</small></div>
      <div class="kpi"><span>If the price has not moved after 3 days</span><b class="${sgn(last.flat_usd)}">${susd(last.flat_usd, 0)}</b><small class="muted">spread, fees and time decay</small></div>
    </div>
    <div class="scroll"><table><thead><tr><th>Sold after</th><th class="n">${esc(c.ticker)} must ${up ? 'rise' : 'fall'}</th><th class="n">To</th><th class="n">Chance it gets there</th><th class="n">Chance it closes there</th><th class="n">If it has not moved</th></tr></thead><tbody>${rows}</tbody></table></div>
    <p class="muted" style="font-size:12px;margin-top:8px">${c.odds_problem ? esc(c.odds_problem) + ' ' : ''}Shares need only ${spct(sh.move_frac, 2)} (an assumed trading cost; no share quote is read, and large ETFs usually cost less), but can lose more than the option's fixed cost. The chances say how far, not which way.</p>
    <p class="muted" style="font-size:12px;margin-top:4px">${esc(ev.text || '')} ${esc(ev.doc || '')}</p>
    <p class="muted ${c.quote_old ? 'bad' : ''}" style="font-size:12px;margin-top:4px">Option quote ${esc(c.quote_as_of)}${c.quote_old ? ', too old to trade from: get a live quote first' : ''}. Share prices as of ${esc(c.prices_as_of || 'unknown')}.</p>
  </div>`;
}
"""
