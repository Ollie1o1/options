"""The Cheapest options tab: contracts sorted by how small a move pays for their round trip."""
from __future__ import annotations

COSTS_PANE = r"""  <!-- CHEAPEST OPTIONS -->
  <div id="tab-costs" class="tab">
    <div class="grid"><div class="card c12" id="cb-out"></div></div>
  </div>

"""

JS_COSTS = r"""/* ── Cheapest options ─────────────────────────────────────────────────── */
const CB = { days: 2, budget: 'fit', side: 'all', data: null, loading: false, error: '', all: false, seq: 0 };
async function loadCostBoard(force) {
  if (!force && CB.data) { paintCostBoard(); return; }
  const seq = ++CB.seq;
  CB.loading = true; CB.error = ''; paintCostBoard();
  try { const d = await apiFetch(`/desk/api/options/costs?days=${CB.days}&budget=${CB.budget}`); if (seq !== CB.seq) return; CB.data = d; if (d.available === false) CB.error = d.reason; }
  catch (err) { if (seq !== CB.seq) return; CB.error = err.message; }
  CB.loading = false; paintCostBoard();
}
function cbSet(key, value) {
  CB[key] = value;
  if (key === 'side' || key === 'all') paintCostBoard(); else loadCostBoard(true);
}
function paintCostBoard() {
  const d = CB.data || {}, el = document.getElementById('cb-out');
  const p1 = x => (x * 100).toFixed(x < 0.01 ? 2 : 1) + '%', money = x => '$' + Number(x).toLocaleString('en-US', { maximumFractionDigits: 0 });
  const chip = (key, val, label) => `<button class="btn${String(CB[key]) === String(val) ? ' active' : ''}" aria-pressed="${String(CB[key]) === String(val)}" onclick="cbSet('${key}', ${typeof val === 'number' ? val : `'${val}'`})">${label}</button>`;
  const rows = (d.rows || []).filter(r => CB.side === 'all' || r.side === CB.side), shown = CB.all ? rows : rows.slice(0, 20);
  const body = shown.map((r, i) => {
    const dir = r.side === 'call' ? 'bull' : 'bear', soon = r.earnings_in_days !== null && r.earnings_in_days <= r.dte;
    const left = daysLeft(r.expiration, r.dte), due = soon ? Math.max(0, r.earnings_in_days - (r.dte - left)) : 0;
    return `<tr><td class="num muted">${i + 1}</td>
      <td><b>${esc(r.ticker)}</b> ${r.strike} ${r.side}<br><span class="muted">${esc(r.expiration)}, ${left} day${left === 1 ? '' : 's'} left${soon ? ` · reports in ${due} day${due === 1 ? '' : 's'}` : ''}</span></td>
      <td class="num"><b>${r.side === 'call' ? 'up' : 'down'} ${p1(r.move_frac)}</b><br><span class="muted">to $${r.price_needed.toFixed(2)}</span></td>
      <td class="num">${p1(r.usual_frac)}</td>
      <td class="num"><b>${Math.round(r.ratio * 100)}%</b><div class="cb-bar"><i style="width:${Math.min(100, r.ratio * 100).toFixed(0)}%"></i></div></td>
      <td class="num">${money(r.cost_usd)}</td>
      <td class="num">$${r.spread_usd.toFixed(0)}<br><span class="muted">${p1(r.spread_usd / r.cost_usd)}</span></td>
      <td class="num">${r.flat_usd < 0 ? '-' : ''}$${Math.abs(r.flat_usd).toFixed(0)}</td>
      <td><a class="btn" href="/decide#tab=evaluate&symbol=${encodeURIComponent(r.ticker)}&asset=equity&dir=${dir}&days=${d.sessions}&vehicle=${encodeURIComponent(r.vehicle_id)}">Check idea</a></td></tr>`;
  }).join('');
  const lo = d.left_out || {}, fit = d.budget_usd ? `one contract at ${money(d.budget_usd)} or less` : 'any price';
  const notes = [(lo.earnings || []).length ? `Left out because they report within the hold: ${lo.earnings.join(', ')}.` : '',
    (lo.quotes || []).length ? `No contract passed the filters${d.budget_usd ? ' and your budget' : ''}: ${lo.quotes.join(', ')}.` : '',
    (lo.history || []).length ? `Not enough price history: ${lo.history.join(', ')}.` : ''].filter(Boolean);
  el.innerHTML = `<h3><span>Cheapest options to hold for ${CB.days} day${CB.days === 1 ? '' : 's'}</span><span class="sub-note">${d.quotes_as_of ? `Stored quotes · ${esc(d.quotes_as_of)}` : ''}</span></h3>
    <p style="margin:0 0 10px;line-height:1.5">Sorted by how much of the share’s usual move it takes to pay the spread and time decay. Low is cheap. This ranks cost only: it does not say which way a price will go, and a cheap option still loses if you are wrong.</p>
    <div class="cb-ctl"><span class="muted">Hold</span>${chip('days', 1, '1 day')}${chip('days', 2, '2 days')}${chip('days', 3, '3 days')}<span class="muted">Budget</span>${chip('budget', 'fit', d.risk_limit_usd ? `Up to ${money(d.risk_limit_usd)}` : 'Fits my risk')}${chip('budget', 'any', 'Any price')}<span class="muted">Side</span>${chip('side', 'all', 'Both')}${chip('side', 'call', 'Calls')}${chip('side', 'put', 'Puts')}</div>
    ${d.quotes_old ? '<p class="warn">These quotes are more than four days old. Press Update options data to record new ones.</p>' : ''}
    ${CB.error ? `<p class="bad">${esc(CB.error)}</p>` : CB.loading && !d.rows ? '<div class="skel" style="height:260px"></div>' : `<div class="scroll" style="${CB.loading ? 'opacity:.5' : ''}"><table><thead><tr><th class="num">#</th><th>Contract</th><th class="num">Move needed</th><th class="num">Usual ${CB.days}-day move</th><th class="num">Needed / usual</th><th class="num">Price of one</th><th class="num">Spread</th><th class="num">If nothing moves</th><th></th></tr></thead><tbody>${body || '<tr><td colspan="9" class="muted">No contract passes these filters.</td></tr>'}</tbody></table></div>
    ${rows.length > 20 ? `<button class="btn" style="margin-top:10px" onclick="cbSet('all', ${!CB.all})">${CB.all ? 'Show the first 20' : `Show all ${rows.length}`}</button>` : ''}`}
    ${d.rule ? `<details style="margin-top:12px"><summary class="muted">How this is worked out, and who was left out</summary>
      <p>One call and one put per share, from ${d.names} shares and funds with stored chains: ${d.rule.dte[0]} to ${d.rule.dte[1]} days left, delta ${d.rule.delta[0]} to ${d.rule.delta[1]}, open interest of ${d.rule.open_interest} or more, ${fit}. Bought at the ask, sold at the bid, with volatility left where it is. The usual move is the middle one of the past year’s ${CB.days}-day moves, up or down.</p>
      ${notes.map(n => `<p>${esc(n)}</p>`).join('')}${d.risk_limit_usd < d.profile_risk_usd ? `<p>Your profile allows ${money(d.profile_risk_usd)} a trade, but the checks stop at 4% of the account, ${money(d.risk_limit_usd)}, so that is the limit used here.</p>` : ''}<p>Evidence: a cost calculation, not a tested signal. Check the live quote before you trade; spreads change through the day.</p></details>` : ''}`;
}
"""

__all__ = ["COSTS_PANE", "JS_COSTS"]
