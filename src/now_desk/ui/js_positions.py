"""The All positions tab: one risk figure, one list, and the joint stress test."""
from __future__ import annotations

JS_POSITIONS = r"""
function riskLine(d) {
  const h = d.heat || {};
  if (!ok(h.pct)) return '<p class="muted">The risk figure could not be worked out.</p>';
  const used = Math.min(100, h.pct / (h.cap_pct || 10) * 100);
  return `<div class="heatbar" role="img" aria-label="${h.pct.toFixed(1)} percent of capital at risk, limit ${h.cap_pct}"><i style="width:${used.toFixed(0)}%"></i></div>
    <p class="muted" style="margin:0 0 10px">${usd(h.risk_usd)} at risk: ${h.pct.toFixed(1)}% of ${usd(d.capital_usd)}. Your limit is ${h.cap_pct}%. It counts the distance to each stop, or the loss so far once a stop is passed.</p>`;
}
const MODE = {real: 'real money', paper: 'paper', logged: 'logged'};
function positionsTable(rows) {
  return `<table class="ptable"><thead><tr><th>Position</th><th>Where</th><th class="num">Entry</th><th class="num">Last</th><th class="num">Stop</th><th class="num">Exit by</th><th class="num">At risk</th><th class="num">Result</th><th>What to do</th></tr></thead><tbody>${rows.map(r => {
    const act = r.needs.some(n => n.level === 'act');
    const todo = r.needs.length ? r.needs.map(n => esc(n.text)).join(' ') : r.closes_itself ? `<span class="muted">Nothing. ${r.book === 'options' ? 'The paper exit rules close it: profit target, loss limit or days left.' : 'It closes itself at its stop or exit date.'}</span>` : '<span class="muted">Nothing.</span>';
    return `<tr class="${act ? 'act' : ''}"><td>${mkIcon(r.asset)}<a href="${esc(r.href)}"><b>${esc(r.symbol)}</b></a> ${esc(r.side.toLowerCase())}<br><span class="muted">${esc(r.what)}</span></td>
      <td data-l="Where">${esc(r.book_label)}<br><span class="muted">${esc(MODE[r.mode] || r.mode)}</span></td>
      <td class="num" data-l="Entry">${ok(r.entry) ? px(r.entry) : r.what === 'waiting to fill' ? '<span class="muted">not filled</span>' : ''}<br><span class="muted">${esc(r.opened || '')}</span></td>
      <td class="num" data-l="Last">${ok(r.mark) ? px(r.mark) : '<span class="muted">no price</span>'}<br><span class="muted">${esc(String(r.mark_as_of || '').replace(/^(\d{4}-\d\d-\d\d)T(\d\d:\d\d).*$/, '$1 $2 UTC'))}</span></td>
      <td class="num" data-l="Stop">${ok(r.stop) ? px(r.stop) : '<span class="muted">none</span>'}</td>
      <td class="num" data-l="Exit by">${esc(r.exit_by || '') || '<span class="muted">none</span>'}</td>
      <td class="num" data-l="At risk">${ok(r.risk_usd) ? usd(r.risk_usd) : '<span class="muted">n/a</span>'}</td>
      <td class="num ${ok(r.pnl_usd) ? (r.pnl_usd >= 0 ? 'good' : 'bad') : ''}" data-l="Result">${ok(r.pnl_usd) ? susd(r.pnl_usd) : '<span class="muted">n/a</span>'}</td>
      <td data-l="To do">${todo}</td></tr>`; }).join('')}</tbody></table>`;
}
const KINDS = {all: ['All', () => true], stocks: ['Stocks & options', r => r.asset !== 'crypto'], crypto: ['Crypto', r => r.asset === 'crypto'], real: ['Real money', r => r.mode === 'real']};
function paintList() {
  const d = S.book; if (!d) return;
  const rows = d.rows.filter(KINDS[S.filter][1]);
  const chips = Object.entries(KINDS).map(([k, [label, fn]]) => `<button class="btn${S.filter === k ? ' go' : ''}" data-filter="${k}" aria-pressed="${S.filter === k}">${esc(label)} ${d.rows.filter(fn).length}</button>`).join('');
  $('p-list').innerHTML = head('Every open position', 'sleeve, picks, options, crypto, journal and wallet') + `<div class="links" style="margin:0 0 12px">${chips}</div>`
    + (rows.length ? positionsTable(rows) : '<p class="muted">Nothing open here.</p>');
}
function loadPositions() {
  panel('p-risk', 'Risk across everything', '/now/api/positions', d => {
    S.book = d; paintList();
    const h = d.heat || {};
    return head('Risk across everything', 'all books together') + riskLine(d)
      + (ok(h.worst_usd) && h.worst_usd < 0 ? `<p class="muted">In the worst of four crash tests (${esc(h.worst_label)}) these positions would lose about ${usd(-h.worst_usd)}.</p>` : '');
  }, 70);
  panel('p-stress', 'Crash tests and exposure', '/decide/api/unified-portfolio', d => head('Crash tests and exposure', 'models, not forecasts')
    + `<details class="more"${S.stressOpen ? ' open' : ''} ontoggle="S.stressOpen = this.open"><summary>Show how all of it would move together</summary>${renderUnifiedPortfolioHtml(d, {})}</details>`, 40);
}
"""
