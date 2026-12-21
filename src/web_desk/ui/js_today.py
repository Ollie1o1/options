"""The Today tab's first card: one answer for the core sleeve (`src/core_sleeve.py::build_today_answer`)."""
from __future__ import annotations

JS_TODAY = r"""
function renderTodayAnswer(a) {
  const el = document.getElementById('t-answer'); if (!el) return;
  if (!a || !a.action) { el.innerHTML = '<div class="muted">No answer yet: prices have not loaded.</div>'; return; }
  const money = v => '$' + Number(v || 0).toLocaleString(undefined, {maximumFractionDigits: 0});
  const guardOk = a.guard === 'OK' || a.guard === 'WAITING';
  document.getElementById('t-answer-tags').innerHTML = `<span class="pill good" title="${esc(a.history?.source || '')}">${esc(a.evidence)}</span> <span class="pill ${guardOk ? 'info' : 'warn'}">Stop rule: ${esc(String(a.guard).toLowerCase())}</span>`;
  const orders = (a.orders || []).length && (a.state === 'START' || a.state === 'REBALANCE')
    ? `<div style="overflow-x:auto;margin:10px 0"><table><thead><tr><th>Order</th><th>ETF</th><th class="num">Shares</th><th class="num">About</th><th class="num">Last close</th></tr></thead><tbody>${
        a.orders.map(o => `<tr><td><b>${o.action === 'BUY' ? 'Buy' : 'Sell'}</b></td><td>${esc(o.ticker)}</td><td class="num">${Number(o.shares).toLocaleString(undefined, {maximumFractionDigits: 4})}</td><td class="num">${money(o.usd)}</td><td class="num">${o.price ? '$' + Number(o.price).toFixed(2) : '\u2014'}</td></tr>`).join('')
      }</tbody></table></div>` : '';
  el.innerHTML = `<div style="font-size:19px;font-weight:700;color:var(--ink-strong)">${esc(a.action)}</div>
    <p style="margin:6px 0">${esc(a.why)}</p>${orders}${a.cash_text ? `<p style="margin:6px 0">${esc(a.cash_text)}</p>` : ''}
    <div class="kpi-grid" style="margin-top:10px">
      <div class="subcard"><div class="muted" style="font-size:11.5px;font-weight:700">Yearly cost</div><div>${a.cost ? esc(a.cost.text) : 'Not available'}</div><div class="muted" style="font-size:11.5px;margin-top:4px">Uses the ${money(a.account_usd)} in your profile. Change it there if it is wrong.</div></div>
      <div class="subcard"><div class="muted" style="font-size:11.5px;font-weight:700">Against holding SPY</div><div>${esc(a.history?.text || '')}</div><div class="muted" style="font-size:11.5px;margin-top:4px">A backtest after trading costs and before the account fee, not a forecast.</div></div>
      ${a.o1 ? `<div class="subcard"><div class="muted" style="font-size:11.5px;font-weight:700">SPY put spreads (O1) ${a.o1.paper_only ? '<span class="pill warn">PAPER ONLY</span>' : '<span class="pill info">LEAD</span>'}</div><div>${esc(a.o1.text)}</div></div>` : ''}
    </div>${a.prices_as_of ? `<div class="muted" style="font-size:11.5px;margin-top:8px">Prices as of ${esc(a.prices_as_of)}.</div>` : ''}`;
}
"""
