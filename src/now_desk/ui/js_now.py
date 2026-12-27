"""The Now tab: what needs you, the two answers, what changed since the last visit, and what is coming up."""
from __future__ import annotations

JS_NOW = r"""
/* ── What changed: the facts of the last visit stay in this browser and are compared with today's ── */
const VISIT_GAP_MS = 30 * 60 * 1000;
let BASE = null;
function readStore(k) { try { return JSON.parse(localStorage.getItem(k) || 'null'); } catch { return null; } }
function writeStore(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); } catch {} }
function startVisit() {
  const last = readStore('now-facts-last');
  /* A page opened within half an hour of the last look is the same visit: keep comparing with the one before. */
  if (last && last.at && Date.now() - last.at > VISIT_GAP_MS) { BASE = last; writeStore('now-facts-base', last); }
  else BASE = readStore('now-facts-base');
}
function noteFacts(list) {
  list.forEach(f => { S.facts[f.key] = f; });
  const keep = (readStore('now-facts-last') || {}).facts || {};
  Object.values(S.facts).forEach(f => { keep[f.key] = f.value; });
  writeStore('now-facts-last', {at: Date.now(), facts: keep});
  paintChanged();
}
function agoText(ms) {
  const h = (Date.now() - ms) / 3600000;
  return h < 1 ? (m => m + (m === 1 ? ' minute ago' : ' minutes ago'))(Math.max(1, Math.round(h * 60))) : h < 36 ? Math.round(h) + ' hours ago' : Math.round(h / 24) + ' days ago';
}
function paintChanged() {
  const el = $('p-changed'), was = BASE && BASE.facts;
  let body;
  if (!was) body = '<p class="muted">This is the first look from this browser. Next time, anything that changed is listed here.</p>';
  else {
    const moved = Object.values(S.facts).filter(f => f.key in was && String(was[f.key]) !== String(f.value));
    body = moved.map(f => `<div class="fact"><a href="${esc(f.href)}">${esc(f.label)}</a><span><s>${esc(was[f.key])}</s> → <b>${esc(f.value)}</b></span></div>`).join('')
      || `<p class="muted">Nothing changed: same answers, same positions, same ideas.</p>`;
  }
  el.innerHTML = head('Since your last visit', BASE ? agoText(BASE.at) : '') + body;
}

/* ── Panels ── */
const LEVEL = {act: 'Do', watch: 'Watch', info: 'Note'};
function drawTodo(d) {
  const items = d.items || [];
  const rows = items.map(i => `<div class="todo"><span class="lvl ${i.level}">${LEVEL[i.level]}</span><div><b>${esc(i.title)}</b><p>${esc(i.text)}</p></div>${
    i.action === 'update-prices' ? '<button class="btn" data-do="update-prices">Update prices</button>' : `<a class="btn" href="${esc(i.href)}">${esc(i.action)}</a>`}</div>`).join('');
  const failed = (d.failed || []).length ? `<p class="muted">Not checked this time: ${esc(d.failed.join(', '))}.</p>` : '';
  return head('Needs you', items.length ? 'stops, exits, orders, prices and jobs' : '') + (rows || '<p>Nothing needs you right now.</p>') + failed;
}
function drawStocks(d) {
  const orders = (d.orders || []).length && ['START', 'REBALANCE'].includes(d.state)
    ? `<table><tbody>${d.orders.map(o => `<tr><td><b>${esc(o.action === 'BUY' ? 'Buy' : 'Sell')} ${esc(o.ticker)}</b></td><td class="num">${o.shares.toFixed(2)} shares</td><td class="num">${usd(o.usd)}</td></tr>`).join('')}</tbody></table>${d.cash_text ? `<p class="muted">${esc(d.cash_text)}</p>` : ''}` : '';
  return head(mkIcon('stocks') + 'Stocks &amp; options today', 'Tested rule · prices to ' + (d.as_of || 'unknown'))
    + `<p class="answer">${esc(d.headline)}</p><p>${esc(d.why)}</p>${orders}`
    + `<p class="muted">${esc(d.window.text)}</p>`
    + `<details class="more"><summary>What this rule has done, and what it costs you</summary><p>${esc(d.history)}</p>${d.cost ? `<p>${esc(d.cost.text)}</p>` : ''}</details>`
    + `<div class="links"><a class="btn" href="/desk#tab=today">Stocks today</a><a class="btn" href="/decide#tab=evaluate">Check an idea</a><a class="btn" href="/desk#tab=costs">Cheapest options</a></div>`;
}
function drawCrypto(d) {
  const when = d.live ? 'live, ' + agoText(d.as_of_ms) : d.refreshing ? 'saved daily bars; live scan running' : 'saved daily bars';
  const calls = (d.calls || []).map(c => `<div class="call"><p class="answer">${esc(c.headline)}</p><p>${esc(c.why)}</p>${c.change ? `<p class="muted">${esc(c.change)}</p>` : ''}</div>`).join('');
  return head(mkIcon('crypto') + 'Crypto today', 'Tested rule, on paper · ' + when) + calls
    + (d.error ? `<p class="muted">Live scan: ${esc(d.error)}</p>` : '')
    + `<div class="links"><a class="btn" href="/crypto#tab=desk">Crypto today</a><a class="btn" href="/crypto#tab=coin&coin=BTC">BTC page</a><a class="btn" href="/crypto#tab=coin&coin=ETH">ETH page</a></div>`;
}
function drawNext(d) {
  const ev = (d.events || []).filter(e => e.days_away >= 0).slice(0, 7);
  const when = n => n === 0 ? 'today' : n === 1 ? 'tomorrow' : 'in ' + n + ' days';
  return head('Coming up', 'next 14 days') + (ev.map(e => `<div class="fact"><span class="mono">${esc(e.date)} <span class="muted">${when(e.days_away)}</span></span><span>${esc(e.label || e.title || e.kind)}</span></div>`).join('') || '<p class="muted">No scheduled release or expiry in the next 14 days.</p>');
}
function drawBook(d) {
  const n = d.count, need = d.needs_action;
  const line = n ? `${n} open position${n === 1 ? '' : 's'}${need ? `, ${need} need${need === 1 ? 's' : ''} a decision` : ''}.` : 'No open positions.';
  return head('Open positions', 'all books together') + `<p class="answer">${esc(line)}</p>` + riskLine(d)
    + (n ? positionsTable(d.rows.slice(0, 6)) : '<p class="muted">Log one from Check an idea and it is tracked here.</p>')
    + `<div class="links"><a class="btn" href="/now#tab=positions">All positions</a><a class="btn" href="/decide#tab=scorecard">Journal &amp; score</a></div>`;
}
function loadNow() {
  paintChanged();
  panel('p-todo', 'Needs you', '/now/api/attention', drawTodo, 120);
  panel('p-stocks', 'Stocks &amp; options today', '/now/api/stocks', drawStocks, 150);
  panel('p-crypto', 'Crypto today', '/now/api/crypto', drawCrypto, 150).then(d => {
    clearTimeout(S.cryptoAgain);
    if (d && d.refreshing) S.cryptoAgain = setTimeout(() => panel('p-crypto', 'Crypto today', '/now/api/crypto', drawCrypto), 12000);
  });
  panel('p-next', 'Coming up', '/decide/api/calendar', drawNext, 120);
  panel('p-book', 'Open positions', '/now/api/positions', d => { S.book = d; return drawBook(d); }, 120);
  get('/now/api/ideas').then(d => noteFacts(d.facts || [])).catch(() => {});
  $('h-asof').textContent = 'Read ' + new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'});
}
async function updatePrices(btn) {
  btn.disabled = true; btn.textContent = 'Updating…';
  try {
    const res = await fetch('/desk/api/update-prices', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({expand: false})});
    const d = await res.json().catch(() => ({}));
    if (!res.ok || d.error) throw new Error(d.error || 'The update failed.');
    showHudToast(d.message || 'Prices updated', 'good');
  } catch (err) { showHudToast(err.message, 'bad'); }
  loadNow();
}
"""
