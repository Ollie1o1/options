"""The Coin page: one coin's answer, chart, nearest levels, usual move and trade card on one screen.

It shares the Levels tab's state, chart and trade card (`S.levels`), so a plan started here is the same plan there.
"""
from __future__ import annotations

JS_COIN = r"""/* ── Coin page ─────────────────────────────────────────────────────────── */
const COIN_ODDS = ['BTC', 'ETH', 'SOL'], COIN_DAYS = [1, 3, 7];
S.coinOdds = {coin: '', rows: {}, error: '', seq: 0};
/* The Levels tab and this page draw the same chart and plan ids; only the open one keeps its markup. */
const levelsOpen = () => S.tab === 'levels' || S.tab === 'coin';
function openCoin(coin) {
  if ($('dlg').open) { S.coin = null; $('dlg').close(); }
  if (coin && coin !== S.levels.coin) { S.levels.coin = coin; S.levels.result = null; S.levels.pick = null; }
  show('coin');
}
function coinAnswer(r) {
  const call = (((S.data || {}).snapshot || {}).trend_calls || []).find(k => k.coin === r.coin), l = r.lean || {};
  if (call) return `<p class="coin-answer">${esc(call.headline)}</p><p>${esc(call.why)}</p>${call.change ? `<p class="muted">${esc(call.change)}</p>` : ''}`;
  const trend = ok(l.ret28) && ok(l.vs_sma100) ? `${pct(Math.abs(l.ret28), 0)} ${l.ret28 >= 0 ? 'up' : 'down'} over 28 days and ${pct(Math.abs(l.vs_sma100), 0)} ${l.vs_sma100 >= 0 ? 'above' : 'below'} its 100-day average.` : 'Not enough history for a trend reading.';
  return CALL_COINS.includes(r.coin) && ['BTC', 'ETH'].includes(r.coin)
    ? `<p class="coin-answer">Reading the tested rule…</p><p>${trend}</p>`
    : `<p class="coin-answer">No tested buy or sell rule for ${esc(r.coin)}</p><p>${trend} Only Bitcoin and ETH have a rule that passed a test. This page shows distances, chances and costs.</p>`;
}
function coinLevels(r) {
  const all = [...(r.intraday_levels || []), ...(r.levels || [])].filter(x => ok(x.price) && x.price > 0), seen = new Set();
  const side = up => all.filter(x => up ? x.price > r.price : x.price < r.price).sort((a, b) => Math.abs(a.price - r.price) - Math.abs(b.price - r.price))
    .filter(x => { const k = axp(x.price); if (seen.has(k)) return false; seen.add(k); return true; }).slice(0, 3);
  const row = x => `<tr class="row"><td><button type="button" class="linkish" data-lvraw="${x.price}|Level|${esc(x.label)}|${ok(x.p_touch) ? x.p_touch : ''}|">${esc(axp(x.price))}</button></td><td>${esc(x.label)} ${gradePill(x.grade || 'UNTESTED', x.finding)}</td><td class="n">${spct(x.price / r.price - 1, 1)}</td><td class="n">${ok(x.p_touch) ? pct(x.p_touch, 0) : 'n/a'}</td></tr>`;
  const up = side(true).reverse().map(row).join(''), dn = side(false).map(row).join('');
  return `<h2>Nearest levels</h2><div class="scroll"><table><thead><tr><th>Price</th><th>What it is</th><th class="n">Away</th><th class="n">Touched in 7 days</th></tr></thead><tbody>${up}
    <tr class="row coin-now"><td><b>${esc(axp(r.price))}</b></td><td colspan="3">price now</td></tr>${dn}</tbody></table></div>
    <p class="muted">The chance is how often volatility alone reaches that price (${esc((r.odds || {}).label || 'unchecked')}). It does not say which way price goes.</p>`;
}
function coinMoves(r) {
  const o = S.coinOdds, typical = `<p class="muted">From a day’s high to its low is usually ${pct(r.atr_frac, 1)}, about ${axp(r.atr)}.</p>`;
  if (!COIN_ODDS.includes(r.coin)) return `<h2>How far it moves</h2>${typical}<p class="muted">Ranges by day are worked out for BTC, ETH and SOL only.</p>`;
  const rows = COIN_DAYS.map(d => {
    const q = o.coin === r.coin ? o.rows[d] : null;
    if (!q) return `<tr class="row"><td>${d} day${d === 1 ? '' : 's'}</td><td class="n muted" colspan="2">${o.error ? 'not available' : 'working it out…'}</td><td></td></tr>`;
    const b = q.range.bands, f = k => `${axp(b[k][0])} to ${axp(b[k][1])}`;
    return `<tr class="row"><td>${d} day${d === 1 ? '' : 's'}</td><td class="n">${f('50')}</td><td class="n">${f('80')}</td><td>${d === 7 ? esc(q.evidence.label) : 'not tested'}</td></tr>`;
  }).join('');
  return `<h2>How far it moves</h2><div class="scroll"><table><thead><tr><th>In</th><th class="n">Half the time ends in</th><th class="n">4 times in 5</th><th>Tested</th></tr></thead><tbody>${rows}</tbody></table></div>${typical}`;
}
async function loadCoinMoves(coin) {
  const o = S.coinOdds;
  if (!COIN_ODDS.includes(coin) || (o.coin === coin && Date.now() - (o.at || 0) < 600000)) return;
  Object.assign(o, {coin, rows: {}, error: '', at: Date.now()}); const seq = ++o.seq;
  await Promise.all(COIN_DAYS.map(async d => {
    try { const res = await api('odds', {coin, days: d, side: null, leverage: null, stop_px: null, target_px: null}); if (seq === o.seq) o.rows[d] = res; }
    catch (err) { if (seq === o.seq) o.error = err.message; }
    const el = $('coin-moves'); if (seq === o.seq && el && S.levels.result) el.innerHTML = coinMoves(S.levels.result);
  }));
}
function coinOut(o) {
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r || r.coin.toUpperCase() !== o.coin.toUpperCase()) return levelsWaiting(o, 'Chart');
  const chart = o.view === 'chart' ? '<div id="lv-pc"></div>' : `<div id="lv-ladder-wrap">${ladderSvg(r)}</div>`;
  return `<div class="grid">
    <div class="c12 box"><div class="lv-head"><h2>${esc(r.coin)} ${px(r.price)}</h2><span class="muted" style="font-size:11.5px">Hyperliquid · ${new Date(r.asof_ms).toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'})}</span></div>${coinAnswer(r)}${sidesStrip(r.both_sides, 'coin-sides')}</div>
    <div class="c8 lv-stack">
      <div class="box"><div class="lv-head"><h2>Chart</h2>${lvViewSwitch(o)}</div><div id="lv-plan-rib">${lvChartPlanRibbon(r)}</div>${chart}${o.view === 'chart' ? `<div id="lv-chart-leg">${lvChartLegend(r)}</div>` : ''}<div id="lv-pick-bar">${lvChartPickBar(r)}</div></div>
      <div class="box" id="lv-plan">${planBox(r)}</div>
    </div>
    <div class="c4 lv-stack">
      <div class="box">${coinLevels(r)}</div>
      <div class="box" id="coin-moves">${coinMoves(r)}</div>
      <div class="box"><h2>Who holds it</h2>${positioningCard(r)}</div>
      <div class="box"><h2>More on ${esc(r.coin)}</h2><div class="lv-acts" style="margin:0;flex-wrap:wrap"><button class="btn" data-levels="${esc(r.coin)}">All levels</button>${COIN_ODDS.includes(r.coin) ? `<button class="btn" data-odds="${esc(r.coin)}">Full odds</button>` : ''}<button class="btn" data-sim="${esc(r.coin)}">Trade lab</button><button class="btn" data-coin="${esc(r.coin)}">Funding and signals</button></div></div>
    </div>
    ${r.both_sides ? `<div class="c12 box" id="coin-sides">${sidesPanel(r.both_sides)}</div>` : ''}</div>`;
}
function renderCoin() {
  const o = S.levels, held = (((S.data || {}).snapshot || {}).coins || []).map(c => c.coin), chips = [...new Set(['BTC', 'ETH', 'SOL', 'HYPE', o.coin])];
  $('tab-levels').innerHTML = '';
  if (!$('f-coin')) $('tab-coin').innerHTML = '<div class="box" style="padding:10px 14px"><form id="f-coin" class="lv-chips"></form></div><div id="coin-out" style="margin-top:12px"></div>';
  $('f-coin').innerHTML = `${chips.map(c => `<button type="button" class="btn${o.coin === c ? ' on' : ''}" data-coinpage="${esc(c)}">${esc(c)}</button>`).join('')}
    <input name="coin" list="coin-list" placeholder="Any Hyperliquid coin" aria-label="Coin" required autocomplete="off" style="max-width:190px"/><datalist id="coin-list">${held.map(c => `<option value="${esc(c)}">`).join('')}</datalist><button class="btn go">Show</button>`;
  $('coin-out').innerHTML = coinOut(o);
  mountLevelsChart();
  if (o.result && o.result.coin === o.coin) loadCoinMoves(o.coin);
}
"""

__all__ = ["JS_COIN"]
