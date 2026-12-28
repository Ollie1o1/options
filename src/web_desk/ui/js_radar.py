"""Overview live ETF scan and price refresh, the Payoff + SVI sandbox, the Evidence Card, RRG, Ghost Race, the Radar table, and Broad Market Discovery (lenses + screener).

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_LIVE_SANDBOX = """async function scanLiveEtfs(side = 'bull_put') {
  setToast('Scanning fund spreads, 60 to 120 days out. About ten seconds…');
  showTab('today');
  try {
    const resp = await fetch('/desk/api/live-options?side=' + encodeURIComponent(side));
    const d = await resp.json();
    const opps = d.opportunities || [];
    const skipped = d.skipped || {};
    const warns = d.warnings || [];
    window._LIVE_ETF_OPPS = opps;
    document.getElementById('t-live-meta').textContent =
      `${opps.length} live ${side.replace('_',' ')} spread(s) passed <=25% cost · r = ${d.rate_source || 'cache'}` +
      (warns.length ? ' · warnings: ' + warns.slice(0,2).join('; ') : '');
    document.querySelector('#t-live-etfs tbody').innerHTML = opps.map((o, idx) => {
      const ex = o.extra || {};
      return `<tr class="clickable" onclick="document.getElementById('sb-tk').value='${esc(o.ticker)}';showTab('sandbox');runSandbox()">
        <td><b>${esc(o.ticker)}</b></td>
        <td>${esc(ex.expiration || '')} (${ex.dte || ''}d)</td>
        <td>${ex.short_strike ?? '—'} / ${ex.long_strike ?? '—'}</td>
        <td class="num">${ex.short_delta != null ? Number(ex.short_delta).toFixed(2) : '—'}</td>
        <td class="num good">$${Number(ex.credit_mid || 0).toFixed(2)}</td>
        <td class="num"><b>$${Number(ex.walk_away_limit || 0).toFixed(2)}</b></td>
        <td class="num">${esc(o.friction_label || '')}</td>
        <td class="num">$${Number(ex.max_risk_usd || 0).toLocaleString()}</td>
        <td class="warn">${esc((o.risk_flags || []).join(', '))}</td>
        <td><button class="btn good-btn" onclick="event.stopPropagation();stageLiveEtf(${idx})">Stage</button></td></tr>`;
    }).join('') || '<tr><td colspan="10" class="muted">0 live ETF spreads cleared <=25% spread cost right now.</td></tr>';
    const skipPairs = Object.entries(skipped).map(([k,v]) => `<b>${esc(k)}</b>: ${esc(v)}`);
    document.getElementById('t-live-skipped').innerHTML = skipPairs.length ? 'Not shown: ' + skipPairs.join(' · ') : '';
    setToast(`${opps.length} fund spread${opps.length === 1 ? '' : 's'} found`);
  } catch (err) {
    setToast('Could not scan the funds: ' + whyText(err));
  }
}

async function updatePricesLive(expand = false) {
  if (BUSY_OPS.prices) { setToast('Prices are already being updated'); return; }
  BUSY_OPS.prices = true;
  setToast(expand ? 'Fetching prices for all 800 stocks. One to two minutes…' : 'Updating prices. About half a minute…');
  try {
    const d = await apiFetch('/desk/api/update-prices', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({expand: !!expand})
    });
    const r = d.result || {};
    setToast(r.updated ? `Prices updated: ${r.updated} of ${r.symbols || 0} symbols had something new` : `Prices were already up to date (${r.symbols || 0} symbols)`, 'good');
    DISCOVER_DATA = null;
    await loadAll(true);
    if (document.getElementById('tab-discover')?.classList.contains('active')) await loadDiscover(true);
  } catch (err) {
    setToast('Could not update prices: ' + whyText(err));
  } finally {
    BUSY_OPS.prices = false;
  }
}

async function refreshAlphaLive() {
  if (BUSY_OPS.alpha) { setToast('Options data is already being updated'); return; }
  BUSY_OPS.alpha = true;
  setToast('Updating option quotes, filings, earnings dates and VIX. A minute or two…');
  try {
    const d = await apiFetch('/desk/api/alpha/refresh', {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({chain_limit: 60, include_hotlist: true})
    });
    setToast(`Options data updated: quotes for ${d.chains?.archived ?? 0} of ${d.chains?.requested ?? 60} tickers, ${d.earnings?.saved ?? 0} earnings dates, ${d.edgar?.saved ?? 0} filings`, 'good');
    DISCOVER_DATA = null;
    await loadAll(true);
  } catch (err) {
    setToast('Could not update options data: ' + whyText(err));
  } finally {
    BUSY_OPS.alpha = false;
  }
}

function toggleLiveTape() {
  const btn = document.getElementById('btn-live-tape');
  if (LIVE_TAPE_TIMER) {
    clearInterval(LIVE_TAPE_TIMER);
    LIVE_TAPE_TIMER = null;
    btn.textContent = 'Live prices: off';
    btn.classList.remove('active');
    setToast('Live prices stopped');
    return;
  }
  btn.textContent = 'Live prices: on';
  btn.classList.add('active');
  pollLiveQuotes();
  LIVE_TAPE_TIMER = setInterval(pollLiveQuotes, 60000);
}

async function pollLiveQuotes() {
  const picks = (STATE?.book?.equity_picks || []).filter(p => p.status === 'OPEN').map(p => p.ticker);
  const syms = Array.from(new Set(['SPY', 'QQQ', ...picks]));
  try {
    const resp = await fetch('/desk/api/quotes?tickers=' + encodeURIComponent(syms.join(',')));
    const d = await resp.json();
    const q = d.quotes || {};
    if (q.SPY) {
      const chg = q.SPY.chg_1d_pct != null ? ` ${q.SPY.chg_1d_pct>=0?'+':''}${q.SPY.chg_1d_pct.toFixed(1)}%` : '';
      setFact('tb-spy', `$${q.SPY.price.toFixed(2)}${chg}`, (q.SPY.chg_1d_pct || 0) >= 0 ? 'good' : 'bad', 'Live, fetched just now');
    }
    setToast('Live prices read at ' + new Date().toLocaleTimeString());
  } catch {}
}

const sbModeled = v => v.entry_price_context === 'Modeled option price';
let SB_RUN = 0, SB_BUSY = false, SB_AGAIN = false;
/* The sliders answer while they move: the label at once, the comparison as fast as the server can follow the hand. */
function sbLive() {
  const t = +document.getElementById('sb-tgt').value;
  document.getElementById('sb-tgt-v').textContent = (t >= 0 ? '+' : '') + t + '%';
  document.getElementById('sb-days-v').textContent = document.getElementById('sb-days').value + ' days';
  SB_AGAIN = true;
  if (!SB_BUSY) sbFollow();
}
async function sbFollow() {
  SB_BUSY = true;
  try { while (SB_AGAIN) { SB_AGAIN = false; await runSandbox(); } } finally { SB_BUSY = false; }
}
async function runSandbox() {
  const run = ++SB_RUN;
  const tk = document.getElementById('sb-tk').value.trim().toUpperCase() || 'SPY';
  const dir = document.getElementById('sb-dir').value;
  const tgt = document.getElementById('sb-tgt').value;
  const days = document.getElementById('sb-days').value;
  const risk = document.getElementById('sb-risk').value || '500';
  const acct = document.getElementById('sb-acct').value;
  const owns = document.getElementById('sb-owns').checked ? '1' : '0';
  try {
    const url = `/desk/api/express?ticker=${encodeURIComponent(tk)}&dir=${dir}&target=${tgt}&days=${days}&risk=${risk}&account=${acct}&owns=${owns}`;
    const resp = await fetch(url);
    const d = await resp.json();
    if (run !== SB_RUN) return;        // a newer run, with other settings, is on its way
    if (d.error) throw new Error(d.error);
    document.getElementById('sb-meta').textContent = d.unavailable ? d.ticker : `${d.ticker} at $${Number(d.spot||0).toFixed(2)}. Options expect about ${d.iv_pct}% movement a year.`;
    document.getElementById('sb-verdict').textContent = String(d.verdict || '').replace(/^BEST CHOICE( FOR THIS VIEW)?:/, 'Best choice for this view:').replace('HARD ABORT:', 'Walk away:');
    document.getElementById('sb-note').innerHTML = d.quote_note ? `<div class="notice">${esc(d.quote_note)}</div>` : '';
    if (d.unavailable) {
      window._SB_DATA = null; window._SB_ROWS = []; LAST_TICKET_TEXT = '';
      for (const id of ['sb-svg', 'sb-chart-read', 'sb-ticket']) { const el = document.getElementById(id); if (el) el.innerHTML = ''; }
      document.querySelector('#sb-table tbody').innerHTML = '';
      setToast(`Nothing to compare for ${d.ticker}`, 'warn');
      return;
    }
    document.getElementById('sb-svg').innerHTML = renderSandboxSVG(d);
    const rows = d.vehicles || [];
    document.querySelector('#sb-table tbody').innerHTML = rows.map((v, i) => `<tr class="clickable" onclick="showTicket(${i})">
      <td>${v.recommended ? '★ ' : ''}<b>${esc(v.vehicle)}</b><div class="muted" style="font-size:11px">${esc(v.description)}</div>${sbModeled(v) ? '<div class="warn" style="font-size:11px">Modelled price, no option quote</div>' : ''}</td>
      <td class="${v.tfsa_legal?'good':'warn'}">${v.tfsa_legal?'Allowed':'Taxable only'}</td>
      <td class="num ${v.capital_at_risk_usd > 1.05 * risk ? 'warn' : ''}"${v.capital_at_risk_usd > 1.05 * risk ? ` title="More than the ${usd(risk)} you set"` : ''}>${usd(v.capital_at_risk_usd||0)}</td>
      <td class="num">${Number(v.friction_pct_of_reward||0).toFixed(1)}%</td>
      <td class="num ${v.ev_view_net_usd>=0?'good':'bad'}">${usd(v.ev_view_net_usd||0)}</td>
      <td class="num muted">${v.pop_mkt != null ? (Number(v.pop_mkt)*100).toFixed(0) + '%' : '—'}</td>
      <td class="num">${(Number(v.pop_view||0)*100).toFixed(0)}%</td></tr>`).join('');
    window._SB_DATA = d;
    window._SB_ROWS = rows;
    const recIdx = Math.max(0, rows.findIndex(v => v.recommended));
    showTicket(recIdx);
    setToast(`${d.ticker}: ${rows.length} ways compared`);
  } catch (err) {
    if (run === SB_RUN) setToast('Could not compare: ' + whyText(err));
  }
}

function showTicket(idx) {
  const v = (window._SB_ROWS || [])[idx];
  if (!v) return;
  if (window._SB_DATA) {
    document.getElementById('sb-svg').innerHTML = renderSandboxSVG(window._SB_DATA, idx);
    const sbReadEl = document.getElementById('sb-chart-read');
    const sbRead = (window._SB_DATA.chart_reads || [])[idx] || null;
    if (sbReadEl) sbReadEl.innerHTML = sbRead ? renderChartReadCard(sbRead, { compact: true, title: 'What this chart says', factorsOpen: false }) : '';
  }
  const lines = [
    `ORDER TICKET // ${v.vehicle} (${v.tfsa_legal ? 'TFSA LEGAL' : 'TAXABLE ONLY'})`,
    `Plan: ${v.description}`,
    ...(sbModeled(v) ? ['PRICE IS MODELLED, NOT QUOTED: get a live quote before you order'] : v.entry_price_context ? [v.entry_price_context] : []),
    `Max Risk: $${Number(v.capital_at_risk_usd||0).toLocaleString()} · Friction: ${Number(v.friction_pct_of_reward||0).toFixed(1)}%`,
    ...(v.walk_away_steps && v.walk_away_steps.length ? v.walk_away_steps : [v.walk_away_label || '']),
    `Delta $: ${usd(v.delta_dollars||0)} · Theta/day: ${usd(v.theta_per_day_usd||0, 2)}`,
    ...(v.caution ? ['CAUTION: ' + v.caution] : []),
  ];
  LAST_TICKET_TEXT = lines.join('\\n');
  document.getElementById('sb-ticket').textContent = LAST_TICKET_TEXT;
}

function copyTicket() {
  if (!LAST_TICKET_TEXT) return;
  navigator.clipboard?.writeText(LAST_TICKET_TEXT).then(() => setToast('Order ticket copied!', 'good')).catch(() => setToast('Copy blocked by browser', 'warn'));
}

function renderSandboxSVG(d, vehIdx = 0) {
  const c = d.curve || {};
  const px = c.prices || [], pdf = c.pdf_norm || [];
  const vpAll = c.vehicle_payoffs || [];
  const pnl = (vpAll[vehIdx] && vpAll[vehIdx].length === px.length) ? vpAll[vehIdx] : (c.share_pnl || []);
  const vehName = ((d.vehicles || [])[vehIdx] || {}).vehicle || 'Shares';
  if (px.length < 2) return '<div class="muted">No curve data.</div>';
  const W = 560, H = 236, pL = 52, pR = 16, pT = 22, pB = 30;
  const loX = px[0], hiX = px[px.length - 1];
  const minP = Math.min(-10, ...pnl), maxP = Math.max(10, ...pnl);
  const sx = x => pL + ((x - loX) / Math.max(hiX - loX, 1e-6)) * (W - pL - pR);
  const syPdf = p => H - pB - p * (H - pT - pB) * 0.85;
  const syPnl = v => H - pB - ((v - minP) / Math.max(maxP - minP, 1e-6)) * (H - pT - pB);
  const y0N = syPnl(0);
  const y0 = y0N.toFixed(1);
  const areaPts = `${sx(loX).toFixed(1)},${H-pB} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPdf(pdf[i]).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${H-pB}`;
  const posPts = `${sx(loX).toFixed(1)},${y0} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(Math.max(0, pnl[i])).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${y0}`;
  const negPts = `${sx(loX).toFixed(1)},${y0} ` + px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(Math.min(0, pnl[i])).toFixed(1)}`).join(' ') + ` ${sx(hiX).toFixed(1)},${y0}`;
  const pnlPts = px.map((x,i) => `${sx(x).toFixed(1)},${syPnl(pnl[i]).toFixed(1)}`).join(' ');
  const xSpotN = sx(d.spot);
  const xTgtN = sx(c.target_price || d.spot);
  const xSpot = xSpotN.toFixed(1), xTgt = xTgtN.toFixed(1);
  const spotAnchor = xSpotN < pL + 48 ? 'start' : xSpotN > W - pR - 48 ? 'end' : 'middle';
  const tgtAnchor = xTgtN < pL + 56 ? 'start' : xTgtN > W - pR - 56 ? 'end' : 'middle';
  window._SB_SVG_STATE = { px, pdf, pnl, spot: Number(d.spot || 0), vehName, W, H, pL, pR, pT, pB, loX, hiX, minP, maxP };
  return `<div class="svg-legend">
      <span style="color:var(--info)"><i style="background:var(--info)"></i>${/^svi/.test(d.rnd_source || '') ? 'Where option prices put it' : 'Where usual movement would take it'}</span>
      <span style="color:var(--primary)"><i style="background:var(--primary)"></i>${esc(vehName)}: ${usd(minP)} to ${usd(maxP)}</span>
      <span class="muted" style="margin-left:auto;font-size:11px">Point at the chart for exact figures</span>
    </div><svg class="chart-svg" viewBox="0 0 ${W} ${H}" onmousemove="sbHover(event,this)" onmouseleave="sbLeave(this)">
    <polygon points="${areaPts}" fill="var(--info)" opacity="0.18"/>
    <polygon points="${posPts}" fill="var(--good)" opacity="0.13"/>
    <polygon points="${negPts}" fill="var(--bad)" opacity="0.13"/>
    <line x1="${pL}" y1="${pT}" x2="${W-pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
    <line x1="${pL}" y1="${y0}" x2="${W-pR}" y2="${y0}" stroke="var(--line-strong)" stroke-dasharray="4,3"/>
    <line x1="${pL}" y1="${H-pB}" x2="${W-pR}" y2="${H-pB}" stroke="var(--line)" stroke-opacity=".5"/>
    <line x1="${xSpot}" y1="${pT}" x2="${xSpot}" y2="${H-pB}" stroke="var(--muted)" stroke-dasharray="3,3"/>
    <line x1="${xTgt}" y1="${pT}" x2="${xTgt}" y2="${H-pB}" stroke="var(--good)" stroke-width="1.6"/>
    <polyline points="${pnlPts}" fill="none" stroke="var(--primary)" stroke-width="2.4" stroke-linejoin="round"/>
    <text x="${pL-6}" y="${pT+4}" text-anchor="end" fill="var(--good)" font-size="9.5">${usd(maxP, 0, true)}</text>
    ${y0N - pT > 14 && H - pB - y0N > 12 ? `<text x="${pL-6}" y="${(y0N+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5">$0</text>` : ''}
    <text x="${pL-6}" y="${H-pB+3}" text-anchor="end" fill="var(--bad)" font-size="9.5">${usd(minP)}</text>
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9.5">$${Number(loX).toFixed(0)}</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9.5">$${Number(hiX).toFixed(0)}</text>
    <text x="${xSpot}" y="${pT-6}" text-anchor="${spotAnchor}" fill="var(--muted)" font-size="10">Spot $${d.spot}</text>
    <text x="${xTgt}" y="${H-8}" text-anchor="${tgtAnchor}" fill="var(--good)" font-size="10">Target $${c.target_price}</text>
    <line class="sb-hx" x1="0" y1="${pT}" x2="0" y2="${H-pB}" stroke="var(--amber)" stroke-width="1" stroke-dasharray="2,2" style="display:none"/>
    <circle class="sb-hd" cx="0" cy="0" r="4" fill="var(--amber)" stroke="var(--bg)" stroke-width="1.5" style="display:none"/>
  </svg>`;
}
function sbHover(e, svg) {
  const st = window._SB_SVG_STATE;
  if (!st || !st.px.length) return;
  const r = svg.getBoundingClientRect();
  const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * st.W;
  const frac = Math.max(0, Math.min(1, (mx - st.pL) / Math.max(1, st.W - st.pL - st.pR)));
  const idx = Math.max(0, Math.min(st.px.length - 1, Math.round(frac * (st.px.length - 1))));
  const price = st.px[idx], v = st.pnl[idx], den = st.pdf[idx] || 0;
  const x = st.pL + ((price - st.loX) / Math.max(st.hiX - st.loX, 1e-6)) * (st.W - st.pL - st.pR);
  const y = st.H - st.pB - ((v - st.minP) / Math.max(st.maxP - st.minP, 1e-6)) * (st.H - st.pT - st.pB);
  const hx = svg.querySelector('.sb-hx'), hd = svg.querySelector('.sb-hd');
  if (hx) { hx.setAttribute('x1', x.toFixed(1)); hx.setAttribute('x2', x.toFixed(1)); hx.style.display = ''; }
  if (hd) { hd.setAttribute('cx', x.toFixed(1)); hd.setAttribute('cy', y.toFixed(1)); hd.style.display = ''; }
  const move = st.spot > 0 ? ((price / st.spot - 1) * 100) : 0;
  const pCol = v >= 0 ? 'var(--good)' : 'var(--bad)';
  hudTip(e, `<div class="ht-h"><span>$${Number(price).toFixed(2)}</span><span class="${move>=0?'good':'bad'}">${move>=0?'+':''}${move.toFixed(1)}%</span></div>` +
    `<div class="ht-r"><span>${esc(st.vehName)} P&amp;L</span><b style="color:${pCol}">${usd(v, 0, true)}</b></div>` +
    `<div class="ht-r"><span>Rel. Density</span><b>${(den*100).toFixed(0)}%</b></div>`);
}
function sbLeave(svg) {
  const hx = svg.querySelector('.sb-hx'), hd = svg.querySelector('.sb-hd');
  if (hx) hx.style.display = 'none';
  if (hd) hd.style.display = 'none';
  hudTip(null);
}

"""

JS_CARD_RRG_RADAR = """let _CARD_DATA = null;
let _CARD_TF = '1Y';
const _CARD_TF_DAYS = { '1M': 21, '3M': 63, '6M': 126, '1Y': 252, 'MAX': null };
/* '20d High/52w High' -> '20-day high' */
const cardLevelWords = s => String(s || '').split('/')[0].trim().replace(/(\\d+)d\\b/, '$1-day').replace(/(\\d+)w\\b/, '$1-week').toLowerCase();
const _CARD_EVENT_WORDS = { NFP: 'Jobs report', CPI: 'Inflation', FOMC: 'Fed' };
/* weekdays from the last stored close to a date; exchange holidays are not taken out */
function cardDaysTo(last, day) {
  const a = new Date(last + 'T00:00:00Z'), b = new Date(day + 'T00:00:00Z');
  if (!(b > a) || b - a > 120 * 864e5) return 0;
  let n = 0; for (let t = +a + 864e5; t <= +b; t += 864e5) { const w = new Date(t).getUTCDay(); if (w && w < 6) n++; }
  return n;
}
function cardDayAhead(last, k) {
  let t = +new Date(last + 'T00:00:00Z'), n = 0; while (n < k) { t += 864e5; const w = new Date(t).getUTCDay(); if (w && w < 6) n++; }
  return new Date(t).toISOString().slice(0, 10);
}
/* What the stock chart shows besides the close: each day's range, volume, known highs and lows, what options allow for */
function cardChartSpec(d, ph, shown) {
  const dos = d.dossier || {}, dates = ph.dates || [], close = ph.close || [], n = dates.length, last = close[n - 1], num = v => typeof v === 'number' && isFinite(v);
  if (!n || !num(last)) return {};
  const marks = [], seen = [], add = (price, label, prio) => {
    if (!num(price) || price <= 0 || seen.some(p => Math.abs(p / price - 1) < 0.0015)) return;
    seen.push(price); marks.push({ price, label, prio, shape: 'ring', tone: 'muted', detail: `${Math.abs((price / last - 1) * 100).toFixed(1)}% ${price >= last ? 'above' : 'below'} the last close; a price others watch, not tested here.` });
  };
  add(ph.high_52w, '52-week high', 50); add(ph.low_52w, '52-week low', 49);
  [...(dos.resistances || []), ...(dos.supports || [])].filter(x => x && !/ma$/.test(cardLevelWords(x.label))).forEach(x => add(x.level, cardLevelWords(x.label), 40));
  /* option prices only: with no option chain there is no range, never one made from past movement */
  const iv = num(dos.atm_iv) && dos.atm_iv > 0 && dos.chain_as_of ? dos.atm_iv / 100 : null, share = typeof window !== 'undefined' && window.innerWidth < 600 ? 0.15 : 0.33,
    bars = iv ? Math.max(3, Math.min(21, Math.ceil(shown * share))) : 0, ahead = [];
  const years = bars ? (new Date(cardDayAhead(dates[n - 1], bars)) - new Date(dates[n - 1])) / 864e5 / 365 : 0;   /* calendar time to the last day, as options are quoted */
  for (let k = 1; k <= bars; k++) {
    const s = iv * Math.sqrt(years * k / bars);
    ahead.push({ bars: k, label: 'By ' + cardDayAhead(dates[n - 1], k), lo50: last * Math.exp(-0.6745 * s), hi50: last * Math.exp(0.6745 * s), lo80: last * Math.exp(-1.2816 * s), hi80: last * Math.exp(1.2816 * s) });
  }
  const future = [], ev = /^([A-Z]+) (\\d{4}-\\d{2}-\\d{2})/.exec(dos.next_macro_event || '');
  if (dos.earnings_date) future.push({ bars: cardDaysTo(dates[n - 1], String(dos.earnings_date).slice(0, 10)), label: 'Earnings' });
  if (ev) future.push({ bars: cardDaysTo(dates[n - 1], ev[2]), label: _CARD_EVENT_WORDS[ev[1]] || ev[1] });
  return { marks, ahead, future: future.filter(f => f.bars > 0 && f.bars <= Math.max(bars, 1)), aheadWords: 'What option prices allow for',
           band: dates.map((t, i) => ({ hi: (ph.high || [])[i], lo: (ph.low || [])[i] })), volume: dates.map((t, i) => ({ value: (ph.volume || [])[i] })),
           notes: pcBigMoves(close, dates, shown) };
}
function cardChartWords(d, spec) {
  const z = (spec.ahead || [])[(spec.ahead || []).length - 1], f = v => '$' + v.toFixed(2), dos = d.dossier || {}, has = (spec.marks || []).length;
  const cap = z ? `<p class="pc-cap">Shaded area: what option prices allow for ${esc(z.label.replace(/^By/, 'by'))}. Half the time <b>${f(z.lo50)} to ${f(z.hi50)}</b>, 4 times in 5 <b>${f(z.lo80)} to ${f(z.hi80)}</b>. This is a price other traders pay, not a forecast, and it does not say which way. From 2016 to 2026, SPY options priced a week about 1.3 times as wide as what then happened. Option prices from ${esc(dos.chain_as_of)}.</p>`
    : '<p class="pc-cap">No range ahead is drawn, because there are no stored option prices for this ticker.</p>';
  const key = [['line', 'var(--amber)', 'Daily close'], ['shade', 'var(--amber)', "Each day's high to low"], ['line', 'var(--ink)', '50-day average'], ['line', 'var(--muted)', '200-day average']];
  if (has) key.push(['ring', 'var(--muted)', 'Highs and lows others watch (not tested here)']);
  return cap + pcKey(key) + '<p class="pc-cap">Point at the chart to read any day or level. Drag to move, scroll to zoom. A bright volume bar is at least twice the usual.</p>';
}
function setCardTimeframe(tf) {
  const d = _CARD_DATA;
  if (!d) return;
  const key = (tf in _CARD_TF_DAYS) ? tf : '1Y';
  _CARD_TF = key;
  const tk = String(d.ticker || '').toUpperCase();
  const bar = document.getElementById('c-tf-bar');
  if (bar) {
    bar.querySelectorAll('button[data-card-tf]').forEach(b => {
      const on = b.getAttribute('data-card-tf') === key;
      b.classList.toggle('active', on);
      b.setAttribute('aria-pressed', on ? 'true' : 'false');
    });
  }
  const ph = d.price_history;
  const allDates = (ph && Array.isArray(ph.dates)) ? ph.dates : [];
  const allCloses = (ph && Array.isArray(ph.close)) ? ph.close : [];
  const allS50 = (ph && Array.isArray(ph.sma50)) ? ph.sma50 : [];
  const allS200 = (ph && Array.isArray(ph.sma200)) ? ph.sma200 : [];
  const lim = _CARD_TF_DAYS[key], n = allDates.length, shown = lim == null ? n : Math.min(lim, n);
  const spec = cardChartSpec(d, ph || {}, shown);
  pcMount('c-px', 'card:' + tk, {
    kind: 'line',
    name: 'Close',
    height: 400,
    fmt: v => '$' + Number(v).toFixed(2),
    label: tk + ' ' + key + ' adjusted daily close with daily range, volume and the 50- and 200-day averages',
    empty: 'No price history in local OHLCV cache for ' + tk + '.',
    data: allDates.map((t, i) => ({ time: t, value: allCloses[i] })),
    initialBars: shown < n ? shown : 0,
    overlays: [['50-day average', 'ink', allS50], ['200-day average', 'muted', allS200]].filter(o => o[2].some(v => v != null && isFinite(v)))
      .map(([name, tone, vals]) => ({ name, tone, data: allDates.map((t, i) => ({ time: t, value: vals[i] })) })),
    ...spec,
  });
  const legEl = document.getElementById('c-px-key');
  if (legEl) legEl.innerHTML = cardChartWords(d, spec);
  if (typeof pcZoom === 'function') pcZoom('card:' + tk, lim == null ? 'fit' : 'initial');
  const readEl = document.getElementById('c-chart-read');
  const read = (d.chart_reads || {})[key] || (d.chart_reads || {})['1Y'] || null;
  if (readEl) {
    const acts = `<button type="button" class="btn good-btn" onclick="stageActiveCardStock()">Stage Shares</button>` +
      `<button type="button" class="btn go" onclick="document.getElementById('sb-tk').value='${esc(tk)}';showTab('sandbox');runSandbox()">Open in Payoff</button>` +
      `<button type="button" class="btn" onclick="openWebChainFromScan('${esc(tk)}','');showTab('options')">See the option chain</button>`;
    readEl.innerHTML = read ? renderChartReadCard(read, {
      title: 'Personalized Chart Read',
      activeIv: key,
      tfAttr: 'data-card-tf',
      actionsHtml: acts,
      factorsOpen: true,
    }) : '';
    readEl.querySelectorAll('[data-card-tf]').forEach(btn => {
      btn.onclick = () => setCardTimeframe(btn.getAttribute('data-card-tf'));
    });
  }
  syncPickChartReadBadge();
}
function stageActiveCardStock() {
  const d = _CARD_DATA;
  if (!d) return;
  const spot = Number(d.dossier?.spot || (d.price_history?.close || []).slice(-1)[0] || 0);
  const read = (d.chart_reads || {})[_CARD_TF] || (d.chart_reads || {})['1Y'] || null;
  openStageTicket({
    asset_type: 'stock',
    ticker: d.ticker,
    strategy: 'TFSA Shares',
    spot,
    price: spot,
    stop_price: spot > 0 ? Number((spot * 0.93).toFixed(2)) : null,
    tfsa_legal: true,
    chart_read_stance: read ? (read.stance || '') : '',
    chart_read_interval: read ? (read.interval_label || _CARD_TF) : _CARD_TF,
    chart_read_tone: read ? (read.stance_tone || 'info') : 'info',
  });
}
async function openCard(ticker) {
  const seq = ++_cardSeq;
  showTab('card');
  document.getElementById('c-title').innerHTML = `Ticker card: ${esc(ticker)}`;
  document.getElementById('c-body').innerHTML = `<div class="card"><h3><span>Price</span></h3>${pcSkeleton(400, 'Loading ' + ticker + '…')}</div>`;
  try {
    const resp = await fetch('/desk/api/card/' + encodeURIComponent(ticker));
    const d = await resp.json();
    if (seq !== _cardSeq) return;
    _CARD_DATA = d;
    const tk = String(d.ticker || ticker).toUpperCase();
    const dos = d.dossier || {};
    const prem = d.premortem || {};
    const risks = (prem.kill_switches || []).map(x => `<li class="warn">${esc(x)}</li>`).join('');
    const flags = (dos.risk_flags || []).map(f => `<span class="pill bad">${esc(f)}</span>`).join(' ');
    const tfBtns = ['1M', '3M', '6M', '1Y', 'MAX'].map(k =>
      `<button type="button" class="btn${k === '1Y' ? ' active' : ''}" data-card-tf="${k}" aria-pressed="${k === '1Y' ? 'true' : 'false'}" onclick="setCardTimeframe('${k}')">${k}</button>`
    ).join('');
    document.getElementById('c-body').innerHTML = `
      <div class="grid">
        <div class="c12">${sidesStrip(d.both_sides, 'c-sides')}</div>
        <div class="card c12">
          <h3>
            <span>Price <span class="muted">adjusted for splits and dividends</span></span>
            <span id="c-tf-bar" class="btn-pair" role="group" aria-label="Chart timeframe">${tfBtns}</span>
          </h3>
          <div id="c-px"></div>
          <div id="c-px-key"></div>
          <div id="c-chart-read"></div>
          <p class="muted" style="font-size:11.5px;margin:6px 0 0">Closes from local OHLCV cache are split- and dividend-adjusted (do not compare directly against option strikes; no strikes are drawn). Averages stay blank until 50 or 200 sessions exist.</p>
        </div>
        ${d.both_sides ? `<div class="card c12" id="c-sides">${sidesPanel(d.both_sides)}</div>` : ''}
        <div class="card c6">
          <h3>The answer, and how to trade it <button class="btn" onclick="document.getElementById('sb-tk').value='${esc(ticker)}';showTab('sandbox');runSandbox()">Open in Payoff</button></h3>
          <p><span class="pill ${d.verdict_style === 'green' ? 'good' : d.verdict_style === 'red' ? 'bad' : 'warn'}">${esc(d.verdict)}</span>
          <b>${esc(ticker)}</b> $${Number(dos.spot || 0).toFixed(2)} ${flags}</p>
          <ul>${(d.reasons || []).map(r => `<li>${esc(r)}</li>`).join('')}${(d.warnings || []).map(w => `<li class="warn">⚠ ${esc(w)}</li>`).join('')}</ul>
          <p class="muted">Trend vs 200d: ${dos.dist_sma200_pct ?? '—'}% · 12-1m: ${dos.mom_12_1_pct ?? '—'}% · RSI(2): ${dos.rsi_2 ?? '—'} · ATM IV: ${dos.atm_iv ?? '—'}%</p>
        </div>
        <div class="card c6">
          <h3>Pre-Mortem Devil's Advocate</h3>
          <p class="muted">${esc(prem.summary || 'Deterministic pre-trade risk check.')}</p>
          <ul>${risks || '<li class="good">No immediate deterministic red flags.</li>'}</ul>
        </div>
      </div>`;
    setCardTimeframe('1Y');
  } catch (err) {
    if (seq !== _cardSeq) return;
    document.getElementById('c-body').innerHTML = `<span class="bad">Could not load this card: ${esc(whyText(err))}</span>`;
  }
}

function renderRRG(rows) {
  const pts = (rows || []).filter(r => r.rs_63d_pct != null && r.rs_21d_pct != null).map(r => {
    const x = Number(r.rs_63d_pct);
    const y = Number(r.rs_21d_pct) - Number(r.rs_63d_pct) / 3.0;
    const rawTrail = Array.isArray(r.rrg_trail) ? r.rrg_trail.filter(p => Array.isArray(p) && p.length >= 2 && isFinite(Number(p[0])) && isFinite(Number(p[1]))) : [];
    const trail = rawTrail.length >= 2 ? rawTrail.map(p => [Number(p[0]), Number(p[1])]) : [[x, y]];
    return {
      etf: r.etf, name: r.name || '', posture: r.posture || '',
      weight: Number(r.weight || 0), rs21: Number(r.rs_21d_pct), rs63: x,
      pct200: r.pct_above_200d, x, y, trail,
      core: Number(r.weight || 0) > 0, avoid: r.posture === 'AVOID',
    };
  });
  if (!pts.length) return '<div class="muted">No sector RS data.</div>';
  window._RRG_PTS = pts;
  const W = 560, H = 330, pL = 40, pR = 20, pT = 22, pB = 28;
  const allX = pts.flatMap(p => [p.x, ...p.trail.map(t => t[0])]);
  const allY = pts.flatMap(p => [p.y, ...p.trail.map(t => t[1])]);
  const maxX = Math.max(5, ...allX.map(Math.abs)) * 1.15;
  const maxY = Math.max(3, ...allY.map(Math.abs)) * 1.15;
  const sx = x => pL + ((x + maxX) / (2 * maxX)) * (W - pL - pR);
  const sy = y => pT + ((maxY - y) / (2 * maxY)) * (H - pT - pB);
  const mx = sx(0), my = sy(0);
  const tails = pts.map(p => {
    if (p.trail.length < 2) return '';
    const col = p.core ? 'var(--good)' : (p.avoid ? 'var(--bad)' : 'var(--primary)');
    let segs = '';
    for (let i = 1; i < p.trail.length; i++) {
      const frac = i / (p.trail.length - 1);
      const sw = (0.9 + frac * (p.core ? 2.1 : 1.4)).toFixed(2);
      const op = (0.18 + frac * 0.64).toFixed(2);
      const [x0, y0] = p.trail[i - 1], [x1, y1] = p.trail[i];
      segs += `<line x1="${sx(x0).toFixed(1)}" y1="${sy(y0).toFixed(1)}" x2="${sx(x1).toFixed(1)}" y2="${sy(y1).toFixed(1)}" stroke="${col}" stroke-width="${sw}" stroke-opacity="${op}" stroke-linecap="round"/>`;
      if (i < p.trail.length - 1) {
        segs += `<circle cx="${sx(x1).toFixed(1)}" cy="${sy(y1).toFixed(1)}" r="1.7" fill="${col}" fill-opacity="${op}"/>`;
      }
    }
    return segs;
  }).join('');
  const placed = pts.map((p, idx) => {
    const cxN = sx(p.x), cyN = sy(p.y);
    const w = (p.core ? 10 : 0) + String(p.etf || '').length * 6.8 + 4;
    const flip = cxN > W - pR - w - 14;
    return { p, idx, cxN, cyN, w, flip, lx: flip ? cxN - 9 : cxN + 9, ly: cyN + 3.5 };
  });
  // For tightly clustered dots, alternate left/right side if room allows so fewer labels stack vertically
  const byY = placed.slice().sort((a, b) => a.cyN - b.cyN);
  for (let i = 1; i < byY.length; i++) {
    const prev = byY[i - 1], cur = byY[i];
    if (Math.abs(prev.cxN - cur.cxN) < 34 && Math.abs(prev.cyN - cur.cyN) < 16 && prev.flip === cur.flip) {
      const canFlipLeft = cur.cxN - 9 - cur.w > pL + 4;
      const canFlipRight = cur.cxN + 9 + cur.w < W - pR - 4;
      if (!cur.flip && canFlipLeft) { cur.flip = true; cur.lx = cur.cxN - 9; }
      else if (cur.flip && canFlipRight) { cur.flip = false; cur.lx = cur.cxN + 9; }
    }
  }
  const boxOf = o => ({
    x0: (o.flip ? o.lx - o.w : o.lx) - 2,
    x1: (o.flip ? o.lx : o.lx + o.w) + 2,
    y0: o.ly - 10,
    y1: o.ly + 3.5,
  });
  const yMinL = pT + 22, yMaxL = H - pB - 16;
  for (let pass = 0; pass < 18; pass++) {
    let moved = false;
    for (let i = 0; i < placed.length; i++) {
      for (let j = i + 1; j < placed.length; j++) {
        const a = placed[i], b = placed[j];
        const ba = boxOf(a), bb = boxOf(b);
        const ox = Math.min(ba.x1, bb.x1) - Math.max(ba.x0, bb.x0);
        const oy = Math.min(ba.y1, bb.y1) - Math.max(ba.y0, bb.y0);
        if (ox > 0 && oy > 0) {
          const push = oy / 2 + 0.8;
          if (a.ly <= b.ly) { a.ly -= push; b.ly += push; }
          else { a.ly += push; b.ly -= push; }
          a.ly = Math.max(yMinL, Math.min(yMaxL, a.ly));
          b.ly = Math.max(yMinL, Math.min(yMaxL, b.ly));
          moved = true;
        }
      }
    }
    if (!moved) break;
  }
  const dots = placed.map(o => {
    const p = o.p, idx = o.idx;
    const cx = o.cxN.toFixed(1), cy = o.cyN.toFixed(1);
    const col = p.core ? 'var(--good)' : (p.avoid ? 'var(--bad)' : 'var(--primary)');
    const r = p.core ? 6.2 : 4.2;
    const halo = p.core ? `<circle cx="${cx}" cy="${cy}" r="10.5" fill="${col}" fill-opacity="0.18"/>` : '';
    const leader = Math.abs(o.ly - (o.cyN + 3.5)) > 5
      ? `<line x1="${cx}" y1="${cy}" x2="${o.lx.toFixed(1)}" y2="${(o.ly - 3).toFixed(1)}" stroke="${col}" stroke-opacity="0.45" stroke-width="0.8"/>` : '';
    return `<g style="cursor:pointer" onclick="openCard('${esc(p.etf)}')" onmousemove="rrgTip(event,${idx})" onmouseleave="hudTip(null)">
      ${halo}${leader}
      <circle cx="${cx}" cy="${cy}" r="12" fill="transparent"/>
      <circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" stroke="var(--bg)" stroke-width="1.5"/>
      <text x="${o.lx.toFixed(1)}" y="${o.ly.toFixed(1)}" text-anchor="${o.flip ? 'end' : 'start'}" fill="${col}" font-size="10" font-weight="${p.core?800:500}">${p.core?'★':''}${esc(p.etf)}</text>
    </g>`;
  }).join('');
  return `<div class="svg-legend"><span class="muted">5-week comet tails point toward current rotation</span><span class="muted" style="margin-left:auto">Hover dot for details · Click for card</span></div><svg viewBox="0 0 ${W} ${H}">
    <rect x="${mx}" y="${pT}" width="${W-pR-mx}" height="${my-pT}" fill="var(--good)" opacity="0.06"/>
    <rect x="${pL}" y="${pT}" width="${mx-pL}" height="${my-pT}" fill="var(--warn)" opacity="0.04"/>
    <rect x="${pL}" y="${my}" width="${mx-pL}" height="${H-pB-my}" fill="var(--bad)" opacity="0.06"/>
    <line x1="${pL}" y1="${my}" x2="${W-pR}" y2="${my}" stroke="var(--border)" stroke-dasharray="4,3"/>
    <line x1="${mx}" y1="${pT}" x2="${mx}" y2="${H-pB}" stroke="var(--border)" stroke-dasharray="4,3"/>
    <rect x="${pL}" y="${pT}" width="${W-pL-pR}" height="${H-pT-pB}" fill="none" stroke="var(--line)" stroke-opacity=".55"/>
    <text x="${W-pR-6}" y="${pT+14}" text-anchor="end" fill="var(--good)" font-size="10" font-weight="700">LEADING ↗</text>
    <text x="${pL+6}" y="${pT+14}" fill="var(--warn)" font-size="10" font-weight="700">↖ IMPROVING</text>
    <text x="${pL+6}" y="${H-pB-6}" fill="var(--bad)" font-size="10" font-weight="700">↙ LAGGING</text>
    <text x="${W-pR-6}" y="${H-pB-6}" text-anchor="end" fill="var(--muted)" font-size="10" font-weight="700">WEAKENING ↘</text>
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9">-${maxX.toFixed(0)}%</text>
    <text x="${mx}" y="${H-8}" text-anchor="middle" fill="var(--muted)" font-size="9">RS 3m (0%)</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9">+${maxX.toFixed(0)}%</text>
    <text x="${pL-5}" y="${pT+8}" text-anchor="end" fill="var(--muted)" font-size="9">+${maxY.toFixed(0)}</text>
    <text x="${pL-5}" y="${H-pB}" text-anchor="end" fill="var(--muted)" font-size="9">-${maxY.toFixed(0)}</text>
    ${tails}
    ${dots}
  </svg>`;
}
function rrgTip(e, idx) {
  const p = (window._RRG_PTS || [])[idx];
  if (!p) return;
  const q = p.x >= 0 ? (p.y >= 0 ? 'LEADING' : 'WEAKENING') : (p.y >= 0 ? 'IMPROVING' : 'LAGGING');
  const qCol = q === 'LEADING' ? 'var(--good)' : (q === 'LAGGING' ? 'var(--bad)' : 'var(--warn)');
  hudTip(e, `<div class="ht-h"><span>${esc(p.etf)} · ${esc(p.name)}</span><span style="color:${qCol}">${q}</span></div>` +
    `<div class="ht-r"><span>Posture / Core</span><b>${esc(p.posture)} · ${(p.weight*100).toFixed(0)}%</b></div>` +
    `<div class="ht-r"><span>RS 1m / 3m</span><b>${p.rs21>=0?'+':''}${p.rs21.toFixed(1)}% / ${p.rs63>=0?'+':''}${p.rs63.toFixed(1)}%</b></div>` +
    `<div class="ht-r"><span>Acceleration</span><b>${p.y>=0?'+':''}${p.y.toFixed(1)}</b></div>` +
    `<div class="ht-r"><span>Breadth &gt;200d</span><b>${p.pct200!=null?Number(p.pct200).toFixed(0)+'%':'—'}</b></div>`);
}

function renderGhostSVG(race) {
  const spy = race?.spy || [], vm = race?.vm_outlook_sgov || [], real = race?.real_book || [], dates = race?.dates || [];
  if (spy.length < 2) return '<div class="muted">No OHLCV history available for Ghost Race.</div>';
  const W = 940, H = 236, pL = 50, pR = 16, pT = 16, pB = 28;
  const all = [...spy, ...vm, ...real];
  const lo = Math.min(...all) - 1, hi = Math.max(...all) + 1;
  const sx = i => pL + (i / Math.max(spy.length - 1, 1)) * (W - pL - pR);
  const sy = v => pT + ((hi - v) / Math.max(hi - lo, 1e-6)) * (H - pT - pB);
  const poly = arr => arr.map((v, i) => `${sx(i).toFixed(1)},${sy(v).toFixed(1)}`).join(' ');
  const vmTo = String(race.vm_through || '').slice(0, 10);
  const vmArea = vm.length < 2 ? '' : `${sx(0).toFixed(1)},${(H-pB).toFixed(1)} ${poly(vm)} ${sx(vm.length-1).toFixed(1)},${(H-pB).toFixed(1)}`;
  const y100 = sy(100);
  const yTicks = [hi, 100, lo].filter((v, i, a) => i === 0 || Math.abs(v - a[i-1]) > (hi - lo) * 0.14);
  const d0 = String(dates[0] || '').slice(0, 10);
  const dMid = String(dates[Math.floor(dates.length / 2)] || '').slice(0, 10);
  const d1 = String(dates[dates.length - 1] || '').slice(0, 10);
  window._GHOST_RACE = { spy, vm, real, dates, W, H, pL, pR, pT, pB, lo, hi };
  return `<div class="svg-legend">
      <span style="color:var(--primary);font-weight:700"><i style="background:var(--primary)"></i>VM_OUTLOOK+SGOV ${race.vm_ret_pct == null ? 'locked' : `${race.vm_ret_pct >= 0 ? '+' : ''}${race.vm_ret_pct}% (+${race.vm_cash_only_boost_pct}% T-bill)`}${vmTo ? ` to ${esc(vmTo)}, SPY ${race.spy_ret_at_vm_end_pct >= 0 ? '+' : ''}${race.spy_ret_at_vm_end_pct}% by then` : ''}</span>
      <span style="color:var(--muted)"><i style="background:var(--muted)"></i>SPY ${race.spy_ret_pct >= 0 ? '+' : ''}${race.spy_ret_pct}%</span>
      <span style="color:var(--good)"><i style="background:var(--good)"></i>Real Book ${race.real_ret_pct == null ? '— (log picks to race)' : (race.real_ret_pct >= 0 ? '+' : '') + race.real_ret_pct + '%'}</span>
      <span class="muted" style="margin-left:auto;font-size:11px" title="The sleeve's returns after this date are a locked forward read (docs/CORE_SLEEVE_STOP_RULES.md).">Sleeve line stops where its locked read starts. Hover to scrub</span>
    </div><svg class="chart-svg" viewBox="0 0 ${W} ${H}" onmousemove="ghostHover(event,this)" onmouseleave="ghostLeave(this)">
    <defs><linearGradient id="ghVmGrad" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="var(--primary)" stop-opacity="0.22"/><stop offset="100%" stop-color="var(--primary)" stop-opacity="0.01"/></linearGradient></defs>
    ${yTicks.map(v => {
      const yy = sy(v).toFixed(1);
      const pct = v - 100;
      const lbl = (pct >= 0 ? '+' : '') + pct.toFixed(0) + '%';
      return `<line x1="${pL}" y1="${yy}" x2="${W-pR}" y2="${yy}" stroke="var(--line)" stroke-opacity="${Math.abs(v-100)<0.1?'.8':'.35'}" stroke-dasharray="4,4"/><text x="${pL-6}" y="${(sy(v)+3).toFixed(1)}" text-anchor="end" fill="var(--muted)" font-size="9.5">${lbl}</text>`;
    }).join('')}
    <line x1="${pL}" y1="${y100.toFixed(1)}" x2="${W-pR}" y2="${y100.toFixed(1)}" stroke="var(--border)" stroke-dasharray="4,4"/>
    ${vmArea ? `<polygon points="${vmArea}" fill="url(#ghVmGrad)"/>` : ''}
    <polyline points="${poly(spy)}" fill="none" stroke="var(--muted)" stroke-width="1.6" stroke-dasharray="4,3"/>
    ${vmArea ? `<polyline points="${poly(vm)}" fill="none" stroke="var(--primary)" stroke-width="2.4" stroke-linejoin="round"/>` : ''}
    ${real.length >= 2 ? `<polyline points="${poly(real)}" fill="none" stroke="var(--good)" stroke-width="2.2" stroke-linejoin="round"/>` : ''}
    <text x="${pL}" y="${H-8}" text-anchor="start" fill="var(--muted)" font-size="9.5">${esc(d0)}</text>
    <text x="${((pL+W-pR)/2).toFixed(1)}" y="${H-8}" text-anchor="middle" fill="var(--muted)" font-size="9.5">${esc(dMid)}</text>
    <text x="${W-pR}" y="${H-8}" text-anchor="end" fill="var(--muted)" font-size="9.5">${esc(d1)}</text>
    <line class="gh-x" x1="0" y1="${pT}" x2="0" y2="${H-pB}" stroke="var(--amber)" stroke-width="1" stroke-dasharray="2,2" style="display:none"/>
    <circle class="gh-dv" cx="0" cy="0" r="3.8" fill="var(--primary)" stroke="var(--bg)" stroke-width="1.4" style="display:none"/>
    <circle class="gh-ds" cx="0" cy="0" r="3.2" fill="var(--muted)" stroke="var(--bg)" stroke-width="1.2" style="display:none"/>
  </svg>`;
}
function ghostHover(e, svg) {
  const g = window._GHOST_RACE;
  if (!g || g.spy.length < 2) return;
  const r = svg.getBoundingClientRect();
  const mx = ((e.clientX - r.left) / Math.max(1, r.width)) * g.W;
  const frac = Math.max(0, Math.min(1, (mx - g.pL) / Math.max(1, g.W - g.pL - g.pR)));
  const i = Math.max(0, Math.min(g.spy.length - 1, Math.round(frac * (g.spy.length - 1))));
  const sx = g.pL + (i / Math.max(g.spy.length - 1, 1)) * (g.W - g.pL - g.pR);
  const sy = v => g.pT + ((g.hi - v) / Math.max(g.hi - g.lo, 1e-6)) * (g.H - g.pT - g.pB);
  const vVm = g.vm[i], vSpy = g.spy[i], vReal = g.real[i];
  const lx = svg.querySelector('.gh-x'), dv = svg.querySelector('.gh-dv'), ds = svg.querySelector('.gh-ds');
  if (lx) { lx.setAttribute('x1', sx.toFixed(1)); lx.setAttribute('x2', sx.toFixed(1)); lx.style.display = ''; }
  if (dv) { if (vVm != null) { dv.setAttribute('cx', sx.toFixed(1)); dv.setAttribute('cy', sy(vVm).toFixed(1)); dv.style.display = ''; } else dv.style.display = 'none'; }
  if (ds && vSpy != null) { ds.setAttribute('cx', sx.toFixed(1)); ds.setAttribute('cy', sy(vSpy).toFixed(1)); ds.style.display = ''; }
  const fmtR = v => v == null ? '—' : ((v - 100 >= 0 ? '+' : '') + (v - 100).toFixed(1) + '%');
  const alpha = (vVm != null && vSpy != null) ? (vVm - vSpy) : null;
  hudTip(e, `<div class="ht-h"><span>${esc(String(g.dates[i] || 'Day ' + (i+1)).slice(0, 10))}</span><span class="muted">Base = 100</span></div>` +
    `<div class="ht-r"><span>VM+SGOV</span><b style="color:var(--primary)">${vVm == null ? 'locked read' : fmtR(vVm)}</b></div>` +
    `<div class="ht-r"><span>SPY</span><b>${fmtR(vSpy)}</b></div>` +
    (alpha != null ? `<div class="ht-r"><span>Alpha vs SPY</span><b style="color:${alpha>=0?'var(--good)':'var(--bad)'}">${alpha>=0?'+':''}${alpha.toFixed(1)}%</b></div>` : '') +
    (vReal != null ? `<div class="ht-r"><span>Real Book</span><b style="color:var(--good)">${fmtR(vReal)}</b></div>` : ''));
}
function ghostLeave(svg) {
  svg.querySelectorAll('.gh-x,.gh-dv,.gh-ds').forEach(el => { el.style.display = 'none'; });
  hudTip(null);
}

let RADAR_TIER = 'ALL';

function setRadarTier(tier) {
  RADAR_TIER = tier;
  ['ALL', 'VALIDATED', 'LEAD', 'WATCHLIST'].forEach(t => {
    const el = document.getElementById('rt-' + t);
    if (el) el.classList.toggle('active', t === tier);
  });
  renderRadarTable();
}

function toggleRadarDiversify() {
  RADAR_DIVERSIFY = !RADAR_DIVERSIFY;
  const btn = document.getElementById('btn-radar-div');
  if (btn) {
    btn.textContent = 'One per sector: ' + (RADAR_DIVERSIFY ? 'on' : 'off');
    btn.classList.toggle('active', RADAR_DIVERSIFY);
  }
  renderRadarTable();
}

function renderRadarTable() {
  const allOpps = (STATE?.snapshot?.opportunities || []).slice();
  const tierCounts = { ALL: allOpps.length, VALIDATED: 0, LEAD: 0, WATCHLIST: 0 };
  allOpps.forEach(o => {
    const t = String(o.evidence_tier || '').toUpperCase();
    if (t in tierCounts) tierCounts[t] += 1;
  });
  const tierLabels = { ALL: 'All', VALIDATED: 'Validated', LEAD: 'Lead', WATCHLIST: 'Watchlist' };
  Object.entries(tierLabels).forEach(([k, lbl]) => {
    const el = document.getElementById('rt-' + k);
    if (el) el.textContent = `${lbl} (${tierCounts[k] || 0})`;
  });
  let opps = RADAR_TIER === 'ALL' ? allOpps : allOpps.filter(o => String(o.evidence_tier || '').toUpperCase() === RADAR_TIER);
  if (RADAR_DIVERSIFY) {
    const seenTk = new Set();
    const seenPb = {};
    opps = opps.filter(o => {
      const tk = String(o.ticker || '');
      const pb = String(o.playbook_id || o.playbook_label || '');
      if (seenTk.has(tk)) return false;
      seenPb[pb] = (seenPb[pb] || 0) + 1;
      if (seenPb[pb] > 3) return false;
      seenTk.add(tk);
      return true;
    });
  }
  window._RADAR_VIEW = opps;
  const maxConf = Math.max(3, ...opps.map(o => Number(o.confluence_count || 0)));
  document.querySelector('#t-radar tbody').innerHTML = opps.map((o, idx) => {
    const cf = Number(o.confluence_count || 0);
    const cfPct = Math.min(100, Math.round((cf / maxConf) * 100));
    const costStr = String(o.friction_label || '—');
    const costMatch = costStr.match(/([0-9]+(?:\\.[0-9]+)?)\\s*%/);
    const costPct = costMatch ? parseFloat(costMatch[1]) : null;
    const costCls = costPct == null ? '' : (costPct <= 12 ? 'good' : costPct <= 22 ? 'warn' : 'bad');
    const flagsHtml = (o.risk_flags || []).length
      ? `<div class="tag-wrap">${(o.risk_flags || []).map(f => `<span class="mtag warn">${esc(f)}</span>`).join('')}</div>`
      : '<span class="muted">—</span>';
    return `<tr class="clickable" onclick="openCard('${esc(o.ticker)}')">
    <td><span class="pill ${o.evidence_tier==='VALIDATED'?'good':o.evidence_tier==='LEAD'?'info':'warn'}">${esc(o.evidence_tier)}</span></td>
    <td><span class="tk-sym">${esc(o.ticker)}</span></td><td>${esc(o.playbook_label)}</td>
    <td class="${o.direction==='LONG'?'good':o.direction==='SHORT'?'bad':'muted'}">${esc(o.direction)}</td>
    <td class="num cbar" style="--p:${cfPct}%;--cbar-c:var(--amber)">${cf}</td>
    <td class="num ${costCls}">${esc(costStr)}</td>
    <td>${flagsHtml}</td><td>${esc(o.setup_summary)}</td>
    <td><button class="btn good-btn" onclick="event.stopPropagation();stageRadarOpp(${idx})">Stage</button></td></tr>`;
  }).join('') || '<tr><td colspan="9" class="muted">No radar setups right now.</td></tr>';
}

function stageRadarOpp(idx) {
  const o = (window._RADAR_VIEW || [])[idx];
  if (!o) return;
  const ex = o.extra || {};
  const isOpt = Boolean(ex.short_strike || String(o.playbook_id || '').includes('spread') || String(o.playbook_label || '').toLowerCase().includes('spread'));
  if (isOpt) {
    openStageTicket({
      asset_type: 'option',
      stored_quote: true,
      ticker: o.ticker,
      strategy: o.playbook_label || 'Bull Put',
      direction: o.direction || '',
      spot: Number(ex.spot || 0),
      is_credit: true,
      tfsa_legal: false,
      ...creditQuote(ex.credit_mid, ex.credit_cross),
      max_risk_usd: Number(ex.max_risk_usd || 0),
      expiration: ex.expiration || '',
      strike: ex.short_strike ?? null,
      long_strike: ex.long_strike ?? null,
      opt_type: String(o.playbook_label || '').toLowerCase().includes('call') ? 'call' : 'put',
      strikes_label: ex.short_strike != null ? `${ex.short_strike}/${ex.long_strike}` : '',
      iv: ex.short_iv ?? ex.iv ?? ex.atm_iv ?? null,
    });
  } else {
    const px = Number(ex.spot || ex.price || ex.last || 0);
    const stopPx = ex.stop_price != null ? Number(ex.stop_price) : (px > 0 ? Number((px * 0.93).toFixed(2)) : null);
    openStageTicket({
      asset_type: 'stock',
      ticker: o.ticker,
      strategy: o.playbook_label || 'Shares',
      spot: px,
      price: px,
      stop_price: stopPx,
      tfsa_legal: true,
    });
  }
}

function stageLiveEtf(idx) {
  const o = (window._LIVE_ETF_OPPS || [])[idx];
  if (!o) return;
  const ex = o.extra || {};
  openStageTicket({
    asset_type: 'option',
    ticker: o.ticker,
    strategy: o.playbook_label || 'O1 Bull Put',
    direction: o.direction || '',
    spot: Number(ex.spot || 0),
    is_credit: true,
    tfsa_legal: false,
    ...creditQuote(ex.credit_mid, ex.credit_cross),
    max_risk_usd: Number(ex.max_risk_usd || 0),
    expiration: ex.expiration || '',
    strike: ex.short_strike ?? null,
    long_strike: ex.long_strike ?? null,
    opt_type: String(o.playbook_label || '').toLowerCase().includes('call') ? 'call' : 'put',
    strikes_label: `${ex.short_strike ?? ''}/${ex.long_strike ?? ''}`,
    iv: ex.short_iv ?? ex.iv ?? ex.atm_iv ?? null,
  });
}

function stageBestActionDte(idx) {
  const r = (STATE?.best_action?.dte_rows || [])[idx];
  if (!r || !r.ticker) return;
  openStageTicket({
    asset_type: 'option',
    ticker: r.ticker,
    strategy: r.bucket_key === '60_120D' ? 'O1 Bull Put' : 'Bull Put',
    stored_quote: /^archive:/.test(r.quote_source || ''), quote_day: (r.quote_source || '').replace(/^archive:/, ''),
    is_credit: true,
    tfsa_legal: false,
    ...creditQuote(r.credit_mid, r.credit_cross),
    max_risk_usd: Number(r.max_risk_usd || 0),
    expiration: r.expiration || '',
    strikes_label: r.strikes || '',
  });
}

"""

JS_DISCOVER = """// ── [9] BROAD MARKET DISCOVERY (11 Evidence Lenses + 800+ Stock/ETF Screener) ──
let DISCOVER_DATA = null;
let BROAD_PRESET = 'all';
let BROAD_LIMIT = 150;
let ACTIVE_LENS = 'ALL';

function showDiscSub(sub) {
  document.getElementById('disc-pane-screen').style.display = sub === 'screen' ? 'block' : 'none';
  document.getElementById('disc-pane-lenses').style.display = sub === 'lenses' ? 'block' : 'none';
  document.getElementById('disc-btn-screen').classList.toggle('active', sub === 'screen');
  document.getElementById('disc-btn-lenses').classList.toggle('active', sub === 'lenses');
}

async function loadDiscover(force = false) {
  if (DISCOVER_DATA && !force) { renderBroadScreener(); renderDiscoverLenses(); return; }
  if (BUSY_OPS.discover) { setToast('Discover is already loading'); return; }
  BUSY_OPS.discover = true;
  setToast('Loading every tracked stock…');
  try {
    DISCOVER_DATA = await apiFetch('/desk/api/discover');
    const u = DISCOVER_DATA.universe_stats || {};
    const hotPreview = (u.hotlist_tickers || []).slice(0, 12).join(', ');
    document.getElementById('d-uni-banner').innerHTML =
      `<b>Stored prices:</b> ${u.ohlcv_count || 0} tickers (target ${u.expanded_target_count || 800}) · <b>Screened (liquid):</b> ${DISCOVER_DATA.screener_count || 0}` +
      ` · <b>Archived Options:</b> ${u.archived_chains_count || 0} (Broad list: ${u.broad_options_count || 190})` +
      ` · <b>OCC Universe:</b> ${(u.occ_symbols_count || 0).toLocaleString()} syms` +
      ` · <b>Dynamic Flow Hotlist (${u.hotlist_count || 0}):</b> <span class="warn">${esc(hotPreview || 'click Update options data')}</span>`;
    renderBroadScreener();
    renderDiscoverLenses();
    setToast(`${DISCOVER_DATA.screener_count || 0} stocks and funds ready`);
  } catch (err) {
    setToast('Could not load Discover: ' + whyText(err));
  } finally {
    BUSY_OPS.discover = false;
  }
}

/* What each tag in the Discover table means, shown when you point at it. */
const DISC_TAG_MEANS = {
  FAVOR_SEC: 'Its sector fund is held by the monthly rotation, which passed its test. The stock itself was not tested.',
  PULLBACK: 'A sharp dip in a rising stock. This passed part of a test, but did no better than SPY on the same days.',
  NEAR_PULLBACK: 'Close to a dip in a rising trend, but not there yet. Not tested.',
  LEADER: 'Up 20% or more over the past year, leaving out the last month. Not a reason to buy by itself.',
  NEAR_52W_HIGH: 'Within 5% of its highest price in a year. Points neither way by itself.',
  OVERSOLD: 'Sold hard in the last few days. In a falling stock that usually just means it is falling.',
  HOT_FLOW: 'Unusual option trading today. It does not say which way the traders are betting.',
};
/* Opens the reasons behind a row's marks, without opening the card. */
document.addEventListener('click', e => {
  const b = e.target.closest && e.target.closest('[data-sdrow]');
  if (!b) return;
  e.stopPropagation(); e.preventDefault();
  const tr = b.closest('tr'), next = tr.nextElementSibling, open = next && next.classList.contains('sd-more');
  if (open) next.remove();
  else {
    const sym = tr.querySelector('.tk-sym').textContent, r = (window._BROAD_VIEW || []).find(x => x.ticker === sym);
    if (r && r.signs) tr.insertAdjacentHTML('afterend', sidesRow(r.signs, tr.cells.length));
  }
  b.setAttribute('aria-expanded', open ? 'false' : 'true');
}, true);

const _BROAD_PRESET_LABELS = {
  all: 'All',
  favor_leaders: 'Strong sectors',
  pullbacks: 'Pullbacks',
  hot_flow: 'Unusual flow',
  near_high: 'Near 52-week high',
  oversold: 'Oversold',
  options: 'Has option quotes',
  etfs: 'ETFs',
};

function _matchBroadPreset(r, preset) {
  const tags = r.tags || [];
  if (preset === 'favor_leaders') return tags.includes('FAVOR_SEC') && (r.mom_12_1_pct || 0) > 10 && !(r.flags || []).includes('BELOW_200D');
  if (preset === 'pullbacks') return tags.includes('PULLBACK') || tags.includes('NEAR_PULLBACK');
  if (preset === 'hot_flow') return tags.includes('HOT_FLOW');
  if (preset === 'near_high') return tags.includes('NEAR_52W_HIGH');
  if (preset === 'oversold') return r.rsi_2 != null && r.rsi_2 <= 15;
  if (preset === 'options') return !!r.in_chain_archive;
  if (preset === 'etfs') return r.asset_class === 'etf';
  return true;
}

/* One price-change cell; a change that is not known is a dash, never +0.0%. */
function chgCell(v) {
  if (v === null || v === undefined) return '<td class="num muted">—</td>';
  const t = Number(v).toFixed(1), zero = Number(t) === 0;
  return `<td class="num${zero ? '' : v > 0 ? ' good' : ' bad'}">${zero ? '0.0' : (v > 0 ? '+' : '') + t}%</td>`;
}
function _fmtDollarVol(m) {
  if (m == null || !isFinite(m)) return '—';
  const v = Number(m);
  if (v >= 1000) return '$' + (v / 1000).toFixed(1) + 'B';
  return '$' + Math.round(v).toLocaleString() + 'M';
}

function setBroadPreset(preset) {
  BROAD_PRESET = preset;
  BROAD_LIMIT = 150;
  Object.keys(_BROAD_PRESET_LABELS).forEach(p => {
    const el = document.getElementById('dsp-' + p);
    if (el) el.classList.toggle('active', p === preset);
  });
  renderBroadScreener();
}

function showMoreBroad() {
  BROAD_LIMIT += 150;
  renderBroadScreener(true);
}

function renderBroadScreener(keepLimit = false) {
  if (!keepLimit) BROAD_LIMIT = 150;
  const rows = DISCOVER_DATA?.screener_rows || [];
  const q = (document.getElementById('ds-q')?.value || '').trim().toLowerCase();
  const sec = (document.getElementById('ds-sec')?.value || '').trim().toUpperCase();

  // Update live counts on preset buttons against current sector/search slice
  const baseRows = rows.filter(r => {
    if (sec && r.sector_etf !== sec) return false;
    if (q) {
      const hay = `${r.ticker} ${r.sector_etf} ${r.sector_posture} ${(r.tags||[]).join(' ')} ${(r.flags||[]).join(' ')}`.toLowerCase();
      if (!hay.includes(q)) return false;
    }
    return true;
  });
  Object.entries(_BROAD_PRESET_LABELS).forEach(([p, lbl]) => {
    const el = document.getElementById('dsp-' + p);
    if (!el) return;
    const n = p === 'all' ? baseRows.length : baseRows.filter(r => _matchBroadPreset(r, p)).length;
    el.textContent = `${lbl} (${n})`;
  });

  const filtered = baseRows.filter(r => _matchBroadPreset(r, BROAD_PRESET));
  window._BROAD_VIEW = filtered;
  const shownCount = Math.min(filtered.length, BROAD_LIMIT);
  const cnt = document.getElementById('ds-count');
  if (cnt) cnt.textContent = filtered.length > shownCount
    ? `Showing ${shownCount} of ${filtered.length} (${rows.length} total)`
    : `${filtered.length} / ${rows.length} shown`;

  // Filtered slice summary strip
  const sumEl = document.getElementById('ds-summary');
  if (sumEl) {
    if (filtered.length) {
      const d1 = filtered.filter(r => r.chg_1d_pct != null).map(r => Number(r.chg_1d_pct)).filter(isFinite).sort((a, b) => a - b);
      const med1d = d1.length ? d1[Math.floor(d1.length / 2)] : null;
      const with200 = filtered.filter(r => r.dist_sma200_pct != null);
      const pctAbove200 = with200.length ? Math.round((with200.filter(r => r.dist_sma200_pct >= 0).length / with200.length) * 100) : null;
      const optCnt = filtered.filter(r => r.in_chain_archive).length;
      const rvs = filtered.map(r => Number(r.rv20_pct)).filter(isFinite);
      const avgRv = rvs.length ? (rvs.reduce((a, b) => a + b, 0) / rvs.length) : null;
      sumEl.style.display = 'flex';
      sumEl.innerHTML =
        `<span class="mchip"><span>Matches</span><b>${filtered.length}</b></span>` +
        (med1d != null ? `<span class="mchip ${med1d>=0?'good':'bad'}"><span>Median 1d</span><b>${med1d>=0?'+':''}${med1d.toFixed(2)}%</b></span>` : '') +
        (pctAbove200 != null ? `<span class="mchip ${pctAbove200>=60?'good':pctAbove200<=40?'bad':'warn'}"><span>Above 200d</span><b>${pctAbove200}%</b></span>` : '') +
        `<span class="mchip"><span>With Options</span><b>${optCnt}</b></span>` +
        (avgRv != null ? `<span class="mchip"><span>Avg RV20</span><b>${avgRv.toFixed(1)}%</b></span>` : '');
    } else {
      sumEl.style.display = 'none';
      sumEl.innerHTML = '';
    }
  }

  document.querySelector('#ds-tbl tbody').innerHTML = filtered.slice(0, BROAD_LIMIT).map((r, i) => {
    const rawTags = r.tags || [];
    const inlineBadges = (r.asset_class === 'etf' ? '<span class="mtag info">ETF</span>' : '') +
      (r.in_chain_archive ? '<span class="mtag">OPT</span>' : '');
    const displayTags = rawTags.filter(t => t !== 'OPTIONS' && t !== 'ETF');
    const tagPills = displayTags.slice(0, 4).map(t => `<span class="mtag ${t==='PULLBACK'||t==='FAVOR_SEC'||t==='LEADER'?'good':t==='HOT_FLOW'?'info':'warn'}" title="${esc(DISC_TAG_MEANS[t]||'')}">${esc(t)}</span>`).join('');
    const flagPills = (r.flags || []).slice(0, 2).map(f => `<span class="mtag bad">${esc(f)}</span>`).join('');
    const sp = typeof sparkSvg === 'function' ? sparkSvg(r.spark_21d || [], {w: 52, h: 16}) : '';
    const pos = r.pos_52w_pct != null ? Math.max(0, Math.min(100, Number(r.pos_52w_pct))) : null;
    const dotCls = pos != null ? (pos >= 85 ? 'hi' : pos <= 25 ? 'lo' : '') : '';
    const rngHtml = pos != null
      ? `<span class="rng-cell" title="52w range position: ${pos.toFixed(0)}%"><span class="rng-track"><span class="rng-dot ${dotCls}" style="left:${pos.toFixed(0)}%"></span></span><span>${r.dist_52w_high_pct!=null?r.dist_52w_high_pct+'%':'—'}</span></span>`
      : (r.dist_52w_high_pct != null ? `${r.dist_52w_high_pct}%` : '—');
    const rsiVal = r.rsi_2 != null ? Number(r.rsi_2) : null;
    const rsiHtml = rsiVal == null ? '—'
      : (rsiVal <= 10 ? `<span class="rsi-hot">${rsiVal}</span>`
        : (rsiVal <= 20 ? `<span class="rsi-warm">${rsiVal}</span>`
          : (rsiVal >= 85 ? `<span class="rsi-ob">${rsiVal}</span>` : String(rsiVal))));
    return `<tr class="clickable" onclick="openCard('${esc(r.ticker)}')">
      <td><span class="tk-cell"><span class="tk-sym">${esc(r.ticker)}</span>${inlineBadges}</span></td>
      <td>${sidesCell(r.signs)}</td>
      <td class="${r.sector_posture==='FAVOR'?'good':r.sector_posture==='AVOID'?'bad':'muted'}">${esc(r.sector_etf)}</td>
      <td class="spark-box">${sp || '<span class="muted">—</span>'}</td>
      <td class="num">${usd(r.spot||0, 2)}</td>
      ${chgCell(r.chg_1d_pct)}
      ${chgCell(r.chg_5d_pct)}
      <td class="num cbar ${(r.mom_12_1_pct||0)>=0?'good':'bad'}" style="--p:${Math.min(100,Math.round(Math.abs(Number(r.mom_12_1_pct||0))*1.4))}%;--cbar-c:${(r.mom_12_1_pct||0)>=0?'var(--good)':'var(--bad)'}">${r.mom_12_1_pct!=null?(r.mom_12_1_pct>=0?'+':'')+r.mom_12_1_pct+'%':'—'}</td>
      <td class="num ${(r.dist_sma200_pct||0)>=0?'good':'bad'}">${r.dist_sma200_pct!=null?(r.dist_sma200_pct>=0?'+':'')+r.dist_sma200_pct+'%':'—'}</td>
      <td class="num" data-sort="${r.dist_52w_high_pct!=null?r.dist_52w_high_pct:''}">${rngHtml}</td>
      <td class="num" data-sort="${rsiVal!=null?rsiVal:''}">${rsiHtml}</td>
      <td class="num">${r.rv20_pct!=null?r.rv20_pct+'%':'—'}</td>
      <td class="num" data-sort="${r.dv20_m!=null?r.dv20_m:''}">${_fmtDollarVol(r.dv20_m)}</td>
      <td><div class="tag-wrap">${tagPills}${flagPills}</div></td>
      <td>
        <span class="btn-pair">
          <button class="btn good-btn" onclick="event.stopPropagation();stageBroadStock(${i})">Stage</button>
          <button class="btn" onclick="event.stopPropagation();openWebChainFromScan('${esc(r.ticker)}','');showTab('options')">Opt</button>
        </span>
      </td></tr>`;
  }).join('') || '<tr><td colspan="15" class="muted">No tickers matched current filter.</td></tr>';

  const moreEl = document.getElementById('ds-more');
  if (moreEl) {
    if (filtered.length > BROAD_LIMIT) {
      const rem = filtered.length - BROAD_LIMIT;
      moreEl.style.display = 'flex';
      moreEl.innerHTML = `<span class="muted">Showing ${BROAD_LIMIT} of ${filtered.length} matching tickers</span><button class="btn" onclick="showMoreBroad()">Show +${Math.min(150, rem)} more</button>`;
    } else {
      moreEl.style.display = 'none';
      moreEl.innerHTML = '';
    }
  }
}

function stageBroadStock(idx) {
  const r = (window._BROAD_VIEW || [])[idx];
  if (!r) return;
  const px = Number(r.spot || 0);
  openStageTicket({
    asset_type: 'stock',
    ticker: r.ticker,
    strategy: (r.tags || []).includes('PULLBACK') ? 'Uptrend Pullback (Shares)' : 'TFSA Shares',
    spot: px,
    price: px,
    stop_price: px > 0 ? Number((px * 0.93).toFixed(2)) : null,
    tfsa_legal: true,
  });
}

function selectDiscLens(id) {
  ACTIVE_LENS = id;
  renderDiscoverLenses();
}

function renderDiscoverLenses() {
  const lenses = DISCOVER_DATA?.lenses || [];
  const pillBox = document.getElementById('dl-pills');
  if (pillBox) {
    pillBox.innerHTML = `<button class="btn ${ACTIVE_LENS==='ALL'?'active':''}" onclick="selectDiscLens('ALL')">All (${lenses.length})</button>` +
      lenses.map(lr => {
        const l = lr.lens || {};
        const n = (lr.rows || []).length;
        return `<button class="btn ${ACTIVE_LENS===l.id?'active':''}" onclick="selectDiscLens('${esc(l.id)}')">${esc(l.title.split('(')[0].trim())} (${n})</button>`;
      }).join('');
  }
  const shown = ACTIVE_LENS === 'ALL' ? lenses : lenses.filter(lr => (lr.lens || {}).id === ACTIVE_LENS);
  document.getElementById('dl-body').innerHTML = shown.map(lr => {
    const l = lr.lens || {};
    const rows = lr.rows || [];
    const cls = ['PROVEN','PROMISING'].includes(l.label) ? 'good' : (l.label === 'AVOID' ? 'bad' : 'warn');
    const bodyHtml = rows.length
      ? `<div class="scroll"><table><thead><tr><th>Ticker</th><th>Sec</th><th>Why</th><th>Flags</th><th>Action</th></tr></thead><tbody>` +
        rows.slice(0, 15).map(r => `<tr class="clickable" onclick="openCard('${esc(r.ticker)}')">
          <td><b>${esc(r.ticker)}</b></td><td class="muted">${esc(r.sector_etf || '—')}</td>
          <td>${esc(r.why || '')}</td>
          <td class="warn">${esc((r.flags || []).join(', ') || '—')}</td>
          <td><button class="btn" onclick="event.stopPropagation();document.getElementById('sb-tk').value='${esc(r.ticker)}';showTab('sandbox');runSandbox()">WB</button></td></tr>`).join('') + '</tbody></table></div>'
      : `<div class="muted">${esc(lr.note || '0 matches on current snapshot.')}</div>`;
    return `<div class="card c6">
      <h3><span>${esc(l.title)}</span> <span class="pill ${cls}">${esc(l.label)}</span></h3>
      <div class="muted" style="font-size:11px;margin-bottom:6px">${esc(l.evidence || '')}</div>
      ${bodyHtml}
    </div>`;
  }).join('');
}

"""
