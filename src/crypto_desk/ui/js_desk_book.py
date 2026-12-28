"""Desk, Signals, Carry, Plan Journal SVGs, the crypto Execution Coach, Book, Lab and the Trade lab.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_DESK_BOOK = r"""function head(d) {
  const s = d.snapshot;
  const ageSec = s ? Math.max(0, Math.round((s.server_ms - s.asof_ms) / 1000)) : null;
  const isStale = ageSec !== null && ageSec > 300;
  $('h-age').textContent = d.refreshing
    ? 'Scanning…'
    : s
      ? `Scanned ${ageSec < 60 ? ageSec + ' s' : Math.round(ageSec / 60) + ' min'} ago${isStale ? ', press Scan now' : ''}`
      : (d.error ? 'Scan failed' : 'Not scanned yet');
  $('h-age').className = d.refreshing ? 'muted scanning' : (isStale ? 'warn' : (s ? 'good' : (d.error ? 'bad' : 'muted')));
  $('b-scan').disabled = d.refreshing;
  $('b-scan').classList.toggle('go', isStale || !s);
  let n = '';
  if (d.error && (s || !d.refreshing)) {
    n += `<div class="notice bad"><b>${esc(d.error)}</b>${s ? ' Showing the last good scan.' : ' Check your connection and press Scan now to retry.'}</div>`;
  }
  if (!s) {
    if (d.refreshing) {
      $('notices').innerHTML = `<div class="notice">${d.error ? 'Retrying crypto scan…' : 'First scan is running. It downloads price history for each coin, which takes about a minute; later scans take seconds.'}</div>`;
    } else if (n) {
      $('notices').innerHTML = n;
    } else {
      $('notices').innerHTML = '<div class="notice">No scan yet. Press Scan now.</div>';
    }
    return;
  }
  const bad = s.pipes.filter(x => x.status==='error');
  if (bad.length) n += `<div class="notice">Working without: ${bad.map(x=>esc(x.name)).join(', ')}. Anything that depends on them is marked unavailable.</div>`;
  $('notices').innerHTML = n;
  const m = s.market, b = s.book;
  const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = '';
  const sRow = $('crypto-stats-row'); if (sRow) sRow.style.display = '';
  $('h-btc').innerHTML = m.btc ? `Bitcoin <b>${px(m.btc.px)}</b> <span class="${sgn(m.btc.ret)}">${spct(m.btc.ret)}</span> <span class="muted">${({bull: 'rising', bear: 'falling', neutral: 'sideways', chop: 'sideways'})[String(m.regime).toLowerCase()] || esc(m.regime)} market</span>` : '';
  $('h-macro').innerHTML = `<span title="From interest rates, inflation, VIX and prediction markets">Background</span> <b class="${s.macro.posture==='DEPLOY'?'good':s.macro.posture==='HALF_SIZE'?'warn':'liq'}">${({DEPLOY: 'normal size', HALF_SIZE: 'half size'})[s.macro.posture] || words(s.macro.posture).toLowerCase()}</b>`;
  $('h-heat').innerHTML = `Open risk <b class="${b.heat_frac>=1?'liq':''}">${usd(b.open_risk_usd)}</b> of ${usd(b.heat_limit_usd)}`;
  $('h-day').innerHTML = `Today <b class="${sgn(b.daily_pnl_usd)}">${susd(b.daily_pnl_usd,2)}</b>`;
}
const meter = (label, val, max, text) => { const f = ok(val)&&ok(max)&&max>0 ? val/max : 0; return `<div class="meter"><div class="cap"><span>${label}</span><b>${text}</b></div><div class="track"><div class="fill ${f>=1?'over':''}" style="width:${Math.min(100,Math.max(0,f*100)).toFixed(1)}%"></div></div></div>`; };

function positionBlock(p, live, full) {
  const t = live ? '' : `<button class="btn" data-close="${p.id}">${p.status==='working'?'Cancel order':'Close'}</button>`;
  const pnl = live ? p.unrealized_pnl_usd : p.net_pnl_usd;
  const flags = live ? p.flags.map(f=>`<span class="${['NO_STOP','PARTIAL_STOP','STOPS_UNKNOWN'].includes(f)?'warn':'liq'}">${words(f).toLowerCase()}</span>`).join(' ') : p.needs_rebalance ? '<span class="liq">add perp margin or cut both legs</span>' : '';
  const size = live ? `${usd(p.value_usd)} at ${num(p.leverage,1)}x ${esc(p.margin_mode)}` : p.status==='working' ? `${usd(p.planned_qty*p.mark_px)} resting, not filled yet` : `${usd(p.notional_usd)} at ${num(p.leverage,2)}x`;
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(p.coin)} ${esc(p.side)}</span><span class="muted">${live?'live account':esc(p.playbook)}</span><span>${size}</span>
    ${p.status==='working'?'':`<span class="${sgn(pnl)}">${susd(pnl,2)}${ok(p.r_now)?` (${num(p.r_now)}R)`:''}</span>`}
    ${!live&&p.status==='open'?`<span class="muted">funding ${susd(p.funding_usd,2)}</span>`:''}${live&&ok(p.hourly_carry_usd)?`<span class="muted">funding ${susd(p.hourly_carry_usd*24,2)}/day</span>`:''}
    ${p.mark_stale?'<span class="warn">no live price</span>':''}${flags}${t}</div>${rail(p.rail,true,full)}</div>`;
}
/* A playbook whose registered test is closed stays listed but cannot be staged (src/crypto_desk/research_gate.py) */
function stageBtn(pb, coin, side) {
  const shut = ((S.data.snapshot || {}).closed_research || {})[pb];
  return shut ? `<span class="muted" title="Its test (${esc(shut)}) is closed without a pass. It stays listed for the forward record.">Test closed</span>`
    : `<button class="btn" data-stage="${esc(pb)}|${esc(coin)}|${esc(side || '')}">Stage</button>`;
}
function trendCallHtml(calls) {
  const cls = {LONG:'b-green', CASH:'b-amber', UNAVAILABLE:'b-muted'}, word = {LONG:'PAPER LONG', CASH:'CASH', UNAVAILABLE:'NO READING'};
  return `<div class="c12 box"><h2>Bitcoin and ETH: hold or stay in cash</h2><div class="cardset">${(calls || []).map(k => `<div class="subpanel">
    <div class="top" style="display:flex;gap:8px;align-items:center"><span class="badge ${cls[k.state] || 'b-muted'}">${esc(word[k.state] || k.state)}</span><b style="font-size:16px;color:var(--strong)">${esc(k.headline)}</b></div>
    <p style="margin:6px 0">${esc(k.why)}</p>${k.change ? `<p style="margin:6px 0"><b>What would change it:</b> ${esc(k.change)}</p>` : ''}
    <p style="margin:6px 0 0"><button class="btn" data-coinpage="${esc(k.coin)}">${esc(k.coin)} page</button></p></div>`).join('')}</div>
    <p class="muted" style="margin-top:8px">The only crypto rule here that passed a test, on prices before 2020 and on the long side only. It is being checked forward on paper; no real money until that passes.</p></div>`;
}
function signalCard(s) {
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(s.coin)} ${esc(s.side)} ${num(s.leverage,2)}x</span><span class="muted">${esc(s.playbook)}</span>${tier(s.tier)}
    <span>risk ${usd(s.risk_usd)}</span><span class="${sgn(s.maker_ev_usd)}" title="Expected value after costs">${susd(s.maker_ev_usd,2)} EV</span><button class="btn" data-sim="${esc(s.coin)}|${esc(s.side)}|${ok(s.stop_dist_frac)?(s.stop_dist_frac*100).toFixed(2):''}">Simulate</button>${stageBtn(s.playbook_id, s.coin, s.side)}</div>${rail(s.rail,true)}${gates(s.gates)}</div>`;
}
function renderDesk(s) {
  const b = s.book, m = s.market, cx = m.context||{};
  const pos = [...s.wallet.positions.map(p=>positionBlock(p,true)), ...s.paper.open.map(p=>positionBlock(p,false))].join('');
  const v = s.ideas, idea = x => signalCard(x).replace('</div>', `<span class="muted">${esc(x.evidence)}, ${susd(x.ev_per_risk,2)} per $1 risked</span></div>`);
  const hr = s.high_risk, hrList = rows => rows.map(b => `<div class="pos"><div class="top"><span class="name">${coinBtn(b.coin)} ${esc(b.side)} ${num(b.leverage,0)}x</span>
    <span class="good">win ${usd(b.win_usd)}</span><span class="liq">lose ${usd(b.loss_usd)}</span><span class="muted">${pct(b.p_liq_72h,0)} liquidated in 72h, ${pct(b.p_target_72h,0)} reach target</span>
    <span class="muted">costs ${usd(b.cost_usd,2)}</span><button class="btn" data-hr="${esc(b.coin)}|${esc(b.side)}" ${hr.open.length>=hr.max_open?'disabled':''}>Open bet</button></div>
    <p class="muted">${esc(b.why)}</p></div>`).join('') || '<p class="muted">None right now.</p>';
  const ideas = (rows, none) => rows.length ? rows.map(idea).join('') : `<p class="muted">${none}</p>`;
  const blocked = v.no_trade.map(x => `<div class="pos"><div class="top"><span class="name">${coinBtn(x.coin)} ${esc(x.side)}</span>${tier(x.tier)}<span class="muted">${esc(x.evidence)}</span></div><p class="muted">${esc(x.why)}</p></div>`).join('');
  const dec = s.decisions, decCls = {ACTIONABLE:'good',WATCH:'warn',PASS:'muted'};
  const decRow = x => `<div class="pos"><div class="top"><span class="badge ${x.verdict==='ACTIONABLE'?'b-green':x.verdict==='WATCH'?'b-amber':'b-muted'}">${esc(x.verdict)}</span><span class="name">${coinBtn(x.coin)} ${x.side==='carry'?'':esc(x.side)}</span><span class="muted">${esc(x.playbook)}, ${x.tested?esc(x.tier).toLowerCase():'untested'}</span>${x.regime_priority?'<span class="good">fits the Bitcoin regime</span>':''}</div>
    <p>${esc(x.thesis)}</p><p><span class="muted">Edge</span> ${esc(x.edge)} <span class="muted">· Out if</span> ${esc(x.invalidation)}</p>
    ${x.flags.map(f=>`<p class="${f.level==='fail'?'liq':'warn'}">${f.level==='fail'?'✗':'!'} ${esc(f.text)}</p>`).join('')}</div>`;
  const decOn = dec.rows.filter(x=>x.verdict!=='PASS'), decOff = dec.rows.filter(x=>x.verdict==='PASS');
  const jr = (S.data.journal_alerts || []).map(a => `<div class="alert ${esc(a.severity)}"><b>${esc(a.symbol)} ${a.direction === 'bear' ? 'short' : 'long'} (your journal): ${esc(a.label)}</b><br/>${esc(a.detail)} <a href="/decide">Close it in Decide</a></div>`).join('');
  const al = jr + s.alerts.map(a => `<div class="alert ${esc(a.severity)}"><b>${esc(a.title)}</b><br/>${esc(a.body)}</div>`).join('');
  const dv = cx.dvol_btc, fg = cx.fear_greed, st = cx.stablecoins;
  const majors = ['BTC','ETH','SOL'].map(sym => {
    const row = (s.coins || []).find(q => q.coin === sym);
    const sp = row && Array.isArray(row.spark) && row.spark.length >= 2 ? sparkSvg(row.spark, {w: 108, h: 28}) : '';
    return `<div class="major-card"><div class="major-top"><div class="major-px"><span class="name" style="font-size:14.5px">${esc(sym)}</span>
      ${row ? `<b class="mono" style="color:var(--strong);font-size:15px">${px(row.px)}</b><span class="mono ${sgn(row.ret)}">${spct(row.ret)}</span>` : '<span class="muted">not in universe</span>'}</div>
      ${sp}</div>
      <div class="major-acts"><button class="btn go" data-sim="${sym}">Trade lab</button><button class="btn" data-odds="${sym}">Odds</button><button class="btn" data-levels="${sym}">Levels</button><button class="btn" data-coin="${sym}">Coin call</button>${row ? `<span class="muted mono" style="margin-left:auto;font-size:11.5px">funding ${spct(row.funding_apr,0)}/yr</span>` : ''}</div></div>`;
  }).join('');
  const swCnt = S.levels.sweeps && S.levels.sweeps.result && Array.isArray(S.levels.sweeps.result.setups) ? S.levels.sweeps.result.setups.length : 0;
  const swDeskBadge = swCnt > 0
    ? `<button type="button" class="lv-pill warn" data-tab="levels" title="Jump to Levels &amp; Sweep Radar">⚡ ${swCnt} live sweep${swCnt > 1 ? 's' : ''} (${esc(swTier(S.levels.sweeps.result.setups))}) →</button>`
    : `<button type="button" class="lv-pill" data-tab="levels" title="Jump to Levels &amp; Sweep Radar">Open Levels</button>`;
  const bets = [...hr.longs, ...hr.shorts], span = f => { const v = bets.map(f).filter(ok); if (!v.length) return null; const a = pct(Math.min(...v),0), z = pct(Math.max(...v),0); return a === z ? a : `${a} to ${z}`; };
  const hrOdds = bets.length ? `in 72 hours ${span(b=>b.p_target_72h)} reach the target and ${span(b=>b.p_liq_72h)} are liquidated` : 'none listed';
  $('tab-desk').innerHTML = `<div class="grid">
  ${trendCallHtml(s.trend_calls)}
  <div class="c8 box"><h2>Your risk right now</h2>
    ${meter('Open risk against the heat budget', b.open_risk_usd, b.heat_limit_usd, `${usd(b.open_risk_usd)} of ${usd(b.heat_limit_usd)}`)}
    ${meter('Total exposure', b.gross_usd, b.equity_usd*b.max_gross_leverage, `${num(b.gross_leverage,2)}x of ${num(b.max_gross_leverage,0)}x equity`)}
    ${meter("Today's loss against the daily limit", Math.max(0,-b.daily_pnl_usd), b.daily_limit_usd, `${susd(b.daily_pnl_usd,2)} (stops at -${usd(b.daily_limit_usd)})`)}
    ${pos || `<p class="muted">No open positions. Open <button class="link" data-tab="trade">Trade lab</button> to model an idea of your own.</p>`}</div>
  <div class="c4 box"><h2>Needs attention</h2>${al || '<p class="muted">Nothing needs you right now.</p>'}</div>
  <div class="c12 box"><div class="lv-head"><h2>Bitcoin, ETH and Solana</h2>${swDeskBadge}</div><p class="muted">Open Coin call for the trend lean and its size, or Trade lab to model Long vs Short probabilities.</p><div class="cardset">${majors}</div></div>
  <div class="c8 box"><h2>Decision board</h2>
    <p><b>${esc(dec.headline)}</b> <span class="muted">${esc(m.gate.text)}</span></p>
    ${decOn.map(decRow).join('')}
    ${(v.longs.length || v.shorts.length) ? `<div class="cardset" style="margin-top:10px"><div class="subpanel"><h3 style="margin-top:0">Clear longs</h3>${ideas(v.longs, 'None clear.')}</div><div class="subpanel"><h3 style="margin-top:0">Clear shorts</h3>${ideas(v.shorts, 'None clear.')}</div></div>` : ''}
    ${decOff.length?`<details id="dec-pass" ${$('dec-pass')&&$('dec-pass').open?'open':''} style="margin-top:10px"><summary class="muted" style="cursor:pointer">${decOff.length} passed on, with the reasons</summary>${decOff.map(decRow).join('')}</details>`:''}
    ${v.no_trade.length?`<details id="dec-blk" ${$('dec-blk')&&$('dec-blk').open?'open':''} style="margin-top:6px"><summary class="muted" style="cursor:pointer">${v.no_trade.length} blocked candidates (${esc(v.headline)})</summary>${blocked}</details>`:''}</div>
  <div class="c4 box"><h2>Conditions</h2><dl>
    <dt>Bitcoin, 200-day trend</dt><dd>${esc(m.regime)}</dd>
    <dt>Macro throttle</dt><dd>${words(s.macro.posture).toLowerCase()}, ${num(s.macro.multiplier,2)}x size</dd>
    ${s.cross_asset_regime && s.cross_asset_regime.posture ? `<dt>Cross-asset posture</dt><dd><a href="/decide?tab=thesis">${esc(plainWord(s.cross_asset_regime.posture))}</a></dd>` : ''}
    ${s.cross_asset_regime && s.cross_asset_regime.crowding_state && s.cross_asset_regime.crowding_state !== 'UNAVAILABLE' ? `<dt>Crowding timing</dt><dd>${esc(words(s.cross_asset_regime.crowding_state))}</dd>` : ''}
    <dt>Next contested event</dt><dd>${hrs(s.macro.next_contested_hours)}</dd>
    <dt>Bitcoin implied vol</dt><dd>${dv?num(dv.current_dvol_pct,0)+'%, '+num(dv.dvol_percentile_1y,0)+'th percentile':na}</dd>
    <dt>Fear and greed</dt><dd>${fg?esc(fg.value)+', '+esc(String(fg.classification||'').toLowerCase()):na}</dd>
    <dt>Stablecoin supply</dt><dd>${st?esc(String(st.regime).toLowerCase()):na}</dd>
    <dt>Weekend window</dt><dd>${m.weekend_window?'open':'closed'}</dd>
    <dt>Coins scanned</dt><dd>${m.universe_size}</dd></dl>
    <p class="muted" style="margin-top:10px">${s.macro.reasons.map(esc).join(' ')}</p></div>
  <div class="c12 box"><h2>Market</h2><div class="scroll"><table><thead><tr><th>Coin</th><th>21d</th><th class="n">Price</th><th class="n">24h</th><th class="n">Funding, yearly</th><th class="n">24h volume</th><th class="n">Open interest</th><th class="n">Max leverage</th><th>Spot hedge</th><th></th></tr></thead><tbody>
    ${s.coins.map(c=>{
      const sp = Array.isArray(c.spark) && c.spark.length >= 2 ? sparkSvg(c.spark, {w: 62, h: 18}) : '<span class="muted">—</span>';
      const rP = ok(c.ret) ? Math.min(100, Math.round(Math.abs(c.ret) * 900)) : 0;
      const rC = ok(c.ret) && c.ret >= 0 ? 'var(--good)' : 'var(--warn)';
      const fP = ok(c.funding_apr) ? Math.min(100, Math.round(Math.abs(c.funding_apr) * 140)) : 0;
      const fC = ok(c.funding_apr) && c.funding_apr >= 0 ? 'var(--amber)' : 'var(--blue)';
      return `<tr class="row"><td>${coinBtn(c.coin)}</td><td class="spark-box">${sp}</td><td class="n">${px(c.px)}</td><td class="n ${ok(c.ret)?'cbar ':''}${sgn(c.ret)}" style="--p:${rP}%;--cbar-c:${rC}">${spct(c.ret)}</td><td class="n ${ok(c.funding_apr)?'cbar':''}" style="--p:${fP}%;--cbar-c:${fC}">${spct(c.funding_apr,0)}</td><td class="n">${big(c.volume)}</td><td class="n">${big(c.oi)}</td><td class="n">${c.max_leverage}x</td><td>${c.spot?'on Hyperliquid':'<span class="muted">none</span>'}</td><td class="n"><button class="btn go" data-sim="${esc(c.coin)}">Trade lab</button> <button class="btn" data-coin="${esc(c.coin)}">Plan</button></td></tr>`;
    }).join('')}
    </tbody></table></div></div>
  <div class="c12 box"><h2>Data feeds</h2><div class="pipes">${s.pipes.map(x=>`<span class="${esc(x.status)}" data-tip="${esc((x.detail||x.status)+(ok(x.age_sec)&&x.age_sec>1?', '+Math.round(x.age_sec)+'s old':''))}">${esc(x.name)}</span>`).join('')}</div></div>
  <div class="c12 box"><details id="hr-drawer" ${$('hr-drawer')&&$('hr-drawer').open?'open':''}><summary style="cursor:pointer"><b>High risk, paper only</b> <span class="muted">${bets.length} bets: ${hrOdds}. ${hr.open.length} open.</span></summary><p class="warn" style="margin-top:8px">${esc(hr.note)}</p>
    <p class="muted">${usd(hr.stake_usd)} per bet, ${hr.open.length} of ${hr.max_open} open. Each bet closes itself after ${hr.hold_hours} hours.</p>
    <div class="cardset"><div class="subpanel"><h3 style="margin-top:0">Longs</h3>${hrList(hr.longs)}</div><div class="subpanel"><h3 style="margin-top:0">Shorts</h3>${hrList(hr.shorts)}</div>
    <div class="subpanel"><h3 style="margin-top:0">Open bets</h3>${hr.open.map(p=>positionBlock(p,false,440)).join('') || '<p class="muted">None open.</p>'}
    ${hr.summary.closed_trades ? `<p class="muted">${hr.summary.closed_trades} closed, ${susd(hr.summary.realized_pnl_usd,2)} on ${usd(hr.summary.staked_usd)} staked.</p>` : ''}</div></div></details></div></div>`;
}
const PB = [['xsect_momentum','Momentum','Buys the strongest and sells the weakest coins for their volatility, for five days.'],
  ['oi_washout_reversal','Washout reversal','Buys after forced sellers are flushed out, open interest collapses and price closes back above the break.'],
  ['neg_funding_squeeze','Short squeeze','Buys strong coins while crowded shorts pay to stay short.'],
  ['oi_compression_squeeze','OI-compression squeeze','Fades the crowded side when leverage builds inside a tight range and the order book leans against it.']];
function boardLine(r) {
  if (!r || !r.tested) return 'Not walk-forward tested yet. Expected values below use an untested prior.';
  return `Walk-forward: ${r.passing} of ${r.windows} blocks positive, Sharpe ${num(r.sharpe)}, t ${num(r.tstat)}, ${num(r.maker_bps,0)} bps per trade resting and ${num(r.taker_bps,0)} bps crossing the spread.`;
}
function renderSignals(s) {
  $('tab-signals').innerHTML = `<div class="grid">${PB.map(([id,name,what]) => {
    const rows = s.signals.filter(x=>x.playbook_id===id), bd = s.scoreboard.find(x=>x.playbook_id===id);
    /* What stops every coin in the table is said once above it; a row then shows only its own reasons. */
    const all = rows.length > 1 ? (rows[0].gates || []).filter(g => rows.every(r => (r.gates || []).some(h => h.text === g.text))) : [];
    const own = x => gates((x.gates || []).filter(g => !all.some(h => h.text === g.text))) || (all.length ? '<span class="muted">as above</span>' : '<span class="good">clear</span>');
    return `<div class="c12 box"><h2>${name} ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>${what} <span class="muted">${boardLine(bd)}</span></p>
    ${!rows.length?'<p class="muted">No signal in this scan.</p>':`${all.length ? `<div class="notice" style="margin:0 0 10px"><b>${all.some(g => g.hard) ? 'None of these can be opened.' : 'For every coin below:'}</b> ${all.map(g => esc(g.text)).join(' ')}</div>` : ''}<div class="scroll"><table><thead><tr><th>Coin</th><th>Liquidation rail</th><th class="n">Entry</th><th class="n">Stop</th><th class="n">Leverage</th><th class="n">Liquidation</th><th class="n">Size</th><th class="n">Risk</th><th class="n">EV resting / crossing</th><th class="n">Funding</th><th class="n">Slippage</th><th>Blocked by</th><th></th></tr></thead><tbody>
    ${rows.map(x=>`<tr class="row"><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td style="width:250px">${rail(x.rail)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.stop_px)}<br/><span class="muted">${pct(x.stop_dist_frac)}</span></td><td class="n">${num(x.leverage)}x<br/><span class="muted">safe ${num(x.max_safe_leverage)}x</span></td><td class="n liq">${px(x.liq_px)}<br/>${pct(x.liq_dist_frac,0)} away</td><td class="n">${usd(x.notional_usd)}</td><td class="n">${usd(x.risk_usd)}</td><td class="n"><span class="${sgn(x.maker_ev_usd)}">${susd(x.maker_ev_usd,2)}</span> / <span class="${sgn(x.taker_ev_usd)}">${susd(x.taker_ev_usd,2)}</span><br/><span class="muted">${esc(EV[x.ev_source]||'')}</span></td><td class="n">${spct(x.funding_apr,0)}</td><td class="n">${num(x.entry_slippage_bps,1)} / ${num(x.exit_slippage_bps,1)}<br/><span class="muted">${x.slippage_source==='l2_book'?'live book':'estimate'}</span></td><td>${own(x)}</td><td class="n">${stageBtn(id, x.coin, x.side)}</td></tr>`).join('')}
    </tbody></table></div>`}</div>`; }).join('')}</div>`;
}
const VERD = {HYPERLIQUID_PERP:'Use the perp', DERIBIT_OPTION:'Use the option', PERP_IF_TIGHT_STOP:'Perp, if the stop is tight', TOSS_UP:'No clear winner'};
function renderCarry(s) {
  const d = s.divergence, bd = s.scoreboard.find(x=>x.playbook_id==='funding_carry');
  $('tab-carry').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Funding carry ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>Hold the coin, short the same amount of perp, and collect the funding. Basis moves and the short's margin are the risks that remain. <span class="muted">${boardLine(bd)}</span></p>
  ${!s.carry.length?'<p class="muted">No coin pays at least 25% a year right now.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Hedge</th><th class="n">Funding now</th><th class="n">Predicted</th><th class="n">7-day average</th><th class="n">Net on capital</th><th class="n">Above other venues</th><th class="n">Basis</th><th class="n">Breakeven</th><th class="n">Cost</th><th class="n">Perp liquidation</th><th>Blocked by</th><th></th></tr></thead><tbody>
  ${s.carry.map(o=>`<tr class="row"><td>${coinBtn(o.coin)}</td><td>${o.native_spot?esc(o.spot_pair):'<span class="muted">DEX swap</span>'}</td><td class="n">${spct(o.current_apr,0)}</td><td class="n">${spct(o.predicted_apr,0)}</td><td class="n">${spct(o.avg_7d_apr,0)}</td><td class="n ${sgn(o.net_capital_apr)}">${spct(o.net_capital_apr)}</td><td class="n">${spct(o.cex_spread_apr,0)}</td><td class="n">${ok(o.basis_bps)?num(o.basis_bps,1)+' bps':na}</td><td class="n">${hrs(o.breakeven_hours)}</td><td class="n">${num(o.cost_bps,0)} bps</td><td class="n liq">${pct(o.perp_liq_dist_frac,0)} up</td><td>${gates(o.gates)||'<span class="good">clear</span>'}</td><td class="n">${stageBtn('funding_carry', o.coin, '')}</td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Perp or option</h2><p class="muted">The same dollars at risk, held five days, in a Hyperliquid perp and a Deribit option.</p><div class="cardset">
  ${s.vehicles.map(v=>`<div class="subpanel"><div class="verdict">${esc(v.coin)} ${esc(v.direction)}: ${esc(VERD[v.verdict]||v.verdict)}</div><p>${esc(v.reason)}</p><dl><dt>Option</dt><dd>${px(v.strike)} strike, ${num(v.dte,0)} days, ${usd(v.premium_usd)}</dd><dt>Implied / realized vol</dt><dd>${pct(v.iv,0)} / ${pct(v.rv,0)}</dd><dt>Option breakeven</dt><dd>${beMove(v.option_be_frac, v.direction === 'short')}</dd><dt>Perp breakeven</dt><dd>${beMove(v.perp_be_frac, v.direction === 'short', 2)}</dd><dt>Perp at equal risk</dt><dd>${usd(v.perp_notional_usd)} at ${num(v.perp_leverage,1)}x</dd><dt>Safe perp leverage</dt><dd>${ok(v.safe_leverage)?num(v.safe_leverage,1)+'x on '+usd(v.safe_margin_usd):'none'}</dd><dt>Perp liquidation</dt><dd class="liq">${px(v.liq_px)}</dd></dl>${v.liq_trap?'<p class="liq" style="margin-top:6px">Equal-risk leverage puts liquidation too close to the stop.</p>':''}</div>`).join('') || '<p class="muted">Deribit data is unavailable.</p>'}</div></div>
  <div class="c5 box"><h2>Prediction markets against Deribit</h2><p class="muted">${d?`${d.compared} contracts compared, ${d.actionable} outside their threshold. Average gap ${num(d.mean_abs_pts,1)} points. Dots on the line agree.`:'Unavailable.'} Unchecked: a gap between two prices, not a tested signal.</p><div id="ch-div"></div></div>
  <div class="c7 box"><h2>Widest gaps</h2>${d&&d.top.length?`<div class="scroll"><table><thead><tr><th>Contract</th><th class="n">Expires</th><th class="n">Market</th><th class="n">Deribit</th><th class="n">Gap</th><th class="n">Needed</th></tr></thead><tbody>${d.top.map(x=>`<tr class="row" data-tip="${esc(x.note)}"><td>${esc(x.title)}<br/><span class="muted">${esc(x.venue)}, ${words(x.rule).toLowerCase()} ${[x.low,x.high].filter(ok).map(px).join(' to ')}${x.barrier?', approximate':''}</span></td><td class="n">${hrs(x.dte_days*24)}</td><td class="n">${pct(x.pred)}</td><td class="n">${pct(x.deribit)}</td><td class="n ${x.actionable?'good':''}">${x.gap_pts>=0?'+':''}${num(x.gap_pts,1)}</td><td class="n muted">${num(x.threshold_pts,0)}</td></tr>`).join('')}</tbody></table></div>`:'<p class="muted">No comparable contracts.</p>'}</div></div>`;
  if (d && S.tab==='carry') chart('ch-div', {kind:'dot', h:300, xr:[0,1], yr:[0,1], diag:true, series:[{name:'contracts', color:'var(--short)', pts:d.points.map(p=>[p.x,p.y,{hot:p.a,t:p.t,u:p.u,d:p.d}])}], xf:v=>'Deribit '+pct(v,0), yf:v=>pct(v,0), label:'Prediction market probability against Deribit probability', tip:p=>`${esc(p[2].t)}<br/>market ${pct(p[1])}, Deribit ${pct(p[0])}, ${hrs(p[2].d*24)}`});
}
const PLAN_SETUP_TAGS = [
  ['', 'Setup tag (optional)'],
  ['PULLBACK', 'Pullback'],
  ['SWEEP_RECLAIM', 'Sweep & Reclaim'],
  ['BREAKOUT', 'Breakout'],
  ['LIQ_MAGNET', 'Liq / Draw Magnet'],
  ['LEVEL_FADE', 'Level Fade'],
  ['MEAN_REVERT', 'Mean Reversion'],
  ['RANGE_PLAY', 'Range Play'],
];
function fmtDurMin(m) {
  if (!ok(m)) return na;
  if (m < 1) return '0m';
  if (m < 90) return Math.round(m) + 'm';
  if (m < 48 * 60) return (m / 60).toFixed(1) + 'h';
  return (m / 1440).toFixed(1) + 'd';
}
function fmtSignedR(v) {
  return ok(v) ? (v >= 0 ? '+' : '') + num(v, 2) + 'R' : na;
}
function planCalSvg(cal) {
  const c = cal || {}, minN = c.min || 20, resN = c.resolved || 0;
  if (!c.ready) {
    const pctDone = Math.min(100, Math.round((resN / Math.max(1, minN)) * 100));
    return `<p class="muted" style="font-size:12px;margin:4px 0">Predicted vs actual reliability unlocks at <b>${minN}</b> resolved plans (<b>${resN} / ${minN}</b> so far).</p>
      <div class="pf-prog"><i style="width:${pctDone}%"></i></div>
      <p class="muted" style="font-size:11px;margin:6px 0 0">Log plans from Levels; open plans resolve automatically from 15m candles.</p>`;
  }
  const buckets = Array.isArray(c.buckets) ? c.buckets : [];
  if (!buckets.length) return '<p class="muted" style="font-size:12px">No decided (target/stop) plans with no-lean probabilities yet.</p>';
  const W = 360, H = 205, m = { l: 38, r: 16, t: 12, b: 28 };
  const X = v => m.l + Math.max(0, Math.min(1, v)) * (W - m.l - m.r);
  const Y = v => H - m.b - Math.max(0, Math.min(1, v)) * (H - m.t - m.b);
  let g = '';
  [0, 0.25, 0.5, 0.75, 1].forEach(v => {
    const y = Y(v).toFixed(1), x = X(v).toFixed(1);
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${H - m.b}" stroke="var(--line)" stroke-opacity=".28"/>`;
    g += `<text x="${m.l - 6}" y="${(+y + 3.5).toFixed(1)}" text-anchor="end">${Math.round(v * 100)}%</text>`;
    g += `<text x="${x}" y="${H - 10}" text-anchor="middle">${Math.round(v * 100)}%</text>`;
  });
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(1).toFixed(1)}" y2="${Y(1).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="4 3"/>`;
  const poly = buckets.map(b => `${X(b.predicted).toFixed(1)},${Y(b.happened).toFixed(1)}`).join(' ');
  if (buckets.length > 1) g += `<polyline fill="none" stroke="var(--blue)" stroke-width="1.8" points="${poly}"/>`;
  buckets.forEach(b => {
    const rad = Math.max(4, Math.min(10, 3.5 + Math.sqrt(b.n || 1)));
    const gap = (b.happened - b.predicted) * 100;
    const col = b.happened >= b.predicted ? 'var(--good)' : 'var(--warn)';
    const tipTxt = `${b.bucket} (n=${b.n}): predicted ${pct(b.predicted, 1)} vs actual ${pct(b.happened, 1)} (${gap >= 0 ? '+' : ''}${gap.toFixed(1)}pp)`;
    g += `<circle cx="${X(b.predicted).toFixed(1)}" cy="${Y(b.happened).toFixed(1)}" r="${rad.toFixed(1)}" fill="${col}" fill-opacity=".88" stroke="var(--surface)" stroke-width="1.5" data-tip="${esc(tipTxt)}"/>`;
  });
  g += `<text x="${(W + m.l - m.r) / 2}" y="${H - 1}" text-anchor="middle" style="font-size:9px">Predicted P(target first, no lean)</text>`;
  const meanLine = `<p class="muted" style="font-size:11px;margin:6px 0 0">Decided: <b>${c.decided || 0}</b> · Mean R <b class="${sgn(c.mean_r)}">${fmtSignedR(c.mean_r)}</b> vs no-edge E[R] <b>${fmtSignedR(c.mean_expected_r_no_edge)}</b></p>`;
  return `<svg class="lv-svg pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted vs actual plan calibration chart">${g}</svg>${meanLine}`;
}
function planScatterSvg(plans) {
  const pts = (plans || []).filter(p => ['target', 'stop', 'time'].includes(p.status) && ok(p.mae_r) && ok(p.mfe_r));
  if (!pts.length) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">MAE-vs-MFE scatter starts as soon as your first logged plan resolves from 15m candles.</p>';
  }
  const maxMae = Math.max(1.2, ...pts.map(p => Math.abs(p.mae_r))) * 1.08;
  const maxMfe = Math.max(2.0, ...pts.map(p => Math.max(0, p.mfe_r))) * 1.1;
  const W = 360, H = 205, m = { l: 42, r: 16, t: 12, b: 28 };
  const X = v => m.l + (Math.max(0, v) / maxMae) * (W - m.l - m.r);
  const Y = v => H - m.b - (Math.max(0, v) / maxMfe) * (H - m.t - m.b);
  let g = '';
  for (let i = 0; i <= 3; i++) {
    const yv = maxMfe * i / 3, xv = maxMae * i / 3;
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(yv).toFixed(1)}" y2="${Y(yv).toFixed(1)}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<text x="${m.l - 6}" y="${(Y(yv) + 3.5).toFixed(1)}" text-anchor="end">+${num(yv, 1)}R</text>`;
    g += `<text x="${X(xv).toFixed(1)}" y="${H - 10}" text-anchor="middle">-${num(xv, 1)}R</text>`;
  }
  if (maxMae >= 1.0) {
    const sx = X(1.0).toFixed(1);
    g += `<line x1="${sx}" x2="${sx}" y1="${m.t}" y2="${H - m.b}" stroke="var(--bad)" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
    g += `<text x="${(+sx + 3).toFixed(1)}" y="${m.t + 10}" style="fill:var(--bad);font-size:9px">1R stop</text>`;
  }
  const diagEnd = Math.min(maxMae, maxMfe);
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(diagEnd).toFixed(1)}" y2="${Y(diagEnd).toFixed(1)}" stroke="var(--muted)" stroke-opacity=".5" stroke-dasharray="4 3"/>`;
  pts.forEach(p => {
    const ax = Math.abs(p.mae_r), ay = Math.max(0, p.mfe_r);
    const col = ok(p.r_multiple) && p.r_multiple > 0 ? 'var(--good)' : (ok(p.r_multiple) && p.r_multiple < 0 ? 'var(--bad)' : 'var(--amber)');
    const effTxt = ok(p.edge_efficiency) ? ` · Eff ${pct(p.edge_efficiency, 0)}` : '';
    const tagTxt = p.setup_tag ? ` · ${p.setup_tag}` : '';
    const noteTxt = p.thesis_note ? ` · ${p.thesis_note}` : '';
    const hdr = '#' + p.id + ' ' + String(p.coin || '') + ' ' + String(p.side || '') + ' (' + String(p.status || '') + ')';
    const tipTxt = `${hdr}: R ${fmtSignedR(p.r_multiple)} · MAE ${fmtSignedR(p.mae_r)} · MFE ${fmtSignedR(p.mfe_r)}${effTxt}${tagTxt}${noteTxt}`;
    g += `<circle cx="${X(ax).toFixed(1)}" cy="${Y(ay).toFixed(1)}" r="4.5" fill="${col}" fill-opacity=".85" stroke="var(--surface)" stroke-width="1.3" data-tip="${esc(tipTxt)}"/>`;
  });
  g += `<text x="${(W + m.l - m.r) / 2}" y="${H - 1}" text-anchor="middle" style="font-size:9px">|MAE| adverse excursion (R) vs MFE favorable excursion (R)</text>`;
  return `<svg class="lv-svg pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="MAE vs MFE scatter plot">${g}</svg>
    <p class="muted" style="font-size:11px;margin:6px 0 0"><span class="good">●</span> profit &nbsp; <span class="bad">●</span> loss &nbsp; <span class="amber">●</span> flat · dashed diagonal = 1:1 MFE/|MAE|</p>`;
}
function planJournalSection() {
  const st = S.plans || {}, d = st.data, filt = st.filter || 'all';
  const headActs = `<div class="lv-acts">
    <button type="button" class="btn" data-plansrefresh="1">${st.loading ? 'Refreshing…' : 'Update results'}</button>
    <button type="button" class="btn" data-tab="levels">Add a plan in Levels</button>
  </div>`;
  if (st.loading && !d) return `<div class="lv-head"><h2>Paper plans and how they went</h2>${headActs}</div><p class="muted" role="status">Loading &amp; resolving paper plans…</p>`;
  if (st.error) return `<div class="lv-head"><h2>Paper plans and how they went</h2>${headActs}</div><div class="notice bad">${esc(st.error)}</div>`;
  if (!d) return `<div class="lv-head"><h2>Paper plans and how they went</h2>${headActs}</div><p class="muted">Click Update results to load your logged paper plans.</p>`;
  const plans = Array.isArray(d.plans) ? d.plans : [];
  const cal = d.calibration || {};
  const f = d.forensics || {};
  const statusPill = s => {
    const cls = s === 'target' ? 'good' : (s === 'stop' ? 'bad' : (s === 'time' ? 'warn' : 'info'));
    return `<span class="pill ${cls}">${esc(s || 'open')}</span>`;
  };
  const filtered = plans.filter(p => {
    if (filt === 'open') return p.status === 'open';
    if (filt === 'resolved') return ['target', 'stop', 'time'].includes(p.status);
    if (filt === 'unfilled') return p.status === 'unfilled';
    return true;
  });
  const fBtn = (k, lbl, n) => `<button type="button" class="btn${filt === k ? ' active' : ''}" data-plansfilter="${k}">${lbl} (${n})</button>`;
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Plans Logged</span><b>${f.total ?? plans.length}</b><small>${f.open ?? 0} open · ${f.resolved ?? 0} resolved · ${f.unfilled ?? 0} unfilled</small></div>
    <div class="pf-kpi"><span>Average result, in risk units</span><b class="${sgn(f.mean_r)}">${fmtSignedR(f.mean_r)}</b><small>${f.targets ?? 0} target · ${f.stops ?? 0} stop · ${f.time_exits ?? 0} time</small></div>
    <div class="pf-kpi"><span>Median MFE / MAE</span><b><span class="good">${fmtSignedR(f.median_mfe_r)}</span> / <span class="bad">${fmtSignedR(f.median_mae_r)}</span></b><small>path n=${f.n_with_path ?? 0}</small></div>
    <div class="pf-kpi"><span>Share of the best point kept</span><b class="${sgn(f.median_edge_efficiency)}">${pct(f.median_edge_efficiency, 0)}</b><small>realized R / MFE</small></div>
    <div class="pf-kpi"><span>Win MAE / Loss MFE</span><b>${fmtSignedR(f.winners_median_mae_r)} / ${fmtSignedR(f.losers_median_mfe_r)}</b><small>stop heat vs giveback</small></div>
    <div class="pf-kpi"><span>Median Fill / Hold</span><b>${fmtDurMin(f.median_time_to_fill_min)} / ${fmtDurMin(f.median_hold_min)}</b><small>15m candle resolution</small></div>
  </div>`;
  const tagChips = Array.isArray(f.by_setup_tag) && f.by_setup_tag.length
    ? `<div class="pf-greek-bar"><span class="muted" style="font-size:11px;align-self:center">By setup tag:</span>${f.by_setup_tag.map(g => `<span class="pf-tag setup">${esc(g.setup_tag)} · n=${g.total}${ok(g.mean_r) ? ' · ' + fmtSignedR(g.mean_r) : ''}</span>`).join('')}</div>`
    : '';
  const tbl = !filtered.length
    ? '<p class="muted">No plans match this filter yet. Check odds on a level in Levels and click <b>Log paper plan</b>.</p>'
    : `<div class="scroll"><table><thead><tr><th># / Logged</th><th>Coin</th><th>Entry / Stop / Target</th><th class="n">No-Edge P(T)</th><th>Status</th><th class="n">R</th><th class="n">MAE / MFE</th><th class="n">Eff</th><th class="n">Fill / Hold</th><th>Thesis &amp; Context</th></tr></thead><tbody>${filtered.map(p => {
        const pPred = ok(p.p_target_no_lean) ? pct(p.p_target_no_lean, 0) : pct(p.p_target_geometry, 0);
        const mm = (ok(p.mae_r) || ok(p.mfe_r))
          ? `<span class="bad">${fmtSignedR(p.mae_r)}</span> / <span class="good">${fmtSignedR(p.mfe_r)}</span>`
          : '<span class="muted">n/a</span>';
        const dur = (ok(p.time_to_fill_min) || ok(p.hold_min))
          ? `${fmtDurMin(p.time_to_fill_min)} / ${fmtDurMin(p.hold_min)}`
          : '<span class="muted">n/a</span>';
        const ctxParts = [];
        if (p.setup_tag) ctxParts.push(`<span class="pf-tag setup">${esc(p.setup_tag)}</span>`);
        if (p.chart_read_stance) ctxParts.push(`<span class="pf-tag stance">${p.chart_read_interval ? esc(p.chart_read_interval.toUpperCase()) + ' · ' : ''}${esc(p.chart_read_stance)}</span>`);
        if (p.thesis_note) ctxParts.push(`<span class="pf-note">${esc(p.thesis_note)}</span>`);
        return `<tr class="row"><td>#${p.id}<br/><span class="muted" style="font-size:10.5px">${when(p.logged_ms)}</span></td>
          <td>${coinBtn(p.coin)} <span class="${p.side === 'long' ? 'good' : 'bad'}">${esc(p.side)}</span></td>
          <td class="mono">${px(p.entry)}<br/><span class="muted" style="font-size:10.5px">S ${px(p.stop)} · T ${px(p.target)}</span></td>
          <td class="n">${pPred}</td>
          <td>${statusPill(p.status)}</td>
          <td class="n ${sgn(p.r_multiple)}"><b>${fmtSignedR(p.r_multiple)}</b></td>
          <td class="n">${mm}</td>
          <td class="n ${sgn(p.edge_efficiency)}">${pct(p.edge_efficiency, 0)}</td>
          <td class="n muted">${dur}</td>
          <td>${ctxParts.length ? ctxParts.join(' ') : '<span class="muted">—</span>'}</td></tr>`;
      }).join('')}</tbody></table></div>`;
  return `<div class="lv-head" style="margin-bottom:8px"><h2>Paper plans and how they went${d.resolved_now ? ` <span class="pill good">+${d.resolved_now} resolved</span>` : ''}</h2>${headActs}</div>
    ${kpis}
    <div class="pf-charts">
      <div class="pf-chart-box"><h3><span>Calibration Reliability</span><span class="muted" style="font-size:11px">predicted vs actual</span></h3>${planCalSvg(cal)}</div>
      <div class="pf-chart-box"><h3><span>MAE vs MFE Path Scatter</span><span class="muted" style="font-size:11px">stop heat vs peak R</span></h3>${planScatterSvg(plans)}</div>
    </div>
    ${tagChips}
    <div class="lv-acts" style="margin-bottom:8px">${fBtn('all', 'All', plans.length)}${fBtn('open', 'Open', f.open ?? 0)}${fBtn('resolved', 'Resolved', f.resolved ?? 0)}${fBtn('unfilled', 'Unfilled', f.unfilled ?? 0)}</div>
    ${tbl}`;
}
function paintPlanJournal() {
  const el = $('book-plans-wrap');
  if (S.tab === 'book' && el) el.innerHTML = planJournalSection();
}
async function loadPlans(force) {
  const st = S.plans;
  if (!force && st.data && (Date.now() - st.at) < 30000) return;
  const seq = ++st.seq;
  st.loading = true; st.error = '';
  paintPlanJournal();
  try {
    const res = await api('plans');
    if (seq !== st.seq) return;
    st.data = res; st.at = Date.now(); st.loading = false; st.error = '';
  } catch (err) {
    if (seq !== st.seq) return;
    st.loading = false; st.error = err.message;
  }
  paintPlanJournal();
  if (levelsOpen() && S.levels.result) {
    const act = document.activeElement;
    if (!act || !['INPUT', 'SELECT', 'TEXTAREA'].includes(act.tagName)) paintPlan();
  }
}
function cryptoExecCoachSection() {
  const ec = (S.execCoach && S.execCoach.data) || null;
  if (!ec) return '<div class="lv-head"><h2>How well your orders fill</h2></div><p class="muted">Reading your orders…</p>';
  const st = String(ec.status || 'COLLECTING');
  const sev = st === 'HIGH_MISS_RATE' ? 'sev-danger' : st === 'TAKER_HEAVY' ? 'sev-warn' : st === 'HEALTHY' ? 'sev-optimal' : 'sev-info';
  const mfr = ok(ec.maker_fill_rate) ? pct(ec.maker_fill_rate, 0) : na;
  const msh = ok(ec.maker_share) ? pct(ec.maker_share, 0) : na;
  const pfr = ok(ec.plan_fill_rate) ? pct(ec.plan_fill_rate, 0) : na;
  const ttf = ok(ec.plan_median_ttf_min) ? num(ec.plan_median_ttf_min, 0) + ' min' : na;
  return `<div class="lv-head"><h2>How well your orders fill</h2><span class="tier ${st === 'HEALTHY' ? 'LEAD' : st === 'COLLECTING' ? 'NONE' : 'SPECULATIVE'}">${esc(st.replace(/_/g, ' '))}</span></div>
    <div class="ec-banner ${sev}">
      <div class="ec-banner-head"><span>${esc(ec.coaching_note || '')}</span></div>
    </div>
    <div class="pf-kpis">
      <div class="pf-kpi"><span>Resting orders filled</span><b class="${ok(ec.maker_fill_rate) && ec.maker_fill_rate < 0.45 ? 'bad' : 'good'}">${mfr}</b><small>${ec.maker_orders_filled || 0} filled · ${ec.maker_orders_missed || 0} missed · ${ec.maker_orders_resting || 0} resting</small></div>
      <div class="pf-kpi"><span>Entries made with a resting order</span><b>${msh}</b><small>${ec.desk_positions_maker || 0} resting, ${ec.desk_positions_taker || 0} at the market price</small></div>
      <div class="pf-kpi"><span>Entry fees saved, estimate</span><b class="good">${usd(ec.estimated_fee_saved_usd || 0, 2)}</b><small>against entering at the market price</small></div>
      <div class="pf-kpi"><span>Plans that filled</span><b>${pfr}</b><small>${ec.plan_unfilled_count || 0} of ${ec.plan_total_resolved || 0} never filled${ok(ec.plan_median_ttf_min) ? `, the rest typically in ${ttf}` : ''}</small></div>
    </div>`;
}
function paintCryptoExecCoach() {
  const el = $('book-exec-coach-wrap');
  if (el) el.innerHTML = cryptoExecCoachSection();
}
async function loadCryptoExecCoach(force) {
  const st = S.execCoach;
  if (!force && st.data && (Date.now() - st.at) < 30000) return;
  st.loading = true;
  try {
    st.data = await api('execution-coach');
    st.at = Date.now();
    st.error = '';
  } catch (err) {
    st.error = err.message;
  } finally {
    st.loading = false;
    paintCryptoExecCoach();
  }
}
function renderBook(s) {
  const p = s.paper, u = p.summary, w = s.wallet, tags = S.data.close_tags;
  $('tab-book').innerHTML = `<div class="grid">
  <div class="c8 box"><h2>Paper positions</h2>${p.open.map(x=>positionBlock(x,false)).join('') || '<p class="muted">No open paper positions.</p>'}</div>
  <div class="c4 box"><h2>Paper results</h2><dl><dt>Equity</dt><dd>${usd(s.book.equity_usd,2)}</dd><dt>Closed trades</dt><dd>${u.closed_trades}</dd><dt>Realized</dt><dd class="${sgn(u.realized_pnl_usd)}">${susd(u.realized_pnl_usd,2)}</dd><dt>Win rate</dt><dd>${pct(u.win_rate,0)}</dd><dt>Average result</dt><dd>${ok(u.avg_r)?num(u.avg_r)+'R':na}</dd><dt>Profit factor</dt><dd>${num(u.profit_factor)}</dd><dt>Worst drawdown</dt><dd>${pct(u.max_drawdown_frac)}</dd><dt>Resting orders filled</dt><dd>${ok(u.fill_rate)?pct(u.fill_rate,0)+' of '+u.orders_placed:na}</dd><dt>Fees</dt><dd>${usd(u.fees_usd,2)}</dd><dt>Funding</dt><dd>${susd(u.funding_usd,2)}</dd></dl><p style="margin-top:12px"><a class="btn" href="/crypto/api/paper/export">Download tax CSV</a></p></div>
  <div class="c12 box" id="book-exec-coach-wrap">${cryptoExecCoachSection()}</div>
  <div class="c12 box" id="book-plans-wrap">${planJournalSection()}</div>
  <div class="c12 box"><h2>Equity after each closed trade</h2><div id="ch-eq"></div></div>
  <div class="c12 box"><h2>Closed trades</h2>${!p.closed.length?'<p class="muted">Closed trades appear here. Tag each one with why it ended.</p>':`<div class="scroll"><table><thead><tr><th>Closed</th><th>Trade</th><th>Playbook</th><th class="n">Entry</th><th class="n">Exit</th><th>How it ended</th><th class="n">Funding</th><th class="n">Result</th><th class="n">R</th><th>Why</th></tr></thead><tbody>${p.closed.map(x=>`<tr class="row"><td>${when(x.closed_ms)}</td><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td>${esc(x.playbook)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.exit_px)}</td><td class="${x.exit_reason==='liquidation'?'liq':''}">${words(x.exit_reason)}</td><td class="n">${susd(x.funding_usd,2)}</td><td class="n ${sgn(x.realized_pnl_usd)}">${susd(x.realized_pnl_usd,2)}</td><td class="n">${num(x.r_multiple)}</td><td><select data-tag="${x.id}" aria-label="Why trade ${x.id} ended"><option value="">Choose…</option>${tags.map(t=>`<option value="${esc(t)}" ${t===x.close_tag?'selected':''}>${words(t)}</option>`).join('')}</select></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Live Hyperliquid account</h2>${w.status==='LIVE'?`<div class="two"><dl><dt>Account value</dt><dd>${usd(w.account_value_usd,2)}</dd><dt>Withdrawable</dt><dd>${usd(w.withdrawable_usd,2)}</dd><dt>Leverage</dt><dd>${num(w.account_leverage)}x</dd></dl><dl><dt>Cross margin used</dt><dd class="${w.cross_margin_ratio>0.5?'liq':''}">${pct(w.cross_margin_ratio,0)} (100% liquidates)</dd><dt>Risk to stops</dt><dd>${usd(w.open_risk_usd,2)}</dd><dt>Without a stop</dt><dd class="${w.unprotected_notional_usd>0?'warn':''}">${usd(w.unprotected_notional_usd,2)}</dd></dl></div>${w.positions.map(x=>positionBlock(x,true)).join('')||'<p class="muted">No open positions.</p>'}`:`<p class="${w.status==='ERROR'?'liq':'muted'}">${esc(w.note)}</p>`}
  <p class="muted">Read only. This desk cannot place, change or cancel an order.</p></div></div>`;
  if (S.tab==='book') { loadCryptoExecCoach(false); chart('ch-eq', {h:180, series:[{name:'Equity', color:'var(--long)', pts:[[0,s.profile.bankroll_usd],...u.equity_curve.map((q,i)=>[i+1,q.equity_usd])].filter((_,i,a)=>a.length>1)}], yf:v=>usd(v), xf:v=>'trade '+Math.round(v), label:'Paper equity', tip:q=>`after trade ${q[0]}: ${usd(q[1],2)}`, empty:'The curve starts with your first closed trade.'}); }
}
const FIELDS = [['bankroll_usd','Bankroll, dollars'],['risk_per_trade_pct','Risk per trade, %'],['max_portfolio_heat_pct','Heat budget, %'],['daily_loss_limit_pct','Daily loss limit, %'],['target_annual_vol','Target volatility (0.40 = 40%)'],['max_leverage_cap','Leverage cap, x'],['liq_safety_buffer','Liquidation buffer, stops'],['hl_fee_tier','Hyperliquid fee tier, 0 to 6'],['hl_staking_discount_pct','HYPE staking discount, %'],['min_24h_volume_usd','Minimum daily volume, dollars'],['min_oi_usd','Minimum open interest, dollars']];
function renderLab(s) {
  const sh = s.shadow;
  $('tab-lab').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Walk-forward results</h2><p class="muted">Rules fixed in advance and registered before the data was read. Each bar is one untouched 20-day block, net of fees, stop slippage and hourly funding.</p>
  ${s.scoreboard.map((r,i)=>`<div class="pos"><div class="top"><span class="name">${esc(r.label)}</span>${r.tested?tier(r.status):tier('')}${r.tested?`<span>${r.passing} of ${r.windows} blocks positive</span><span>Sharpe ${num(r.sharpe)}</span><span>t ${num(r.tstat)}</span><span>${num(r.maker_bps,0)} bps resting</span><span>${num(r.taker_bps,0)} bps crossing</span><span>${num(r.stress2x_bps,0)} bps at double cost</span><span>drawdown ${num(r.max_drawdown_pct,0)}%</span><span>${r.trades} trades</span>`:'<span class="muted">not tested</span>'}</div>${r.tested?`<p class="muted">${esc(r.notes)}</p><div id="ch-b${i}"></div>`:''}</div>`).join('')}</div>
  <div class="c6 box"><h2>Forward sample</h2><p>Every signal is logged by rule, with no choice about which ones count. Results stay unread until ${esc(sh.read_date)}.</p><div class="scroll"><table><thead><tr><th>Playbook</th><th class="n">Logged</th><th class="n">Open</th><th class="n">Closed</th><th class="n">Never filled</th></tr></thead><tbody>${s.scoreboard.map(r=>{const q=(sh.by_playbook||{})[r.playbook_id]||{};return `<tr><td>${esc(r.label)}</td><td class="n">${q.total||0}</td><td class="n">${q.open||0}</td><td class="n">${q.closed||0}</td><td class="n">${q.unfilled||0}</td></tr>`;}).join('')}</tbody></table></div></div>
  <div class="c6 box"><h2>Settings</h2><form id="f-prof"><div class="two">${FIELDS.map(([k,l])=>`<label class="f">${l}<input name="${k}" type="number" step="any" value="${esc(s.profile[k])}"/></label>`).join('')}
  <label class="f">Order type<select name="default_order_mode"><option value="maker_alo" ${s.profile.default_order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${s.profile.default_order_mode==='taker'?'selected':''}>Crossing the spread</option></select></label></div>
  <label class="f" style="margin-top:10px">Hyperliquid address, public 0x only<input name="hl_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.hl_wallet_address||'')}"/></label>
  <label class="f" style="margin-top:10px">Solana address, public only<input name="solana_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.solana_wallet_address||'')}"/></label>
  <p class="muted" style="margin-top:10px">Never enter a private key or seed phrase. The desk refuses them.</p><button class="btn go">Save settings</button> <span id="prof-msg" class="muted" role="status"></span></form></div></div>`;
  if (S.tab==='lab') s.scoreboard.forEach((r,i) => r.tested && chart('ch-b'+i, {kind:'bar', h:130, zero:true, series:[{name:r.label, pts:(r.blocks||[]).map((q,j)=>[j,q[1]])}], yf:v=>num(v,1)+'%', label:r.label+' net return by test block', tip:(q,j)=>`${new Date(r.blocks[j][0]).toISOString().slice(0,10)}: ${num(q[1],2)}%`}));
}
/* ── Trade lab: multi-model directional & leverage simulator ─────────── */
let simTimer = null;
function renderDistRail(id, plan, dist, viewTilted, ob) {
  const el = $(id); if (!el || !plan || !ok(plan.entry_px)) return;
  const W = Math.max(320, el.clientWidth || 860), H = 148, yAxis = 98, yTop = 14, long = plan.side !== 'short';
  const r = plan.rail || {};
  const stopD = ok(r.stop) ? Math.abs(r.entry - r.stop) : r.entry * 0.05;
  const cap = long ? r.entry - 5 * stopD : r.entry + 5 * stopD;
  const far = ok(r.liq) && (long ? r.liq < cap : r.liq > cap);
  const liq = !ok(r.liq) ? null : far ? cap : r.liq;
  const dpts = (dist && Array.isArray(dist.points)) ? dist.points : [];
  const xs = [r.entry, r.stop, r.target, r.mark, liq, ...dpts.map(p => p.px)].filter(ok);
  if (liq === null) xs.push(cap);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  const pad = (hi - lo) * 0.04 || r.entry * 0.01; lo -= pad; hi += pad;
  const X = v => Math.max(0, Math.min(W, (v - lo) / (hi - lo) * W));
  const Yd = h => yAxis - 10 - Math.max(0, Math.min(1, h)) * (yAxis - 10 - yTop);

  let g = '';
  // Shaded zones behind the density curve
  if (liq !== null) {
    const lx0 = long ? 0 : X(liq), lx1 = long ? X(liq) : W;
    g += `<rect x="${lx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, lx1 - lx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--crimson-fill)" fill-opacity=".28"/>`;
  }
  if (ok(r.stop)) {
    g += `<rect x="${Math.min(X(r.stop), X(r.entry)).toFixed(1)}" y="${yTop}" width="${Math.abs(X(r.stop) - X(r.entry)).toFixed(1)}" height="${yAxis - yTop}" fill="var(--risk)" fill-opacity=".55"/>`;
  }
  if (ok(r.target)) {
    const tx0 = long ? X(r.target) : 0, tx1 = long ? W : X(r.target);
    g += `<rect x="${tx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, tx1 - tx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--good)" fill-opacity=".10"/>`;
  }
  // L2 resting order book depth bars (execution overlay only — never alters model density)
  const obPts = (ob && ob.available && Array.isArray(ob.depth_profile))
    ? ob.depth_profile.filter(lv => ok(lv.px) && ok(lv.usd) && lv.px >= lo && lv.px <= hi)
    : [];
  if (obPts.length) {
    const maxUsd = Math.max(...obPts.map(lv => lv.usd), 1);
    const maxBarH = (yAxis - 10 - yTop) * 0.52;
    const barW = Math.max(2.5, Math.min(8, W / Math.max(obPts.length * 1.6, 30)));
    obPts.forEach(lv => {
      const h = Math.max(2, (lv.usd / maxUsd) * maxBarH);
      const bx = X(lv.px) - barW / 2;
      const by = (yAxis - 10) - h;
      const isSpoof = !!lv.spoof_risk || lv.classification === 'concentrated_spoofable';
      const isStruct = lv.classification === 'structural_shelf';
      const fill = isSpoof ? 'var(--crimson)' : isStruct ? (lv.side === 'bid' ? 'var(--good)' : 'var(--amber)') : 'var(--muted)';
      const op = isSpoof ? '.50' : isStruct ? '.36' : '.20';
      const stroke = isSpoof ? ' stroke="var(--crimson)" stroke-width="1" stroke-dasharray="2 2"' : '';
      g += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" fill-opacity="${op}"${stroke}/>`;
    });
  }
  // Density polygons
  if (dpts.length > 2) {
    const baseY = (yAxis - 10).toFixed(1);
    const mLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.market).toFixed(1)).join(' ');
    const mArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${mLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
    g += `<polygon points="${mArea}" fill="var(--short)" fill-opacity=".18"/><polyline fill="none" stroke="var(--short)" stroke-width="1.6" points="${mLine}"/>`;
    if (viewTilted) {
      const vLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.view).toFixed(1)).join(' ');
      const vArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${vLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
      g += `<polygon points="${vArea}" fill="var(--amber)" fill-opacity=".16"/><polyline fill="none" stroke="var(--amber)" stroke-width="2" points="${vLine}"/>`;
    }
  }
  // To-scale liquidation rail at bottom
  const band = (a, b, fill) => `<rect x="${Math.min(X(a), X(b)).toFixed(1)}" y="${yAxis - 5}" width="${Math.abs(X(a) - X(b)).toFixed(1)}" height="10" fill="${fill}"/>`;
  const tick = (v, c, w = 2) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yAxis - 9}" y2="${yAxis + 9}" stroke="${c}" stroke-width="${w}"/>`;
  const vline = (v, c) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yTop}" y2="${yAxis - 10}" stroke="${c}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
  g += `<line x1="0" x2="${W}" y1="${yAxis}" y2="${yAxis}" stroke="var(--line)"/>`;
  if (liq !== null) g += vline(liq, 'var(--crimson)') + band(long ? lo : liq, long ? liq : hi, 'var(--crimson-fill)') + tick(liq, 'var(--crimson)');
  if (ok(r.stop)) g += vline(r.stop, 'var(--strong)') + band(r.stop, r.entry, 'var(--risk)') + tick(r.stop, 'var(--strong)');
  if (ok(r.target)) g += vline(r.target, 'var(--good)') + tick(r.target, 'var(--good)');
  g += vline(r.entry, 'var(--amber)') + tick(r.entry, 'var(--amber)');
  if (ok(r.mark)) g += `<circle cx="${X(r.mark).toFixed(1)}" cy="${yAxis}" r="4.5" fill="var(--strong)" stroke="var(--surface)" stroke-width="2"/>`;

  const placed = [];
  const lab = (v, text, row, c) => {
    const x = X(v), a = x < 64 ? 'start' : x > W - 64 ? 'end' : 'middle';
    let y = row === 0 ? yAxis + 22 : yAxis + 37;
    if (placed.some(p => p.row === row && Math.abs(p.x - x) < 92)) y = row === 0 ? yAxis + 37 : yAxis + 22;
    placed.push({x, row});
    return `<text x="${x.toFixed(1)}" y="${y}" text-anchor="${a}" style="fill:${c || 'var(--muted)'}">${text}</text>`;
  };
  if (liq !== null) g += lab(liq, (far && long ? '◂ ' : '') + 'liq ' + px(r.liq) + (far && !long ? ' ▸' : ''), 0, 'var(--crimson)');
  if (ok(r.stop)) g += lab(r.stop, 'stop ' + px(r.stop), 1, 'var(--ink)');
  g += lab(r.entry, 'entry ' + px(r.entry), 0, 'var(--amber)');
  if (ok(r.target)) g += lab(r.target, 'target ' + px(r.target), 1, 'var(--good)');
  g += `<line class="xh" y1="${yTop}" y2="${yAxis + 9}" stroke="var(--strong)" stroke-dasharray="2 3" visibility="hidden"/>`;

  const srcLbl = dist && dist.source === 'deribit_svi' ? 'Deribit SVI options density' : 'Student-t fat-tail density';
  const obLeg = obPts.length ? '<span><i style="background:var(--good)"></i>L2 structural bids</span><span><i style="background:var(--crimson)"></i>L2 concentrated/spoofable (n≤3)</span>' : '';
  const leg = `<div class="legend"><span><i style="background:var(--short)"></i>${esc(srcLbl)}</span>${viewTilted ? '<span><i style="background:var(--amber)"></i>Your tilted view</span>' : ''}${obLeg}<span><i style="background:var(--crimson)"></i>Liquidation</span><span><i style="background:var(--good)"></i>Target</span></div>`;
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Price distribution, L2 depth overlay and liquidation rail">${g}</svg>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('.xh');
  svg.onmousemove = e => {
    const b = svg.getBoundingClientRect(), mx = Math.max(0, Math.min(W, (e.clientX - b.left) * W / b.width));
    const pAt = lo + (mx / W) * (hi - lo), move = (pAt - plan.entry_px) / plan.entry_px;
    const sign = long ? 1 : -1;
    let pnl = plan.notional_usd * sign * move;
    let zone = '';
    if (ok(plan.liq_px) && ((long && pAt <= plan.liq_px) || (!long && pAt >= plan.liq_px))) { pnl = -plan.margin_usd; zone = ' (past liquidation)'; }
    else if ((long && pAt <= plan.stop_px) || (!long && pAt >= plan.stop_px)) zone = ' (past stop)';
    else if (ok(plan.target_px) && ((long && pAt >= plan.target_px) || (!long && pAt <= plan.target_px))) zone = ' (past target)';
    let obTxt = '';
    if (obPts.length) {
      let bestLv = null, bestDist = Infinity;
      for (const lv of obPts) {
        const dFrac = Math.abs(lv.px - pAt) / Math.max(pAt, 1e-9);
        if (dFrac < bestDist) { bestDist = dFrac; bestLv = lv; }
      }
      if (bestLv && bestDist <= 0.008) {
        const nStr = ok(bestLv.n) ? ` · n=${bestLv.n}` : '';
        obTxt = `<br/>L2 ${esc(bestLv.side)} @ ${px(bestLv.px)}: ${usd(bestLv.usd, 0)}${esc(nStr)} (${esc(words(bestLv.classification || ''))})`;
      }
    }
    xh.setAttribute('x1', mx.toFixed(1)); xh.setAttribute('x2', mx.toFixed(1)); xh.setAttribute('visibility', 'visible');
    tip(e, `<b>${px(pAt)}</b> (${spct(move, 2)})${esc(zone)}<br/>Gross PnL ${susd(pnl, 2)} (${num(pnl / Math.max(plan.risk_usd, 1), 2)}R)${obTxt}`);
  };
  svg.onmouseleave = () => { xh.setAttribute('visibility', 'hidden'); tip(); };
}

function renderKellySvg(id, kZero, kView, viewTilted) {
  const el = $(id); if (!el) return;
  const active = viewTilted && kView && kView.available ? kView : kZero;
  if (!active || !active.available || !active.curve || !active.curve.length) {
    el.innerHTML = '<p class="muted">Kelly curve unavailable.</p>'; return;
  }
  const series = [];
  if (kZero && kZero.available && kZero.curve.length) {
    series.push({name:'Zero drift', color:'var(--muted)', pts:kZero.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  if (viewTilted && kView && kView.available && kView.curve.length) {
    series.push({name:'Your view', color:'var(--good)', pts:kView.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  chart(id, {
    h:195, zero:true, series,
    xf:v => num(v, 1) + '% risk', yf:v => (v >= 0 ? '+' : '') + num(v, 2) + '%',
    label:'Expected compound log growth per trade vs risk percent',
    tip:p => `Risk ${num(p[0], 2)}%: growth ${p[1] >= 0 ? '+' : ''}${num(p[1], 3)}%/trade<br/>P(20% drawdown in 25 trades): ${pct(p[2].p_dd_20_in_25, 0)}`
  });
}

function heatmapHtml(frontier, stopFrac, holdH) {
  if (!frontier || !frontier.rows || !frontier.rows.length) return '<p class="muted">Frontier unavailable.</p>';
  const bg = p => p < 0.35 ? 'color-mix(in srgb,var(--crimson-fill) 55%,var(--bg))'
    : p < 0.65 ? 'color-mix(in srgb,var(--amber) 24%,var(--bg))'
    : 'color-mix(in srgb,var(--good) 24%,var(--bg))';
  return `<div class="scroll"><table class="hm"><thead><tr><th>Hold \\ Stop</th>${frontier.stop_labels.map(l => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>
  ${frontier.rows.map(r => `<tr><th>${hrs(r.hold_hours)}</th>${r.cells.map(c => {
    const act = Math.abs(c.stop_dist_frac - stopFrac) < 0.008 && Math.abs(r.hold_hours - holdH) < 1;
    const tipTxt = `${c.stop_label} (${pct(c.stop_dist_frac, 1)}) over ${hrs(r.hold_hours)}: ${pct(c.p_survive_stop, 0)} survive noise, max safe ${num(c.max_safe_leverage, 1)}x${c.liq_trap ? ' — LIQ TRAP at current leverage' : ''}. Click to apply.`;
    return `<td class="${c.liq_trap ? 'trap' : ''} ${act ? 'act' : ''}" style="background:${bg(c.p_survive_stop)}" data-hm="${(c.stop_dist_frac * 100).toFixed(2)}|${r.hold_hours}" data-tip="${esc(tipTxt)}"><b>${pct(c.p_survive_stop, 0)}</b><small>${c.liq_trap ? 'trap · ' : ''}safe ${num(c.max_safe_leverage, 1)}x</small></td>`;
  }).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function mirrorCardHtml(sideData, label, active) {
  const pl = sideData.plan, rq = sideData.required_edge, mc = sideData.models.monte_carlo.zero_drift;
  const fTxt = rq.funding_is_tailwind ? `earns ${usd(Math.abs(rq.funding_cost_usd), 2)}` : `pays ${usd(rq.funding_cost_usd, 2)}`;
  return `<div class="box" style="${active ? 'border-color:var(--amber)' : ''}">
    <div class="pos" style="padding-top:0"><div class="top"><span class="name ${pl.side === 'long' ? 'lean-long' : 'lean-short'}">${esc(label)} (${esc(pl.side)})</span>
      <span>${usd(pl.notional_usd)} @ ${num(pl.leverage, 2)}x</span><span class="muted">safe max ${num(pl.max_safe_leverage, 2)}x</span>
      ${!active ? `<button class="btn" data-flip-side="${esc(pl.side)}">Switch to ${esc(pl.side)}</button>` : '<span class="tag">selected</span>'}</div>
    ${rail(pl.rail, true, 540)}</div>
    <dl style="margin-top:8px">
      <dt>Stop / Target</dt><dd>${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)}) / ${ok(pl.target_px) ? px(pl.target_px) : 'clock exit'}</dd>
      <dt>Liquidation</dt><dd class="liq">${ok(pl.liq_px) ? px(pl.liq_px) + ' (' + pct(pl.liq_dist_frac, 0) + ' away)' : 'none at entry'}${pl.liq_trap ? ' · TRAP' : ''}</dd>
      <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${fTxt} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
      <dt>Entry / stop slippage</dt><dd>${num(pl.entry_slip_bps, 1)} / ${num(pl.exit_slip_bps, 1)} bps (${esc(pl.slippage_source)})</dd>
      <dt>Zero-EV drift needed</dt><dd>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) + ' favorable' : na}</dd>
      <dt>MC zero-drift (Target / Stop / EV)</dt><dd>${pct(mc.p_target, 0)} / ${pct(mc.p_stop, 0)} / ${evTxt(mc)}</dd>
    </dl></div>`;
}

function modelsTableHtml(m, viewTilted) {
  const row = (name, sub, d, isOpt) => {
    if (!d || !d.available) return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td><td colspan="7" class="muted">${esc((d && d.reason) || 'Unavailable.')}</td></tr>`;
    if (isOpt) {
      return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
        <td class="n">${ok(d.p_touch_target) ? pct(d.p_touch_target, 0) + ' touch' : na}</td>
        <td class="n">${ok(d.p_touch_stop) ? pct(d.p_touch_stop, 0) + ' touch' : na}</td>
        <td class="n liq">${ok(d.p_touch_liq) ? pct(d.p_touch_liq, 0) + ' touch' : '0%'}</td>
        <td class="n muted">terminal</td>
        <td class="n">${pct(d.p_profit_terminal, 0)}</td>
        <td class="n muted" colspan="2">1σ move ${pct(m.deribit.one_sigma_frac, 1)} · 25Δ skew ${spct(m.deribit.skew_25d, 1)}</td></tr>`;
    }
    const q = d.quantiles_r || {};
    return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
      <td class="n good">${pct(d.p_target, 0)}</td><td class="n warn">${pct(d.p_stop, 0)}</td><td class="n liq">${pct(d.p_liq, 0)}</td>
      <td class="n muted">${pct(d.p_time_exit, 0)}</td><td class="n">${pct(d.p_profit, 0)}</td>
      <td class="n">${evTxt(d)}<br/><span class="muted">${num(d.ev_r, 2)}R</span></td>
      <td class="n muted">${ok(q.p05) ? num(q.p05, 2) + 'R' : na} / ${ok(q.cvar_05) ? num(q.cvar_05, 2) + 'R' : na}</td></tr>`;
  };
  const emp = m.empirical || {}, mc = m.monte_carlo || {}, der = m.deribit || {};
  const empAll = emp.all_history || {}, empVol = emp.vol_matched || {};
  let rows = row('Empirical history (all)', emp.available ? `${emp.bar_interval} bars · ${empAll.n_windows} windows` : 'historical OHLC', emp.available ? empAll : emp, false);
  if (empVol.available) rows += row('Empirical history (similar vol)', `${empVol.n_windows} windows in RV band`, empVol, false);
  rows += row('Fat-tail Student-t MC (zero drift)', `df ${num(mc.df_t, 1)} · vol ${pct(mc.sigma_base, 0)} (${mc.sigma_source})`, mc.zero_drift, false);
  if (viewTilted) rows += row('Fat-tail Student-t MC (your view)', `drift ${spct(mc.user_view.drift_horizon_pct, 1)} · vol ${pct(mc.sigma_view, 0)}`, mc.user_view, false);
  rows += row('Deribit SVI options (Market Q)', der.available ? `risk-neutral · ${der.interpolation_mode}` : 'options surface', der.available ? {...der.market_q, available:true} : der, true);
  if (der.available && viewTilted) rows += row('Deribit SVI options (your view)', 'view-tilted density', {...der.view_p, available:true}, true);
  return `<div class="scroll"><table><thead><tr><th>Model</th><th class="n">Target 1st</th><th class="n">Stop 1st</th><th class="n">Liquidated</th><th class="n">Time exit</th><th class="n">P(profit)</th><th class="n">Net EV</th><th class="n">p05 / CVaR 5%</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted">Checked on 2020 to 2026 weeks: the fat-tail model, which holds the last 20 days' volatility constant, understated big moves (its 95% range held 90% to 91% of weeks). For stop and liquidation odds that passed their check, use <button class="link" data-tab="odds">7 Odds</button>.</p>`;
}

function orderbookHtml(ob) {
  if (!ob || !ob.available) {
    return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls</h2><p class="muted">${esc((ob && ob.reason) || 'L2 order book unavailable (offline or not fetched).')}</p></div>`;
  }
  const clsBadge = w => {
    if (w.classification === 'structural_shelf') return '<span class="good">Structural shelf</span>';
    if (w.classification === 'concentrated_spoofable' || w.spoof_risk) return '<span class="liq">Concentrated / Spoofable</span>';
    if (w.classification === 'mixed_cluster') return '<span class="warn">Mixed cluster</span>';
    return '<span class="muted">n unknown</span>';
  };
  const persTxt = w => {
    if (!w.persistence_total || w.persistence_status === 'no_history') return '<span class="muted">no history</span>';
    const cls = w.persistence_status === 'persistent' ? 'good' : 'warn';
    return `<span class="${cls}">${esc(words(w.persistence_status))} (${w.persistence_hits}/${w.persistence_total})</span>`;
  };
  const wallTbl = (title, rows) => `<div><h3 style="margin:6px 0;font-size:13px">${esc(title)}</h3>${rows && rows.length ? `<div class="scroll"><table><thead><tr><th class="n">Price</th><th class="n">Dist</th><th class="n">USD</th><th class="n">Orders n</th><th class="n">Avg/Order</th><th>Class</th><th>Persistence</th></tr></thead><tbody>${rows.map(w => `<tr class="row"><td class="n">${px(w.px)}</td><td class="n">${spct(w.dist_pct, 2)}</td><td class="n">${usd(w.usd, 0)}</td><td class="n">${ok(w.n) ? w.n : na}</td><td class="n">${ok(w.avg_order_usd) ? usd(w.avg_order_usd, 0) : na}</td><td>${clsBadge(w)}</td><td>${persTxt(w)}</td></tr>`).join('')}</tbody></table></div>` : '<p class="muted">No dominant walls detected.</p>'}</div>`;
  const haz = ob.hazards || [];
  const hazHtml = haz.length
    ? `<div class="notice bad" style="margin:8px 0">${haz.map(h => `<div><b class="${h.severity === 'high' ? 'liq' : 'warn'}">[${esc(words(h.code))}]</b> <b>${esc(h.title)}:</b> ${esc(h.detail)}</div>`).join('')}</div>`
    : '<p class="good" style="margin:6px 0">No stop-sweep, target-wall stall, spoof-reliance, or stop air-pocket hazards detected on current levels.</p>';
  const alo = ob.maker_alo_suggestion;
  const aloHtml = alo ? `<div class="notice" style="margin:6px 0"><b>Maker ALO suggestion:</b> ${esc(alo.note || '')}</div>` : '';
  const bands = ob.bands || [];
  const bandTbl = bands.length ? `<div class="scroll"><table><thead><tr><th>Band</th><th class="n">Bid USD</th><th class="n">Ask USD</th><th class="n">Imbalance</th><th class="n">Bid n / Ask n</th><th>Coverage</th></tr></thead><tbody>${bands.map(b => `<tr class="row"><td><b>${esc(b.label)}</b> <span class="muted">(${esc(b.source || '')})</span></td><td class="n">${usd(b.bid_usd, 0)}</td><td class="n">${usd(b.ask_usd, 0)}</td><td class="n ${sgn(b.imbalance)}">${ok(b.imbalance) ? spct(b.imbalance, 1) : na}</td><td class="n">${ok(b.bid_orders_n) ? b.bid_orders_n : na} / ${ok(b.ask_orders_n) ? b.ask_orders_n : na}</td><td class="${b.covered ? 'good' : 'muted'}">${b.covered ? 'full' : 'partial'}</td></tr>`).join('')}</tbody></table></div>` : '';
  const spTxt = ok(ob.spread_bps) ? `${num(ob.spread_bps, 2)} bps spread` : 'spread n/a';
  const nBadge = ob.has_order_counts ? 'order counts (n) live' : 'order counts unavailable';
  return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls <span class="muted" style="font-weight:400">(${esc(spTxt)} · ${esc(nBadge)} · ${esc(ob.wall_resolution || 'fine')} book)</span></h2>
    ${hazHtml}${aloHtml}${bandTbl}
    <div class="two" style="margin-top:8px">${wallTbl('Resting Bid Walls (support)', ob.bid_walls)}${wallTbl('Resting Ask Walls (resistance)', ob.ask_walls)}</div>
    <p class="muted" style="margin-top:8px">${esc(ob.honest_note || '')}</p></div>`;
}

function paintSimOutput() {
  const out = $('tl-out'); if (!out) return;
  if (S.sim.error) { out.innerHTML = `<div class="notice bad">${esc(S.sim.error)}</div>`; return; }
  const d = S.sim.result;
  if (!d) { out.innerHTML = `<p class="muted ${S.sim.loading ? 'scanning' : ''}">${S.sim.loading ? 'Running triple-barrier models, options density and BTC stress…' : 'Choose a coin and parameters above to simulate.'}</p>`; return; }

  const p = d.primary, pl = p.plan, rq = p.required_edge, m = p.models;
  const viewTilted = Math.abs(d.view.drift_pct) > 1e-6 || Math.abs(d.view.vol_mult - 1.0) > 1e-6;
  const cmp = d.compass, cnt = cmp.counts;
  const tagLbl = t => t === 'historical_test' ? 'old history test' : t === 'structural_cost' ? 'structural cost' : 'market context';

  const chkList = Array.isArray(d.call_checks) ? d.call_checks : [];
  const chkHtml = chkList.length ? `<div style="margin-top:10px">${chkList.map(c => `<div class="${c.severity === 'warning' ? 'warn' : 'muted'}" style="margin-top:4px">${c.severity === 'warning' ? '▲ ' : '● '}${esc(c.text)}</div>`).join('')}</div>` : '';

  const compassHtml = `<div class="c12 box"><h2>Directional evidence compass <span class="muted" style="font-weight:400">(${cnt.long} long · ${cnt.short} short · ${cnt.neutral} neutral${cnt.unavailable ? ' · ' + cnt.unavailable + ' n/a' : ''})</span></h2>
    <div class="compass">${cmp.pillars.map(x => `<div class="pillar ${esc(x.lean)}" data-tip="${esc(x.detail)}"><div class="ptop"><span>${esc(x.label)}</span><span class="${x.lean === 'long' ? 'lean-long' : x.lean === 'short' ? 'lean-short' : 'muted'}">${esc(x.lean)}</span></div>
      <div class="pval">${esc(x.value)}</div><span class="tag">${esc(tagLbl(x.evidence_tag))}</span></div>`).join('')}</div>${chkHtml}</div>`;

  const gatesTxt = (pl.gates || []).length ? `<p class="liq" style="margin-top:8px">Gates: ${pl.gates.map(words).join(' · ')}</p>` : '';
  const warnTxt = (pl.warnings || []).map(w => `<p class="warn">${esc(w)}</p>`).join('');
  const mfFlags = (d.micro_flow && Array.isArray(d.micro_flow.flags)) ? d.micro_flow.flags : [];
  const mfHtml = mfFlags.length ? `<div class="lv-pills" style="margin-top:8px">${mfFlags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : ''}">${esc(f.text)}</span>`).join('')}</div>` : '';
  const ioTc = d.intraday_odds && d.intraday_odds.trade_check && d.intraday_odds.trade_check.p_stop;
  const ioHtml = ioTc ? `<p class="muted" style="margin-top:6px">Session-vol stop touch risk (${esc(d.intraday_odds.current_session)}, next 4h ${num(d.intraday_odds.next_4h_mult, 2)}x typical · ${esc(ioWord(d.intraday_odds))}): <b>4h ${pct(ioTc['4'], 0)}</b> · <b>12h ${pct(ioTc['12'], 0)}</b> · <b>24h ${pct(ioTc['24'], 0)}</b> · <b>48h ${pct(ioTc['48'], 0)}</b>.</p>` : '';
  const railHtml = `<div class="c12 box">
    <div class="pos" style="padding:0"><div class="top">
      <span class="name">${esc(d.coin)} ${esc(pl.side)} ${num(pl.leverage, 2)}x</span>
      <span>entry ${px(pl.entry_px)}</span><span>stop ${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)})</span>
      <span>${ok(pl.target_px) ? 'target ' + px(pl.target_px) + ' (' + num(pl.reward_risk_gross, 2) + 'R)' : 'clock exit ' + hrs(pl.hold_hours)}</span>
      <span class="liq">${ok(pl.liq_px) ? 'liq ' + px(pl.liq_px) + ' (' + num(pl.stop_to_liq_ratio, 1) + ' stops)' : 'unliquidatable at entry'}</span>
      <button class="btn go" id="b-tl-stage">Stage this plan</button>
    </div></div>
    <div id="tl-rail" style="margin-top:8px"></div>
    <div class="kpis">
      <div class="kpi"><span>Notional / Margin</span><b>${usd(pl.notional_usd)} / ${usd(pl.margin_usd)}</b></div>
      <div class="kpi"><span>Risk at stop</span><b>${usd(pl.risk_usd, 2)} (${num(pl.risk_pct, 2)}%)</b></div>
      <div class="kpi"><span>Max safe leverage</span><b>${num(pl.max_safe_leverage, 2)}x</b></div>
      <div class="kpi"><span>Break-even price</span><b>${px(rq.breakeven_px)} (${beMove(rq.breakeven_move_frac, pl.side === 'short', 2)})</b></div>
      <div class="kpi"><span>Zero-EV drift needed</span><b>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) : na}</b></div>
      <div class="kpi"><span>RV 20d / ATR 14d</span><b>${pct(d.rv20, 0)} / ${pct(d.atr_pct, 1)}</b></div>
    </div>${ioHtml}${mfHtml}${gatesTxt}${warnTxt}</div>`;

  const mirrorHtml = d.mirror ? `<div class="c12 box"><h2>Long vs Short mirror <span class="muted" style="font-weight:400">(same risk $, same stop %, same hold)</span></h2>
    ${d.mirror_summary && d.mirror_summary.highlights.length ? `<div class="notice">${d.mirror_summary.highlights.map(h => `<div>${esc(h)}</div>`).join('')}</div>` : ''}
    <div class="mirror">${mirrorCardHtml(pl.side === 'long' ? p : d.mirror, 'Long', pl.side === 'long')}${mirrorCardHtml(pl.side === 'short' ? p : d.mirror, 'Short', pl.side === 'short')}</div></div>` : '';

  const modelsHtml = `<div class="c12 box"><h2>Probability of success — 3 transparent models</h2>${modelsTableHtml(m, viewTilted)}</div>`;

  const kAct = viewTilted ? p.kelly.user_view : p.kelly.zero_drift;
  const reqKellyHtml = `<div class="c5 box"><h2>Required edge & cost inversion</h2><dl>
    <dt>Round-trip fees (${esc(words(pl.order_mode))})</dt><dd>${usd(rq.round_trip_fee_usd, 2)}</dd>
    <dt>Estimated slippage</dt><dd>${usd(rq.round_trip_slip_usd, 2)} (${esc(pl.slippage_source)})</dd>
    <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${rq.funding_is_tailwind ? 'earn ' : 'pay '}${usd(Math.abs(rq.funding_cost_usd), 2)} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
    <dt>Total friction</dt><dd>${susd(rq.total_friction_usd, 2)} (${num(rq.total_friction_bps, 1)} bps)</dd>
    <dt>Net win at target / loss at stop</dt><dd>${ok(rq.win_at_target_usd) ? usd(rq.win_at_target_usd, 2) : 'clock'} / -${usd(rq.loss_at_stop_usd, 2)}</dd>
    <dt>Break-even win rate</dt><dd>${ok(rq.breakeven_win_rate) ? pct(rq.breakeven_win_rate, 1) : na}</dd>
    <dt>Solved zero-EV horizon drift</dt><dd>${ok(rq.breakeven_drift_pct) ? spct(rq.breakeven_drift_pct, 2) + ' price move' : 'unreachable'}</dd>
  </dl></div>
  <div class="c7 box"><h2>Kelly compound growth & drawdown</h2>
    <p class="muted">${kAct && kAct.available ? `Full Kelly ${num(kAct.full_kelly_risk_pct, 2)}% · Half ${num(kAct.half_kelly_risk_pct, 2)}% · Quarter ${num(kAct.quarter_kelly_risk_pct, 2)}% risk/trade.${kAct.overbetting ? ' <b class="liq">Current risk is above Kelly for this model.</b>' : ''}` : 'Unavailable.'}</p>
    <div id="tl-kelly"></div></div>`;

  const hmHtml = `<div class="c12 box"><h2>Stop × hold-time survival frontier</h2><p class="muted">Probability of surviving normal noise without stopping out, plus max safe leverage. Click any cell to apply its stop and hold time.</p>${heatmapHtml(d.survival_frontier, pl.stop_dist_frac, pl.hold_hours)}</div>`;

  const veh = d.vehicles || {};
  const vehHtml = `<div class="c12 box"><h2>Vehicle comparison: perp vs option vs spread</h2>${veh.available ? `<p><b class="verdict">${esc(VERD[veh.verdict] || veh.verdict)}</b> — ${esc(veh.verdict_reason)}</p>
    <div class="scroll"><table><thead><tr><th>Vehicle</th><th class="n">Max loss</th><th class="n">Breakeven</th><th class="n">Carry / theta</th><th class="n">Market Q EV / PoP</th><th class="n">Your view EV / PoP</th></tr></thead><tbody>
      <tr class="row"><td><b>Hyperliquid perp (${num(veh.perp.leverage, 1)}x)</b><br/><span class="muted">${veh.perp.liq_trap ? '<span class="liq">LIQ TRAP</span>' : ok(veh.perp.liq_px) ? 'liq ' + px(veh.perp.liq_px) : 'unliquidatable at entry'}</span></td><td class="n">${usd(veh.perp.max_loss_at_stop_usd, 2)}</td><td class="n">${px(veh.perp.breakeven_px)} (${beMove(veh.perp.breakeven_move_frac, pl.side === 'short', 2)})</td><td class="n">${ok(veh.perp.carry_and_cost_usd) ? susd(-veh.perp.carry_and_cost_usd, 2) : na}</td><td class="n">${susd(m.monte_carlo.zero_drift.ev_usd, 2)} / ${pct(m.monte_carlo.zero_drift.p_profit, 0)}</td><td class="n">${susd(m.monte_carlo.user_view.ev_usd, 2)} / ${pct(m.monte_carlo.user_view.p_profit, 0)}</td></tr>
      <tr class="row"><td><b>${esc(veh.long_option.label)}</b><br/><span class="muted">IV ${pct(veh.long_option.iv, 0)}, no stop-out wick</span></td><td class="n">${usd(veh.long_option.max_loss_usd, 2)}</td><td class="n">${px(veh.long_option.breakeven_px)} (${beMove(veh.long_option.breakeven_move_frac, veh.long_option.option_type === 'put')})</td><td class="n warn">-${usd(veh.long_option.theta_drag_hold_usd, 2)} theta</td><td class="n">${susd(veh.long_option.ev_market_q_usd, 2)} / ${pct(veh.long_option.pop_market_q, 0)}</td><td class="n ${sgn(veh.long_option.ev_view_p_usd)}">${susd(veh.long_option.ev_view_p_usd, 2)} / ${pct(veh.long_option.pop_view_p, 0)}</td></tr>
      ${veh.debit_spread ? `<tr class="row"><td><b>${esc(veh.debit_spread.label)}</b><br/><span class="muted">max gain ${usd(veh.debit_spread.max_gain_usd, 0)}</span></td><td class="n">${usd(veh.debit_spread.max_loss_usd, 2)}</td><td class="n">${px(veh.debit_spread.breakeven_px)} (${beMove(veh.debit_spread.breakeven_move_frac, veh.long_option.option_type === 'put')})</td><td class="n muted">capped spread</td><td class="n">${susd(veh.debit_spread.ev_market_q_usd, 2)} / ${pct(veh.debit_spread.pop_market_q, 0)}</td><td class="n ${sgn(veh.debit_spread.ev_view_p_usd)}">${susd(veh.debit_spread.ev_view_p_usd, 2)} / ${pct(veh.debit_spread.pop_view_p, 0)}</td></tr>` : ''}
    </tbody></table></div>` : `<p class="muted">${esc(veh.reason || 'Deribit options unavailable for this coin.')}</p>`}</div>`;

  const st = d.portfolio_stress || {shocks:[]};
  const eqSt = d.portfolio_equity_stress || {available:false, shocks:[]};
  const eqStressHtml = eqSt.available ? `<h3 style="margin-top:14px">Cross-asset ${esc(eqSt.benchmark || 'QQQ')} shock (30d BTC beta ${num(eqSt.btc_equity_beta, 2)}${ok(eqSt.btc_equity_corr) ? ', corr ' + num(eqSt.btc_equity_corr, 2) : ''})</h3>
    <div class="scroll"><table><thead><tr><th class="n">${esc(eqSt.benchmark || 'QQQ')} shock</th><th class="n">Implied BTC</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th>Triggered</th></tr></thead><tbody>
    ${eqSt.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.equity_shock_pct)}">${spct(r.equity_shock_pct, 0)}</td><td class="n muted">${spct(r.implied_btc_shock_pct, 1)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>` : '';
  const stressHtml = `<div class="c12 box"><h2>Portfolio correlated BTC shock</h2>
    <p class="muted">${esc(d.coin)} 30d beta to BTC: <b>${ok(st.candidate_btc_beta) ? num(st.candidate_btc_beta, 2) : na}</b> · ${st.existing_positions_count || 0} open book positions included.${st.unmodeled_coins && st.unmodeled_coins.length ? ' Unmodeled: ' + st.unmodeled_coins.map(esc).join(', ') + '.' : ''}</p>
    <div class="scroll"><table><thead><tr><th class="n">BTC shock</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th class="n">Equity impact</th><th>Triggered</th></tr></thead><tbody>
    ${st.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.btc_shock_pct)}">${spct(r.btc_shock_pct, 0)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td class="n ${sgn(r.combined_equity_pct)}">${spct(r.combined_equity_pct, 2)}</td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>${eqStressHtml}</div>`;

  const obHtml = orderbookHtml(d.orderbook);
  const notesHtml = `<div class="c12"><p class="muted">${(d.notes || []).map(esc).join(' ')}</p></div>`;

  out.innerHTML = `<div class="grid">${compassHtml}${railHtml}${obHtml}${mirrorHtml}${modelsHtml}${reqKellyHtml}${hmHtml}${vehHtml}${stressHtml}${notesHtml}</div>`;
  renderDistRail('tl-rail', pl, p.rail_distribution, viewTilted, d.orderbook);
  renderKellySvg('tl-kelly', p.kelly.zero_drift, p.kelly.user_view, viewTilted);
}

async function runSim() {
  clearTimeout(simTimer);
  const seq = ++S.sim.seq;
  S.sim.loading = true; S.sim.error = '';
  const st = $('tl-status'); if (st) { st.textContent = 'Simulating…'; st.className = 'muted scanning'; }
  const body = {
    coin: S.sim.coin, side: S.sim.side, compare_both: S.sim.compare_both,
    stop_pct: Math.max(0.25, +S.sim.stop_pct || 5) / 100,
    target_r: S.sim.target_r === '' || S.sim.target_r === null ? null : +S.sim.target_r,
    hold_hours: Math.max(1, +S.sim.hold_hours || 72),
    risk_pct: S.sim.risk_pct ? +S.sim.risk_pct : null,
    leverage: S.sim.leverage ? +S.sim.leverage : null,
    order_mode: S.sim.order_mode || null,
    view_drift_pct: (+S.sim.view_drift_pct || 0) / 100,
    view_vol_mult: +S.sim.view_vol_mult || 1.0
  };
  try {
    const res = await api('simulate', body);
    if (seq !== S.sim.seq) return;
    S.sim.result = res; S.sim.loading = false; S.sim.error = '';
    if (st) { st.textContent = `Updated ${px(res.mark_px)}`; st.className = 'muted'; }
    paintSimOutput();
  } catch (err) {
    if (seq !== S.sim.seq) return;
    S.sim.loading = false; S.sim.error = err.message;
    if (st) { st.textContent = 'Error'; st.className = 'liq'; }
    paintSimOutput();
  }
}

function scheduleSim(delay = 220) { clearTimeout(simTimer); simTimer = setTimeout(runSim, delay); }

function syncTradeControls() {
  const f = $('tl-form'); if (!f) return;
  if (f.coin) f.coin.value = S.sim.coin;
  if (f.stop_pct) f.stop_pct.value = S.sim.stop_pct;
  if (f.target_r) f.target_r.value = S.sim.target_r === null ? '' : S.sim.target_r;
  if (f.hold_hours) f.hold_hours.value = S.sim.hold_hours;
  if (f.leverage) f.leverage.value = S.sim.leverage;
  if (f.risk_pct && S.sim.risk_pct !== null) f.risk_pct.value = S.sim.risk_pct;
  if (f.order_mode && S.sim.order_mode) f.order_mode.value = S.sim.order_mode;
  if (f.view_drift_pct) f.view_drift_pct.value = S.sim.view_drift_pct;
  if (f.view_vol_mult) f.view_vol_mult.value = S.sim.view_vol_mult;
  const setTxt = (id, t) => { const e = $(id); if (e) e.textContent = t; };
  setTxt('tl-stop-v', num(+S.sim.stop_pct, 1) + '%');
  setTxt('tl-drift-v', (+S.sim.view_drift_pct >= 0 ? '+' : '') + num(+S.sim.view_drift_pct, 1) + '%');
  setTxt('tl-vol-v', num(+S.sim.view_vol_mult, 2) + 'x');
  document.querySelectorAll('[data-tl-mode]').forEach(b => {
    const m = b.dataset.tlMode;
    b.classList.toggle('on', (m === 'both' && S.sim.compare_both) || (m !== 'both' && !S.sim.compare_both && S.sim.side === m));
  });
}

function openTradeLab(coin, side, stopPct) {
  if (coin) S.sim.coin = coin;
  if (side === 'long' || side === 'short') S.sim.side = side;
  if (stopPct && isFinite(+stopPct) && +stopPct > 0) S.sim.stop_pct = +(+stopPct).toFixed(2);
  S.sim.result = null;
  if ($('dlg').open) { S.coin = null; $('dlg').close(); }
  show('trade');
  syncTradeControls();
  runSim();
}

function renderTrade(s) {
  const coins = [...new Set(['BTC', 'ETH', 'SOL', ...(s.coins || []).map(c => c.coin)])];
  if (S.sim.risk_pct === null) S.sim.risk_pct = s.profile.risk_per_trade_pct;
  if (S.sim.order_mode === null) S.sim.order_mode = s.profile.default_order_mode;
  if (!coins.includes(S.sim.coin)) coins.unshift(S.sim.coin);

  if (!$('tl-shell')) {
    $('tab-trade').innerHTML = `<div id="tl-shell">
      <div class="box" style="margin-bottom:18px">
        <div class="tl-bar">
          <b style="color:var(--strong)">Trade lab</b>
          <div class="seg" role="group" aria-label="Direction mode">
            <button type="button" data-tl-mode="long">Long</button>
            <button type="button" data-tl-mode="short">Short</button>
            <button type="button" data-tl-mode="both">Both</button>
          </div>
          ${['BTC', 'ETH', 'SOL'].map(c => `<button type="button" class="btn" data-tl-coin="${c}">${c}</button>`).join('')}
          <span id="tl-status" class="muted" style="margin-left:auto" role="status"></span>
          <button type="button" class="btn go" id="b-tl-run">Run</button>
        </div>
        <form id="tl-form">
          <div class="ctl-row">
            <label class="ctl"><span>Coin</span><select name="coin">${coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select></label>
            <label class="ctl"><span>Target, in multiples of the risk</span><select name="target_r"><option value="">None, close on time</option><option value="1.5">1.5 times</option><option value="2">2 times</option><option value="2.5">2.5 times</option><option value="3">3 times</option><option value="4">4 times</option></select></label>
            <label class="ctl"><span>Hold for</span><select name="hold_hours"><option value="12">12 hours</option><option value="24">24 hours</option><option value="48">2 days</option><option value="72">3 days</option><option value="120">5 days</option><option value="168">7 days</option><option value="336">14 days</option></select></label>
            <label class="ctl" style="width:120px"><span>Leverage</span><input name="leverage" type="number" min="1" max="50" step="0.5" placeholder="safest" title="Leave empty for the safest leverage this stop allows" value="${esc(S.sim.leverage)}"/></label>
            <label class="ctl" style="width:120px"><span>Risk per trade, %</span><input name="risk_pct" type="number" min="0.25" max="10" step="0.25" value="${S.sim.risk_pct}"/></label>
            <label class="ctl"><span>Order</span><select name="order_mode"><option value="maker_alo">Resting, post-only</option><option value="taker">Cross the spread</option></select></label>
          </div>
          <div class="ctl-row">
            <label class="ctl grow"><span>Stop distance <output id="tl-stop-v">${num(+S.sim.stop_pct, 1)}%</output></span><input name="stop_pct" type="range" min="1" max="20" step="0.5" value="${S.sim.stop_pct}"/></label>
            <label class="ctl grow"><span>You expect it to move <output id="tl-drift-v">0.0%</output></span><input name="view_drift_pct" type="range" min="-25" max="25" step="1" value="${S.sim.view_drift_pct}"/></label>
            <label class="ctl grow"><span>Wildness against usual <output id="tl-vol-v">1.00x</output></span><input name="view_vol_mult" type="range" min="0.5" max="2.0" step="0.05" value="${S.sim.view_vol_mult}"/></label>
          </div>
        </form>
      </div>
      <div id="tl-out"></div>
    </div>`;
    syncTradeControls();
  } else {
    const sel = $('tl-form').coin;
    if (sel && sel.options.length !== coins.length) {
      sel.innerHTML = coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
      sel.value = S.sim.coin;
    }
  }
  if (!S.sim.result && !S.sim.loading) runSim();
  else paintSimOutput();
}

/* ── Odds: how far and how fast, never which way ──────────────────────── */
"""
