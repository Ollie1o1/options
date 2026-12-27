"""Freshness, the action banner, Calendar, Book Risk, Unified Portfolio, the Thesis engine, the Finder and the fan / IV-term SVGs.

Fragments of the one compiled `DECIDE_HTML` (`src/decision_hub/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_THESIS_FINDER = r"""function renderFreshness() {
  const el = $('freshness-bar'); if (!el) return;
  const f = S.freshness;
  if (!f) { el.innerHTML = '<span class="muted">Checking data freshness…</span>'; return; }
  const eq = f.equity_ohlcv || {}, ch = f.chain_archive || {}, cr = f.crypto_snapshot || {};
  const dot = st => `<span class="fdot f-${esc(st || 'empty')}"></span>`;
  const eqTxt = eq.last_date ? `${eq.last_date} (${eq.symbols || (f.coverage && f.coverage.tickers) || '?'} sym)` : 'empty';
  const chTxt = ch.last_date ? `${ch.last_date} (${ch.symbols || 0} sym)` : 'empty';
  let crTxt = 'not scanned yet';
  if (cr.status === 'refreshing') crTxt = 'refreshing…';
  else if (cr.asof_ms) {
    const mins = ok(cr.age_sec) ? Math.round(cr.age_sec / 60) : 0;
    crTxt = `${mins < 1 ? 'live' : mins + 'm ago'} (${cr.universe_count || 0} coins)`;
  }
  const dis = S.refreshingData ? 'disabled' : '';
  const v = f.verdict || {}, cov = v.coverage || {};
  const needEq = v.level ? !!v.prices_need_update : eq.status !== 'ok';
  const needCh = v.level ? !!v.alpha_need_update : ch.status !== 'ok';
  const needCr = cr.status !== 'ok' && cr.status !== 'refreshing';
  const fBadge = `<span class="badge ${v.level === 'FRESH' ? 'b-green' : v.level === 'STALE' ? 'b-red' : 'b-amber'}" title="${esc(v.detail || '')}">${esc(v.badge || 'CHECK DATES')}</span>`;
  el.innerHTML = `
    ${fBadge}
    <span title="${esc(v.detail || '')}">${dot(needEq ? 'stale' : 'ok')}<b>Prices:</b> ${esc(eqTxt)}${cov.behind ? ` · ${esc(cov.behind)} of ${esc(cov.tickers)} behind` : ''}</span>
    <span>${dot(needCh ? 'stale' : 'ok')}<b>Option chains:</b> ${esc(chTxt)}</span>
    <span>${dot(cr.status)}<b>Crypto:</b> ${esc(crTxt)}</span>
    <span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">
      <button type="button" class="btn ${needCr ? 'go' : ''}" data-dref="crypto" ${dis}>${S.refreshingData ? 'Refreshing…' : (needCr ? 'Refresh Crypto' : 'Crypto Fresh')}</button>
      ${needEq ? '<button type="button" class="btn go" data-ds="prices">Update prices</button>' : ''}
      ${needCh ? '<button type="button" class="btn go" data-ds="options">Update options data</button>' : ''}
    </span>`;
}

async function loadFreshness() {
  try { S.freshness = await api('freshness'); renderFreshness(); } catch {}
}

async function triggerDataRefresh(target) {
  if (S.refreshingData) return;
  S.refreshingData = true; renderFreshness();
  try {
    const res = await api('refresh', {target});
    if (res && res.freshness) S.freshness = res.freshness;
    $('notices').innerHTML = '';
    if (S.tab === 'finder') await loadFinder();
    else if (S.tab === 'scorecard') await loadJournal();
    else if (S.tab === 'evaluate' && S.evalReq.symbol) await runEvaluate();
    showHudToast('Data refreshed (' + target + ')', 'good');
  } catch (err) {
    $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`;
    showHudToast('Refresh failed', 'bad');
  } finally {
    S.refreshingData = false; renderFreshness();
  }
}

function renderActionBanner() {
  const el = $('action-banner'); if (!el) return;
  const urgent = (S.actionAlerts || []).filter(a => a.severity === 'CRITICAL' || a.severity === 'WARN');
  if (!urgent.length) { el.innerHTML = ''; return; }
  const hasCrit = urgent.some(a => a.severity === 'CRITICAL');
  const pills = urgent.slice(0, 5).map(a => `<span class="pill pill-${esc(a.severity)}">${esc(a.symbol)}: ${esc(a.title)}</span>`).join('');
  const extra = urgent.length > 5 ? `<span class="muted">+${urgent.length - 5} more</span>` : '';
  el.innerHTML = `<div class="action-banner ${hasCrit ? '' : 'warn-only'}">
    <b style="color:var(--strong)">Action Required (${urgent.length})</b>
    <span>${pills}${extra}</span>
    <button type="button" class="btn go" style="margin-left:auto" data-tab="scorecard">Manage open positions →</button>
  </div>`;
}

/* ── 14-Day Macro/Expiry Timeline & Cross-Asset Book Risk ─────────────── */
function renderCalendar() {
  const el = $('cal-bar'); if (!el) return;
  const c = S.calendar;
  if (!c) { el.innerHTML = ''; return; }
  const evs = (c.events || []).slice(0, 7);
  const mkt = c.market_vol || null;
  const pills = evs.map(e => {
    const d = Number(e.days_away);
    const when = d <= 0 ? 'TODAY' : `T-${d}d`;
    let extra = '';
    if (e.kind === 'FOMC' && mkt && ok(mkt.fomc_max_prob)) extra = ` · ${Math.round(mkt.fomc_max_prob * 100)}%`;
    const cls = e.category === 'macro' ? 'macro' : 'struct';
    return `<span class="cal-pill ${cls}" title="${esc(e.label)} on ${esc(e.date)}"><b>${esc(when)}</b> ${esc(e.kind)} ${esc(String(e.date).slice(5))}${esc(extra)}</span>`;
  }).join('');
  const chips = [];
  if (mkt && ok(mkt.vix9d) && ok(mkt.vix3m)) {
    const inv = mkt.vix9d > mkt.vix3m;
    chips.push(`<span class="cal-pill ${inv ? 'stress' : ''}" title="CBOE VIX term structure (VIX9D / VIX / VIX3M)">VIX9D/3M ${num(mkt.vix9d,1)}/${num(mkt.vix3m,1)}${inv ? ' INV' : ''}</span>`);
  }
  if (mkt && ok(mkt.hy_oas)) {
    chips.push(`<span class="cal-pill ${mkt.hy_oas >= 5 ? 'stress' : ''}" title="ICE BofA US High Yield OAS">HY OAS ${num(mkt.hy_oas,2)}%</span>`);
  }
  el.innerHTML = `<span class="muted" style="font-weight:700">14d Calendar:</span> ${pills || '<span class="muted">No major macro/expiry prints in next 14d</span>'}${chips.length ? `<span style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">${chips.join('')}</span>` : ''}`;
}

async function loadCalendar() {
  try { S.calendar = await api('calendar'); renderCalendar(); } catch {}
}

function parseHoldingsInput(raw) {
  const out = {};
  for (const part of String(raw || '').split(/[,\n;]+/)) {
    const m = part.trim().match(/^([A-Za-z0-9._-]+)\s*[:=]\s*\$?([0-9]+(?:\.[0-9]+)?)$/);
    if (m) out[m[1].toUpperCase()] = +m[2];
  }
  return out;
}

function bookRiskCardHtml() {
  const b = S.bookRisk;
  const presets = `<div style="display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:10px">
    <form id="f-book-risk" style="display:flex;gap:6px;flex:1 1 260px;flex-wrap:wrap">
      <input name="holdings" value="${esc(S.bookInput)}" placeholder="SPY=5000, QQQ=3000, BTC=2000" style="flex:1 1 210px;padding:4px 8px;background:var(--bg);border:1px solid var(--line);border-radius:3px"/>
      <button type="submit" class="btn go" ${S.bookBusy ? 'disabled' : ''}>${S.bookBusy ? 'Simulating…' : 'Simulate Book'}</button>
    </form>
    <button type="button" class="btn" data-bpreset="SPY=5000, QQQ=3000, BTC=2000">SPY+QQQ+BTC</button>
    <button type="button" class="btn" data-bpreset="SPY=6000, QQQ=4000">ETF Core</button>
    <button type="button" class="btn" data-bpreset="">Desk Default</button>
  </div>`;
  if (!b) return `<div class="c12 box" id="book-risk-card"><h2>Cross-Asset Whole-Book 1-in-20 Bad Week <span class="badge b-muted">DESCRIPTIVE</span></h2>${presets}<p class="muted busy">Loading joint bad-week risk…</p></div>`;
  if (!b.available) return `<div class="c12 box" id="book-risk-card"><h2>Cross-Asset Whole-Book 1-in-20 Bad Week <span class="badge b-muted">DESCRIPTIVE</span></h2>${presets}<p class="muted">${esc(b.reason || 'Unavailable.')}</p></div>`;
  const maxVal = Math.max(b.sum_of_own_usd || 1, b.joint_bad_week_usd || 1, b.stress_bad_week_usd || 1);
  const wPct = v => Math.max(4, Math.min(100, (v / maxVal) * 100)).toFixed(1);
  const palette = ['#58a6ff', '#ffb03b', '#6ccf98', '#ff5a5f', '#c792ea', '#7fdbca'];
  const ownEntries = Object.entries(b.own_bad_week_usd || {}).sort((a, z) => z[1] - a[1]);
  const ownSum = ownEntries.reduce((acc, [, v]) => acc + v, 0) || 1;
  const stackSegs = ownEntries.map(([tk, v], i) => `<div style="width:${(v / ownSum * 100).toFixed(1)}%;background:${palette[i % palette.length]}" title="${esc(tk)}: own bad week ${usd(v)} (${Math.round(v / ownSum * 100)}% of risk sum)"></div>`).join('');
  const leg = ownEntries.map(([tk, v], i) => `<span style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px"><i style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${palette[i % palette.length]}"></i><b class="mono">${esc(tk)}</b> <span class="muted">${usd(b.holdings[tk])} (own -${usd(v)})</span></span>`).join('');
  return `<div class="c12 box" id="book-risk-card">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <h2 style="margin:0">Cross-Asset Whole-Book 1-in-20 Bad Week</h2>
      <span class="badge b-muted">DESCRIPTIVE</span>
      <span class="muted mono" style="margin-left:auto;font-size:12px">Total ${usd(b.total_usd)} · as of ${esc(b.asof)} (${b.common_sessions || ''} common sessions)</span>
    </div>
    ${presets}
    <div class="book-bars">
      <div class="bbar-row"><span class="muted">Joint 1-in-20 week</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.joint_bad_week_usd)}%;background:var(--amber)"></div></div><b class="mono" style="text-align:right">-${usd(b.joint_bad_week_usd)} (${pct(b.joint_bad_week_pct,1)})</b></div>
      <div class="bbar-row"><span class="muted">Naive sum of own</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.sum_of_own_usd)}%;background:var(--blue)"></div></div><b class="mono muted" style="text-align:right">-${usd(b.sum_of_own_usd)} (${pct(b.sum_of_own_usd / b.total_usd,1)})</b></div>
      ${ok(b.stress_bad_week_usd) ? `<div class="bbar-row"><span class="bad">Stressed (top 25% vol)</span><div class="bbar-track"><div class="bbar-fill" style="width:${wPct(b.stress_bad_week_usd)}%;background:var(--bad)"></div></div><b class="mono bad" style="text-align:right">-${usd(b.stress_bad_week_usd)} (${pct(b.stress_bad_week_pct,1)})</b></div>` : ''}
    </div>
    <div class="bstack">${stackSegs}</div>
    <div style="display:flex;flex-wrap:wrap;gap:6px 14px;margin-bottom:8px">${leg}</div>
    <p class="muted" style="font-size:12px;margin:0">${esc(b.text)}${b.stress_text ? ' ' + esc(b.stress_text) : ''}</p>
  </div>`;
}

async function loadBookRisk(customHoldings) {
  S.bookBusy = true;
  if (S.tab === 'finder' && $('book-risk-card')) { const c = $('book-risk-card'); if (c) c.outerHTML = bookRiskCardHtml(); }
  try {
    S.bookRisk = customHoldings && Object.keys(customHoldings).length
      ? await api('book-risk', {holdings: customHoldings})
      : await api('book-risk');
    if (S.bookRisk && S.bookRisk.available && !S.bookInput && S.bookRisk.holdings) {
      S.bookInput = Object.entries(S.bookRisk.holdings).map(([k, v]) => `${k}=${Math.round(v)}`).join(', ');
    }
  } catch (err) {
    S.bookRisk = {available: false, reason: err.message};
  } finally {
    S.bookBusy = false;
    if (S.tab === 'finder') { const c = $('book-risk-card'); if (c) c.outerHTML = bookRiskCardHtml(); }
  }
}

/* ── Unified Cross-Desk Portfolio Greeks & Joint Crisis Stress Test ───── */
function unifiedPortfolioCardHtml() {
  const u = S.unifiedPortfolio;
  const meta = u && u.asof
    ? `${u.total_positions || 0} open · as of ${esc(u.asof)}`
    : (S.unifiedBusy ? 'Aggregating across desks…' : 'Pending');
  const body = u && u.error
    ? `<p class="err" style="margin:0">${esc(u.error)}</p>`
    : (typeof renderUnifiedPortfolioHtml === 'function' ? renderUnifiedPortfolioHtml(u) : '<p class="muted">Loading…</p>');
  return `<div class="c12 box" id="unified-portfolio-card">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:8px">
      <h2 style="margin:0">Unified Cross-Desk Portfolio Greeks &amp; Joint Crisis Stress Test</h2>
      <span class="badge b-blue">TFSA + PICKS + OPTIONS + CRYPTO</span>
      <span class="muted mono" style="margin-left:auto;font-size:12px">${meta}</span>
    </div>
    ${body}
  </div>`;
}

async function loadUnifiedPortfolio() {
  S.unifiedBusy = true;
  try {
    S.unifiedPortfolio = await api('unified-portfolio');
    if (typeof paintUnifiedHeatBadge === 'function') paintUnifiedHeatBadge($('h-xheat'), S.unifiedPortfolio);
  } catch (err) {
    S.unifiedPortfolio = {error: err.message};
  } finally {
    S.unifiedBusy = false;
    const card = $('unified-portfolio-card');
    if (S.tab === 'finder' && card) card.outerHTML = unifiedPortfolioCardHtml();
  }
}

/* ── Macro Regime Router & Catalyst Thesis Radar ──────────────────────── */
function _postureBadgeClass(p) {
  const s = String(p || '');
  if (s === 'RISK_ON_QUIET') return 'b-green';
  if (s === 'EVENT_SHOCK_BACKWARDATION' || s === 'MACRO_HEADWIND_DEFENSIVE') return 'b-red';
  if (s === 'TREND_ELEVATED_VOL') return 'b-amber';
  return 'b-blue';
}

function ifThenTreeHtml(tree) {
  if (!tree || !Array.isArray(tree.branches) || !tree.branches.length) return '';
  const bCls = id => id === 'shock_negative' ? 'b-neg' : (id === 'relief_positive' ? 'b-pos' : 'b-mid');
  return `<div style="margin-top:6px">
    <div style="font-size:11.5px;margin-bottom:4px"><b style="color:var(--strong)">${esc(tree.event_name || '')}</b> ${tree.event_date ? `<span class="badge b-blue">${esc(tree.event_date)}${ok(tree.days_away) ? ' · ' + tree.days_away + 'd' : ''}</span>` : ''} <span class="muted">${esc(tree.pre_event_rule || '')}</span></div>
    <div class="branch-grid">${tree.branches.map(br => `<div class="branch-box ${bCls(br.id)}">
      <b>${esc(br.label || '')}</b>
      <div class="muted" style="margin:3px 0">${esc(br.trigger || '')}</div>
      <div><b>TFSA:</b> ${esc(br.tfsa_action || '')}</div>
      <div><b>Options:</b> ${esc(br.taxable_options_action || '')}</div>
      <div><b>Crypto:</b> ${esc(br.crypto_action || '')}</div>
    </div>`).join('')}</div>
  </div>`;
}

function thesisCardHtml(tc, idx, isCustom) {
  const pi = tc.priced_in_check || {};
  const coa = tc.course_of_action || {};
  const tr = tc.transmission || {};
  const stance = String(pi.vol_stance || 'UNAVAILABLE');
  const stanceCls = stance === 'OVERPRICED_PANIC' || stance === 'CROWDED_PRICED_IN' || stance === 'INVERTED_EVENT_VOL' ? 'b-red' : (stance === 'CHEAP_CONVEXITY' || stance === 'FLUSHED_ATTRACTIVE' ? 'b-green' : 'b-muted');
  const mvmTxt = ok(pi.market_vs_model) ? `IV/GARCH ${num(pi.market_vs_model,2)}x` : (ok(pi.funding_apr) ? `Funding ${pi.funding_apr>=0?'+':''}${num(pi.funding_apr,1)}%/yr` : '');
  const bene = (tr.beneficiaries || []).map(x => `<span class="good mono">${esc(x)}</span>`).join(' ');
  const pres = (tr.pressured || []).map(x => `<span class="bad mono">${esc(x)}</span>`).join(' ');
  const tKey = isCustom ? 'custom' : String(idx);
  const rips = Array.isArray(tc.ripple_opportunities) ? tc.ripple_opportunities : [];
  const ripplesHtml = rips.length ? `<div class="ripple-list">
    <div class="muted" style="font-size:11px;font-weight:700">UNPRICED 2ND-ORDER RIPPLE EXPRESSIONS (ranked by cheap IV/RV + clean trend)</div>
    ${rips.map(rp => {
      const rPayload = [rp.symbol, rp.asset_class, rp.direction, tc.horizon_days || 21].join('|');
      const ivTxt = ok(rp.iv_vs_rv) ? `IV/RV ${num(rp.iv_vs_rv,2)}x` : 'no chain';
      return `<div class="ripple-row">
        <b class="mono">${esc(rp.symbol)}</b>
        <span class="${rp.direction === 'bull' ? 'good' : 'bad'}">${esc(String(rp.direction || '').toUpperCase())}</span>
        <span class="badge ${rp.unpriced_label === 'CHEAP VOL / UNPRICED' ? 'b-green' : 'b-muted'}">${esc(rp.unpriced_label || '')} · ${esc(ivTxt)}</span>
        <span class="muted mono">${ok(rp.ret_5d_pct) ? (rp.ret_5d_pct >= 0 ? '+' : '') + num(rp.ret_5d_pct,1) + '% 5d' : ''}</span>
        <span class="muted" style="flex:1 1 160px">${esc(rp.rationale || '')}${rp.flow_note ? ' · ' + esc(rp.flow_note) : ''}</span>
        <button type="button" class="btn" data-reval="${esc(rPayload)}">Evaluate →</button>
      </div>`;
    }).join('')}
  </div>` : '';
  const ifThenHtml = tc.if_then_playbook
    ? `<details style="font-size:12px"><summary class="muted" style="cursor:pointer">3-Branch If-Then Conditional Playbook</summary>${ifThenTreeHtml(tc.if_then_playbook)}</details>`
    : '';
  return `<div class="tcard ${isCustom ? 'custom' : ''}">
    <div style="display:flex;align-items:flex-start;justify-content:space-between;gap:8px;flex-wrap:wrap">
      <div style="display:flex;flex-wrap:wrap;align-items:center;gap:6px;min-width:0;flex:1 1 220px">
        <b class="mono" style="color:var(--strong);font-size:14px">${esc(tc.primary_symbol)}</b>
        <span class="badge b-amber">${esc(tc.evidence_badge || 'UNTESTED · PAPER ONLY')}</span>
        <span class="badge b-blue">${esc(words(tc.trigger_type || ''))}</span>
        <span class="badge ${stanceCls}">${esc(words(stance))}${mvmTxt ? ' · ' + esc(mvmTxt) : ''}</span>
      </div>
      <button type="button" class="btn go" data-teval="${esc(tKey)}">Evaluate &amp; Gate →</button>
    </div>
    <div style="font-weight:700;color:var(--strong)">${esc(tc.title)} <span class="muted mono" style="font-weight:400;font-size:11.5px">${ok(tc.ref_px) ? px(tc.ref_px) + ' · ' : ''}${esc(tc.direction)} · ${tc.horizon_days || 14}d${tc.narrative_source === 'ai' ? ' · AI polished' : ''}</span></div>
    <div style="font-size:12.5px">${esc(tc.what_changed)}</div>
    <div class="honest-bar" style="margin:2px 0"><b>What's Priced In:</b> ${esc(pi.note || 'Check Evaluate for live chain pricing.')}</div>
    <div style="font-size:11.5px;display:flex;flex-wrap:wrap;gap:6px 14px" class="muted">
      ${bene ? `<span>Tailwinds: ${bene}</span>` : ''}
      ${pres ? `<span>Headwinds: ${pres}</span>` : ''}
      <span>Noise-safe stop: <b class="mono">${ok(coa.suggested_stop_pct) ? pct(coa.suggested_stop_pct,1) : na}</b></span>
    </div>
    ${ripplesHtml}
    <div class="coa-grid">
      <div class="coa-box"><b>TFSA Plan</b><div class="muted" style="margin-top:3px">${esc(coa.tfsa_action || '')}</div></div>
      <div class="coa-box"><b>Taxable Options Plan</b><div class="muted" style="margin-top:3px">${esc(coa.taxable_options_action || '')}</div></div>
      <div class="coa-box"><b>Crypto Plan</b><div class="muted" style="margin-top:3px">${esc(coa.crypto_action || '')}</div></div>
    </div>
    ${ifThenHtml}
    <details style="font-size:12px">
      <summary class="muted" style="cursor:pointer">Steelman vs. Devil's Advocate &amp; Kill Criteria</summary>
      <div class="two" style="margin-top:6px">
        <div class="why-box"><b class="good">For thesis</b><ul>${(tc.steelman_for || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>
        <div class="why-box"><b class="bad">Devil's advocate (against)</b><ul>${(tc.devil_advocate_against || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul></div>
      </div>
      <p class="muted" style="margin:6px 0 0"><b>Kill switch:</b> ${esc(tc.kill_criteria || '')} · ${esc(coa.execution_timing || '')}</p>
    </details>
  </div>`;
}

function _thesisMatchesFilter(tc, filt) {
  if (!filt || filt === 'all') return true;
  const tr = String(tc.trigger_type || '').toUpperCase();
  if (filt === 'policy') return tr === 'POLICY_ODDS_SHOCK' || tr === 'ACTIVE_POLICY_EVENT' || tr === 'FEDERAL_REGISTER_POLICY';
  if (filt === 'flow') return tr === 'FORCED_FLOW_CONVERGENCE' || tr === 'NEWS_VOLUME_SPIKE';
  if (filt === 'vol') return tr === 'VOL_DISLOCATION';
  if (filt === 'drift') return tr === 'POST_CATALYST_DRIFT';
  if (filt === 'crypto') return String(tc.asset_class || '').toLowerCase() === 'crypto' || tr === 'CRYPTO_UNLOCK_EVENT' || tr === 'CRYPTO_CROWDING_TIMING' || tr === 'PREDMARKET_RND_GAP';
  return true;
}

function regimeMiniStripHtml() {
  const th = S.theses, reg = (th && th.regime) || null;
  if (!reg) return '';
  const p = String(reg.posture || 'MIXED_NEUTRAL');
  const cls = p === 'RISK_ON_QUIET' ? 'good' : (p === 'EVENT_SHOCK_BACKWARDATION' || p === 'MACRO_HEADWIND_DEFENSIVE' ? 'bad' : 'warn');
  const optPb = reg.options_playbook || {}, crPb = reg.crypto_playbook || {};
  const nTh = (th.theses || []).length;
  const nPb = (th.upcoming_event_playbooks || []).length;
  return `<div class="regime-mini ${cls}">
    <span class="badge ${_postureBadgeClass(p)}">${esc(words(p))}</span>
    <b style="color:var(--strong);font-size:12.5px">${esc(reg.headline || '')}</b>
    <span class="muted" style="font-size:12px">Options ${ok(optPb.size_multiplier) ? num(optPb.size_multiplier,2) + 'x' : ''} · Crypto ${ok(crPb.size_multiplier) ? num(crPb.size_multiplier,2) + 'x' : ''} · ${nTh} thesis card${nTh === 1 ? '' : 's'} · ${nPb} event playbook${nPb === 1 ? '' : 's'}</span>
    <button type="button" class="btn go" data-tab="thesis" style="margin-left:auto">Open Catalyst &amp; Thesis Desk →</button>
  </div>`;
}

function renderThesisTab() {
  const el = $('tab-thesis'); if (!el) return;
  const th = S.theses;
  const reg = (th && th.regime) || null;
  const examples = [
    'US raises tariffs on China semiconductors',
    'Fed cuts 25bps and guides dovish',
    'SEC approves spot Solana ETF',
    'OPEC cuts crude oil supply',
    'Hot CPI delays rate cuts',
  ];
  const formBox = `<div class="c12 box">
    <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
      <h2 style="margin:0">Plan Any News, Political or Macro Thesis</h2>
      <span class="badge b-amber">UNTESTED · PAPER ONLY</span>
      <span class="muted" style="font-size:12px">Maps transmission, checks what options/funding already priced in, finds unpriced 2nd-order ripples &amp; builds a 3-branch If-Then plan.</span>
    </div>
    <form id="f-thesis-plan" class="thesis-form" style="margin-bottom:8px">
      <input name="prompt" value="${esc(S.thesisPrompt)}" placeholder="Type any political, macro, regulatory, or ticker catalyst…" required/>
      <input name="symbol" value="${esc(S.thesisSym)}" placeholder="Ticker?" title="Optional ticker/coin override"/>
      <select name="direction" title="Optional direction override">
        <option value="" ${!S.thesisDir ? 'selected' : ''}>Auto dir</option>
        <option value="bull" ${S.thesisDir === 'bull' ? 'selected' : ''}>Bull / Long</option>
        <option value="bear" ${S.thesisDir === 'bear' ? 'selected' : ''}>Bear / Short</option>
        <option value="neutral_vol" ${S.thesisDir === 'neutral_vol' ? 'selected' : ''}>Harvest Vol</option>
      </select>
      <label class="chk-inline" title="Optional OpenRouter AI narrative polish on top of verified numbers"><input type="checkbox" name="use_ai" ${S.thesisAi ? 'checked' : ''}/> AI polish</label>
      <button type="submit" class="btn go" ${S.thesisBusy ? 'disabled' : ''}>${S.thesisBusy ? 'Planning…' : 'Plan Thesis'}</button>
    </form>
    <div class="prompt-chips">
      <span class="muted" style="font-size:11px;align-self:center">Try:</span>
      ${examples.map(q => `<button type="button" class="prompt-chip" data-tprompt="${esc(q)}">${esc(q)}</button>`).join('')}
    </div>
    ${S.thesisErr ? `<p class="err">${esc(S.thesisErr)}</p>` : ''}
    ${S.customThesis && S.customThesis.card ? `<div style="margin-top:10px">${thesisCardHtml(S.customThesis.card, 0, true)}</div>` : ''}
  </div>`;

  if (!th || !reg) {
    el.innerHTML = `<div class="grid">${formBox}<div class="c12 box"><p class="muted busy">Loading Cross-Asset Regime Router, Forced Flows, Crypto Unlocks &amp; Catalyst Theses…</p></div></div>`;
    return;
  }

  const mac = reg.macro || {}, eq = reg.equity || {}, cr = reg.crypto || {};
  const optPb = reg.options_playbook || {}, crPb = reg.crypto_playbook || {};
  const chips = [
    ok(mac.vix) ? `VIX ${num(mac.vix,1)} (${esc(mac.vix_term_label || 'n/a')}${mac.vix_as_of ? ', ' + esc(mac.vix_as_of) : ''})` : null,
    ok(mac.hy_oas) ? `HY OAS ${num(mac.hy_oas,2)}%` : null,
    ok(mac.fed_liq_chg_4w_b) ? `Fed Liq 4w ${mac.fed_liq_chg_4w_b >= 0 ? '+' : ''}${num(mac.fed_liq_chg_4w_b,0)}B` : null,
    eq.spy_above_200 !== null && eq.spy_above_200 !== undefined ? `SPY ${eq.spy_above_200 ? '> 200d' : '< 200d'}` : null,
    cr.btc_lean && cr.btc_lean !== 'unavailable' ? `BTC lean ${esc(String(cr.btc_lean).toUpperCase())}` : null,
    cr.crowding_state && cr.crowding_state !== 'UNAVAILABLE' ? `Crypto ${esc(words(cr.crowding_state))}` : null,
  ].filter(Boolean).map(c => `<span class="cal-pill">${c}</span>`).join('');

  const allList = th.theses || [];
  const filtered = allList.filter(c => _thesisMatchesFilter(c, S.thesisFilter));
  const fCounts = k => allList.filter(c => _thesisMatchesFilter(c, k)).length;
  const fBtns = [
    ['all', 'All'], ['policy', 'Policy'], ['flow', 'Forced Flow'], ['vol', 'Vol Edge'], ['drift', 'Post-Drift'], ['crypto', 'Crypto'],
  ].map(([k, lbl]) => `<button type="button" class="${S.thesisFilter === k ? 'on' : ''}" data-tf="${k}">${lbl} (${fCounts(k)})</button>`).join('');

  const cardsHtml = filtered.length
    ? `<div class="thesis-grid">${filtered.map(c => thesisCardHtml(c, allList.indexOf(c), false)).join('')}</div>`
    : '<p class="muted">No active cards in this filter right now. Switch filter to All or plan any custom catalyst above.</p>';

  const playbooks = Array.isArray(th.upcoming_event_playbooks) ? th.upcoming_event_playbooks : [];
  const hasImminent = playbooks.some(p => ok(p.days_away) && p.days_away <= 7);
  const fflows = Array.isArray(th.forced_flows) ? th.forced_flows : [];
  const unlocks = Array.isArray(th.crypto_unlocks) ? th.crypto_unlocks : [];
  const audit = th.forward_audit || null;
  const logMeta = th.forward_log || {};
  const logTxt = logMeta.total_logged ? `Forward log: ${logMeta.total_logged} snapshots across ${logMeta.unique_days || 1}d` : 'Forward log ready';

  el.innerHTML = `<div class="grid">
    <div class="c12 box" id="thesis-radar-card">
      <div style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin-bottom:6px">
        <h2 style="margin:0">Cross-Asset Regime Posture &amp; Direction Playbook</h2>
        <span class="badge ${_postureBadgeClass(reg.posture)}">${esc(words(reg.posture))}</span>
        <span class="badge b-muted">CONTEXT · UNCHECKED</span>
        <span class="muted mono" style="margin-left:auto;font-size:11.5px">As of ${esc(reg.as_of || '')} · ${esc(logTxt)}</span>
      </div>
      <p style="margin:2px 0 8px"><b style="color:var(--strong)">${esc(reg.headline || '')}</b></p>
      ${chips ? `<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:10px">${chips}</div>` : ''}
      <div class="regime-strip">
        <div class="regime-col">
          <div style="display:flex;align-items:center;gap:6px"><b>Options &amp; Equities Playbook</b><span class="badge b-blue">${esc(optPb.bias || '')}</span><span class="muted mono" style="margin-left:auto">${ok(optPb.size_multiplier) ? num(optPb.size_multiplier,2) + 'x size' : ''}</span></div>
          <ul>${(optPb.do || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
          ${(optPb.avoid || []).length ? `<div class="bad" style="margin-top:5px;font-size:11.5px"><b>Avoid:</b> ${esc((optPb.avoid || []).join(' · '))}</div>` : ''}
        </div>
        <div class="regime-col">
          <div style="display:flex;align-items:center;gap:6px"><b>Crypto Playbook (Option B)</b><span class="badge b-blue">${esc(crPb.bias || '')}</span><span class="muted mono" style="margin-left:auto">${ok(crPb.size_multiplier) ? num(crPb.size_multiplier,2) + 'x size' : ''}</span></div>
          <ul>${(crPb.do || []).map(x => `<li>${esc(x)}</li>`).join('')}</ul>
          ${cr.crowding_note ? `<div class="muted" style="margin-top:5px;font-size:11.5px"><b>Crowding:</b> ${esc(cr.crowding_note)}</div>` : ''}
          ${cr.etf_execution_note ? `<div class="warn" style="margin-top:4px;font-size:11.5px"><b>Spot ETFs:</b> ${esc(cr.etf_execution_note)}</div>` : ''}
        </div>
      </div>
    </div>
    ${formBox}
    <div class="c12">
      <div class="finder-bar" style="margin-bottom:10px">
        <h2 style="margin:0">Active Catalyst Theses (${filtered.length})</h2>
        <div class="seg" role="group" aria-label="Catalyst trigger filter">${fBtns}</div>
      </div>
      ${cardsHtml}
    </div>
    ${playbooks.length ? `<div class="c12 box">
      <details ${hasImminent ? 'open' : ''}>
        <summary style="cursor:pointer;display:flex;align-items:center;gap:8px;flex-wrap:wrap">
          <h2 style="margin:0;display:inline">Upcoming Binary Event If-Then Playbooks (${playbooks.length})</h2>
          ${hasImminent ? '<span class="badge b-amber">IMMINENT &lt;= 7D</span>' : '<span class="badge b-muted">NEXT 14D</span>'}
          <span class="muted" style="font-size:12px;margin-left:auto">Pre-commit all 3 branches calmly before the release</span>
        </summary>
        ${playbooks.map(ifThenTreeHtml).join('')}
      </details>
    </div>` : ''}
    <div class="c6 box">
      <h2>Forced-Flow Convergence &amp; Crypto Unlocks</h2>
      ${(fflows.length || unlocks.length) ? `<div class="ripple-list">
        ${fflows.slice(0, 6).map(ff => `<div class="ripple-row"><b class="mono">${esc(ff.symbol)}</b><span class="${ff.direction==='bull'?'good':'bad'}">${esc(String(ff.direction||'').toUpperCase())}</span><span class="badge b-blue">${ff.convergence_count || 1} src</span><span class="muted" style="flex:1 1 170px">${esc((ff.signals || []).join(' · '))}</span><button type="button" class="btn" data-reval="${esc(ff.symbol + '|equity|' + (ff.direction || 'bull') + '|21')}">Evaluate →</button></div>`).join('')}
        ${unlocks.slice(0, 5).map(ul => `<div class="ripple-row"><b class="mono">${esc(ul.coin)}</b><span class="badge ${ul.phase==='POST_UNLOCK_RELIEF'?'b-green':'b-amber'}">${esc(words(ul.phase))}</span><span class="muted mono">${esc(ul.unlock_date || '')} (${ul.days_away >= 0 ? '+' : ''}${ul.days_away}d)</span><span class="muted" style="flex:1 1 160px">${esc(ul.summary || '')}</span><button type="button" class="btn" data-reval="${esc(ul.coin + '|crypto|' + (ul.direction || 'bull') + '|14')}">Evaluate →</button></div>`).join('')}
      </div>` : '<p class="muted">No active EDGAR 13D/spinoff, OCC UOA, FINRA block, or discrete crypto cliff unlock in the current window.</p>'}
    </div>
    <div class="c6 box">
      <h2>Forward-Log Accountability (${audit ? (audit.graded_count || 0) : 0} matured · ${audit ? (audit.pending_count || 0) : 0} pending)</h2>
      <p class="muted" style="font-size:12px;margin-top:0">${esc((audit && audit.diagnostic) || 'Auto-logs every generated thesis snapshot for honest post-horizon grading.')}</p>
      ${audit && (audit.by_trigger || []).length ? `<div class="scroll"><table><thead><tr><th>Trigger Type</th><th class="n">Matured</th><th class="n">Hit Rate</th><th class="n">Avg Move</th><th>Verdict</th></tr></thead><tbody>
        ${audit.by_trigger.map(b => `<tr><td>${esc(words(b.key))}</td><td class="n">${b.n}</td><td class="n">${pct(b.hit_rate,0)}</td><td class="n ${sgn(b.avg_ret_pct)}">${b.avg_ret_pct >= 0 ? '+' : ''}${num(b.avg_ret_pct,2)}%</td><td><span class="badge ${b.verdict.startsWith('KEEP')?'b-green':(b.verdict.startsWith('REVIEW')?'b-red':'b-muted')}">${esc(b.verdict)}</span></td></tr>`).join('')}
      </tbody></table></div>` : ''}
    </div>
    <div class="c12"><p class="muted" style="font-size:11.5px;margin:0">${esc(th.honest_note || '')}</p></div>
  </div>`;
}

async function loadTheses(refresh) {
  try {
    S.theses = await api('theses' + (refresh ? '?refresh=1' : ''));
    if (S.tab === 'thesis') renderThesisTab();
    else if (S.tab === 'finder' && S.finder) renderFinder();
  } catch (err) {
    S.thesisErr = err.message;
    if (S.tab === 'thesis') renderThesisTab();
  }
}

async function runThesisPlan(prompt, symbol, direction, useAi) {
  S.thesisBusy = true; S.thesisErr = '';
  S.thesisPrompt = prompt; S.thesisSym = symbol; S.thesisDir = direction; S.thesisAi = !!useAi;
  renderThesisTab();
  try {
    S.customThesis = await api('thesis/plan', { prompt, symbol: symbol || null, direction: direction || null, account_type: S.evalReq.account_type || 'tfsa', use_ai: !!useAi });
    showHudToast('Thesis plan generated (PAPER ONLY)', 'good');
  } catch (err) {
    S.thesisErr = err.message;
  } finally {
    S.thesisBusy = false;
    renderThesisTab();
  }
}

/* ── Tab 1: Find for Me ───────────────────────────────────────────────── */
function finderCard(it, tierCls) {
  const bCls = tierCls === 't1' ? 'b-green' : tierCls === 't2' ? 'b-amber' : 'b-blue';
  const ep = it.evaluate_params || {};
  const payload = [ep.symbol||it.symbol, ep.asset_class||it.asset_class, ep.direction||it.direction, ep.horizon_days||14, ((ep.stop_pct||0.05)*100).toFixed(1), ep.source||'tier2_confluence', ep.signal_id||it.signal_id||'', ep.account_type||'', ep.vehicle_id||''].join('|');
  const spSvg = Array.isArray(it.spark) && it.spark.length >= 2 ? sparkSvg(it.spark, {w: 92, h: 24}) : '';
  const r20 = ok(it.ret_20d_pct) ? `<span class="${sgn(it.ret_20d_pct)}" style="font-size:11.5px;font-weight:600">${it.ret_20d_pct>=0?'+':''}${num(it.ret_20d_pct,1)}% 20d</span>` : '';
  const tapeHtml = (spSvg || ok(it.ref_px))
    ? `<div class="item-tape"><div class="item-px">${ok(it.ref_px) ? `<b style="color:var(--strong)">${px(it.ref_px)}</b>` : ''}${r20}</div>${spSvg}</div>`
    : '';
  const chips = metricChipsHtml(String(it.headline || '') + ' ' + String(it.why || ''));
  return `<div class="item ${tierCls}">
    <div class="top">
      <div class="item-meta">
        <b class="mono" style="color:var(--strong);font-size:14.5px">${esc(it.symbol)}</b>
        <span class="badge ${bCls}">${esc(it.badge)}</span>
        <span class="muted" style="font-size:12px">${esc(it.asset_class)} · ${esc(it.direction)}</span>
      </div>
      <button class="btn go" data-eval="${esc(payload)}">Evaluate →</button>
    </div>
    ${tapeHtml}
    <div><b style="color:var(--strong)">${esc(it.headline)}</b></div>
    ${chips}
    <div class="muted">${esc(it.why)}</div>
    <div class="muted" style="font-size:12px">${esc(it.friction_note)}${it.trigger_note ? ' · <span class="blue">' + esc(it.trigger_note) + '</span>' : ''}</div>
  </div>`;
}

function profitLoopStripHtml(pl) {
  const cards = (pl && Array.isArray(pl.cards)) ? pl.cards : [];
  if (!cards.length) return '';
  return `<div class="box" style="margin-bottom:10px;padding:10px 12px">
    <div style="display:flex;align-items:center;gap:8px;margin-bottom:6px">
      <b style="color:var(--strong);font-size:12px;text-transform:uppercase;letter-spacing:.4px">Profit Loop</b>
      <span class="muted" style="font-size:11px">Core TFSA · O1 Fills · Crypto Trend · Next Unlock (counts only)</span>
    </div>
    <div class="kpis kpis-4">${cards.map(c => {
      const bCls = c.status === 'OK' ? 'b-green' : (c.status === 'WARN' ? 'b-amber' : 'b-blue');
      return `<div class="kpi" style="text-align:left">
        <div style="display:flex;justify-content:space-between;gap:6px;align-items:center"><span>${esc(c.title)}</span><span class="badge ${bCls}">${esc(c.status)}</span></div>
        <b style="font-size:13px;display:block;margin-top:3px">${esc(c.headline)}</b>
        <div class="muted" style="font-size:11px;margin-top:2px;font-weight:400">${esc(c.subline)}</div>
      </div>`;
    }).join('')}</div>
  </div>`;
}

function renderFinder() {
  const d = S.finder;
  const filtBar = `<div class="finder-bar">
    <div class="seg" role="group" aria-label="Asset filter">
      ${[['all','All assets'],['equity','Stocks & Options'],['crypto','Crypto']].map(([k,l]) => `<button type="button" class="${S.assetFilter===k?'on':''}" data-af="${k}">${l}</button>`).join('')}
    </div>
    <span class="muted mono" style="margin-left:auto;font-size:12px">${d ? `Tier 1: ${d.counts.tier1} · Tier 2: ${d.counts.tier2} · On Deck: ${d.counts.tier3}` : 'Loading opportunities…'}</span>
  </div>`;
  if (!d) { $('tab-finder').innerHTML = filtBar + '<p class="muted busy">Scanning cached equity lenses and crypto desk…</p>'; return; }
  const w = d.execution_window || {};
  if (w.window) $('h-win').textContent = 'Options window: ' + String(w.window).replace(/_/g, ' ').toLowerCase();
  const sec = (title, sub, rows, cls, empty) => `<div class="c12"><h2>${title}</h2><p class="muted">${sub}</p>${rows.length ? `<div class="cardset">${rows.map(r => finderCard(r, cls)).join('')}</div>` : `<p class="muted">${empty}</p>`}</div>`;
  $('tab-finder').innerHTML = profitLoopStripHtml(d.profit_loop) + regimeMiniStripHtml() + filtBar + `<div class="grid">
    ${sec('Tier 1 — Tested', 'Only sources whose registered test is VALIDATED or LEAD in the research ledger, on fresh data.', d.tier1_proven, 't1', 'No Tier 1 setups active right now (normal outside rebalance / trend windows).')}
    ${sec('Tier 2 — Unproven', 'Multi-lens or multi-pillar confluence, or a source whose registered test failed. No measured edge — the Pre-Buy Gate keeps these PAPER ONLY.', d.tier2_confluence, 't2', 'No multi-lens confluence setups right now.')}
    ${sec('Tier 3 — On deck (1 trigger away)', 'Wait for timing, liquidity, or confirmation instead of forcing an entry.', d.tier3_on_deck, 't3', 'Nothing on deck right now.')}
    ${unifiedPortfolioCardHtml()}
    ${bookRiskCardHtml()}
    <div class="c12"><p class="muted">${esc(d.honest_note)}</p></div>
  </div>`;
}

async function loadFinder() {
  try {
    S.finder = await api('finder?asset=' + encodeURIComponent(S.assetFilter));
    if (S.finder.freshness) { S.freshness = S.finder.freshness; renderFreshness(); }
    if (Array.isArray(S.finder.action_alerts)) { S.actionAlerts = S.finder.action_alerts; renderActionBanner(); }
    renderFinder();
  }
  catch (err) { $('notices').innerHTML = `<div class="notice bad">${esc(err.message)}</div>`; }
}

/* ── Tab 2: Evaluate My Idea ──────────────────────────────────────────── */
function quoteBadge(src) {
  if (!src) return '';
  if (src === 'live_cboe') return '<span class="badge b-green">LIVE CBOE</span> ';
  if (src === 'archived_chain') return '<span class="badge b-blue">ARCHIVED CHAIN</span> ';
  if (src === 'theoretical_bs') return '<span class="badge b-amber">THEORETICAL BS</span> ';
  return '';
}

function flagShortLabel(fl) {
  const id = String(fl.id || '');
  if (id === 'macro_event') return (fl.events || []).map(e => `${e.kind} ${String(e.date).slice(5)}`).join(' · ') || 'MACRO EVENT';
  if (id === 'structure_event') return (fl.events || []).map(e => e.kind.replace(/_/g, ' ')).join(' · ') || 'OPEX';
  if (id === 'earnings_implied_vs_past') {
    const d = fl.data || {};
    return ok(d.implied_move_pct) ? `EARNINGS ±${(d.implied_move_pct*100).toFixed(1)}% vs ${(d.hist_median_pct*100).toFixed(1)}% med` : 'EARNINGS PRICING';
  }
  if (id === 'news_volume') return `NEWS SPIKE ${ok(fl.data && fl.data.ratio) ? num(fl.data.ratio,1)+'x' : ''}`;
  if (id === 'ex_dividend') return `EX-DIV ${String(fl.date || '').slice(5)}`;
  if (id === 'pdufa') return `PDUFA ${(fl.events && fl.events[0] && fl.events[0].date) ? String(fl.events[0].date).slice(5) : ''}`;
  if (id === 'material_sec_filing') return `SEC ${(fl.filing && fl.filing.kind) || '8-K'}`;
  if (id === 'bellwether_earnings') return `PEER ${(fl.events || []).map(e => e.bellwether).join('/')}`;
  if (id === 'unexplained_event_vol') return `IV INVERTED ${ok(fl.iv_term_ratio) ? num(fl.iv_term_ratio,2)+'x' : ''}`;
  if (id === 'hard_to_borrow') return `HTB ${ok(fl.implied_borrow_ann) ? Math.round(fl.implied_borrow_ann*100)+'%/yr' : ''}`;
  if (id === 'dealer_gex') return ok(fl.net_gex_usd) && fl.net_gex_usd < 0 ? 'NEG GEX (AMPLIFY)' : 'POS GEX (PIN)';
  if (id === 'vix_backwardation') return `VIX INVERTED ${ok(fl.vix_term_ratio) ? num(fl.vix_term_ratio,2)+'x' : ''}`;
  if (id === 'credit_stress') return `HY OAS ${ok(fl.hy_oas) ? num(fl.hy_oas,2)+'%' : ''}`;
  return words(id).toUpperCase();
}

function contextPillsHtml(flags) {
  if (!Array.isArray(flags) || !flags.length) return '';
  return `<div class="ctx-strip">${flags.map(fl => {
    const sev = fl.severity === 'warning' ? 'warning' : (fl.id === 'dealer_gex' || fl.id === 'structure_event' ? 'muted' : 'info');
    return `<span class="ctx-pill ${sev}" title="${esc(fl.text || '')}">${sev === 'warning' ? '▲ ' : '● '}${esc(flagShortLabel(fl))}</span>`;
  }).join('')}</div>`;
}

function renderFanChartSvg(ho) {
  const tr = ho.trade || null, sp = ho.spread || null;
  const events = (ho.macro_events || []).map(me => ({date: me.date, label: me.kind, color: 'var(--amber)'}));
  if (ho.earnings && ho.earnings.date) events.push({date: ho.earnings.date, label: 'EARN', color: 'var(--bad)'});
  const levels = [];
  let zone = null;
  if (sp && ok(sp.short) && ok(sp.long)) {
    levels.push({val: sp.short, label: 'SHORT', color: 'var(--amber)', dash: '4,3'});
    zone = {val: sp.long, side: sp.kind === 'bull_put' ? 'long' : 'short', color: 'var(--bad)', label: 'Spread max-loss zone', tag: 'LONG'};
  }
  if (tr && ok(tr.stop_px)) levels.push({val: tr.stop_px, label: 'STOP', color: 'var(--bad)', dash: '4,3'});
  if (tr && ok(tr.target_px)) levels.push({val: tr.target_px, label: 'TGT', color: 'var(--good)', dash: '4,3'});
  const tapeN = Array.isArray(ho.tape) ? ho.tape.length : 0;
  return fanChart({tape: ho.tape, fan: ho.fan, price: ho.price, nowLabel: 'TODAY', endDate: ho.end_date,
    lineColor: 'var(--blue)', lineLabel: `Last ${tapeN}d price`, events, levels, zone,
    aria: 'Historical price tape flowing into GARCH probability cone'});
}

function ivTermTip(e, exp, dte, ivPct) {
  hudTip(e, `<div class="ht-h"><span>${esc(exp)}</span><b>${dte} DTE</b></div><div class="ht-r"><span>ATM IV</span><b>${num(ivPct,1)}%</b></div>`);
}
function renderIvTermSvg(exps) {
  const pts = (exps || []).filter(r => ok(r.dte) && ok(r.atm_iv) && r.atm_iv > 0).slice(0, 8);
  if (pts.length < 2) return '';
  const W = 290, H = 68, pL = 36, pR = 14, pT = 12, pB = 18;
  const xMin = pts[0].dte, xMax = Math.max(pts[pts.length - 1].dte, xMin + 1);
  const ivs = pts.map(p => p.atm_iv);
  const yMin = Math.min(...ivs) * 0.92, yMax = Math.max(...ivs) * 1.08 + 1e-4;
  const xOf = d => pL + ((d - xMin) / (xMax - xMin)) * (W - pL - pR);
  const yOf = v => pT + (1 - (v - yMin) / (yMax - yMin)) * (H - pT - pB);
  const inverted = pts[0].atm_iv > pts[pts.length - 1].atm_iv * 1.05;
  const col = inverted ? 'var(--bad)' : 'var(--good)';
  const path = pts.map((p, i) => `${i === 0 ? 'M' : 'L'}${xOf(p.dte).toFixed(1)},${yOf(p.atm_iv).toFixed(1)}`).join(' ');
  const area = `M${xOf(pts[0].dte).toFixed(1)},${(H - pB).toFixed(1)} ` + pts.map(p => `L${xOf(p.dte).toFixed(1)},${yOf(p.atm_iv).toFixed(1)}`).join(' ') + ` L${xOf(pts[pts.length - 1].dte).toFixed(1)},${(H - pB).toFixed(1)} Z`;
  const dots = pts.map(p => `<circle cx="${xOf(p.dte).toFixed(1)}" cy="${yOf(p.atm_iv).toFixed(1)}" r="3.4" fill="${col}" stroke="var(--bg)" stroke-width="1.2" style="cursor:pointer" onmousemove="ivTermTip(event,'${esc(p.expiration || '')}',${p.dte},${(p.atm_iv*100).toFixed(2)})" onmouseleave="hudTip(null)"/>`).join('');
  return `<div style="display:flex;align-items:center;gap:12px;margin:6px 0 8px;padding:7px 11px;background:var(--bg);border:1px solid var(--line);border-radius:6px">
    <svg viewBox="0 0 ${W} ${H}" style="width:250px;max-width:100%;height:auto;flex-shrink:0" role="img" aria-label="ATM IV term structure sparkline">
      <line x1="${pL}" y1="${pT}" x2="${W - pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".35" stroke-dasharray="2,3"/>
      <line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="var(--line)" stroke-opacity=".55"/>
      <path d="${area}" fill="${col}" fill-opacity="0.14"/>
      <path d="${path}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>
      ${dots}
      <text x="${pL - 5}" y="${pT + 4}" text-anchor="end" font-size="9">${(yMax * 100).toFixed(0)}%</text>
      <text x="${pL - 5}" y="${H - pB}" text-anchor="end" font-size="9">${(yMin * 100).toFixed(0)}%</text>
      <text x="${pL}" y="${H - 3}" font-size="9">${pts[0].dte}d</text>
      <text x="${W - pR}" y="${H - 3}" text-anchor="end" font-size="9">${pts[pts.length - 1].dte}d</text>
    </svg>
    <div style="font-size:11.5px"><b style="color:${col}">${inverted ? 'Inverted Term Structure' : 'Normal Term Structure'}</b><div class="muted">${pts[0].dte}d ATM ${(pts[0].atm_iv*100).toFixed(1)}% → ${pts[pts.length-1].dte}d ${(pts[pts.length-1].atm_iv*100).toFixed(1)}%</div></div>
  </div>`;
}

"""
