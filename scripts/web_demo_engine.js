/* Client-side interactive quant demo engine for static Vercel hosting of Options Desk.
 * Intercepts /now/api/*, /decide/api/*, /desk/api/*, and /crypto/api/* using real exported market snapshots
 * plus live in-browser Black-Scholes pricing, 2D Price x IV risk surfaces, cross-asset book risk,
 * GARCH odds leverage/stop sliders, and sessionStorage-sandboxed paper books.
 */
(function () {
  'use strict';

  // ── Parent-theme & query-param boot sync (runs before page _initTheme) ──
  try {
    const qp = new URLSearchParams(location.search);
    const reqTheme = qp.get('theme');
    if (reqTheme && !sessionStorage.getItem('options-demo-theme-manual')) {
      const norm = reqTheme === 'light' || reqTheme === 'paper' ? 'paper' : (reqTheme === 'quant_desk' ? 'quant_desk' : 'dark');
      localStorage.setItem('options-desk-theme', norm);
      localStorage.setItem('decision-hub-theme', norm);
      localStorage.setItem('crypto-desk-theme', norm);
      localStorage.setItem('desk-bloomberg-theme', norm);
    }
    const reqTab = qp.get('tab');
    if (reqTab) {
      const page = (window.__DEMO_META && window.__DEMO_META.page) || '';
      if (page === 'decide') localStorage.setItem('decision-hub-tab', reqTab);
      if (page === 'crypto') localStorage.setItem('crypto-desk-tab', reqTab);
      if (page === 'guide') localStorage.setItem('platform-guide-tab', reqTab);
      if (page === 'desk') {
        window.addEventListener('DOMContentLoaded', () => {
          setTimeout(() => {
            if (typeof window.showTab === 'function') window.showTab(reqTab);
            if (reqTab === 'sandbox' && typeof window.runSandbox === 'function') window.runSandbox();
            if (reqTab === 'options' && typeof window.loadOptionsScan === 'function') window.loadOptionsScan(false);
            if (reqTab === 'discover' && typeof window.loadDiscover === 'function') window.loadDiscover(false);
          }, 80);
        });
      }
    }
  } catch {}

  document.addEventListener('click', (e) => {
    const b = e.target && e.target.closest && e.target.closest('#b-theme');
    if (b) { try { sessionStorage.setItem('options-demo-theme-manual', '1'); } catch {} }
  }, true);

  // ── Pure Black-Scholes & Probability Math ────────────────────────────────
  const SQRT2PI = Math.sqrt(2 * Math.PI);
  function normPdf(x) { return Math.exp(-0.5 * x * x) / SQRT2PI; }
  function normCdf(x) {
    if (x < -8) return 0;
    if (x > 8) return 1;
    const s = x < 0 ? -1 : 1;
    const z = Math.abs(x) / Math.SQRT2;
    const t = 1 / (1 + 0.3275911 * z);
    const poly = ((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t;
    const erf = 1 - poly * Math.exp(-z * z);
    return 0.5 * (1 + s * erf);
  }
  function bsPrice(type, S, K, T, r, sig) {
    const isCall = String(type).toLowerCase().startsWith('c');
    const intr = isCall ? Math.max(0, S - K) : Math.max(0, K - S);
    if (!(T > 1e-6) || !(sig > 1e-4) || !(S > 0) || !(K > 0)) return intr;
    const v = sig * Math.sqrt(T);
    const d1 = (Math.log(S / K) + (r + 0.5 * sig * sig) * T) / v;
    const d2 = d1 - v;
    const df = Math.exp(-r * T);
    return isCall ? S * normCdf(d1) - K * df * normCdf(d2) : K * df * normCdf(-d2) - S * normCdf(-d1);
  }
  function bsGreeks(type, S, K, T, r, sig) {
    const isCall = String(type).toLowerCase().startsWith('c');
    const effT = Math.max(T, 1 / 365);
    const effSig = Math.max(sig, 0.03);
    const sqrtT = Math.sqrt(effT);
    const v = effSig * sqrtT;
    const d1 = (Math.log(Math.max(S, 1e-6) / Math.max(K, 1e-6)) + (r + 0.5 * effSig * effSig) * effT) / v;
    const d2 = d1 - v;
    const pdf1 = normPdf(d1);
    const df = Math.exp(-r * effT);
    const delta = isCall ? normCdf(d1) : normCdf(d1) - 1;
    const gamma = pdf1 / (S * v);
    const thetaAnn = -(S * pdf1 * effSig) / (2 * sqrtT) + (isCall ? -r * K * df * normCdf(d2) : r * K * df * normCdf(-d2));
    const vega1pct = (S * pdf1 * sqrtT) * 0.01;
    return { delta, gamma, thetaDay: thetaAnn / 365, vega1pct };
  }

  function twoBarrierProbs(a, b, sd) {
    // Exact continuous-time zero-drift Brownian first-passage on (-a, +b) with W_T ~ N(0, sd^2).
    // Uses killed-density reflection images plus Optional Stopping Theorem: b*pWin - a*pLoss + E[W_T * 1_{stay}] = 0.
    const ea = Math.max(1e-6, a), eb = Math.max(1e-6, b), s = Math.max(1e-5, sd);
    const L = ea + eb;
    let pStay = 0, ewStay = 0;
    const intXNorm = (m) => {
      const zb = (eb - m) / s, za = (-ea - m) / s;
      return m * (normCdf(zb) - normCdf(za)) - s * (normPdf(zb) - normPdf(za));
    };
    for (let k = -8; k <= 8; k++) {
      const mPos = 2 * k * L;
      const mNeg = 2 * eb + 2 * k * L;
      pStay += (normCdf((eb - mPos) / s) - normCdf((-ea - mPos) / s))
             - (normCdf((eb - mNeg) / s) - normCdf((-ea - mNeg) / s));
      ewStay += intXNorm(mPos) - intXNorm(mNeg);
    }
    pStay = Math.max(0, Math.min(1, pStay));
    const pExit = Math.max(0, 1 - pStay);
    const pWin = Math.max(0, Math.min(pExit, (ea * pExit - ewStay) / L));
    const pLoss = Math.max(0, Math.min(pExit, pExit - pWin));
    return { pWin, pLoss, pStay };
  }

  // Export math helpers for automated Node verification tests
  if (typeof window !== 'undefined') {
    window.__DEMO_BS = { normCdf, normPdf, bsPrice, bsGreeks, twoBarrierProbs };
  }

  // ── Lazy JSON Chunk Loader ───────────────────────────────────────────────
  const _origFetch = typeof window !== 'undefined' && window.fetch ? window.fetch.bind(window) : null;
  const _chunks = {};
  function loadChunk(name) {
    if (!_chunks[name]) {
      _chunks[name] = _origFetch('./data/' + name + '.json')
        .then(r => { if (!r.ok) throw new Error('Failed to load ' + name); return r.json(); });
    }
    return _chunks[name];
  }
  // Quietly prefetch eval chunk shortly after boot so Evaluate & Sandbox feel instant
  if (typeof window !== 'undefined' && _origFetch) {
    window.addEventListener('DOMContentLoaded', () => {
      setTimeout(() => { loadChunk('eval').catch(() => {}); }, 500);
    });
  }

  // ── Session-Sandboxed State Helpers ──────────────────────────────────────
  function getSess(key, seed) {
    try {
      const raw = sessionStorage.getItem(key);
      if (raw) return JSON.parse(raw);
    } catch {}
    return JSON.parse(JSON.stringify(seed));
  }
  function setSess(key, val) {
    try { sessionStorage.setItem(key, JSON.stringify(val)); } catch {}
  }

  function recomputeJournalScorecard(j) {
    const open = j.open || [], closed = j.closed || [];
    const n = closed.length;
    const wins = closed.filter(r => Number(r.pnl_usd || 0) > 0).length;
    const totPnl = closed.reduce((a, r) => a + Number(r.pnl_usd || 0), 0);
    const gw = closed.filter(r => Number(r.pnl_usd || 0) > 0).reduce((a, r) => a + Number(r.pnl_usd || 0), 0);
    const gl = Math.abs(closed.filter(r => Number(r.pnl_usd || 0) < 0).reduce((a, r) => a + Number(r.pnl_usd || 0), 0));
    const avgR = n ? closed.reduce((a, r) => a + Number(r.r_multiple || 0), 0) / n : null;
    const avgProc = n ? closed.reduce((a, r) => a + Number(r.process_score_pct || 0), 0) / n : null;
    const discLoss = closed.filter(r => Number(r.pnl_usd || 0) < 0 && Number(r.process_score_pct || 0) >= 75).length;
    const bucket = (field) => {
      const map = {};
      for (const r of closed) {
        const k = String(r[field] || 'other');
        (map[k] = map[k] || []).push(r);
      }
      return Object.entries(map).sort((a, b) => a[0].localeCompare(b[0])).map(([k, rows]) => {
        const c = rows.length;
        const w = rows.filter(x => Number(x.pnl_usd || 0) > 0).length;
        const wSum = rows.filter(x => Number(x.pnl_usd || 0) > 0).reduce((a, x) => a + Number(x.pnl_usd || 0), 0);
        const lSum = Math.abs(rows.filter(x => Number(x.pnl_usd || 0) < 0).reduce((a, x) => a + Number(x.pnl_usd || 0), 0));
        return {
          key: k, n: c, win_rate: c ? w / c : null,
          avg_r: c ? rows.reduce((a, x) => a + Number(x.r_multiple || 0), 0) / c : null,
          profit_factor: lSum > 0 ? wSum / lSum : (wSum > 0 ? 9.99 : null),
          total_pnl_usd: rows.reduce((a, x) => a + Number(x.pnl_usd || 0), 0),
          avg_process_pct: c ? rows.reduce((a, x) => a + Number(x.process_score_pct || 0), 0) / c : null,
          provisional: c < 10,
        };
      });
    };
    const bySrc = bucket('source'), byVeh = bucket('vehicle');
    const byType = bucket('thesis_type');
    const bestOf = arr => arr.length ? arr.slice().sort((a, b) => (b.avg_r || -99) - (a.avg_r || -99))[0] : null;
    // Two-layer Thesis vs Vehicle grading summary
    const graded = closed.filter(r => r.vehicle_grade && r.vehicle_grade !== 'UNGRADED');
    const dirRows = closed.filter(r => r.thesis_right === 0 || r.thesis_right === 1);
    const rightRows = dirRows.filter(r => r.thesis_right === 1);
    const leakRows = rightRows.filter(r => Number(r.pnl_usd || 0) <= 0);
    const leakUsd = Number(leakRows.reduce((a, r) => a + Number(r.pnl_usd || 0), 0).toFixed(2));
    const ovCount = graded.filter(r => r.vehicle_grade === 'RISK_OVERSHOOT').length;
    const hitRate = dirRows.length ? rightRows.length / dirRows.length : null;
    const capRate = rightRows.length ? rightRows.filter(r => Number(r.pnl_usd || 0) > 0).length / rightRows.length : null;
    j.scorecard = {
      open_count: open.length, closed_count: n,
      overall: { win_rate: n ? wins / n : null, avg_r: avgR, profit_factor: gl > 0 ? gw / gl : null, total_pnl_usd: Number(totPnl.toFixed(2)) },
      process: { avg_all_pct: avgProc, disciplined_losses: discLoss },
      calibration: { user_brier: 0.218, market_brier: 0.250, n_calibrated: n, min_n: 20, note: 'Demo sandbox journal — browser session state only.' },
      thesis_vs_vehicle: {
        n_graded: graded.length, n_directional: dirRows.length, n_right: rightRows.length,
        thesis_hit_rate: hitRate, capture_rate_when_right: capRate,
        vehicle_leak_count: leakRows.length, vehicle_leak_usd: leakUsd, risk_overshoot_count: ovCount,
        by_thesis_type: byType,
        diagnostic: graded.length
          ? (leakRows.length ? `${leakRows.length} right-direction trade(s) leaked $${Math.abs(leakUsd).toFixed(0)} to vehicle drag.` : `Clean vehicle capture across ${graded.length} graded trade(s).`)
          : 'Close a demo trade with an underlying exit price to see live two-layer Thesis vs Vehicle grading.',
      },
      proof_sprint: {
        status: n >= 30 && avgProc >= 80 && (avgR || 0) > 0 ? 'READY_TO_SCALE' : 'IN_PROGRESS',
        closed_trades: n, paper_closed_trades: n, live_closed_trades: 0, target_trades: 30,
        progress_pct: Number(Math.min(100, (n / 30) * 100).toFixed(1)),
        target_process_pct: 80, avg_process_pct: avgProc, process_ready: avgProc != null && avgProc >= 80,
        net_realized_r: Number(closed.reduce((a, r) => a + Number(r.r_multiple || 0), 0).toFixed(2)),
        ready_to_scale: n >= 30 && avgProc >= 80 && (avgR || 0) > 0,
        best_source: bestOf(bySrc), best_vehicle: bestOf(byVeh),
        summary: 'Sandboxed browser session sprint — log and close paper decisions to see live grading.',
      },
      tilt_status: { triggered: false, severity: 'OK', reason: '' },
      by_source: bySrc, by_thesis_type: byType, by_conviction: bucket('conviction'), by_thesis_tag: bucket('thesis_tag'), by_vehicle: byVeh,
    };
    return j;
  }

  function gradeDemoThesisVsVehicle(direction, entryPx, uExit, pnl, rMult) {
    if (!(uExit > 0) || !(entryPx > 0)) return { thesis_right: null, vehicle_grade: 'UNGRADED' };
    const sign = String(direction || 'bull').toLowerCase() === 'bear' ? -1 : 1;
    const mv = sign * (uExit / entryPx - 1);
    const tr = mv >= 0.0025 ? 1 : (mv <= -0.0025 ? 0 : null);
    if (tr === 1) return { thesis_right: 1, vehicle_grade: pnl > 0 ? 'CAPTURED_EDGE' : 'VEHICLE_LEAK' };
    if (tr === 0) return { thesis_right: 0, vehicle_grade: rMult >= -1.05 ? 'PROTECTED_DOWNSIDE' : 'RISK_OVERSHOOT' };
    return { thesis_right: null, vehicle_grade: pnl > 0 ? 'VOL_CARRY_WIN' : 'THETA_DRAG' };
  }

  function planDemoThesisClient(body, core, ev) {
    const prompt = String(body.prompt || '').trim();
    const low = ' ' + prompt.toLowerCase() + ' ';
    const CRYPTO = new Set(['BTC', 'ETH', 'SOL', 'DOGE', 'AVAX', 'LINK', 'SUI', 'XRP', 'ADA', 'AAVE']);
    let theme = 'macro_other', sym = 'SPY', dir = 'bull', bene = ['SPY', 'GLD'], pres = ['TLT'];
    if (/tariff|china|trade war|export control/.test(low)) { theme = 'trade_tariffs'; sym = 'SMH'; dir = 'bear'; bene = ['GLD', 'XLP', 'XLU']; pres = ['FXI', 'EEM', 'SMH', 'XLI']; }
    else if (/bitcoin|btc|ethereum|eth|solana|sol|crypto|sec |stablecoin/.test(low)) { theme = 'crypto_policy'; sym = low.includes('sol') ? 'SOL' : (low.includes('eth') ? 'ETH' : 'BTC'); dir = /reject|ban|crackdown/.test(low) ? 'bear' : 'bull'; bene = ['BTC', 'ETH', 'IBIT']; pres = []; }
    else if (/fed |fomc|rate |powell|cut|hike/.test(low)) { theme = 'fed_rates'; sym = 'TLT'; dir = /delay|pause|hike|hawkish|hot/.test(low) ? 'bear' : 'bull'; bene = ['TLT', 'QQQ', 'GLD']; pres = ['XLF', 'XLE']; }
    else if (/oil|opec|crude|energy/.test(low)) { theme = 'energy'; sym = 'XLE'; dir = 'bull'; bene = ['XLE', 'CVX', 'XOM']; pres = ['XLI', 'TLT']; }
    else if (/war|sanction|geopolit|missile|ceasefire/.test(low)) { theme = 'geopolitics'; sym = 'GLD'; dir = /ceasefire|truce/.test(low) ? 'bear' : 'bull'; bene = ['GLD', 'XLE', 'XLP']; pres = ['EEM', 'FXI']; }
    if (body.symbol && String(body.symbol).trim()) sym = String(body.symbol).trim().toUpperCase();
    if (body.direction && ['bull', 'bear', 'neutral_vol'].includes(body.direction)) dir = body.direction;
    const ac = CRYPTO.has(sym) ? 'crypto' : 'equity';
    const refPx = (ev && ev.spots && ev.spots[sym]) || null;
    const reg = (core.decide_theses && core.decide_theses.regime) || { posture: 'MIXED_NEUTRAL', headline: 'Demo regime snapshot.' };
    const stopPct = ac === 'crypto' ? 0.085 : 0.055;
    const evalDir = dir === 'neutral_vol' ? 'bull' : dir;
    const ripples = [...bene, ...pres].filter(x => x !== sym).slice(0, 3).map(rSym => {
      const rDir = bene.includes(rSym) ? (dir === 'bear' ? 'bull' : 'bull') : 'bear';
      const rAc = CRYPTO.has(rSym) ? 'crypto' : 'equity';
      return {
        symbol: rSym, asset_class: rAc, direction: rDir, tier: '2nd_order',
        close: (ev && ev.spots && ev.spots[rSym]) || null, ret_5d_pct: null, iv_vs_rv: null,
        unpriced_label: 'LAGGER / CLEAN', rationale: `2nd-order ${theme.replace(/_/g, ' ')} expression`, score: 62,
      };
    });
    const ifThen = {
      event_name: `${sym} ${dir.toUpperCase()} — ${prompt.slice(0, 56)}`,
      event_date: null, days_away: null, theme, primary_symbol: sym, regime_posture: reg.posture || 'MIXED_NEUTRAL',
      pre_event_rule: 'Avoid buying peak front-month IV before the catalyst; execute pre-committed branches at 12:00 / 15:45 ET.',
      branches: [
        { id: 'shock_negative', label: 'Branch A — Shock / Negative Surprise', trigger: `${sym} gaps adverse or VIX9D/VIX > 1.05`, tfsa_action: `Hold SGOV or rotate to ${bene[0] || 'GLD'}.`, taxable_options_action: `60-90 DTE put debit vertical on ${pres[0] || sym}.`, crypto_action: 'Stand down from leveraged perps; wait for funding flush.' },
        { id: 'consensus_iv_crush', label: 'Branch B — In-Line / IV Crush', trigger: 'Front IV collapses 1-2 sessions post-event', tfsa_action: 'Wait for Post-Catalyst Drift confirmation.', taxable_options_action: 'SPY O1 60-120 DTE bull put if IV/GARCH >= 1.15x (k <= 0.35).', crypto_action: 'BTC/ETH spot or IBIT/ETHX if 28d > 0 & > 100d SMA.' },
        { id: 'relief_positive', label: 'Branch C — Relief / Bullish Surprise', trigger: `${sym} breaks higher with vol normalizing`, tfsa_action: `Stage ${ripples[0] ? ripples[0].symbol : sym} shares with noise-safe stop.`, taxable_options_action: `60-90 DTE call debit vertical on ${ripples[0] ? ripples[0].symbol : sym}.`, crypto_action: 'Spot BTC/ETH on flush; avoid >+35% APR crowded funding.' },
      ],
    };
    const card = {
      thesis_id: 'demo_' + Date.now(),
      trigger_type: 'CUSTOM_THESIS',
      thesis_type: 'policy_macro',
      theme, theme_label: theme.replace(/_/g, ' '),
      evidence_badge: 'UNTESTED · PAPER ONLY',
      narrative_source: 'deterministic',
      title: `${sym} ${dir.toUpperCase()} — ${prompt.slice(0, 64)}`,
      what_changed: `Demo catalyst thesis plan: "${prompt}" (computed client-side from exported snapshot).`,
      primary_symbol: sym, asset_class: ac, direction: dir, ref_px: refPx, horizon_days: 21,
      regime_posture: reg.posture || 'MIXED_NEUTRAL',
      transmission: { beneficiaries: bene, pressured: pres, crypto_impact: 'Check BTC 100d trend and funding crowding before sizing.' },
      ripple_opportunities: ripples,
      if_then_playbook: ifThen,
      priced_in_check: {
        ref_px: refPx, noise_stop_pct: stopPct * 0.85, vol_stance: 'FAIR_PRICED', is_already_priced_in: false,
        note: `Noise-safe stop floor ${(stopPct * 85).toFixed(1)}%. Open Evaluate & Gate to inspect live SVI surface & Odds brakes.`,
      },
      course_of_action: {
        tfsa_action: ac === 'crypto' ? `TFSA route: express ${sym} via spot ETF (IBIT/ETHX) to avoid perp funding & liquidation.` : (dir === 'bear' ? `TFSA cannot short; rotate defensively to ${bene[0] || 'SGOV'}.` : `TFSA shares on ${sym} with stop >= ${(stopPct * 100).toFixed(1)}%.`),
        taxable_options_action: `60-90 DTE ${sym} ${evalDir === 'bull' ? 'call' : 'put'} debit vertical (limit at 12:00 / 15:45 ET).`,
        crypto_action: ac === 'crypto' ? `Spot 1x or <=2x with Maker ALO limit and stop >= ${(stopPct * 100).toFixed(1)}%.` : 'Watch BTC trend & funding flush for macro confirmation.',
        recommended_vehicle_id: ac === 'crypto' ? 'spot_1x' : (dir === 'bear' ? 'debit_vertical' : 'shares'),
        suggested_stop_pct: stopPct, suggested_target_pct: Number((stopPct * 2).toFixed(3)),
        execution_timing: 'Options/ETFs: 12:00 or 15:45 ET limit orders.',
      },
      steelman_for: [`Structured cross-asset transmission (${bene.join(', ')} vs ${pres.join(', ') || 'n/a'}).`, `Stop set at ${(stopPct * 100).toFixed(1)}% outside noise floor.`],
      devil_advocate_against: ['Untested discretionary thesis (PAPER ONLY until proven).', 'Verify IV/GARCH ratio in Evaluate before paying option premium.'],
      kill_criteria: `${(stopPct * 100).toFixed(1)}% price stop · 21d time exit`,
      evaluate_params: {
        symbol: sym, asset_class: ac, direction: evalDir, horizon_days: 21, stop_pct: stopPct, target_pct: stopPct * 2,
        account_type: dir === 'bear' ? 'taxable' : (body.account_type || 'tfsa'),
        vehicle_id: ac === 'equity' ? (dir === 'bear' ? 'debit_vertical' : 'shares') : null,
        source: 'my_idea', signal_id: null, thesis_type: 'policy_macro', catalyst_trigger: `CUSTOM_THESIS: ${prompt.slice(0, 80)}`,
        invalidation_note: `${(stopPct * 100).toFixed(1)}% price stop · 21d exit`, regime_at_entry: reg.posture || '',
      },
    };
    return { card, regime: reg, matching_policy_markets: [] };
  }

  // ── Live Client-Side Multi-Leg Options Analyzer (2D Price x IV Surface) ──
  function analyzeLegsClient(body) {
    const spot = Number(body.spot || 100);
    const legs = Array.isArray(body.legs) ? body.legs : [];
    const daysElapsed = Math.max(0, Number(body.days_elapsed || 0));
    const ivShock = Number(body.iv_shock_pct || 0) / 100;
    const r = 0.043;
    if (!legs.length) return { ok: false, error: 'At least one leg required' };

    const minDte = Math.max(1, Math.min(...legs.map(l => Math.max(1, Number(l.dte || 30)))));
    const effElapsed = Math.max(0, Math.min(daysElapsed, Math.max(0, minDte - 1)));

    let netMid = 0, netCross = 0, deltaD = 0, thetaD = 0, vegaD = 0;
    const legMeta = [];
    for (const lg of legs) {
      const sign = String(lg.side || 'BUY').toUpperCase() === 'SELL' ? -1 : 1;
      const qty = Math.max(1, Number(lg.qty || 1));
      const dte = Math.max(1, Number(lg.dte || 30));
      const K = Number(lg.strike);
      const baseIv = Math.max(0.05, Number(lg.iv || 0.25));
      const T0 = Math.max(1 / 365, dte / 365);
      const bsT0 = bsPrice(lg.opt_type, spot, K, T0, r, baseIv);
      const hasMid = lg.mid != null && isFinite(Number(lg.mid)) && Number(lg.mid) > 0;
      const mid = hasMid ? Number(lg.mid) : bsT0;
      const t0Resid = hasMid ? (bsT0 - mid) : 0;
      const bid = Number(lg.bid != null ? lg.bid : mid * 0.96);
      const ask = Number(lg.ask != null ? lg.ask : mid * 1.04);
      netMid += sign * qty * mid;
      netCross += sign * qty * (sign > 0 ? ask : bid);
      const curT = Math.max(1 / 365, (dte - effElapsed) / 365);
      const curIv = Math.max(0.05, baseIv * Math.max(0.25, 1 + ivShock));
      const g = bsGreeks(lg.opt_type, spot, K, curT, r, curIv);
      deltaD += sign * qty * g.delta * 100 * spot;
      thetaD += sign * qty * g.thetaDay * 100;
      vegaD += sign * qty * g.vega1pct * 100;
      legMeta.push({ lg, sign, qty, dte, K, baseIv, mid, t0Resid, g });
    }

    const isCredit = netMid < 0;
    const absMid = Math.max(0.01, Math.abs(netMid));
    const spreadCost = Math.abs(netCross - netMid);
    const fricPct = Math.min(0.95, spreadCost / absMid);

    // Build 5 x 7 Price x IV Risk Surface ($), anchored cleanly so (dP=0, dIv=0, T+0) starts at $0
    const pShocks = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15];
    const ivShocks = [-0.20, -0.10, 0.0, 0.10, 0.20];
    const gridPnl = ivShocks.map(dIv => pShocks.map(dP => {
      const sNew = spot * (1 + dP);
      let pnlUsd = 0;
      for (const m of legMeta) {
        const remT = Math.max(1 / 365, (m.dte - effElapsed) / 365);
        const remFrac = Math.max(0, (m.dte - effElapsed) / Math.max(1, m.dte));
        const iv = Math.max(0.05, m.baseIv * Math.max(0.25, 1 + ivShock + dIv));
        const val = bsPrice(m.lg.opt_type, sNew, m.K, remT, r, iv);
        pnlUsd += m.sign * m.qty * (val - (m.mid + remFrac * m.t0Resid)) * 100;
      }
      return Math.round(pnlUsd);
    }));

    // Dense strike-inclusive expiration grid for exact breakevens, max risk, and dx-weighted lognormal PoP
    const strikes = legMeta.map(m => m.K).filter(k => k > 0);
    const loDom = Math.max(0.01, Math.min(spot * 0.35, ...strikes.map(k => k * 0.85)));
    const hiDom = Math.max(spot * 2.0, ...strikes.map(k => k * 1.15));
    const xSet = new Set(strikes);
    const N = 400;
    for (let i = 0; i <= N; i++) xSet.add(loDom + (i / N) * (hiDom - loDom));
    const xs = Array.from(xSet).sort((a, b) => a - b);
    const expPnls = xs.map(px => {
      let pnl = 0;
      for (const m of legMeta) {
        const remExp = Math.max(0, m.dte - minDte) / 365;
        let val;
        if (remExp <= 1e-5) {
          const isC = String(m.lg.opt_type).toLowerCase().startsWith('c');
          val = isC ? Math.max(0, px - m.K) : Math.max(0, m.K - px);
        } else {
          val = bsPrice(m.lg.opt_type, px, m.K, remExp, r, m.baseIv);
        }
        pnl += m.sign * m.qty * (val - m.mid) * 100;
      }
      return pnl;
    });

    let minExpPnl = 0;
    const breakevens = [];
    for (let i = 0; i < xs.length; i++) {
      if (expPnls[i] < minExpPnl) minExpPnl = expPnls[i];
      if (i > 0) {
        const y0 = expPnls[i - 1], y1 = expPnls[i];
        if ((y0 < 0 && y1 >= 0) || (y0 > 0 && y1 <= 0)) {
          const t = Math.abs(y0) / Math.max(1e-9, Math.abs(y1 - y0));
          const be = Number((xs[i - 1] + t * (xs[i] - xs[i - 1])).toFixed(2));
          if (!breakevens.length || Math.abs(be - breakevens[breakevens.length - 1]) > 0.02) {
            breakevens.push(be);
          }
        }
      }
    }

    // Lognormal dx-weighted midpoint integration for market-implied PoP
    const avgIv = legMeta.reduce((a, m) => a + m.baseIv, 0) / legMeta.length;
    const tExp = minDte / 365;
    const sdExp = Math.max(0.02, avgIv * Math.sqrt(tExp));
    const muExp = Math.log(spot) + (r - 0.5 * avgIv * avgIv) * tExp;
    let totMass = 0, posMass = 0;
    for (let i = 1; i < xs.length; i++) {
      const midS = 0.5 * (xs[i - 1] + xs[i]);
      const dx = xs[i] - xs[i - 1];
      const z = (Math.log(midS) - muExp) / sdExp;
      const mass = (normPdf(z) / (midS * sdExp)) * dx;
      totMass += mass;
      if (0.5 * (expPnls[i - 1] + expPnls[i]) > 0) posMass += mass;
    }
    const popMkt = totMass > 1e-12 ? Math.max(0.01, Math.min(0.99, posMass / totMass)) : 0.5;

    const hasShort = legs.some(l => String(l.side).toUpperCase() === 'SELL');
    const tfsaLegal = !hasShort && legs.length === 1;
    const structureName = legs.length === 1
      ? `${legs[0].side === 'SELL' ? 'Short' : 'Long'} ${String(legs[0].opt_type).toUpperCase()}`
      : (legs.length === 2 ? (isCredit ? 'Credit Vertical' : 'Debit Vertical') : `${legs.length}-Leg Custom`);
    const lim1 = absMid.toFixed(2);
    const lim2 = Math.max(0.01, absMid + (isCredit ? -1 : 1) * spreadCost * 0.25).toFixed(2);
    const abort = Math.max(0.01, absMid + (isCredit ? -1 : 1) * spreadCost * 0.35).toFixed(2);

    return {
      ok: true,
      analysis: {
        structure_name: structureName,
        is_credit: isCredit,
        tfsa_legal: tfsaLegal,
        net_mid: Number(absMid.toFixed(2)),
        net_cross: Number(Math.abs(netCross).toFixed(2)),
        friction_pct: Number(fricPct.toFixed(4)),
        max_risk_usd: Math.max(10, Math.round(Math.abs(minExpPnl))),
        breakevens: breakevens.slice(0, 2),
        delta_dollars: Math.round(deltaD),
        theta_per_day_usd: Number(thetaD.toFixed(2)),
        vega_per_1pct_usd: Number(vegaD.toFixed(2)),
        pop_mkt: Number(popMkt.toFixed(3)),
        grid_price_shocks: pShocks,
        grid_iv_shocks: ivShocks,
        grid_pnl: gridPnl,
        ladder: {
          step1_label: `Step 1 (0-3m): Post ${isCredit ? 'SELL' : 'BUY'} LIMIT @ $${lim1} (mid)`,
          step2_label: `Step 2 (3-6m): Step to $${lim2} (k=0.25)`,
          abort_label: `HARD ABORT: Cancel if not filled by $${abort} (k<=0.35 cap)`,
        },
      },
    };
  }

  // ── Live Client-Side Payoff + SVI Sandbox (/desk/api/express) ────────────
  function buildExpressClient(params, evalData, optData) {
    const tk = (params.get('ticker') || 'SPY').trim().toUpperCase() || 'SPY';
    const dir = (params.get('dir') || 'BULLISH').toUpperCase();
    const tgtPct = Number(params.get('target') ?? 8);
    const days = Math.max(7, Math.min(180, Number(params.get('days') || 30)));
    const risk = Math.max(50, Number(params.get('risk') || 300));
    const acct = (params.get('account') || 'tfsa').toLowerCase();
    const owns = params.get('owns') === '1';

    // Use exact pre-computed SVI payload when parameters match the default seed!
    const pre = evalData && evalData.express && evalData.express[tk];
    if (pre && dir === 'BULLISH' && Math.abs(tgtPct - 8) < 0.01 && days === 30 && Math.abs(risk - 300) < 1 && acct === 'tfsa' && !owns) {
      return pre;
    }

    const scrRow = (optData && optData.discover && optData.discover.screener_rows || []).find(r => r.ticker === tk);
    const spot = Number((pre && pre.spot) || (evalData && evalData.spots && evalData.spots[tk]) || (scrRow && scrRow.spot) || 100);
    const ivPct = Number((pre && pre.iv_pct) || (scrRow && scrRow.rv20_pct) || 24);
    const iv = Math.max(0.08, Math.min(1.5, ivPct / 100));
    const T = days / 365;
    const r = 0.043;
    const effMove = dir === 'BEARISH' ? -Math.min(0.85, Math.abs(tgtPct) / 100) : (dir === 'NEUTRAL' ? 0 : Math.min(3.0, tgtPct / 100));
    const targetPx = Number((spot * (1 + effMove)).toFixed(2));
    const sd = Math.max(0.02, iv * Math.sqrt(T));
    const viewMeanLog = Math.log(Math.max(0.1, 1 + effMove)) - 0.5 * sd * sd;

    // View-tilted lognormal integration grid covering both market and view-shifted mass
    const loX = Math.max(spot * 0.25, Math.min(spot, targetPx) * Math.exp(-3.0 * sd));
    const hiX = Math.max(spot, targetPx) * Math.exp(3.0 * sd);
    const N = 61;
    const prices = [], pdfMktRaw = [], pdfViewRaw = [];
    for (let i = 0; i < N; i++) {
      const p = loX + (i / (N - 1)) * (hiX - loX);
      prices.push(Number(p.toFixed(2)));
      const lr = Math.log(p / spot);
      const zMkt = (lr + 0.5 * sd * sd) / sd;
      const zView = (lr - viewMeanLog) / sd;
      pdfMktRaw.push(normPdf(zMkt) / (p * sd));
      pdfViewRaw.push(normPdf(zView) / (p * sd));
    }
    const maxPdf = Math.max(1e-9, ...pdfMktRaw);
    const pdfNorm = pdfMktRaw.map(v => Number((v / maxPdf).toFixed(4)));
    const sumView = Math.max(1e-12, pdfViewRaw.reduce((a, v) => a + v, 0));
    const wView = pdfViewRaw.map(v => v / sumView);
    const integratePayoff = (payoffs) => {
      let ev = 0, pop = 0;
      for (let i = 0; i < payoffs.length; i++) {
        ev += wView[i] * payoffs[i];
        if (payoffs[i] > 0) pop += wView[i];
      }
      return { ev: Math.round(ev), pop: Number(Math.max(0.01, Math.min(0.99, pop)).toFixed(3)) };
    };

    const stepK = spot >= 200 ? 5 : (spot >= 50 ? 1 : 0.5);
    const roundK = x => Math.max(stepK, Math.round(x / stepK) * stepK);
    const optType = dir === 'BEARISH' ? 'put' : 'call';

    // Vehicle 1: Shares (always TFSA OK for bullish/neutral; short shares taxable only)
    const stopFrac = Math.max(0.04, Math.min(0.12, sd * 0.8));
    const stopPx = Number((spot * (dir === 'BEARISH' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
    const shQty = Math.max(1, Math.round(risk / Math.max(0.01, spot * stopFrac)));
    const shSign = dir === 'BEARISH' ? -1 : 1;
    const shPayoff = prices.map(p => Number(((p - spot) * shSign * shQty).toFixed(1)));
    const shStat = integratePayoff(shPayoff);

    // Vehicle 2: Single Option (~60-90d to reduce theta burn)
    const dteSingle = Math.max(days + 21, 45);
    const kSingle = roundK(spot * (dir === 'BEARISH' ? 0.98 : 1.02));
    const pxSingle = Math.max(0.15, bsPrice(optType, spot, kSingle, dteSingle / 365, r, iv));
    const gSingle = bsGreeks(optType, spot, kSingle, dteSingle / 365, r, iv);
    const qtySingle = Math.max(1, Math.floor(risk / (pxSingle * 100)));
    const singlePayoff = prices.map(p => {
      const remT = Math.max(1 / 365, (dteSingle - days) / 365);
      const val = bsPrice(optType, p, kSingle, remT, r, iv);
      return Number(((val - pxSingle) * 100 * qtySingle).toFixed(1));
    });
    const sgStat = integratePayoff(singlePayoff);

    // Vehicle 3: Debit Vertical Spread (Taxable only)
    const kLong = roundK(spot);
    const kShort = roundK(spot * (dir === 'BEARISH' ? 0.94 : 1.06));
    const pxDeb = Math.max(0.10, bsPrice(optType, spot, kLong, T, r, iv) - bsPrice(optType, spot, kShort, T, r, iv));
    const gDebL = bsGreeks(optType, spot, kLong, T, r, iv);
    const gDebS = bsGreeks(optType, spot, kShort, T, r, iv);
    const qtyDeb = Math.max(1, Math.floor(risk / (pxDeb * 100)));
    const debPayoff = prices.map(p => {
      const intr = optType === 'call'
        ? Math.max(0, p - kLong) - Math.max(0, p - kShort)
        : Math.max(0, kLong - p) - Math.max(0, kShort - p);
      return Number(((intr - pxDeb) * 100 * qtyDeb).toFixed(1));
    });
    const debStat = integratePayoff(debPayoff);

    // Vehicle 4: Covered Call (if owns 100sh, TFSA OK) OR Wide Credit Spread (Taxable)
    let v4, v4Payoff;
    if (owns) {
      const kCC = roundK(spot * 1.05);
      const pxCC = Math.max(0.10, bsPrice('call', spot, kCC, T, r, iv));
      const gCC = bsGreeks('call', spot, kCC, T, r, iv);
      v4Payoff = prices.map(p => Number((((p - spot) + pxCC - Math.max(0, p - kCC)) * 100).toFixed(1)));
      const ccStat = integratePayoff(v4Payoff);
      v4 = {
        vehicle: 'Covered Call', tfsa_legal: true, recommended: dir === 'NEUTRAL',
        description: `Own 100sh + Sell ${days}d $${kCC}C @ $${pxCC.toFixed(2)} cr`,
        capital_at_risk_usd: Math.round(Math.max(100, (spot - pxCC) * 100)), friction_pct_of_reward: 3.2,
        ev_view_net_usd: ccStat.ev, pop_view: ccStat.pop,
        delta_dollars: Math.round((1 - gCC.delta) * 100 * spot),
        theta_per_day_usd: Number((-gCC.thetaDay * 100).toFixed(2)),
        walk_away_steps: [`Step 1: Post SELL LIMIT $${kCC}C @ $${pxCC.toFixed(2)}`, 'Step 2: Never sell below mid - 35% half-spread'],
      };
    } else {
      const kSpS = roundK(spot * (dir === 'BEARISH' ? 1.05 : 0.95));
      const kSpL = roundK(spot * (dir === 'BEARISH' ? 1.10 : 0.90));
      const spType = dir === 'BEARISH' ? 'call' : 'put';
      const dteSp = Math.max(days, 60);
      const cr = Math.max(0.15, bsPrice(spType, spot, kSpS, dteSp / 365, r, iv) - bsPrice(spType, spot, kSpL, dteSp / 365, r, iv));
      const gSpS = bsGreeks(spType, spot, kSpS, dteSp / 365, r, iv);
      const gSpL = bsGreeks(spType, spot, kSpL, dteSp / 365, r, iv);
      const width = Math.max(1, Math.abs(kSpS - kSpL));
      const maxL = Math.max(50, (width - cr) * 100);
      v4Payoff = prices.map(p => {
        const remT = Math.max(1 / 365, (dteSp - days) / 365);
        const val = days >= dteSp
          ? (spType === 'put' ? Math.max(0, kSpS - p) - Math.max(0, kSpL - p) : Math.max(0, p - kSpS) - Math.max(0, p - kSpL))
          : (bsPrice(spType, p, kSpS, remT, r, iv) - bsPrice(spType, p, kSpL, remT, r, iv));
        return Number(((cr - val) * 100).toFixed(1));
      });
      const spStat = integratePayoff(v4Payoff);
      v4 = {
        vehicle: 'Wide Credit Spread', tfsa_legal: false, recommended: acct === 'taxable' && dir === 'NEUTRAL',
        description: `~${dteSp}d ${spType === 'put' ? 'Bull Put' : 'Bear Call'} ${kSpS}/${kSpL} @ $${cr.toFixed(2)} cr`,
        capital_at_risk_usd: Math.round(maxL), friction_pct_of_reward: 9.8,
        ev_view_net_usd: spStat.ev, pop_view: spStat.pop,
        delta_dollars: Math.round((gSpL.delta - gSpS.delta) * 100 * spot),
        theta_per_day_usd: Number(((gSpL.thetaDay - gSpS.thetaDay) * 100).toFixed(2)),
        walk_away_steps: [`Step 1: Post CREDIT LIMIT @ $${cr.toFixed(2)}`, 'HARD ABORT if fill requires k > 0.35'],
        caution: acct === 'tfsa' ? 'Blocked in Canadian TFSA (spreads require Taxable / IBKR).' : '',
      };
    }

    const vehicles = [
      {
        vehicle: 'Shares', tfsa_legal: dir !== 'BEARISH', recommended: acct === 'tfsa' && dir !== 'BEARISH' && !owns,
        description: `${dir === 'BEARISH' ? 'Short' : 'Buy'} ${shQty} sh @ $${spot.toFixed(2)} (stop $${stopPx.toFixed(2)})`,
        capital_at_risk_usd: Math.round(shQty * spot * stopFrac), friction_pct_of_reward: 0.5,
        ev_view_net_usd: shStat.ev, pop_view: shStat.pop,
        delta_dollars: Math.round(shQty * spot * shSign), theta_per_day_usd: 0,
        walk_away_steps: [`Step 1: Post ${dir === 'BEARISH' ? 'SELL' : 'BUY'} LIMIT @ $${spot.toFixed(2)} ($0 Wealthsimple comm)`, `Step 2: Set stop alert @ $${stopPx.toFixed(2)}`],
        caution: dir === 'BEARISH' && acct === 'tfsa' ? 'Shorting shares is blocked in TFSA.' : '',
      },
      {
        vehicle: 'Single Option', tfsa_legal: true, recommended: acct === 'tfsa' && dir === 'BEARISH',
        description: `Buy ${qtySingle}x ${dteSingle}d $${kSingle}${optType[0].toUpperCase()} @ $${pxSingle.toFixed(2)} BS mid`,
        capital_at_risk_usd: Math.round(pxSingle * 100 * qtySingle), friction_pct_of_reward: 3.4,
        ev_view_net_usd: sgStat.ev, pop_view: sgStat.pop,
        delta_dollars: Math.round(gSingle.delta * 100 * qtySingle * spot), theta_per_day_usd: Number((gSingle.thetaDay * 100 * qtySingle).toFixed(2)),
        walk_away_steps: [`Step 1: Post BUY LIMIT @ $${pxSingle.toFixed(2)}`, `HARD ABORT above $${(pxSingle * 1.03).toFixed(2)}`],
        caution: dir === 'NEUTRAL' ? 'Single options lose to time decay on a flat/neutral view.' : '',
      },
      {
        vehicle: 'Debit Vertical', tfsa_legal: false, recommended: acct === 'taxable' && dir !== 'NEUTRAL',
        description: `${days}d ${kLong}/${kShort} ${optType === 'call' ? 'Call' : 'Put'} Debit @ $${pxDeb.toFixed(2)}`,
        capital_at_risk_usd: Math.round(pxDeb * 100 * qtyDeb), friction_pct_of_reward: 5.1,
        ev_view_net_usd: debStat.ev, pop_view: debStat.pop,
        delta_dollars: Math.round((gDebL.delta - gDebS.delta) * 100 * qtyDeb * spot),
        theta_per_day_usd: Number(((gDebL.thetaDay - gDebS.thetaDay) * 100 * qtyDeb).toFixed(2)),
        walk_away_steps: [`Step 1: Post DEBIT LIMIT @ $${pxDeb.toFixed(2)}`],
        caution: acct === 'tfsa' ? 'Spreads are Taxable-only under CRA TFSA rules.' : (dir === 'NEUTRAL' ? 'Debit verticals require a directional move to clear debit.' : ''),
      },
      v4,
    ];
    const rec = vehicles.find(v => v.recommended) || vehicles[0];
    return {
      ticker: tk, spot: Number(spot.toFixed(2)), iv_pct: Number(ivPct.toFixed(1)),
      rnd_source: 'bs_client_live',
      verdict: `LIVE BROWSER CALC: ${rec.vehicle} — ${rec.description} (${acct.toUpperCase()} rules enforced).`,
      vehicles,
      curve: {
        prices, pdf_norm: pdfNorm, share_pnl: shPayoff,
        vehicle_payoffs: [shPayoff, singlePayoff, debPayoff, v4Payoff],
        target_price: targetPx,
      },
    };
  }

  // ── Live Client-Side Cross-Asset Book Risk (/decide/api/book-risk) ───────
  function computeBookRiskClient(holdings, evalData, fallbackBook) {
    const entries = Object.entries(holdings || {}).filter(([, v]) => Number(v) > 0);
    if (!entries.length) return fallbackBook;

    const dated = (evalData && evalData.dated_closes) || {};
    const retsFallback = (evalData && evalData.returns_260d) || {};
    const q05 = arr => {
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.max(0, Math.floor(0.05 * s.length))];
    };
    const std = arr => {
      if (arr.length < 2) return 0;
      const m = arr.reduce((a, x) => a + x, 0) / arr.length;
      return Math.sqrt(arr.reduce((a, x) => a + (x - m) * (x - m), 0) / (arr.length - 1));
    };

    // Prefer exact date-aligned closes (handles trading-day equities + 7d crypto cleanly)
    const availDated = entries.filter(([k]) => dated[k] && Array.isArray(dated[k].d) && dated[k].d.length >= 40);
    let commonLen = 0, asofDate = (window.__DEMO_META && window.__DEMO_META.snapshotDate) || 'snapshot';
    const avail = availDated.length ? availDated : entries.filter(([k]) => Array.isArray(retsFallback[k]) && retsFallback[k].length >= 40);
    if (!avail.length) {
      return { available: false, reason: 'Enter symbols from the demo universe (e.g. SPY=5000, QQQ=3000, NVDA=2000, BTC=2000).' };
    }

    const alignedRets = {};
    if (availDated.length === avail.length) {
      const maps = avail.map(([tk]) => {
        const mp = new Map();
        const ds = dated[tk].d, cs = dated[tk].c;
        for (let i = 0; i < ds.length; i++) mp.set(ds[i], Number(cs[i]));
        return mp;
      });
      let commonDates = dated[avail[0][0]].d.filter(d => maps.every(mp => mp.has(d)));
      if (commonDates.length < 30) {
        return { available: false, reason: 'Too few overlapping trading dates across those symbols.' };
      }
      asofDate = commonDates[commonDates.length - 1];
      commonLen = commonDates.length - 1;
      avail.forEach(([tk], idx) => {
        const mp = maps[idx];
        const rs = [];
        for (let i = 1; i < commonDates.length; i++) {
          const p0 = mp.get(commonDates[i - 1]), p1 = mp.get(commonDates[i]);
          rs.push(p0 > 0 ? (p1 / p0) - 1 : 0);
        }
        alignedRets[tk] = rs;
      });
    } else {
      commonLen = Math.min(...avail.map(([k]) => retsFallback[k].length));
      for (const [tk] of avail) {
        const rs = retsFallback[tk];
        alignedRets[tk] = rs.slice(rs.length - commonLen);
      }
    }

    // Current-regime vol scaling per asset (clamped) to match GARCH conditional scaling
    const volScale = {};
    for (const [tk] of avail) {
      const rs = alignedRets[tk];
      const fullS = std(rs);
      const recS = std(rs.slice(-20));
      volScale[tk] = (fullS > 1e-6 && recS > 1e-6) ? Math.max(0.75, Math.min(2.2, recS / fullS)) : 1.0;
    }

    const total = avail.reduce((a, [, v]) => a + Number(v), 0);
    const ownUsd = {};
    const port5d = [];
    const perAsset5d = Object.fromEntries(avail.map(([tk]) => [tk, []]));
    for (let i = 4; i < commonLen; i++) {
      let pnl = 0;
      for (const [tk, amt] of avail) {
        const rs = alignedRets[tk];
        const sc = volScale[tk];
        let logSum = 0;
        for (let j = i - 4; j <= i; j++) logSum += Math.log(Math.max(0.05, 1 + rs[j]));
        const wRet = Math.exp(logSum * sc) - 1;
        const aPnl = Number(amt) * wRet;
        perAsset5d[tk].push(aPnl);
        pnl += aPnl;
      }
      port5d.push(pnl);
    }
    for (const [tk] of avail) {
      ownUsd[tk] = Math.round(Math.max(1, -q05(perAsset5d[tk])));
    }
    const joint = Math.round(Math.max(1, -q05(port5d)));
    const sumOwn = Object.values(ownUsd).reduce((a, v) => a + v, 0);
    // Top 25% absolute-move weeks as stressed sample
    const stressed = port5d.slice().sort((a, b) => Math.abs(b) - Math.abs(a)).slice(0, Math.max(12, Math.floor(port5d.length * 0.25)));
    const stressVal = Math.round(Math.max(joint, -q05(stressed)));
    const divPct = sumOwn > 0 ? Math.round((1 - joint / sumOwn) * 100) : 0;
    return {
      available: true,
      asof: asofDate,
      common_sessions: commonLen,
      total_usd: Math.round(total),
      holdings: Object.fromEntries(avail.map(([k, v]) => [k, Math.round(Number(v))])),
      own_bad_week_usd: ownUsd,
      joint_bad_week_usd: joint,
      joint_bad_week_pct: joint / total,
      sum_of_own_usd: sumOwn,
      stress_bad_week_usd: stressVal,
      stress_bad_week_pct: stressVal / total,
      text: `1 week in 20 across ${commonLen} date-aligned sessions, these holdings together lose about $${joint.toLocaleString()} (${((joint / total) * 100).toFixed(1)}%) or more. Adding up each one's own bad week gives $${sumOwn.toLocaleString()} (${Math.max(0, divPct)}% diversification offset).`,
      stress_text: `In top-quartile volatility weeks, correlations tighten and the joint 1-in-20 loss widens to about $${stressVal.toLocaleString()} (${((stressVal / total) * 100).toFixed(1)}%) [DESCRIPTIVE].`,
    };
  }

  // ── Live Decide Evaluate Adaptation (/decide/api/evaluate) ───────────────
  function buildScenarioMatrixClient(sym, spot, rv20, dir, hDays, riskUsd, stopFrac, acct, isCrypto) {
    const sign = dir === 'bear' ? -1 : 1;
    const annDenom = isCrypto ? 365 : 252;
    const sdH = Math.max(0.015, rv20 * Math.sqrt(Math.max(1, hDays) / annDenom));
    const colSpecs = [
      { label: 'Wrong -2σ', z: -2 },
      { label: 'Wrong -1σ', z: -1 },
      { label: 'Flat', z: 0 },
      { label: 'Right +1σ', z: 1 },
      { label: 'Right +2σ', z: 2 },
    ];
    const columns = colSpecs.map(c => {
      const moveFrac = Math.exp(sign * c.z * sdH) - 1;
      return { label: c.label, price: Number((spot * (1 + moveFrac)).toFixed(2)), move_frac: Number(moveFrac.toFixed(4)) };
    });
    const d1 = 1, dMid = Math.max(2, Math.round(hDays / 2)), dEnd = Math.max(dMid + 1, Math.round(hDays));
    const checkpoints = [
      { label: `Day ${d1}`, frac: d1 / Math.max(1, dEnd) },
      { label: `Day ${dMid}`, frac: dMid / Math.max(1, dEnd) },
      { label: `Day ${dEnd}`, frac: 1.0 },
    ];

    const qty = Number((riskUsd / Math.max(0.01, spot * stopFrac)).toFixed(2));
    const capShares = Number((qty * spot).toFixed(2));
    const shareCost = Number((capShares * 0.0006).toFixed(2));
    const shareGrid = checkpoints.map(ck => columns.map(col => {
      const effMove = col.move_frac * Math.sqrt(ck.frac);
      return Number((sign * qty * spot * effMove - shareCost).toFixed(2));
    }));

    const vehicles = [];
    if (isCrypto) {
      const lev = 2.0;
      const notional = Math.min(10000 * lev, riskUsd / Math.max(0.01, stopFrac));
      const feeCost = Number((notional * 0.0007).toFixed(2));
      const perpGrid = checkpoints.map(ck => columns.map(col => {
        const effMove = col.move_frac * Math.sqrt(ck.frac);
        return Number((sign * notional * effMove - feeCost).toFixed(2));
      }));
      vehicles.push({
        id: 'perp_safe', vehicle_kind: 'perp',
        name: `${dir === 'bear' ? 'Short' : 'Long'} ${sym} Perp (${lev}x isolated)`,
        available: true, tfsa_blocked: false, tfsa_note: '',
        capital_required_usd: Number((notional / lev).toFixed(2)),
        max_loss_usd: Number((riskUsd + feeCost).toFixed(2)),
        cost_usd: feeCost,
        cost_drag_pct: Number(((feeCost / Math.max(1, Math.abs(perpGrid[2][3]))) * 100).toFixed(2)),
        breakeven_px: Number((spot * (1 + sign * 0.0007)).toFixed(2)),
        breakeven_move_frac: Number((sign * 0.0007).toFixed(4)),
        right_1sd_usd: perpGrid[2][3], wrong_1sd_usd: perpGrid[2][1], chop_loss_usd: perpGrid[2][2],
        grid: perpGrid,
      });
    } else {
      const shBlocked = acct === 'tfsa' && dir === 'bear';
      vehicles.push({
        id: 'shares', vehicle_kind: 'shares',
        name: `${dir === 'bear' ? 'Short' : 'Long'} shares (${qty.toFixed(1)} sh)`,
        available: !shBlocked, tfsa_blocked: shBlocked,
        tfsa_note: shBlocked ? 'Shorting shares is not permitted in a Canadian TFSA.' : '',
        capital_required_usd: capShares,
        max_loss_usd: Number((riskUsd + shareCost).toFixed(2)),
        cost_usd: shareCost,
        cost_drag_pct: Number(((shareCost / Math.max(1, Math.abs(shareGrid[2][3]))) * 100).toFixed(2)),
        breakeven_px: Number((spot * (1 + sign * 0.0006)).toFixed(2)),
        breakeven_move_frac: Number((sign * 0.0006).toFixed(4)),
        right_1sd_usd: shareGrid[2][3], wrong_1sd_usd: shareGrid[2][1], chop_loss_usd: shareGrid[2][2],
        grid: shareGrid,
      });
      // Add ~84 DTE single option (always TFSA legal, primary vehicle for bearish TFSA views)
      const optType = dir === 'bear' ? 'put' : 'call';
      const stepK = spot >= 200 ? 5 : (spot >= 50 ? 1 : 0.5);
      const strike = Math.max(stepK, Math.round(spot / stepK) * stepK);
      const dteOpt = Math.max(Math.round(hDays) + 30, 84);
      const r = 0.043;
      const optPx = Math.max(0.25, bsPrice(optType, spot, strike, dteOpt / 365, r, rv20));
      const optCost = Number((optPx * 100).toFixed(2));
      const optSpread = Number((optCost * 0.025).toFixed(2));
      const optGrid = checkpoints.map(ck => columns.map(col => {
        const sNew = spot * (1 + col.move_frac * Math.sqrt(ck.frac));
        const remT = Math.max(1 / 365, (dteOpt - Math.round(hDays * ck.frac)) / 365);
        const vNew = bsPrice(optType, sNew, strike, remT, r, rv20) * 100;
        return Number((vNew - optCost - optSpread).toFixed(2));
      }));
      vehicles.push({
        id: 'long_option_90d', vehicle_kind: 'long_option',
        name: `Long ${strike} ${optType} (~${dteOpt} DTE, 1x BS)`,
        available: true, tfsa_blocked: false, tfsa_note: '',
        capital_required_usd: optCost,
        max_loss_usd: optCost,
        cost_usd: optSpread,
        cost_drag_pct: Number(((optSpread / Math.max(1, Math.abs(optGrid[2][3]))) * 100).toFixed(2)),
        breakeven_px: Number((optType === 'call' ? strike + optPx : strike - optPx).toFixed(2)),
        breakeven_move_frac: Number(((optType === 'call' ? (strike + optPx) / spot - 1 : (strike - optPx) / spot - 1)).toFixed(4)),
        right_1sd_usd: optGrid[2][3], wrong_1sd_usd: optGrid[2][1], chop_loss_usd: optGrid[2][2],
        grid: optGrid,
      });
    }

    const selId = isCrypto ? 'perp_safe' : ((acct === 'tfsa' && dir === 'bear') ? 'long_option_90d' : 'shares');
    return {
      scenarios: {
        symbol: sym, asset_class: isCrypto ? 'crypto' : 'equity', direction: dir,
        horizon_days: hDays, spot_px: spot, sigma_annual: rv20,
        columns, checkpoints, recommended_id: selId, vehicles,
      },
      selectedId: selId,
      qty,
    };
  }

  function evaluateClient(body, evalData, optData, cryptoData) {
    const sym = String(body.symbol || 'SPY').trim().toUpperCase() || 'SPY';
    const dir = String(body.direction || 'bull').toLowerCase();
    const hDays = Math.max(1, Math.min(365, Number(body.horizon_days || 14)));
    const riskUsd = Math.max(25, Number(body.risk_usd || 150));
    const stopFrac = Math.max(0.005, Math.min(0.50, Number(body.stop_pct || 0.05)));
    const acct = String(body.account_type || 'tfsa').toLowerCase();
    const vehId = body.vehicle_id || null;

    const pre = evalData && evalData.evaluations && evalData.evaluations[sym];
    const matchesSeed = Boolean(pre) && dir === 'bull' && Math.abs(hDays - 14) < 0.5
      && Math.abs(riskUsd - 150) < 1 && Math.abs(stopFrac - 0.05) < 0.002 && acct === 'tfsa' && !body.target_pct;
    if (matchesSeed) {
      const res = JSON.parse(JSON.stringify(pre));
      if (vehId) res.selected_vehicle_id = vehId;
      return res;
    }

    const crCoin = cryptoData && cryptoData.coins && cryptoData.coins[sym];
    const scrRow = (optData && optData.discover && optData.discover.screener_rows || []).find(r => r.ticker === sym);
    const isCrypto = Boolean(crCoin) || String(body.asset_class || '').toLowerCase() === 'crypto';
    const spot = Number((pre && pre.spot_px) || (crCoin && crCoin.mark_px) || (scrRow && scrRow.spot) || (evalData && evalData.spots && evalData.spots[sym]) || 100);
    const rv20 = Number((pre && pre.rv20) || (crCoin && crCoin.rv20) || (scrRow && scrRow.rv20_pct != null ? scrRow.rv20_pct / 100 : 0.28));
    const stopPx = Number((spot * (dir === 'bear' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
    const tgtFrac = body.target_pct ? Math.abs(Number(body.target_pct)) : stopFrac * 2;
    const tgtPx = Number((spot * (dir === 'bear' ? 1 - tgtFrac : 1 + tgtFrac)).toFixed(2));
    const sdH = Math.max(0.015, rv20 * Math.sqrt(hDays / (isCrypto ? 365 : 252)));
    const pStop = Math.min(0.98, Math.max(0.01, 2 * normCdf(-Math.abs(Math.log(stopPx / spot)) / sdH)));
    const exitDate = new Date(Date.now() + hDays * 86400000).toISOString().slice(0, 10);

    const built = buildScenarioMatrixClient(sym, spot, rv20, dir, hDays, riskUsd, stopFrac, acct, isCrypto);
    const selId = vehId && built.scenarios.vehicles.some(v => v.id === vehId) ? vehId : built.selectedId;
    const selVeh = built.scenarios.vehicles.find(v => v.id === selId) || built.scenarios.vehicles[0];
    const effMaxLoss = Number(selVeh.max_loss_usd || riskUsd);
    const heatBreach = effMaxLoss > 1500;
    const ticketText =
      `=== PAPER ONLY — interactive demo ticket (${acct.toUpperCase()}) ===\n` +
      `Vehicle:    ${selVeh.name}\n` +
      `Entry Ref:  $${spot.toFixed(2)} · Stop: $${stopPx.toFixed(2)} (${(stopFrac * 100).toFixed(1)}%)\n` +
      `Target:     $${tgtPx.toFixed(2)} · Horizon: ${hDays}d · Max Loss: $${effMaxLoss.toFixed(0)}`;

    // Reuse pre-computed analogues/tape/market_odds when evaluating a flagship symbol with custom params
    const histOdds = (pre && pre.history_odds && pre.history_odds.available)
      ? (() => {
          const ho = JSON.parse(JSON.stringify(pre.history_odds));
          ho.sessions = Math.max(1, Math.round(hDays * (isCrypto ? 1 : 5 / 7)));
          ho.trade = Object.assign({}, ho.trade || {}, {
            direction: dir === 'bear' ? 'short' : 'long',
            stop_px: stopPx, stop_dist: stopFrac, target_px: tgtPx,
            p_stop_touched: Number(pStop.toFixed(3)),
          });
          if (ho.sizing) ho.sizing.max_position_usd = Math.round(riskUsd / stopFrac);
          return ho;
        })()
      : { available: false, reason: 'Select SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, or XLE for full GARCH fan cones.' };

    return {
      symbol: sym,
      asset_class: isCrypto ? 'crypto' : 'equity',
      direction: dir,
      horizon_days: hDays,
      spot_px: spot,
      rv20: rv20,
      account_type: acct,
      broker: isCrypto ? 'hyperliquid' : 'wealthsimple_usd',
      commission_per_contract: 0,
      deep_link: isCrypto ? './crypto.html' : './desk.html',
      quote_source: pre ? pre.quote_source : 'theoretical_bs',
      quote_as_of: (pre && pre.quote_as_of) || (window.__DEMO_META && window.__DEMO_META.snapshotDate) || 'snapshot',
      selected_vehicle_id: selId,
      market_win_prob_ref: 0.50,
      market_win_prob_note: 'Theoretical 50% zero-drift baseline',
      gate: {
        verdict: heatBreach ? 'PASS' : 'PAPER_ONLY',
        pass_count: heatBreach ? 2 : 3,
        odds_brakes: pStop >= 0.40 ? [{
          code: 'STOP_IN_NOISE', level: pStop >= 0.60 ? 'red' : 'amber', metric: Number(pStop.toFixed(3)), threshold: 0.40,
          headline: `Stop sits inside weekly noise (${Math.round(pStop * 100)}% touch chance >= 40%)`,
          detail: `Modeled swings suggest a ${Math.round(pStop * 100)}% chance of hitting your stop over ${hDays}d. Widen stop and reduce size.`,
        }] : [],
        headline: heatBreach
          ? `Pass — ${selVeh.name} max loss ($${effMaxLoss.toFixed(0)}) breaches the 10% demo heat cap ($1,500).`
          : `Paper only — dynamically computed for ${sym} ${dir.toUpperCase()} (${hDays}d, ${acct.toUpperCase()}); no tested edge.`,
        checks: [
          { id: 'cost_wall', label: 'Cost Wall', status: selVeh.cost_drag_pct <= 10 ? 'green' : 'amber', headline: `Cost drag ${selVeh.cost_drag_pct.toFixed(1)}% of 1σ move`, detail: `RV20 ${(rv20 * 100).toFixed(0)}% · 1σ over ${hDays}d ≈ ±${(sdH * 100).toFixed(1)}%.` },
          { id: 'timing', label: 'Timing & Liquidity', status: 'amber', headline: 'Archived snapshot demo', detail: pre ? 'Dynamically repriced from archived snapshot parameters.' : 'Using archived screener volatility and BS repricing.' },
          { id: 'catalyst', label: 'Catalyst & Regime', status: 'green', headline: 'No imminent earnings landmine in snapshot', detail: scrRow ? `Sector ${scrRow.sector_etf} (${scrRow.sector_posture}) · 12-1m ${scrRow.mom_12_1_pct ?? '—'}%.` : 'Archived snapshot data.' },
          { id: 'risk_cap', label: 'Max Loss & Account', status: heatBreach ? 'red' : 'green', headline: heatBreach ? `Heat cap breached ($${effMaxLoss.toFixed(0)} > $1,500)` : `Bounded loss ($${effMaxLoss.toFixed(0)} = ${((effMaxLoss / 15000) * 100).toFixed(1)}% of $15k demo)`, detail: `Stop at $${stopPx.toFixed(2)} (${(stopFrac * 100).toFixed(1)}%).` },
          { id: 'edge', label: 'Tested Edge', status: 'red', headline: 'No tested edge for this exact idea', detail: 'Unproven symbol/direction stays PAPER ONLY by research-ledger rule.' },
        ],
        walk_away_plan: {
          symbol: sym, direction: dir, vehicle: selVeh.name,
          entry_ref_px: spot,
          walk_away_limit_px: Number((spot * (dir === 'bear' ? 0.998 : 1.002)).toFixed(2)),
          invalidation_stop_px: stopPx,
          target_px: tgtPx,
          exit_date: exitDate,
          max_loss_usd: effMaxLoss,
          rule: `Cancel if entry moves >25 bps away; exit at stop $${stopPx.toFixed(2)} or by ${exitDate}.`,
        },
        walk_away_ladder: {
          available: true, calibrated_k: 0.35, quote_source: 'bs_client_live',
          step1_label: `Step 1 (0-3m): Post ${dir === 'bear' ? 'SELL' : 'BUY'} LIMIT @ $${spot.toFixed(2)}`,
          step2_label: 'Step 2 (3-6m): Step at most 8 bps if unfilled',
          abort_label: 'HARD ABORT: Walk away past 25 bps',
        },
        order_ticket: {
          mode: 'PAPER',
          venue: isCrypto ? 'Hyperliquid (paper)' : 'Wealthsimple USD (paper)',
          gtc_tp50_limit_px: Number((spot + 0.5 * (tgtPx - spot)).toFixed(2)),
          stop_limit_trigger_px: stopPx,
          stop_limit_px: Number((stopPx * (dir === 'bear' ? 1.005 : 0.995)).toFixed(2)),
          walk_away_limit_px: Number((spot * (dir === 'bear' ? 0.998 : 1.002)).toFixed(2)),
          plain_text: ticketText,
        },
      },
      o1_fill_progress: computeDemoO1Verdict(),
      steelman_redteam: {
        for_side: [
          { text: scrRow ? `${dir.toUpperCase()} view on ${sym}: 12-1m momentum ${scrRow.mom_12_1_pct ?? 'n/a'}% · vs 200d SMA ${scrRow.dist_sma200_pct ?? 'n/a'}%.` : `Archived spot $${spot.toFixed(2)} with ${(rv20 * 100).toFixed(0)}% realized vol.`, source: 'screener', tag: 'trend' },
        ],
        against_side: [
          { text: 'No pre-registered out-of-sample test backs this discretionary setup; stays paper only.', source: 'research_ledger', tag: 'evidence' },
          { text: `A ${(stopFrac * 100).toFixed(1)}% stop faces ~${Math.round(pStop * 100)}% touch probability over ${hDays}d at ${(rv20 * 100).toFixed(0)}% vol.`, source: 'vol_model', tag: 'noise' },
        ],
      },
      scenarios: built.scenarios,
      analogues: (pre && pre.analogues) || { available: false, reason: 'Full analogue history is pre-computed for flagship tickers (SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, XLE, XLP, LLY).' },
      history_odds: histOdds,
      market_odds: (pre && pre.market_odds) || { available: false, unavailable_reason: 'Archived SVI smile fits are loaded for flagship symbols (SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, XLE).' },
      labels: (pre && pre.labels) || [],
    };
  }

  // ── Live Crypto Odds Adjustment (/crypto/api/odds) ───────────────────────
  function cryptoOddsClient(body, cryptoData) {
    const coin = String(body.coin || 'BTC').toUpperCase();
    const days = String(body.days || 7);
    const byDay = cryptoData && cryptoData.odds && cryptoData.odds[coin];
    const base = byDay && (byDay[days] || byDay['7'] || Object.values(byDay)[0]);
    if (!base) return { error: `Cached GARCH odds available for BTC, ETH, and SOL.` };
    const res = JSON.parse(JSON.stringify(base));
    const side = body.side ? String(body.side).toLowerCase() : null;
    if (side === 'long' || side === 'short') {
      const px = Number(res.price);
      const lev = Math.max(1, Math.min(20, Number(body.leverage || 2)));
      const stopPx = body.stop_px ? Number(body.stop_px) : Number((px * (side === 'long' ? 0.94 : 1.06)).toFixed(2));
      const tgtPx = body.target_px ? Number(body.target_px) : null;
      const stopDist = Math.abs(px - stopPx) / px;
      const mmr = 0.0125;
      const liqDist = lev > 1 ? Math.max(0.005, (1 / lev) - mmr) : null;
      const liqPx = liqDist != null ? Number((px * (side === 'long' ? 1 - liqDist : 1 + liqDist)).toFixed(2)) : null;
      const volH = Math.max(0.005, Number((res.regime && res.regime.vol_daily) || 0.03) * Math.sqrt(Number(res.horizon_days || 7)));
      const aLog = Math.max(1e-5, Math.abs(Math.log(Math.max(1e-6, stopPx) / px)));
      const liqLog = liqPx != null ? Math.max(1e-5, Math.abs(Math.log(Math.max(1e-6, liqPx) / px))) : null;
      const effLossLog = (liqLog != null && liqLog < aLog) ? liqLog : aLog;
      const pStop = Math.min(0.995, Math.max(0.001, 2 * normCdf(-aLog / volH)));
      const pLiq = liqLog != null ? Math.min(0.995, Math.max(0.001, 2 * normCdf(-liqLog / volH))) : 0;
      const tgtDist = tgtPx ? Math.abs(tgtPx - px) / px : null;
      const bLog = tgtPx ? Math.max(1e-5, Math.abs(Math.log(Math.max(1e-6, tgtPx) / px))) : null;
      const fairWin = tgtDist ? stopDist / (stopDist + tgtDist) : null;
      const pTgtTouch = bLog != null ? Math.min(0.995, Math.max(0.001, 2 * normCdf(-bLog / volH))) : null;
      const tb = bLog != null ? twoBarrierProbs(effLossLog, bLog, volH) : null;
      const pWin = tb ? tb.pWin : null;
      const pLoss = tb ? tb.pLoss : null;
      const pNeither = tb ? tb.pStay : null;
      const costMargin = (0.0007 + 0.0003 * Number(res.horizon_days || 7)) * lev;
      res.trade = {
        side, leverage: lev, stop_px: stopPx, target_px: tgtPx, liq_px: liqPx,
        stop_dist: stopDist, p_stop_touched: pStop, p_target_touched: pTgtTouch, p_liq: pLiq,
        liq_before_stop: liqDist != null && liqDist <= stopDist,
        p_win_first: pWin, p_loss_first: pLoss,
        p_neither: pNeither,
        fair_win_rate: fairWin, cost_on_margin: costMargin,
        ev_on_margin: -costMargin, worst_5pct_on_margin: -Math.min(1, stopDist * lev + costMargin),
      };
    }
    return res;
  }

  // ── Session-Sandboxed O1 Fill Experiment Tracker ────────────────────────
  function computeDemoO1Verdict() {
    const rows = getSess('demo-o1-fills', []);
    const att = rows.length;
    const filledRows = rows.filter(r => r.filled);
    const ks = filledRows.map(r => Number(r.k)).filter(x => isFinite(x)).sort((a, b) => a - b);
    const n = ks.length;
    const meanK = n ? Number((ks.reduce((a, x) => a + x, 0) / n).toFixed(4)) : null;
    const medK = n ? Number((n % 2 ? ks[Math.floor(n / 2)] : 0.5 * (ks[n / 2 - 1] + ks[n / 2])).toFixed(4)) : null;
    const rate = att ? Number((n / att).toFixed(4)) : null;
    const v = {
      attempts: att, filled: n, needed: 20, target_k: 0.35, fill_rate: rate,
      mean_k: meanK, median_k: medK, verdict: n < 20 ? 'COLLECTING' : ((meanK != null && meanK <= 0.35) ? 'PASS' : 'FAIL'),
    };
    const medS = medK == null ? '—' : medK.toFixed(2);
    const meanS = meanK == null ? '—' : meanK.toFixed(2);
    const rateS = rate == null ? '' : ` · fill rate ${Math.round(rate * 100)}%`;
    v.progress_line = `TEST O1 FILLS ${n}/20 (${att} att) · med k ${medS} / mean k ${meanS} (target ≤ 0.35)${rateS} · ${v.verdict}`;
    return v;
  }

  function recordDemoFill(body) {
    const bid = Number(body.bid || 1), ask = Number(body.ask || 1.1), mid = (bid + ask) / 2, half = Math.max(0.005, (ask - bid) / 2);
    const filled = body.filled !== false;
    const eff = (filled && body.fill_price != null) ? Number(body.fill_price) : Number(body.limit_posted || mid);
    const k = Number((body.side === 'SELL' ? (mid - eff) / half : (eff - mid) / half).toFixed(4));
    const rows = getSess('demo-o1-fills', []);
    const fid = 100 + rows.length + 1;
    rows.push({ fill_id: fid, ticker: body.ticker || 'SPY', structure: body.structure || 'O1 Bull Put', filled, k, bucket: liveH4Banner().et_bucket });
    setSess('demo-o1-fills', rows);
    const v = computeDemoO1Verdict();
    return { ok: true, fill_id: fid, realized_k: k, within_o1_budget: k <= 0.35, o1_verdict: v, o1_progress_line: v.progress_line };
  }

  // ── Live H4 OPRA Timing & Execution Coach ────────────────────────────────
  function liveH4Banner() {
    let wd = 3, mins = 12 * 60, etTime = '12:00 ET';
    try {
      const now = new Date();
      const parts = new Intl.DateTimeFormat('en-US', {
        timeZone: 'America/New_York', weekday: 'short', hour: '2-digit', minute: '2-digit', hour12: false,
      }).formatToParts(now);
      const map = Object.fromEntries(parts.map(p => [p.type, p.value]));
      const h = Number(map.hour === '24' ? 0 : map.hour);
      const m = Number(map.minute || 0);
      mins = h * 60 + m;
      wd = { Mon: 0, Tue: 1, Wed: 2, Thu: 3, Fri: 4, Sat: 5, Sun: 6 }[map.weekday] ?? 2;
      etTime = `${String(h).padStart(2, '0')}:${String(m).padStart(2, '0')} ET`;
    } catch {}
    if (wd >= 5 || mins < 9 * 60 + 30 || mins >= 16 * 60) {
      return {
        window: 'AFTER_HOURS', flag: 'EXEC_AFTER_HOURS_INDICATIVE', severity: 'info', should_warn: true,
        et_time: etTime, et_bucket: 'After-Hours',
        headline: `Market Closed (${etTime}) — Indicative Quotes Only`,
        detail: 'Queue limit orders for 11:30–13:30 ET (12:00 optimal) or 15:15–15:50 ET (15:45 optimal) per H4 OPRA study.',
        spread_hint: 'Indicative only; live OPRA spreads open wide at 09:30 ET.',
        next_optimal_window: 'Next session 11:30–13:30 ET (12:00 optimal)',
      };
    }
    if (mins < 10 * 60 + 15) {
      return {
        window: 'OPEN_WIDE', flag: 'EXEC_OPEN_SPREAD_WIDE', severity: 'danger', should_warn: true,
        et_time: etTime, et_bucket: '09:30-10:15 ET (Wide Open)',
        headline: `H4 Open-Spread Warning (${etTime}) — Avoid Market/Tight Option Fills`,
        detail: 'Validated H4 OPRA study: 09:45 ET option spreads are materially wider than midday/close. Wait for 11:30–13:30 ET or 15:15–15:50 ET.',
        spread_hint: 'Wide open spreads (worst OPRA liquidity bucket)',
        next_optimal_window: '11:30–13:30 ET (12:00 optimal)',
      };
    }
    if ((mins >= 11 * 60 + 30 && mins <= 13 * 60 + 30) || (mins >= 15 * 60 + 15 && mins <= 15 * 60 + 50)) {
      return {
        window: 'OPTIMAL', flag: 'EXEC_OPTIMAL_WINDOW', severity: 'optimal', should_warn: false,
        et_time: etTime, et_bucket: mins < 14 * 60 ? '11:30-13:30 ET (12:00 Optimal)' : '15:15-16:00 ET (15:45 Optimal)',
        headline: `Optimal H4 Execution Window (${etTime})`,
        detail: 'Peak OPRA liquidity window per validated H4 study. Work passive limit inside k <= 0.35.',
        spread_hint: 'Tightest intraday OPRA spreads',
        next_optimal_window: 'Active now',
      };
    }
    return {
      window: 'STANDARD', flag: 'EXEC_STANDARD_WINDOW', severity: 'warn', should_warn: false,
      et_time: etTime, et_bucket: mins < 11 * 60 + 30 ? '10:15-11:30 ET (Settling)' : '13:30-15:15 ET (Mid-PM)',
      headline: `Standard Intraday Window (${etTime})`,
      detail: 'Spreads have settled from the open; optimal liquidity clusters at 12:00 ET and 15:45 ET.',
      spread_hint: 'Normal intraday spreads',
      next_optimal_window: mins < 11 * 60 + 30 ? '11:30–13:30 ET (12:00 optimal)' : '15:15–15:50 ET (15:45 optimal)',
    };
  }

  function buildDemoExecutionCoach(core) {
    const base = JSON.parse(JSON.stringify((core && core.execution_coach) || {}));
    const h4 = liveH4Banner();
    const fills = getSess('demo-o1-fills', []);
    const o1 = computeDemoO1Verdict();
    const filled = fills.filter(r => r.filled && isFinite(Number(r.k)));
    const ks = filled.map(r => Number(r.k)).sort((a, b) => a - b);
    const within = ks.filter(k => k <= 0.35).length;
    const byWin = {};
    for (const r of fills) {
      const b = r.bucket || h4.et_bucket;
      (byWin[b] = byWin[b] || { window: b, attempts: 0, filled: 0, ks: [] }).attempts += 1;
      if (r.filled) { byWin[b].filled += 1; if (isFinite(Number(r.k))) byWin[b].ks.push(Number(r.k)); }
    }
    const winRows = Object.values(byWin).map(w => {
      const s = w.ks.slice().sort((a, b) => a - b);
      const med = s.length ? (s.length % 2 ? s[Math.floor(s.length / 2)] : 0.5 * (s[s.length / 2 - 1] + s[s.length / 2])) : null;
      return { window: w.window, attempts: w.attempts, filled: w.filled, fill_rate: w.attempts ? w.filled / w.attempts : null, median_k: med };
    });
    const st = ks.length === 0 ? 'COLLECTING' : (o1.median_k <= 0.30 ? 'BEAT_HURDLE' : (o1.median_k <= 0.35 ? 'AT_HURDLE' : 'OVER_HURDLE'));
    base.h4_timing = h4;
    base.options_k = {
      available: ks.length > 0, hurdle_k: 0.35, n_attempts: o1.attempts, n_filled: o1.filled,
      fill_rate: o1.fill_rate, mean_realized_k: o1.mean_k, median_realized_k: o1.median_k,
      p75_realized_k: ks.length ? ks[Math.min(ks.length - 1, Math.floor(0.75 * (ks.length - 1)))] : null,
      pct_within_hurdle: ks.length ? within / ks.length : null,
      mean_markout: null, status: st,
      coaching_note: ks.length
        ? `Demo fills (${o1.filled}/${o1.attempts}): median k=${Number(o1.median_k).toFixed(2)} vs 0.35 O1 hurdle.`
        : 'Demo fill audit — use Stage Ticket -> Log Fill to watch realized limit k update live vs the 0.35 O1 hurdle.',
      by_window_et: winRows,
    };
    return base;
  }

  // ── Client-Side Options Chain Surface Replay Gym ─────────────────────────
  const _optReplayActive = {};
  function computeOptReplayStats() {
    const reps = getSess('demo-opt-replay-reps', []);
    const trades = reps.filter(r => r.vehicle !== 'pass');
    const wins = trades.filter(r => Number(r.pnl_usd || 0) > 0).length;
    const totPnl = reps.reduce((a, r) => a + Number(r.pnl_usd || 0), 0);
    const meanRor = trades.length ? trades.reduce((a, r) => a + Number(r.ror_pct || 0), 0) / trades.length : null;
    const meanK = trades.length ? trades.reduce((a, r) => a + Number(r.limit_k || 0), 0) / trades.length : null;
    const o1Pass = trades.length ? trades.filter(r => Number(r.limit_k || 0) <= 0.35).length / trades.length : null;
    const roll = (w) => {
      const sl = trades.slice(-w);
      const wn = sl.filter(r => Number(r.pnl_usd || 0) > 0).length;
      return {
        window: w, n: sl.length, ready: sl.length >= w,
        win_rate: sl.length ? wn / sl.length : null,
        mean_ror_pct: sl.length ? Number((sl.reduce((a, r) => a + Number(r.ror_pct || 0), 0) / sl.length).toFixed(2)) : null,
        mean_k: sl.length ? Number((sl.reduce((a, r) => a + Number(r.limit_k || 0), 0) / sl.length).toFixed(3)) : null,
      };
    };
    return {
      total_reps: reps.length, trade_reps: trades.length, pass_reps: reps.length - trades.length,
      total_pnl_usd: Number(totPnl.toFixed(2)),
      win_rate: trades.length ? Number((wins / trades.length).toFixed(3)) : null,
      mean_ror_pct: meanRor != null ? Number(meanRor.toFixed(2)) : null,
      mean_k: meanK != null ? Number(meanK.toFixed(3)) : null,
      o1_k_pass_rate: o1Pass != null ? Number(o1Pass.toFixed(3)) : null,
      rolling_20: roll(20), rolling_50: roll(50),
      recent_reps: reps.slice().reverse().slice(0, 20),
    };
  }

  function startDemoOptReplay(opData) {
    const pool = (opData && opData.replay_pool) || [];
    if (!pool.length) return { error: 'No archived options replay sessions in demo snapshot.' };
    const idx = Number(getSess('demo-opt-replay-idx', 0)) % pool.length;
    setSess('demo-opt-replay-idx', idx + 1);
    const entry = pool[idx];
    const sid = 'demo-or-' + Date.now() + '-' + idx;
    const sess = JSON.parse(JSON.stringify(entry.session));
    sess.session_id = sid;
    _optReplayActive[sid] = { entry, sess };
    return sess;
  }

  function resolveDemoOptReplay(body) {
    const sid = String(body.session_id || '');
    const rec = _optReplayActive[sid];
    if (!rec) return { ok: false, error: 'Replay session expired — click New Blind Chain Rep.' };
    const vehKey = String(body.vehicle || 'pass');
    const limK = Math.max(0, Math.min(1, Number(body.limit_k != null ? body.limit_k : 0.25)));
    const comp = (rec.entry.comparison_k0 || []).map(row => {
      const p0 = Number(row.pnl_usd || 0);
      const p1 = Number(row.pnl_cross_usd != null ? row.pnl_cross_usd : p0);
      const adjPnl = row.key === 'pass' ? 0 : Number((p0 + limK * (p1 - p0)).toFixed(2));
      const slip = row.key === 'pass' ? 0 : Number((Math.abs(p0 - p1) * limK).toFixed(2));
      const origRor = Number(row.ror_pct || 0);
      const adjRor = (p0 !== 0 && origRor !== 0) ? Number((origRor * (adjPnl / p0)).toFixed(2)) : origRor;
      return Object.assign({}, row, { pnl_usd: adjPnl, slip_usd: slip, ror_pct: adjRor, chosen: row.key === vehKey });
    });
    const chosen = comp.find(c => c.key === vehKey) || comp[0] || { key: vehKey, label: vehKey, pnl_usd: 0, ror_pct: 0, slip_usd: 0, chosen: true };
    const rev = rec.entry.reveal || {};
    const reps = getSess('demo-opt-replay-reps', []);
    reps.push({
      id: reps.length + 1, ticker: rev.ticker || 'SPY', entry_date: rev.entry_date || '', exit_date: rev.exit_date || '',
      vehicle: chosen.key, label: chosen.label, limit_k: limK, pnl_usd: chosen.pnl_usd, ror_pct: chosen.ror_pct,
    });
    setSess('demo-opt-replay-reps', reps);
    return {
      ok: true, session_id: sid, chosen, limit_k: limK, within_o1_k: limK <= 0.35,
      comparison: comp, reveal: rev, stats: computeOptReplayStats(),
    };
  }

  // ── Client-Side Crypto Blind Bar-Replay Gym ──────────────────────────────
  const _crReplayActive = {};
  function computeCrReplayStats() {
    const reps = getSess('demo-cr-replay-reps', []);
    const trades = reps.filter(r => r.action !== 'pass' && r.status !== 'unfilled');
    const wins = trades.filter(r => Number(r.realized_r || 0) > 0).length;
    const mean = (arr) => arr.length ? Number((arr.reduce((a, x) => a + x, 0) / arr.length).toFixed(3)) : null;
    const med = (arr) => {
      const s = arr.filter(x => x != null && isFinite(x)).sort((a, b) => a - b);
      if (!s.length) return null;
      return Number((s.length % 2 ? s[Math.floor(s.length / 2)] : 0.5 * (s[s.length / 2 - 1] + s[s.length / 2])).toFixed(3));
    };
    const roll = (w) => {
      const sl = trades.slice(-w);
      return {
        window: w, n: sl.length, ready: sl.length >= w,
        mean_realized_r: mean(sl.map(r => Number(r.realized_r || 0))),
        mean_zero_edge_r: mean(sl.map(r => Number(r.zero_edge_expected_r || 0))),
        mean_skill_alpha_r: mean(sl.map(r => Number(r.skill_alpha_r || 0))),
        win_rate: sl.length ? Number((sl.filter(r => Number(r.realized_r || 0) > 0).length / sl.length).toFixed(3)) : null,
      };
    };
    let cum = 0;
    const alphaCurve = trades.map(r => { cum += Number(r.skill_alpha_r || 0); return Number(cum.toFixed(3)); });
    return {
      total_reps: reps.length, trade_reps: trades.length,
      pass_reps: reps.filter(r => r.action === 'pass').length,
      unfilled_reps: reps.filter(r => r.status === 'unfilled').length,
      win_rate: trades.length ? Number((wins / trades.length).toFixed(3)) : null,
      mean_realized_r: mean(trades.map(r => Number(r.realized_r || 0))),
      mean_skill_alpha_r: mean(trades.map(r => Number(r.skill_alpha_r || 0))),
      breaks_trap_rate: trades.length ? Number((trades.filter(r => r.breaks_stop_trap).length / trades.length).toFixed(3)) : 0,
      median_mae_r: med(trades.map(r => Number(r.mae_r))),
      median_mfe_r: med(trades.map(r => Number(r.mfe_r))),
      median_edge_efficiency: med(trades.map(r => Number(r.edge_efficiency))),
      rolling_20: roll(20), rolling_50: roll(50), alpha_curve: alphaCurve,
      recent_reps: reps.slice().reverse().slice(0, 20),
    };
  }

  function startDemoCrReplay(crData, interval) {
    const pool = (crData && crData.replay_pool) || [];
    if (!pool.length) return { error: 'No historical crypto replay sessions in demo snapshot.' };
    const iv = String(interval || '1h').toLowerCase();
    const matching = pool.filter(x => String((x.session && x.session.interval) || '').toLowerCase() === iv);
    const list = matching.length ? matching : pool;
    const kIdx = 'demo-cr-replay-idx-' + iv;
    const idx = Number(getSess(kIdx, 0)) % list.length;
    setSess(kIdx, idx + 1);
    const entry = list[idx];
    const sid = 'demo-cr-' + Date.now() + '-' + idx;
    const sess = JSON.parse(JSON.stringify(entry.session));
    sess.session_id = sid;
    _crReplayActive[sid] = {
      sess, future: entry.future_bars || [], reveal: entry.reveal || {},
      committed: null, cursor: 0, filled: false, fillBar: -1, maeR: 0, mfeR: 0, resolved: false,
    };
    return sess;
  }

  function commitDemoCrReplay(body) {
    const sid = String(body.session_id || '');
    const st = _crReplayActive[sid];
    if (!st) return { error: 'Replay session expired — click New Blind Rep.' };
    const act = String(body.action || 'long').toLowerCase();
    const hold = Math.max(1, Math.min(st.future.length || 24, Number(body.hold_bars || st.sess.default_hold_bars || 24)));
    if (act === 'pass') {
      st.committed = { ok: true, session_id: sid, action: 'pass', hold_bars: hold };
      return st.committed;
    }
    const entry = Number(body.entry || st.sess.price);
    const stop = Number(body.stop);
    const target = Number(body.target);
    if (!isFinite(stop) || !isFinite(target) || !isFinite(entry)) return { error: 'Enter valid numeric entry, stop, and target prices.' };
    if (act === 'long' && !(stop < entry && target > entry)) return { error: 'Long requires Stop < Entry < Target.' };
    if (act === 'short' && !(stop > entry && target < entry)) return { error: 'Short requires Target < Entry < Stop.' };
    const riskDist = Math.abs(entry - stop);
    const rewardR = Math.abs(target - entry) / Math.max(1e-9, riskDist);
    const mode = String(body.order_mode || 'maker_alo');
    const rtBps = (mode === 'taker' ? Number(st.sess.fee_taker_bps || 4.5) : Number(st.sess.fee_maker_bps || 1.5)) * 2;
    const feeDragR = Number(((entry * rtBps / 10000) / Math.max(1e-9, riskDist)).toFixed(4));
    const pWin = riskDist / Math.max(1e-9, riskDist + Math.abs(target - entry));
    const zeroEdgeR = Number((pWin * rewardR - (1 - pWin) - feeDragR).toFixed(4));
    const atr = Math.max(entry * 0.005, Number(st.sess.atr || entry * 0.02));
    const trapLv = (st.sess.levels || []).find(lv => lv.finding === 'BREAKS' && Math.abs(Number(lv.price) - stop) <= 0.35 * atr);
    st.committed = {
      ok: true, session_id: sid, action: act, entry, stop, target, order_mode: mode, hold_bars: hold,
      reward_r: Number(rewardR.toFixed(3)), fee_drag_r: feeDragR, zero_edge_expected_r: zeroEdgeR,
      breaks_stop_trap: Boolean(trapLv),
      breaks_trap_note: trapLv ? `Stop sits near ${trapLv.label} (${trapLv.price}), which broke through more often once touched (-5.7 pts).` : '',
    };
    return st.committed;
  }

  function stepDemoCrReplay(body) {
    const sid = String(body.session_id || '');
    const st = _crReplayActive[sid];
    if (!st || !st.committed) return { error: 'Commit a decision before stepping.' };
    const c = st.committed;
    const maxStep = Math.min(st.future.length, c.hold_bars);
    const req = Number(body.steps);
    const nSteps = req <= 0 ? (maxStep - st.cursor) : Math.min(req, maxStep - st.cursor);
    const newBars = [];
    let status = null, exitPx = null;

    for (let i = 0; i < nSteps; i++) {
      const b = st.future[st.cursor];
      if (!b) break;
      st.cursor += 1;
      newBars.push(b);
      if (c.action === 'pass') continue;

      const isLong = c.action === 'long';
      const risk = Math.max(1e-9, Math.abs(c.entry - c.stop));
      if (!st.filled) {
        const touched = (Math.abs(c.entry - st.sess.price) / Math.max(1e-9, st.sess.price) <= 0.0005)
          || (b.l <= c.entry && c.entry <= b.h);
        if (touched) { st.filled = true; st.fillBar = st.cursor; }
      }
      if (st.filled) {
        const fav = isLong ? (b.h - c.entry) / risk : (c.entry - b.l) / risk;
        const adv = isLong ? (b.l - c.entry) / risk : (c.entry - b.h) / risk;
        st.mfeR = Math.max(st.mfeR, fav);
        st.maeR = Math.min(st.maeR, adv);
        const hitStop = isLong ? b.l <= c.stop : b.h >= c.stop;
        const hitTgt = isLong ? b.h >= c.target : b.l <= c.target;
        if (hitStop) { status = 'stop'; exitPx = c.stop; break; }
        if (hitTgt) { status = 'target'; exitPx = c.target; break; }
      }
    }

    const finished = Boolean(status) || st.cursor >= maxStep;
    const out = {
      session_id: sid, cursor: st.cursor, hold_bars: maxStep, filled: st.filled, resolved: finished,
      new_bars: newBars, live_mae_r: st.filled ? Number(st.maeR.toFixed(3)) : null, live_mfe_r: st.filled ? Number(st.mfeR.toFixed(3)) : null,
    };
    if (finished && !st.resolved) {
      st.resolved = true;
      let grading;
      if (c.action === 'pass') {
        const slice = st.future.slice(0, st.cursor);
        const p0 = Number(st.sess.price || 1);
        const atr = Math.max(p0 * 0.005, Number(st.sess.atr || p0 * 0.02));
        const hi = Math.max(p0, ...slice.map(x => x.h));
        const lo = Math.min(p0, ...slice.map(x => x.l));
        const lastC = slice.length ? slice[slice.length - 1].c : p0;
        grading = {
          status: 'pass', bars_held: st.cursor,
          pass_max_up_atr: Number(((hi - p0) / atr).toFixed(2)),
          pass_max_dn_atr: Number(((p0 - lo) / atr).toFixed(2)),
          pass_end_ret_pct: Number(((lastC / p0 - 1) * 100).toFixed(2)),
          realized_r: 0, zero_edge_expected_r: 0, skill_alpha_r: 0,
        };
      } else if (!st.filled) {
        grading = {
          status: 'unfilled', exit_px: null, gross_r: 0, fee_drag_r: 0, realized_r: 0,
          zero_edge_expected_r: c.zero_edge_expected_r, skill_alpha_r: 0,
          mae_r: null, mfe_r: null, edge_efficiency: null, bars_held: st.cursor,
          breaks_stop_trap: c.breaks_stop_trap, breaks_trap_note: c.breaks_trap_note,
        };
      } else {
        const lastBar = newBars[newBars.length - 1] || st.future[st.cursor - 1];
        const finalStatus = status || 'time';
        const finalPx = exitPx != null ? exitPx : Number(lastBar ? lastBar.c : c.entry);
        const isLong = c.action === 'long';
        const risk = Math.max(1e-9, Math.abs(c.entry - c.stop));
        const grossR = (isLong ? (finalPx - c.entry) : (c.entry - finalPx)) / risk;
        const netR = grossR - c.fee_drag_r;
        const skill = netR - c.zero_edge_expected_r;
        const eff = st.mfeR > 0.05 ? netR / st.mfeR : null;
        grading = {
          status: finalStatus, exit_px: Number(finalPx.toFixed(4)),
          gross_r: Number(grossR.toFixed(4)), fee_drag_r: c.fee_drag_r,
          realized_r: Number(netR.toFixed(4)), zero_edge_expected_r: c.zero_edge_expected_r,
          skill_alpha_r: Number(skill.toFixed(4)),
          mae_r: Number(st.maeR.toFixed(4)), mfe_r: Number(st.mfeR.toFixed(4)),
          edge_efficiency: eff != null ? Number(eff.toFixed(4)) : null,
          bars_held: Math.max(1, st.cursor - Math.max(0, st.fillBar - 1)),
          breaks_stop_trap: c.breaks_stop_trap, breaks_trap_note: c.breaks_trap_note,
        };
      }
      const reps = getSess('demo-cr-replay-reps', []);
      reps.push(Object.assign({
        id: reps.length + 1, coin: st.reveal.coin || 'BTC', interval: st.reveal.interval || st.sess.interval,
        action: c.action,
      }, grading));
      setSess('demo-cr-replay-reps', reps);
      out.grading = grading;
      out.reveal = st.reveal;
      out.stats = computeCrReplayStats();
    }
    return out;
  }

  // ── Main Fetch Interceptor ───────────────────────────────────────────────
  function jsonReply(data, status = 200) {
    return Promise.resolve({
      ok: status >= 200 && status < 300,
      status,
      statusText: status === 200 ? 'OK' : 'Error',
      json: async () => JSON.parse(JSON.stringify(data)),
      text: async () => JSON.stringify(data),
    });
  }

  async function handleDemoFetch(url, opts) {
    const u = new URL(String(url), location.href);
    const path = u.pathname.replace(/\/+$/, '');
    const method = String((opts && opts.method) || 'GET').toUpperCase();
    let body = {};
    if (opts && opts.body && typeof opts.body === 'string') {
      try { body = JSON.parse(opts.body); } catch {}
    }

    // Pass through non-API assets (e.g. ./data/*.json)
    if (!path.startsWith('/decide/api') && !path.startsWith('/desk/api') && !path.startsWith('/crypto/api') && !path.startsWith('/now/api')) {
      return _origFetch(url, opts);
    }

    const core = await loadChunk('core');

    // ── /now/api/* ── positions and to-dos come from the sandboxed paper journal of this browser session
    if (path.startsWith('/now/api/')) {
      const now = core.now || {}, open = (getSess('demo-decide-journal', core.decide_journal) || {}).open || [];
      const rows = open.map(r => {
        const near = Number(r.dist_to_stop_pct) <= 0.015;
        return { id: 'journal:' + r.id, book: 'journal', book_label: 'Journal', symbol: r.symbol, side: r.direction === 'bear' ? 'SHORT' : 'LONG', mode: 'paper',
          asset: r.asset_class === 'crypto' ? 'crypto' : 'stock', what: String(r.vehicle || '').replace(/_/g, ' '), opened: null, entry: r.entry_px, mark: r.mark_px,
          mark_as_of: r.mark_as_of, stop: r.stop_px, target: r.target_px, exit_by: null, risk_usd: r.max_risk_usd, pnl_usd: r.unrealized_usd, liq: null,
          closes_itself: r.vehicle === 'shares', href: './decide.html#tab=scorecard', needs: near ? [{ level: 'watch', code: 'NEAR_STOP', text: 'Close to its stop.' }] : [] };
      });
      if (path === '/now/api/positions') {
        const risk = rows.reduce((a, r) => a + Number(r.risk_usd || 0), 0);
        return jsonReply({ rows, count: rows.length, needs_action: 0, capital_usd: 15000, facts: [],
          heat: { risk_usd: risk, pct: risk / 150, cap_pct: 10, status: 'NORMAL', worst_usd: null, worst_label: '' } });
      }
      if (path === '/now/api/attention') {
        const items = rows.filter(r => r.needs.length).map(r => ({ level: 'watch', title: r.symbol + ' ' + r.side.toLowerCase() + ' (journal, paper)', text: r.needs[0].text, href: r.href, action: 'Open it' }));
        return jsonReply({ items, act: 0, failed: [], facts: [] });
      }
      return jsonReply(now[path.slice('/now/api/'.length)] || {});
    }

    // ── /decide/api/* ──
    if (path === '/decide/api/freshness') return jsonReply(core.decide_freshness || {});
    if (path === '/decide/api/calendar') return jsonReply(core.decide_calendar || {});
    if (path === '/decide/api/weather') return jsonReply(core.decide_weather || { lines: [] });
    if (path === '/decide/api/theses') return jsonReply(core.decide_theses || { regime: {}, theses: [], post_catalyst_drift: [], policy_markets: [] });
    if (path === '/decide/api/thesis/plan') {
      const ev = await loadChunk('eval').catch(() => ({}));
      return jsonReply(planDemoThesisClient(body, core, ev));
    }
    if (path === '/decide/api/refresh') return jsonReply({ ok: true, freshness: core.decide_freshness || {} });
    if (path === '/decide/api/finder') {
      const f = JSON.parse(JSON.stringify(core.decide_finder || {}));
      const af = (u.searchParams.get('asset') || 'all').toLowerCase();
      if (af === 'equity' || af === 'crypto') {
        for (const k of ['tier1_proven', 'tier2_confluence', 'tier3_on_deck']) {
          f[k] = (f[k] || []).filter(it => String(it.asset_class || '').toLowerCase() === af);
        }
        f.counts = { tier1: (f.tier1_proven || []).length, tier2: (f.tier2_confluence || []).length, tier3: (f.tier3_on_deck || []).length };
      }
      return jsonReply(f);
    }
    if (path === '/decide/api/book-risk') {
      if (method === 'POST' && body.holdings && Object.keys(body.holdings).length) {
        const ev = await loadChunk('eval');
        return jsonReply(computeBookRiskClient(body.holdings, ev, core.decide_book_risk));
      }
      return jsonReply(core.decide_book_risk || { available: false, reason: 'Unavailable' });
    }
    if (path === '/decide/api/evaluate') {
      const [ev, op, cr] = await Promise.all([loadChunk('eval'), loadChunk('options'), loadChunk('crypto')]);
      return jsonReply(evaluateClient(body, ev, op, cr));
    }
    if (path === '/decide/api/journal') {
      const j = getSess('demo-decide-journal', core.decide_journal);
      return jsonReply(recomputeJournalScorecard(j));
    }
    if (path === '/decide/api/journal/log') {
      const j = getSess('demo-decide-journal', core.decide_journal);
      const nextId = Math.max(200, ...(j.open || []).map(x => x.id), ...(j.closed || []).map(x => x.id)) + 1;
      const entry = Number(body.entry_px || 100);
      const stop = body.stop_px ? Number(body.stop_px) : entry * 0.95;
      j.open.unshift({
        id: nextId, symbol: body.symbol, asset_class: body.asset_class || 'equity', direction: body.direction || 'bull',
        vehicle: body.vehicle || 'shares', source: body.source || 'my_idea', thesis_tag: body.thesis_tag || 'trend',
        thesis_type: body.thesis_type || 'custom',
        conviction: Number(body.conviction || 2), mode: 'paper', thesis: String(body.thesis || ''),
        entry_px: entry, mark_px: entry, mark_as_of: core.snapshot_date, stop_px: stop, target_px: body.target_px || null,
        max_risk_usd: Number(body.max_risk_usd || 150), unrealized_usd: 0, live_r: 0,
        dist_to_stop_pct: Math.abs(entry - stop) / Math.max(entry, 1e-6), days_to_exit: 14, alerts: [],
      });
      recomputeJournalScorecard(j);
      setSess('demo-decide-journal', j);
      return jsonReply({ ok: true, id: nextId });
    }
    if (path === '/decide/api/journal/close') {
      const j = getSess('demo-decide-journal', core.decide_journal);
      const idx = (j.open || []).findIndex(r => r.id === Number(body.id));
      if (idx >= 0) {
        const row = j.open.splice(idx, 1)[0];
        const pnl = Number(body.pnl_usd || 0);
        const risk = Math.max(1, Number(row.max_risk_usd || 150));
        const rMult = Number((pnl / risk).toFixed(2));
        const proc = Math.max(0, Math.min(100, 40 + (body.used_limit ? 20 : 0) + (body.honored_stop ? 20 : 0) + (body.honored_time ? 20 : 0) - (body.chased_fomo ? 25 : 0)));
        const uExit = Number(body.underlying_exit_px || body.exit_px || 0) || null;
        const tv = gradeDemoThesisVsVehicle(row.direction, Number(row.entry_px || 0), uExit, pnl, rMult);
        j.closed.unshift({
          id: row.id, symbol: row.symbol, direction: row.direction, vehicle: row.vehicle, source: row.source,
          thesis_tag: row.thesis_tag, thesis_type: row.thesis_type || 'custom', conviction: row.conviction, mode: 'paper', pnl_usd: pnl,
          r_multiple: rMult, process_score_pct: proc, underlying_exit_px: uExit,
          thesis_right: tv.thesis_right, vehicle_grade: tv.vehicle_grade,
          thesis: row.thesis, lesson: String(body.lesson || ''),
        });
        recomputeJournalScorecard(j);
        setSess('demo-decide-journal', j);
      }
      return jsonReply({ ok: true });
    }
    if (path === '/decide/api/journal/notify') {
      return jsonReply({ alert_count: 0, channels: [], message: 'Webhooks are disabled in the public portfolio demo.', sent: false, reason: 'Demo mode' });
    }
    if (path === '/decide/api/stage-crypto') {
      const cr = await loadChunk('crypto');
      const sym = String(body.symbol || 'BTC').toUpperCase();
      const px = Number((cr.coins && cr.coins[sym] && cr.coins[sym].mark_px) || 94000);
      const stop = Number(body.stop_px || px * 0.95);
      const lev = Number(body.leverage || 2);
      const liq = Number((px * (body.direction === 'bear' ? 1 + (1 / lev - 0.0125) : 1 - (1 / lev - 0.0125))).toFixed(2));
      return jsonReply({ ticket: { ticket_id: 'demo-' + Date.now(), coin: sym, side: body.direction === 'bear' ? 'short' : 'long', entry_px: px, stop_px: stop, notional_usd: 2000, leverage: lev, risk_usd: 100, liq_px: liq, gates: [] } });
    }
    if (path === '/decide/api/stage-crypto/open') {
      return jsonReply({ ok: true, position_id: Math.floor(300 + Math.random() * 600) });
    }
    if (path === '/decide/api/o1-fills') {
      return jsonReply(computeDemoO1Verdict());
    }
    if (path === '/decide/api/log-fill') {
      return jsonReply(recordDemoFill(body));
    }
    if (path === '/decide/api/unified-portfolio') {
      return jsonReply(core.unified_portfolio || {});
    }
    if (path === '/decide/api/weekly-review') {
      const wr = JSON.parse(JSON.stringify(core.weekly_review || {}));
      const days = Number(u.searchParams.get('days') || 30);
      wr.window_days = days;
      wr.window_label = `Demo ${days}d`;
      return jsonReply(wr);
    }

    // ── /desk/api/* ──
    if (path === '/desk/api/unified-portfolio') {
      return jsonReply(core.unified_portfolio || {});
    }
    if (path === '/desk/api/mission-control') {
      return jsonReply(core.mission_control || {});
    }
    if (path === '/desk/api/execution-coach') {
      return jsonReply(buildDemoExecutionCoach(core));
    }
    if (path === '/desk/api/options/forensics') {
      const op = await loadChunk('options');
      return jsonReply(op.forensics || { available: true, total_closed: 0, trades: [], summary: {} });
    }
    if (path === '/desk/api/options/replay/new') {
      const op = await loadChunk('options');
      const res = startDemoOptReplay(op);
      return jsonReply(res, res.error ? 400 : 200);
    }
    if (path === '/desk/api/options/replay/resolve') {
      const res = resolveDemoOptReplay(body);
      return jsonReply(res, res.ok === false ? 400 : 200);
    }
    if (path === '/desk/api/options/replay/stats') {
      return jsonReply(computeOptReplayStats());
    }
    if (path === '/desk/api/overview') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      return jsonReply(ov);
    }
    if (path.startsWith('/desk/api/card/')) {
      const tk = decodeURIComponent(path.split('/').pop() || 'SPY').toUpperCase();
      const [ev, op] = await Promise.all([loadChunk('eval'), loadChunk('options')]);
      if (ev.cards && ev.cards[tk]) return jsonReply(ev.cards[tk]);
      const row = (op.discover && op.discover.screener_rows || []).find(r => r.ticker === tk);
      if (row) {
        return jsonReply({
          verdict: row.sector_posture === 'FAVOR' ? 'WATCH — FAVOR SECTOR' : 'CONTEXT ONLY',
          verdict_style: row.sector_posture === 'FAVOR' ? 'green' : 'warn',
          reasons: [
            `Sector ${row.sector_etf} (${row.sector_posture}) · 12-1m ${row.mom_12_1_pct ?? '—'}% · vs 200d ${row.dist_sma200_pct ?? '—'}%.`,
            `Tags: ${(row.tags || []).join(', ') || 'none'}.`,
          ],
          warnings: (row.flags || []).length ? [`Flags: ${row.flags.join(', ')}`] : [],
          dossier: { spot: row.spot, dist_sma200_pct: row.dist_sma200_pct, mom_12_1_pct: row.mom_12_1_pct, rsi_2: row.rsi_2, atm_iv: row.rv20_pct, risk_flags: row.flags || [] },
          premortem: { summary: 'Deterministic pre-trade check from archived screener.', kill_switches: row.flags || [] },
        });
      }
      return jsonReply({ verdict: 'NOT IN ARCHIVE', verdict_style: 'warn', reasons: [`${tk} is outside the static demo snapshot.`], warnings: [], dossier: { spot: 0 }, premortem: { summary: 'Try SPY, QQQ, NVDA, AAPL, MSFT, AMD, XLV, XLE, or any ticker in Tab 9 Discovery.', kill_switches: [] } });
    }
    if (path === '/desk/api/express') {
      const [ev, op] = await Promise.all([loadChunk('eval'), loadChunk('options')]);
      return jsonReply(buildExpressClient(u.searchParams, ev, op));
    }
    if (path === '/desk/api/options/scan') {
      const op = await loadChunk('options');
      const base = JSON.parse(JSON.stringify(op.scan || { rows: [], note: '' }));
      const strat = (u.searchParams.get('strategy') || 'all').toLowerCase();
      const custom = (u.searchParams.get('tickers') || '').trim().toUpperCase();
      if (strat && strat !== 'all' && strat !== 'surface') {
        base.rows = (base.rows || []).filter(r => r.strategy_key === strat);
      }
      if (custom) {
        const set = new Set(custom.split(/[\s,;]+/).filter(Boolean));
        base.rows = (base.rows || []).filter(r => set.has(String(r.ticker || '').toUpperCase()));
      }
      base.count = base.rows.length;
      base.note = `${base.count} candidates from archived chain snapshot (${core.snapshot_date}) · Live Yahoo fetch disabled in static demo.`;
      return jsonReply(base);
    }
    if (path === '/desk/api/options/chain') {
      const op = await loadChunk('options');
      const tk = (u.searchParams.get('ticker') || 'SPY').trim().toUpperCase();
      const exp = (u.searchParams.get('exp') || '').trim();
      const byExp = op.chains && op.chains[tk];
      if (!byExp) {
        const avail = Object.keys(op.chains || {}).join(', ');
        return jsonReply({ found: false, ticker: tk, error: `Archived demo chains loaded for: ${avail}` });
      }
      return jsonReply((exp && byExp[exp]) || byExp.default || Object.values(byExp)[0]);
    }
    if (path === '/desk/api/options/analyze') {
      return jsonReply(analyzeLegsClient(body));
    }
    if (path === '/desk/api/options/intel') {
      const op = await loadChunk('options');
      return jsonReply(op.intel || {});
    }
    if (path === '/desk/api/options/costs') {
      const opt = await loadChunk('options');
      return jsonReply((opt.costs || {})[(u.searchParams.get('days') || '2') + ':' + (u.searchParams.get('budget') || 'fit')] || { available: false, reason: 'No stored quotes in this demo.', rows: [] });
    }
    if (path === '/desk/api/discover') {
      const op = await loadChunk('options');
      return jsonReply(op.discover || {});
    }
    if (path === '/desk/api/live-options') {
      const op = await loadChunk('options');
      const side = (u.searchParams.get('side') || 'bull_put').toLowerCase();
      const rows = (op.scan && op.scan.rows || []).filter(r => r.strategy_key === side).slice(0, 8);
      const opps = rows.map(r => ({
        ticker: r.ticker, playbook_label: r.strategy, friction_label: `${(Number(r.friction_pct || 0) * 100).toFixed(1)}%`,
        risk_flags: r.risk_flags || [],
        extra: {
          expiration: r.expiration, dte: r.dte, short_strike: (r.strikes_label || '').split('/')[0],
          long_strike: (r.strikes_label || '').split('/')[1] || '', short_delta: r.short_delta,
          credit_mid: r.mid_price, walk_away_limit: r.walk_away_limit, max_risk_usd: r.max_risk_usd, spot: r.spot,
        },
      }));
      return jsonReply({ opportunities: opps, rate_source: 'archived demo snapshot', warnings: ['Static demo serves archived spreads rather than live Yahoo chains.'], skipped: {} });
    }
    if (path === '/desk/api/stage-ticket') {
      const mid = Number(body.mid_price || body.price || 1);
      const bid = Number(body.bid != null ? body.bid : mid * 0.97);
      const ask = Number(body.ask != null ? body.ask : mid * 1.03);
      const risk = Number(body.max_risk_usd || 300);
      const tfsaOk = body.tfsa_legal !== false;
      const o1v = computeDemoO1Verdict();
      const tp50 = Number((body.is_credit ? Math.max(0.05, mid * 0.5) : mid * 1.5).toFixed(2));
      const slTrig = Number((body.is_credit ? mid * 2.0 : mid * 0.55).toFixed(2));
      const slLim = Number((body.is_credit ? mid * 2.15 : Math.max(0.05, mid * 0.50)).toFixed(2));
      const walk = Number((body.is_credit ? Math.max(0.01, mid - (mid - bid) * 0.35) : mid + (ask - mid) * 0.35).toFixed(2));
      return jsonReply({
        ok: true,
        ticket: {
          ticker: body.ticker || 'SPY', strategy: body.strategy || 'Shares', tfsa_legal: tfsaOk,
          side: body.is_credit ? 'SELL' : 'BUY', bid, ask, heat_status: 'OK',
          default_fill_structure: `${body.strategy || 'Trade'} ${body.strikes_label || ''}`.trim(),
          gates: [
            { code: 'DEMO_SANDBOX', level: 'GREEN', msg: 'Interactive demo staging — zero brokerage connectivity.' },
            { code: 'CRA_TFSA', level: tfsaOk ? 'GREEN' : 'AMBER', msg: tfsaOk ? 'Eligible for Canadian TFSA.' : 'Multi-leg spread requires Taxable / IBKR account.' },
          ],
          sizing: { fits_cap: risk <= 1500, note: `Demo risk $${Math.round(risk).toLocaleString()} fits inside $1,500 heat cap.` },
          broker_ticket: `DEMO TICKET // ${body.ticker || 'SPY'} ${body.strategy || ''} ${body.strikes_label || ''} ${body.expiration || ''} @ LIMIT $${mid.toFixed(2)} -> WALK $${walk.toFixed(2)}\nGTC TP 50%: @ LIMIT $${tp50.toFixed(2)} GTC | STOP-LIMIT $${slTrig.toFixed(2)}/$${slLim.toFixed(2)} GTC`.trim(),
          gtc_tp50_limit_px: tp50,
          stop_limit_trigger_px: slTrig,
          stop_limit_px: slLim,
          walk_away_limit_px: walk,
          ladder: {
            p_mid: mid, p_walk: walk,
            step1_label: `Step 1 (0-3m): Post LIMIT @ $${mid.toFixed(2)} (mid)`,
            step2_label: `Step 2 (3-6m): Step 25% of half-spread`,
            abort_label: `HARD ABORT: Cancel past $${walk.toFixed(2)} (k <= 0.35)`,
          },
          o1_verdict: o1v,
          o1_fill_meter: o1v.progress_line,
          execution_coach: buildDemoExecutionCoach(core),
          tilt_guard: { triggered: false, severity: 'none', consecutive_losses: 0, daily_loss_util_pct: 0, reasons: [] },
          thesis_lock: { thesis_note: '', setup_tag: '', chart_read_stance: 'NEUTRAL', chart_read_tone: 'info', chart_read_interval: '1d' },
        },
      });
    }
    if (path === '/desk/api/profile') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      if (body.tfsa_usd) ov.profile.tfsa_usd = Number(body.tfsa_usd);
      if (body.risk_budget_usd) ov.profile.risk_budget_usd = Number(body.risk_budget_usd);
      if (body.cash_etf) ov.profile.cash_etf = String(body.cash_etf).toUpperCase();
      setSess('demo-desk-overview', ov);
      return jsonReply({ ok: true, profile: ov.profile });
    }
    if (path === '/desk/api/log-pick') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      const picks = ov.book.equity_picks || [];
      const pid = Math.max(1, ...picks.map(p => Number(p.pick_id || 0))) + 1;
      picks.unshift({
        pick_id: pid, date: core.snapshot_date, ticker: body.ticker, playbook_id: body.playbook_id || 'discretionary',
        entry_price: Number(body.price), current_price: Number(body.price), unrealized_pct: 0, status: 'OPEN',
      });
      ov.book.equity_picks = picks;
      setSess('demo-desk-overview', ov);
      return jsonReply({ ok: true, pick_id: pid });
    }
    if (path === '/desk/api/close-pick') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      const p = (ov.book.equity_picks || []).find(x => x.pick_id === Number(body.pick_id));
      if (p) { p.status = 'CLOSED'; p.close_tag = body.close_tag || 'PLAN_WORKED'; p.current_price = Number(body.exit_price || p.entry_price); p.unrealized_pct = ((p.current_price / p.entry_price) - 1) * 100; }
      setSess('demo-desk-overview', ov);
      return jsonReply({ ok: true, pick_id: body.pick_id, close_tag: body.close_tag || 'PLAN_WORKED' });
    }
    if (path === '/desk/api/options/paper-log') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      const optsList = ov.portfolio_heat.open_options || [];
      const eid = Math.max(10, ...optsList.map(x => Number(x.entry_id || 0))) + 1;
      optsList.unshift({
        entry_id: eid, ticker: body.ticker, strategy_name: body.strategy_name, expiration: body.expiration,
        dte: 42, strike: body.strike, long_strike: body.long_strike, entry_price: body.entry_price,
        quantity: body.quantity || 1, risk_usd: body.max_loss_usd || 300, exit_alert: '',
      });
      ov.portfolio_heat.open_options = optsList;
      setSess('demo-desk-overview', ov);
      return jsonReply({ ok: true, entry_id: eid });
    }
    if (path === '/desk/api/close-option') {
      const ov = getSess('demo-desk-overview', core.desk_overview);
      const list = ov.portfolio_heat.open_options || [];
      const idx = list.findIndex(x => x.entry_id === Number(body.entry_id));
      const row = idx >= 0 ? list.splice(idx, 1)[0] : { ticker: 'SPY', entry_price: 1, quantity: 1, strategy_name: '' };
      setSess('demo-desk-overview', ov);
      const entry = Math.max(0.01, Number(row.entry_price || 1));
      const exit = Number(body.exit_price != null ? body.exit_price : entry);
      const qty = Math.max(1, Number(row.quantity || 1));
      const sName = String(row.strategy_name || '').toLowerCase();
      const isCredit = /bull put|bear call|iron|short|credit|covered/.test(sName);
      const pnl = Number(((isCredit ? (entry - exit) : (exit - entry)) * 100 * qty).toFixed(2));
      const denom = Math.max(1, entry * 100 * qty);
      const pnlPct = Number(((pnl / denom) * 100).toFixed(1));
      return jsonReply({ ok: true, entry_id: body.entry_id, ticker: row.ticker, pnl_usd: pnl, pnl_pct: pnlPct });
    }
    if (path === '/desk/api/log-fill') {
      return jsonReply(recordDemoFill(body));
    }
    if (path === '/desk/api/rebalance-apply') return jsonReply({ ok: true, last_rebalance_date: core.snapshot_date });
    if (path === '/desk/api/update-prices' || path === '/desk/api/alpha/refresh') {
      return jsonReply({ ok: true, result: { updated: 0, symbols: 800 }, chains: { archived: 0, requested: 0 } });
    }
    if (path === '/desk/api/quotes') {
      return jsonReply({ quotes: { SPY: { price: core.desk_overview.snapshot.spy_last, chg_1d_pct: core.desk_overview.snapshot.spy_chg_1d_pct } } });
    }

    // ── /crypto/api/* ──
    if (path === '/crypto/api/overview') {
      const ov = getSess('demo-crypto-overview', core.crypto_overview);
      return jsonReply(ov);
    }
    if (path === '/crypto/api/weather') return jsonReply(core.crypto_weather || { lines: [] });
    if (path === '/crypto/api/refresh') return jsonReply({ started: false });
    if (path.startsWith('/crypto/api/coin/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const cr = await loadChunk('crypto');
      if (cr.coins && cr.coins[coin]) return jsonReply(cr.coins[coin]);
      return jsonReply({ error: `Coin ${coin} not in static demo snapshot.` }, 404);
    }
    if (path.startsWith('/crypto/api/call/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const cr = await loadChunk('crypto');
      if (cr.calls && cr.calls[coin]) return jsonReply(cr.calls[coin]);
      return jsonReply({ error: `Coin call available for BTC, ETH, and SOL.` }, 404);
    }
    if (path === '/crypto/api/odds') {
      const cr = await loadChunk('crypto');
      const res = cryptoOddsClient(body, cr);
      return jsonReply(res, res.error ? 400 : 200);
    }
    if (path === '/crypto/api/simulate') {
      const cr = await loadChunk('crypto');
      const coin = String(body.coin || 'BTC').toUpperCase();
      const base = (cr.trade_lab && cr.trade_lab[coin]) || (cr.trade_lab && cr.trade_lab.BTC);
      if (!base) return jsonReply({ error: 'Trade Lab snapshot available for BTC, ETH, and SOL.' }, 400);
      const res = JSON.parse(JSON.stringify(base));
      const wantSide = String(body.side || 'long').toLowerCase();
      if (wantSide === 'short' && res.mirror) {
        const tmp = res.primary;
        res.primary = res.mirror;
        res.mirror = tmp;
        res.side = 'short';
      }
      res.compare_both = body.compare_both !== false;
      if (body.stop_pct && res.primary && res.primary.plan) {
        const rawSp = Number(body.stop_pct);
        const sp = Math.max(0.01, Math.min(0.25, rawSp > 1 ? rawSp / 100 : rawSp));
        const p = res.primary.plan;
        p.stop_dist_frac = sp;
        p.stop_px = Number((p.entry_px * (p.side === 'long' ? 1 - sp : 1 + sp)).toFixed(2));
        if (p.rail) p.rail.stop = p.stop_px;
        if (body.target_r) {
          const td = sp * Number(body.target_r);
          p.target_px = Number((p.entry_px * (p.side === 'long' ? 1 + td : 1 - td)).toFixed(2));
          if (p.rail) p.rail.target = p.target_px;
        }
        if (body.leverage) {
          const lv = Math.max(1, Number(body.leverage));
          p.leverage = lv;
          const ld = Math.max(0.005, 1 / lv - 0.0125);
          p.liq_px = Number((p.entry_px * (p.side === 'long' ? 1 - ld : 1 + ld)).toFixed(2));
          p.liq_dist_frac = ld;
          p.liq_trap = ld <= sp;
          if (p.rail) p.rail.liq = p.liq_px;
        }
      }
      return jsonReply(res);
    }
    if (path === '/crypto/api/stage' || path === '/crypto/api/stage-manual' || path === '/crypto/api/stage-call') {
      const cr = await loadChunk('crypto');
      const coin = String(body.coin || 'BTC').toUpperCase();
      const side = String(body.side || 'long').toLowerCase();
      const px = Number((cr.coins && cr.coins[coin] && cr.coins[coin].mark_px) || 94000);
      const stop = Number(body.stop_px || (px * (side === 'long' ? 0.95 : 1.05)));
      const lev = Math.max(1, Number(body.leverage || 2));
      const riskPct = Number(body.risk_pct || 1.0);
      const riskUsd = 10000 * riskPct / 100;
      const stopFrac = Math.max(0.005, Math.abs(px - stop) / px);
      const notional = Math.min(10000 * lev, riskUsd / stopFrac);
      const liq = Number((px * (side === 'long' ? 1 - (1 / lev - 0.0125) : 1 + (1 / lev - 0.0125))).toFixed(2));
      return jsonReply({
        ticket_id: 'demo-' + Date.now(), kind: 'perp', coin, side, playbook_name: 'Demo Paper Ticket',
        rationale: 'Sandboxed browser demo ticket (zero live brokerage connection).',
        risk_pct: riskPct, leverage: lev, max_safe_leverage: Math.min(20, Number((0.45 / stopFrac).toFixed(1))),
        order_mode: body.order_mode || 'maker_alo', notional_usd: Math.round(notional), margin_usd: Number((notional / lev).toFixed(2)),
        stop_px: stop, stop_dist_frac: stopFrac, target_px: body.target_px ? Number(body.target_px) : null,
        time_exit_ms: Date.now() + Number(body.hold_hours || 72) * 3600000,
        liq_px: liq, stop_to_liq_ratio: Number((Math.abs(px - liq) / Math.max(1e-6, Math.abs(px - stop))).toFixed(1)),
        risk_usd: Number(riskUsd.toFixed(2)), maker_net_ev_usd: -Number((notional * 0.0004).toFixed(2)),
        taker_net_ev_usd: -Number((notional * 0.0009).toFixed(2)), round_trip_cost_bps: 4.0,
        funding_apr: 0.08, carry_breakeven_hours: null,
        rungs: [{ qty: notional / px, px, notional_usd: notional }],
        rail: { side, entry: px, stop, target: body.target_px ? Number(body.target_px) : null, mark: px, liq, rungs: [px] },
        checklist: [
          { ok: true, label: 'Demo paper book only', detail: 'Zero live orders' },
          { ok: Math.abs(px - liq) > Math.abs(px - stop) * 1.5, label: 'Liquidation clearance', detail: `Liq $${liq.toLocaleString()}` },
        ],
        gates: [], warnings: [], summary_text: `DEMO PAPER ${coin} ${side.toUpperCase()} $${Math.round(notional)} @ ${lev}x · stop $${stop.toFixed(2)}`,
      });
    }
    if (path === '/crypto/api/paper/open') return jsonReply({ position_id: Math.floor(400 + Math.random() * 500) });
    if (path === '/crypto/api/paper/close') {
      const ov = getSess('demo-crypto-overview', core.crypto_overview);
      const list = ov.snapshot.paper.open || [];
      const idx = list.findIndex(p => p.id === Number(body.id));
      if (idx >= 0) {
        const p = list.splice(idx, 1)[0];
        ov.snapshot.paper.closed.unshift({
          id: p.id, closed_ms: Date.now(), coin: p.coin, side: p.side, playbook: p.playbook,
          entry_px: p.rail.entry, exit_px: p.rail.mark, exit_reason: 'manual_close',
          funding_usd: p.funding_usd || 0, realized_pnl_usd: p.net_pnl_usd || 0, r_multiple: p.r_now || 0, close_tag: body.tag || '',
        });
        ov.snapshot.paper.summary.closed_trades = ov.snapshot.paper.closed.length;
        setSess('demo-crypto-overview', ov);
      }
      return jsonReply({ ok: true });
    }
    if (path === '/crypto/api/paper/tag' || path === '/crypto/api/profile') return jsonReply({ ok: true });
    if (path === '/crypto/api/execution-coach') {
      const ec = buildDemoExecutionCoach(core);
      return jsonReply(ec.crypto_maker || { available: false, status: 'COLLECTING', coaching_note: 'Demo maker audit.' });
    }
    if (path === '/crypto/api/plans') {
      const cr = await loadChunk('crypto');
      const seeded = cr.plans || { plans: [], calibration: { resolved: 0, decided: 0, ready: false, min: 15, buckets: [] }, forensics: {}, resolved_now: 0 };
      return jsonReply(getSess('demo-crypto-plans', seeded));
    }
    if (path === '/crypto/api/plans/log') {
      const cr = await loadChunk('crypto');
      const seeded = cr.plans || { plans: [], calibration: { resolved: 0, decided: 0, ready: false, min: 15, buckets: [] }, forensics: {}, resolved_now: 0 };
      const st = getSess('demo-crypto-plans', seeded);
      const card = body.card || {};
      const nextId = Math.max(500, ...(st.plans || []).map(p => Number(p.id || 0))) + 1;
      st.plans.unshift({
        id: nextId, logged_ms: Date.now(), coin: card.coin || 'BTC', side: card.side || 'long',
        entry: Number(card.entry || 0), stop: Number(card.stop || 0), target: Number(card.target || 0),
        p_target_no_lean: card.p_target_no_lean ?? 0.33, p_target_geometry: card.p_target_geometry ?? 0.33,
        status: 'open', r_multiple: null, mae_r: null, mfe_r: null, edge_efficiency: null,
        time_to_fill_min: null, hold_min: null,
        setup_tag: body.setup_tag || '', chart_read_stance: body.chart_read_stance || '',
        chart_read_interval: body.chart_read_interval || '', thesis_note: body.thesis_note || '',
      });
      if (st.forensics) { st.forensics.total = st.plans.length; st.forensics.open = st.plans.filter(p => p.status === 'open').length; }
      setSess('demo-crypto-plans', st);
      return jsonReply({ id: nextId });
    }
    if (path === '/crypto/api/replay/new') {
      const cr = await loadChunk('crypto');
      const res = startDemoCrReplay(cr, body.interval);
      return jsonReply(res, res.error ? 400 : 200);
    }
    if (path === '/crypto/api/replay/commit') {
      const res = commitDemoCrReplay(body);
      return jsonReply(res, res.error ? 400 : 200);
    }
    if (path === '/crypto/api/replay/step') {
      const res = stepDemoCrReplay(body);
      return jsonReply(res, res.error ? 400 : 200);
    }
    if (path === '/crypto/api/replay/stats') {
      return jsonReply(computeCrReplayStats());
    }
    if (path.startsWith('/crypto/api/levels/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const cr = await loadChunk('crypto');
      const scr = (cr.levels && cr.levels[coin]) || (cr.levels && cr.levels.BTC);
      if (scr) return jsonReply(scr);
      return jsonReply({ error: `Levels snapshot loaded for BTC, ETH, and SOL in static demo.` }, 404);
    }
    if (path.startsWith('/crypto/api/candles/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const iv = String(u.searchParams.get('interval') || '1d').toLowerCase();
      const cr = await loadChunk('crypto');
      const byIv = (cr.candles && cr.candles[coin]) || (cr.candles && cr.candles.BTC);
      if (byIv) return jsonReply(byIv[iv] || byIv['1d'] || Object.values(byIv)[0]);
      return jsonReply({ error: `Candles snapshot loaded for BTC, ETH, and SOL.` }, 404);
    }
    if (path === '/crypto/api/levels-status') {
      return jsonReply({ status: 'ready', detail: 'Archived liquidation snapshot loaded.' });
    }
    if (path === '/crypto/api/levels-map') {
      return jsonReply({ started: false });
    }
    if (path === '/crypto/api/sweeps') {
      return jsonReply({ asof_ms: Date.now(), coins: ['BTC', 'ETH', 'SOL'], rows: [], note: 'Live 15m sweep radar runs on the local desk server.' });
    }
    if (path.startsWith('/crypto/api/intraday-odds/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const cr = await loadChunk('crypto');
      const od = cr.odds && cr.odds[coin] && (cr.odds[coin]['1'] || cr.odds[coin]['7']);
      return jsonReply({ coin, available: Boolean(od), horizons: [], note: '7-day GARCH range & touch odds live in Tab 7 Odds; intraday 4h-48h bands stayed on v1 after Session-Odds v2 study closed.' });
    }
    if (path.startsWith('/crypto/api/suggest/')) {
      return jsonReply({});
    }
    if (path.startsWith('/crypto/api/plan-card/')) {
      const coin = decodeURIComponent(path.split('/').pop() || 'BTC').toUpperCase();
      const side = String(u.searchParams.get('side') || 'long').toLowerCase();
      const stop = Number(u.searchParams.get('stop') || 0);
      const target = Number(u.searchParams.get('target') || 0);
      const cr = await loadChunk('crypto');
      const spot = Number((cr.coins && cr.coins[coin] && cr.coins[coin].mark_px) || 94000);
      const entry = Number(u.searchParams.get('entry') || spot);
      const risk = Math.max(1e-9, Math.abs(entry - stop));
      const rew = Math.abs(target - entry);
      const rMult = Number((rew / risk).toFixed(2));
      const pGeom = Number((risk / Math.max(1e-9, risk + rew)).toFixed(3));
      return jsonReply({
        coin, side, entry, stop, target, reward_r: rMult,
        p_target_geometry: pGeom, p_target_no_lean: pGeom,
        risk_usd: 100, notional_usd: Math.round(100 / Math.max(0.005, risk / Math.max(1, entry))),
        note: 'Demo plan card — click Log paper plan to test Tab 5 Plan Journal.',
      });
    }

    return jsonReply({ ok: true });
  }

  window.__exportDemoCsv = async function () {
    try {
      const core = await loadChunk('core');
      const ov = getSess('demo-crypto-overview', core.crypto_overview);
      const rows = (ov.snapshot && ov.snapshot.paper && ov.snapshot.paper.closed) || [];
      const csv = ['id,coin,side,entry_px,exit_px,realized_pnl_usd,r_multiple,close_tag']
        .concat(rows.map(r => `${r.id},${r.coin},${r.side},${r.entry_px},${r.exit_px},${r.realized_pnl_usd},${r.r_multiple},${r.close_tag || ''}`))
        .join('\n');
      const blob = new Blob([csv], { type: 'text/csv' });
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = 'options_desk_demo_paper_trades.csv';
      a.click();
      if (typeof window.showHudToast === 'function') window.showHudToast('Exported demo paper CSV', 'good');
    } catch {}
  };

  if (typeof window !== 'undefined' && _origFetch) {
    window.fetch = handleDemoFetch;
  }
})();
