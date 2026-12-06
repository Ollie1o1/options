/* Client-side interactive quant demo engine for static Vercel hosting of Options Desk.
 * Intercepts /decide/api/*, /desk/api/*, and /crypto/api/* using real exported market snapshots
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

  // Export math helpers for automated Node verification tests
  if (typeof window !== 'undefined') {
    window.__DEMO_BS = { normCdf, normPdf, bsPrice, bsGreeks };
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
    const bestOf = arr => arr.length ? arr.slice().sort((a, b) => (b.avg_r || -99) - (a.avg_r || -99))[0] : null;
    j.scorecard = {
      open_count: open.length, closed_count: n,
      overall: { win_rate: n ? wins / n : null, avg_r: avgR, profit_factor: gl > 0 ? gw / gl : null, total_pnl_usd: Number(totPnl.toFixed(2)) },
      process: { avg_all_pct: avgProc, disciplined_losses: discLoss },
      calibration: { user_brier: 0.218, market_brier: 0.250, n_calibrated: n, min_n: 20, note: 'Demo sandbox journal — browser session state only.' },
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
      by_source: bySrc, by_conviction: bucket('conviction'), by_thesis_tag: bucket('thesis_tag'), by_vehicle: byVeh,
    };
    return j;
  }

  // ── Live Client-Side Multi-Leg Options Analyzer (2D Price x IV Surface) ──
  function analyzeLegsClient(body) {
    const spot = Number(body.spot || 100);
    const legs = Array.isArray(body.legs) ? body.legs : [];
    const daysElapsed = Number(body.days_elapsed || 0);
    const ivShock = Number(body.iv_shock_pct || 0) / 100;
    const r = 0.043;
    if (!legs.length) return { ok: false, error: 'At least one leg required' };

    let netMid = 0, netCross = 0, deltaD = 0, thetaD = 0, vegaD = 0;
    for (const lg of legs) {
      const sign = String(lg.side || 'BUY').toUpperCase() === 'SELL' ? -1 : 1;
      const qty = Math.max(1, Number(lg.qty || 1));
      const dte = Math.max(1, Number(lg.dte || 30));
      const T = Math.max(1 / 365, (dte - daysElapsed) / 365);
      const iv = Math.max(0.05, Number(lg.iv || 0.25) * (1 + ivShock));
      const mid = Number(lg.mid || bsPrice(lg.opt_type, spot, Number(lg.strike), T, r, iv));
      const bid = Number(lg.bid != null ? lg.bid : mid * 0.96);
      const ask = Number(lg.ask != null ? lg.ask : mid * 1.04);
      netMid += sign * qty * mid;
      netCross += sign * qty * (sign > 0 ? ask : bid);
      const g = bsGreeks(lg.opt_type, spot, Number(lg.strike), T, r, iv);
      deltaD += sign * qty * g.delta * 100 * spot;
      thetaD += sign * qty * g.thetaDay * 100;
      vegaD += sign * qty * g.vega1pct * 100;
    }

    const isCredit = netMid < 0;
    const absMid = Math.max(0.01, Math.abs(netMid));
    const spreadCost = Math.abs(netCross - netMid);
    const fricPct = Math.min(0.95, spreadCost / absMid);

    // Build 5 x 7 Price x IV Risk Surface ($)
    const pShocks = [-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15];
    const ivShocks = [-0.20, -0.10, 0.0, 0.10, 0.20];
    const entryCostUsd = netMid * 100; // + = debit paid, - = credit received
    const gridPnl = ivShocks.map(dIv => pShocks.map(dP => {
      const sNew = spot * (1 + dP);
      let valUsd = 0;
      for (const lg of legs) {
        const sign = String(lg.side || 'BUY').toUpperCase() === 'SELL' ? -1 : 1;
        const qty = Math.max(1, Number(lg.qty || 1));
        const dte = Math.max(1, Number(lg.dte || 30));
        const T = Math.max(1 / 365, (dte - daysElapsed) / 365);
        const iv = Math.max(0.05, Number(lg.iv || 0.25) * (1 + ivShock + dIv));
        valUsd += sign * qty * bsPrice(lg.opt_type, sNew, Number(lg.strike), T, r, iv) * 100;
      }
      return Math.round(valUsd - entryCostUsd);
    }));

    // Estimate max risk & breakevens across a wide expiration price sweep
    let minExpPnl = 0;
    const expGrid = [];
    for (let i = 0; i <= 80; i++) {
      const px = spot * (0.55 + (i / 80) * 0.90);
      let v = 0;
      for (const lg of legs) {
        const sign = String(lg.side || 'BUY').toUpperCase() === 'SELL' ? -1 : 1;
        const qty = Math.max(1, Number(lg.qty || 1));
        const isC = String(lg.opt_type).toLowerCase().startsWith('c');
        const intr = isC ? Math.max(0, px - Number(lg.strike)) : Math.max(0, Number(lg.strike) - px);
        v += sign * qty * intr * 100;
      }
      const pnl = v - entryCostUsd;
      if (pnl < minExpPnl) minExpPnl = pnl;
      expGrid.push([px, pnl]);
    }
    const breakevens = [];
    for (let i = 1; i < expGrid.length; i++) {
      const [x0, y0] = expGrid[i - 1], [x1, y1] = expGrid[i];
      if ((y0 <= 0 && y1 > 0) || (y0 >= 0 && y1 < 0)) {
        const t = Math.abs(y0) / Math.max(1e-6, Math.abs(y0) + Math.abs(y1));
        breakevens.push(Number((x0 + t * (x1 - x0)).toFixed(2)));
      }
    }
    const hasShort = legs.some(l => String(l.side).toUpperCase() === 'SELL');
    const tfsaLegal = !hasShort && legs.length === 1;
    const structureName = legs.length === 1
      ? `${legs[0].side === 'SELL' ? 'Short' : 'Long'} ${String(legs[0].opt_type).toUpperCase()}`
      : (legs.length === 2 ? (isCredit ? 'Credit Vertical' : 'Debit Vertical') : `${legs.length}-Leg Custom`);
    const lim1 = absMid.toFixed(2);
    const lim2 = Math.max(0.01, absMid + (isCredit ? -1 : 1) * spreadCost * 0.25).toFixed(2);
    const abort = Math.max(0.01, absMid + (isCredit ? -1 : 1) * spreadCost * 0.35).toFixed(2);
    const shortLeg = legs.find(l => String(l.side).toUpperCase() === 'SELL');
    const popMkt = shortLeg
      ? Math.max(0.05, Math.min(0.95, 1 - Math.abs(Number(shortLeg.delta || 0.25))))
      : Math.max(0.10, Math.min(0.90, Math.abs(Number(legs[0].delta || 0.45))));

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
    const effMove = dir === 'BEARISH' ? -Math.abs(tgtPct) / 100 : (dir === 'NEUTRAL' ? 0 : tgtPct / 100);
    const targetPx = Number((spot * (1 + effMove)).toFixed(2));
    const sd = iv * Math.sqrt(T);
    const loX = Math.max(spot * 0.4, spot * Math.exp(-2.6 * sd));
    const hiX = spot * Math.exp(2.6 * sd);
    const N = 41;
    const prices = [], pdfRaw = [];
    for (let i = 0; i < N; i++) {
      const p = loX + (i / (N - 1)) * (hiX - loX);
      prices.push(Number(p.toFixed(2)));
      const z = (Math.log(p / spot) + 0.5 * iv * iv * T) / Math.max(1e-4, sd);
      pdfRaw.push(normPdf(z) / (p * Math.max(1e-4, sd)));
    }
    const maxPdf = Math.max(1e-9, ...pdfRaw);
    const pdfNorm = pdfRaw.map(v => Number((v / maxPdf).toFixed(4)));

    const stepK = spot >= 200 ? 5 : (spot >= 50 ? 1 : 0.5);
    const roundK = x => Math.max(stepK, Math.round(x / stepK) * stepK);
    const optType = dir === 'BEARISH' ? 'put' : 'call';

    // Vehicle 1: Shares (always TFSA OK for bullish; short shares taxable only)
    const stopFrac = Math.max(0.04, Math.min(0.12, sd * 0.8));
    const stopPx = Number((spot * (dir === 'BEARISH' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
    const shQty = Math.max(1, Math.round(risk / Math.max(0.01, spot * stopFrac)));
    const shSign = dir === 'BEARISH' ? -1 : 1;
    const shPayoff = prices.map(p => Number(((p - spot) * shSign * shQty).toFixed(1)));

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

    // Vehicle 3: Debit Vertical Spread (Taxable only)
    const kLong = roundK(spot);
    const kShort = roundK(spot * (dir === 'BEARISH' ? 0.94 : 1.06));
    const pxDeb = Math.max(0.10, bsPrice(optType, spot, kLong, T, r, iv) - bsPrice(optType, spot, kShort, T, r, iv));
    const qtyDeb = Math.max(1, Math.floor(risk / (pxDeb * 100)));
    const debPayoff = prices.map(p => {
      const intr = optType === 'call'
        ? Math.max(0, p - kLong) - Math.max(0, p - kShort)
        : Math.max(0, kLong - p) - Math.max(0, kShort - p);
      return Number(((intr - pxDeb) * 100 * qtyDeb).toFixed(1));
    });

    // Vehicle 4: Covered Call (if owns 100sh, TFSA OK) OR Wide Credit Spread (Taxable)
    let v4, v4Payoff;
    if (owns) {
      const kCC = roundK(spot * 1.05);
      const pxCC = Math.max(0.10, bsPrice('call', spot, kCC, T, r, iv));
      v4Payoff = prices.map(p => Number((((p - spot) + pxCC - Math.max(0, p - kCC)) * 100).toFixed(1)));
      v4 = {
        vehicle: 'Covered Call', tfsa_legal: true, recommended: dir === 'NEUTRAL',
        description: `Own 100sh + Sell ${days}d $${kCC}C @ $${pxCC.toFixed(2)} cr`,
        capital_at_risk_usd: Math.round(spot * 100 * 0.15), friction_pct_of_reward: 3.2,
        ev_view_net_usd: Number(((pxCC + Math.min(kCC - spot, targetPx - spot)) * 100 * 0.55).toFixed(0)),
        pop_view: 0.72, delta_dollars: Math.round(spot * 68), theta_per_day_usd: Number((pxCC * 100 / days).toFixed(2)),
        walk_away_steps: [`Step 1: Post SELL LIMIT $${kCC}C @ $${pxCC.toFixed(2)}`, 'Step 2: Never sell below mid - 35% half-spread'],
      };
    } else {
      const kSpS = roundK(spot * (dir === 'BEARISH' ? 1.05 : 0.95));
      const kSpL = roundK(spot * (dir === 'BEARISH' ? 1.10 : 0.90));
      const spType = dir === 'BEARISH' ? 'call' : 'put';
      const cr = Math.max(0.15, bsPrice(spType, spot, kSpS, Math.max(T, 60 / 365), r, iv) - bsPrice(spType, spot, kSpL, Math.max(T, 60 / 365), r, iv));
      const width = Math.max(1, Math.abs(kSpS - kSpL));
      const maxL = Math.max(50, (width - cr) * 100);
      v4Payoff = prices.map(p => {
        const intr = spType === 'put' ? Math.max(0, kSpS - p) - Math.max(0, kSpL - p) : Math.max(0, p - kSpS) - Math.max(0, p - kSpL);
        return Number(((cr - intr) * 100).toFixed(1));
      });
      v4 = {
        vehicle: 'Wide Credit Spread', tfsa_legal: false, recommended: false,
        description: `~60d ${spType === 'put' ? 'Bull Put' : 'Bear Call'} ${kSpS}/${kSpL} @ $${cr.toFixed(2)} cr`,
        capital_at_risk_usd: Math.round(maxL), friction_pct_of_reward: 9.8,
        ev_view_net_usd: Math.round(cr * 100 * 0.45), pop_view: 0.76,
        delta_dollars: Math.round(spot * (dir === 'BEARISH' ? -22 : 22)), theta_per_day_usd: Number((cr * 100 / 60).toFixed(2)),
        walk_away_steps: [`Step 1: Post CREDIT LIMIT @ $${cr.toFixed(2)}`, 'HARD ABORT if fill requires k > 0.35'],
        caution: acct === 'tfsa' ? 'Blocked in Canadian TFSA (spreads require Taxable / IBKR).' : '',
      };
    }

    const shEv = Math.round(((targetPx - spot) * shSign * shQty) * 0.52);
    const sgTgtIdx = prices.reduce((b, p, i) => Math.abs(p - targetPx) < Math.abs(prices[b] - targetPx) ? i : b, 0);
    const vehicles = [
      {
        vehicle: 'Shares', tfsa_legal: dir !== 'BEARISH', recommended: acct === 'tfsa' && dir !== 'BEARISH',
        description: `${dir === 'BEARISH' ? 'Short' : 'Buy'} ${shQty} sh @ $${spot.toFixed(2)} (stop $${stopPx.toFixed(2)})`,
        capital_at_risk_usd: Math.round(shQty * spot * stopFrac), friction_pct_of_reward: 0.5,
        ev_view_net_usd: shEv, pop_view: 0.54,
        delta_dollars: Math.round(shQty * spot * shSign), theta_per_day_usd: 0,
        walk_away_steps: [`Step 1: Post ${dir === 'BEARISH' ? 'SELL' : 'BUY'} LIMIT @ $${spot.toFixed(2)} ($0 Wealthsimple comm)`, `Step 2: Set stop alert @ $${stopPx.toFixed(2)}`],
        caution: dir === 'BEARISH' && acct === 'tfsa' ? 'Shorting shares is blocked in TFSA.' : '',
      },
      {
        vehicle: 'Single Option', tfsa_legal: true, recommended: acct === 'tfsa' && dir === 'BEARISH',
        description: `Buy ${qtySingle}x ${dteSingle}d $${kSingle}${optType[0].toUpperCase()} @ $${pxSingle.toFixed(2)} BS mid`,
        capital_at_risk_usd: Math.round(pxSingle * 100 * qtySingle), friction_pct_of_reward: 3.4,
        ev_view_net_usd: Math.round(singlePayoff[sgTgtIdx] * 0.45), pop_view: 0.48,
        delta_dollars: Math.round(gSingle.delta * 100 * qtySingle * spot), theta_per_day_usd: Number((gSingle.thetaDay * 100 * qtySingle).toFixed(2)),
        walk_away_steps: [`Step 1: Post BUY LIMIT @ $${pxSingle.toFixed(2)}`, `HARD ABORT above $${(pxSingle * 1.03).toFixed(2)}`],
      },
      {
        vehicle: 'Debit Vertical', tfsa_legal: false, recommended: acct === 'taxable' && dir !== 'NEUTRAL',
        description: `${days}d ${kLong}/${kShort} ${optType === 'call' ? 'Call' : 'Put'} Debit @ $${pxDeb.toFixed(2)}`,
        capital_at_risk_usd: Math.round(pxDeb * 100 * qtyDeb), friction_pct_of_reward: 5.1,
        ev_view_net_usd: Math.round(debPayoff[sgTgtIdx] * 0.48), pop_view: 0.51,
        delta_dollars: Math.round(spot * 28 * qtyDeb * (dir === 'BEARISH' ? -1 : 1)), theta_per_day_usd: Number((-pxDeb * 100 * qtyDeb / (days * 2.5)).toFixed(2)),
        walk_away_steps: [`Step 1: Post DEBIT LIMIT @ $${pxDeb.toFixed(2)}`],
        caution: acct === 'tfsa' ? 'Spreads are Taxable-only under CRA TFSA rules.' : '',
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
    const rets = (evalData && evalData.returns_260d) || {};
    const avail = entries.filter(([k]) => Array.isArray(rets[k]) && rets[k].length >= 40);
    if (!avail.length) {
      return { available: false, reason: 'Enter symbols from the demo universe (e.g. SPY=5000, QQQ=3000, NVDA=2000, BTC=2000).' };
    }
    const minLen = Math.min(...avail.map(([k]) => rets[k].length));
    const total = avail.reduce((a, [, v]) => a + Number(v), 0);
    const q05 = arr => {
      const s = arr.slice().sort((a, b) => a - b);
      return s[Math.max(0, Math.floor(0.05 * s.length))];
    };
    const ownUsd = {};
    const port5d = [];
    for (let i = 4; i < minLen; i++) {
      let pnl = 0;
      for (const [tk, amt] of avail) {
        const rs = rets[tk].slice(rets[tk].length - minLen);
        let prod = 1;
        for (let j = i - 4; j <= i; j++) prod *= (1 + rs[j]);
        pnl += Number(amt) * (prod - 1);
      }
      port5d.push(pnl);
    }
    for (const [tk, amt] of avail) {
      const rs = rets[tk].slice(rets[tk].length - minLen);
      const w5 = [];
      for (let i = 4; i < minLen; i++) {
        let prod = 1;
        for (let j = i - 4; j <= i; j++) prod *= (1 + rs[j]);
        w5.push(Number(amt) * (prod - 1));
      }
      ownUsd[tk] = Math.round(Math.max(1, -q05(w5)));
    }
    const joint = Math.round(Math.max(1, -q05(port5d)));
    const sumOwn = Object.values(ownUsd).reduce((a, v) => a + v, 0);
    // Top 25% absolute-move weeks as stressed sample
    const stressed = port5d.slice().sort((a, b) => Math.abs(b) - Math.abs(a)).slice(0, Math.max(10, Math.floor(port5d.length * 0.25)));
    const stressVal = Math.round(Math.max(joint, -q05(stressed)));
    const divPct = sumOwn > 0 ? Math.round((1 - joint / sumOwn) * 100) : 0;
    return {
      available: true,
      asof: (window.__DEMO_META && window.__DEMO_META.snapshotDate) || 'snapshot',
      common_sessions: minLen,
      total_usd: Math.round(total),
      holdings: Object.fromEntries(avail.map(([k, v]) => [k, Math.round(Number(v))])),
      own_bad_week_usd: ownUsd,
      joint_bad_week_usd: joint,
      joint_bad_week_pct: joint / total,
      sum_of_own_usd: sumOwn,
      stress_bad_week_usd: stressVal,
      stress_bad_week_pct: stressVal / total,
      text: `Computed live across ${minLen} aligned sessions: diversification cuts the naive sum by ~${Math.max(0, divPct)}%.`,
      stress_text: `In top-quartile volatility weeks, the 1-in-20 loss widens to -$${stressVal.toLocaleString()}.`,
    };
  }

  // ── Live Decide Evaluate Adaptation (/decide/api/evaluate) ───────────────
  function evaluateClient(body, evalData, optData, cryptoData) {
    const sym = String(body.symbol || 'SPY').trim().toUpperCase() || 'SPY';
    const dir = String(body.direction || 'bull').toLowerCase();
    const hDays = Math.max(1, Math.min(365, Number(body.horizon_days || 14)));
    const riskUsd = Math.max(25, Number(body.risk_usd || 150));
    const stopFrac = Math.max(0.005, Math.min(0.50, Number(body.stop_pct || 0.05)));
    const acct = String(body.account_type || 'tfsa').toLowerCase();
    const vehId = body.vehicle_id || null;

    const pre = evalData && evalData.evaluations && evalData.evaluations[sym];
    if (pre) {
      const res = JSON.parse(JSON.stringify(pre));
      const spot = Number(res.spot_px || 100);
      res.direction = dir;
      res.horizon_days = hDays;
      res.account_type = acct;
      if (vehId) res.selected_vehicle_id = vehId;
      const wp = res.gate && res.gate.walk_away_plan;
      if (wp) {
        const stopPx = Number((spot * (dir === 'bear' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
        const tgtFrac = body.target_pct ? Number(body.target_pct) : stopFrac * 2;
        const tgtPx = Number((spot * (dir === 'bear' ? 1 - tgtFrac : 1 + tgtFrac)).toFixed(2));
        wp.invalidation_stop_px = stopPx;
        wp.target_px = tgtPx;
        wp.max_loss_usd = Number(riskUsd.toFixed(2));
        const sh = Number((riskUsd / Math.max(0.01, spot * stopFrac)).toFixed(2));
        wp.ticket_text =
          `=== PAPER ONLY — interactive demo ticket (${acct.toUpperCase()}) ===\n` +
          `Order:      ${dir === 'bear' ? 'SELL' : 'BUY'} ${sh} sh ${sym} (~$${Math.round(sh * spot).toLocaleString()})\n` +
          `Entry Ref:  $${spot.toFixed(2)} · Stop: $${stopPx.toFixed(2)} (${(stopFrac * 100).toFixed(1)}%)\n` +
          `Target:     $${tgtPx.toFixed(2)} · Horizon: ${hDays}d · Max Risk: $${riskUsd.toFixed(0)}`;
      }
      if (res.history_odds && res.history_odds.available) {
        const ho = res.history_odds;
        const annVol = Number((res.gate && res.gate.walk_away_plan && res.gate.walk_away_plan.rv20) || 0.22);
        const sdH = annVol * Math.sqrt(hDays / 252);
        const pTouch = Math.min(0.98, Math.max(0.02, 2 * normCdf(-stopFrac / Math.max(0.005, sdH))));
        ho.trade = ho.trade || {};
        ho.trade.stop_px = Number((spot * (dir === 'bear' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
        ho.trade.p_stop_touched = Number(pTouch.toFixed(3));
        if (ho.sizing) ho.sizing.max_position_usd = Math.round(riskUsd / stopFrac);
      }
      return res;
    }

    // Dynamic fallback for ANY ticker from the 650+ screener or crypto universe!
    const crCoin = cryptoData && cryptoData.coins && cryptoData.coins[sym];
    const scrRow = (optData && optData.discover && optData.discover.screener_rows || []).find(r => r.ticker === sym);
    const isCrypto = Boolean(crCoin) || String(body.asset_class || '').toLowerCase() === 'crypto';
    const spot = Number((crCoin && crCoin.mark_px) || (scrRow && scrRow.spot) || (evalData && evalData.spots && evalData.spots[sym]) || 100);
    const rv20 = Number((crCoin && crCoin.rv20) || (scrRow && scrRow.rv20_pct != null ? scrRow.rv20_pct / 100 : 0.28));
    const stopPx = Number((spot * (dir === 'bear' ? 1 + stopFrac : 1 - stopFrac)).toFixed(2));
    const tgtPx = Number((spot * (dir === 'bear' ? 1 - stopFrac * 2 : 1 + stopFrac * 2)).toFixed(2));
    const sdH = rv20 * Math.sqrt(hDays / (isCrypto ? 365 : 252));
    const qty = Number((riskUsd / Math.max(0.01, spot * stopFrac)).toFixed(2));
    const exitDate = new Date(Date.now() + hDays * 86400000).toISOString().slice(0, 10);
    return {
      symbol: sym,
      asset_class: isCrypto ? 'crypto' : 'equity',
      direction: dir,
      horizon_days: hDays,
      spot_px: spot,
      account_type: acct,
      quote_source: 'theoretical_bs',
      quote_as_of: (window.__DEMO_META && window.__DEMO_META.snapshotDate) || 'snapshot',
      selected_vehicle_id: isCrypto ? 'perp_safe' : 'shares',
      market_win_prob_ref: 0.50,
      market_win_prob_note: 'Theoretical 50% zero-drift baseline',
      gate: {
        verdict: 'PAPER_ONLY',
        pass_count: 3,
        headline: 'Paper only — dynamically computed from archived screener stats (no pre-registered tested edge).',
        checks: [
          { name: 'Cost Wall', status: 'green', headline: 'Bounded theoretical friction', detail: `RV20 ${(rv20 * 100).toFixed(0)}% · 1σ over ${hDays}d ≈ ±${(sdH * 100).toFixed(1)}%.` },
          { name: 'Timing & Liquidity', status: 'amber', headline: 'Archived snapshot demo', detail: 'Use pre-evaluated symbols (SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, XLE) for full archived chain SVI fits.' },
          { name: 'Catalyst & Regime', status: 'green', headline: 'No earnings landmine flagged in snapshot', detail: scrRow ? `Sector ${scrRow.sector_etf} (${scrRow.sector_posture}) · 12-1m ${scrRow.mom_12_1_pct ?? '—'}%.` : 'Archived snapshot data.' },
          { name: 'Max Loss & Account', status: 'green', headline: `Bounded loss ($${riskUsd.toFixed(0)} = ${(riskUsd / 150).toFixed(1)}% of $15k demo)`, detail: `Stop at $${stopPx.toFixed(2)} (${(stopFrac * 100).toFixed(1)}%).` },
          { name: 'Tested Edge', status: 'red', headline: 'No tested edge for arbitrary idea', detail: 'Unproven symbol/direction stays PAPER ONLY by research-ledger rule.' },
        ],
        walk_away_plan: {
          entry_ref_px: spot,
          walk_away_limit_px: Number((spot * (dir === 'bear' ? 0.998 : 1.002)).toFixed(2)),
          invalidation_stop_px: stopPx,
          target_px: tgtPx,
          exit_date: exitDate,
          max_loss_usd: riskUsd,
          rv20: rv20,
          spy_shock_pct: -0.01,
          broker_fee_label: isCrypto ? 'Hyperliquid maker ALO' : 'wealthsimple usd ($0.00/ct)',
          hard_abort_text: 'HARD ABORT: Cancel if not filled within 25 bps of reference.',
          ladder_steps: [
            `1. Step 1 (0-3m): Post ${dir === 'bear' ? 'SELL' : 'BUY'} LIMIT @ $${spot.toFixed(2)}`,
            `2. Step 2 (3-6m): Step at most 8 bps if unfilled`,
            `3. HARD ABORT: Walk away past 25 bps`,
          ],
          ticket_text: `=== PAPER ONLY — ${sym} (${acct.toUpperCase()}) ===\nOrder: ${dir === 'bear' ? 'SELL' : 'BUY'} ${qty} ${sym} @ $${spot.toFixed(2)}\nStop: $${stopPx.toFixed(2)} · Target: $${tgtPx.toFixed(2)} · Exit: ${exitDate}`,
        },
      },
      steelman_redteam: {
        for_side: [
          { text: scrRow ? `12-1m momentum ${scrRow.mom_12_1_pct ?? 'n/a'}% · vs 200d SMA ${scrRow.dist_sma200_pct ?? 'n/a'}%.` : `Archived spot $${spot.toFixed(2)} with ${(rv20 * 100).toFixed(0)}% realized vol.`, source: 'screener', tag: 'trend' },
        ],
        against_side: [
          { text: 'No pre-registered out-of-sample test backs this discretionary setup; stays paper only.', source: 'research_ledger', tag: 'evidence' },
          { text: `A ${(stopFrac * 100).toFixed(1)}% stop faces ~${Math.round(Math.min(0.95, 2 * normCdf(-stopFrac / Math.max(0.005, sdH))) * 100)}% touch probability over ${hDays}d at current vol.`, source: 'vol_model', tag: 'noise' },
        ],
      },
      scenarios: {
        timeframes: ['Day 1', `Day ${Math.max(2, Math.round(hDays / 2))}`, `Day ${hDays}`],
        moves: ['-2σ', '-1σ', 'Flat', '+1σ', '+2σ'],
        vehicles: [
          {
            id: isCrypto ? 'perp_safe' : 'shares',
            name: isCrypto ? `${sym} Perp (2x isolated)` : `${sym} Shares (${qty} sh)`,
            tfsa_legal: !isCrypto && dir !== 'bear',
            max_loss_usd: riskUsd,
            cost_drag_pct: 0.6,
            quote_source: 'theoretical_bs',
            matrix: [-2, -1, 0, 1, 2].map(sig => [0.25, 0.65, 1.0].map(tf => Math.round(qty * spot * (dir === 'bear' ? -1 : 1) * sig * sdH * Math.sqrt(tf)))),
          },
        ],
      },
      analogues: { available: false, reason: 'Full analogue history is pre-computed for flagship tickers (SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, XLE, XLP, LLY).' },
      history_odds: { available: false, reason: 'Select SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, or XLE for full GARCH fan cones.' },
      market_odds: { available: false, unavailable_reason: 'Archived SVI smile fits are loaded for flagship symbols (SPY, QQQ, NVDA, AMD, AAPL, MSFT, XLV, XLE).' },
      labels: [],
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
      const volH = Number((res.regime && res.regime.vol_daily) || 0.03) * Math.sqrt(Number(res.horizon_days || 7));
      const pStop = Math.min(0.99, Math.max(0.01, 2 * normCdf(-stopDist / Math.max(0.005, volH))));
      const pLiq = liqDist != null ? Math.min(0.99, Math.max(0.001, 2 * normCdf(-liqDist / Math.max(0.005, volH)))) : 0;
      const tgtDist = tgtPx ? Math.abs(tgtPx - px) / px : null;
      const fairWin = tgtDist ? stopDist / (stopDist + tgtDist) : null;
      const pWin = fairWin != null ? fairWin * Math.min(0.95, pStop + 0.25) : null;
      const pLoss = pWin != null ? (1 - fairWin) * Math.min(0.95, pStop + 0.25) : null;
      const costMargin = (0.0007 + 0.0003 * Number(res.horizon_days || 7)) * lev;
      res.trade = {
        side, leverage: lev, stop_px: stopPx, target_px: tgtPx, liq_px: liqPx,
        stop_dist: stopDist, p_stop_touched: pStop, p_liq: pLiq,
        liq_before_stop: liqDist != null && liqDist <= stopDist,
        p_win_first: pWin, p_loss_first: pLoss,
        p_neither: pWin != null ? Math.max(0, 1 - pWin - pLoss) : null,
        fair_win_rate: fairWin, cost_on_margin: costMargin,
        ev_on_margin: -costMargin, worst_5pct_on_margin: -Math.min(1, stopDist * lev + costMargin),
      };
    }
    return res;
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
    if (!path.startsWith('/decide/api') && !path.startsWith('/desk/api') && !path.startsWith('/crypto/api')) {
      return _origFetch(url, opts);
    }

    const core = await loadChunk('core');

    // ── /decide/api/* ──
    if (path === '/decide/api/freshness') return jsonReply(core.decide_freshness || {});
    if (path === '/decide/api/calendar') return jsonReply(core.decide_calendar || {});
    if (path === '/decide/api/weather') return jsonReply(core.decide_weather || { lines: [] });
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
        const proc = Math.max(0, Math.min(100, 40 + (body.used_limit ? 20 : 0) + (body.honored_stop ? 20 : 0) + (body.honored_time ? 20 : 0) - (body.chased_fomo ? 25 : 0)));
        j.closed.unshift({
          id: row.id, symbol: row.symbol, direction: row.direction, vehicle: row.vehicle, source: row.source,
          thesis_tag: row.thesis_tag, conviction: row.conviction, mode: 'paper', pnl_usd: pnl,
          r_multiple: Number((pnl / risk).toFixed(2)), process_score_pct: proc,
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

    // ── /desk/api/* ──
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
          broker_ticket: `DEMO TICKET // ${body.ticker || 'SPY'} ${body.strategy || ''} ${body.strikes_label || ''} ${body.expiration || ''}`.trim(),
          ladder: {
            p_mid: mid,
            step1_label: `Step 1 (0-3m): Post LIMIT @ $${mid.toFixed(2)} (mid)`,
            step2_label: `Step 2 (3-6m): Step 25% of half-spread`,
            abort_label: `HARD ABORT: Cancel past k = 0.35`,
          },
          o1_fill_meter: 'Demo mode · Fill logs persist in browser session only',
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
      const row = idx >= 0 ? list.splice(idx, 1)[0] : { ticker: 'SPY', entry_price: 1 };
      setSess('demo-desk-overview', ov);
      const pnl = (Number(row.entry_price || 1) - Number(body.exit_price || 0.5)) * 100;
      return jsonReply({ ok: true, entry_id: body.entry_id, ticker: row.ticker, pnl_usd: pnl, pnl_pct: 50 });
    }
    if (path === '/desk/api/log-fill') {
      const bid = Number(body.bid || 1), ask = Number(body.ask || 1.1), mid = (bid + ask) / 2, half = Math.max(0.005, (ask - bid) / 2);
      const eff = body.fill_price != null ? Number(body.fill_price) : Number(body.limit_posted || mid);
      const k = body.side === 'SELL' ? (mid - eff) / half : (eff - mid) / half;
      return jsonReply({ ok: true, fill_id: Math.floor(100 + Math.random() * 900), realized_k: k, o1_progress_line: 'Logged to browser demo session' });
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
