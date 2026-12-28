"""Evaluate, answer first: the verdict, the cost, the move needed and one button to log it on paper. The working folds away below."""
from __future__ import annotations

JS_EVAL_ANSWER = r"""/* ── Evaluate: the answer ──────────────────────────────────────────────── */
const VERDICT = {PROCEED: ['b-green', 'Go'], PAPER_ONLY: ['b-amber', 'Paper only'], RESIZE_OR_SWITCH: ['b-amber', 'Change it first'], WAIT: ['b-amber', 'Wait'], PASS: ['b-red', 'Skip it']};
/* Vehicles the book closes by itself at the stop or exit date (src/decision_hub/journal.py AUTO_EXIT_VEHICLES). */
const CLOSES_ITSELF = ['shares', 'spot_1x', 'hl_perp'];
S.evalOpen = {}; S.evalLogged = null; S.evalLogBusy = false;
const evalVehicle = d => ((d.scenarios && d.scenarios.vehicles) || []).find(v => v.id === d.selected_vehicle_id) || {};
const dayText = iso => { const t = new Date(iso + 'T12:00:00'); return isNaN(t) ? String(iso || '') : t.toLocaleDateString('en-US', {weekday: 'short', month: 'short', day: 'numeric'}); };

function answerFacts(d) {
  const v = evalVehicle(d), wp = d.gate.walk_away_plan, cc = d.cost_check || {}, up = d.direction !== 'bear';
  const own = cc.available && !cc.is_comparison && (cc.rows || []).length;
  const row = own ? ([...cc.rows].reverse().find(r => r.date <= wp.exit_date) || cc.rows[0]) : null;
  const hb = d.hold_break_even || null, coinOpt = d.asset_class === 'crypto' && v.opt_type;
  const cost = own ? cc.trade_cost_usd * (v.contracts || 1) : v.cost_usd, atRisk = ok(wp.max_loss_usd) ? wp.max_loss_usd : v.max_loss_usd;
  /* An option's break-even is the one on the exit day. Without a quote to work that out, it is the one at expiry. */
  const holdMove = coinOpt && v.breakeven_hold_move_frac != null ? (up ? 1 : -1) * v.breakeven_hold_move_frac : null;
  const atExpiry = !!v.opt_type && !row && !hb && !coinOpt;
  const need = hb ? hb.move_frac : row ? row.move_frac : coinOpt ? holdMove : ok(v.breakeven_move_frac) ? (up ? 1 : -1) * Math.abs(v.breakeven_move_frac) : null;
  const flat = hb ? hb.flat_usd : row ? row.flat_usd * (v.contracts || 1) : v.chop_loss_usd, n = hb ? Math.max(1, hb.sessions) : row ? row.sessions : ok(d.hold_sessions) ? Math.max(1, d.hold_sessions) : Math.max(1, Math.round(d.horizon_days * (d.asset_class === 'crypto' ? 1 : 5 / 7)));
  const usual = ok(d.rv20) ? 0.6745 * d.rv20 * Math.sqrt(n / (d.asset_class === 'crypto' ? 365 : 252)) : null;
  const span = `${n} ${d.asset_class === 'crypto' ? '' : 'trading '}day${n === 1 ? '' : 's'}`;
  return {v, need, flat, usual, span, cells: [
    ['It costs', usd(cost, ok(cost) && cost < 10 ? 2 : 0), ok(cost) && atRisk > 0 ? `to get in and out: ${pct(cost / atRisk, 1)} of what you risk` : 'to get in and out'],
    ['You need', ok(need) ? `${need >= 0 ? 'up' : 'down'} ${pct(Math.abs(need), 2)}` : 'more time', ok(need) ? `${atExpiry ? 'by expiry' : `in ${span}`} to break even${ok(usual) && !atExpiry ? `. A usual move is ${pct(usual, 1)}` : ''}` : `no move up to 60% pays in ${span}`],
    ['If nothing happens', susd(flat, 0), `after ${span}`],
    ['You can lose', usd(atRisk, 0), v.opt_type || /option/.test(v.vehicle_kind || v.id || '') ? 'the whole price paid' : `at the stop, ${px(wp.invalidation_stop_px)}`],
    ['Get out by', esc(dayText(wp.exit_date)), `or at ${px(wp.invalidation_stop_px)}, whichever is first`],
  ]};
}
function evalAnswerHtml(d) {
  const g = d.gate, f = answerFacts(d), [cls, word] = VERDICT[g.verdict] || ['b-muted', words(g.verdict)];
  const against = (g.checks || []).filter(c => c.status !== 'green').concat((g.odds_brakes || []).map(b => ({status: b.level, label: words(b.code), headline: b.headline, detail: b.detail})));
  const others = ((d.scenarios && d.scenarios.vehicles) || []).filter(v => v.available && !v.tfsa_blocked && v.id !== d.selected_vehicle_id).slice(0, 4);
  const done = S.evalLogged && S.evalLogged.key === evalKey(d) ? S.evalLogged : null;
  const self = CLOSES_ITSELF.includes(d.selected_vehicle_id);
  const log = done ? `<span class="good">Logged on paper as #${done.id}. ${done.auto ? 'It closes itself at the stop or on the exit date.' : 'You close this one: options have no stored exit price to use.'}</span> <a class="btn" href="/now#tab=positions">See it in the book</a>`
    : d.price_note ? '' : `<button class="btn go" id="b-quick-paper" ${S.evalLogBusy ? 'disabled' : ''}>Log on paper</button><button class="btn" id="b-log-decision">Log with details</button>`;
  return `<div class="c12 box ans">
    <div class="ans-top"><span class="badge ${cls}">${esc(word)}</span><h2>${esc(d.symbol)} ${d.direction === 'bear' ? 'down' : 'up'}, ${esc(String(d.horizon_days))} day${d.horizon_days === 1 ? '' : 's'}: ${esc(f.v.name || d.selected_vehicle_id)}</h2><span class="muted">${px(d.spot_px)}${d.asset_class === 'crypto' ? ' now' : d.spot_as_of ? `, ${d.spot_source === 'option chain' ? 'with the option quotes of' : 'the close of'} ${esc(d.spot_as_of)}` : ''}</span></div>
    ${d.price_note ? `<p class="ans-head bad" role="alert">${esc(d.price_note)}</p>` : ''}
    <p class="ans-head">${esc(g.headline)}</p>
    <div class="ans-facts">${f.cells.map(([k, v, t]) => `<div><span>${k}</span><b>${v}</b><small>${t}</small></div>`).join('')}</div>
    ${against.length ? `<ul class="ans-against">${against.map(c => `<li><b class="${c.status === 'red' ? 'bad' : 'warn'}">${esc(c.headline)}</b><span class="muted">${esc(c.detail)}</span></li>`).join('')}</ul>` : '<p class="good">Every check passed.</p>'}
    <div class="ans-acts">${log}${d.asset_class === 'equity' && d.quote_source !== 'live_cboe' ? '<button class="btn" id="b-live-quote" title="Ask CBOE for today’s quotes and check again">Use live quotes</button>' : ''}<span class="err" id="ans-err" role="alert"></span></div>
    <p class="muted" style="font-size:12px;margin:8px 0 0">${self ? 'On paper, this closes itself at the stop or on the exit date.' : 'On paper, you close options yourself; the front page reminds you.'} ${d.quote_as_of ? `Option quote ${esc(String(d.quote_as_of).slice(0, 10))}.` : ''} Nothing here says which way the price will go.</p>
    ${others.length ? `<div class="ans-others"><span class="muted">Same idea with</span>${others.map(v => `<button class="btn" data-veh="${esc(v.id)}">${esc(v.name)}</button>`).join('')}</div>` : ''}
  </div>`;
}
/* One fold per topic; what you open stays open for the next idea. */
function evalFold(key, title, note, inner) {
  return inner ? `<details class="c12 ev-fold" data-fold="${key}"${S.evalOpen[key] ? ' open' : ''}><summary><b>${title}</b><span class="muted">${note}</span></summary><div class="grid">${inner}</div></details>` : '';
}
const evalKey = d => [d.symbol, d.direction, d.selected_vehicle_id, d.horizon_days, d.asof_ms].join('|');

/* The journal row for an evaluated idea; `v` holds what the form changed, if a form was used. */
function journalBody(d, v) {
  const wp = d.gate.walk_away_plan, os = _oddsSnapshot(d), tctx = S.evalThesisCtx || {}, num0 = x => x === undefined || x === null || x === '' ? null : +x;
  return {
    asset_class: d.asset_class, symbol: d.symbol, direction: d.direction, vehicle: d.selected_vehicle_id,
    source: v.source || S.evalReq.source || 'my_idea', signal_id: S.evalReq.signal_id || null, thesis_tag: v.thesis_tag || _defaultThesisTag(d), thesis_type: v.thesis_type || tctx.thesis_type || null,
    conviction: +(v.conviction || 2), thesis: v.thesis,
    invalidation_note: v.invalidation_note || tctx.invalidation_note || null, counter_thesis: v.counter_thesis || tctx.counter_thesis || null,
    regime_at_entry: tctx.regime_at_entry || (S.theses && S.theses.regime && S.theses.regime.posture) || null, catalyst_trigger: tctx.catalyst_trigger || null,
    entry_px: num0(v.entry_px) || d.spot_px, stop_px: num0(v.stop_px) || wp.invalidation_stop_px, target_px: num0(v.target_px) || wp.target_px, exit_date: v.exit_date || wp.exit_date,
    max_risk_usd: num0(v.max_risk_usd) || wp.max_loss_usd, mode: v.mode || 'paper', gate_verdict: d.gate.verdict, gate_pass_count: d.gate.pass_count,
    user_win_prob: v.user_win_pct ? (+v.user_win_pct / 100) : null, market_win_prob: d.market_win_prob_ref,
    odds_p_stop: os.pStop, odds_p_target_first: os.pTgt, odds_bad_week_pct: os.bw, odds_book_marginal_usd: os.mBook, odds_market_vs_model: os.mvm
  };
}
async function quickPaperLog() {
  const d = S.evalRes; if (!d || S.evalLogBusy) return;
  const wp = d.gate.walk_away_plan, ctx = (S.evalThesisCtx || {}).catalyst_trigger;
  const thesis = (ctx ? ctx + '. ' : '') + d.symbol + ` ${d.direction === 'bear' ? 'falls' : 'rises'} within ${d.horizon_days} days, held as ${evalVehicle(d).name || words(d.selected_vehicle_id)}; out at ${px(wp.invalidation_stop_px)} or on ${wp.exit_date}.`;
  S.evalLogBusy = true; $('b-quick-paper').disabled = true;
  try {
    const r = await api('journal/log', journalBody(d, {mode: 'paper', thesis}));
    S.evalLogged = {key: evalKey(d), id: r.id, auto: !!(r.row && r.row.auto_exit)};
    S.evalLogBusy = false; showHudToast(`Logged on paper as #${r.id}`, 'good'); paintEvalResult();
  } catch (err) { S.evalLogBusy = false; $('b-quick-paper').disabled = false; $('ans-err').textContent = err.message; }
}
document.addEventListener('toggle', e => {
  const k = e.target.dataset && e.target.dataset.fold;
  if (k) { S.evalOpen[k] = e.target.open; if (e.target.open) requestAnimationFrame(fitFans); }
}, true);
"""

EVAL_ANSWER_CSS = """
.ans-top { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.ans-top h2 { margin:0; font-size:19px; }
.ans-head { font-size:14.5px; color:var(--strong); margin:8px 0 12px; line-height:1.5; }
.ans-facts { display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); border:1px solid var(--line); border-radius:6px; overflow:hidden; }
.ans-facts > div { padding:11px 13px; border-right:1px solid var(--line); background:var(--bg); display:flex; flex-direction:column; gap:2px; }
.ans-facts > div:last-child { border-right:0; }
.ans-facts span { font-size:12px; color:var(--muted); }
.ans-facts b { font-size:18px; color:var(--strong); }
.ans-facts small { font-size:12px; color:var(--muted); line-height:1.4; }
.ans-against { list-style:none; margin:14px 0 0; padding:0; display:grid; gap:8px; }
.ans-against li { display:grid; gap:2px; font-size:13px; line-height:1.45; }
.ans-acts { display:flex; gap:8px; align-items:center; flex-wrap:wrap; margin-top:14px; }
.ans-others { display:flex; gap:6px; align-items:center; flex-wrap:wrap; margin-top:12px; padding-top:12px; border-top:1px solid var(--line); font-size:12.5px; }
.ev-fold > summary { cursor:pointer; padding:11px 14px; border:1px solid var(--line); border-radius:6px; background:var(--panel); display:flex; gap:10px; align-items:baseline; flex-wrap:wrap; }
.ev-fold > summary::before { content:"+"; color:var(--amber); font-weight:700; width:10px; }
.ev-fold[open] > summary::before { content:"-"; }
.ev-fold > .grid { margin-top:12px; }
"""

__all__ = ["JS_EVAL_ANSWER", "EVAL_ANSWER_CSS"]
