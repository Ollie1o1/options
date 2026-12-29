"""Plain words for the codes the engines use, for every web page.

The engines name states for programs (`EXEC_AFTER_HOURS_INDICATIVE`, `TREND_ELEVATED_VOL`). A page never prints one: it
asks `plainWord(code)`, and a code with no entry here still comes out as readable words. Facts at the top of a page are
drawn by `factHtml` or filled by `setFact`: a quiet name, a clear value, and colour only where something is off or good.
"""
from __future__ import annotations

import json
from typing import Dict

WORDS: Dict[str, str] = {
    # when options can be traded
    "EXEC_AFTER_HOURS_INDICATIVE": "Closed", "AFTER_HOURS": "Closed",
    "EXEC_OPEN_WIDE_WAIT_1130": "Open, option spreads wide until 11:30", "OPEN_WIDE": "Open, option spreads wide until 11:30",
    "EXEC_1400_CHECK_FOMC": "Open, check for a Fed release at 14:00", "FED_1400_WINDOW": "Open, check for a Fed release at 14:00",
    "OPTIMAL_OPRA_WINDOW": "Open, best time for option orders", "NORMAL_RTH": "Open", "UNKNOWN": "Not known",
    # the backdrop
    "RISK_ON": "On", "RISK_OFF": "Off", "NEUTRAL": "Neutral",
    "RISK_ON_QUIET": "Calm, trend up", "TREND_ELEVATED_VOL": "Trend up, volatile", "EVENT_SHOCK_BACKWARDATION": "Event shock",
    "MACRO_HEADWIND_DEFENSIVE": "Economic headwind", "MIXED_NEUTRAL": "Mixed",
    # risk across all books, and the core sleeve's stop rule
    "HOT": "over the limit", "ELEVATED": "near the limit", "NORMAL": "within the limit", "COOL": "well within the limit",
    "OK": "OK", "WAITING": "Waiting", "PAUSE": "Paused", "REVIEW": "Needs a review",
    # dated events
    "NFP": "Jobs report", "CPI": "Inflation (CPI)", "PCE": "Inflation (PCE)", "FOMC": "Fed decision", "GDP": "GDP",
}

# Codes as they appear inside sentences, tables and tags. Kept apart from WORDS, whose answers complete a named fact
# ("Risk appetite: On"). A code with an underscore that is not listed is written out in lower case.
SCREEN_WORDS: Dict[str, str] = {
    "RISK_ON": "Risk on", "RISK_OFF": "Risk off", "EXEC_AFTER_HOURS_INDICATIVE": "Market closed", "AFTER_HOURS": "After hours",
    "TAXABLE_ONLY": "Taxable account only", "LIMIT_ONLY_NO_MKT": "Limit orders only", "OPTIMAL_OPRA_WINDOW": "Best time for option orders",
    "TESTED_ON_SPY_ONLY": "Tested on SPY only", "DECISION_HUB_PICKS": "Ideas picks, forward",
    "STUDY5A_11YR_CLOSED": "Failed an 11-year test", "VM_OUTLOOK_TOP3": "Core sleeve", "VM_OUTLOOK": "Core sleeve",
    "FAVOR_SEC": "Strong sector", "NEAR_52W_HIGH": "Near 52-week high", "BELOW_200D": "Below 200-day average",
    "HOT_FLOW": "Unusual flow", "NEAR_PULLBACK": "Near a pullback", "GAP_ALERT": "Gap in the data",
    "NOT_CONFIGURED": "Not set up", "NOT_SET_UP": "Not set up", "WAITING_DATA": "Waiting for data",
    "SAFE_INVESTOR": "Trades like an investor", "WATCH_CADENCE": "Trading often", "HIGH_TURNOVER_RISK": "Trading very often",
    "BULL_FLOW_SHARES": "Bullish flow, shares", "LOW_SHORT_VOL_ACCUM": "Low short volume", "HIGH_SHORT_VOL": "High short volume",
    "GUIDANCE_8K": "Guidance (8-K)", "GUIDANCE_RAISE_8K": "Raised guidance (8-K)", "GUIDANCE_CUT_8K": "Cut guidance (8-K)",
    "SUPPLY_CHAIN_10K": "Supply chain (10-K)", "SPINOFF_FORM10": "Spin-off (Form 10)", "ACTIVIST_13D": "Activist stake (13D)",
    "CRASH_SMIRK_AVOID": "Crash protection is dear, avoid",
    "RESTATEMENT_8K_402": "Accounting restatement (8-K 4.02)", "AUDITOR_CHANGE_8K_401": "Auditor change (8-K 4.01)",
    "EXEC_DEPARTURE_8K_502": "CEO/CFO departure (8-K 5.02)", "DILUTION_424B5": "Equity offering / ATM dilution (424B5)",
    "SHELF_S3": "Shelf registration (S-3)", "FORM_144_SALE": "Proposed insider sale (Form 144)",
    "MERGER_ARB_DEAL": "Active merger / tender offer", "C_SUITE_BUY": "CEO/CFO open-market buy",
    "CLUSTER_OPP": "Opportunistic insider cluster", "NOTABLE_EXEC": "Notable executive buy",
    "EXERCISE_HOLD": "Option exercise and hold", "HTB_IMPLIED_BORROW": "Hard to borrow (option-implied)",
    "CALL_SKEW_SURGE": "Sudden call skew surge", "PUT_SMIRK_SURGE": "Sudden downside put skew surge",
    "TERM_INVERT_NON_EARNINGS": "Front-month vol spike (no earnings)",
    "LARGE_GOV_CONTRACT": "Large federal contract award",
    "CROWDED_HF_RISK": "Hedge-fund crowding risk (13F)",
    "SUPERINVESTOR_DISCOUNT": "Below superinvestor entry avg (13F)",
    "SUPERINVESTOR_HOLD": "Held by tracked superinvestor (13F)",
    "SUPPLY_CHAIN_LEAD_BULL": "Customer surged, supplier lagging",
    "SUPPLY_CHAIN_LEAD_BEAR": "Customer dropped, supplier lagging",
    "CONGRESS_CLUSTER": "Congressional purchase cluster",
    "PEAD_AND_REVISIONS": "Earnings drift and revisions", "SCREENER_POP_FORWARD": "Screener win chance, forward",
    "UNCHECKED": "Not checked", "UNTESTED": "Not tested", "VALIDATED": "Passed its test", "PROVEN": "Tested",
    "CONTEXT": "Context only", "COLLECTING": "Collecting data", "PAPER ONLY": "Paper only", "DESCRIPTIVE": "Describes only",
    # what history found at a price level (crypto Levels, Coin page)
    "DRAW": "Reached more often", "BREAKS": "Breaks more often", "LEAD": "Promising", "FAILED": "Failed its test",
}

# Codes the engines write in lower case. Only these: any other word_with_underscores may be a file, a command or a field.
LOWER_WORDS: Dict[str, str] = {
    "no_receipt": "no record", "never_scheduled": "never ran", "skipped_job": "skipped job", "provider_failure": "data provider failed",
    "missing_stock_prices": "missing stock prices", "unusable_exit_quote": "no usable exit quote", "stale_running": "stopped part-way",
    "caught_up": "caught up late", "window_closed": "evening window missed", "vol_managed_outlook": "core sleeve rotation", "equity_pullback": "uptrend pullback",
    "etf_wide_spread": "ETF wide spread", "cross_asset_diversifier": "cross-asset diversifier",
    "covered_call_holdings": "covered calls on holdings",
}

# Phrases the engines shout in the middle of a sentence.
SCREEN_PHRASES: Dict[str, str] = {
    "SELECTIVE GREEN LIGHT": "Go ahead, selectively", "HEALTHY UPTREND": "Healthy uptrend", "HARD ABORT": "Give up",
    "TOO NARROW": "too narrow", "MODERATE COUPLING": "moderately linked", "LOW SHORT VOL ACCUM": "low short volume",
    "HIGH SHORT VOL": "high short volume", "PAPER ONLY": "paper only", "BUY LIMIT": "buy limit", "SELL LIMIT": "sell limit",
    "lean SHORT": "leans short", "lean LONG": "leans long", "lean NEUTRAL": "leans neither way",
}

WORDS_CSS = r"""
/* ── Facts at the top of a page: a quiet name, a clear value ── */
.top-fact { display: inline-flex; align-items: baseline; gap: 6px; font-size: 12.5px; white-space: nowrap; color: var(--ink); }
.top-fact[hidden] { display: none; }
.top-fact small { color: var(--muted); font-size: 12px; font-weight: 500; }
.top-fact b { color: var(--strong); font-weight: 600; font-variant-numeric: tabular-nums; }
.top-fact b.good { color: var(--good); } .top-fact b.warn { color: var(--warn); } .top-fact b.bad { color: var(--bad); }
.top-fact.clickable { cursor: pointer; }
.top-fact.clickable:hover b { text-decoration: underline; text-underline-offset: 3px; }
.ctx-row.top-facts { align-items: baseline; gap: 6px 22px; }
.up-badge { font-family: var(--font-ui); letter-spacing: 0; text-transform: none; }
@media (max-width: 720px) { .top-fact { white-space: normal; } #weather-bar { white-space: normal; } #weather-bar > * { flex-shrink: 1; } }
"""

WORDS_JS = r"""
// ---- plain words for codes (src/web_words.py) ----
const WORDS = __WORDS__;
function plainWord(code) {
  const c = String(code == null ? '' : code).trim();
  if (WORDS[c]) return WORDS[c];
  if (!/^[A-Z0-9_]+$/.test(c) || !/_|[A-Z]{5}/.test(c)) return c;
  const s = c.replace(/_/g, ' ').toLowerCase();
  return s.charAt(0).toUpperCase() + s.slice(1);
}
/* '2026-12-24' as 'Dec 24'. Anything that is not a date comes back as it was. */
function plainDay(iso) {
  const s = String(iso || '').slice(0, 10);
  return /^\d{4}-\d\d-\d\d$/.test(s) ? new Date(s + 'T00:00:00Z').toLocaleDateString('en-US', {month: 'short', day: 'numeric', timeZone: 'UTC'}) : String(iso || '');
}
const plainDays = n => +n <= 0 ? 'today' : +n === 1 ? 'tomorrow' : 'in ' + n + ' days';
/* 'NFP 2027-01-08 (12d)' as 'Jobs report in 12 days (Jan 8)'. */
function plainEvent(text) {
  const m = /^(\S+)\s+(\d{4}-\d\d-\d\d)\s+\((\d+)d\)$/.exec(String(text || ''));
  return m ? plainWord(m[1]) + ' ' + plainDays(+m[3]) + ' (' + plainDay(m[2]) + ')' : String(text || '');
}
/* Risk in every open position against the limit. */
function heatText(h) {
  const n = v => typeof v === 'number' && isFinite(v);
  return 'All risk ' + (n(h && h.combined_heat_pct) ? h.combined_heat_pct.toFixed(1) : '0.0') + '%, limit ' + (n(h && h.cap_pct) ? Math.round(h.cap_pct) : 10) + '%';
}
function setFact(id, text, tone, title) {
  const el = document.getElementById(id);
  if (!el) return;
  el.textContent = text;
  el.className = tone || '';
  if (title) (el.parentElement || el).title = title;
}
const _wEsc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => '&#' + c.charCodeAt(0) + ';');
const factHtml = (name, value, tone, title) =>
  `<span class="top-fact"${title ? ` title="${_wEsc(title)}"` : ''}><small>${_wEsc(name)}</small><b class="${tone || ''}">${_wEsc(value)}</b></span>`;
/* Engine codes inside a text: every CODE_LIKE_THIS, and [TAGS] after a sentence. `tag` is a small label on its own, where
   a single word in capitals is a code too. Files (RESULT_..., PREREG_...) keep their names; so does anything of five
   letters or fewer, which may be a ticker. */
const SCREEN_WORDS = __SCREEN__;
const LOWER_WORDS = __LOWER__;
const SCREEN_PHRASES = Object.entries(__PHRASES__);
const SMALL_WORDS = new Set('OVER UNDER WIDTH FOR TO ROOM CHEAP FAIR RICH POST DRIFT WEAK EDGE TIGHT SKEW ENTRY EXIT EXITS STOP STOPS AND OR NOT NO ONLY PAPER BULL BEAR PUT PUTS CALL CALLS LONG SHORT VOL TREND SHOCK SIGN TOO PERP SPOT FLOW BOOK WALL PIN CALM EST CLEAR HIGH LOW WAIT OPEN CASH BUY SELL HOLD LIVE WARN GOOD FRESH STALE FULL HALF SIZE RISK DATA TEST AVOID WATCH READY LEAD NEXT DONE EARLY LATE FLAT MIXED CHECK EVENT TODAY PASS FAIL ACTIVE WIDE TIME DUE IN STACK LENS MOVE COIL CORE CLEAN STUDY PRE PICKS TOP SETUP CURVE ZERO LEAK MODE LOCKED RULE RULES FILL FILLS ALERT FLAGS LIMIT HEAT PAUSE QUIET CLOSE GUARD LOWER WING WINGS NONE NEED NEEDS STAY KEEP SKIP SAFE FROM WITH INTO WHEN THAN THAT THIS YOUR MORE LESS MOST BEST WORST SAME BOTH EACH SOME USED MADE HELD PAID LOST GAIN LOSS DAYS WEEK YEAR SOON PAST LAST LEFT BACK'.split(' '));
const PHRASE_WORDS = new Set('COST ALL NOW DAY ON OF IN AT BY AS IS BE DO IF IT UP NEW OLD OUT OFF SET USE RUN'.split(' '));
const _wLow = s => s.charAt(0) + s.slice(1).toLowerCase();
function wordsIn(text, tag) {
  let s = String(text);
  if (s.includes('_')) s = s.replace(/(?<![\w./-])[a-z]+(?:_[a-z]+)+(?![\w./(-])/g, c => LOWER_WORDS[c] || c);
  if (!/[A-Z]{3}|[A-Z]_[A-Z0-9]/.test(s)) return s;
  s = s.replace(/\[(CONTEXT|UNCHECKED|UNTESTED|VALIDATED|TESTED|PROVEN|PROMISING|COLLECTING)\]/g, (m, c) => '(' + (SCREEN_WORDS[c] || c).toLowerCase() + ')');
  s = s.replace(/TEST O1 FILLS (\d+)\/(\d+) \(\d+ att\) · med k (\S+) \/ mean k \S+ \(target ≤ ([\d.]+)\)(?: · [A-Z]+)?/, (m, n, of, k, t) => `O1 real fills: ${n} of ${of}${k === '—' ? '' : ', typical k ' + k}. Aim for k at most ${t}`);
  s = s.replace(/\bWING_([\d.]+)PCT_NOT_5\b/g, 'Wing $1% wide, not 5%');
  s = s.replace(/\b(?!(?:RESULT|PREREG|AMENDMENT|DECISION_RULE|HANDOFF)_)[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b(?!\.)/g, c => SCREEN_WORDS[c] || _wLow(c.replace(/_/g, ' ')));
  s = s.replace(/\bFAILED (?=(?:its|their|a|the|at)\b)/g, 'failed ');
  if (/[a-z]/.test(s)) {
    s = s.replace(/\bFAILED\b/g, 'failed its test');
    for (const [a, b] of SCREEN_PHRASES) if (s.includes(a)) s = s.split(a).join(b);
  }
  if (!tag && (/[a-z]/.test(s) || !/[A-Z]{6}/.test(s))) return s;      // a heading or label wholly in capitals counts as one
  return s.split(' · ').map(part => {
    const t = part.trim();
    const known = SCREEN_WORDS[t] || WORDS[t.replace(/ /g, '_')];
    if (known) return part.replace(t, known);
    if (/[a-z]/.test(t)) return part;
    const isPhrase = /[ -]/.test(t);
    const low = part.replace(/\b[A-Z]+\b/g, c => c.length > 5 || SMALL_WORDS.has(c) || (isPhrase && PHRASE_WORDS.has(c)) ? c.toLowerCase() : c), i = low.search(/[a-z]/i);
    return i < 0 ? low : low.slice(0, i) + low.charAt(i).toUpperCase() + low.slice(i + 1);
  }).join(' · ');
}
(function _plainScreen() {
  if (typeof MutationObserver === 'undefined' || typeof NodeFilter === 'undefined' || !document.body) return;
  const isTag = p => /(^|\s)(pill|badge|sig-pill|ev-tag|tag|tier)(\s|$)/.test(p.className || '');
  const one = n => {
    const p = n.parentElement;
    if (!p || p.closest('script,style,code,pre,textarea,[data-raw],[contenteditable],.pc-read,#hud-tip,#tip')) return;
    const w = wordsIn(n.data, isTag(p));
    if (w !== n.data) n.data = w;
    if (!/`[^`]+`/.test(w)) return;
    const f = document.createDocumentFragment();                          // `a command` is set as one
    w.split(/`([^`]+)`/).forEach((t, i) => { if (!t) return; const e = i % 2 ? document.createElement('code') : null; if (e) e.textContent = t; f.append(e || t); });
    n.replaceWith(f);
  };
  const all = root => {
    if (root.nodeType === 3) return one(root);
    if (root.nodeType !== 1) return;
    const it = document.createTreeWalker(root, NodeFilter.SHOW_TEXT), found = [];
    for (let n = it.nextNode(); n; n = it.nextNode()) found.push(n);       // first the list: a changed text ends the walk
    found.forEach(one);
  };
  all(document.body);
  /* Runs before the browser draws, so a code is never seen. */
  new MutationObserver(list => list.forEach(m => m.type === 'characterData' ? one(m.target) : m.addedNodes.forEach(all)))
    .observe(document.body, { childList: true, characterData: true, subtree: true });
})();
""".replace("__WORDS__", json.dumps(WORDS)).replace("__SCREEN__", json.dumps(SCREEN_WORDS)).replace("__LOWER__", json.dumps(LOWER_WORDS)).replace("__PHRASES__", json.dumps(SCREEN_PHRASES))

__all__ = ["LOWER_WORDS", "SCREEN_PHRASES", "SCREEN_WORDS", "WORDS", "WORDS_CSS", "WORDS_JS"]
