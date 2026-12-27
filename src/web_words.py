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
@media (max-width: 720px) { .top-fact { white-space: normal; } }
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
""".replace("__WORDS__", json.dumps(WORDS))

__all__ = ["WORDS", "WORDS_CSS", "WORDS_JS"]
