"""One map of every web screen, and the navigation every page draws from it.

The web app grew to 23 tabs over three pages, each with its own tab bar. This map puts them in five sections, in the
order a day goes: what needs me now, find an idea, check it, manage it, learn from it. A page shows the section bar and
the tabs of the current section; tabs that live on another page are ordinary links, so old addresses keep working.
"""
from __future__ import annotations

import html
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple

SECTIONS: Tuple[Tuple[str, str, str], ...] = (
    ("now", "Now", "What needs you, and today's answer for stocks and crypto"),
    ("ideas", "Ideas", "Find something to look at"),
    ("evaluate", "Evaluate", "Check one idea before buying it"),
    ("book", "Book", "Everything open, and how past decisions went"),
    ("research", "Research", "Running studies and practice"),
)
GROUPS: Dict[str, str] = {"both": "", "stocks": "Stocks & options", "crypto": "Crypto"}
PAGE_PATH: Dict[str, str] = {"now": "/now", "decide": "/decide", "desk": "/desk", "crypto": "/crypto"}


@dataclass(frozen=True)
class NavTab:
    section: str
    group: str
    page: str
    tab: str
    label: str
    hint: str

    @property
    def href(self) -> str:
        return f"{PAGE_PATH[self.page]}#tab={self.tab}"


TABS: Tuple[NavTab, ...] = (
    NavTab("now", "both", "now", "now", "Now", "Alerts, today's answers and what changed"),
    NavTab("now", "stocks", "desk", "today", "Stocks today", "The core sleeve's orders and today's stock and option ideas"),
    NavTab("now", "stocks", "desk", "ritual", "Morning check", "The five-step check before the open"),
    NavTab("now", "crypto", "crypto", "desk", "Crypto today", "The BTC and ETH trend answer and the market scan"),
    NavTab("ideas", "both", "decide", "finder", "Find for me", "Three tiers of ideas, by how well each was tested"),
    NavTab("ideas", "both", "decide", "thesis", "News & catalysts", "Events and what they could move"),
    NavTab("ideas", "stocks", "desk", "costs", "Cheapest options", "Contracts ranked by the move that covers their cost"),
    NavTab("ideas", "stocks", "desk", "options", "Option scans", "Spreads, covered calls and full chains"),
    NavTab("ideas", "stocks", "desk", "discover", "Discover 800+", "Screens over every tracked stock"),
    NavTab("ideas", "stocks", "desk", "sectors", "Sectors", "Which sectors lead and which are turning"),
    NavTab("ideas", "stocks", "desk", "alpha", "Skew & filings", "Option skew, dealer gamma, macro and SEC filings"),
    NavTab("ideas", "crypto", "crypto", "signals", "Signals", "Setups found by the scanners, with their test results"),
    NavTab("ideas", "crypto", "crypto", "carry", "Carry & options", "Funding, basis and Deribit volatility"),
    NavTab("evaluate", "both", "decide", "evaluate", "Check an idea", "Cost, move needed and the plan for one trade"),
    NavTab("evaluate", "stocks", "desk", "card", "Ticker card", "Everything known about one stock"),
    NavTab("evaluate", "stocks", "desk", "sandbox", "Payoff", "What a structure pays at each price"),
    NavTab("evaluate", "crypto", "crypto", "coin", "Coin page", "Chart, levels, odds and trade card for one coin"),
    NavTab("evaluate", "crypto", "crypto", "levels", "Levels", "Liquidations, key levels and the trade card"),
    NavTab("evaluate", "crypto", "crypto", "odds", "Odds", "How far a coin usually moves in 7 days"),
    NavTab("evaluate", "crypto", "crypto", "trade", "Trade lab", "Size, fees and funding for one crypto trade"),
    NavTab("book", "both", "now", "positions", "All positions", "Every open trade in one list"),
    NavTab("book", "both", "decide", "scorecard", "Journal & score", "Your decisions, and how well the plan was followed"),
    NavTab("book", "stocks", "desk", "book", "Picks & trades", "Sleeve, picks, options and closed trades"),
    NavTab("book", "crypto", "crypto", "book", "Paper & wallet", "Crypto paper positions and settings"),
    NavTab("research", "stocks", "desk", "lab", "Studies", "Running studies, their dates and data health"),
    NavTab("research", "crypto", "crypto", "lab", "Crypto lab", "What each playbook's test found"),
    NavTab("research", "crypto", "crypto", "replay", "Replay", "Practise on past charts"),
)


def section_tabs(section: str) -> List[NavTab]:
    return [t for t in TABS if t.section == section]


def page_tabs(page: str) -> List[NavTab]:
    return [t for t in TABS if t.page == page]


def sections_html(current_page: str = "") -> str:
    """The section bar. The guide is a sixth link; the page's script marks the current section."""
    links = "".join(
        f'<a href="{section_tabs(key)[0].href}" data-navsec="{key}" title="{html.escape(hint)} (press {i})">{label}</a>'
        for i, (key, label, hint) in enumerate(SECTIONS, start=1))
    part = {"crypto": "crypto", "desk": "stocks"}.get(current_page, "decide")
    guide = ('<span aria-current="page">Guide</span>' if current_page == "guide"
             else f'<a href="/guide#{part}" title="How each screen works (press g)">Guide</a>')
    return f'<nav class="switch" aria-label="Sections">{links}{guide}</nav>'


def tabs_html(page: str, *, onclick: str = "") -> str:
    """Every tab of every section. This page's own are buttons (`onclick` is a template with {tab}), the rest links."""
    out: List[str] = []
    for key, _label, _hint in SECTIONS:
        group = "both"
        for t in section_tabs(key):
            if t.group != group:
                group = t.group
                out.append(f'<span class="tab-group" data-sec="{key}" hidden>{html.escape(GROUPS[group])}</span>')
            title = html.escape(t.hint)
            if t.page == page:
                click = f' onclick="{onclick.format(tab=t.tab)}"' if onclick else ""
                out.append(f'<button role="tab" data-tab="{t.tab}" data-sec="{key}" title="{title}"{click} hidden>'
                           f'{html.escape(t.label)}</button>')
            else:
                out.append(f'<a role="tab" href="{t.href}" data-sec="{key}" title="{title}" hidden>{html.escape(t.label)}</a>')
    return (f'<nav class="tabs" role="tablist" id="tabs" aria-label="Screens in this section">{"".join(out)}</nav>'
            '<div id="data-strip" role="status" aria-live="polite"></div>')


def with_nav(shell: str, page: str, *, onclick: str = "") -> str:
    """Fill a page shell's two navigation placeholders."""
    return shell.replace("<!--NAV_SECTIONS-->", sections_html(page)).replace("<!--NAV_TABS-->", tabs_html(page, onclick=onclick))


NAV_CSS = r"""
.switch a[aria-current="page"], .switch a[aria-current="page"]:hover { background: var(--amber); color: var(--on-amber); font-weight: 700; }
nav.tabs a {
  padding: 8px 12px; font-size: 12.5px; font-weight: 500; color: var(--muted); text-decoration: none; white-space: nowrap;
  flex-shrink: 0; border-bottom: 2px solid transparent;
}
nav.tabs a:hover { color: var(--strong); }
nav.tabs [hidden] { display: none; }
.tab-group { font-size: 11.5px; color: var(--muted); padding: 0 6px 0 14px; margin-left: 8px; border-left: 1px solid var(--line); white-space: nowrap; flex-shrink: 0; opacity: .8; }
#data-strip:empty { display: none; }
.ds-row { display: flex; align-items: center; gap: 6px 10px; flex-wrap: wrap; padding: 8px 16px; font-size: 12.5px; line-height: 1.4;
  border-top: 1px solid var(--line); border-left: 4px solid var(--warn); color: var(--ink); }
.ds-row b { color: var(--strong); }
.ds-row > span { flex: 1 1 320px; min-width: 0; }
.ds-row.ds-act { border-left-color: var(--bad); background: color-mix(in srgb, var(--bad-fill) 30%, var(--panel)); }
.ds-row.ds-run { border-left-color: var(--amber); }
.ds-row.ds-done { border-left-color: var(--good); }
.ds-row small { color: var(--muted); font-size: 11.5px; }
@media (max-width: 720px) {
  .bar { padding: 6px 10px; gap: 6px; min-height: 0; }
  .bar .brand, #b-density, #b-cmd, .bar .hide-phone { display: none; }
  .switch { order: 1; flex: 1 1 100%; justify-content: space-between; }
  .switch a, .switch span { flex: 1 1 auto; text-align: center; padding: 7px 4px; font-size: 13px; }
  .bar .right { order: 2; flex: 1 1 auto; justify-content: flex-end; }
  .bar .up-badge { order: 2; }
  nav.tabs { padding: 0 6px; }
  nav.tabs button, nav.tabs a { padding: 10px 10px; font-size: 13px; }
  .ctx-row { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; white-space: nowrap; }
  .ctx-row > * { flex-shrink: 0; }
}
"""

# Shared by every page: which section is open, and the keys 1-5 and [ ] to move around.
NAV_JS = r"""
function syncNav(tab) {
  const nav = document.getElementById('tabs');
  if (!nav || !nav.querySelectorAll) return;
  const own = [...nav.querySelectorAll('button[data-sec]')].find(b => b.dataset.tab === tab);
  if (!own) return;
  const sec = own.dataset.sec;
  nav.querySelectorAll('[data-sec]').forEach(el => { el.hidden = el.dataset.sec !== sec; });
  document.querySelectorAll('[data-navsec]').forEach(a => {
    if (a.dataset.navsec === sec) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  if (own.offsetLeft + own.offsetWidth > nav.clientWidth) nav.scrollLeft = own.offsetLeft - 40;
}
function navParams() { return new URLSearchParams((location.hash || '').replace(/^#/, '')); }
function rememberTab(tab) {
  if (navParams().get('tab') === tab) return;
  try { history.replaceState(null, '', location.pathname + location.search + '#tab=' + tab); } catch {}
}
function navKey(e) {
  const secs = [...document.querySelectorAll('[data-navsec]')];
  if (/^[1-9]$/.test(e.key)) { const a = secs[+e.key - 1]; if (a) a.click(); return true; }
  if (e.key === '[' || e.key === ']') {
    const nav = document.getElementById('tabs');
    const open = nav ? [...nav.querySelectorAll('[role="tab"][data-sec]')].filter(el => !el.hidden) : [];
    const at = open.findIndex(el => el.getAttribute('aria-selected') === 'true');
    const next = open[at + (e.key === ']' ? 1 : -1)];
    if (next) next.click();
    return true;
  }
  if (e.key === 'n') { location.href = '/now'; return true; }
  return false;
}
"""

NAV_JS += r"""
const NAV_SCREENS = __NAV_SCREENS__;
function navMatches(q) {
  const s = String(q || '').trim().toLowerCase();
  if (!s) return [];
  return NAV_SCREENS.filter(n => n.name.toLowerCase().includes(s) || n.hint.toLowerCase().includes(s));
}
/* A screen's exact name in any command box opens it, on whichever page it lives. */
function navOpen(q) {
  const s = String(q || '').trim().toLowerCase();
  const hit = NAV_SCREENS.find(n => n.name.toLowerCase() === s);
  if (hit) location.href = hit.href;
  return !!hit;
}

/* What needs a refresh before this page can be trusted (src/data_status.py), under the tabs of every page. */
const DS = {data: null, stamp: null, failed: false, mine: {}, note: null};
const DS_POST = {
  prices: ['/desk/api/update-prices', {expand: false}, 'Stock prices'],
  options: ['/desk/api/alpha/refresh', {chain_limit: 60, include_hotlist: true}, 'Options data'],
  scan: ['/crypto/api/refresh', {}, 'Crypto scan'],
};
const dsEsc = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
function dsHere(scope) {
  const p = location.pathname;
  if (scope === 'crypto') return !p.startsWith('/desk');
  if (scope === 'stocks') return !p.startsWith('/crypto');
  return true;
}
function dsRow(cls, title, text, btn, kind, small, href) {
  return `<div class="ds-row ${cls}"><b>${dsEsc(title)}</b><span>${dsEsc(text)}</span>` +
    (btn && href ? `<a class="btn" href="${dsEsc(href)}">${dsEsc(btn)}</a>` : btn ? `<button type="button" class="btn go" data-ds="${dsEsc(kind)}">${dsEsc(btn)}</button>` : '') + (small ? `<small>${dsEsc(small)}</small>` : '') + '</div>';
}
function dsDraw() {
  const el = document.getElementById('data-strip');
  if (!el) return;
  const d = DS.data, rows = [];
  if (DS.failed) rows.push(dsRow('ds-act', 'Could not check whether the data is current',
    'The program is not answering. Do not rely on the numbers on this page until this message goes away. If it stays, start the program again with: opt web', 'Check again', 'check', ''));
  if (d) {
    if (DS.note) rows.push(dsRow(DS.note.bad ? 'ds-act' : 'ds-done', DS.note.title, DS.note.text, '', '', ''));
    if (DS.stamp !== null && d.stamp !== DS.stamp) rows.push(dsRow('ds-act', 'Newer data has been stored',
      'This page still shows the numbers from before. Reload it to see the new ones.', 'Reload page', 'reload', ''));
    (d.running || []).filter(() => dsHere('stocks')).forEach(r => rows.push(dsRow('ds-run', `${r.label}: updating now`,
      `Started at ${r.since} New York time. You can keep reading, but wait for this before deciding on a trade.`, '', '', '')));
    (d.items || []).filter(i => dsHere(i.scope)).forEach(i => rows.push(dsRow(i.level === 'act' ? 'ds-act' : 'ds-note', i.title, i.text,
      i.href || (i.action && !DS.mine[i.action]) ? i.button : '', i.action, i.action ? i.wait : '', i.href)));
  }
  const html = rows.join('');
  if (el.innerHTML !== html) el.innerHTML = html;
}
async function dsLoad() {
  try {
    const res = await fetch('/now/api/data');
    if (!res.ok) throw new Error('status ' + res.status);
    DS.data = await res.json();
    if (DS.stamp === null) DS.stamp = DS.data.stamp;
    DS.failed = false;
  } catch { DS.failed = true; }
  dsDraw();
}
async function dsRun(kind) {
  if (kind === 'reload') { location.reload(); return; }
  if (kind === 'check') { await dsLoad(); return; }
  const job = DS_POST[kind];
  if (!job || DS.mine[kind]) return;
  DS.mine[kind] = true; DS.note = null; dsDraw();
  const soon = setTimeout(dsLoad, 1500);
  try {
    const res = await fetch(job[0], {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Crypto-Desk': '1'}, body: JSON.stringify(job[1])});
    const out = await res.json().catch(() => ({}));
    if (!res.ok || out.error) throw new Error(out.error || 'the server answered ' + res.status);
    const lost = Object.values((out.result && out.result.fred) || {}).filter(v => String(v).startsWith('error')).length;
    if (lost) DS.note = {bad: true, title: `${job[2]}: updated, but not the credit and yield figures`, text: 'Their source did not answer. The prices themselves are stored.'};
    else if (kind !== 'scan') DS.note = {title: `${job[2]}: update finished`, text: out.chains && out.chains.skipped ? 'Side panels are updated. Option quotes were not recorded because the market is closed.' : 'Anything still missing is listed below.'};
  } catch (err) { DS.note = {bad: true, title: `${job[2]}: update failed`, text: String(err && err.message || err)}; }
  clearTimeout(soon);
  delete DS.mine[kind];
  await dsLoad();
}
if (typeof document.addEventListener === 'function' && document.getElementById('data-strip')) {
  document.addEventListener('click', e => { const b = e.target.closest && e.target.closest('[data-ds]'); if (b) dsRun(b.dataset.ds); });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) dsLoad(); });
  dsLoad();
  if (typeof setInterval === 'function') setInterval(() => { if (!document.hidden) dsLoad(); }, 45000);
}
""".replace("__NAV_SCREENS__", json.dumps([
    # "Ideas: Sectors", never a bare word: NOW and other tab names are also tickers.
    {"name": f"{label}: {t.label}", "hint": t.hint, "href": t.href}
    for key, label, _hint in SECTIONS for t in section_tabs(key)]))

__all__ = ["SECTIONS", "TABS", "NavTab", "PAGE_PATH", "NAV_CSS", "NAV_JS", "section_tabs", "page_tabs", "sections_html",
           "tabs_html", "with_nav"]
