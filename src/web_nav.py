"""One map of every web screen, and the navigation every page draws from it.

The web app grew to 23 tabs over three pages, each with its own tab bar. This map puts them in five sections, in the
order a day goes: what needs me now, find an idea, check it, manage it, learn from it. A page shows the section bar and
the tabs of the current section; tabs that live on another page are ordinary links, so old addresses keep working.

Which market a screen belongs to is never left to small print. Each market has one colour and one mark, its tabs sit in
one framed group, and the page's accent takes the market's colour (`data-market` on <html>). Shared screens are neutral.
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
# One mark per market, so the difference never rests on colour alone. The page scripts use the same two (MARKS in NAV_JS).
MARKS: Dict[str, str] = {
    "stocks": '<svg class="mk-i" viewBox="0 0 16 16" aria-hidden="true"><path d="M4.5 1.5V4M4.5 11v3.5M11.5 1v3M11.5 9v5" '
              'fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round"/><rect x="2.5" y="4" width="4" height="7" rx="1" '
              'fill="currentColor"/><rect x="9.5" y="4" width="4" height="5" rx="1" fill="currentColor"/></svg>',
    "crypto": '<svg class="mk-i" viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.4l5.7 3.3v6.6L8 14.6l-5.7-3.3V4.7z" fill="none" '
              'stroke="currentColor" stroke-width="1.7" stroke-linejoin="round"/><circle cx="8" cy="8" r="2.3" fill="currentColor"/></svg>',
}
# The market a page opens in. The page's script corrects it as soon as a tab or an answer belongs to the other one.
PAGE_MARKET: Dict[str, str] = {"desk": "stocks", "crypto": "crypto"}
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


def _tab_html(t: NavTab, page: str, onclick: str) -> str:
    title, label = html.escape(t.hint), html.escape(t.label)
    if t.page != page:
        return f'<a role="tab" href="{t.href}" data-sec="{t.section}" title="{title}" hidden>{label}</a>'
    click = f' onclick="{onclick.format(tab=t.tab)}"' if onclick else ""
    return f'<button role="tab" data-tab="{t.tab}" data-sec="{t.section}" title="{title}"{click} hidden>{label}</button>'


def tabs_html(page: str, *, onclick: str = "") -> str:
    """Every tab of every section, one framed group per market. This page's own are buttons (`onclick` is a template
    with {tab}), the rest links. A group's name is a link to its first screen, which is how you change market."""
    out: List[str] = []
    for key, section, _hint in SECTIONS:
        for group, name in GROUPS.items():
            tabs = [t for t in section_tabs(key) if t.group == group]
            if not tabs:
                continue
            cap = "" if group == "both" else (
                f'<a class="tray-cap" href="{tabs[0].href}" title="{html.escape(section)}: go to {html.escape(name)} (press m to change market)">'
                f'{MARKS[group]}<span>{html.escape(name)}</span></a>')
            out.append(f'<span class="tray" data-sec="{key}" data-mk="{group}" hidden>{cap}'
                       f'{"".join(_tab_html(t, page, onclick) for t in tabs)}</span>')
    return f'<nav class="tabs" role="tablist" id="tabs" aria-label="Screens in this section">{"".join(out)}</nav>'


def with_nav(shell: str, page: str, *, onclick: str = "") -> str:
    """Fill a page shell's two navigation placeholders, name its market, and put the refresh notice under its header
    (under it, not in it: the header stays on screen while you scroll, and the notice must not cover the page)."""
    if "<!--NAV_TABS-->" in shell:
        shell = shell.replace("</header>", '</header>\n<div id="data-strip" role="status" aria-live="polite"></div>', 1)
    shell = shell.replace('<html lang="en"', f'<html lang="en" data-market="{PAGE_MARKET.get(page, "both")}"', 1)
    return shell.replace("<!--MARK_CRYPTO-->", f'<span class="brand-mark">{MARKS["crypto"]}</span>').replace("<!--NAV_SECTIONS-->", sections_html(page)).replace("<!--NAV_TABS-->", tabs_html(page, onclick=onclick))


NAV_CSS = r"""
/* ── The two markets: one colour and one mark each ── */
:root, [data-theme="dark"], [data-theme="amber_crt"], [data-theme="crimson"] {
  --mk-stocks: #f5a623; --mk-stocks-on: #130e06; --mk-crypto: #a78bfa; --mk-crypto-on: #120a26; --mk-crypto-risk: rgba(167, 139, 250, 0.20);
}
[data-theme="quant_desk"] {
  --mk-stocks: #60a5fa; --mk-stocks-on: #071222; --mk-crypto: #e879f9; --mk-crypto-on: #24062a; --mk-crypto-risk: rgba(232, 121, 249, 0.20);
}
[data-theme="paper"] {
  --mk-stocks: #b36b00; --mk-stocks-on: #ffffff; --mk-crypto: #6a3cc0; --mk-crypto-on: #ffffff; --mk-crypto-risk: rgba(106, 60, 192, 0.14);
}
html { --mk: var(--strong); --mk-on: var(--bg); }
html[data-market="stocks"] { --mk: var(--mk-stocks); --mk-on: var(--mk-stocks-on); }
/* On a crypto screen every accent (buttons, sliders, links, the price line) is the crypto colour, not only the header. */
html[data-market="crypto"] {
  --mk: var(--mk-crypto); --mk-on: var(--mk-crypto-on);
  --amber: var(--mk-crypto); --primary: var(--mk-crypto); --accent: var(--mk-crypto); --on-amber: var(--mk-crypto-on); --risk: var(--mk-crypto-risk);
}
[data-mk="both"] { --tone: var(--strong); --tone-on: var(--bg); }
[data-mk="stocks"] { --tone: var(--mk-stocks); --tone-on: var(--mk-stocks-on); }
[data-mk="crypto"] { --tone: var(--mk-crypto); --tone-on: var(--mk-crypto-on); }
svg.mk-i { width: 14px; height: 14px; display: inline-block; flex-shrink: 0; vertical-align: -2px; }
.mk-tag { display: inline-flex; align-items: center; margin-right: 6px; color: var(--tone); }
.box[data-mk], .item[data-mk] { border-top: 3px solid var(--tone); }
.brand .mk-i { width: 17px; height: 17px; }

/* ── Sections ── */
.switch a { color: var(--ink); }
.switch a[aria-current="page"], .switch a[aria-current="page"]:hover, .switch span { background: var(--mk); color: var(--mk-on); font-weight: 700; }

/* ── Screens: one frame per market ── */
nav.tabs { gap: 8px; padding-top: 6px; padding-bottom: 6px; scrollbar-width: none; }
nav.tabs::-webkit-scrollbar { display: none; }
.tray { display: inline-flex; align-items: center; flex-shrink: 0; gap: 1px; border: 1px solid var(--line); border-radius: 8px; background: var(--surface); }
.tray[data-mk="both"] { border-color: transparent; background: none; }
.tray-cap {
  position: sticky; left: 0; z-index: 1; display: inline-flex; align-items: center; gap: 6px; align-self: stretch; padding: 0 10px; margin-right: 2px;
  border-radius: 7px 0 0 7px; font-size: 12.5px; font-weight: 700; white-space: nowrap; text-decoration: none;
  color: var(--tone); background: color-mix(in srgb, var(--tone) 13%, var(--surface));
}
.tray-cap:hover { color: var(--tone); background: color-mix(in srgb, var(--tone) 24%, var(--surface)); }
.tray.here { border-color: var(--tone); }
.tray.here[data-mk="both"] { border-color: transparent; }
.tray.here .tray-cap { background: color-mix(in srgb, var(--tone) 28%, var(--surface)); }
nav.tabs [role="tab"], nav.tabs button[role="tab"] {
  margin: 2px; padding: 5px 10px; border: 0; border-radius: 6px; background: none; font: 600 12.5px/1.45 var(--font-ui);
  color: var(--ink); text-decoration: none; white-space: nowrap; flex-shrink: 0; cursor: pointer;
}
nav.tabs [role="tab"]:hover { color: var(--strong); background: color-mix(in srgb, var(--tone) 16%, transparent); }
nav.tabs [role="tab"][aria-selected="true"], nav.tabs button[role="tab"].active { background: var(--tone); color: var(--tone-on); font-weight: 600; }
nav.tabs [hidden], .tray[hidden] { display: none; }

/* ── What needs a refresh: one line until it is opened ── */
#data-strip { max-width: var(--page-max); margin: 0 auto; padding: 12px var(--page-pad-x) 0; }
#data-strip:empty { display: none; }
.ds-box { border: 1px solid var(--line); border-radius: var(--radius); overflow: hidden; background: var(--surface); }
.ds-row { display: flex; align-items: center; gap: 6px 10px; flex-wrap: wrap; padding: 7px 14px; font-size: 12.5px; line-height: 1.4;
  border-top: 1px solid var(--line); border-left: 4px solid var(--warn); color: var(--ink); }
.ds-row:first-child { border-top: 0; }
.ds-row b { color: var(--strong); }
.ds-row > span { flex: 1 1 320px; min-width: 0; }
.ds-box:not(.open) .ds-row.ds-lead { flex-wrap: nowrap; }
.ds-box:not(.open) .ds-row.ds-lead > span { flex: 1 1 0; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.ds-row.ds-act { border-left-color: var(--bad); background: color-mix(in srgb, var(--bad-fill) 24%, var(--surface)); }
.ds-row.ds-run { border-left-color: var(--blue); }
.ds-row.ds-done { border-left-color: var(--good); }
.ds-row small { color: var(--muted); font-size: 11.5px; }
.ds-row .btn, .ds-row b, .ds-row small { flex-shrink: 0; }
#ds-chip { border-color: var(--warn); color: var(--warn); }
#ds-chip.act { border-color: var(--bad); color: var(--bad); }
#ds-chip[hidden] { display: none; }
@media (max-width: 720px) {
  .bar { padding: 6px 10px; gap: 6px; min-height: 0; }
  .bar .brand, #b-density, #b-cmd, .bar .hide-phone { display: none; }
  .switch { order: 1; flex: 1 1 100%; justify-content: space-between; }
  .switch a, .switch span { flex: 1 1 auto; text-align: center; padding: 7px 4px; font-size: 13px; }
  .bar .right { order: 2; flex: 1 1 auto; justify-content: flex-end; }
  .bar .up-badge { order: 2; }
  nav.tabs { padding: 6px 10px; }
  nav.tabs [role="tab"], nav.tabs button[role="tab"] { padding: 8px 10px; font-size: 13px; }
  .tray-cap { padding: 0 9px; }
  #data-strip { padding: 10px 14px 0; }
  .ds-box:not(.open) .ds-row.ds-lead { flex-wrap: wrap; }
  .ds-box:not(.open) .ds-row.ds-lead > span { flex: 1 1 100%; order: 2; }
  .ds-box:not(.open) .ds-row.ds-lead > b { flex: 1 1 auto; }
  .ctx-row { flex-wrap: nowrap; overflow-x: auto; scrollbar-width: none; white-space: nowrap; }
  .ctx-row > * { flex-shrink: 0; }
}
"""

# Shared by every page: which section is open, and the keys 1-5 and [ ] to move around.
NAV_JS = r"""
const MARKS = __MARKS__;
/* 'stocks', 'crypto' or 'both'. The colours of the page follow it. */
function setMarket(mk) {
  const root = document.documentElement;
  if (root.getAttribute('data-market') !== mk) root.setAttribute('data-market', mk);
}
/* The market of one row or card, on a screen that shows both. `kind` is what the data says: 'crypto', or anything else for stocks. */
function mkIcon(kind) {
  const mk = kind === 'crypto' ? 'crypto' : 'stocks', name = mk === 'crypto' ? 'Crypto' : 'Stocks and options';
  return `<span class="mk-tag" data-mk="${mk}" role="img" aria-label="${name}" title="${name}">${MARKS[mk]}</span>`;
}
function syncNav(tab) {
  const nav = document.getElementById('tabs');
  if (!nav || !nav.querySelectorAll) return;
  const own = [...nav.querySelectorAll('button[data-sec]')].find(b => b.dataset.tab === tab);
  if (!own) return;
  const sec = own.dataset.sec, tray = own.closest('.tray'), mk = tray ? tray.dataset.mk : 'both';
  nav.querySelectorAll('[data-sec]').forEach(el => { el.hidden = el.dataset.sec !== sec; });
  nav.querySelectorAll('.tray').forEach(el => el.classList.toggle('here', el === tray));
  document.querySelectorAll('[data-navsec]').forEach(a => {
    if (a.dataset.navsec === sec) a.setAttribute('aria-current', 'page'); else a.removeAttribute('aria-current');
  });
  setMarket(mk);
  document.title = own.textContent + ' | ' + ({stocks: 'Stocks & options', crypto: 'Crypto'}[mk] || 'Options Desk');
  /* Keep the open tab in view on a narrow screen, clear of the market's name, which stays at the left edge. */
  const cap = tray && tray.querySelector('.tray-cap'), left = own.offsetLeft - (cap ? cap.offsetWidth + 8 : 0);
  if (own.offsetLeft + own.offsetWidth > nav.scrollLeft + nav.clientWidth || left < nav.scrollLeft) nav.scrollLeft = Math.max(0, left - 8);
}
function navParams() { return new URLSearchParams((location.hash || '').replace(/^#/, '')); }
/* A tab opened by hand is a step the Back button can undo, and starts at its top. The tab a page opens on is not a step. */
function rememberTab(tab) {
  const was = navParams().get('tab');
  if (was === tab) return;
  const url = location.pathname + location.search + '#tab=' + tab;
  try { if (was) history.pushState(null, '', url); else history.replaceState(null, '', url); } catch {}
  if (was && typeof window.scrollTo === 'function') window.scrollTo({top: 0, behavior: 'instant'});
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
  if (e.key === 'm') {      // the other market's screens in this section
    const caps = [...document.querySelectorAll('#tabs .tray:not([hidden]) .tray-cap')];
    const to = caps.find(a => !a.closest('.tray').classList.contains('here'));
    if (to) to.click();
    return true;
  }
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
const DS = {data: null, stamp: null, failed: false, mine: {}, note: null, open: false};
try { DS.open = sessionStorage.getItem('ds-open') === '1'; } catch {}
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
function dsRow(cls, title, text, btn, kind, small, href, more) {
  return `<div class="ds-row ${cls}"><b>${dsEsc(title)}</b><span>${dsEsc(text)}</span>` +
    (btn && href ? `<a class="btn" href="${dsEsc(href)}">${dsEsc(btn)}</a>` : btn ? `<button type="button" class="btn go" data-ds="${dsEsc(kind)}">${dsEsc(btn)}</button>` : '') + (small ? `<small>${dsEsc(small)}</small>` : '') + (more || '') + '</div>';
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
    /* The most pressing item in full view; the rest one press away, named on the button. */
    const items = (d.items || []).filter(i => dsHere(i.scope)), rest = items.slice(1);
    const more = !rest.length ? '' : `<button type="button" class="btn" data-ds-more aria-expanded="${DS.open}" title="${dsEsc(rest.map(i => i.title).join('. '))}">${DS.open ? 'Show less' : rest.length + ' more'}</button>`;
    (DS.open ? items : items.slice(0, 1)).forEach((i, n) => rows.push(dsRow((i.level === 'act' ? 'ds-act' : 'ds-note') + (n ? '' : ' ds-lead'), i.title, i.text,
      i.href || (i.action && !DS.mine[i.action]) ? i.button : '', i.action, i.action && (DS.open || !rest.length) ? i.wait : '', i.href, n ? '' : more)));
  }
  const html = rows.length ? `<div class="ds-box${DS.open ? ' open' : ''}">${rows.join('')}</div>` : '';
  if (el.innerHTML !== html) el.innerHTML = html;
  dsChip(rows.length, rows.some(r => r.includes('ds-act')));
}
/* Once the notice has scrolled away, a small button in the header still says it is there. */
let dsSeen = true, dsWatch = null;
function dsChip(n, act) {
  if (typeof IntersectionObserver !== 'function') return;
  const bar = document.querySelector('.bar'), right = document.querySelector('.bar .right'), el = document.getElementById('data-strip');
  if (!bar || !right || !el) return;
  let chip = document.getElementById('ds-chip');
  if (!chip) {
    chip = document.createElement('button');
    chip.id = 'ds-chip'; chip.type = 'button'; chip.className = 'btn'; chip.hidden = true;
    chip.title = 'Back to the notice at the top of the page';
    chip.onclick = () => window.scrollTo({top: 0, behavior: 'smooth'});
    bar.insertBefore(chip, right);
    dsWatch = new IntersectionObserver(es => { dsSeen = es[es.length - 1].isIntersecting; chip.hidden = dsSeen || !chip.dataset.n; });
    dsWatch.observe(el);
  }
  chip.dataset.n = n || '';
  chip.classList.toggle('act', act);
  chip.textContent = act ? 'Data needs a refresh' : 'Data notice';
  chip.hidden = dsSeen || !n;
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
  document.addEventListener('click', e => {
    const b = e.target.closest && e.target.closest('[data-ds],[data-ds-more]');
    if (!b) return;
    if (b.dataset.ds) { dsRun(b.dataset.ds); return; }
    DS.open = !DS.open;
    try { sessionStorage.setItem('ds-open', DS.open ? '1' : ''); } catch {}
    dsDraw();
    const again = document.querySelector('[data-ds-more]'); if (again) again.focus({preventScroll: true});
  });
  document.addEventListener('visibilitychange', () => { if (!document.hidden) dsLoad(); });
  dsLoad();
  if (typeof setInterval === 'function') setInterval(() => { if (!document.hidden) dsLoad(); }, 45000);
}
""".replace("__NAV_SCREENS__", json.dumps([
    # "Ideas: Sectors", never a bare word: NOW and other tab names are also tickers.
    {"name": f"{label}: {t.label}", "hint": t.hint, "href": t.href}
    for key, label, _hint in SECTIONS for t in section_tabs(key)]))
NAV_JS = NAV_JS.replace("__MARKS__", json.dumps(MARKS))

__all__ = ["SECTIONS", "TABS", "NavTab", "PAGE_PATH", "MARKS", "NAV_CSS", "NAV_JS", "section_tabs", "page_tabs", "sections_html",
           "tabs_html", "with_nav"]
