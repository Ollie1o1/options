"""The front page's HTML, styles, shared script helpers and boot code."""
from __future__ import annotations

SHELL_HEAD = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Now</title>
<style>
"""

STYLES = r"""/*SHARED_CSS*/
.box > h2 { display: flex; align-items: baseline; gap: 10px; flex-wrap: wrap; margin: 0 0 10px; }
.box > h2 .src { margin-left: auto; font-size: 11.5px; font-weight: 400; color: var(--muted); }
.todo { display: grid; grid-template-columns: 58px minmax(0, 1fr) auto; gap: 4px 12px; align-items: center; padding: 11px 0; border-top: 1px solid var(--line); }
.todo:first-of-type { border-top: 0; padding-top: 2px; }
.todo b { color: var(--strong); }
.todo p { margin: 2px 0 0; color: var(--text); font-size: 13px; line-height: 1.45; }
.lvl { font-size: 11.5px; font-weight: 700; text-align: center; padding: 3px 0; border-radius: 4px; border: 1px solid var(--line); color: var(--muted); }
.lvl.act { background: var(--amber); border-color: var(--amber); color: var(--on-amber); }
.lvl.watch { color: var(--amber); border-color: var(--amber); }
.answer { font-size: 19px; line-height: 1.3; font-weight: 700; color: var(--strong); margin: 0 0 6px; letter-spacing: -0.01em; }
.answer + p { margin: 0 0 10px; line-height: 1.5; }
.call { padding: 11px 0; border-top: 1px solid var(--line); }
.call:first-of-type { border-top: 0; padding-top: 0; }
.fact { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1.5fr); gap: 4px 12px; padding: 7px 0; border-top: 1px solid var(--line); font-size: 13px; }
.fact:first-of-type { border-top: 0; }
.fact s { color: var(--muted); text-decoration-thickness: 1px; }
.heatbar { height: 8px; background: var(--bg); border: 1px solid var(--line); border-radius: 99px; overflow: hidden; margin: 6px 0; }
.heatbar i { display: block; height: 100%; background: var(--amber); }
.ptable td .muted { font-size: 11.5px; }
.ptable tr.act td:first-child { border-left: 3px solid var(--amber); }
details.more { margin-top: 8px; font-size: 13px; }
details.more summary { cursor: pointer; color: var(--muted); }
.stack { display: flex; flex-direction: column; gap: 16px; }
.stack .box:last-child { flex: 1; }
.links { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 12px; }
@media (max-width: 720px) {
  .todo { grid-template-columns: 52px minmax(0, 1fr); }
  .todo .btn { grid-column: 2; justify-self: start; }
  .ptable thead { display: none; }
  .ptable, .ptable tbody, .ptable tr, .ptable td { display: block; width: 100%; text-align: left; border: 0; }
  .ptable tr { padding: 10px 0; border-top: 1px solid var(--line); }
  .ptable td { padding: 2px 8px; }
  .ptable td[data-l]::before { content: attr(data-l) ": "; color: var(--muted); font-size: 12px; }
}
"""

SHELL_BODY = r"""</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Options Desk</span>
      <!--NAV_SECTIONS-->
      <span class="right">
        <span id="h-asof" class="muted" style="font-size:12px" role="status"></span>
        <button class="btn" id="b-cmd" title="Jump to any screen or ticker (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" id="b-refresh" title="Read everything again (press r)">Refresh</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <!--NAV_TABS-->
  </div>
</header>
<main>
  <section id="tab-now" class="tab" role="tabpanel">
    <div class="grid">
      <div class="c12 box" id="p-todo"></div>
      <div class="c6 stack">
        <div class="box" id="p-stocks" data-mk="stocks"></div>
        <div class="box" id="p-changed"></div>
        <div class="box" id="p-next"></div>
      </div>
      <div class="c6 box" id="p-crypto" data-mk="crypto"></div>
      <div class="c12 box" id="p-book"></div>
    </div>
  </section>
  <section id="tab-positions" class="tab" role="tabpanel"><div class="grid">
    <div class="c12 box" id="p-risk"></div>
    <div class="c12 box" id="p-list"></div>
    <div class="c12 box" id="p-stress"></div>
  </div></section>
</main>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Jump to a screen"></dialog>
<script>
"""

JS_CORE = r"""'use strict';
const $ = id => document.getElementById(id);
const S = {tab: 'now', facts: {}, book: null, unified: null, filter: 'all'};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const usd = (x, d = 0) => ok(x) ? (x < 0 ? '-' : '') + '$' + Math.abs(x).toLocaleString('en-US', {minimumFractionDigits:d, maximumFractionDigits:d}) : 'n/a';
const susd = x => ok(x) ? (x >= 0 ? '+' : '') + usd(x) : 'n/a';
const px = x => !ok(x) ? 'n/a' : x >= 1000 ? x.toLocaleString('en-US', {maximumFractionDigits:0}) : String(Number(x.toPrecision(5)));
/*UI_KIT_JS*/
async function get(url) {
  let res;
  try { res = await fetch(url); } catch { throw new Error('The server is not answering. Start it with: opt web'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || 'Request failed (' + res.status + ')');
  return data;
}
const head = (title, source) => `<h2>${title}${source ? `<span class="src">${esc(source)}</span>` : ''}</h2>`;
const skel = h => `<div class="skel" style="height:${h}px"></div>`;
/* One panel: draw a placeholder, fetch, draw; a failure says so in that panel only. */
async function panel(id, title, url, draw, h = 90) {
  const el = $(id);
  if (!el.dataset.ready) el.innerHTML = head(title) + skel(h);
  try {
    const d = await get(url);
    el.innerHTML = draw(d); el.dataset.ready = '1';
    if (d.facts) noteFacts(d.facts);
    return d;
  } catch (err) {
    el.innerHTML = head(title) + `<p class="muted">${esc(err.message)}</p>`;
    return null;
  }
}
"""

JS_BOOT = r"""const RENDER = {now: loadNow, positions: loadPositions};
function show(tab) {
  S.tab = RENDER[tab] ? tab : 'now';
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id === 'tab-' + S.tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === S.tab));
  syncNav(S.tab); rememberTab(S.tab);
  RENDER[S.tab]();
}
function routeHash() { show(navParams().get('tab') || 'now'); }
function paintJump(raw) {
  const q = String(raw || '').trim(), rows = [];
  if (/^[A-Za-z][A-Za-z0-9.\-]{0,9}$/.test(q)) {
    const t = esc(q.toUpperCase());
    rows.push(['/decide#tab=evaluate&symbol=' + t, 'Check ' + t, 'Cost, move needed and a plan for this ticker or coin'], ['/desk#tab=card&ticker=' + t, t + ' ticker card', 'Everything known about one stock']);
  }
  (q ? navMatches(q) : NAV_SCREENS).forEach(n => rows.push([n.href, n.name, n.hint]));
  $('cmd-list').innerHTML = rows.slice(0, 14).map(r => `<a class="cmd-item" style="text-decoration:none" href="${r[0]}"><b>${esc(r[1])}</b><span class="muted" style="font-size:12px">${esc(r[2])}</span></a>`).join('') || '<p class="muted" style="padding:10px">No screen matches.</p>';
}
function openJump() {
  const d = $('cmd-dlg');
  d.innerHTML = '<input id="cmd-input" class="cmd-input" placeholder="A ticker, a coin or a screen…" autocomplete="off"/><div id="cmd-list" class="cmd-list"></div>';
  paintJump(''); if (!d.open) d.showModal();
  const inp = $('cmd-input'); inp.focus();
  inp.oninput = () => paintJump(inp.value);
  inp.onkeydown = ev => { if (ev.key === 'Enter') { const a = $('cmd-list').querySelector('a'); if (a) { d.close(); location.href = a.href; } } };
}
document.addEventListener('click', e => {
  if (e.target === $('cmd-dlg')) { $('cmd-dlg').close(); return; }
  const link = e.target.closest('#cmd-dlg a'); if (link) { $('cmd-dlg').close(); return; }
  const t = e.target.closest('button'); if (!t) return;
  if (t.dataset.tab) show(t.dataset.tab);
  else if (t.dataset.filter) { S.filter = t.dataset.filter; paintList(); }
  else if (t.dataset.do === 'update-prices') updatePrices(t);
  else if (t.id === 'b-cmd') openJump();
  else if (t.id === 'b-refresh') RENDER[S.tab]();
});
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openJump(); return; }
  if (e.ctrlKey || e.metaKey || e.altKey || $('cmd-dlg').open || ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.key === '/') { e.preventDefault(); openJump(); return; }
  if (navKey(e)) return;
  if (e.key === 'r') RENDER[S.tab]();
  else if (e.key === 't') theme();
  else if (e.key === 'd') location.href = '/decide';
  else if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 'g') location.href = '/guide#decide';
});
/*THEME_JS*/
$('b-theme').onclick = theme;
$('b-density').onclick = toggleDensity;
window.addEventListener('hashchange', routeHash);
startVisit();
routeHash();
setInterval(() => { if (!document.hidden) RENDER[S.tab](); }, 120000);
"""

SHELL_TAIL = """</script>
</body>
</html>
"""
