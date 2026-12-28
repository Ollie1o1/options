"""How the web pages answer a person's hand: the loading line, sliders, buttons and the change from page to page.

Shared by every page through `src/web_chrome.py`. The line along the top of the page is in the colour of the market the
page belongs to (`src/web_nav.py`) and runs while the page waits for the server, so no press goes unanswered.
"""
from __future__ import annotations

FEEL_CSS = r"""
/* ── The market line: which market this is, and whether the page is waiting ── */
header.app-header { border-top: 3px solid var(--mk); }
header.app-header::before { content: ""; position: absolute; left: 0; right: 0; top: -3px; height: 3px; pointer-events: none; opacity: 0; transition: opacity .15s ease; }
html.page-waiting header.app-header::before {
  opacity: 1; background: linear-gradient(90deg, transparent 0 30%, var(--bg) 50%, transparent 70% 100%) 0 0 / 50% 100% repeat-x;
}
body { background-repeat: no-repeat; }

/* ── From page to page: the header holds still and only what differs changes ── */
@media (prefers-reduced-motion: no-preference) {
  @view-transition { navigation: auto; }
  header.app-header { view-transition-name: app-header; }
  ::view-transition-group(*), ::view-transition-old(*), ::view-transition-new(*) { animation-duration: .12s; }
  html.page-waiting header.app-header::before { animation: feel-run 1s linear infinite; }
  @keyframes feel-run { to { background-position: 100vw 0; } }
}

/* ── Buttons ── */
.btn:active:not(:disabled), .seg button:active, nav.tabs [role="tab"]:active { transform: translateY(1px); }
.btn.active:hover:not(:disabled) { color: var(--on-amber); background: var(--amber); filter: brightness(1.07); }
/* A pressed button whose answer has not come runs a line of its own and takes no second press. */
.btn[aria-busy="true"] {
  cursor: progress; background-image: linear-gradient(currentColor, currentColor); background-repeat: no-repeat;
  background-size: 35% 2px; background-position: -60% 100%; animation: feel-wait 1.1s .15s linear infinite;
}
@keyframes feel-wait { to { background-position: 160% 100%; } }
@media (prefers-reduced-motion: reduce) { .btn[aria-busy="true"] { animation: none; background-position: 0 100%; background-size: 100% 2px; } }

/* A filled button is the main thing to do here; a tinted one is a strong second. Green stays for "good" and "up". */
.btn.good-btn, .good-btn { color: var(--primary); border-color: color-mix(in srgb, var(--primary) 55%, var(--line)); background: color-mix(in srgb, var(--primary) 9%, var(--surface)); }
.btn.good-btn:hover:not(:disabled), .good-btn:hover:not(:disabled) { background: color-mix(in srgb, var(--primary) 20%, var(--surface)); border-color: var(--primary); font-weight: 500; }

/* ── A row of controls: name on top, control under it, all on one line at the bottom ── */
.ctl-row { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 12px 16px; margin: 0 0 12px; }
.ctl { display: flex; flex-direction: column; gap: 5px; font-size: 12px; color: var(--muted); min-width: 0; }
.ctl > span { display: flex; justify-content: space-between; align-items: baseline; gap: 8px; }
.ctl output { color: var(--strong); font-weight: 700; font-size: 13px; font-variant-numeric: tabular-nums; }
.ctl.grow { flex: 1 1 170px; max-width: 280px; }
.ctl input, .ctl select { width: 100%; }
@media (max-width: 720px) { .ctl.grow { max-width: none; } }
.ctl input[type="range"] { height: var(--ctrl-h, 32px); }
.ctl.check { flex-direction: row; align-items: center; min-height: var(--ctrl-h, 32px); color: var(--ink); gap: 7px; }
.ctl.check input { width: auto; }
.lead-line { margin: 4px 0 0; max-width: 100ch; font-weight: 600; color: var(--strong); line-height: 1.5; }
.lead-line:empty { display: none; }
.sub-note { color: var(--muted); font-weight: 500; font-size: 12px; }

/* ── Sliders: the part already chosen is filled in, and the handle is large enough to catch ── */
input[type="range"] {
  -webkit-appearance: none; appearance: none; height: 24px; min-width: 110px; margin: 0; background: none; cursor: grab; touch-action: pan-y;
}
input[type="range"]:active { cursor: grabbing; }
input[type="range"]::-webkit-slider-runnable-track {
  height: 6px; border-radius: 3px;
  background: linear-gradient(90deg, var(--amber) 0 var(--p, 50%), var(--line-strong) var(--p, 50%) 100%);
}
input[type="range"]::-moz-range-track { height: 6px; border-radius: 3px; background: var(--line-strong); }
input[type="range"]::-moz-range-progress { height: 6px; border-radius: 3px; background: var(--amber); }
input[type="range"]::-webkit-slider-thumb {
  -webkit-appearance: none; width: 18px; height: 18px; margin-top: -6px; border-radius: 50%;
  background: var(--strong); border: 3px solid var(--amber); box-shadow: 0 1px 4px rgba(0, 0, 0, .4); transition: box-shadow .12s ease;
}
input[type="range"]::-moz-range-thumb { width: 13px; height: 13px; border-radius: 50%; background: var(--strong); border: 3px solid var(--amber); }
input[type="range"]:hover::-webkit-slider-thumb, input[type="range"]:focus-visible::-webkit-slider-thumb { box-shadow: 0 0 0 5px color-mix(in srgb, var(--amber) 28%, transparent); }
input[type="range"]:focus-visible { outline: none; }

/* ── Column names in plain sentence case: easier to read than small capitals ── */
th { text-transform: none; letter-spacing: 0; font-size: 12px; }
"""

FEEL_JS = r"""
// ---- how the page answers (src/web_feel.py) ----
/* The top line runs while the page waits for the server. Quiet background checks do not count, nor answers under 150 ms. */
const FEEL_QUIET = /\/now\/api\/data|levels-map|\/health/;
let _feelOpen = 0, _feelTimer = null;
function _feelBusy(step) {
  _feelOpen = Math.max(0, _feelOpen + step);
  const root = document.documentElement;
  if (!root.classList) return;
  if (!_feelOpen) { clearTimeout(_feelTimer); _feelTimer = null; root.classList.remove('page-waiting'); }
  else if (_feelTimer === null) _feelTimer = setTimeout(() => { if (_feelOpen) root.classList.add('page-waiting'); }, 150);
}
/* The button behind a request is the one pressed in the same moment. It waits with its request, so a double click logs one trade. */
let _pressed = null;
if (typeof document.addEventListener === 'function') document.addEventListener('click', e => {
  const b = e.target && e.target.closest ? e.target.closest('.btn') : null;
  if (b && b.getAttribute('aria-busy') === 'true') { e.preventDefault(); e.stopImmediatePropagation(); return; }
  _pressed = b;
  setTimeout(() => { if (_pressed === b) _pressed = null; }, 0);
}, true);
(function _wrapFetch() {
  if (typeof window.fetch !== 'function') return;
  const plain = window.fetch;
  window.fetch = function (url, opts) {
    const quiet = FEEL_QUIET.test(String((url && url.url) || url)) || (opts && opts.quiet);
    const b = quiet ? null : _pressed;
    if (!quiet) _feelBusy(1);
    if (b) b.setAttribute('aria-busy', 'true');
    const p = plain.call(window, url, opts);
    if (!quiet && p && p.then) { const end = () => { _feelBusy(-1); if (b) b.removeAttribute('aria-busy'); }; p.then(end, end); }
    return p;
  };
})();
/* The filled part of a slider. */
function fillRange(el) {
  const lo = +el.min || 0, hi = el.max === '' ? 100 : +el.max, p = hi > lo ? (el.value - lo) / (hi - lo) * 100 : 0;
  el.style.setProperty('--p', p.toFixed(1) + '%');
}
(function _watchRanges() {
  if (typeof document.addEventListener !== 'function') return;
  document.addEventListener('input', e => { if (e.target && e.target.type === 'range') fillRange(e.target); });
  const all = () => document.querySelectorAll('input[type="range"]').forEach(fillRange);
  all();
  if (typeof MutationObserver === 'undefined' || !document.body) return;
  let queued = false;
  new MutationObserver(list => {
    if (queued) return;
    let hasRange = false;
    for (const m of list) {
      for (const n of m.addedNodes) {
        if (n.nodeType !== 1) continue;
        if ((n.tagName === 'INPUT' && n.type === 'range') || (n.querySelector && !n.classList.contains('pc-read-top') && !n.classList.contains('pc-read-sub') && n.querySelector('input[type="range"]'))) {
          hasRange = true; break;
        }
      }
      if (hasRange) break;
    }
    if (!hasRange) return;
    queued = true;
    requestAnimationFrame(() => { queued = false; all(); });
  }).observe(document.body, { childList: true, subtree: true });
})();
/* The jump button names the key this computer has. */
(function _nameKeys() {
  const b = document.getElementById('b-cmd'), mac = typeof navigator !== 'undefined' && /Mac|iPhone|iPad/.test(navigator.platform || '');
  if (b) b.textContent = 'Jump (' + (mac ? '⌘K' : 'Ctrl+K') + ')';
})();
"""

__all__ = ["FEEL_CSS", "FEEL_JS"]
