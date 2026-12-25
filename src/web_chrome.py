"""Shared design system, theme palette, sizing scale, and interactive UI toolkit for the web cockpit.

Consumed by all four self-contained HTML pages served under `opt web`:
  - `/decide` (`src/decision_hub/ui/`, re-exported by `src/decision_hub/web_page.py`)
  - `/desk`   (`src/web_desk/ui/`, re-exported by `src/web_terminal.py`)
  - `/crypto` (`src/crypto_desk/ui/`, re-exported by `src/crypto_desk/web_page.py`)
  - `/guide`  (`src/decision_hub/guide_page.py`)

Single source of truth for:
  1. Three synchronized themes (`dark`, `quant_desk`, `paper`) with legacy aliases
     (`amber_crt`, `crimson`) mapped identically to `dark`.
  2. Synchronized layout density (`comfortable` / `compact`) across all four pages.
  3. Unified sizing scale (1500px max container, 16px 12-column grid, 13.5px UI sans +
     tabular monospace numbers, 8px card radius, 32px control baseline, subtle specular depth).
  4. Shared zero-dependency JS UI kit: smart sortable tables, inline SVG sparklines,
     4-point VIX curve chart, glass HUD chart tooltips, floating toast notifications, and
     scannable metric chip extraction.
"""
from __future__ import annotations

from src.both_sides_ui import SIDES_CSS, SIDES_JS
from src.web_nav import NAV_CSS, NAV_JS
from src.web_vendor import LWC_URL

SHARED_THEME_KEY = "options-desk-theme"
SHARED_DENSITY_KEY = "options-desk-density"

SHARED_CSS = r"""
:root, [data-theme="dark"], [data-theme="amber_crt"], [data-theme="crimson"] {
  --bg: #0c0e12;
  --surface: #13171e;
  --panel: #1a1f29;
  --panel-2: #222936;
  --line: #293140;
  --line-strong: #3d485e;
  --border: var(--line);
  --ink: #dce3ee;
  --strong: #f8fafc;
  --ink-strong: var(--strong);
  --muted: #8b96a8;
  --amber: #f5a623;
  --primary: var(--amber);
  --accent: #e09112;
  --on-amber: #130e06;
  --good: #4fd18b;
  --good-bg: rgba(79, 209, 139, 0.12);
  --warn: #ebb24c;
  --warn-bg: rgba(235, 178, 76, 0.12);
  --bad: #f2636b;
  --bad-fill: #6e1e26;
  --bad-bg: rgba(242, 99, 107, 0.12);
  --crimson: var(--bad);
  --crimson-fill: var(--bad-fill);
  --blue: #60a5fa;
  --info: var(--blue);
  --blue-bg: rgba(96, 165, 250, 0.12);
  --long: #e5a024;
  --short: #5499f0;
  --risk: rgba(245, 166, 35, 0.20);
  --card-shine: inset 0 1px 0 rgba(255, 255, 255, 0.045);
  --shadow: 0 2px 12px rgba(0, 0, 0, 0.30), var(--card-shine);
  --shadow-lg: 0 16px 40px rgba(0, 0, 0, 0.58);
  --glass: rgba(18, 22, 30, 0.92);
  --font-ui: "Segoe UI", -apple-system, BlinkMacSystemFont, Inter, system-ui, sans-serif;
  --font-mono: "Cascadia Mono", "SF Mono", Consolas, Menlo, ui-monospace, monospace;
  --page-max: 1500px;
  --page-pad-x: 20px;
  --page-pad-y: 16px;
  --grid-gap: 16px;
  --card-pad: 15px 18px;
  --radius-sm: 5px;
  --radius: 8px;
  --radius-lg: 10px;
  --ctrl-h: 32px;
  color-scheme: dark;
}
[data-theme="quant_desk"] {
  --bg: #090e17;
  --surface: #101726;
  --panel: #172136;
  --panel-2: #1f2d47;
  --line: #273652;
  --line-strong: #3b5078;
  --border: var(--line);
  --ink: #d6e1f2;
  --strong: #f8fbff;
  --ink-strong: var(--strong);
  --muted: #8498b8;
  --amber: #60a5fa;
  --primary: var(--amber);
  --accent: #3b82f6;
  --on-amber: #071222;
  --good: #4ade80;
  --good-bg: rgba(74, 222, 128, 0.12);
  --warn: #f0b44c;
  --warn-bg: rgba(240, 180, 76, 0.12);
  --bad: #f87171;
  --bad-fill: #691d25;
  --bad-bg: rgba(248, 113, 113, 0.12);
  --crimson: var(--bad);
  --crimson-fill: var(--bad-fill);
  --blue: #7dd3fc;
  --info: var(--blue);
  --blue-bg: rgba(125, 211, 252, 0.12);
  --long: #38bdf8;
  --short: #a78bfa;
  --risk: rgba(96, 165, 250, 0.20);
  --card-shine: inset 0 1px 0 rgba(160, 200, 255, 0.06);
  --shadow: 0 2px 12px rgba(0, 0, 0, 0.36), var(--card-shine);
  --shadow-lg: 0 16px 40px rgba(0, 0, 0, 0.64);
  --glass: rgba(13, 20, 34, 0.93);
  color-scheme: dark;
}
[data-theme="paper"] {
  --bg: #f4f1ea;
  --surface: #ffffff;
  --panel: #ece8de;
  --panel-2: #e2ddd0;
  --line: #d4cdc0;
  --line-strong: #b4aa98;
  --border: var(--line);
  --ink: #27231e;
  --strong: #110e0b;
  --ink-strong: var(--strong);
  --muted: #665d52;
  --amber: #b36b00;
  --primary: var(--amber);
  --accent: #945800;
  --on-amber: #ffffff;
  --good: #167948;
  --good-bg: rgba(22, 121, 72, 0.09);
  --warn: #9a6200;
  --warn-bg: rgba(154, 98, 0, 0.10);
  --bad: #c0242d;
  --bad-fill: #f3c4c4;
  --bad-bg: rgba(192, 36, 45, 0.09);
  --crimson: var(--bad);
  --crimson-fill: var(--bad-fill);
  --blue: #1d63b8;
  --info: var(--blue);
  --blue-bg: rgba(29, 99, 184, 0.09);
  --long: #b36b00;
  --short: #1d63b8;
  --risk: rgba(179, 107, 0, 0.15);
  --card-shine: inset 0 1px 0 rgba(255, 255, 255, 0.85);
  --shadow: 0 1px 3px rgba(20, 16, 10, 0.06), 0 1px 2px rgba(20, 16, 10, 0.04);
  --shadow-lg: 0 12px 32px rgba(20, 16, 10, 0.14);
  --glass: rgba(255, 255, 255, 0.95);
  color-scheme: light;
}
[data-density="compact"] {
  --page-pad-y: 12px;
  --grid-gap: 11px;
  --card-pad: 11px 14px;
  --ctrl-h: 28px;
}
[data-density="compact"] body { font-size: 12.5px; line-height: 1.42; }
[data-density="compact"] td { padding: 4px 8px 4px 0; font-size: 12px; }
[data-density="compact"] th { padding: 5px 8px 5px 0; font-size: 10.5px; }
[data-density="compact"] .kpi { padding: 6px 9px; }
[data-density="compact"] .kpi b { font-size: 13px; }
[data-density="compact"] .ctx-row { padding: 6px 12px; }

*, *::before, *::after { box-sizing: border-box; }
html { scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  background-image: radial-gradient(920px 360px at 14% -80px, color-mix(in srgb, var(--amber) 7%, transparent), transparent 68%);
  color: var(--ink);
  font: 13.5px/1.5 var(--font-ui);
  -webkit-font-smoothing: antialiased;
  overflow-x: hidden;
}
td.num, td.n, .kpi b, .badge, .pill, .tier, .tag, .ctx-pill, .cal-pill, .ticket, .mono, .mono-pre,
.mchip b, input, select, svg text, dd, code, kbd {
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
}
button, input, select, textarea { font-size: 12.5px; color: inherit; }
button { font-family: var(--font-ui); }
a { color: var(--amber); text-underline-offset: 2px; }
a:hover { color: var(--strong); }
:focus-visible { outline: 2px solid var(--amber); outline-offset: 2px; }

/* ── Unified sticky header, switcher & tab bar ── */
header.app-header {
  position: sticky;
  top: 0;
  z-index: 30;
  background: color-mix(in srgb, var(--panel) 94%, transparent);
  /* No backdrop blur: behind a 94%-opaque fill it was invisible, yet re-blurred on every scroll frame. */
  border-bottom: 1px solid var(--line);
  box-shadow: var(--shadow);
}
.header-inner {
  max-width: var(--page-max);
  margin: 0 auto;
}
.bar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px 14px;
  padding: 9px var(--page-pad-x);
  min-height: 50px;
}
.brand {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  font-weight: 700;
  color: var(--strong);
  font-size: 15px;
  letter-spacing: -0.01em;
  white-space: nowrap;
}
.brand-mark { color: var(--amber); font-size: 13px; line-height: 1; }
.switch {
  display: inline-flex;
  align-items: center;
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 2px;
  gap: 2px;
  flex-shrink: 0;
}
.switch a, .switch span {
  padding: 4px 10px;
  border-radius: 4px;
  font-size: 12.5px;
  font-weight: 500;
  line-height: 1.3;
  text-decoration: none;
  color: var(--muted);
  white-space: nowrap;
  transition: background .12s ease, color .12s ease;
}
.switch a:hover { color: var(--strong); background: var(--panel-2); }
.switch span, .switch [aria-current="page"] {
  background: var(--amber);
  color: var(--on-amber);
  font-weight: 700;
}
.right {
  margin-left: auto;
  display: flex;
  gap: 7px;
  align-items: center;
  flex-wrap: wrap;
}
nav.tabs {
  display: flex;
  align-items: center;
  gap: 2px;
  padding: 0 var(--page-pad-x);
  border-top: 1px solid color-mix(in srgb, var(--line) 55%, transparent);
  overflow-x: auto;
  scrollbar-width: thin;
}
nav.tabs button {
  background: none;
  border: 0;
  border-bottom: 2px solid transparent;
  padding: 8px 12px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--muted);
  cursor: pointer;
  white-space: nowrap;
  flex-shrink: 0;
}
nav.tabs button:hover { color: var(--strong); }
nav.tabs button[aria-selected="true"], nav.tabs button.active {
  color: var(--strong);
  border-bottom-color: var(--amber);
  font-weight: 700;
}

/* ── Main container & non-sticky context deck ── */
main, .wrap {
  max-width: var(--page-max);
  margin: 0 auto;
  padding: var(--page-pad-y) var(--page-pad-x) 42px;
}
.ctx-deck {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  margin-bottom: var(--grid-gap);
  box-shadow: var(--shadow);
  overflow: hidden;
}
.ctx-deck:empty { display: none; }
.ctx-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px 14px;
  padding: 8px 14px;
  font-size: 12px;
  border-top: 1px solid color-mix(in srgb, var(--line) 55%, transparent);
}
.ctx-row:first-child { border-top: 0; }
.ctx-row:empty { display: none; }
.ctx-row.subtle { background: color-mix(in srgb, var(--bg) 55%, var(--surface)); }

/* ── Unified 12-column responsive grid & cards ── */
.tab { display: none; }
.tab.on, .tab.active { display: block; }
.grid {
  display: grid;
  grid-template-columns: repeat(12, minmax(0, 1fr));
  gap: var(--grid-gap);
}
.grid > * { min-width: 0; }
.c12{grid-column:span 12}.c8{grid-column:span 8}.c7{grid-column:span 7}.c6{grid-column:span 6}.c5{grid-column:span 5}.c4{grid-column:span 4}
@media (max-width: 1024px) {
  .c8,.c7,.c6,.c5,.c4 { grid-column: span 12; }
  main, .wrap { padding: 14px 14px 36px; }
  .bar, nav.tabs { padding-left: 14px; padding-right: 14px; }
}
@media (max-width: 720px) {
  header.app-header { position: static; }
}
.box, .card {
  background: var(--surface);
  border: 1px solid var(--line);
  border-radius: var(--radius);
  padding: var(--card-pad);
  box-shadow: var(--shadow);
  min-width: 0;
}

/* ── Typography & semantic ink ── */
h2 {
  font-size: 14.5px;
  font-weight: 700;
  margin: 0 0 10px;
  color: var(--strong);
  letter-spacing: -0.005em;
  line-height: 1.35;
}
h3 {
  font-size: 13px;
  font-weight: 600;
  margin: 12px 0 6px;
  color: var(--strong);
  line-height: 1.35;
}
p { margin: 0 0 8px; max-width: 84ch; }
.muted { color: var(--muted); }
.good { color: var(--good); }
.warn { color: var(--warn); }
.bad, .liq { color: var(--bad); }
.amber { color: var(--amber); }
.blue { color: var(--blue); }

/* ── Buttons & segmented controls ── */
.btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 5px;
  min-height: 29px;
  padding: 4px 11px;
  background: var(--panel);
  border: 1px solid var(--line);
  color: var(--ink);
  border-radius: var(--radius-sm);
  cursor: pointer;
  white-space: nowrap;
  text-decoration: none;
  font-weight: 500;
  line-height: 1.25;
  transition: border-color .12s ease, background .12s ease, color .12s ease;
}
.btn:hover:not(:disabled) {
  border-color: var(--amber);
  color: var(--strong);
  background: var(--panel-2);
}
.btn.active {
  background: var(--amber);
  border-color: var(--amber);
  color: var(--on-amber);
  font-weight: 700;
}
.btn.go {
  background: var(--amber);
  border-color: var(--amber);
  color: var(--on-amber);
  font-weight: 700;
}
.btn.go:hover:not(:disabled) {
  filter: brightness(1.07);
  color: var(--on-amber);
  background: var(--amber);
}
.btn.good-btn {
  color: var(--good);
  border-color: color-mix(in srgb, var(--good) 55%, var(--line));
  background: var(--good-bg);
}
.btn.good-btn:hover:not(:disabled) {
  background: var(--good);
  border-color: var(--good);
  color: var(--on-amber);
  font-weight: 700;
}
.btn:disabled { opacity: .48; cursor: not-allowed; }
.seg {
  display: inline-flex;
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: 6px;
  padding: 2px;
  gap: 2px;
}
.seg button {
  background: transparent;
  border: 0;
  border-radius: 4px;
  padding: 4px 11px;
  color: var(--muted);
  cursor: pointer;
  font-weight: 500;
  white-space: nowrap;
  transition: background .12s ease, color .12s ease;
}
.seg button:hover { color: var(--strong); background: var(--panel); }
.seg button.on {
  background: var(--amber);
  color: var(--on-amber);
  font-weight: 700;
}

/* ── Badges, pills & scannable metric chips ── */
.badge, .pill {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 7px;
  border: 1px solid var(--line);
  border-radius: 4px;
  font-size: 11px;
  font-weight: 600;
  line-height: 1.35;
  white-space: nowrap;
  background: var(--panel);
  color: var(--ink);
}
.b-green, .pill.good {
  color: var(--good);
  border-color: color-mix(in srgb, var(--good) 48%, var(--line));
  background: var(--good-bg);
}
.b-amber, .pill.warn, .pill-WARN {
  color: var(--warn);
  border-color: color-mix(in srgb, var(--warn) 48%, var(--line));
  background: var(--warn-bg);
}
.b-red, .pill.bad, .pill-CRITICAL {
  color: var(--bad);
  border-color: color-mix(in srgb, var(--bad) 52%, var(--line));
  background: var(--bad-bg);
}
.b-blue, .pill.info, .pill-INFO {
  color: var(--blue);
  border-color: color-mix(in srgb, var(--blue) 48%, var(--line));
  background: var(--blue-bg);
}
.b-muted { color: var(--muted); border-color: var(--line); background: var(--panel); }

.mchips { display: flex; flex-wrap: wrap; gap: 5px; margin: 4px 0; }
.mchip {
  display: inline-flex;
  align-items: baseline;
  gap: 5px;
  padding: 2px 8px;
  border-radius: 5px;
  background: var(--panel);
  border: 1px solid color-mix(in srgb, var(--line) 80%, transparent);
  font-size: 11px;
  line-height: 1.4;
}
.mchip span { color: var(--muted); font-size: 10.5px; }
.mchip b { color: var(--strong); font-size: 11.5px; font-weight: 700; }
.mchip.good b { color: var(--good); }
.mchip.bad b { color: var(--bad); }
.mchip.warn b { color: var(--warn); }

.spark-box {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  vertical-align: middle;
}
.spark-svg { display: block; overflow: visible; flex-shrink: 0; }

/* ── Tables, sortable headers & in-cell magnitude bars ── */
.scroll { overflow-x: auto; max-width: 100%; }
table { width: 100%; border-collapse: collapse; font-size: 12.5px; }
th {
  text-align: left;
  color: var(--muted);
  font-family: var(--font-ui);
  font-weight: 600;
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  padding: 7px 10px 7px 0;
  border-bottom: 1px solid var(--line);
  white-space: nowrap;
  vertical-align: bottom;
}
th.sortable { cursor: pointer; user-select: none; transition: color .1s ease; }
th.sortable:hover { color: var(--strong); }
th.sortable::after { content: " ⇅"; opacity: 0.35; font-size: 9.5px; }
th.sortable.sort-asc { color: var(--amber); }
th.sortable.sort-asc::after { content: " ▲"; opacity: 1; }
th.sortable.sort-desc { color: var(--amber); }
th.sortable.sort-desc::after { content: " ▼"; opacity: 1; }
td {
  padding: 7px 10px 7px 0;
  border-bottom: 1px solid color-mix(in srgb, var(--line) 45%, transparent);
  vertical-align: middle;
}
tbody tr:nth-child(even) td { background: color-mix(in srgb, var(--panel) 26%, transparent); }
tbody tr:last-child td { border-bottom: 0; }
td.n, th.n, td.num, th.num { text-align: right; white-space: nowrap; }
tr.row:hover td, tr.clickable:hover td { background: color-mix(in srgb, var(--panel) 78%, transparent); }
tr.clickable { cursor: pointer; }
tr.clickable td:first-child { border-left: 2px solid transparent; padding-left: 6px; transition: border-color .12s ease; }
tr.clickable:hover td:first-child { border-left-color: color-mix(in srgb, var(--amber) 65%, transparent); }
tr.selected td { background: color-mix(in srgb, var(--amber) 11%, var(--panel)) !important; }
tr.selected td:first-child { border-left-color: var(--amber) !important; }
.sticky-tbl thead th {
  position: sticky;
  top: 0;
  z-index: 2;
  background: var(--surface);
  box-shadow: inset 0 -1px 0 var(--line);
}
.cbar {
  position: relative;
  background-image: linear-gradient(90deg, transparent calc(100% - var(--p, 0%)), color-mix(in srgb, var(--cbar-c, var(--c, var(--amber))) 22%, transparent) calc(100% - var(--p, 0%)));
  background-repeat: no-repeat;
  padding-right: 6px;
  border-radius: 3px;
}

/* ── Forms & inputs ── */
input:not([type="checkbox"]):not([type="radio"]):not([type="range"]),
select, textarea {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  padding: 5px 9px;
  min-height: var(--ctrl-h);
  color: var(--strong);
  transition: border-color .12s ease;
}
input:not([type="checkbox"]):not([type="radio"]):not([type="range"]):hover,
select:hover, textarea:hover { border-color: var(--line-strong); }
input:not([type="checkbox"]):not([type="radio"]):not([type="range"]):focus,
select:focus, textarea:focus { border-color: var(--amber); outline: none; }
input[type="range"] { accent-color: var(--amber); cursor: pointer; }
input[type="checkbox"] { accent-color: var(--amber); cursor: pointer; }
label.f {
  display: flex;
  flex-direction: column;
  gap: 4px;
  color: var(--muted);
  font-size: 11.5px;
  font-weight: 500;
  min-width: 0;
}
label.f input, label.f select, label.f textarea { width: 100%; min-width: 0; }

/* ── KPI strip ── */
.kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
  gap: 10px;
  margin: 10px 0;
}
.kpis.kpis-4 { grid-template-columns: repeat(4, minmax(0, 1fr)); }
@media (max-width: 900px) { .kpis.kpis-4 { grid-template-columns: repeat(2, minmax(0, 1fr)); } }
@media (max-width: 540px) { .kpis.kpis-4 { grid-template-columns: 1fr; } }
.kpi {
  background: var(--panel);
  border: 1px solid color-mix(in srgb, var(--line) 75%, transparent);
  border-radius: 6px;
  padding: 9px 12px;
  min-width: 0;
}
.kpi span {
  display: block;
  font-size: 11px;
  color: var(--muted);
  margin-bottom: 2px;
}
.kpi b {
  display: block;
  font-size: 14px;
  color: var(--strong);
  overflow-wrap: anywhere;
  line-height: 1.3;
}

/* ── Notices, callouts, pulse dot, skeleton, HUD tooltip & floating toast ── */
.notice {
  padding: 10px 14px;
  background: var(--panel);
  border: 1px solid color-mix(in srgb, var(--warn) 45%, var(--line));
  border-left: 3px solid var(--warn);
  border-radius: 6px;
  margin-bottom: 14px;
}
.notice.bad {
  border-color: color-mix(in srgb, var(--bad) 50%, var(--line));
  border-left-color: var(--bad);
  background: color-mix(in srgb, var(--bad-fill) 22%, var(--panel));
}
code {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: 4px;
  padding: 1px 5px;
  font-size: 0.9em;
  color: var(--strong);
  overflow-wrap: anywhere;
}
kbd, .kbd {
  display: inline-block;
  padding: 1px 5px;
  border: 1px solid var(--line-strong);
  border-radius: 4px;
  background: var(--bg);
  color: var(--muted);
  font-size: 11px;
  line-height: 1.3;
}
.pulse-dot {
  display: inline-block;
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: var(--good);
  box-shadow: 0 0 0 2px var(--good-bg);
}
.skel {
  height: 14px;
  border-radius: 4px;
  background: linear-gradient(90deg, var(--panel) 25%, var(--panel-2) 50%, var(--panel) 75%);
  background-size: 200% 100%;
  margin: 6px 0;
}
@media (prefers-reduced-motion: no-preference) {
  .skel { animation: skel-shimmer 1.3s ease-in-out infinite; }
  @keyframes skel-shimmer { 0% { background-position: 200% 0; } 100% { background-position: -200% 0; } }
}
#hud-tip {
  position: fixed;
  left: 0;
  top: 0;
  pointer-events: none;
  z-index: 80;
  display: none;
  max-width: 340px;
  padding: 7px 10px;
  border-radius: 6px;
  background: var(--glass);
  will-change: transform;
  border: 1px solid var(--line-strong);
  box-shadow: var(--shadow-lg);
  color: var(--strong);
  font: 11.5px/1.45 var(--font-mono);
  font-variant-numeric: tabular-nums;
}
#hud-toast {
  position: fixed;
  right: 18px;
  bottom: 18px;
  z-index: 90;
  padding: 9px 14px;
  border-radius: 7px;
  background: var(--glass);
  backdrop-filter: blur(10px);
  border: 1px solid var(--line-strong);
  border-left: 3px solid var(--amber);
  color: var(--strong);
  font-size: 12.5px;
  font-weight: 500;
  box-shadow: var(--shadow-lg);
  opacity: 0;
  transform: translateY(8px);
  pointer-events: none;
  transition: opacity .16s ease, transform .16s ease;
}
#hud-toast.show { opacity: 1; transform: translateY(0); }
#hud-toast.good { border-left-color: var(--good); }
#hud-toast.bad { border-left-color: var(--bad); }
#hud-toast.warn { border-left-color: var(--warn); }

/* ── Dialogs & unified command palette ── */
dialog {
  background: var(--surface);
  color: var(--ink);
  border: 1px solid var(--line-strong);
  border-radius: var(--radius-lg);
  padding: 0;
  width: min(740px, 96vw);
  max-height: 92vh;
  overflow-y: auto;
  box-shadow: var(--shadow-lg);
}
dialog::backdrop { background: rgba(0, 0, 0, 0.65); backdrop-filter: blur(2px); }
.dlg { padding: 18px 20px; }
.dlg header {
  position: static;
  background: none;
  border: 0;
  box-shadow: none;
  display: flex;
  align-items: center;
  gap: 10px;
  margin-bottom: 12px;
  padding-bottom: 10px;
  border-bottom: 1px solid var(--line);
}
.dlg header h2 { margin: 0; font-size: 16px; }
.dlg header .btn { margin-left: auto; }
.two { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 14px 18px; }
@media (max-width: 720px) { .two { grid-template-columns: 1fr; } }
.cmd-dlg { width: min(560px, 94vw); border-radius: var(--radius-lg); overflow: hidden; }
.cmd-input {
  width: 100%;
  padding: 13px 16px;
  border: 0 !important;
  border-bottom: 1px solid var(--line) !important;
  border-radius: 0 !important;
  background: var(--bg);
  color: var(--strong);
  font-size: 14px;
  outline: none;
}
.cmd-list { max-height: 320px; overflow-y: auto; padding: 6px; }
.cmd-item {
  width: 100%;
  text-align: left;
  background: none;
  border: 1px solid transparent;
  border-radius: 5px;
  padding: 8px 11px;
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 10px;
  cursor: pointer;
  color: var(--ink);
}
.cmd-item:hover, .cmd-item:focus {
  background: var(--panel);
  border-color: var(--amber);
  color: var(--strong);
  outline: none;
}
/* Price charts (pcMount; TradingView Lightweight Charts, vendored) */
.pc-host { position: relative; width: 100%; min-height: 160px; }
.pc-node, .pc-chart { position: absolute; inset: 0; }
.pc-read {
  position: absolute; top: 6px; left: 8px; z-index: 3; pointer-events: none;
  padding: 2px 7px; border-radius: 4px; background: var(--glass);
  font: 11px var(--font-mono); font-variant-numeric: tabular-nums; color: var(--muted); white-space: normal; max-width: calc(100% - 70px);
}
.pc-read b { color: var(--ink); font-weight: 600; }
.pc-read .up { color: var(--good); }
.pc-read .dn { color: var(--bad); }
.pc-fallback { width: 100%; height: 100%; }
.pc-fallback p { margin: 4px 0 0; font-size: 11.5px; }
/* Personalized Chart Read & Playbook panel (shared by /crypto and /desk) */
.cr-panel {
  margin-top: 10px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--amber);
  border-radius: var(--radius);
  background: color-mix(in srgb, var(--panel) 78%, var(--bg));
  padding: 11px 13px;
  box-shadow: var(--shadow);
}
.cr-panel.tone-good { border-left-color: var(--good); }
.cr-panel.tone-warn { border-left-color: var(--warn); }
.cr-panel.tone-bad { border-left-color: var(--bad); }
.cr-panel.tone-info { border-left-color: var(--blue); }
.cr-panel.tone-long { border-left-color: var(--long); }
.cr-panel.tone-short { border-left-color: var(--short); }
.cr-panel.tone-muted { border-left-color: var(--line-strong); }
.cr-panel.cr-compact { padding: 9px 11px; margin-top: 8px; }
.cr-head {
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px 9px;
  margin-bottom: 6px;
}
.cr-kicker {
  font-size: 10px; font-weight: 700; letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--muted);
}
.cr-stance {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 700;
  font-family: var(--font-mono); letter-spacing: 0.02em;
  border: 1px solid color-mix(in srgb, var(--amber) 55%, var(--line));
  background: color-mix(in srgb, var(--amber) 13%, var(--bg)); color: var(--strong);
}
.cr-stance.tone-good { border-color: color-mix(in srgb, var(--good) 55%, var(--line)); background: var(--good-bg); color: var(--good); }
.cr-stance.tone-warn { border-color: color-mix(in srgb, var(--warn) 60%, var(--line)); background: var(--warn-bg); color: var(--warn); }
.cr-stance.tone-bad { border-color: color-mix(in srgb, var(--bad) 60%, var(--line)); background: var(--bad-bg); color: var(--bad); }
.cr-stance.tone-info { border-color: color-mix(in srgb, var(--blue) 55%, var(--line)); background: var(--blue-bg); color: var(--blue); }
.cr-stance.tone-long { border-color: color-mix(in srgb, var(--long) 55%, var(--line)); background: color-mix(in srgb, var(--long) 13%, var(--bg)); color: var(--long); }
.cr-stance.tone-short { border-color: color-mix(in srgb, var(--short) 55%, var(--line)); background: color-mix(in srgb, var(--short) 13%, var(--bg)); color: var(--short); }
.cr-iv {
  display: inline-flex; align-items: center; padding: 2px 7px; border-radius: 4px;
  font-size: 10.5px; font-weight: 700; font-family: var(--font-mono);
  background: var(--bg); border: 1px solid var(--line-strong); color: var(--strong);
}
.cr-pills { display: flex; flex-wrap: wrap; gap: 5px; margin-left: auto; align-items: center; }
.cr-pill {
  display: inline-flex; align-items: center; gap: 4px; padding: 2px 7px; border-radius: 5px;
  font-size: 11px; font-family: var(--font-mono); font-variant-numeric: tabular-nums;
  background: var(--bg); border: 1px solid var(--line); color: var(--muted);
}
.cr-pill b { color: var(--strong); font-weight: 700; }
.cr-pill.good b { color: var(--good); }
.cr-pill.warn b { color: var(--warn); }
.cr-pill.bad b { color: var(--bad); }
.cr-headline {
  margin: 0 0 8px; font-size: 13px; font-weight: 600; color: var(--strong); line-height: 1.45;
}
.cr-compact .cr-headline { font-size: 12.2px; margin-bottom: 6px; }
.cr-mtf {
  display: flex; flex-wrap: wrap; gap: 5px; margin: 0 0 8px;
}
.cr-mtf-chip {
  display: inline-flex; align-items: center; gap: 5px; padding: 3px 8px; border-radius: 5px;
  border: 1px solid var(--line); background: var(--bg); color: var(--muted);
  font-size: 11px; font-family: var(--font-mono); cursor: pointer;
  transition: border-color .12s, background .12s, color .12s;
}
.cr-mtf-chip:hover { border-color: var(--line-strong); color: var(--strong); }
.cr-mtf-chip.on {
  border-color: var(--amber); background: color-mix(in srgb, var(--amber) 13%, var(--panel));
  color: var(--strong); font-weight: 700;
}
.cr-mtf-chip i { display: inline-block; width: 6px; height: 6px; border-radius: 50%; background: var(--muted); }
.cr-mtf-chip.t-long i, .cr-mtf-chip.t-good i { background: var(--good); }
.cr-mtf-chip.t-short i, .cr-mtf-chip.t-bad i { background: var(--bad); }
.cr-mtf-chip.t-warn i { background: var(--warn); }
.cr-mtf-chip.t-info i { background: var(--blue); }
.cr-live-note {
  margin: 0 0 8px; padding: 6px 9px; border-radius: 5px;
  border: 1px solid color-mix(in srgb, var(--warn) 50%, var(--line));
  background: var(--warn-bg); color: var(--ink); font-size: 11.5px;
  display: flex; flex-wrap: wrap; align-items: center; gap: 6px 10px;
}
.cr-live-note.info { border-color: color-mix(in srgb, var(--blue) 48%, var(--line)); background: var(--blue-bg); }
.cr-live-note.good { border-color: color-mix(in srgb, var(--good) 48%, var(--line)); background: var(--good-bg); }
.cr-live-note .btn { min-height: 22px; padding: 1px 8px; font-size: 11px; }
.cr-grid {
  display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px;
}
.cr-compact .cr-grid { grid-template-columns: 1fr; gap: 7px; }
@media (max-width: 860px) { .cr-grid { grid-template-columns: 1fr; } }
.cr-col {
  background: var(--bg); border: 1px solid color-mix(in srgb, var(--line) 80%, transparent);
  border-radius: 6px; padding: 8px 10px; min-width: 0;
}
.cr-col-h {
  font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.055em;
  color: var(--muted); margin: 0 0 5px; display: flex; justify-content: space-between; align-items: center;
}
.cr-list { margin: 0; padding-left: 15px; font-size: 12px; color: var(--ink); line-height: 1.45; }
.cr-list li { margin-bottom: 4px; }
.cr-list li:last-child { margin-bottom: 0; }
.cr-act-main { margin: 0 0 6px; font-size: 12px; color: var(--strong); font-weight: 600; line-height: 1.45; }
.cr-act-row { font-size: 11.5px; color: var(--muted); margin: 3px 0; line-height: 1.4; }
.cr-act-row b { color: var(--ink); font-weight: 600; }
.cr-acts { display: flex; flex-wrap: wrap; gap: 5px; margin-top: 7px; }
.cr-acts .btn { min-height: 24px; padding: 2px 9px; font-size: 11px; }
.cr-fac-wrap {
  margin-top: 8px; border-top: 1px solid color-mix(in srgb, var(--line) 70%, transparent); padding-top: 7px;
}
.cr-fac-wrap summary {
  cursor: pointer; list-style: none; display: flex; align-items: center; justify-content: space-between;
  gap: 8px; font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em;
  color: var(--muted); user-select: none; padding: 2px 0;
}
.cr-fac-wrap summary::-webkit-details-marker { display: none; }
.cr-fac-wrap summary::before { content: "▸ "; color: var(--amber); }
.cr-fac-wrap[open] summary::before { content: "▾ "; }
.cr-fac-list { display: flex; flex-direction: column; gap: 5px; margin-top: 6px; }
.cr-fac {
  display: grid; grid-template-columns: minmax(115px, 1.1fr) minmax(110px, 1fr) auto auto;
  gap: 3px 8px; align-items: baseline; padding: 6px 8px; border-radius: 5px;
  background: var(--bg); border: 1px solid color-mix(in srgb, var(--line) 75%, transparent);
  font-size: 11.5px;
}
.cr-compact .cr-fac { grid-template-columns: minmax(90px, 1fr) auto; }
.cr-fac-n { font-weight: 700; color: var(--strong); }
.cr-fac-m { font-family: var(--font-mono); font-size: 11px; color: var(--ink); font-variant-numeric: tabular-nums; }
.cr-fac-m.sig-bullish { color: var(--good); }
.cr-fac-m.sig-bearish { color: var(--bad); }
.cr-fac-m.sig-caution { color: var(--warn); }
.cr-fac-m.sig-pinning, .cr-fac-m.sig-info, .cr-fac-m.sig-expansion { color: var(--blue); }
.cr-pips { font-family: var(--font-mono); font-size: 10px; letter-spacing: 1px; color: var(--amber); white-space: nowrap; }
.cr-pips span { opacity: 0.25; }
.cr-ev {
  display: inline-block; padding: 1px 5px; border-radius: 3px; font-size: 9.5px; font-weight: 700;
  font-family: var(--font-mono); border: 1px solid var(--line); color: var(--muted); background: var(--panel);
  white-space: nowrap;
}
.cr-ev.ev-good { color: var(--good); border-color: color-mix(in srgb, var(--good) 45%, var(--line)); background: var(--good-bg); }
.cr-ev.ev-warn { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 50%, var(--line)); background: var(--warn-bg); }
.cr-ev.ev-bad { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 50%, var(--line)); background: var(--bad-bg); }
.cr-fac-why { grid-column: 1 / -1; font-size: 11.5px; color: var(--muted); line-height: 1.4; }
.cr-foot { margin: 7px 0 0; font-size: 10.5px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
[data-density="compact"] .cr-panel { padding: 8px 10px; }
[data-density="compact"] .cr-headline { font-size: 12px; margin-bottom: 5px; }
[data-density="compact"] .cr-col { padding: 6px 8px; }
[data-density="compact"] .cr-fac { padding: 4px 7px; font-size: 11px; }
/* Pre-Trade Thesis Lock & Path Forensics (shared by /crypto and /desk) */
.thesis-lock {
  margin: 8px 0;
  padding: 8px 10px;
  border: 1px solid var(--line);
  border-left: 3px solid var(--blue);
  border-radius: var(--radius-sm);
  background: color-mix(in srgb, var(--panel) 72%, var(--bg));
}
.thesis-lock-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 6px 10px;
  margin-bottom: 6px;
  font-size: 10.5px;
  font-weight: 700;
  letter-spacing: 0.05em;
  text-transform: uppercase;
  color: var(--muted);
}
.thesis-lock-row {
  display: grid;
  grid-template-columns: minmax(150px, 1.8fr) minmax(120px, 0.9fr);
  gap: 7px;
  align-items: center;
}
@media (max-width: 720px) { .thesis-lock-row { grid-template-columns: 1fr; } }
.thesis-lock input, .thesis-lock select {
  width: 100%;
  min-height: var(--ctrl-h);
  padding: 4px 8px;
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  background: var(--bg);
  color: var(--strong);
  font-size: 12px;
}
.thesis-lock-meta {
  display: inline-flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 5px;
}
.pf-kpis {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(145px, 1fr));
  gap: 8px;
  margin-bottom: 12px;
}
.pf-kpi {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  padding: 7px 10px;
}
.pf-kpi span {
  display: block;
  font-size: 10px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--muted);
}
.pf-kpi b {
  display: block;
  margin-top: 2px;
  font-size: 13.5px;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  color: var(--strong);
}
.pf-kpi small {
  display: block;
  margin-top: 2px;
  font-size: 10.5px;
  color: var(--muted);
}
.pf-charts {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}
@media (max-width: 960px) { .pf-charts { grid-template-columns: 1fr; } }
.pf-chart-box {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  padding: 10px 12px;
  min-width: 0;
}
.pf-chart-box h3 {
  margin: 0 0 6px;
  font-size: 12px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
}
.pf-prog {
  height: 7px;
  border-radius: 999px;
  background: var(--panel);
  border: 1px solid var(--line);
  overflow: hidden;
  margin: 6px 0;
}
.pf-prog > i {
  display: block;
  height: 100%;
  background: var(--amber);
}
.pf-greek-bar {
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin: 6px 0 10px;
}
.pf-tag {
  display: inline-flex;
  align-items: center;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
  font-family: var(--font-mono);
  border: 1px solid var(--line);
  background: var(--panel);
  color: var(--ink);
  white-space: nowrap;
}
.pf-tag.stance {
  border-color: color-mix(in srgb, var(--blue) 45%, var(--line));
  background: var(--blue-bg);
  color: var(--blue);
}
.pf-tag.setup {
  border-color: color-mix(in srgb, var(--amber) 45%, var(--line));
  background: color-mix(in srgb, var(--amber) 12%, var(--bg));
  color: var(--amber);
}
.pf-note {
  display: block;
  font-size: 11px;
  color: var(--muted);
  max-width: 280px;
  white-space: normal;
  line-height: 1.35;
}
.pf-svg {
  width: 100%;
  height: auto;
  display: block;
}
.pf-svg text {
  fill: var(--muted);
  font-size: 10px;
  font-family: var(--font-mono);
}
[data-density="compact"] .thesis-lock { padding: 6px 8px; margin: 6px 0; }
[data-density="compact"] .pf-kpi { padding: 5px 8px; }
[data-density="compact"] .pf-kpi b { font-size: 12.5px; }
[data-density="compact"] .pf-chart-box { padding: 8px 10px; }

/* ── Unified Cross-Desk Portfolio Greeks & Crisis Stress Test (Phase 3) ── */
.up-badge {
  display: inline-flex;
  align-items: center;
  gap: 5px;
  padding: 3px 9px;
  border-radius: 999px;
  font-size: 11px;
  font-weight: 700;
  font-family: var(--font-mono);
  font-variant-numeric: tabular-nums;
  border: 1px solid var(--line);
  background: var(--bg);
  color: var(--ink);
  cursor: pointer;
  white-space: nowrap;
}
.up-badge.tone-cool { color: var(--good); border-color: color-mix(in srgb, var(--good) 45%, var(--line)); background: var(--good-bg); }
.up-badge.tone-normal { color: var(--blue); border-color: color-mix(in srgb, var(--blue) 45%, var(--line)); background: var(--blue-bg); }
.up-badge.tone-elevated { color: var(--warn); border-color: color-mix(in srgb, var(--warn) 55%, var(--line)); background: var(--warn-bg); }
.up-badge.tone-hot { color: var(--bad); border-color: color-mix(in srgb, var(--bad) 65%, var(--line)); background: var(--bad-bg); }
.up-corr-strip {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 7px 14px;
  padding: 8px 11px;
  margin: 8px 0 12px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line);
  border-left: 3px solid var(--blue);
  background: var(--bg);
  font-size: 12px;
}
.up-sleeve-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
  gap: 8px;
  margin: 0 0 12px;
}
.up-sleeve {
  background: var(--bg);
  border: 1px solid var(--line);
  border-radius: var(--radius-sm);
  padding: 8px 10px;
  font-size: 11.5px;
}
.up-sleeve b { display: block; color: var(--strong); font-size: 12px; margin-bottom: 3px; }
.up-shock-tbl { width: 100%; border-collapse: collapse; font-size: 12px; }
.up-shock-tbl th, .up-shock-tbl td {
  padding: 6px 8px;
  border-bottom: 1px solid color-mix(in srgb, var(--line) 55%, transparent);
  font-variant-numeric: tabular-nums;
}
.up-shock-tbl th { text-align: right; color: var(--muted); font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.04em; }
.up-shock-tbl th:first-child, .up-shock-tbl td:first-child { text-align: left; }
.up-shock-tbl td { text-align: right; font-family: var(--font-mono); }
.up-shock-tbl td:first-child { font-family: var(--font-sans); font-weight: 600; color: var(--strong); }
.up-liq-warn {
  display: inline-block;
  margin-left: 6px;
  padding: 1px 6px;
  border-radius: 4px;
  font-size: 10px;
  font-weight: 700;
  color: var(--bad);
  background: var(--bad-bg);
  border: 1px solid color-mix(in srgb, var(--bad) 55%, var(--line));
}
[data-density="compact"] .up-corr-strip { padding: 6px 9px; margin: 6px 0 8px; font-size: 11.5px; }
[data-density="compact"] .up-sleeve { padding: 6px 8px; }
[data-density="compact"] .up-shock-tbl th, [data-density="compact"] .up-shock-tbl td { padding: 4px 6px; font-size: 11.5px; }

/* ── Execution Edge Coach & H4 Timing Banner (Phase 4) ── */
.ec-banner {
  padding: 9px 12px;
  margin: 0 0 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line);
  border-left: 4px solid var(--blue);
  background: var(--bg);
  font-size: 12px;
  line-height: 1.4;
}
.ec-banner.sev-danger {
  border-left-color: var(--bad);
  border-color: color-mix(in srgb, var(--bad) 55%, var(--line));
  background: color-mix(in srgb, var(--bad-bg) 85%, var(--bg));
}
.ec-banner.sev-warn {
  border-left-color: var(--warn);
  border-color: color-mix(in srgb, var(--warn) 50%, var(--line));
  background: color-mix(in srgb, var(--warn-bg) 75%, var(--bg));
}
.ec-banner.sev-optimal {
  border-left-color: var(--good);
  border-color: color-mix(in srgb, var(--good) 45%, var(--line));
  background: color-mix(in srgb, var(--good-bg) 75%, var(--bg));
}
.ec-banner-head {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  font-weight: 700;
  color: var(--strong);
  margin-bottom: 3px;
}
.ec-banner-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 6px 14px;
  margin-top: 4px;
  font-size: 11px;
  color: var(--muted);
}
[data-density="compact"] .ec-banner { padding: 6px 9px; margin: 0 0 7px; font-size: 11.5px; }

/* ── Weekly Quant Review 2x2 Matrix & Soft Tilt Cooldown Banner (Phase 5) ── */
.wr-matrix {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 8px;
  margin: 8px 0 12px;
}
@media (max-width: 680px) { .wr-matrix { grid-template-columns: 1fr; } }
.wr-cell {
  background: var(--bg);
  border: 1px solid var(--line);
  border-left: 3px solid var(--line);
  border-radius: var(--radius-sm);
  padding: 9px 11px;
  font-size: 12px;
}
.wr-cell.good-good { border-left-color: var(--good); background: color-mix(in srgb, var(--good-bg) 55%, var(--bg)); }
.wr-cell.good-bad { border-left-color: var(--blue); background: color-mix(in srgb, var(--blue-bg) 45%, var(--bg)); }
.wr-cell.bad-good { border-left-color: var(--warn); background: color-mix(in srgb, var(--warn-bg) 60%, var(--bg)); }
.wr-cell.bad-bad { border-left-color: var(--bad); background: color-mix(in srgb, var(--bad-bg) 70%, var(--bg)); }
.wr-cell-head { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; margin-bottom: 3px; }
.wr-cell-head b { color: var(--strong); font-size: 12px; }
.tilt-banner {
  padding: 9px 12px;
  margin: 0 0 10px;
  border-radius: var(--radius-sm);
  border: 1px solid color-mix(in srgb, var(--warn) 60%, var(--line));
  border-left: 4px solid var(--warn);
  background: color-mix(in srgb, var(--warn-bg) 80%, var(--bg));
  font-size: 12px;
  line-height: 1.4;
}
.tilt-banner.high {
  border-color: color-mix(in srgb, var(--bad) 65%, var(--line));
  border-left-color: var(--bad);
  background: color-mix(in srgb, var(--bad-bg) 85%, var(--bg));
}
.tilt-ack {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  margin-top: 6px;
  font-size: 11.5px;
  font-weight: 600;
  color: var(--strong);
  cursor: pointer;
}
[data-density="compact"] .wr-cell { padding: 6px 8px; font-size: 11.5px; }
[data-density="compact"] .tilt-banner { padding: 6px 9px; margin: 0 0 7px; font-size: 11.5px; }

/* ── Locked-Study Mission Control (Phase 6) ── */
.mc-guard {
  padding: 8px 11px;
  margin: 0 0 10px;
  border-radius: var(--radius-sm);
  border: 1px solid color-mix(in srgb, var(--blue) 45%, var(--line));
  border-left: 3px solid var(--blue);
  background: color-mix(in srgb, var(--blue-bg) 55%, var(--bg));
  font-size: 12px;
  color: var(--ink);
}
.mc-alerts {
  display: grid;
  gap: 6px;
  margin: 0 0 10px;
}
.mc-alert-item {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 7px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid color-mix(in srgb, var(--bad) 55%, var(--line));
  border-left: 3px solid var(--bad);
  background: color-mix(in srgb, var(--bad-bg) 70%, var(--bg));
  font-size: 12px;
}
.mc-alert-item.warn {
  border-color: color-mix(in srgb, var(--warn) 55%, var(--line));
  border-left-color: var(--warn);
  background: color-mix(in srgb, var(--warn-bg) 65%, var(--bg));
}
[data-density="compact"] .mc-guard, [data-density="compact"] .mc-alert-item { padding: 5px 8px; font-size: 11.5px; }
.mc-cloud {
  display: grid;
  gap: 5px;
  margin: 0 0 10px;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line);
  background: color-mix(in srgb, var(--panel) 80%, var(--bg));
  font-size: 12px;
}
.mc-cloud-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; }
.mc-cloud-job { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; }
.mc-cloud-age { margin-left: auto; font-size: 11px; }
[data-density="compact"] .mc-cloud { padding: 5px 8px; font-size: 11.5px; }

/* ── O1 20-fill sprint, post-fill markouts & Core holdings editor (/desk Tab 4) ── */
.o1-sprint {
  display: grid;
  gap: 5px;
  margin: 0 0 10px;
  padding: 8px 10px;
  border-radius: var(--radius-sm);
  border: 1px solid var(--line);
  border-left: 3px solid var(--blue);
  background: color-mix(in srgb, var(--panel) 80%, var(--bg));
  font-size: 12px;
}
.o1-sprint-head { display: flex; flex-wrap: wrap; align-items: center; gap: 4px 10px; }
.o1-sprint-actions { margin-left: auto; display: inline-flex; flex-wrap: wrap; gap: 6px; }
.o1-bar, .fly-bar { height: 6px; border-radius: 3px; background: color-mix(in srgb, var(--line) 70%, var(--bg)); overflow: hidden; }
.o1-bar > span, .fly-bar > span { display: block; height: 100%; background: var(--blue); }
.markout-row {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 6px 10px;
  padding: 6px 0;
  border-bottom: 1px solid var(--line);
  font-size: 12px;
}
.core-hold-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin-bottom: 4px; }
.core-tbl .inp { width: 100%; min-width: 64px; }
/* ── Mastery Flywheel (/decide Weekly Review) ── */
.fly-strip { margin: 8px 0; padding: 8px 10px; border-radius: var(--radius-sm); border: 1px solid var(--line); font-size: 12px; }
.fly-head { display: flex; flex-wrap: wrap; align-items: baseline; gap: 4px 10px; margin-bottom: 6px; }
.fly-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 8px; }
.fly-cell { display: grid; gap: 3px; }
.fly-cell > span { color: var(--muted); font-size: 11px; }
[data-density="compact"] .o1-sprint, [data-density="compact"] .fly-strip { padding: 5px 8px; font-size: 11.5px; }
"""


UI_KIT_JS = r"""
// ---- shared quant UI kit (src/web_chrome.py) ----
const DENSITY_KEY = 'options-desk-density';
function _applyDensity(d) {
  const mode = d === 'compact' ? 'compact' : 'comfortable';
  document.documentElement.setAttribute('data-density', mode);
  const b = document.getElementById('b-density');
  if (b) b.textContent = mode === 'compact' ? '≡ Compact' : '☰ Cozy';
  return mode;
}
function toggleDensity() {
  const cur = document.documentElement.getAttribute('data-density') === 'compact' ? 'compact' : 'comfortable';
  const nxt = cur === 'compact' ? 'comfortable' : 'compact';
  _applyDensity(nxt);
  try { localStorage.setItem(DENSITY_KEY, nxt); } catch {}
  showHudToast('Density: ' + (nxt === 'compact' ? 'Compact (Bloomberg)' : 'Comfortable'), 'info');
}
(function _initDensity() {
  let saved = null;
  try { saved = localStorage.getItem(DENSITY_KEY); } catch {}
  _applyDensity(saved || 'comfortable');
  window.addEventListener('storage', ev => {
    if (ev.key === DENSITY_KEY && ev.newValue) _applyDensity(ev.newValue);
  });
})();

let _hudToastTimer = null;
function showHudToast(msg, tone) {
  let el = document.getElementById('hud-toast');
  if (!el) {
    el = document.createElement('div');
    el.id = 'hud-toast';
    el.setAttribute('role', 'status');
    document.body.appendChild(el);
  }
  el.textContent = String(msg || '');
  el.className = 'show' + (tone ? ' ' + tone : '');
  clearTimeout(_hudToastTimer);
  _hudToastTimer = setTimeout(() => el.classList.remove('show'), 2400);
}

// Hover tooltip. Mouse moves arrive every frame: the HTML is re-parsed and measured only when it changes,
// and the box moves by transform, so a plain move costs no layout.
let _hudTipHtml = null, _hudTipW = 200, _hudTipH = 40;
function hudTip(e, html) {
  let el = document.getElementById('hud-tip');
  if (!el) {
    el = document.createElement('div');
    el.id = 'hud-tip';
    document.body.appendChild(el);
  }
  if (!e || !html) { el.style.display = 'none'; _hudTipHtml = null; return; }
  if (html !== _hudTipHtml) {
    el.innerHTML = html;
    el.style.display = 'block';
    _hudTipHtml = html;
    _hudTipW = el.offsetWidth || 200;
    _hudTipH = el.offsetHeight || 40;
  }
  let x = e.clientX + 14, y = e.clientY + 14;
  if (x + _hudTipW > window.innerWidth - 10) x = Math.max(8, e.clientX - _hudTipW - 14);
  if (y + _hudTipH > window.innerHeight - 10) y = Math.max(8, e.clientY - _hudTipH - 14);
  el.style.transform = `translate3d(${x}px,${y}px,0)`;
}

let _sparkUid = 0;
function sparkSvg(vals, opts) {
  const arr = (Array.isArray(vals) ? vals : []).filter(v => typeof v === 'number' && isFinite(v));
  if (arr.length < 2) return '';
  const o = opts || {};
  const W = o.w || 74, H = o.h || 22, pad = 2.5;
  const lo = Math.min(...arr), hi = Math.max(...arr), span = hi - lo || Math.abs(hi) * 0.01 || 1;
  const xOf = i => pad + (i / (arr.length - 1)) * (W - 2 * pad);
  const yOf = v => pad + (1 - (v - lo) / span) * (H - 2 * pad);
  const up = arr[arr.length - 1] >= arr[0];
  const col = o.color || (up ? 'var(--good)' : 'var(--bad)');
  const gid = 'spg' + (++_sparkUid);
  const pts = arr.map((v, i) => xOf(i).toFixed(1) + ',' + yOf(v).toFixed(1));
  const area = `${xOf(0).toFixed(1)},${(H - pad).toFixed(1)} ${pts.join(' ')} ${xOf(arr.length - 1).toFixed(1)},${(H - pad).toFixed(1)}`;
  const lx = xOf(arr.length - 1).toFixed(1), ly = yOf(arr[arr.length - 1]).toFixed(1);
  return `<svg class="spark-svg" viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" aria-hidden="true">` +
    `<defs><linearGradient id="${gid}" x1="0" y1="0" x2="0" y2="1"><stop offset="0%" stop-color="${col}" stop-opacity="0.28"/><stop offset="100%" stop-color="${col}" stop-opacity="0.02"/></linearGradient></defs>` +
    `<polygon points="${area}" fill="url(#${gid})"/>` +
    `<polyline fill="none" stroke="${col}" stroke-width="1.5" stroke-linejoin="round" stroke-linecap="round" points="${pts.join(' ')}"/>` +
    `<circle cx="${lx}" cy="${ly}" r="2.1" fill="${col}"/></svg>`;
}

function vixCurveSvg(vc, termLabel) {
  if (!vc || typeof vc !== 'object') return '';
  const order = [['vix9d', '9D'], ['vix', '30D'], ['vix3m', '3M'], ['vix6m', '6M']];
  const pts = order.map(([k, lbl], i) => ({ i, k, lbl, v: Number(vc[k]) })).filter(p => isFinite(p.v) && p.v > 0);
  if (pts.length < 2) return '';
  const W = 270, H = 74, pL = 32, pR = 14, pT = 14, pB = 20;
  const vs = pts.map(p => p.v);
  const yMin = Math.min(...vs) * 0.90, yMax = Math.max(...vs) * 1.10 + 0.5;
  const xOf = idx => pL + (idx / Math.max(1, pts.length - 1)) * (W - pL - pR);
  const yOf = v => pT + (1 - (v - yMin) / (yMax - yMin)) * (H - pT - pB);
  const inv = String(termLabel || '').toUpperCase().includes('BACKWARD') || pts[0].v > pts[pts.length - 1].v * 1.03;
  const col = inv ? 'var(--bad)' : 'var(--good)';
  const path = pts.map((p, idx) => (idx ? 'L' : 'M') + xOf(idx).toFixed(1) + ',' + yOf(p.v).toFixed(1)).join(' ');
  const area = `M${xOf(0).toFixed(1)},${(H - pB).toFixed(1)} ` + pts.map((p, idx) => `L${xOf(idx).toFixed(1)},${yOf(p.v).toFixed(1)}`).join(' ') + ` L${xOf(pts.length - 1).toFixed(1)},${(H - pB).toFixed(1)} Z`;
  const dots = pts.map((p, idx) => {
    const cx = xOf(idx).toFixed(1), cy = yOf(p.v).toFixed(1);
    return `<circle cx="${cx}" cy="${cy}" r="3" fill="${col}" stroke="var(--bg)" stroke-width="1.2"/>` +
      `<text x="${cx}" y="${(yOf(p.v) - 6).toFixed(1)}" text-anchor="middle" style="fill:var(--strong);font-size:9.5px">${p.v.toFixed(1)}</text>` +
      `<text x="${cx}" y="${H - 4}" text-anchor="middle" style="fill:var(--muted);font-size:9px">${p.lbl}</text>`;
  }).join('');
  return `<svg viewBox="0 0 ${W} ${H}" style="width:100%;max-width:${W}px;height:auto" role="img" aria-label="CBOE VIX term structure">` +
    `<line x1="${pL}" y1="${pT}" x2="${W - pR}" y2="${pT}" stroke="var(--line)" stroke-opacity=".4" stroke-dasharray="2,3"/>` +
    `<line x1="${pL}" y1="${H - pB}" x2="${W - pR}" y2="${H - pB}" stroke="var(--line)" stroke-opacity=".6"/>` +
    `<text x="${pL - 5}" y="${pT + 3}" text-anchor="end" style="fill:var(--muted);font-size:9px">${yMax.toFixed(0)}</text>` +
    `<text x="${pL - 5}" y="${H - pB}" text-anchor="end" style="fill:var(--muted);font-size:9px">${yMin.toFixed(0)}</text>` +
    `<path d="${area}" fill="${col}" fill-opacity="0.14"/>` +
    `<path d="${path}" fill="none" stroke="${col}" stroke-width="2" stroke-linejoin="round"/>` +
    dots + `</svg>`;
}

function _parseSortVal(txt) {
  const s = String(txt || '').trim();
  if (!s || s === '—' || s === '-' || s.toLowerCase() === 'n/a') return null;
  if (/^\d{4}-\d{2}-\d{2}/.test(s)) return Date.parse(s.slice(0, 10)) || s;
  const m = s.replace(/,/g, '').match(/^([+-]?\$?\s*[+-]?\d+(?:\.\d+)?)([BMK](?![a-z])|[%xR])?/);
  if (m) {
    let v = parseFloat(m[1].replace(/[$\s]/g, ''));
    if (isFinite(v)) {
      const suf = m[2] || '';
      if (suf === 'B') v *= 1e9;
      else if (suf === 'M') v *= 1e6;
      else if (suf === 'K') v *= 1e3;
      return v;
    }
  }
  return s.toLowerCase();
}

function wireSortableTables(root) {
  const scope = root || document;
  scope.querySelectorAll('table').forEach(tbl => {
    if (tbl.classList.contains('mx') || tbl.classList.contains('hm') || tbl.classList.contains('no-sort')) return;
    if (tbl.dataset.sortWired) return;
    const thead = tbl.tHead, tbody = tbl.tBodies && tbl.tBodies[0];
    if (!thead || !tbody || !thead.rows.length) return;
    tbl.dataset.sortWired = '1';
    const ths = Array.from(thead.rows[0].cells);
    ths.forEach((th, ci) => {
      const label = (th.textContent || '').trim();
      if (!label || /^(stage|action|liquidation rail|why|21d|trend|signs)$/i.test(label)) return;
      th.classList.add('sortable');
      th.addEventListener('click', () => {
        tbody.querySelectorAll('tr.sd-more').forEach(r => r.remove());
        const rows = Array.from(tbody.rows).filter(r => r.cells.length > ci);
        if (rows.length < 2) return;
        const dir = th.classList.contains('sort-desc') ? 1 : -1;
        ths.forEach(h => h.classList.remove('sort-asc', 'sort-desc'));
        th.classList.add(dir === 1 ? 'sort-asc' : 'sort-desc');
        rows.sort((a, b) => {
          const ca = a.cells[ci], cb = b.cells[ci];
          const va = _parseSortVal(ca.dataset.sort != null ? ca.dataset.sort : ca.textContent);
          const vb = _parseSortVal(cb.dataset.sort != null ? cb.dataset.sort : cb.textContent);
          if (va === null && vb === null) return 0;
          if (va === null) return 1;
          if (vb === null) return -1;
          if (typeof va === 'number' && typeof vb === 'number') return (va - vb) * dir;
          return String(va).localeCompare(String(vb)) * dir;
        });
        rows.forEach(r => tbody.appendChild(r));
      });
    });
  });
}

(function _watchTables() {
  const run = () => wireSortableTables(document);
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', run);
  else run();
  if (typeof MutationObserver !== 'undefined') {
    let t = null;
    new MutationObserver(() => {
      clearTimeout(t);
      t = setTimeout(run, 80);
    }).observe(document.body, { childList: true, subtree: true });
  }
})();

function metricChipsHtml(text) {
  const s = String(text || '');
  const specs = [
    ['Sharpe', /Sharpe\s+([+-]?\d+(?:\.\d+)?)/i, ''],
    ['PF', /\bPF\s+(\d+(?:\.\d+)?)/i, 'good'],
    ['Win', /(?:^|[^\d.+-])(\d{2,3}%)\s*(?:\[|\(n=)/i, 'good'],
    ['Avg', /Avg\s+([+-]\d+(?:\.\d+)?%)/i, ''],
    ['DD', /(?:Drawdown|AvgLoss)\s+(-?\d+(?:\.\d+)?%)/i, 'bad'],
    ['12-1m', /12-1m\s+([+-]?\d+(?:\.\d+)?%)/i, 'good'],
    ['vs 200d', /([+-]?\d+(?:\.\d+)?%)\s+vs\s+200d/i, ''],
    ['RSI2', /RSI2?=(\d+(?:\.\d+)?)/i, 'warn'],
    ['Fric', /Fric\s+(\d+(?:\.\d+)?%)/i, ''],
  ];
  const out = [];
  for (const [lbl, re, tone] of specs) {
    const m = s.match(re);
    if (!m) continue;
    let cls = tone;
    if (!cls && m[1].startsWith('+')) cls = 'good';
    else if (!cls && m[1].startsWith('-')) cls = 'bad';
    out.push(`<span class="mchip ${cls}"><span>${lbl}</span><b>${m[1]}</b></span>`);
    if (out.length >= 5) break;
  }
  return out.length ? `<div class="mchips">${out.join('')}</div>` : '';
}

// ---- price charts: TradingView Lightweight Charts, vendored (src/web_vendor.py) ----
// pcMount(hostId, key, spec) draws a price chart into #hostId. The chart for `key` lives across repaints: a host
// replaced by innerHTML gets the same chart moved into it, so zoom and crosshair survive and data is re-sent only when
// it changes. The library loads once, on first use. If it cannot load, a plain SVG line of the closes is drawn.
const PC_LIB_URL = '__LWC_URL__';
const _PC = {};
let _pcLib = null, _pcSweepTimer = 0, _pcObserver = null;
function _pcEsc(s) {
  return String(s == null ? '' : s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
}
function _pcVar(name, dflt) {
  try { const v = window.getComputedStyle(document.documentElement).getPropertyValue(name); return (v && v.trim()) || dflt; }
  catch { return dflt; }
}
function _pcColor(c, dflt) {
  if (!c) return dflt;
  const m = /^var\((--[a-z0-9-]+)\)$/i.exec(String(c).trim());
  return m ? _pcVar(m[1], dflt) : String(c);
}
function _pcTheme() {
  return { bg: _pcVar('--panel', '#1a1f29'), muted: _pcVar('--muted', '#8b96a8'), line: _pcVar('--line', '#293140'),
           up: _pcVar('--good', '#4fd18b'), down: _pcVar('--bad', '#f2636b'), accent: _pcVar('--amber', '#f5a623'),
           font: _pcVar('--font-mono', 'monospace') };
}
function _pcAlpha(c, a) {
  const m = /^#([0-9a-f]{6})$/i.exec(String(c || '').trim());
  if (!m) return c;
  const n = parseInt(m[1], 16);
  return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
}
function _pcChartOptions(t, spec) {
  const LC = window.LightweightCharts;
  const grid = spec && spec.subtleGrid ? _pcAlpha(t.line, 0.42) : t.line;
  const rightOffset = spec && typeof spec.rightOffset === 'number' ? spec.rightOffset : 3;
  return {
    layout: { background: { type: LC.ColorType.Solid, color: t.bg }, textColor: t.muted, fontFamily: t.font, fontSize: 11,
              attributionLogo: true },
    grid: { vertLines: { color: grid }, horzLines: { color: grid } },
    rightPriceScale: { borderColor: t.line, scaleMargins: { top: 0.08, bottom: 0.08 } },
    timeScale: { borderColor: t.line, timeVisible: !!(spec && spec.intraday), secondsVisible: false, rightOffset },
    crosshair: { mode: LC.CrosshairMode.Normal },
  };
}
function _pcSeriesOptions(t, kind, spec) {
  /* Up candles hollow, down candles filled: told apart by shape, not only by colour */
  const base = kind === 'candles'
    ? { upColor: 'rgba(0,0,0,0)', downColor: t.down, borderUpColor: t.up, borderDownColor: t.down,
        wickUpColor: t.up, wickDownColor: t.down, priceLineColor: t.accent }
    : { color: t.accent, lineWidth: 2, priceLineColor: t.accent };
  const pts = spec && Array.isArray(spec.scalePrices) ? spec.scalePrices.filter(v => typeof v === 'number' && isFinite(v) && v > 0) : [];
  if (pts.length) {
    base.autoscaleInfoProvider = orig => {
      const res = orig();
      if (!res || !res.priceRange) return res;
      let lo = res.priceRange.minValue, hi = res.priceRange.maxValue;
      pts.forEach(p => { if (p < lo) lo = p; if (p > hi) hi = p; });
      return Object.assign({}, res, { priceRange: { minValue: lo, maxValue: hi } });
    };
  }
  return base;
}
/* Missing values stay gaps (whitespace rows); nothing is filled or bridged */
function _pcGapRows(rows) {
  return rows.map(p => (p.value == null || !isFinite(p.value)) ? { time: p.time } : { time: p.time, value: +p.value });
}
function _pcRows(spec) {
  return spec.kind === 'candles'
    ? spec.data.map(b => ({ time: b.time, open: +b.open, high: +b.high, low: +b.low, close: +b.close }))
    : _pcGapRows(spec.data);
}
function _pcSig(rows) {
  if (!rows.length) return '0';
  const a = rows[0], z = rows[rows.length - 1];
  return [rows.length, a.time, z.time, z.close != null ? z.close : z.value, z.high, z.low].join('|');
}
function _pcFmt(spec) {
  return (spec && spec.fmt) || (v => {
    const a = Math.abs(v);
    return Number(v).toLocaleString('en-US', { maximumFractionDigits: a >= 1000 ? 0 : a >= 1 ? 2 : 6 });
  });
}
function _pcTime(t, intraday) {
  if (typeof t === 'number') {
    const s = new Date(t * 1000).toISOString();
    return intraday ? s.slice(0, 16).replace('T', ' ') + ' UTC' : s.slice(0, 10);
  }
  if (t && typeof t === 'object' && t.year) return `${t.year}-${String(t.month).padStart(2, '0')}-${String(t.day).padStart(2, '0')}`;
  return String(t == null ? '' : t);
}
/* TradingView-style readout of the bar under the cursor (the last bar when the cursor is away) */
function _pcReadout(e, param) {
  if (!e.read) return;
  const f = _pcFmt(e.spec), sd = param && param.seriesData;
  let bar = sd && param.time !== undefined ? sd.get(e.series) : null;
  const tm = bar ? param.time : (e.last && e.last.time);
  if (!bar) bar = e.last;
  if (!bar) { e.read.innerHTML = ''; return; }
  let html = `<span>${_pcEsc(_pcTime(tm, e.spec.intraday))}</span> `;
  if (e.spec.kind === 'candles' && bar.open != null) {
    const ch = bar.open ? (bar.close - bar.open) / bar.open * 100 : 0;
    html += `O <b>${f(bar.open)}</b> H <b>${f(bar.high)}</b> L <b>${f(bar.low)}</b> C <b>${f(bar.close)}</b> ` +
            `<span class="${ch >= 0 ? 'up' : 'dn'}">${ch >= 0 ? '+' : ''}${ch.toFixed(2)}%</span>`;
  } else if (bar.value != null) {
    html += `${_pcEsc(e.spec.name || 'Close')} <b>${f(bar.value)}</b>`;
    e.ov.forEach(o => {
      const d = sd ? sd.get(o.series) : null;
      if (d && d.value != null) html += ` · ${_pcEsc(o.name)} <b>${f(d.value)}</b>`;
    });
  }
  e.read.innerHTML = html;
}
function _pcLines(e, spec) {
  const LC = window.LightweightCharts, styles = [LC.LineStyle.Solid, LC.LineStyle.Dotted, LC.LineStyle.Dashed];
  e.lines.forEach(l => { try { e.series.removePriceLine(l); } catch {} });
  e.lines = (spec.lines || []).filter(l => l && isFinite(l.price) && l.price > 0).map(l => e.series.createPriceLine({
    price: +l.price, color: _pcColor(l.color, _pcTheme().muted), lineWidth: l.width || 1,
    lineStyle: styles[l.dash || 0] != null ? styles[l.dash || 0] : LC.LineStyle.Solid,
    axisLabelVisible: l.axisLabel !== false, title: String(l.title || ''),
  }));
}
function _pcOverlays(e, spec, t) {
  const LC = window.LightweightCharts, ovs = spec.overlays || [];
  const sig = ovs.map(o => o.name + ':' + _pcSig(o.data || [])).join(';');
  if (sig === e.ovSig) return;
  e.ov.forEach(o => { try { e.chart.removeSeries(o.series); } catch {} });
  e.ov = ovs.map(o => {
    const s = e.chart.addSeries(LC.LineSeries, { color: _pcColor(o.color, t.muted), lineWidth: 1, priceLineVisible: false,
                                                 lastValueVisible: false, crosshairMarkerVisible: false });
    s.setData(_pcGapRows(o.data || []));
    return { name: o.name, series: s };
  });
  e.ovSig = sig;
}
function _pcUpdate(e, spec) {
  e.spec = spec;
  const spSig = (Array.isArray(spec.scalePrices) ? spec.scalePrices : []).join(',');
  if (spSig !== e.spSig) {
    e.spSig = spSig;
    const opts = _pcSeriesOptions(_pcTheme(), spec.kind, spec);
    if (!opts.autoscaleInfoProvider) opts.autoscaleInfoProvider = undefined;
    try { e.series.applyOptions(opts); } catch {}
  }
  const rows = _pcRows(spec), sig = _pcSig(rows);
  if (sig !== e.sig) { e.series.setData(rows); e.sig = sig; e.last = rows[rows.length - 1]; e.count = rows.length; }
  _pcOverlays(e, spec, _pcTheme());
  _pcLines(e, spec);
  _pcReadout(e, null);
}
function _pcApplyRange(e, mode) {
  if (!e || !e.chart) return;
  const ts = e.chart.timeScale();
  const n = e.count || 0, keep = e.spec && e.spec.initialBars;
  const off = (e.spec && typeof e.spec.rightOffset === 'number') ? e.spec.rightOffset : 3;
  if (mode !== 'fit' && keep > 0 && n > keep && ts.setVisibleLogicalRange) {
    ts.setVisibleLogicalRange({ from: Math.max(0, n - keep), to: n + off });
  } else {
    ts.fitContent();
  }
}
function pcZoom(key, mode) {
  const e = _PC[key];
  if (e && e.chart) _pcApplyRange(e, mode);
}
function _pcWatchTheme() {
  if (_pcObserver || typeof MutationObserver === 'undefined') return;
  _pcObserver = new MutationObserver(() => {
    const t = _pcTheme();
    Object.values(_PC).forEach(e => {
      if (!e.chart) return;
      try {
        e.chart.applyOptions(_pcChartOptions(t, e.spec));
        e.series.applyOptions(_pcSeriesOptions(t, e.spec.kind, e.spec));
        _pcLines(e, e.spec);
        e.ovSig = ''; _pcOverlays(e, e.spec, t);
      } catch {}
    });
  });
  _pcObserver.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
}
function _pcCreate(host, key, spec) {
  const LC = window.LightweightCharts, t = _pcTheme();
  const node = document.createElement('div'), box = document.createElement('div'), read = document.createElement('div');
  node.className = 'pc-node'; box.className = 'pc-chart'; read.className = 'pc-read'; read.setAttribute('aria-hidden', 'true');
  node.appendChild(box); node.appendChild(read);
  host.innerHTML = ''; host.appendChild(node);
  const opts = Object.assign({ autoSize: true }, _pcChartOptions(t, spec), spec.fmt ? { localization: { priceFormatter: spec.fmt } } : {});
  const chart = LC.createChart(box, opts);
  const series = chart.addSeries(spec.kind === 'candles' ? LC.CandlestickSeries : LC.LineSeries, _pcSeriesOptions(t, spec.kind, spec));
  const e = { key, node, chart, series, read, lines: [], ov: [], ovSig: '', spSig: (Array.isArray(spec.scalePrices) ? spec.scalePrices : []).join(','), sig: '', spec, last: null, count: 0 };
  _PC[key] = e;
  _pcUpdate(e, spec);
  _pcApplyRange(e, 'initial');
  chart.subscribeCrosshairMove(p => _pcReadout(e, p));
  /* spec.onPick(price, info): the page decides what a click near a price means (Levels inspects the nearest line) */
  chart.subscribeClick(p => {
    if (!e.spec.onPick || !p || !p.point) return;
    const v = e.series.coordinateToPrice(p.point.y);
    if (v != null && isFinite(v)) {
      e.spec.onPick(+v, {
        y: p.point.y,
        priceToCoordinate: px => (e.series.priceToCoordinate ? e.series.priceToCoordinate(px) : null),
      });
    }
  });
  _pcWatchTheme();
  return e;
}
function _pcFallbackSvg(spec) {
  const pts = (spec.data || []).map(b => {
    const raw = spec.kind === 'candles' ? b.close : b.value;
    return raw == null ? NaN : +raw;
  }).filter(v => isFinite(v));
  if (pts.length < 2) return `<p class="muted">${_pcEsc(spec.empty || 'No price history.')}</p>`;
  const W = 600, H = Math.max(120, (spec.height || 320) - 30), lo = Math.min(...pts), hi = Math.max(...pts), rng = (hi - lo) || 1;
  const poly = pts.map((v, i) => `${(i / (pts.length - 1) * W).toFixed(1)},${(H - 4 - (v - lo) / rng * (H - 8)).toFixed(1)}`).join(' ');
  const f = _pcFmt(spec);
  return `<div class="pc-fallback"><svg viewBox="0 0 ${W} ${H}" width="100%" height="${H}" preserveAspectRatio="none" role="img" ` +
         `aria-label="${_pcEsc(spec.label || 'price chart')}"><polyline fill="none" stroke="${_pcColor('var(--amber)', '#f5a623')}" ` +
         `stroke-width="1.5" points="${poly}"/></svg><p class="muted">Closes ${_pcEsc(f(lo))} to ${_pcEsc(f(hi))}. ` +
         `The interactive chart could not load, so this is a plain line.</p></div>`;
}
function pcLoad() {
  if (window.LightweightCharts) return Promise.resolve(true);
  if (_pcLib) return _pcLib;
  _pcLib = new Promise(resolve => {
    let settled = false;
    const done = ok => { if (settled) return; settled = true; resolve(!!ok && !!window.LightweightCharts); };
    const s = document.createElement('script');
    s.src = PC_LIB_URL; s.async = true;
    s.onload = () => done(true); s.onerror = () => done(false);
    setTimeout(() => done(false), 10000);
    document.head.appendChild(s);
  });
  return _pcLib;
}
function pcDispose(key) {
  const e = _PC[key];
  if (!e) return;
  delete _PC[key];
  if (e.chart) { try { e.chart.remove(); } catch {} }
}
/* Charts whose node is still detached a moment after a paint belong to a closed view: free them */
function _pcScheduleSweep() {
  if (_pcSweepTimer) return;
  _pcSweepTimer = setTimeout(() => {
    _pcSweepTimer = 0;
    Object.keys(_PC).forEach(k => { const e = _PC[k]; if (e.node && !e.node.isConnected) pcDispose(k); });
  }, 1500);
}
function pcMount(hostId, key, spec) {
  const host = document.getElementById(hostId);
  if (!host || !spec) return;
  host.classList.add('pc-host');
  if (spec.label) { host.setAttribute('role', 'img'); host.setAttribute('aria-label', spec.label); }
  _pcScheduleSweep();
  const data = Array.isArray(spec.data) ? spec.data : [];
  if (!data.length) {
    pcDispose(key);
    host.style.height = '';
    host.innerHTML = `<p class="muted">${_pcEsc(spec.empty || 'No price history.')}</p>`;
    return;
  }
  host.style.height = (spec.height || 320) + 'px';
  const cur = _PC[key];
  if (cur && cur.chart) {
    if (cur.node.parentNode !== host) { host.innerHTML = ''; host.appendChild(cur.node); }
    _pcUpdate(cur, spec);
    return;
  }
  if (window.LightweightCharts) { _pcCreate(host, key, spec); return; }
  host.innerHTML = '<p class="muted">Loading chart…</p>';
  if (cur && cur.loading) { cur.spec = spec; cur.hostId = hostId; return; }
  _PC[key] = { loading: true, spec, hostId };
  pcLoad().then(ok => {
    const e = _PC[key];
    if (!e || !e.loading) return;
    delete _PC[key];
    const h = document.getElementById(e.hostId);
    if (!h) return;
    if (ok) _pcCreate(h, key, e.spec); else h.innerHTML = _pcFallbackSvg(e.spec);
  });
}
function _crEvClass(ev) {
  const s = String(ev || '').toUpperCase();
  if (s.includes('VALIDATED') || s.includes('DRAW') || s === 'LEAD' || s === 'PROMISING') return 'ev-good';
  if (s.includes('BREAKS') || s.includes('CAUTION')) return 'ev-warn';
  if (s.includes('FAILED')) return 'ev-bad';
  return '';
}
function renderChartReadCard(read, opts) {
  if (!read || !read.headline) return '';
  const o = opts || {};
  const tone = String(read.stance_tone || 'info').replace(/[^a-z]/g, '') || 'info';
  const compact = !!o.compact;
  const facOpen = o.factorsOpen !== undefined ? !!o.factorsOpen : !compact;
  const ivLbl = read.interval_label || read.context_label || '';
  const pills = [];
  if (Array.isArray(read.personal_pills) && read.personal_pills.length) {
    read.personal_pills.forEach(p => {
      const cls = p.tone ? ' ' + String(p.tone).replace(/[^a-z]/g, '') : '';
      pills.push(`<span class="cr-pill${cls}"><span>${_pcEsc(p.label)}</span><b>${_pcEsc(p.value)}</b></span>`);
    });
  } else if (read.personal && typeof read.personal === 'object' && Object.keys(read.personal).length) {
    const ps = read.personal;
    if (typeof ps.risk_usd === 'number' && isFinite(ps.risk_usd)) {
      const capTag = ps.risk_capped ? ' cap' : '';
      pills.push(`<span class="cr-pill${ps.daily_limit_hit || ps.remaining_heat_usd <= 0 ? ' bad' : ''}"><span>Risk</span><b>$${Math.round(ps.risk_usd).toLocaleString()} (${Number(ps.eff_risk_pct || 0).toFixed(2).replace(/\.?0+$/, '')}%${capTag})</b></span>`);
    }
    if (typeof ps.safe_leverage === 'number' && isFinite(ps.safe_leverage)) {
      pills.push(`<span class="cr-pill"><span>Safe Lev</span><b>≤${ps.safe_leverage.toFixed(1)}x</b></span>`);
    }
    if (typeof ps.stop_floor_frac === 'number' && isFinite(ps.stop_floor_frac) && ps.stop_floor_frac > 0) {
      pills.push(`<span class="cr-pill"><span>Min Stop</span><b>${(ps.stop_floor_frac * 100).toFixed(2).replace(/\.?0+$/, '')}%</b></span>`);
    }
    if (typeof ps.active_drag_r === 'number' && isFinite(ps.active_drag_r) && ps.active_drag_r >= 0.08) {
      pills.push(`<span class="cr-pill warn"><span>Fee/1R</span><b>${Math.round(ps.active_drag_r * 100)}%</b></span>`);
    }
  }
  const mtfList = Array.isArray(read.timeframe_strip) ? read.timeframe_strip : [];
  const tfAttr = o.tfAttr || '';
  const activeIv = o.activeIv || read.interval || '';
  const mtfHtml = mtfList.length ? `<div class="cr-mtf" role="group" aria-label="Timeframe alignment">${mtfList.map(m => {
    const on = String(m.iv) === String(activeIv) ? ' on' : '';
    const tCls = m.tone ? ' t-' + String(m.tone).replace(/[^a-z]/g, '') : '';
    const attr = tfAttr ? ` ${tfAttr}="${_pcEsc(m.iv)}"` : '';
    const tag = tfAttr ? 'button type="button"' : 'span';
    const close = tfAttr ? 'button' : 'span';
    return `<${tag} class="cr-mtf-chip${tCls}${on}"${attr} title="${_pcEsc(m.detail || '')}"><i></i><span>${_pcEsc(m.label)}</span><span class="muted">${_pcEsc(m.tag)}</span></${close}>`;
  }).join('')}</div>` : '';
  const see = Array.isArray(read.what_you_see) ? read.what_you_see.filter(Boolean) : [];
  const coa = read.course_of_action || {};
  const actRows = [];
  if (coa.stop_hygiene) actRows.push(`<div class="cr-act-row"><b>Risk / Stop:</b> ${_pcEsc(coa.stop_hygiene)}</div>`);
  if (coa.target_focus) actRows.push(`<div class="cr-act-row"><b>Target / Structure:</b> ${_pcEsc(coa.target_focus)}</div>`);
  if (coa.invalidation) actRows.push(`<div class="cr-act-row"><b>Changes if:</b> ${_pcEsc(coa.invalidation)}</div>`);
  const facs = Array.isArray(read.factors) ? read.factors : [];
  const facHtml = facs.length ? `<details class="cr-fac-wrap"${facOpen ? ' open' : ''}>
    <summary><span>Why you're seeing this (${facs.length} weighted factors)</span><span style="font-weight:500;text-transform:none;letter-spacing:0">weight ●●● · evidence grade</span></summary>
    <div class="cr-fac-list">${facs.map(f => {
      const w = Math.max(1, Math.min(3, Number(f.weight || 1)));
      const pips = '●'.repeat(w) + (w < 3 ? `<span>${'●'.repeat(3 - w)}</span>` : '');
      const sigCls = f.signal ? ' sig-' + String(f.signal).replace(/[^a-z]/g, '') : '';
      return `<div class="cr-fac">
        <span class="cr-fac-n">${_pcEsc(f.name)}</span>
        <span class="cr-fac-m${sigCls}">${_pcEsc(f.metric || '')}</span>
        <span class="cr-pips" title="Factor weight ${w}/3">${pips}</span>
        <span class="cr-ev ${_crEvClass(f.evidence)}">${_pcEsc(f.evidence || 'CONTEXT')}</span>
        ${f.why ? `<div class="cr-fac-why">${_pcEsc(f.why)}</div>` : ''}
      </div>`;
    }).join('')}</div>
  </details>` : '';
  return `<div class="cr-panel tone-${tone}${compact ? ' cr-compact' : ''}">
    <div class="cr-head">
      <span class="cr-kicker">${_pcEsc(o.title || 'Chart Read')}</span>
      ${ivLbl ? `<span class="cr-iv">${_pcEsc(ivLbl)}</span>` : ''}
      <span class="cr-stance tone-${tone}">${_pcEsc(read.stance || 'READ')}</span>
      ${pills.length ? `<div class="cr-pills">${pills.join('')}</div>` : ''}
    </div>
    <p class="cr-headline">${_pcEsc(read.headline)}</p>
    ${mtfHtml}
    ${o.extraBannerHtml || ''}
    <div class="cr-grid">
      ${see.length ? `<div class="cr-col"><div class="cr-col-h"><span>What You're Seeing</span></div><ul class="cr-list">${see.map(x => `<li>${_pcEsc(x)}</li>`).join('')}</ul></div>` : ''}
      ${(coa.primary || actRows.length || o.actionsHtml) ? `<div class="cr-col"><div class="cr-col-h"><span>Best Course of Action</span></div>${coa.primary ? `<p class="cr-act-main">${_pcEsc(coa.primary)}</p>` : ''}${actRows.join('')}${o.actionsHtml ? `<div class="cr-acts">${o.actionsHtml}</div>` : ''}</div>` : ''}
    </div>
    ${facHtml}
    ${read.disclaimer ? `<div class="cr-foot"><span>${_pcEsc(read.disclaimer)}</span>${o.badgeRight ? `<span>${_pcEsc(o.badgeRight)}</span>` : ''}</div>` : ''}
  </div>`;
}

function _upUsd(x, signed) {
  if (typeof x !== 'number' || !isFinite(x)) return 'n/a';
  const abs = '$' + Math.abs(x).toLocaleString('en-US', { minimumFractionDigits: 0, maximumFractionDigits: 0 });
  if (signed) return (x > 0 ? '+' : x < 0 ? '-' : '') + abs;
  return (x < 0 ? '-' : '') + abs;
}

function _upCls(x) {
  if (typeof x !== 'number' || !isFinite(x) || x === 0) return 'muted';
  return x > 0 ? 'good' : 'bad';
}

function paintUnifiedHeatBadge(el, u) {
  if (!el || !u || !u.heat) return;
  const h = u.heat;
  const st = String(h.status || 'COOL').toLowerCase();
  const tone = st === 'hot' ? 'tone-hot' : st === 'elevated' ? 'tone-elevated' : st === 'normal' ? 'tone-normal' : 'tone-cool';
  el.className = 'up-badge ' + tone;
  const cPct = typeof h.combined_heat_pct === 'number' && isFinite(h.combined_heat_pct) ? h.combined_heat_pct.toFixed(1) : '0.0';
  const capPct = typeof h.cap_pct === 'number' && isFinite(h.cap_pct) ? Math.round(h.cap_pct) : 10;
  el.textContent = 'X-HEAT ' + cPct + '%/' + capPct + '% · ' + String(h.status || 'COOL');
  const g = u.greeks || {};
  const corr = u.correlation || {};
  const c30 = typeof corr.corr_30d === 'number' && isFinite(corr.corr_30d) ? corr.corr_30d.toFixed(2) : 'n/a';
  el.title = 'Combined Cross-Desk Risk Heat: ' + _upUsd(h.combined_risk_usd, false)
    + ' (naive sum ' + _upUsd(h.naive_sum_risk_usd, false) + ', 30d BTC-SPY corr ' + c30 + ')'
    + ' | SPY-Beta Delta ' + _upUsd(g.spy_beta_delta_usd, true)
    + ' | Crisis -7%/-15%: ' + _upUsd(h.worst_crisis_pnl_usd, true);
}

function renderUnifiedPortfolioHtml(u, opts) {
  const o = opts || {};
  if (!u || !u.greeks || !u.heat) {
    return '<p class="muted" style="margin:0">Loading unified cross-desk Greeks &amp; crisis stress matrix…</p>';
  }
  const g = u.greeks || {};
  const h = u.heat || {};
  const cap = u.capital || {};
  const corr = u.correlation || {};
  const sl = u.sleeves || {};
  const scs = Array.isArray(u.scenarios) ? u.scenarios : [];
  const st = String(h.status || 'COOL').toLowerCase();
  const tone = st === 'hot' ? 'tone-hot' : st === 'elevated' ? 'tone-elevated' : st === 'normal' ? 'tone-normal' : 'tone-cool';

  const c30 = typeof corr.corr_30d === 'number' && isFinite(corr.corr_30d) ? corr.corr_30d.toFixed(2) : 'n/a';
  const c90 = typeof corr.corr_90d === 'number' && isFinite(corr.corr_90d) ? corr.corr_90d.toFixed(2) : 'n/a';
  const bSpy = typeof corr.beta_btc_to_spy_90d === 'number' && isFinite(corr.beta_btc_to_spy_90d) ? corr.beta_btc_to_spy_90d.toFixed(2) + 'x' : 'n/a';
  const regLabel = String(corr.regime || 'UNAVAILABLE').replace(/_/g, ' ');

  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>SPY-Beta Net Δ$</span><b class="${_upCls(g.spy_beta_delta_usd)}">${_upUsd(g.spy_beta_delta_usd, true)}</b><small>Raw Δ$ ${_upUsd(g.net_delta_usd, true)} · ${typeof g.spy_beta_exposure_pct === 'number' ? g.spy_beta_exposure_pct.toFixed(0) : '0'}% cap</small></div>
    <div class="pf-kpi"><span>Net Θ$ / Day</span><b class="${_upCls(g.theta_day_usd)}">${_upUsd(g.theta_day_usd, true)}</b><small>Opts ${_upUsd(g.options_theta_day_usd, true)} · Carry ${_upUsd(g.crypto_carry_day_usd, true)}</small></div>
    <div class="pf-kpi"><span>Net Vega$ / 1% IV</span><b class="${_upCls(g.vega_1pct_usd)}">${_upUsd(g.vega_1pct_usd, true)}</b><small>Options surface sensitivity</small></div>
    <div class="pf-kpi"><span>Net Gamma$ / 1%</span><b class="${_upCls(g.gamma_1pct_usd)}">${_upUsd(g.gamma_1pct_usd, true)}</b><small>Δ$ shift per +1% spot move</small></div>
    <div class="pf-kpi"><span>Combined Heat</span><b class="${st === 'hot' ? 'bad' : st === 'elevated' ? 'warn' : 'good'}">${typeof h.combined_heat_pct === 'number' ? h.combined_heat_pct.toFixed(1) : '0.0'}% / ${typeof h.cap_pct === 'number' ? h.cap_pct.toFixed(0) : '10'}%</b><small>${_upUsd(h.combined_risk_usd, false)} corr-adj vs ${_upUsd(h.naive_sum_risk_usd, false)} naive</small></div>
    <div class="pf-kpi"><span>Total Capital Base</span><b>${_upUsd(cap.total_capital_usd, false)}</b><small>Eq ${_upUsd(cap.equity_desk_usd, false)} · Cr ${_upUsd(cap.crypto_desk_usd, false)} (${_pcEsc(cap.wallet_status || 'OFF')})</small></div>
  </div>`;

  const corrStrip = `<div class="up-corr-strip">
    <span class="up-badge ${tone}">${_pcEsc(h.badge_text || 'X-HEAT')}</span>
    <span><b>BTC–SPY Corr:</b> <span class="mono">30d ${c30}</span> · <span class="mono">90d ${c90}</span> · <span class="mono">β ${bSpy}</span> <span class="muted">(${_pcEsc(regLabel)}${corr.overlap_days ? ', ' + corr.overlap_days + 'd' : ''})</span></span>
    <span class="muted" style="margin-left:auto">Eq risk ${_upUsd(h.equity_tactical_risk_usd, false)} · Cr risk ${_upUsd(h.crypto_tactical_risk_usd, false)}${h.diversification_savings_usd > 1 ? ' · Div offset ' + _upUsd(h.diversification_savings_usd, false) : ''}</span>
  </div>`;

  const sleeveDefs = [
    ['tfsa_core', 'TFSA Core'],
    ['equity_picks', 'Equity Picks'],
    ['options', 'Options Book'],
    ['crypto', 'Crypto + HL'],
  ];
  const sleeveHtml = `<div class="up-sleeve-grid">${sleeveDefs.map(([k, lbl]) => {
    const s = sl[k] || {};
    return `<div class="up-sleeve">
      <b>${_pcEsc(lbl)} <span class="muted mono" style="font-weight:400">(${s.count || 0})</span></b>
      <div class="mono">SPY-Δ$ <span class="${_upCls(s.spy_beta_delta_usd)}">${_upUsd(s.spy_beta_delta_usd, true)}</span></div>
      <div class="muted mono" style="font-size:11px">Gross ${_upUsd(s.gross_notional_usd, false)} · Risk ${_upUsd(s.open_risk_usd, false)}</div>
    </div>`;
  }).join('')}</div>`;

  const shockRows = scs.map(sc => {
    const liqTag = sc.liq_breach_count > 0
      ? `<span class="up-liq-warn" title="${_pcEsc((sc.liq_breaches || []).join(', '))}">${sc.liq_breach_count} LIQ BREACH</span>`
      : '';
    const pctStr = typeof sc.total_pnl_pct === 'number' && isFinite(sc.total_pnl_pct)
      ? (sc.total_pnl_pct >= 0 ? '+' : '') + sc.total_pnl_pct.toFixed(2) + '%'
      : 'n/a';
    return `<tr>
      <td>${_pcEsc(sc.label || '')}${liqTag}</td>
      <td class="${_upCls(sc.tfsa_core_pnl_usd)}">${_upUsd(sc.tfsa_core_pnl_usd, true)}</td>
      <td class="${_upCls(sc.equity_picks_pnl_usd)}">${_upUsd(sc.equity_picks_pnl_usd, true)}</td>
      <td class="${_upCls(sc.options_pnl_usd)}">${_upUsd(sc.options_pnl_usd, true)}</td>
      <td class="${_upCls(sc.crypto_pnl_usd)}">${_upUsd(sc.crypto_pnl_usd, true)}</td>
      <td class="${_upCls(sc.total_pnl_usd)}" style="font-weight:700">${_upUsd(sc.total_pnl_usd, true)} <span class="muted" style="font-weight:400">(${pctStr})</span></td>
    </tr>`;
  }).join('');

  const shockTable = `<div style="overflow-x:auto"><table class="up-shock-tbl">
    <thead><tr><th>Joint Crisis Scenario</th><th>TFSA Core</th><th>Eq Picks</th><th>Options (BS)</th><th>Crypto</th><th>Total Shock P&amp;L</th></tr></thead>
    <tbody>${shockRows}</tbody>
  </table></div>`;

  const posList = Array.isArray(u.positions) ? u.positions : [];
  const posDetails = posList.length ? `<details style="margin-top:8px;font-size:12px">
    <summary class="muted" style="cursor:pointer">Position-level breakdown (${posList.length} open across all desks)</summary>
    <div style="overflow-x:auto;margin-top:6px"><table class="up-shock-tbl">
      <thead><tr><th>Position</th><th>Sleeve</th><th>Raw Δ$</th><th>β SPY</th><th>SPY-Δ$</th><th>Θ/d</th><th>Vega</th><th>Risk $</th></tr></thead>
      <tbody>${posList.map(p => `<tr>
        <td>${_pcEsc(p.label || p.symbol || '')}</td>
        <td class="muted">${_pcEsc(String(p.sleeve || '').replace(/_/g, ' '))}</td>
        <td class="${_upCls(p.delta_usd)}">${_upUsd(p.delta_usd, true)}</td>
        <td class="muted">${typeof p.beta_to_spy === 'number' ? p.beta_to_spy.toFixed(2) : 'n/a'}</td>
        <td class="${_upCls(p.spy_beta_delta_usd)}">${_upUsd(p.spy_beta_delta_usd, true)}</td>
        <td class="${_upCls(p.theta_day_usd)}">${_upUsd(p.theta_day_usd, true)}</td>
        <td class="${_upCls(p.vega_1pct_usd)}">${_upUsd(p.vega_1pct_usd, true)}</td>
        <td>${_upUsd(p.open_risk_usd, false)}</td>
      </tr>`).join('')}</tbody>
    </table></div>
  </details>` : '<p class="muted" style="font-size:11.5px;margin:8px 0 0">No open positions detected across TFSA Core, Equity Picks, Options Book, or Crypto Paper/HL Wallet yet.</p>';

  const warnHtml = (u.warnings || []).length
    ? `<p class="muted" style="font-size:11px;margin:6px 0 0">${_pcEsc((u.warnings || []).join(' · '))}</p>`
    : '';

  return kpis + corrStrip + sleeveHtml + shockTable + posDetails + warnHtml;
}
// ---- end shared quant UI kit ----
""".strip()
UI_KIT_JS = UI_KIT_JS.replace("__LWC_URL__", LWC_URL) + NAV_JS + SIDES_JS
SHARED_CSS = SHARED_CSS + NAV_CSS + SIDES_CSS


def theme_js(
    legacy_key: str,
    *,
    fn_name: str = "theme",
    btn_id: str = "b-theme",
) -> str:
    """Return synchronized theme JS using the shared key plus one page-local legacy key."""
    return f"""
const THEMES = ['dark', 'quant_desk', 'paper'];
const THEME_LABELS = {{ dark: '\\u25d0 Dark', quant_desk: '\\u25d0 Slate', paper: '\\u2600 Paper' }};
const THEME_SHARED_KEY = '{SHARED_THEME_KEY}';
const THEME_LEGACY_KEY = '{legacy_key}';
function _normTheme(t) {{
  if (t === 'amber_crt' || t === 'crimson' || t === 'dark') return 'dark';
  if (t === 'quant_desk' || t === 'paper') return t;
  return 'dark';
}}
function _applyTheme(t) {{
  const norm = _normTheme(t);
  document.documentElement.setAttribute('data-theme', norm);
  const btn = document.getElementById('{btn_id}');
  if (btn) btn.textContent = THEME_LABELS[norm] || 'Theme';
  return norm;
}}
function {fn_name}() {{
  const cur = _normTheme(document.documentElement.getAttribute('data-theme'));
  const nxt = THEMES[(THEMES.indexOf(cur) + 1) % THEMES.length];
  _applyTheme(nxt);
  try {{
    localStorage.setItem(THEME_SHARED_KEY, nxt);
    localStorage.setItem(THEME_LEGACY_KEY, nxt);
  }} catch {{}}
}}
(function _initTheme() {{
  let saved = null;
  try {{
    saved = localStorage.getItem(THEME_SHARED_KEY) || localStorage.getItem(THEME_LEGACY_KEY);
  }} catch {{}}
  _applyTheme(saved || 'dark');
  window.addEventListener('storage', ev => {{
    if (ev.key === THEME_SHARED_KEY && ev.newValue) _applyTheme(ev.newValue);
  }});
}})();
""".strip()


__all__ = ["SHARED_CSS", "SHARED_DENSITY_KEY", "SHARED_THEME_KEY", "UI_KIT_JS", "theme_js"]
