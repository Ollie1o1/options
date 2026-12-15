"""The `/crypto` cockpit page: one self-contained document with no external assets.

Design rule: crimson means liquidation or an account limit and nothing else. Every signal, ticket and
position is drawn on the same price rail, so the distance to liquidation is always visible to scale.
"""
from __future__ import annotations

from src.ui_fan_chart import FAN_CSS, FAN_JS
from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js

CRYPTO_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Crypto Desk</title>
<style>
/*SHARED_CSS*/
.stat { display:inline-flex; align-items:center; gap:5px; font-size:12px; color:var(--muted); }
.stat:empty { display:none; }
.stat b { color:var(--strong); font-weight:700; }
.link { background:none; border:0; padding:0; color:var(--amber); cursor:pointer; font-weight:700; text-decoration:underline; text-underline-offset:3px; text-decoration-color:var(--line-strong); }
.link:hover { text-decoration-color:var(--amber); color:var(--strong); }
.tier { display:inline-flex; align-items:center; padding:1px 7px; border:1px solid currentColor; border-radius:4px; font-size:11px; font-weight:600; white-space:nowrap; }
.tier.LEAD,.tier.VALIDATED { color:var(--good); background:var(--good-bg); }
.tier.SPECULATIVE { color:var(--warn); background:var(--warn-bg); }
.tier.DEAD,.tier.NONE { color:var(--muted); background:var(--panel); }
.tier.DEAD { text-decoration:line-through; }
.gate { display:block; color:var(--muted); font-size:12px; max-width:46ch; } .gate.hard { color:var(--crimson); }
.meter { margin:0 0 12px; } .meter .cap { display:flex; justify-content:space-between; gap:12px; font-size:12.5px; }
.track { height:9px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:999px; overflow:hidden; margin-top:4px; }
.fill { height:100%; background:var(--amber); border-radius:999px; } .fill.over { background:var(--crimson); }
.pos { padding:12px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.pos:last-child { border-bottom:0; padding-bottom:0; }
.pos .top { display:flex; flex-wrap:wrap; gap:6px 14px; align-items:center; margin-bottom:6px; }
.pos .top .btn:first-of-type { margin-left:auto; }
.name { color:var(--strong); font-weight:700; }
svg { display:block; max-width:100%; height:auto; }
svg text { font-family:var(--font-mono); fill:var(--muted); font-size:11px; }
.rail { width:100%; height:auto; overflow:visible; }
.alert { padding:9px 12px; border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; background:var(--panel); margin-bottom:8px; }
.alert:last-child { margin-bottom:0; }
.alert.CRITICAL { border-left-color:var(--crimson); background:var(--bad-bg); }
.alert.WARN { border-left-color:var(--warn); background:var(--warn-bg); }
.alert.INFO { border-left-color:var(--good); background:var(--good-bg); }
.pipes { display:flex; flex-wrap:wrap; gap:6px 20px; } .pipes span::before { content:"●"; margin-right:6px; }
.pipes .ok::before { color:var(--good); } .pipes .stale::before { color:var(--warn); content:"▲"; } .pipes .error::before { color:var(--crimson); content:"■"; } .pipes .off::before { color:var(--muted); content:"○"; }
dialog { width:min(940px,96vw); }
dl { display:grid; grid-template-columns:auto 1fr; gap:5px 18px; margin:0; font-size:12.5px; }
dt { color:var(--muted); } dd { margin:0; text-align:right; color:var(--strong); }
.check { display:flex; gap:10px; padding:4px 0; font-size:12.5px; } .check i { font-style:normal; width:1.2em; } .check span:last-child { margin-left:auto; color:var(--muted); text-align:right; }
.row2 { display:flex; flex-wrap:wrap; gap:10px; align-items:end; } .row2 > * { flex:1 1 130px; min-width:0; }
.err { color:var(--crimson); min-height:1.5em; }
#tip { position:fixed; left:0; top:0; will-change:transform; pointer-events:none; background:var(--panel); border:1px solid var(--line-strong); padding:6px 10px; border-radius:6px; z-index:60; display:none; max-width:340px; color:var(--strong); box-shadow:var(--shadow-lg); font-size:12px; }
.legend { display:flex; flex-wrap:wrap; gap:6px 16px; margin-bottom:6px; font-size:11.5px; color:var(--muted); }
.legend i { display:inline-block; width:14px; height:3px; margin-right:6px; vertical-align:middle; border-radius:2px; }
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:14px; }
.subpanel { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; min-width:0; }
.major-card { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; display:flex; flex-direction:column; gap:10px; min-width:0; }
.major-top { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 10px; }
.major-px { display:flex; flex-wrap:wrap; align-items:baseline; gap:6px 9px; }
.major-acts { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.verdict { font-weight:700; color:var(--strong); margin-bottom:4px; }
.compass { display:grid; grid-template-columns:repeat(auto-fit,minmax(205px,1fr)); gap:10px 12px; }
.pillar { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:9px 12px; min-width:0; }
.pillar.long { border-left-color:var(--long); } .pillar.short { border-left-color:var(--short); }
.pillar .ptop { display:flex; justify-content:space-between; gap:8px; align-items:baseline; margin-bottom:2px; font-size:12px; }
.pillar .pval { color:var(--strong); font-weight:700; margin:3px 0; }
.tag { display:inline-block; padding:1px 6px; border:1px solid var(--line); border-radius:4px; font-size:11px; color:var(--muted); background:var(--panel); }
.lean-long { color:var(--long); font-weight:700; } .lean-short { color:var(--short); font-weight:700; }
.mirror { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:14px 16px; }
@media (max-width:960px){ .mirror{grid-template-columns:1fr} }
.hm { width:100%; border-collapse:separate; border-spacing:4px; }
.hm th { border-bottom:0; text-align:center; padding:4px 6px; } .hm th:first-child { text-align:left; }
.hm td { border:1px solid var(--line); border-radius:5px; padding:7px 6px; text-align:center; cursor:pointer; transition:border-color .12s; }
.hm td:hover { border-color:var(--amber); }
.hm td.act { border-color:var(--strong); box-shadow:inset 0 0 0 1px var(--strong); }
.hm td b { display:block; color:var(--strong); font-size:13px; }
.hm td small { display:block; font-size:11px; color:var(--muted); }
.hm td.trap small { color:var(--crimson); font-weight:700; }
.tl-bar { display:flex; flex-wrap:wrap; gap:8px 12px; align-items:center; margin-bottom:14px; }
.tl-ctrl { display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:10px 14px; align-items:end; }
.ctx-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
.ctx-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); background:var(--panel); cursor:help; }
.ctx-pill.warning { color:var(--crimson); border-color:color-mix(in srgb,var(--crimson) 65%,var(--line)); background:var(--bad-bg); }
.ctx-pill.info { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
/*FAN_CSS*/
.ladder text { font-size:11px; paint-order:stroke; stroke:var(--surface); stroke-width:3.5px; stroke-linejoin:round; }
.ladder .lv-hdr { font-size:10px; letter-spacing:.05em; fill:var(--muted); opacity:.85; stroke:none; font-weight:600; }
.ladder .lv-now { fill:var(--strong); font-weight:700; stroke-width:4.5px; }
.ladder .lv-hit { cursor:pointer; }
.ladder .lv-hit:hover { filter:brightness(1.2); }
.ladder .lv-hit-line { cursor:pointer; }
.ladder .lv-hit-line:hover { fill:color-mix(in srgb,var(--amber) 12%,transparent); }
.lv-svg text { font-size:10.5px; paint-order:stroke; stroke:var(--surface); stroke-width:2.5px; stroke-linejoin:round; }
.lv-svg .lv-hit { cursor:pointer; }
.lv-svg .lv-hit:hover { filter:brightness(1.16); }
.lv-head { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 12px; margin-bottom:6px; }
.lv-head h2 { margin:0; }
.lv-acts { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.lv-chips { display:flex; flex-wrap:wrap; gap:6px; align-items:center; }
.lv-chips .btn.on { border-color:var(--amber); background:color-mix(in srgb,var(--amber) 14%,var(--panel)); color:var(--strong); font-weight:700; }
.lv-prog { height:6px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; margin-top:6px; max-width:420px; }
.lv-prog > i { display:block; height:100%; background:var(--amber); }
.lv-lines li { margin-bottom:6px; }
.lv-pills { display:flex; flex-wrap:wrap; gap:5px; margin:6px 0; align-items:center; }
.lv-pill { display:inline-flex; align-items:center; gap:4px; padding:2px 8px; border-radius:999px; font-size:11px; border:1px solid var(--line); color:var(--muted); background:var(--bg); font-family:var(--font-mono); font-variant-numeric:tabular-nums; max-width:100%; white-space:normal; line-height:1.35; }
button.lv-pill { cursor:pointer; transition:border-color .12s, background .12s, color .12s; }
button.lv-pill:hover { border-color:var(--amber); color:var(--strong); }
.lv-pill.ok { color:var(--good); border-color:color-mix(in srgb,var(--good) 45%,var(--line)); background:var(--good-bg); }
.lv-pill.warn { color:var(--warn); border-color:color-mix(in srgb,var(--warn) 50%,var(--line)); background:var(--warn-bg); }
.lv-pill.bad { color:var(--crimson); border-color:color-mix(in srgb,var(--crimson) 55%,var(--line)); background:var(--bad-bg); }
.lv-pill.info { color:var(--blue); border-color:color-mix(in srgb,var(--blue) 48%,var(--line)); background:var(--blue-bg); }
.lv-bento { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:10px; }
@media (max-width:1180px){ .lv-bento { grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); } }
.lv-kpi { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line-strong); border-radius:var(--radius); padding:10px 12px; box-shadow:var(--shadow); display:flex; flex-direction:column; gap:3px; min-width:0; }
.lv-kpi.good { border-left-color:var(--good); }
.lv-kpi.warn { border-left-color:var(--warn); }
.lv-kpi.amber { border-left-color:var(--amber); }
.lv-kpi.long { border-left-color:var(--long); }
.lv-kpi.short { border-left-color:var(--short); }
.lv-kpi.blue { border-left-color:var(--blue); }
.lv-kpi-k { font-size:10.5px; font-weight:600; letter-spacing:.04em; text-transform:uppercase; color:var(--muted); display:flex; align-items:center; justify-content:space-between; gap:6px; }
.lv-kpi-v { font-size:14px; font-weight:700; color:var(--strong); font-family:var(--font-mono); font-variant-numeric:tabular-nums; line-height:1.25; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lv-kpi-s { font-size:11.5px; color:var(--muted); font-family:var(--font-mono); font-variant-numeric:tabular-nums; line-height:1.35; display:flex; flex-wrap:wrap; align-items:center; gap:4px 8px; }
[data-density="compact"] .lv-kpi { padding:7px 9px; gap:2px; }
[data-density="compact"] .lv-kpi-v { font-size:13px; }
[data-density="compact"] .lv-kpi-s { font-size:11px; }
.lv-toggles { display:flex; flex-wrap:wrap; gap:5px; align-items:center; margin:4px 0 8px; }
.lv-tog { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11.5px; font-weight:600; border:1px solid var(--line); background:var(--bg); color:var(--muted); cursor:pointer; opacity:.62; transition:opacity .12s, border-color .12s, background .12s, color .12s; }
.lv-tog i { display:inline-block; width:7px; height:7px; border-radius:50%; }
.lv-tog:hover { opacity:1; border-color:var(--line-strong); color:var(--ink); }
.lv-tog.on { opacity:1; color:var(--strong); border-color:color-mix(in srgb,var(--amber) 60%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--panel)); }
.lv-stack { display:flex; flex-direction:column; gap:12px; }
.lv-stack .box { padding:12px 14px; }
.lv-stack dl { gap:4px 12px; font-size:12px; }
.lv-ladder-box { display:flex; flex-direction:column; }
.lv-ladder-box .ladder { flex:1 1 auto; }
.lv-insp-head { display:flex; align-items:center; justify-content:space-between; gap:8px; margin-bottom:6px; }
.lv-insp-head h2 { margin:0; }
.lv-pl-h { font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:.04em; margin:4px 0 3px; }
.lv-pl-list { display:flex; flex-direction:column; gap:3px; max-height:230px; overflow:auto; margin-bottom:8px; }
.lv-pl-row { display:grid; grid-template-columns:auto minmax(0,1fr) auto auto auto auto; gap:6px; align-items:center; font-size:11.5px; }
.lv-pl-row .btn { min-height:22px; padding:1px 7px; font-size:11px; }
.lv-pl-lbl { overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.lv-pl-form { display:grid; grid-template-columns:repeat(auto-fit,minmax(98px,1fr)); gap:6px; align-items:end; margin-bottom:6px; }
.lv-pl-form label { display:flex; flex-direction:column; font-size:10.5px; color:var(--muted); gap:2px; }
.lv-pl-form input { min-width:0; }
.lv-sg { margin:0 0 8px; padding:6px 8px; border:1px solid color-mix(in srgb,var(--line) 80%,transparent); border-radius:5px; background:var(--bg); }
.lv-sg-row { display:flex; flex-wrap:wrap; gap:4px 6px; align-items:center; font-size:11.5px; margin:3px 0; }
.lv-sg-row .btn { min-height:22px; padding:1px 8px; font-size:11px; margin-left:auto; }
.lv-sg-rules { font-size:11px; margin-top:4px; }
.lv-sg-rules ul { margin:4px 0 0; padding-left:16px; }
.lv-plan-rib { display:flex; flex-wrap:wrap; align-items:center; gap:5px 8px; margin:0 0 7px; padding:6px 9px; border:1px solid color-mix(in srgb,var(--amber) 55%,var(--line)); border-left:3px solid var(--amber); border-radius:6px; background:color-mix(in srgb,var(--amber) 7%,var(--bg)); font-size:11.5px; }
.lv-plan-rib.long { border-color:color-mix(in srgb,var(--long) 55%,var(--line)); border-left-color:var(--long); background:color-mix(in srgb,var(--long) 7%,var(--bg)); }
.lv-plan-rib.short { border-color:color-mix(in srgb,var(--short) 55%,var(--line)); border-left-color:var(--short); background:color-mix(in srgb,var(--short) 7%,var(--bg)); }
.lv-plan-rib .btn { min-height:24px; padding:2px 9px; font-size:11.5px; }
.lv-chart-bar { display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; margin-top:8px; padding:7px 10px; border:1px solid var(--line); border-radius:6px; background:var(--bg); font-size:12px; }
.lv-chart-bar.picked { border-color:color-mix(in srgb,var(--amber) 65%,var(--line)); background:color-mix(in srgb,var(--amber) 8%,var(--bg)); }
.lv-chart-bar .btn { min-height:24px; padding:2px 9px; font-size:11.5px; }
.lv-subgrid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:12px; }
@media (max-width:980px){ .lv-subgrid { grid-template-columns:1fr; } }
.lv-insp-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px 10px; margin:8px 0; }
.lv-insp-cell { background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 80%,transparent); border-radius:5px; padding:6px 8px; min-width:0; }
.lv-insp-cell span { display:block; font-size:10.5px; color:var(--muted); }
.lv-insp-cell b { display:block; font-size:12.5px; color:var(--strong); font-family:var(--font-mono); font-variant-numeric:tabular-nums; }
.lv-clock { display:grid; grid-template-columns:repeat(5,minmax(0,1fr)); gap:5px; margin:8px 0 10px; }
.lv-sess { background:var(--bg); border:1px solid var(--line); border-radius:5px; padding:5px 6px; text-align:center; min-width:0; }
.lv-sess.on { border-color:var(--amber); background:color-mix(in srgb,var(--amber) 12%,var(--panel)); }
.lv-sess-n { display:block; font-size:10.5px; font-weight:700; color:var(--strong); white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lv-sess-h { display:block; font-size:9.5px; color:var(--muted); font-family:var(--font-mono); }
.lv-sess-m { display:block; font-size:11.5px; font-weight:700; font-family:var(--font-mono); margin-top:2px; }
.lv-sess-bar { height:3px; border-radius:999px; background:var(--panel-2); overflow:hidden; margin-top:4px; }
.lv-sess-bar > i { display:block; height:100%; border-radius:999px; }
.lv-liq-wrap { margin-top:10px; padding-top:8px; border-top:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.lv-liq-hdr { display:flex; justify-content:space-between; align-items:center; font-size:10.5px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); margin-bottom:6px; font-weight:600; }
.lv-liq-row { display:grid; grid-template-columns:34px 1fr 1fr; gap:8px; align-items:center; margin-bottom:6px; font-size:11.5px; font-family:var(--font-mono); font-variant-numeric:tabular-nums; }
.lv-liq-row:last-child { margin-bottom:0; }
.lv-liq-side { min-width:0; }
.lv-liq-top { display:flex; justify-content:space-between; gap:4px; font-size:10.5px; margin-bottom:2px; }
.lv-liq-track { position:relative; height:6px; border-radius:999px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 80%,transparent); overflow:hidden; }
.lv-liq-48 { position:absolute; left:0; top:0; bottom:0; background:color-mix(in srgb,var(--crimson) 38%,transparent); }
.lv-liq-24 { position:absolute; left:0; top:0; bottom:0; background:var(--crimson); }
.lv-metrics { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px 10px; margin-top:8px; padding-top:8px; border-top:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.lv-met { background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:5px; padding:5px 8px; min-width:0; }
.lv-met > span { display:block; font-size:10.5px; color:var(--muted); }
.lv-met > b { display:block; font-size:12px; color:var(--strong); font-family:var(--font-mono); font-variant-numeric:tabular-nums; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.lv-pain-chips { display:flex; flex-wrap:wrap; gap:6px; margin-top:8px; }
.lv-pain-chip { display:inline-flex; align-items:center; gap:6px; padding:4px 8px; border-radius:5px; border:1px solid var(--line); background:var(--bg); font-size:11.5px; font-family:var(--font-mono); font-variant-numeric:tabular-nums; color:var(--ink); cursor:pointer; transition:border-color .12s, background .12s; }
.lv-pain-chip:hover { border-color:var(--amber); background:var(--panel); color:var(--strong); }
.lv-pain-dot { width:7px; height:7px; border-radius:50%; flex-shrink:0; }
.lv-drawer { padding:0 !important; overflow:hidden; }
.lv-drawer summary { list-style:none; cursor:pointer; display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:8px 12px; padding:12px 16px; user-select:none; }
.lv-drawer summary::-webkit-details-marker { display:none; }
.lv-drawer summary:hover { background:color-mix(in srgb,var(--panel) 65%,transparent); }
.lv-drawer-t { display:inline-flex; align-items:center; gap:8px; color:var(--strong); font-size:13.5px; }
.lv-drawer-t::before { content:"▸"; color:var(--amber); font-size:11px; transition:transform .12s; }
.lv-drawer[open] .lv-drawer-t::before { content:"▾"; }
.lv-dr-badges { display:flex; flex-wrap:wrap; gap:5px; align-items:center; }
.lv-drawer-body { padding:0 16px 14px; border-top:1px solid color-mix(in srgb,var(--line) 65%,transparent); padding-top:12px; }
[data-density="compact"] .lv-drawer summary { padding:9px 12px; }
[data-density="compact"] .lv-drawer-body { padding:10px 12px 12px; }
.lv-sw { padding:9px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 65%,transparent); }
.lv-sw:last-child { border-bottom:0; padding-bottom:0; }
.lv-radar { margin-top:10px; padding:9px 12px; border:1px solid var(--line); border-radius:6px; background:var(--bg); font-size:12.5px; }
.fan-leg { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:11px; color:var(--muted); margin-top:4px; }
.fan-leg i { display:inline-block; width:12px; height:8px; border-radius:2px; margin-right:5px; vertical-align:middle; }
.slider-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; padding:8px 11px; background:var(--bg); border:1px solid var(--line); border-radius:6px; font-size:12px; }
.slider-row input[type=range] { flex:1 1 140px; }
@media (prefers-reduced-motion:no-preference){ .scanning { animation:pulse 1.4s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Crypto Desk</span>
      <span class="switch" aria-label="Desk switcher">
        <a href="/decide" title="Unified Decision Hub: Find, Evaluate &amp; Scorecard (press d)">[★] Decide</a>
        <a href="/desk" title="Wealthsimple TFSA desk (press a)">[A] TFSA</a>
        <span aria-current="page">[B] Crypto</span>
        <a href="/guide#crypto" title="Platform Guide for Decide, Stocks &amp; Crypto (press g)">[?] Guide</a>
      </span>
      <span class="right">
        <span id="h-age" class="muted" style="font-size:12px" role="status"></span>
        <button class="btn" id="b-cmd" title="Quick jump (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn go" id="b-scan">Scan now</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="desk">1 Desk</button>
      <button role="tab" data-tab="trade">2 Trade Lab</button>
      <button role="tab" data-tab="signals">3 Signals</button>
      <button role="tab" data-tab="carry">4 Carry &amp; Options</button>
      <button role="tab" data-tab="book">5 Book</button>
      <button role="tab" data-tab="lab">6 Lab</button>
      <button role="tab" data-tab="odds">7 Odds</button>
      <button role="tab" data-tab="levels">8 Levels</button>
      <button role="tab" data-tab="replay">9 Replay</button>
    </nav>
  </div>
</header>
<main>
  <div class="ctx-deck" id="crypto-ctx" style="display:none">
    <div class="ctx-row" id="crypto-stats-row" style="display:none">
      <span class="stat" id="h-btc"></span>
      <span class="stat" id="h-macro"></span>
      <span class="stat" id="h-heat"></span>
      <span class="stat" id="h-day"></span>
    </div>
    <div class="ctx-row subtle muted" id="weather-bar" title="How wild the market is now against four years (the checked Odds model, never direction)"></div>
  </div>
  <div id="notices"></div>
  <section id="tab-desk" class="tab" role="tabpanel"></section>
  <section id="tab-trade" class="tab" role="tabpanel"></section>
  <section id="tab-signals" class="tab" role="tabpanel"></section>
  <section id="tab-carry" class="tab" role="tabpanel"></section>
  <section id="tab-book" class="tab" role="tabpanel"></section>
  <section id="tab-lab" class="tab" role="tabpanel"></section>
  <section id="tab-odds" class="tab" role="tabpanel"></section>
  <section id="tab-levels" class="tab" role="tabpanel"></section>
  <section id="tab-replay" class="tab" role="tabpanel"></section>
</main>
<dialog id="dlg" aria-labelledby="dlg-title"></dialog>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Quick jump palette"></dialog>
<div id="tip"></div>
<script>
'use strict';
const $ = id => document.getElementById(id);
const S = {
  data:null, tab:'desk', ticket:null, coin:null, seq:0,
  sim:{ coin:'BTC', side:'long', compare_both:true, stop_pct:5, target_r:2, leverage:'', risk_pct:null, hold_hours:72,
        order_mode:null, view_drift_pct:0, view_vol_mult:1, result:null, loading:false, error:'', seq:0 },
  odds:{ coin:'BTC', days:7, side:'', leverage:'', stop_px:'', target_px:'', result:null, loading:false, error:'', seq:0 },
  levels:{ coin:'BTC', result:null, loading:false, error:'', seq:0, poll:null, status:null,
           view:(() => { try { return localStorage.getItem('crypto-levels-view') === 'ladder' ? 'ladder' : 'chart'; } catch { return 'chart'; } })(), iv:'1d', zoom:'recent', showPullback:false,
           layers:{ levels:true, liqs:true, gex:false, pain:false, range24h:false, sweeps:true, walls:false },
           plan:{ coin:'', entry:'', stop:'', target:'', hold:'', risk:'', ctx:'', tctx:'', thesis:'', setup:'' }, candles:{}, planRes:null, planErr:'', planLoading:false, planSeq:0, planLogged:false, suggest:{ coin:'', result:null, loading:false, error:'' },
           pick:null, pickItems:[], inspect:{ key:'', loading:false, data:null, error:'', seq:0 }, inspectCache:{},
           drawers:{ says:false, tested:false },
           sweeps:{ result:null, loading:false, error:'', autoRan:false, open:false } },
  plans:{ data:null, loading:false, error:'', seq:0, at:0, filter:'all' },
  execCoach:{ data:null, loading:false, error:'', at:0 },
  replay:{ interval:'1h', session:null, bars:[], committed:null, cursor:0, filled:false, liveMae:null, liveMfe:null,
           resolved:false, grading:null, reveal:null, stats:null, loading:false, error:'',
           form:{ side:'long', entry:'', stop:'', target:'', hold:'', mode:'maker_alo' } }
};
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const ok = x => typeof x === 'number' && isFinite(x);
const na = 'n/a';
const usd = (x,d=0) => ok(x) ? (x<0?'-':'')+'$'+Math.abs(x).toLocaleString('en-US',{minimumFractionDigits:d,maximumFractionDigits:d}) : na;
const susd = (x,d=0) => ok(x) ? (x>=0?'+':'')+usd(x,d) : na;
const big = x => !ok(x) ? na : Math.abs(x)>=1e9 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e9).toFixed(2)+'B' : Math.abs(x)>=1e6 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e6).toFixed(1)+'M' : usd(x);
const kbig = x => !ok(x) ? na : Math.abs(x)>=1e9 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e9).toFixed(2)+'B' : Math.abs(x)>=1e6 ? (x<0?'-':'')+'$'+(Math.abs(x)/1e6).toFixed(1)+'M' : Math.abs(x)>=1e4 ? (x<0?'-':'')+'$'+Math.round(Math.abs(x)/1e3)+'k' : usd(x);
const axp = x => !ok(x) ? na : Math.abs(x)>=1000 ? '$'+Math.round(x).toLocaleString('en-US') : px(x);
const px = x => !ok(x) ? na : '$'+(x>=1000 ? x.toLocaleString('en-US',{minimumFractionDigits:2,maximumFractionDigits:2}) : Number(x.toPrecision(5)).toString());
/*UI_KIT_JS*/
/*FAN_JS*/
const pct = (x,d=1) => ok(x) ? (x*100).toFixed(d)+'%' : na;
const spct = (x,d=1) => ok(x) ? (x>=0?'+':'')+pct(x,d) : na;
const num = (x,d=2) => ok(x) ? x.toFixed(d) : na;
const sgn = x => !ok(x) ? 'muted' : x>0 ? 'good' : x<0 ? 'warn' : '';
const hrs = h => !ok(h) ? na : h>=72 ? (h/24).toFixed(1)+' days' : h.toFixed(0)+'h';
const when = ms => ok(ms) ? new Date(ms).toLocaleString([], {month:'short',day:'numeric',hour:'2-digit',minute:'2-digit'}) : na;
const tier = t => `<span class="tier ${esc(t||'NONE')}">${esc(t ? t.toLowerCase() : 'untested')}</span>`;
const words = s => esc(String(s??'').replace(/_/g,' '));

async function api(path, body) {
  const opt = body === undefined ? {} : {method:'POST', headers:{'Content-Type':'application/json','X-Crypto-Desk':'1'}, body:JSON.stringify(body)};
  let res;
  try { res = await fetch('/crypto/api/'+path, opt); } catch { throw new Error('The desk server is not answering. Start it with: opt web'); }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.error || 'Request failed ('+res.status+')');
  return data;
}

/* ── Liquidation rail: one price axis, drawn to scale ─────────────────── */
function rail(r, wide, full=820) {
  if (!r || !ok(r.entry) || r.entry<=0) return '';
  const W = !wide ? 240 : innerWidth<760 ? Math.max(290, innerWidth-40) : full, H = wide ? 62 : 20, y = wide ? 34 : 10, long = r.side !== 'short';
  const stopD = ok(r.stop) ? Math.abs(r.entry-r.stop) : r.entry*0.05;
  const cap = long ? r.entry-5*stopD : r.entry+5*stopD;
  const far = ok(r.liq) && (long ? r.liq<cap : r.liq>cap);
  const liq = !ok(r.liq) ? null : far ? cap : r.liq;
  const pts = [r.entry, r.stop, r.target, r.mark, liq, ...(r.rungs||[])].filter(ok);
  if (liq===null) pts.push(cap);
  let lo = Math.min(...pts), hi = Math.max(...pts); const pad = (hi-lo)*0.05 || r.entry*0.01; lo -= pad; hi += pad;
  const X = v => Math.max(0, Math.min(W, (v-lo)/(hi-lo)*W));
  const band = (a,b,fill) => `<rect x="${Math.min(X(a),X(b)).toFixed(1)}" y="${y-5}" width="${Math.abs(X(a)-X(b)).toFixed(1)}" height="10" fill="${fill}"/>`;
  const tick = (v,h,c,w=2) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${y-h}" y2="${y+h}" stroke="${c}" stroke-width="${w}"/>`;
  let g = `<line x1="0" x2="${W}" y1="${y}" y2="${y}" stroke="var(--line)"/>`;
  if (liq!==null) g += band(long?lo:liq, long?liq:hi, 'var(--crimson-fill)') + tick(liq,8,'var(--crimson)');
  if (ok(r.stop)) g += band(r.stop, r.entry, 'var(--risk)') + tick(r.stop,8,'var(--strong)');
  if (ok(r.target)) g += tick(r.target,8,'var(--good)');
  (r.rungs||[]).forEach(v => g += tick(v,5,'var(--amber)',1.5));
  g += tick(r.entry, 8, 'var(--amber)');
  if (ok(r.mark)) g += `<circle cx="${X(r.mark).toFixed(1)}" cy="${y}" r="4.5" fill="var(--strong)" stroke="var(--surface)" stroke-width="2"/>`;
  if (wide) {
    const lab = (v,t,top,c) => { const x = X(v), a = x<60?'start':x>W-60?'end':'middle'; return `<text x="${x.toFixed(1)}" y="${top?y-13:y+24}" text-anchor="${a}" style="fill:${c||'var(--muted)'}">${t}</text>`; };
    if (liq!==null) g += lab(liq, (far?(long?'◂ ':''):'')+'liq '+px(r.liq)+(far&&!long?' ▸':''), true, 'var(--crimson)');
    if (ok(r.stop)) g += lab(r.stop, 'stop '+px(r.stop), false, 'var(--ink)');
    const crowd = liq!==null && !ok(r.stop) && Math.abs(X(liq)-X(r.entry))<200 && !(ok(r.target) && Math.abs(X(r.target)-X(r.entry))<200);
    g += lab(r.entry, 'entry '+px(r.entry), !crowd, 'var(--amber)');
    if (ok(r.target)) g += lab(r.target, 'target '+px(r.target), false, 'var(--good)');
    if (ok(r.mark) && Math.abs(X(r.mark)-X(r.entry))>(crowd?150:70)) g += lab(r.mark, 'now '+px(r.mark), false, 'var(--strong)');
  }
  const d = ok(r.liq) ? `liquidation ${px(r.liq)}, ${pct(Math.abs(r.entry-r.liq)/r.entry)} from entry` : 'cannot be liquidated at entry';
  const label = `${r.side}: entry ${px(r.entry)}, stop ${ok(r.stop)?px(r.stop):'none'}, ${d}`;
  return `<svg class="rail" viewBox="0 0 ${W} ${H}" ${wide?'':'style="min-width:150px;max-width:240px"'} role="img" aria-label="${esc(label)}" data-tip="${esc(label)}">${g}</svg>`;
}

/* ── Charts ───────────────────────────────────────────────────────────── */
const CH = {};
function chart(id, o) {
  const el = $(id); if (!el) return;
  const W = Math.max(280, el.clientWidth||600), H = o.h||190, m = {l:58,r:o.endLabels?64:12,t:10,b:22};
  const all = o.series.flatMap(s => s.pts);
  if (!all.length) { el.innerHTML = `<p class="muted">${esc(o.empty||'No data yet.')}</p>`; return; }
  let x0 = Math.min(...all.map(p=>p[0])), x1 = Math.max(...all.map(p=>p[0])); if (x0===x1) { x0-=1; x1+=1; }
  let y0 = Math.min(...all.map(p=>p[1]), ...(o.zero?[0]:[])), y1 = Math.max(...all.map(p=>p[1]), ...(o.zero?[0]:[]));
  if (o.yr) [y0,y1] = o.yr; else { const p=(y1-y0)*.06||Math.abs(y1)*.05||1; y0 -= (o.zero&&y0===0)?0:p; y1 += (o.zero&&y1===0)?0:p; }
  if (o.xr) [x0,x1] = o.xr;
  const bars = o.kind==='bar', slot = bars ? (W-m.l-m.r)/o.series[0].pts.length : 0;
  const X = v => bars ? m.l+(v-x0+.5)*slot : m.l+(v-x0)/(x1-x0)*(W-m.l-m.r), Y = v => H-m.b-(v-y0)/(y1-y0)*(H-m.t-m.b);
  let g = '';
  for (let i=0;i<4;i++) { const v=y0+(y1-y0)*i/3; g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)" stroke-opacity=".45"/><text x="${m.l-8}" y="${(Y(v)+4).toFixed(1)}" text-anchor="end">${esc(o.yf(v))}</text>`; }
  if (o.xf) [0,.5,1].forEach(t => { const v=x0+(x1-x0)*t; g += `<text x="${(bars?m.l+t*(W-m.l-m.r):X(v)).toFixed(1)}" y="${H-6}" text-anchor="${t===0?'start':t===1?'end':'middle'}">${esc(o.xf(v))}</text>`; });
  if (o.zero) g += `<line x1="${m.l}" x2="${W-m.r}" y1="${Y(0).toFixed(1)}" y2="${Y(0).toFixed(1)}" stroke="var(--muted)"/>`;
  if (o.diag) g += `<line x1="${X(0)}" y1="${Y(0)}" x2="${X(1)}" y2="${Y(1)}" stroke="var(--muted)" stroke-dasharray="4 4"/>`;
  o.series.forEach(s => {
    if (bars) s.pts.forEach(p => { const w=Math.max(1,slot-2), top=Math.min(Y(0),Y(p[1])), h=Math.max(1,Math.abs(Y(0)-Y(p[1]))); g += `<rect x="${(X(p[0])-w/2).toFixed(1)}" y="${top.toFixed(1)}" width="${w.toFixed(1)}" height="${h.toFixed(1)}" rx="1" fill="${p[1]>=0?(o.pos||'var(--long)'):(o.neg||'var(--short)')}"/>`; });
    else if (o.kind==='dot') s.pts.forEach(p => g += `<circle cx="${X(p[0]).toFixed(1)}" cy="${Y(p[1]).toFixed(1)}" r="${p[2]&&p[2].hot?5:3}" fill="${p[2]&&p[2].hot?'var(--good)':s.color}" fill-opacity="${p[2]&&p[2].hot?1:.5}"/>`);
    else { g += `<polyline fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round" points="${s.pts.map(p=>X(p[0]).toFixed(1)+','+Y(p[1]).toFixed(1)).join(' ')}"/>`; if (o.endLabels) { const p=s.pts[s.pts.length-1]; g += `<text x="${W-m.r+6}" y="${Y(p[1])+4}" style="fill:var(--ink)">${esc(s.name)}</text>`; } }
  });
  g += `<line class="xh" y1="${m.t}" y2="${H-m.b}" stroke="var(--muted)" stroke-dasharray="2 3" visibility="hidden"/>`;
  const leg = o.series.length>1 ? `<div class="legend">${o.series.map(s=>`<span><i style="background:${s.color}"></i>${esc(s.name)}</span>`).join('')}</div>` : '';
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(o.label||'chart')}">${g}</svg>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('.xh');
  svg.onmousemove = e => {
    const b = svg.getBoundingClientRect(), mx = (e.clientX-b.left)*W/b.width, my = (e.clientY-b.top)*H/b.height;
    let best=null, bd=1e9;
    o.series.forEach(s => s.pts.forEach((p,i) => { const d = o.kind==='dot' ? Math.hypot(X(p[0])-mx, Y(p[1])-my) : Math.abs(X(p[0])-mx); if (d<bd) { bd=d; best=[s,p,i]; } }));
    if (!best || (o.kind==='dot' && bd>16)) { tip(); return; }
    if (o.kind!=='dot') { xh.setAttribute('x1',X(best[1][0])); xh.setAttribute('x2',X(best[1][0])); xh.setAttribute('visibility','visible'); }
    tip(e, o.tip ? o.tip(best[1], best[2]) : esc(o.yf(best[1][1])));
  };
  svg.onmouseleave = () => { xh.setAttribute('visibility','hidden'); tip(); };
}
// Called on every mouse move: re-parse and measure only when the text changes; move by transform (no layout).
let tipHtml = null, tipW = 0, tipH = 0;
function tip(e, html) {
  const t = $('tip'); if (!e) { if (tipHtml !== null) { t.style.display='none'; tipHtml = null; } return; }
  if (html !== tipHtml) { t.innerHTML = html; t.style.display='block'; tipHtml = html; tipW = t.offsetWidth; tipH = t.offsetHeight; }
  t.style.transform = `translate3d(${Math.min(e.clientX+14, innerWidth-tipW-8)}px,${Math.min(e.clientY+14, innerHeight-tipH-8)}px,0)`;
}
document.addEventListener('mousemove', e => { const n = e.target.closest && e.target.closest('[data-tip]'); if (n) tip(e, esc(n.dataset.tip)); else if (!e.target.closest || !e.target.closest('svg:not(.ladder):not(.lv-svg)')) tip(); });

/* ── Page sections ────────────────────────────────────────────────────── */
const gates = list => (list||[]).map(g => `<span class="gate ${g.hard?'hard':''}">${esc(g.text)}</span>`).join('');
const coinBtn = c => `<button class="link" data-coin="${esc(c)}">${esc(c)}</button>`;
const EV = {oos_scoreboard:'from its walk-forward test', conservative_prior:'an untested prior'};

function head(d) {
  const s = d.snapshot;
  $('h-age').textContent = d.refreshing ? 'Scanning the market…' : s ? 'Scanned '+Math.max(0,Math.round((s.server_ms-s.asof_ms)/1000))+'s ago' : '';
  $('h-age').className = 'muted'+(d.refreshing?' scanning':''); $('b-scan').disabled = d.refreshing;
  let n = '';
  if (d.error) n += `<div class="notice bad"><b>${esc(d.error)}</b>${s?' Showing the last good scan.':''}</div>`;
  if (!s) { $('notices').innerHTML = n + `<div class="notice">${d.refreshing?'First scan is running. It downloads price history for each coin, which takes about a minute; later scans take seconds.':'No scan yet. Press Scan now.'}</div>`; return; }
  const bad = s.pipes.filter(x => x.status==='error');
  if (bad.length) n += `<div class="notice">Working without: ${bad.map(x=>esc(x.name)).join(', ')}. Anything that depends on them is marked unavailable.</div>`;
  $('notices').innerHTML = n;
  const m = s.market, b = s.book;
  const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = '';
  const sRow = $('crypto-stats-row'); if (sRow) sRow.style.display = '';
  $('h-btc').innerHTML = m.btc ? `Bitcoin <b>${px(m.btc.px)}</b> <span class="${sgn(m.btc.ret)}">${spct(m.btc.ret)}</span> ${esc(m.regime)} regime` : '';
  $('h-macro').innerHTML = `Macro <b class="${s.macro.posture==='DEPLOY'?'good':s.macro.posture==='HALF_SIZE'?'warn':'liq'}">${words(s.macro.posture).toLowerCase()}</b>`;
  $('h-heat').innerHTML = `Open risk <b class="${b.heat_frac>=1?'liq':''}">${usd(b.open_risk_usd)}</b> of ${usd(b.heat_limit_usd)}`;
  $('h-day').innerHTML = `Today <b class="${sgn(b.daily_pnl_usd)}">${susd(b.daily_pnl_usd,2)}</b>`;
}
const meter = (label, val, max, text) => { const f = ok(val)&&ok(max)&&max>0 ? val/max : 0; return `<div class="meter"><div class="cap"><span>${label}</span><b>${text}</b></div><div class="track"><div class="fill ${f>=1?'over':''}" style="width:${Math.min(100,Math.max(0,f*100)).toFixed(1)}%"></div></div></div>`; };

function positionBlock(p, live, full) {
  const t = live ? '' : `<button class="btn" data-close="${p.id}">${p.status==='working'?'Cancel order':'Close'}</button>`;
  const pnl = live ? p.unrealized_pnl_usd : p.net_pnl_usd;
  const flags = live ? p.flags.map(f=>`<span class="${['NO_STOP','PARTIAL_STOP','STOPS_UNKNOWN'].includes(f)?'warn':'liq'}">${words(f).toLowerCase()}</span>`).join(' ') : p.needs_rebalance ? '<span class="liq">add perp margin or cut both legs</span>' : '';
  const size = live ? `${usd(p.value_usd)} at ${num(p.leverage,1)}x ${esc(p.margin_mode)}` : p.status==='working' ? `${usd(p.planned_qty*p.mark_px)} resting, not filled yet` : `${usd(p.notional_usd)} at ${num(p.leverage,2)}x`;
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(p.coin)} ${esc(p.side)}</span><span class="muted">${live?'live account':esc(p.playbook)}</span><span>${size}</span>
    ${p.status==='working'?'':`<span class="${sgn(pnl)}">${susd(pnl,2)}${ok(p.r_now)?` (${num(p.r_now)}R)`:''}</span>`}
    ${!live&&p.status==='open'?`<span class="muted">funding ${susd(p.funding_usd,2)}</span>`:''}${live&&ok(p.hourly_carry_usd)?`<span class="muted">funding ${susd(p.hourly_carry_usd*24,2)}/day</span>`:''}
    ${p.mark_stale?'<span class="warn">no live price</span>':''}${flags}${t}</div>${rail(p.rail,true,full)}</div>`;
}
function signalCard(s) {
  return `<div class="pos"><div class="top"><span class="name">${coinBtn(s.coin)} ${esc(s.side)} ${num(s.leverage,2)}x</span><span class="muted">${esc(s.playbook)}</span>${tier(s.tier)}
    <span>risk ${usd(s.risk_usd)}</span><span class="${sgn(s.maker_ev_usd)}" title="Expected value after costs">${susd(s.maker_ev_usd,2)} EV</span><button class="btn" data-sim="${esc(s.coin)}|${esc(s.side)}|${ok(s.stop_dist_frac)?(s.stop_dist_frac*100).toFixed(2):''}">Simulate</button><button class="btn" data-stage="${esc(s.playbook_id)}|${esc(s.coin)}|${esc(s.side)}">Stage</button></div>${rail(s.rail,true)}${gates(s.gates)}</div>`;
}
function renderDesk(s) {
  const b = s.book, m = s.market, cx = m.context||{};
  const pos = [...s.wallet.positions.map(p=>positionBlock(p,true)), ...s.paper.open.map(p=>positionBlock(p,false))].join('');
  const v = s.ideas, idea = x => signalCard(x).replace('</div>', `<span class="muted">${esc(x.evidence)}, ${susd(x.ev_per_risk,2)} per $1 risked</span></div>`);
  const hr = s.high_risk, hrList = rows => rows.map(b => `<div class="pos"><div class="top"><span class="name">${coinBtn(b.coin)} ${esc(b.side)} ${num(b.leverage,0)}x</span>
    <span class="good">win ${usd(b.win_usd)}</span><span class="liq">lose ${usd(b.loss_usd)}</span><span class="muted">${pct(b.p_liq_72h,0)} liquidated in 72h, ${pct(b.p_target_72h,0)} reach target</span>
    <span class="muted">costs ${usd(b.cost_usd,2)}</span><button class="btn" data-hr="${esc(b.coin)}|${esc(b.side)}" ${hr.open.length>=hr.max_open?'disabled':''}>Open bet</button></div>
    <p class="muted">${esc(b.why)}</p></div>`).join('') || '<p class="muted">None right now.</p>';
  const ideas = (rows, none) => rows.length ? rows.map(idea).join('') : `<p class="muted">${none}</p>`;
  const blocked = v.no_trade.map(x => `<div class="pos"><div class="top"><span class="name">${coinBtn(x.coin)} ${esc(x.side)}</span>${tier(x.tier)}<span class="muted">${esc(x.evidence)}</span></div><p class="muted">${esc(x.why)}</p></div>`).join('');
  const dec = s.decisions, decCls = {ACTIONABLE:'good',WATCH:'warn',PASS:'muted'};
  const decRow = x => `<div class="pos"><div class="top"><span class="badge ${x.verdict==='ACTIONABLE'?'b-green':x.verdict==='WATCH'?'b-amber':'b-muted'}">${esc(x.verdict)}</span><span class="name">${coinBtn(x.coin)} ${x.side==='carry'?'':esc(x.side)}</span><span class="muted">${esc(x.playbook)}, ${x.tested?esc(x.tier).toLowerCase():'untested'}</span>${x.regime_priority?'<span class="good">fits the Bitcoin regime</span>':''}</div>
    <p>${esc(x.thesis)}</p><p><span class="muted">Edge</span> ${esc(x.edge)} <span class="muted">· Out if</span> ${esc(x.invalidation)}</p>
    ${x.flags.map(f=>`<p class="${f.level==='fail'?'liq':'warn'}">${f.level==='fail'?'✗':'!'} ${esc(f.text)}</p>`).join('')}</div>`;
  const decOn = dec.rows.filter(x=>x.verdict!=='PASS'), decOff = dec.rows.filter(x=>x.verdict==='PASS');
  const al = s.alerts.map(a => `<div class="alert ${esc(a.severity)}"><b>${esc(a.title)}</b><br/>${esc(a.body)}</div>`).join('');
  const dv = cx.dvol_btc, fg = cx.fear_greed, st = cx.stablecoins;
  const majors = ['BTC','ETH','SOL'].map(sym => {
    const row = (s.coins || []).find(q => q.coin === sym);
    const sp = row && Array.isArray(row.spark) && row.spark.length >= 2 ? sparkSvg(row.spark, {w: 108, h: 28}) : '';
    return `<div class="major-card"><div class="major-top"><div class="major-px"><span class="name" style="font-size:14.5px">${esc(sym)}</span>
      ${row ? `<b class="mono" style="color:var(--strong);font-size:15px">${px(row.px)}</b><span class="mono ${sgn(row.ret)}">${spct(row.ret)}</span>` : '<span class="muted">not in universe</span>'}</div>
      ${sp}</div>
      <div class="major-acts"><button class="btn go" data-sim="${sym}">Trade Lab</button><button class="btn" data-odds="${sym}">Odds</button><button class="btn" data-levels="${sym}">Levels</button><button class="btn" data-coin="${sym}">Coin call</button>${row ? `<span class="muted mono" style="margin-left:auto;font-size:11.5px">funding ${spct(row.funding_apr,0)}/yr</span>` : ''}</div></div>`;
  }).join('');
  const swCnt = S.levels.sweeps && S.levels.sweeps.result && Array.isArray(S.levels.sweeps.result.setups) ? S.levels.sweeps.result.setups.length : 0;
  const swDeskBadge = swCnt > 0
    ? `<button type="button" class="lv-pill warn" data-tab="levels" title="Jump to Tab 8 Levels &amp; Sweep Radar">⚡ ${swCnt} live sweep${swCnt > 1 ? 's' : ''} (${esc(swTier(S.levels.sweeps.result.setups))}) →</button>`
    : `<button type="button" class="lv-pill" data-tab="levels" title="Jump to Tab 8 Levels &amp; Sweep Radar">Levels &amp; Sweep Radar →</button>`;
  $('tab-desk').innerHTML = `<div class="grid">
  <div class="c8 box"><h2>Your risk right now</h2>
    ${meter('Open risk against the heat budget', b.open_risk_usd, b.heat_limit_usd, `${usd(b.open_risk_usd)} of ${usd(b.heat_limit_usd)}`)}
    ${meter('Total exposure', b.gross_usd, b.equity_usd*b.max_gross_leverage, `${num(b.gross_leverage,2)}x of ${num(b.max_gross_leverage,0)}x equity`)}
    ${meter("Today's loss against the daily limit", Math.max(0,-b.daily_pnl_usd), b.daily_limit_usd, `${susd(b.daily_pnl_usd,2)} (stops at -${usd(b.daily_limit_usd)})`)}
    ${pos || `<p class="muted">No open positions. Open <button class="link" data-tab="trade">Trade Lab</button> to model a leveraged idea, or stage one of the signals below.</p>`}</div>
  <div class="c4 box"><h2>Needs attention</h2>${al || '<p class="muted">Nothing needs you right now.</p>'}</div>
  <div class="c12 box"><div class="lv-head"><h2>Majors — Coin call &amp; Trade Lab</h2>${swDeskBadge}</div><p class="muted">Open Coin call for the registered trend lean and evidence-scaled size, or Trade Lab to model Long vs Short probabilities.</p><div class="cardset">${majors}</div></div>
  <div class="c8 box"><h2>Decision board</h2>
    <p><b>${esc(dec.headline)}</b> <span class="muted">${esc(m.gate.text)}</span></p>
    ${decOn.map(decRow).join('')}
    ${(v.longs.length || v.shorts.length) ? `<div class="cardset" style="margin-top:10px"><div class="subpanel"><h3 style="margin-top:0">Clear longs</h3>${ideas(v.longs, 'None clear.')}</div><div class="subpanel"><h3 style="margin-top:0">Clear shorts</h3>${ideas(v.shorts, 'None clear.')}</div></div>` : ''}
    ${decOff.length?`<details id="dec-pass" ${$('dec-pass')&&$('dec-pass').open?'open':''} style="margin-top:10px"><summary class="muted" style="cursor:pointer">${decOff.length} passed on, with the reasons</summary>${decOff.map(decRow).join('')}</details>`:''}
    ${v.no_trade.length?`<details id="dec-blk" ${$('dec-blk')&&$('dec-blk').open?'open':''} style="margin-top:6px"><summary class="muted" style="cursor:pointer">${v.no_trade.length} blocked candidates (${esc(v.headline)})</summary>${blocked}</details>`:''}</div>
  <div class="c4 box"><h2>Conditions</h2><dl>
    <dt>Bitcoin regime</dt><dd>${esc(m.regime)}</dd>
    <dt>Macro throttle</dt><dd>${words(s.macro.posture).toLowerCase()}, ${num(s.macro.multiplier,2)}x size</dd>
    ${s.cross_asset_regime && s.cross_asset_regime.posture ? `<dt>Cross-asset posture</dt><dd><a href="/decide?tab=thesis">${esc(words(s.cross_asset_regime.posture))}</a></dd>` : ''}
    ${s.cross_asset_regime && s.cross_asset_regime.crowding_state && s.cross_asset_regime.crowding_state !== 'UNAVAILABLE' ? `<dt>Crowding timing</dt><dd>${esc(words(s.cross_asset_regime.crowding_state))}</dd>` : ''}
    <dt>Next contested event</dt><dd>${hrs(s.macro.next_contested_hours)}</dd>
    <dt>Bitcoin implied vol</dt><dd>${dv?num(dv.current_dvol_pct,0)+'%, '+num(dv.dvol_percentile_1y,0)+'th percentile':na}</dd>
    <dt>Fear and greed</dt><dd>${fg?esc(fg.value)+', '+esc(String(fg.classification||'').toLowerCase()):na}</dd>
    <dt>Stablecoin supply</dt><dd>${st?esc(String(st.regime).toLowerCase()):na}</dd>
    <dt>Weekend window</dt><dd>${m.weekend_window?'open':'closed'}</dd>
    <dt>Coins scanned</dt><dd>${m.universe_size}</dd></dl>
    <p class="muted" style="margin-top:10px">${s.macro.reasons.map(esc).join(' ')}</p></div>
  <div class="c12 box"><h2>High risk, paper only</h2><p class="warn">${esc(hr.note)}</p>
    <p class="muted">${usd(hr.stake_usd)} per bet, ${hr.open.length} of ${hr.max_open} open. Each bet closes itself after ${hr.hold_hours} hours.</p>
    <div class="cardset"><div class="subpanel"><h3 style="margin-top:0">Longs</h3>${hrList(hr.longs)}</div><div class="subpanel"><h3 style="margin-top:0">Shorts</h3>${hrList(hr.shorts)}</div>
    <div class="subpanel"><h3 style="margin-top:0">Open bets</h3>${hr.open.map(p=>positionBlock(p,false,440)).join('') || '<p class="muted">None open.</p>'}
    ${hr.summary.closed_trades ? `<p class="muted">${hr.summary.closed_trades} closed, ${susd(hr.summary.realized_pnl_usd,2)} on ${usd(hr.summary.staked_usd)} staked.</p>` : ''}</div></div></div>
  <div class="c12 box"><h2>Market</h2><div class="scroll"><table><thead><tr><th>Coin</th><th>21d</th><th class="n">Price</th><th class="n">24h</th><th class="n">Funding, yearly</th><th class="n">24h volume</th><th class="n">Open interest</th><th class="n">Max leverage</th><th>Spot hedge</th><th></th></tr></thead><tbody>
    ${s.coins.map(c=>{
      const sp = Array.isArray(c.spark) && c.spark.length >= 2 ? sparkSvg(c.spark, {w: 62, h: 18}) : '<span class="muted">—</span>';
      const rP = ok(c.ret) ? Math.min(100, Math.round(Math.abs(c.ret) * 900)) : 0;
      const rC = ok(c.ret) && c.ret >= 0 ? 'var(--good)' : 'var(--warn)';
      const fP = ok(c.funding_apr) ? Math.min(100, Math.round(Math.abs(c.funding_apr) * 140)) : 0;
      const fC = ok(c.funding_apr) && c.funding_apr >= 0 ? 'var(--amber)' : 'var(--blue)';
      return `<tr class="row"><td>${coinBtn(c.coin)}</td><td class="spark-box">${sp}</td><td class="n">${px(c.px)}</td><td class="n ${ok(c.ret)?'cbar ':''}${sgn(c.ret)}" style="--p:${rP}%;--cbar-c:${rC}">${spct(c.ret)}</td><td class="n ${ok(c.funding_apr)?'cbar':''}" style="--p:${fP}%;--cbar-c:${fC}">${spct(c.funding_apr,0)}</td><td class="n">${big(c.volume)}</td><td class="n">${big(c.oi)}</td><td class="n">${c.max_leverage}x</td><td>${c.spot?'on Hyperliquid':'<span class="muted">none</span>'}</td><td class="n"><button class="btn go" data-sim="${esc(c.coin)}">Trade Lab</button> <button class="btn" data-coin="${esc(c.coin)}">Plan</button></td></tr>`;
    }).join('')}
    </tbody></table></div></div>
  <div class="c12 box"><h2>Data feeds</h2><div class="pipes">${s.pipes.map(x=>`<span class="${esc(x.status)}" data-tip="${esc((x.detail||x.status)+(ok(x.age_sec)&&x.age_sec>1?', '+Math.round(x.age_sec)+'s old':''))}">${esc(x.name)}</span>`).join('')}</div></div></div>`;
}
const PB = [['xsect_momentum','Momentum','Buys the strongest and sells the weakest coins for their volatility, for five days.'],
  ['oi_washout_reversal','Washout reversal','Buys after forced sellers are flushed out, open interest collapses and price closes back above the break.'],
  ['neg_funding_squeeze','Short squeeze','Buys strong coins while crowded shorts pay to stay short.'],
  ['oi_compression_squeeze','OI-compression squeeze','Fades the crowded side when leverage builds inside a tight range and the order book leans against it.']];
function boardLine(r) {
  if (!r || !r.tested) return 'Not walk-forward tested yet. Expected values below use an untested prior.';
  return `Walk-forward: ${r.passing} of ${r.windows} blocks positive, Sharpe ${num(r.sharpe)}, t ${num(r.tstat)}, ${num(r.maker_bps,0)} bps per trade resting and ${num(r.taker_bps,0)} bps crossing the spread.`;
}
function renderSignals(s) {
  $('tab-signals').innerHTML = `<div class="grid">${PB.map(([id,name,what]) => {
    const rows = s.signals.filter(x=>x.playbook_id===id), bd = s.scoreboard.find(x=>x.playbook_id===id);
    return `<div class="c12 box"><h2>${name} ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>${what} <span class="muted">${boardLine(bd)}</span></p>
    ${!rows.length?'<p class="muted">No signal in this scan.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Liquidation rail</th><th class="n">Entry</th><th class="n">Stop</th><th class="n">Leverage</th><th class="n">Liquidation</th><th class="n">Size</th><th class="n">Risk</th><th class="n">EV resting / crossing</th><th class="n">Funding</th><th class="n">Slippage</th><th>Blocked by</th><th></th></tr></thead><tbody>
    ${rows.map(x=>`<tr class="row"><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td style="width:250px">${rail(x.rail)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.stop_px)}<br/><span class="muted">${pct(x.stop_dist_frac)}</span></td><td class="n">${num(x.leverage)}x<br/><span class="muted">safe ${num(x.max_safe_leverage)}x</span></td><td class="n liq">${px(x.liq_px)}<br/>${pct(x.liq_dist_frac,0)} away</td><td class="n">${usd(x.notional_usd)}</td><td class="n">${usd(x.risk_usd)}</td><td class="n"><span class="${sgn(x.maker_ev_usd)}">${susd(x.maker_ev_usd,2)}</span> / <span class="${sgn(x.taker_ev_usd)}">${susd(x.taker_ev_usd,2)}</span><br/><span class="muted">${esc(EV[x.ev_source]||'')}</span></td><td class="n">${spct(x.funding_apr,0)}</td><td class="n">${num(x.entry_slippage_bps,1)} / ${num(x.exit_slippage_bps,1)}<br/><span class="muted">${x.slippage_source==='l2_book'?'live book':'estimate'}</span></td><td>${gates(x.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="${esc(id)}|${esc(x.coin)}|${esc(x.side)}">Stage</button></td></tr>`).join('')}
    </tbody></table></div>`}</div>`; }).join('')}</div>`;
}
const VERD = {HYPERLIQUID_PERP:'Use the perp', DERIBIT_OPTION:'Use the option', PERP_IF_TIGHT_STOP:'Perp, if the stop is tight', TOSS_UP:'No clear winner'};
function renderCarry(s) {
  const d = s.divergence, bd = s.scoreboard.find(x=>x.playbook_id==='funding_carry');
  $('tab-carry').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Funding carry ${bd&&bd.tested?tier(bd.status):tier('')}</h2><p>Hold the coin, short the same amount of perp, and collect the funding. Basis moves and the short's margin are the risks that remain. <span class="muted">${boardLine(bd)}</span></p>
  ${!s.carry.length?'<p class="muted">No coin pays at least 25% a year right now.</p>':`<div class="scroll"><table><thead><tr><th>Coin</th><th>Hedge</th><th class="n">Funding now</th><th class="n">Predicted</th><th class="n">7-day average</th><th class="n">Net on capital</th><th class="n">Above other venues</th><th class="n">Basis</th><th class="n">Breakeven</th><th class="n">Cost</th><th class="n">Perp liquidation</th><th>Blocked by</th><th></th></tr></thead><tbody>
  ${s.carry.map(o=>`<tr class="row"><td>${coinBtn(o.coin)}</td><td>${o.native_spot?esc(o.spot_pair):'<span class="muted">DEX swap</span>'}</td><td class="n">${spct(o.current_apr,0)}</td><td class="n">${spct(o.predicted_apr,0)}</td><td class="n">${spct(o.avg_7d_apr,0)}</td><td class="n ${sgn(o.net_capital_apr)}">${spct(o.net_capital_apr)}</td><td class="n">${spct(o.cex_spread_apr,0)}</td><td class="n">${ok(o.basis_bps)?num(o.basis_bps,1)+' bps':na}</td><td class="n">${hrs(o.breakeven_hours)}</td><td class="n">${num(o.cost_bps,0)} bps</td><td class="n liq">${pct(o.perp_liq_dist_frac,0)} up</td><td>${gates(o.gates)||'<span class="good">clear</span>'}</td><td class="n"><button class="btn" data-stage="funding_carry|${esc(o.coin)}|">Stage</button></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Perp or option</h2><p class="muted">The same dollars at risk, held five days, in a Hyperliquid perp and a Deribit option.</p><div class="cardset">
  ${s.vehicles.map(v=>`<div class="subpanel"><div class="verdict">${esc(v.coin)} ${esc(v.direction)}: ${esc(VERD[v.verdict]||v.verdict)}</div><p>${esc(v.reason)}</p><dl><dt>Option</dt><dd>${px(v.strike)} strike, ${num(v.dte,0)} days, ${usd(v.premium_usd)}</dd><dt>Implied / realized vol</dt><dd>${pct(v.iv,0)} / ${pct(v.rv,0)}</dd><dt>Option breakeven</dt><dd>${spct(v.option_be_frac)}</dd><dt>Perp breakeven</dt><dd>${spct(v.perp_be_frac,2)}</dd><dt>Perp at equal risk</dt><dd>${usd(v.perp_notional_usd)} at ${num(v.perp_leverage,1)}x</dd><dt>Safe perp leverage</dt><dd>${ok(v.safe_leverage)?num(v.safe_leverage,1)+'x on '+usd(v.safe_margin_usd):'none'}</dd><dt>Perp liquidation</dt><dd class="liq">${px(v.liq_px)}</dd></dl>${v.liq_trap?'<p class="liq" style="margin-top:6px">Equal-risk leverage puts liquidation too close to the stop.</p>':''}</div>`).join('') || '<p class="muted">Deribit data is unavailable.</p>'}</div></div>
  <div class="c5 box"><h2>Prediction markets against Deribit</h2><p class="muted">${d?`${d.compared} contracts compared, ${d.actionable} outside their threshold. Average gap ${num(d.mean_abs_pts,1)} points. Dots on the line agree.`:'Unavailable.'} Unchecked: a gap between two prices, not a tested signal.</p><div id="ch-div"></div></div>
  <div class="c7 box"><h2>Widest gaps</h2>${d&&d.top.length?`<div class="scroll"><table><thead><tr><th>Contract</th><th class="n">Expires</th><th class="n">Market</th><th class="n">Deribit</th><th class="n">Gap</th><th class="n">Needed</th></tr></thead><tbody>${d.top.map(x=>`<tr class="row" data-tip="${esc(x.note)}"><td>${esc(x.title)}<br/><span class="muted">${esc(x.venue)}, ${words(x.rule).toLowerCase()} ${[x.low,x.high].filter(ok).map(px).join(' to ')}${x.barrier?', approximate':''}</span></td><td class="n">${hrs(x.dte_days*24)}</td><td class="n">${pct(x.pred)}</td><td class="n">${pct(x.deribit)}</td><td class="n ${x.actionable?'good':''}">${x.gap_pts>=0?'+':''}${num(x.gap_pts,1)}</td><td class="n muted">${num(x.threshold_pts,0)}</td></tr>`).join('')}</tbody></table></div>`:'<p class="muted">No comparable contracts.</p>'}</div></div>`;
  if (d && S.tab==='carry') chart('ch-div', {kind:'dot', h:300, xr:[0,1], yr:[0,1], diag:true, series:[{name:'contracts', color:'var(--short)', pts:d.points.map(p=>[p.x,p.y,{hot:p.a,t:p.t,u:p.u,d:p.d}])}], xf:v=>'Deribit '+pct(v,0), yf:v=>pct(v,0), label:'Prediction market probability against Deribit probability', tip:p=>`${esc(p[2].t)}<br/>market ${pct(p[1])}, Deribit ${pct(p[0])}, ${hrs(p[2].d*24)}`});
}
const PLAN_SETUP_TAGS = [
  ['', 'Setup tag (optional)'],
  ['PULLBACK', 'Pullback'],
  ['SWEEP_RECLAIM', 'Sweep & Reclaim'],
  ['BREAKOUT', 'Breakout'],
  ['LIQ_MAGNET', 'Liq / Draw Magnet'],
  ['LEVEL_FADE', 'Level Fade'],
  ['MEAN_REVERT', 'Mean Reversion'],
  ['RANGE_PLAY', 'Range Play'],
];
function fmtDurMin(m) {
  if (!ok(m)) return na;
  if (m < 1) return '0m';
  if (m < 90) return Math.round(m) + 'm';
  if (m < 48 * 60) return (m / 60).toFixed(1) + 'h';
  return (m / 1440).toFixed(1) + 'd';
}
function fmtSignedR(v) {
  return ok(v) ? (v >= 0 ? '+' : '') + num(v, 2) + 'R' : na;
}
function planCalSvg(cal) {
  const c = cal || {}, minN = c.min || 20, resN = c.resolved || 0;
  if (!c.ready) {
    const pctDone = Math.min(100, Math.round((resN / Math.max(1, minN)) * 100));
    return `<p class="muted" style="font-size:12px;margin:4px 0">Predicted vs actual reliability unlocks at <b>${minN}</b> resolved plans (<b>${resN} / ${minN}</b> so far).</p>
      <div class="pf-prog"><i style="width:${pctDone}%"></i></div>
      <p class="muted" style="font-size:11px;margin:6px 0 0">Log plans from Tab 8 Levels; open plans resolve automatically from 15m candles.</p>`;
  }
  const buckets = Array.isArray(c.buckets) ? c.buckets : [];
  if (!buckets.length) return '<p class="muted" style="font-size:12px">No decided (target/stop) plans with no-lean probabilities yet.</p>';
  const W = 360, H = 205, m = { l: 38, r: 16, t: 12, b: 28 };
  const X = v => m.l + Math.max(0, Math.min(1, v)) * (W - m.l - m.r);
  const Y = v => H - m.b - Math.max(0, Math.min(1, v)) * (H - m.t - m.b);
  let g = '';
  [0, 0.25, 0.5, 0.75, 1].forEach(v => {
    const y = Y(v).toFixed(1), x = X(v).toFixed(1);
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${y}" y2="${y}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<line x1="${x}" x2="${x}" y1="${m.t}" y2="${H - m.b}" stroke="var(--line)" stroke-opacity=".28"/>`;
    g += `<text x="${m.l - 6}" y="${(+y + 3.5).toFixed(1)}" text-anchor="end">${Math.round(v * 100)}%</text>`;
    g += `<text x="${x}" y="${H - 10}" text-anchor="middle">${Math.round(v * 100)}%</text>`;
  });
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(1).toFixed(1)}" y2="${Y(1).toFixed(1)}" stroke="var(--muted)" stroke-dasharray="4 3"/>`;
  const poly = buckets.map(b => `${X(b.predicted).toFixed(1)},${Y(b.happened).toFixed(1)}`).join(' ');
  if (buckets.length > 1) g += `<polyline fill="none" stroke="var(--blue)" stroke-width="1.8" points="${poly}"/>`;
  buckets.forEach(b => {
    const rad = Math.max(4, Math.min(10, 3.5 + Math.sqrt(b.n || 1)));
    const gap = (b.happened - b.predicted) * 100;
    const col = b.happened >= b.predicted ? 'var(--good)' : 'var(--warn)';
    const tipTxt = `${b.bucket} (n=${b.n}): predicted ${pct(b.predicted, 1)} vs actual ${pct(b.happened, 1)} (${gap >= 0 ? '+' : ''}${gap.toFixed(1)}pp)`;
    g += `<circle cx="${X(b.predicted).toFixed(1)}" cy="${Y(b.happened).toFixed(1)}" r="${rad.toFixed(1)}" fill="${col}" fill-opacity=".88" stroke="var(--surface)" stroke-width="1.5" data-tip="${esc(tipTxt)}"/>`;
  });
  g += `<text x="${(W + m.l - m.r) / 2}" y="${H - 1}" text-anchor="middle" style="font-size:9px">Predicted P(target first, no lean)</text>`;
  const meanLine = `<p class="muted" style="font-size:11px;margin:6px 0 0">Decided: <b>${c.decided || 0}</b> · Mean R <b class="${sgn(c.mean_r)}">${fmtSignedR(c.mean_r)}</b> vs no-edge E[R] <b>${fmtSignedR(c.mean_expected_r_no_edge)}</b></p>`;
  return `<svg class="lv-svg pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Predicted vs actual plan calibration chart">${g}</svg>${meanLine}`;
}
function planScatterSvg(plans) {
  const pts = (plans || []).filter(p => ['target', 'stop', 'time'].includes(p.status) && ok(p.mae_r) && ok(p.mfe_r));
  if (!pts.length) {
    return '<p class="muted" style="font-size:12px;margin:4px 0">MAE-vs-MFE scatter starts as soon as your first logged plan resolves from 15m candles.</p>';
  }
  const maxMae = Math.max(1.2, ...pts.map(p => Math.abs(p.mae_r))) * 1.08;
  const maxMfe = Math.max(2.0, ...pts.map(p => Math.max(0, p.mfe_r))) * 1.1;
  const W = 360, H = 205, m = { l: 42, r: 16, t: 12, b: 28 };
  const X = v => m.l + (Math.max(0, v) / maxMae) * (W - m.l - m.r);
  const Y = v => H - m.b - (Math.max(0, v) / maxMfe) * (H - m.t - m.b);
  let g = '';
  for (let i = 0; i <= 3; i++) {
    const yv = maxMfe * i / 3, xv = maxMae * i / 3;
    g += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(yv).toFixed(1)}" y2="${Y(yv).toFixed(1)}" stroke="var(--line)" stroke-opacity=".4"/>`;
    g += `<text x="${m.l - 6}" y="${(Y(yv) + 3.5).toFixed(1)}" text-anchor="end">+${num(yv, 1)}R</text>`;
    g += `<text x="${X(xv).toFixed(1)}" y="${H - 10}" text-anchor="middle">-${num(xv, 1)}R</text>`;
  }
  if (maxMae >= 1.0) {
    const sx = X(1.0).toFixed(1);
    g += `<line x1="${sx}" x2="${sx}" y1="${m.t}" y2="${H - m.b}" stroke="var(--bad)" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
    g += `<text x="${(+sx + 3).toFixed(1)}" y="${m.t + 10}" style="fill:var(--bad);font-size:9px">1R stop</text>`;
  }
  const diagEnd = Math.min(maxMae, maxMfe);
  g += `<line x1="${X(0).toFixed(1)}" y1="${Y(0).toFixed(1)}" x2="${X(diagEnd).toFixed(1)}" y2="${Y(diagEnd).toFixed(1)}" stroke="var(--muted)" stroke-opacity=".5" stroke-dasharray="4 3"/>`;
  pts.forEach(p => {
    const ax = Math.abs(p.mae_r), ay = Math.max(0, p.mfe_r);
    const col = ok(p.r_multiple) && p.r_multiple > 0 ? 'var(--good)' : (ok(p.r_multiple) && p.r_multiple < 0 ? 'var(--bad)' : 'var(--amber)');
    const effTxt = ok(p.edge_efficiency) ? ` · Eff ${pct(p.edge_efficiency, 0)}` : '';
    const tagTxt = p.setup_tag ? ` · ${p.setup_tag}` : '';
    const noteTxt = p.thesis_note ? ` · ${p.thesis_note}` : '';
    const hdr = '#' + p.id + ' ' + String(p.coin || '') + ' ' + String(p.side || '') + ' (' + String(p.status || '') + ')';
    const tipTxt = `${hdr}: R ${fmtSignedR(p.r_multiple)} · MAE ${fmtSignedR(p.mae_r)} · MFE ${fmtSignedR(p.mfe_r)}${effTxt}${tagTxt}${noteTxt}`;
    g += `<circle cx="${X(ax).toFixed(1)}" cy="${Y(ay).toFixed(1)}" r="4.5" fill="${col}" fill-opacity=".85" stroke="var(--surface)" stroke-width="1.3" data-tip="${esc(tipTxt)}"/>`;
  });
  g += `<text x="${(W + m.l - m.r) / 2}" y="${H - 1}" text-anchor="middle" style="font-size:9px">|MAE| adverse excursion (R) vs MFE favorable excursion (R)</text>`;
  return `<svg class="lv-svg pf-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="MAE vs MFE scatter plot">${g}</svg>
    <p class="muted" style="font-size:11px;margin:6px 0 0"><span class="good">●</span> profit &nbsp; <span class="bad">●</span> loss &nbsp; <span class="amber">●</span> flat · dashed diagonal = 1:1 MFE/|MAE|</p>`;
}
function planJournalSection() {
  const st = S.plans || {}, d = st.data, filt = st.filter || 'all';
  const headActs = `<div class="lv-acts">
    <button type="button" class="btn" data-plansrefresh="1">${st.loading ? 'Refreshing…' : 'Refresh &amp; resolve'}</button>
    <button type="button" class="btn" data-tab="levels">Log plan in Levels →</button>
  </div>`;
  if (st.loading && !d) return `<div class="lv-head"><h2>Paper plan journal &amp; path forensics</h2>${headActs}</div><p class="muted" role="status">Loading &amp; resolving paper plans…</p>`;
  if (st.error) return `<div class="lv-head"><h2>Paper plan journal &amp; path forensics</h2>${headActs}</div><div class="notice bad">${esc(st.error)}</div>`;
  if (!d) return `<div class="lv-head"><h2>Paper plan journal &amp; path forensics</h2>${headActs}</div><p class="muted">Click Refresh &amp; resolve to load your logged paper plans.</p>`;
  const plans = Array.isArray(d.plans) ? d.plans : [];
  const cal = d.calibration || {};
  const f = d.forensics || {};
  const statusPill = s => {
    const cls = s === 'target' ? 'good' : (s === 'stop' ? 'bad' : (s === 'time' ? 'warn' : 'info'));
    return `<span class="pill ${cls}">${esc(s || 'open')}</span>`;
  };
  const filtered = plans.filter(p => {
    if (filt === 'open') return p.status === 'open';
    if (filt === 'resolved') return ['target', 'stop', 'time'].includes(p.status);
    if (filt === 'unfilled') return p.status === 'unfilled';
    return true;
  });
  const fBtn = (k, lbl, n) => `<button type="button" class="btn${filt === k ? ' active' : ''}" data-plansfilter="${k}">${lbl} (${n})</button>`;
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Plans Logged</span><b>${f.total ?? plans.length}</b><small>${f.open ?? 0} open · ${f.resolved ?? 0} resolved · ${f.unfilled ?? 0} unfilled</small></div>
    <div class="pf-kpi"><span>Mean Realized R</span><b class="${sgn(f.mean_r)}">${fmtSignedR(f.mean_r)}</b><small>${f.targets ?? 0} target · ${f.stops ?? 0} stop · ${f.time_exits ?? 0} time</small></div>
    <div class="pf-kpi"><span>Median MFE / MAE</span><b><span class="good">${fmtSignedR(f.median_mfe_r)}</span> / <span class="bad">${fmtSignedR(f.median_mae_r)}</span></b><small>path n=${f.n_with_path ?? 0}</small></div>
    <div class="pf-kpi"><span>Median Edge Eff</span><b class="${sgn(f.median_edge_efficiency)}">${pct(f.median_edge_efficiency, 0)}</b><small>realized R / MFE</small></div>
    <div class="pf-kpi"><span>Win MAE / Loss MFE</span><b>${fmtSignedR(f.winners_median_mae_r)} / ${fmtSignedR(f.losers_median_mfe_r)}</b><small>stop heat vs giveback</small></div>
    <div class="pf-kpi"><span>Median Fill / Hold</span><b>${fmtDurMin(f.median_time_to_fill_min)} / ${fmtDurMin(f.median_hold_min)}</b><small>15m candle resolution</small></div>
  </div>`;
  const tagChips = Array.isArray(f.by_setup_tag) && f.by_setup_tag.length
    ? `<div class="pf-greek-bar"><span class="muted" style="font-size:11px;align-self:center">By setup tag:</span>${f.by_setup_tag.map(g => `<span class="pf-tag setup">${esc(g.setup_tag)} · n=${g.total}${ok(g.mean_r) ? ' · ' + fmtSignedR(g.mean_r) : ''}</span>`).join('')}</div>`
    : '';
  const tbl = !filtered.length
    ? '<p class="muted">No plans match this filter yet. Check odds on a level in Tab 8 Levels and click <b>Log paper plan</b>.</p>'
    : `<div class="scroll"><table><thead><tr><th># / Logged</th><th>Coin</th><th>Entry / Stop / Target</th><th class="n">No-Edge P(T)</th><th>Status</th><th class="n">R</th><th class="n">MAE / MFE</th><th class="n">Eff</th><th class="n">Fill / Hold</th><th>Thesis &amp; Context</th></tr></thead><tbody>${filtered.map(p => {
        const pPred = ok(p.p_target_no_lean) ? pct(p.p_target_no_lean, 0) : pct(p.p_target_geometry, 0);
        const mm = (ok(p.mae_r) || ok(p.mfe_r))
          ? `<span class="bad">${fmtSignedR(p.mae_r)}</span> / <span class="good">${fmtSignedR(p.mfe_r)}</span>`
          : '<span class="muted">n/a</span>';
        const dur = (ok(p.time_to_fill_min) || ok(p.hold_min))
          ? `${fmtDurMin(p.time_to_fill_min)} / ${fmtDurMin(p.hold_min)}`
          : '<span class="muted">n/a</span>';
        const ctxParts = [];
        if (p.setup_tag) ctxParts.push(`<span class="pf-tag setup">${esc(p.setup_tag)}</span>`);
        if (p.chart_read_stance) ctxParts.push(`<span class="pf-tag stance">${p.chart_read_interval ? esc(p.chart_read_interval.toUpperCase()) + ' · ' : ''}${esc(p.chart_read_stance)}</span>`);
        if (p.thesis_note) ctxParts.push(`<span class="pf-note">${esc(p.thesis_note)}</span>`);
        return `<tr class="row"><td>#${p.id}<br/><span class="muted" style="font-size:10.5px">${when(p.logged_ms)}</span></td>
          <td>${coinBtn(p.coin)} <span class="${p.side === 'long' ? 'good' : 'bad'}">${esc(p.side)}</span></td>
          <td class="mono">${px(p.entry)}<br/><span class="muted" style="font-size:10.5px">S ${px(p.stop)} · T ${px(p.target)}</span></td>
          <td class="n">${pPred}</td>
          <td>${statusPill(p.status)}</td>
          <td class="n ${sgn(p.r_multiple)}"><b>${fmtSignedR(p.r_multiple)}</b></td>
          <td class="n">${mm}</td>
          <td class="n ${sgn(p.edge_efficiency)}">${pct(p.edge_efficiency, 0)}</td>
          <td class="n muted">${dur}</td>
          <td>${ctxParts.length ? ctxParts.join(' ') : '<span class="muted">—</span>'}</td></tr>`;
      }).join('')}</tbody></table></div>`;
  return `<div class="lv-head" style="margin-bottom:8px"><h2>Paper plan journal &amp; path forensics${d.resolved_now ? ` <span class="pill good">+${d.resolved_now} resolved</span>` : ''}</h2>${headActs}</div>
    ${kpis}
    <div class="pf-charts">
      <div class="pf-chart-box"><h3><span>Calibration Reliability</span><span class="muted" style="font-size:11px">predicted vs actual</span></h3>${planCalSvg(cal)}</div>
      <div class="pf-chart-box"><h3><span>MAE vs MFE Path Scatter</span><span class="muted" style="font-size:11px">stop heat vs peak R</span></h3>${planScatterSvg(plans)}</div>
    </div>
    ${tagChips}
    <div class="lv-acts" style="margin-bottom:8px">${fBtn('all', 'All', plans.length)}${fBtn('open', 'Open', f.open ?? 0)}${fBtn('resolved', 'Resolved', f.resolved ?? 0)}${fBtn('unfilled', 'Unfilled', f.unfilled ?? 0)}</div>
    ${tbl}`;
}
function paintPlanJournal() {
  const el = $('book-plans-wrap');
  if (S.tab === 'book' && el) el.innerHTML = planJournalSection();
}
async function loadPlans(force) {
  const st = S.plans;
  if (!force && st.data && (Date.now() - st.at) < 30000) return;
  const seq = ++st.seq;
  st.loading = true; st.error = '';
  paintPlanJournal();
  try {
    const res = await api('plans');
    if (seq !== st.seq) return;
    st.data = res; st.at = Date.now(); st.loading = false; st.error = '';
  } catch (err) {
    if (seq !== st.seq) return;
    st.loading = false; st.error = err.message;
  }
  paintPlanJournal();
  if (S.tab === 'levels' && S.levels.result) {
    const act = document.activeElement;
    if (!act || !['INPUT', 'SELECT', 'TEXTAREA'].includes(act.tagName)) paintPlan();
  }
}
function cryptoExecCoachSection() {
  const ec = (S.execCoach && S.execCoach.data) || null;
  if (!ec) return '<div class="lv-head"><h2>Execution Edge Coach · Maker ALO vs Missed-Fill Audit</h2></div><p class="muted">Loading crypto maker fill audit…</p>';
  const st = String(ec.status || 'COLLECTING');
  const sev = st === 'HIGH_MISS_RATE' ? 'sev-danger' : st === 'TAKER_HEAVY' ? 'sev-warn' : st === 'HEALTHY' ? 'sev-optimal' : 'sev-info';
  const mfr = ok(ec.maker_fill_rate) ? pct(ec.maker_fill_rate, 0) : na;
  const msh = ok(ec.maker_share) ? pct(ec.maker_share, 0) : na;
  const pfr = ok(ec.plan_fill_rate) ? pct(ec.plan_fill_rate, 0) : na;
  const ttf = ok(ec.plan_median_ttf_min) ? num(ec.plan_median_ttf_min, 0) + 'm' : na;
  return `<div class="lv-head"><h2>Execution Edge Coach · Maker ALO vs Missed-Fill Audit</h2><span class="tier ${st === 'HEALTHY' ? 'LEAD' : st === 'COLLECTING' ? 'NONE' : 'SPECULATIVE'}">${esc(st.replace(/_/g, ' '))}</span></div>
    <div class="ec-banner ${sev}">
      <div class="ec-banner-head"><span>${esc(ec.coaching_note || '')}</span></div>
    </div>
    <div class="pf-kpis">
      <div class="pf-kpi"><span>Maker ALO Fill Rate</span><b class="${ok(ec.maker_fill_rate) && ec.maker_fill_rate < 0.45 ? 'bad' : 'good'}">${mfr}</b><small>${ec.maker_orders_filled || 0} filled · ${ec.maker_orders_missed || 0} missed · ${ec.maker_orders_resting || 0} resting</small></div>
      <div class="pf-kpi"><span>Maker Share of Desk</span><b>${msh}</b><small>${ec.desk_positions_maker || 0} maker · ${ec.desk_positions_taker || 0} taker</small></div>
      <div class="pf-kpi"><span>Est. Entry Fees Saved</span><b class="good">${usd(ec.estimated_fee_saved_usd || 0, 2)}</b><small>vs crossing taker spread</small></div>
      <div class="pf-kpi"><span>Plan Journal Fill Rate</span><b>${pfr}</b><small>${ec.plan_unfilled_count || 0} unfilled / ${ec.plan_total_resolved || 0} resolved · med TTF ${ttf}</small></div>
    </div>`;
}
function paintCryptoExecCoach() {
  const el = $('book-exec-coach-wrap');
  if (el) el.innerHTML = cryptoExecCoachSection();
}
async function loadCryptoExecCoach(force) {
  const st = S.execCoach;
  if (!force && st.data && (Date.now() - st.at) < 30000) return;
  st.loading = true;
  try {
    st.data = await api('execution-coach');
    st.at = Date.now();
    st.error = '';
  } catch (err) {
    st.error = err.message;
  } finally {
    st.loading = false;
    paintCryptoExecCoach();
  }
}
function renderBook(s) {
  const p = s.paper, u = p.summary, w = s.wallet, tags = S.data.close_tags;
  $('tab-book').innerHTML = `<div class="grid">
  <div class="c8 box"><h2>Paper positions</h2>${p.open.map(x=>positionBlock(x,false)).join('') || '<p class="muted">No open paper positions.</p>'}</div>
  <div class="c4 box"><h2>Paper results</h2><dl><dt>Equity</dt><dd>${usd(s.book.equity_usd,2)}</dd><dt>Closed trades</dt><dd>${u.closed_trades}</dd><dt>Realized</dt><dd class="${sgn(u.realized_pnl_usd)}">${susd(u.realized_pnl_usd,2)}</dd><dt>Win rate</dt><dd>${pct(u.win_rate,0)}</dd><dt>Average result</dt><dd>${ok(u.avg_r)?num(u.avg_r)+'R':na}</dd><dt>Profit factor</dt><dd>${num(u.profit_factor)}</dd><dt>Worst drawdown</dt><dd>${pct(u.max_drawdown_frac)}</dd><dt>Resting orders filled</dt><dd>${ok(u.fill_rate)?pct(u.fill_rate,0)+' of '+u.orders_placed:na}</dd><dt>Fees</dt><dd>${usd(u.fees_usd,2)}</dd><dt>Funding</dt><dd>${susd(u.funding_usd,2)}</dd></dl><p style="margin-top:12px"><a class="btn" href="/crypto/api/paper/export">Download tax CSV</a></p></div>
  <div class="c12 box" id="book-exec-coach-wrap">${cryptoExecCoachSection()}</div>
  <div class="c12 box" id="book-plans-wrap">${planJournalSection()}</div>
  <div class="c12 box"><h2>Equity after each closed trade</h2><div id="ch-eq"></div></div>
  <div class="c12 box"><h2>Closed trades</h2>${!p.closed.length?'<p class="muted">Closed trades appear here. Tag each one with why it ended.</p>':`<div class="scroll"><table><thead><tr><th>Closed</th><th>Trade</th><th>Playbook</th><th class="n">Entry</th><th class="n">Exit</th><th>How it ended</th><th class="n">Funding</th><th class="n">Result</th><th class="n">R</th><th>Why</th></tr></thead><tbody>${p.closed.map(x=>`<tr class="row"><td>${when(x.closed_ms)}</td><td>${coinBtn(x.coin)} ${esc(x.side)}</td><td>${esc(x.playbook)}</td><td class="n">${px(x.entry_px)}</td><td class="n">${px(x.exit_px)}</td><td class="${x.exit_reason==='liquidation'?'liq':''}">${words(x.exit_reason)}</td><td class="n">${susd(x.funding_usd,2)}</td><td class="n ${sgn(x.realized_pnl_usd)}">${susd(x.realized_pnl_usd,2)}</td><td class="n">${num(x.r_multiple)}</td><td><select data-tag="${x.id}" aria-label="Why trade ${x.id} ended"><option value="">Choose…</option>${tags.map(t=>`<option value="${esc(t)}" ${t===x.close_tag?'selected':''}>${words(t)}</option>`).join('')}</select></td></tr>`).join('')}</tbody></table></div>`}</div>
  <div class="c12 box"><h2>Live Hyperliquid account</h2>${w.status==='LIVE'?`<div class="two"><dl><dt>Account value</dt><dd>${usd(w.account_value_usd,2)}</dd><dt>Withdrawable</dt><dd>${usd(w.withdrawable_usd,2)}</dd><dt>Leverage</dt><dd>${num(w.account_leverage)}x</dd></dl><dl><dt>Cross margin used</dt><dd class="${w.cross_margin_ratio>0.5?'liq':''}">${pct(w.cross_margin_ratio,0)} (100% liquidates)</dd><dt>Risk to stops</dt><dd>${usd(w.open_risk_usd,2)}</dd><dt>Without a stop</dt><dd class="${w.unprotected_notional_usd>0?'warn':''}">${usd(w.unprotected_notional_usd,2)}</dd></dl></div>${w.positions.map(x=>positionBlock(x,true)).join('')||'<p class="muted">No open positions.</p>'}`:`<p class="${w.status==='ERROR'?'liq':'muted'}">${esc(w.note)}</p>`}
  <p class="muted">Read only. This desk cannot place, change or cancel an order.</p></div></div>`;
  if (S.tab==='book') { loadCryptoExecCoach(false); chart('ch-eq', {h:180, series:[{name:'Equity', color:'var(--long)', pts:[[0,s.profile.bankroll_usd],...u.equity_curve.map((q,i)=>[i+1,q.equity_usd])].filter((_,i,a)=>a.length>1)}], yf:v=>usd(v), xf:v=>'trade '+Math.round(v), label:'Paper equity', tip:q=>`after trade ${q[0]}: ${usd(q[1],2)}`, empty:'The curve starts with your first closed trade.'}); }
}
const FIELDS = [['bankroll_usd','Bankroll, dollars'],['risk_per_trade_pct','Risk per trade, %'],['max_portfolio_heat_pct','Heat budget, %'],['daily_loss_limit_pct','Daily loss limit, %'],['target_annual_vol','Target volatility (0.40 = 40%)'],['max_leverage_cap','Leverage cap, x'],['liq_safety_buffer','Liquidation buffer, stops'],['hl_fee_tier','Hyperliquid fee tier, 0 to 6'],['hl_staking_discount_pct','HYPE staking discount, %'],['min_24h_volume_usd','Minimum daily volume, dollars'],['min_oi_usd','Minimum open interest, dollars']];
function renderLab(s) {
  const sh = s.shadow;
  $('tab-lab').innerHTML = `<div class="grid">
  <div class="c12 box"><h2>Walk-forward results</h2><p class="muted">Rules fixed in advance and registered before the data was read. Each bar is one untouched 20-day block, net of fees, stop slippage and hourly funding.</p>
  ${s.scoreboard.map((r,i)=>`<div class="pos"><div class="top"><span class="name">${esc(r.label)}</span>${r.tested?tier(r.status):tier('')}${r.tested?`<span>${r.passing} of ${r.windows} blocks positive</span><span>Sharpe ${num(r.sharpe)}</span><span>t ${num(r.tstat)}</span><span>${num(r.maker_bps,0)} bps resting</span><span>${num(r.taker_bps,0)} bps crossing</span><span>${num(r.stress2x_bps,0)} bps at double cost</span><span>drawdown ${num(r.max_drawdown_pct,0)}%</span><span>${r.trades} trades</span>`:'<span class="muted">not tested</span>'}</div>${r.tested?`<p class="muted">${esc(r.notes)}</p><div id="ch-b${i}"></div>`:''}</div>`).join('')}</div>
  <div class="c6 box"><h2>Forward sample</h2><p>Every signal is logged by rule, with no choice about which ones count. Results stay unread until ${esc(sh.read_date)}.</p><div class="scroll"><table><thead><tr><th>Playbook</th><th class="n">Logged</th><th class="n">Open</th><th class="n">Closed</th><th class="n">Never filled</th></tr></thead><tbody>${s.scoreboard.map(r=>{const q=(sh.by_playbook||{})[r.playbook_id]||{};return `<tr><td>${esc(r.label)}</td><td class="n">${q.total||0}</td><td class="n">${q.open||0}</td><td class="n">${q.closed||0}</td><td class="n">${q.unfilled||0}</td></tr>`;}).join('')}</tbody></table></div></div>
  <div class="c6 box"><h2>Settings</h2><form id="f-prof"><div class="two">${FIELDS.map(([k,l])=>`<label class="f">${l}<input name="${k}" type="number" step="any" value="${esc(s.profile[k])}"/></label>`).join('')}
  <label class="f">Order type<select name="default_order_mode"><option value="maker_alo" ${s.profile.default_order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${s.profile.default_order_mode==='taker'?'selected':''}>Crossing the spread</option></select></label></div>
  <label class="f" style="margin-top:10px">Hyperliquid address, public 0x only<input name="hl_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.hl_wallet_address||'')}"/></label>
  <label class="f" style="margin-top:10px">Solana address, public only<input name="solana_wallet_address" autocomplete="off" spellcheck="false" value="${esc(s.profile.solana_wallet_address||'')}"/></label>
  <p class="muted" style="margin-top:10px">Never enter a private key or seed phrase. The desk refuses them.</p><button class="btn go">Save settings</button> <span id="prof-msg" class="muted" role="status"></span></form></div></div>`;
  if (S.tab==='lab') s.scoreboard.forEach((r,i) => r.tested && chart('ch-b'+i, {kind:'bar', h:130, zero:true, series:[{name:r.label, pts:(r.blocks||[]).map((q,j)=>[j,q[1]])}], yf:v=>num(v,1)+'%', label:r.label+' net return by test block', tip:(q,j)=>`${new Date(r.blocks[j][0]).toISOString().slice(0,10)}: ${num(q[1],2)}%`}));
}
/* ── Trade Lab: multi-model directional & leverage simulator ─────────── */
let simTimer = null;
function renderDistRail(id, plan, dist, viewTilted, ob) {
  const el = $(id); if (!el || !plan || !ok(plan.entry_px)) return;
  const W = Math.max(320, el.clientWidth || 860), H = 148, yAxis = 98, yTop = 14, long = plan.side !== 'short';
  const r = plan.rail || {};
  const stopD = ok(r.stop) ? Math.abs(r.entry - r.stop) : r.entry * 0.05;
  const cap = long ? r.entry - 5 * stopD : r.entry + 5 * stopD;
  const far = ok(r.liq) && (long ? r.liq < cap : r.liq > cap);
  const liq = !ok(r.liq) ? null : far ? cap : r.liq;
  const dpts = (dist && Array.isArray(dist.points)) ? dist.points : [];
  const xs = [r.entry, r.stop, r.target, r.mark, liq, ...dpts.map(p => p.px)].filter(ok);
  if (liq === null) xs.push(cap);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  const pad = (hi - lo) * 0.04 || r.entry * 0.01; lo -= pad; hi += pad;
  const X = v => Math.max(0, Math.min(W, (v - lo) / (hi - lo) * W));
  const Yd = h => yAxis - 10 - Math.max(0, Math.min(1, h)) * (yAxis - 10 - yTop);

  let g = '';
  // Shaded zones behind the density curve
  if (liq !== null) {
    const lx0 = long ? 0 : X(liq), lx1 = long ? X(liq) : W;
    g += `<rect x="${lx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, lx1 - lx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--crimson-fill)" fill-opacity=".28"/>`;
  }
  if (ok(r.stop)) {
    g += `<rect x="${Math.min(X(r.stop), X(r.entry)).toFixed(1)}" y="${yTop}" width="${Math.abs(X(r.stop) - X(r.entry)).toFixed(1)}" height="${yAxis - yTop}" fill="var(--risk)" fill-opacity=".55"/>`;
  }
  if (ok(r.target)) {
    const tx0 = long ? X(r.target) : 0, tx1 = long ? W : X(r.target);
    g += `<rect x="${tx0.toFixed(1)}" y="${yTop}" width="${Math.max(0, tx1 - tx0).toFixed(1)}" height="${yAxis - yTop}" fill="var(--good)" fill-opacity=".10"/>`;
  }
  // L2 resting order book depth bars (execution overlay only — never alters model density)
  const obPts = (ob && ob.available && Array.isArray(ob.depth_profile))
    ? ob.depth_profile.filter(lv => ok(lv.px) && ok(lv.usd) && lv.px >= lo && lv.px <= hi)
    : [];
  if (obPts.length) {
    const maxUsd = Math.max(...obPts.map(lv => lv.usd), 1);
    const maxBarH = (yAxis - 10 - yTop) * 0.52;
    const barW = Math.max(2.5, Math.min(8, W / Math.max(obPts.length * 1.6, 30)));
    obPts.forEach(lv => {
      const h = Math.max(2, (lv.usd / maxUsd) * maxBarH);
      const bx = X(lv.px) - barW / 2;
      const by = (yAxis - 10) - h;
      const isSpoof = !!lv.spoof_risk || lv.classification === 'concentrated_spoofable';
      const isStruct = lv.classification === 'structural_shelf';
      const fill = isSpoof ? 'var(--crimson)' : isStruct ? (lv.side === 'bid' ? 'var(--good)' : 'var(--amber)') : 'var(--muted)';
      const op = isSpoof ? '.50' : isStruct ? '.36' : '.20';
      const stroke = isSpoof ? ' stroke="var(--crimson)" stroke-width="1" stroke-dasharray="2 2"' : '';
      g += `<rect x="${bx.toFixed(1)}" y="${by.toFixed(1)}" width="${barW.toFixed(1)}" height="${h.toFixed(1)}" fill="${fill}" fill-opacity="${op}"${stroke}/>`;
    });
  }
  // Density polygons
  if (dpts.length > 2) {
    const baseY = (yAxis - 10).toFixed(1);
    const mLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.market).toFixed(1)).join(' ');
    const mArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${mLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
    g += `<polygon points="${mArea}" fill="var(--short)" fill-opacity=".18"/><polyline fill="none" stroke="var(--short)" stroke-width="1.6" points="${mLine}"/>`;
    if (viewTilted) {
      const vLine = dpts.map(p => X(p.px).toFixed(1) + ',' + Yd(p.view).toFixed(1)).join(' ');
      const vArea = `${X(dpts[0].px).toFixed(1)},${baseY} ${vLine} ${X(dpts[dpts.length - 1].px).toFixed(1)},${baseY}`;
      g += `<polygon points="${vArea}" fill="var(--amber)" fill-opacity=".16"/><polyline fill="none" stroke="var(--amber)" stroke-width="2" points="${vLine}"/>`;
    }
  }
  // To-scale liquidation rail at bottom
  const band = (a, b, fill) => `<rect x="${Math.min(X(a), X(b)).toFixed(1)}" y="${yAxis - 5}" width="${Math.abs(X(a) - X(b)).toFixed(1)}" height="10" fill="${fill}"/>`;
  const tick = (v, c, w = 2) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yAxis - 9}" y2="${yAxis + 9}" stroke="${c}" stroke-width="${w}"/>`;
  const vline = (v, c) => `<line x1="${X(v).toFixed(1)}" x2="${X(v).toFixed(1)}" y1="${yTop}" y2="${yAxis - 10}" stroke="${c}" stroke-opacity=".55" stroke-dasharray="3 3"/>`;
  g += `<line x1="0" x2="${W}" y1="${yAxis}" y2="${yAxis}" stroke="var(--line)"/>`;
  if (liq !== null) g += vline(liq, 'var(--crimson)') + band(long ? lo : liq, long ? liq : hi, 'var(--crimson-fill)') + tick(liq, 'var(--crimson)');
  if (ok(r.stop)) g += vline(r.stop, 'var(--strong)') + band(r.stop, r.entry, 'var(--risk)') + tick(r.stop, 'var(--strong)');
  if (ok(r.target)) g += vline(r.target, 'var(--good)') + tick(r.target, 'var(--good)');
  g += vline(r.entry, 'var(--amber)') + tick(r.entry, 'var(--amber)');
  if (ok(r.mark)) g += `<circle cx="${X(r.mark).toFixed(1)}" cy="${yAxis}" r="4.5" fill="var(--strong)" stroke="var(--surface)" stroke-width="2"/>`;

  const placed = [];
  const lab = (v, text, row, c) => {
    const x = X(v), a = x < 64 ? 'start' : x > W - 64 ? 'end' : 'middle';
    let y = row === 0 ? yAxis + 22 : yAxis + 37;
    if (placed.some(p => p.row === row && Math.abs(p.x - x) < 92)) y = row === 0 ? yAxis + 37 : yAxis + 22;
    placed.push({x, row});
    return `<text x="${x.toFixed(1)}" y="${y}" text-anchor="${a}" style="fill:${c || 'var(--muted)'}">${text}</text>`;
  };
  if (liq !== null) g += lab(liq, (far && long ? '◂ ' : '') + 'liq ' + px(r.liq) + (far && !long ? ' ▸' : ''), 0, 'var(--crimson)');
  if (ok(r.stop)) g += lab(r.stop, 'stop ' + px(r.stop), 1, 'var(--ink)');
  g += lab(r.entry, 'entry ' + px(r.entry), 0, 'var(--amber)');
  if (ok(r.target)) g += lab(r.target, 'target ' + px(r.target), 1, 'var(--good)');
  g += `<line class="xh" y1="${yTop}" y2="${yAxis + 9}" stroke="var(--strong)" stroke-dasharray="2 3" visibility="hidden"/>`;

  const srcLbl = dist && dist.source === 'deribit_svi' ? 'Deribit SVI options density' : 'Student-t fat-tail density';
  const obLeg = obPts.length ? '<span><i style="background:var(--good)"></i>L2 structural bids</span><span><i style="background:var(--crimson)"></i>L2 concentrated/spoofable (n≤3)</span>' : '';
  const leg = `<div class="legend"><span><i style="background:var(--short)"></i>${esc(srcLbl)}</span>${viewTilted ? '<span><i style="background:var(--amber)"></i>Your tilted view</span>' : ''}${obLeg}<span><i style="background:var(--crimson)"></i>Liquidation</span><span><i style="background:var(--good)"></i>Target</span></div>`;
  el.innerHTML = `${leg}<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="Price distribution, L2 depth overlay and liquidation rail">${g}</svg>`;
  const svg = el.querySelector('svg'), xh = svg.querySelector('.xh');
  svg.onmousemove = e => {
    const b = svg.getBoundingClientRect(), mx = Math.max(0, Math.min(W, (e.clientX - b.left) * W / b.width));
    const pAt = lo + (mx / W) * (hi - lo), move = (pAt - plan.entry_px) / plan.entry_px;
    const sign = long ? 1 : -1;
    let pnl = plan.notional_usd * sign * move;
    let zone = '';
    if (ok(plan.liq_px) && ((long && pAt <= plan.liq_px) || (!long && pAt >= plan.liq_px))) { pnl = -plan.margin_usd; zone = ' (past liquidation)'; }
    else if ((long && pAt <= plan.stop_px) || (!long && pAt >= plan.stop_px)) zone = ' (past stop)';
    else if (ok(plan.target_px) && ((long && pAt >= plan.target_px) || (!long && pAt <= plan.target_px))) zone = ' (past target)';
    let obTxt = '';
    if (obPts.length) {
      let bestLv = null, bestDist = Infinity;
      for (const lv of obPts) {
        const dFrac = Math.abs(lv.px - pAt) / Math.max(pAt, 1e-9);
        if (dFrac < bestDist) { bestDist = dFrac; bestLv = lv; }
      }
      if (bestLv && bestDist <= 0.008) {
        const nStr = ok(bestLv.n) ? ` · n=${bestLv.n}` : '';
        obTxt = `<br/>L2 ${esc(bestLv.side)} @ ${px(bestLv.px)}: ${usd(bestLv.usd, 0)}${esc(nStr)} (${esc(words(bestLv.classification || ''))})`;
      }
    }
    xh.setAttribute('x1', mx.toFixed(1)); xh.setAttribute('x2', mx.toFixed(1)); xh.setAttribute('visibility', 'visible');
    tip(e, `<b>${px(pAt)}</b> (${spct(move, 2)})${esc(zone)}<br/>Gross PnL ${susd(pnl, 2)} (${num(pnl / Math.max(plan.risk_usd, 1), 2)}R)${obTxt}`);
  };
  svg.onmouseleave = () => { xh.setAttribute('visibility', 'hidden'); tip(); };
}

function renderKellySvg(id, kZero, kView, viewTilted) {
  const el = $(id); if (!el) return;
  const active = viewTilted && kView && kView.available ? kView : kZero;
  if (!active || !active.available || !active.curve || !active.curve.length) {
    el.innerHTML = '<p class="muted">Kelly curve unavailable.</p>'; return;
  }
  const series = [];
  if (kZero && kZero.available && kZero.curve.length) {
    series.push({name:'Zero drift', color:'var(--muted)', pts:kZero.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  if (viewTilted && kView && kView.available && kView.curve.length) {
    series.push({name:'Your view', color:'var(--good)', pts:kView.curve.map(q => [q.risk_pct, q.expected_log_growth_pct, q])});
  }
  chart(id, {
    h:195, zero:true, series,
    xf:v => num(v, 1) + '% risk', yf:v => (v >= 0 ? '+' : '') + num(v, 2) + '%',
    label:'Expected compound log growth per trade vs risk percent',
    tip:p => `Risk ${num(p[0], 2)}%: growth ${p[1] >= 0 ? '+' : ''}${num(p[1], 3)}%/trade<br/>P(20% drawdown in 25 trades): ${pct(p[2].p_dd_20_in_25, 0)}`
  });
}

function heatmapHtml(frontier, stopFrac, holdH) {
  if (!frontier || !frontier.rows || !frontier.rows.length) return '<p class="muted">Frontier unavailable.</p>';
  const bg = p => p < 0.35 ? 'color-mix(in srgb,var(--crimson-fill) 55%,var(--bg))'
    : p < 0.65 ? 'color-mix(in srgb,var(--amber) 24%,var(--bg))'
    : 'color-mix(in srgb,var(--good) 24%,var(--bg))';
  return `<div class="scroll"><table class="hm"><thead><tr><th>Hold \\ Stop</th>${frontier.stop_labels.map(l => `<th>${esc(l)}</th>`).join('')}</tr></thead><tbody>
  ${frontier.rows.map(r => `<tr><th>${hrs(r.hold_hours)}</th>${r.cells.map(c => {
    const act = Math.abs(c.stop_dist_frac - stopFrac) < 0.008 && Math.abs(r.hold_hours - holdH) < 1;
    const tipTxt = `${c.stop_label} (${pct(c.stop_dist_frac, 1)}) over ${hrs(r.hold_hours)}: ${pct(c.p_survive_stop, 0)} survive noise, max safe ${num(c.max_safe_leverage, 1)}x${c.liq_trap ? ' — LIQ TRAP at current leverage' : ''}. Click to apply.`;
    return `<td class="${c.liq_trap ? 'trap' : ''} ${act ? 'act' : ''}" style="background:${bg(c.p_survive_stop)}" data-hm="${(c.stop_dist_frac * 100).toFixed(2)}|${r.hold_hours}" data-tip="${esc(tipTxt)}"><b>${pct(c.p_survive_stop, 0)}</b><small>${c.liq_trap ? 'trap · ' : ''}safe ${num(c.max_safe_leverage, 1)}x</small></td>`;
  }).join('')}</tr>`).join('')}</tbody></table></div>`;
}

function mirrorCardHtml(sideData, label, active) {
  const pl = sideData.plan, rq = sideData.required_edge, mc = sideData.models.monte_carlo.zero_drift;
  const fTxt = rq.funding_is_tailwind ? `earns ${usd(Math.abs(rq.funding_cost_usd), 2)}` : `pays ${usd(rq.funding_cost_usd, 2)}`;
  return `<div class="box" style="${active ? 'border-color:var(--amber)' : ''}">
    <div class="pos" style="padding-top:0"><div class="top"><span class="name ${pl.side === 'long' ? 'lean-long' : 'lean-short'}">${esc(label)} (${esc(pl.side)})</span>
      <span>${usd(pl.notional_usd)} @ ${num(pl.leverage, 2)}x</span><span class="muted">safe max ${num(pl.max_safe_leverage, 2)}x</span>
      ${!active ? `<button class="btn" data-flip-side="${esc(pl.side)}">Switch to ${esc(pl.side)}</button>` : '<span class="tag">selected</span>'}</div>
    ${rail(pl.rail, true, 540)}</div>
    <dl style="margin-top:8px">
      <dt>Stop / Target</dt><dd>${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)}) / ${ok(pl.target_px) ? px(pl.target_px) : 'clock exit'}</dd>
      <dt>Liquidation</dt><dd class="liq">${ok(pl.liq_px) ? px(pl.liq_px) + ' (' + pct(pl.liq_dist_frac, 0) + ' away)' : 'none at entry'}${pl.liq_trap ? ' · TRAP' : ''}</dd>
      <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${fTxt} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
      <dt>Entry / stop slippage</dt><dd>${num(pl.entry_slip_bps, 1)} / ${num(pl.exit_slip_bps, 1)} bps (${esc(pl.slippage_source)})</dd>
      <dt>Zero-EV drift needed</dt><dd>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) + ' favorable' : na}</dd>
      <dt>MC zero-drift (Target / Stop / EV)</dt><dd>${pct(mc.p_target, 0)} / ${pct(mc.p_stop, 0)} / <span class="${sgn(mc.ev_usd)}">${susd(mc.ev_usd, 2)}</span></dd>
    </dl></div>`;
}

function modelsTableHtml(m, viewTilted) {
  const row = (name, sub, d, isOpt) => {
    if (!d || !d.available) return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td><td colspan="7" class="muted">${esc((d && d.reason) || 'Unavailable.')}</td></tr>`;
    if (isOpt) {
      return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
        <td class="n">${ok(d.p_touch_target) ? pct(d.p_touch_target, 0) + ' touch' : na}</td>
        <td class="n">${ok(d.p_touch_stop) ? pct(d.p_touch_stop, 0) + ' touch' : na}</td>
        <td class="n liq">${ok(d.p_touch_liq) ? pct(d.p_touch_liq, 0) + ' touch' : '0%'}</td>
        <td class="n muted">terminal</td>
        <td class="n">${pct(d.p_profit_terminal, 0)}</td>
        <td class="n muted" colspan="2">1σ move ${pct(m.deribit.one_sigma_frac, 1)} · 25Δ skew ${spct(m.deribit.skew_25d, 1)}</td></tr>`;
    }
    const q = d.quantiles_r || {};
    return `<tr class="row"><td><b>${esc(name)}</b><br/><span class="muted">${esc(sub)}</span></td>
      <td class="n good">${pct(d.p_target, 0)}</td><td class="n warn">${pct(d.p_stop, 0)}</td><td class="n liq">${pct(d.p_liq, 0)}</td>
      <td class="n muted">${pct(d.p_time_exit, 0)}</td><td class="n">${pct(d.p_profit, 0)}</td>
      <td class="n ${sgn(d.ev_usd)}">${susd(d.ev_usd, 2)}<br/><span class="muted">${num(d.ev_r, 2)}R</span></td>
      <td class="n muted">${ok(q.p05) ? num(q.p05, 2) + 'R' : na} / ${ok(q.cvar_05) ? num(q.cvar_05, 2) + 'R' : na}</td></tr>`;
  };
  const emp = m.empirical || {}, mc = m.monte_carlo || {}, der = m.deribit || {};
  const empAll = emp.all_history || {}, empVol = emp.vol_matched || {};
  let rows = row('Empirical history (all)', emp.available ? `${emp.bar_interval} bars · ${empAll.n_windows} windows` : 'historical OHLC', emp.available ? empAll : emp, false);
  if (empVol.available) rows += row('Empirical history (similar vol)', `${empVol.n_windows} windows in RV band`, empVol, false);
  rows += row('Fat-tail Student-t MC (zero drift)', `df ${num(mc.df_t, 1)} · vol ${pct(mc.sigma_base, 0)} (${mc.sigma_source})`, mc.zero_drift, false);
  if (viewTilted) rows += row('Fat-tail Student-t MC (your view)', `drift ${spct(mc.user_view.drift_horizon_pct, 1)} · vol ${pct(mc.sigma_view, 0)}`, mc.user_view, false);
  rows += row('Deribit SVI options (Market Q)', der.available ? `risk-neutral · ${der.interpolation_mode}` : 'options surface', der.available ? {...der.market_q, available:true} : der, true);
  if (der.available && viewTilted) rows += row('Deribit SVI options (your view)', 'view-tilted density', {...der.view_p, available:true}, true);
  return `<div class="scroll"><table><thead><tr><th>Model</th><th class="n">Target 1st</th><th class="n">Stop 1st</th><th class="n">Liquidated</th><th class="n">Time exit</th><th class="n">P(profit)</th><th class="n">Net EV</th><th class="n">p05 / CVaR 5%</th></tr></thead><tbody>${rows}</tbody></table></div><p class="muted">Checked on 2020 to 2026 weeks: the fat-tail model, which holds the last 20 days' volatility constant, understated big moves (its 95% range held 90% to 91% of weeks). For stop and liquidation odds that passed their check, use <button class="link" data-tab="odds">7 Odds</button>.</p>`;
}

function orderbookHtml(ob) {
  if (!ob || !ob.available) {
    return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls</h2><p class="muted">${esc((ob && ob.reason) || 'L2 order book unavailable (offline or not fetched).')}</p></div>`;
  }
  const clsBadge = w => {
    if (w.classification === 'structural_shelf') return '<span class="good">Structural shelf</span>';
    if (w.classification === 'concentrated_spoofable' || w.spoof_risk) return '<span class="liq">Concentrated / Spoofable</span>';
    if (w.classification === 'mixed_cluster') return '<span class="warn">Mixed cluster</span>';
    return '<span class="muted">n unknown</span>';
  };
  const persTxt = w => {
    if (!w.persistence_total || w.persistence_status === 'no_history') return '<span class="muted">no history</span>';
    const cls = w.persistence_status === 'persistent' ? 'good' : 'warn';
    return `<span class="${cls}">${esc(words(w.persistence_status))} (${w.persistence_hits}/${w.persistence_total})</span>`;
  };
  const wallTbl = (title, rows) => `<div><h3 style="margin:6px 0;font-size:13px">${esc(title)}</h3>${rows && rows.length ? `<div class="scroll"><table><thead><tr><th class="n">Price</th><th class="n">Dist</th><th class="n">USD</th><th class="n">Orders n</th><th class="n">Avg/Order</th><th>Class</th><th>Persistence</th></tr></thead><tbody>${rows.map(w => `<tr class="row"><td class="n">${px(w.px)}</td><td class="n">${spct(w.dist_pct, 2)}</td><td class="n">${usd(w.usd, 0)}</td><td class="n">${ok(w.n) ? w.n : na}</td><td class="n">${ok(w.avg_order_usd) ? usd(w.avg_order_usd, 0) : na}</td><td>${clsBadge(w)}</td><td>${persTxt(w)}</td></tr>`).join('')}</tbody></table></div>` : '<p class="muted">No dominant walls detected.</p>'}</div>`;
  const haz = ob.hazards || [];
  const hazHtml = haz.length
    ? `<div class="notice bad" style="margin:8px 0">${haz.map(h => `<div><b class="${h.severity === 'high' ? 'liq' : 'warn'}">[${esc(words(h.code))}]</b> <b>${esc(h.title)}:</b> ${esc(h.detail)}</div>`).join('')}</div>`
    : '<p class="good" style="margin:6px 0">No stop-sweep, target-wall stall, spoof-reliance, or stop air-pocket hazards detected on current levels.</p>';
  const alo = ob.maker_alo_suggestion;
  const aloHtml = alo ? `<div class="notice" style="margin:6px 0"><b>Maker ALO suggestion:</b> ${esc(alo.note || '')}</div>` : '';
  const bands = ob.bands || [];
  const bandTbl = bands.length ? `<div class="scroll"><table><thead><tr><th>Band</th><th class="n">Bid USD</th><th class="n">Ask USD</th><th class="n">Imbalance</th><th class="n">Bid n / Ask n</th><th>Coverage</th></tr></thead><tbody>${bands.map(b => `<tr class="row"><td><b>${esc(b.label)}</b> <span class="muted">(${esc(b.source || '')})</span></td><td class="n">${usd(b.bid_usd, 0)}</td><td class="n">${usd(b.ask_usd, 0)}</td><td class="n ${sgn(b.imbalance)}">${ok(b.imbalance) ? spct(b.imbalance, 1) : na}</td><td class="n">${ok(b.bid_orders_n) ? b.bid_orders_n : na} / ${ok(b.ask_orders_n) ? b.ask_orders_n : na}</td><td class="${b.covered ? 'good' : 'muted'}">${b.covered ? 'full' : 'partial'}</td></tr>`).join('')}</tbody></table></div>` : '';
  const spTxt = ok(ob.spread_bps) ? `${num(ob.spread_bps, 2)} bps spread` : 'spread n/a';
  const nBadge = ob.has_order_counts ? 'order counts (n) live' : 'order counts unavailable';
  return `<div class="c12 box"><h2>L2 Order Book Depth, Order-Count (n) & Execution Walls <span class="muted" style="font-weight:400">(${esc(spTxt)} · ${esc(nBadge)} · ${esc(ob.wall_resolution || 'fine')} book)</span></h2>
    ${hazHtml}${aloHtml}${bandTbl}
    <div class="two" style="margin-top:8px">${wallTbl('Resting Bid Walls (support)', ob.bid_walls)}${wallTbl('Resting Ask Walls (resistance)', ob.ask_walls)}</div>
    <p class="muted" style="margin-top:8px">${esc(ob.honest_note || '')}</p></div>`;
}

function paintSimOutput() {
  const out = $('tl-out'); if (!out) return;
  if (S.sim.error) { out.innerHTML = `<div class="notice bad">${esc(S.sim.error)}</div>`; return; }
  const d = S.sim.result;
  if (!d) { out.innerHTML = `<p class="muted ${S.sim.loading ? 'scanning' : ''}">${S.sim.loading ? 'Running triple-barrier models, options density and BTC stress…' : 'Choose a coin and parameters above to simulate.'}</p>`; return; }

  const p = d.primary, pl = p.plan, rq = p.required_edge, m = p.models;
  const viewTilted = Math.abs(d.view.drift_pct) > 1e-6 || Math.abs(d.view.vol_mult - 1.0) > 1e-6;
  const cmp = d.compass, cnt = cmp.counts;
  const tagLbl = t => t === 'historical_test' ? 'old history test' : t === 'structural_cost' ? 'structural cost' : 'market context';

  const chkList = Array.isArray(d.call_checks) ? d.call_checks : [];
  const chkHtml = chkList.length ? `<div style="margin-top:10px">${chkList.map(c => `<div class="${c.severity === 'warning' ? 'warn' : 'muted'}" style="margin-top:4px">${c.severity === 'warning' ? '▲ ' : '● '}${esc(c.text)}</div>`).join('')}</div>` : '';

  const compassHtml = `<div class="c12 box"><h2>Directional evidence compass <span class="muted" style="font-weight:400">(${cnt.long} long · ${cnt.short} short · ${cnt.neutral} neutral${cnt.unavailable ? ' · ' + cnt.unavailable + ' n/a' : ''})</span></h2>
    <div class="compass">${cmp.pillars.map(x => `<div class="pillar ${esc(x.lean)}" data-tip="${esc(x.detail)}"><div class="ptop"><span>${esc(x.label)}</span><span class="${x.lean === 'long' ? 'lean-long' : x.lean === 'short' ? 'lean-short' : 'muted'}">${esc(x.lean)}</span></div>
      <div class="pval">${esc(x.value)}</div><span class="tag">${esc(tagLbl(x.evidence_tag))}</span></div>`).join('')}</div>${chkHtml}</div>`;

  const gatesTxt = (pl.gates || []).length ? `<p class="liq" style="margin-top:8px">Gates: ${pl.gates.map(g => esc(words(g))).join(' · ')}</p>` : '';
  const warnTxt = (pl.warnings || []).map(w => `<p class="warn">${esc(w)}</p>`).join('');
  const mfFlags = (d.micro_flow && Array.isArray(d.micro_flow.flags)) ? d.micro_flow.flags : [];
  const mfHtml = mfFlags.length ? `<div class="lv-pills" style="margin-top:8px">${mfFlags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : ''}">${esc(f.text)}</span>`).join('')}</div>` : '';
  const ioTc = d.intraday_odds && d.intraday_odds.trade_check && d.intraday_odds.trade_check.p_stop;
  const ioHtml = ioTc ? `<p class="muted" style="margin-top:6px">Session-vol stop touch risk (${esc(d.intraday_odds.current_session)}, next 4h ${num(d.intraday_odds.next_4h_mult, 2)}x typical · ${esc(ioWord(d.intraday_odds))}): <b>4h ${pct(ioTc['4'], 0)}</b> · <b>12h ${pct(ioTc['12'], 0)}</b> · <b>24h ${pct(ioTc['24'], 0)}</b> · <b>48h ${pct(ioTc['48'], 0)}</b>.</p>` : '';
  const railHtml = `<div class="c12 box">
    <div class="pos" style="padding:0"><div class="top">
      <span class="name">${esc(d.coin)} ${esc(pl.side)} ${num(pl.leverage, 2)}x</span>
      <span>entry ${px(pl.entry_px)}</span><span>stop ${px(pl.stop_px)} (${pct(pl.stop_dist_frac, 1)})</span>
      <span>${ok(pl.target_px) ? 'target ' + px(pl.target_px) + ' (' + num(pl.reward_risk_gross, 2) + 'R)' : 'clock exit ' + hrs(pl.hold_hours)}</span>
      <span class="liq">${ok(pl.liq_px) ? 'liq ' + px(pl.liq_px) + ' (' + num(pl.stop_to_liq_ratio, 1) + ' stops)' : 'unliquidatable at entry'}</span>
      <button class="btn go" id="b-tl-stage">Stage this plan</button>
    </div></div>
    <div id="tl-rail" style="margin-top:8px"></div>
    <div class="kpis">
      <div class="kpi"><span>Notional / Margin</span><b>${usd(pl.notional_usd)} / ${usd(pl.margin_usd)}</b></div>
      <div class="kpi"><span>Risk at stop</span><b>${usd(pl.risk_usd, 2)} (${num(pl.risk_pct, 2)}%)</b></div>
      <div class="kpi"><span>Max safe leverage</span><b>${num(pl.max_safe_leverage, 2)}x</b></div>
      <div class="kpi"><span>Break-even price</span><b>${px(rq.breakeven_px)} (${spct(rq.breakeven_move_frac, 2)})</b></div>
      <div class="kpi"><span>Zero-EV drift needed</span><b>${ok(rq.breakeven_favorable_drift_pct) ? spct(rq.breakeven_favorable_drift_pct, 2) : na}</b></div>
      <div class="kpi"><span>RV 20d / ATR 14d</span><b>${pct(d.rv20, 0)} / ${pct(d.atr_pct, 1)}</b></div>
    </div>${ioHtml}${mfHtml}${gatesTxt}${warnTxt}</div>`;

  const mirrorHtml = d.mirror ? `<div class="c12 box"><h2>Long vs Short mirror <span class="muted" style="font-weight:400">(same risk $, same stop %, same hold)</span></h2>
    ${d.mirror_summary && d.mirror_summary.highlights.length ? `<div class="notice">${d.mirror_summary.highlights.map(h => `<div>${esc(h)}</div>`).join('')}</div>` : ''}
    <div class="mirror">${mirrorCardHtml(pl.side === 'long' ? p : d.mirror, 'Long', pl.side === 'long')}${mirrorCardHtml(pl.side === 'short' ? p : d.mirror, 'Short', pl.side === 'short')}</div></div>` : '';

  const modelsHtml = `<div class="c12 box"><h2>Probability of success — 3 transparent models</h2>${modelsTableHtml(m, viewTilted)}</div>`;

  const kAct = viewTilted ? p.kelly.user_view : p.kelly.zero_drift;
  const reqKellyHtml = `<div class="c5 box"><h2>Required edge & cost inversion</h2><dl>
    <dt>Round-trip fees (${esc(words(pl.order_mode))})</dt><dd>${usd(rq.round_trip_fee_usd, 2)}</dd>
    <dt>Estimated slippage</dt><dd>${usd(rq.round_trip_slip_usd, 2)} (${esc(pl.slippage_source)})</dd>
    <dt>Funding over ${hrs(pl.hold_hours)}</dt><dd class="${rq.funding_is_tailwind ? 'good' : 'warn'}">${rq.funding_is_tailwind ? 'earn ' : 'pay '}${usd(Math.abs(rq.funding_cost_usd), 2)} (${spct(pl.funding_apr_simple, 0)} APR)</dd>
    <dt>Total friction</dt><dd>${susd(rq.total_friction_usd, 2)} (${num(rq.total_friction_bps, 1)} bps)</dd>
    <dt>Net win at target / loss at stop</dt><dd>${ok(rq.win_at_target_usd) ? usd(rq.win_at_target_usd, 2) : 'clock'} / -${usd(rq.loss_at_stop_usd, 2)}</dd>
    <dt>Break-even win rate</dt><dd>${ok(rq.breakeven_win_rate) ? pct(rq.breakeven_win_rate, 1) : na}</dd>
    <dt>Solved zero-EV horizon drift</dt><dd>${ok(rq.breakeven_drift_pct) ? spct(rq.breakeven_drift_pct, 2) + ' price move' : 'unreachable'}</dd>
  </dl></div>
  <div class="c7 box"><h2>Kelly compound growth & drawdown</h2>
    <p class="muted">${kAct && kAct.available ? `Full Kelly ${num(kAct.full_kelly_risk_pct, 2)}% · Half ${num(kAct.half_kelly_risk_pct, 2)}% · Quarter ${num(kAct.quarter_kelly_risk_pct, 2)}% risk/trade.${kAct.overbetting ? ' <b class="liq">Current risk is above Kelly for this model.</b>' : ''}` : 'Unavailable.'}</p>
    <div id="tl-kelly"></div></div>`;

  const hmHtml = `<div class="c12 box"><h2>Stop × hold-time survival frontier</h2><p class="muted">Probability of surviving normal noise without stopping out, plus max safe leverage. Click any cell to apply its stop and hold time.</p>${heatmapHtml(d.survival_frontier, pl.stop_dist_frac, pl.hold_hours)}</div>`;

  const veh = d.vehicles || {};
  const vehHtml = `<div class="c12 box"><h2>Vehicle comparison: perp vs option vs spread</h2>${veh.available ? `<p><b class="verdict">${esc(VERD[veh.verdict] || veh.verdict)}</b> — ${esc(veh.verdict_reason)}</p>
    <div class="scroll"><table><thead><tr><th>Vehicle</th><th class="n">Max loss</th><th class="n">Breakeven</th><th class="n">Carry / theta</th><th class="n">Market Q EV / PoP</th><th class="n">Your view EV / PoP</th></tr></thead><tbody>
      <tr class="row"><td><b>Hyperliquid perp (${num(veh.perp.leverage, 1)}x)</b><br/><span class="muted">${veh.perp.liq_trap ? '<span class="liq">LIQ TRAP</span>' : ok(veh.perp.liq_px) ? 'liq ' + px(veh.perp.liq_px) : 'unliquidatable at entry'}</span></td><td class="n">${usd(veh.perp.max_loss_at_stop_usd, 2)}</td><td class="n">${px(veh.perp.breakeven_px)} (${spct(veh.perp.breakeven_move_frac, 2)})</td><td class="n">${susd(veh.perp.carry_and_cost_usd, 2)}</td><td class="n">${susd(m.monte_carlo.zero_drift.ev_usd, 2)} / ${pct(m.monte_carlo.zero_drift.p_profit, 0)}</td><td class="n">${susd(m.monte_carlo.user_view.ev_usd, 2)} / ${pct(m.monte_carlo.user_view.p_profit, 0)}</td></tr>
      <tr class="row"><td><b>${esc(veh.long_option.label)}</b><br/><span class="muted">IV ${pct(veh.long_option.iv, 0)}, no stop-out wick</span></td><td class="n">${usd(veh.long_option.max_loss_usd, 2)}</td><td class="n">${px(veh.long_option.breakeven_px)} (${spct(veh.long_option.breakeven_move_frac, 1)})</td><td class="n warn">-${usd(veh.long_option.theta_drag_hold_usd, 2)} theta</td><td class="n">${susd(veh.long_option.ev_market_q_usd, 2)} / ${pct(veh.long_option.pop_market_q, 0)}</td><td class="n ${sgn(veh.long_option.ev_view_p_usd)}">${susd(veh.long_option.ev_view_p_usd, 2)} / ${pct(veh.long_option.pop_view_p, 0)}</td></tr>
      ${veh.debit_spread ? `<tr class="row"><td><b>${esc(veh.debit_spread.label)}</b><br/><span class="muted">max gain ${usd(veh.debit_spread.max_gain_usd, 0)}</span></td><td class="n">${usd(veh.debit_spread.max_loss_usd, 2)}</td><td class="n">${px(veh.debit_spread.breakeven_px)} (${spct(veh.debit_spread.breakeven_move_frac, 1)})</td><td class="n muted">capped spread</td><td class="n">${susd(veh.debit_spread.ev_market_q_usd, 2)} / ${pct(veh.debit_spread.pop_market_q, 0)}</td><td class="n ${sgn(veh.debit_spread.ev_view_p_usd)}">${susd(veh.debit_spread.ev_view_p_usd, 2)} / ${pct(veh.debit_spread.pop_view_p, 0)}</td></tr>` : ''}
    </tbody></table></div>` : `<p class="muted">${esc(veh.reason || 'Deribit options unavailable for this coin.')}</p>`}</div>`;

  const st = d.portfolio_stress || {shocks:[]};
  const eqSt = d.portfolio_equity_stress || {available:false, shocks:[]};
  const eqStressHtml = eqSt.available ? `<h3 style="margin-top:14px">Cross-asset ${esc(eqSt.benchmark || 'QQQ')} shock (30d BTC beta ${num(eqSt.btc_equity_beta, 2)}${ok(eqSt.btc_equity_corr) ? ', corr ' + num(eqSt.btc_equity_corr, 2) : ''})</h3>
    <div class="scroll"><table><thead><tr><th class="n">${esc(eqSt.benchmark || 'QQQ')} shock</th><th class="n">Implied BTC</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th>Triggered</th></tr></thead><tbody>
    ${eqSt.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.equity_shock_pct)}">${spct(r.equity_shock_pct, 0)}</td><td class="n muted">${spct(r.implied_btc_shock_pct, 1)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>` : '';
  const stressHtml = `<div class="c12 box"><h2>Portfolio correlated BTC shock</h2>
    <p class="muted">${esc(d.coin)} 30d beta to BTC: <b>${ok(st.candidate_btc_beta) ? num(st.candidate_btc_beta, 2) : na}</b> · ${st.existing_positions_count || 0} open book positions included.${st.unmodeled_coins && st.unmodeled_coins.length ? ' Unmodeled: ' + st.unmodeled_coins.map(esc).join(', ') + '.' : ''}</p>
    <div class="scroll"><table><thead><tr><th class="n">BTC shock</th><th class="n">Existing book</th><th class="n">Proposed trade</th><th class="n">Combined PnL</th><th class="n">Equity impact</th><th>Triggered</th></tr></thead><tbody>
    ${st.shocks.map(r => `<tr class="row"><td class="n ${sgn(r.btc_shock_pct)}">${spct(r.btc_shock_pct, 0)}</td><td class="n ${sgn(r.existing_pnl_usd)}">${susd(r.existing_pnl_usd, 2)}</td><td class="n ${sgn(r.new_trade_pnl_usd)}">${susd(r.new_trade_pnl_usd, 2)}</td><td class="n ${sgn(r.combined_pnl_usd)}"><b>${susd(r.combined_pnl_usd, 2)}</b></td><td class="n ${sgn(r.combined_equity_pct)}">${spct(r.combined_equity_pct, 2)}</td><td>${r.events.map(ev => `<span class="${ev.event.includes('liq') ? 'liq' : 'warn'}">${esc(ev.coin)} ${esc(ev.event)}</span>`).join(', ') || '<span class="muted">none</span>'}</td></tr>`).join('')}
    </tbody></table></div>${eqStressHtml}</div>`;

  const obHtml = orderbookHtml(d.orderbook);
  const notesHtml = `<div class="c12"><p class="muted">${(d.notes || []).map(esc).join(' ')}</p></div>`;

  out.innerHTML = `<div class="grid">${compassHtml}${railHtml}${obHtml}${mirrorHtml}${modelsHtml}${reqKellyHtml}${hmHtml}${vehHtml}${stressHtml}${notesHtml}</div>`;
  renderDistRail('tl-rail', pl, p.rail_distribution, viewTilted, d.orderbook);
  renderKellySvg('tl-kelly', p.kelly.zero_drift, p.kelly.user_view, viewTilted);
}

async function runSim() {
  clearTimeout(simTimer);
  const seq = ++S.sim.seq;
  S.sim.loading = true; S.sim.error = '';
  const st = $('tl-status'); if (st) { st.textContent = 'Simulating…'; st.className = 'muted scanning'; }
  const body = {
    coin: S.sim.coin, side: S.sim.side, compare_both: S.sim.compare_both,
    stop_pct: Math.max(0.25, +S.sim.stop_pct || 5) / 100,
    target_r: S.sim.target_r === '' || S.sim.target_r === null ? null : +S.sim.target_r,
    hold_hours: Math.max(1, +S.sim.hold_hours || 72),
    risk_pct: S.sim.risk_pct ? +S.sim.risk_pct : null,
    leverage: S.sim.leverage ? +S.sim.leverage : null,
    order_mode: S.sim.order_mode || null,
    view_drift_pct: (+S.sim.view_drift_pct || 0) / 100,
    view_vol_mult: +S.sim.view_vol_mult || 1.0
  };
  try {
    const res = await api('simulate', body);
    if (seq !== S.sim.seq) return;
    S.sim.result = res; S.sim.loading = false; S.sim.error = '';
    if (st) { st.textContent = `Updated ${px(res.mark_px)}`; st.className = 'muted'; }
    paintSimOutput();
  } catch (err) {
    if (seq !== S.sim.seq) return;
    S.sim.loading = false; S.sim.error = err.message;
    if (st) { st.textContent = 'Error'; st.className = 'liq'; }
    paintSimOutput();
  }
}

function scheduleSim(delay = 220) { clearTimeout(simTimer); simTimer = setTimeout(runSim, delay); }

function syncTradeControls() {
  const f = $('tl-form'); if (!f) return;
  if (f.coin) f.coin.value = S.sim.coin;
  if (f.stop_pct) f.stop_pct.value = S.sim.stop_pct;
  if (f.target_r) f.target_r.value = S.sim.target_r === null ? '' : S.sim.target_r;
  if (f.hold_hours) f.hold_hours.value = S.sim.hold_hours;
  if (f.leverage) f.leverage.value = S.sim.leverage;
  if (f.risk_pct && S.sim.risk_pct !== null) f.risk_pct.value = S.sim.risk_pct;
  if (f.order_mode && S.sim.order_mode) f.order_mode.value = S.sim.order_mode;
  if (f.view_drift_pct) f.view_drift_pct.value = S.sim.view_drift_pct;
  if (f.view_vol_mult) f.view_vol_mult.value = S.sim.view_vol_mult;
  const setTxt = (id, t) => { const e = $(id); if (e) e.textContent = t; };
  setTxt('tl-stop-v', num(+S.sim.stop_pct, 1) + '%');
  setTxt('tl-drift-v', (+S.sim.view_drift_pct >= 0 ? '+' : '') + num(+S.sim.view_drift_pct, 1) + '%');
  setTxt('tl-vol-v', num(+S.sim.view_vol_mult, 2) + 'x');
  document.querySelectorAll('[data-tl-mode]').forEach(b => {
    const m = b.dataset.tlMode;
    b.classList.toggle('on', (m === 'both' && S.sim.compare_both) || (m !== 'both' && !S.sim.compare_both && S.sim.side === m));
  });
}

function openTradeLab(coin, side, stopPct) {
  if (coin) S.sim.coin = coin;
  if (side === 'long' || side === 'short') S.sim.side = side;
  if (stopPct && isFinite(+stopPct) && +stopPct > 0) S.sim.stop_pct = +(+stopPct).toFixed(2);
  S.sim.result = null;
  if ($('dlg').open) { S.coin = null; $('dlg').close(); }
  show('trade');
  syncTradeControls();
  runSim();
}

function renderTrade(s) {
  const coins = [...new Set(['BTC', 'ETH', 'SOL', ...(s.coins || []).map(c => c.coin)])];
  if (S.sim.risk_pct === null) S.sim.risk_pct = s.profile.risk_per_trade_pct;
  if (S.sim.order_mode === null) S.sim.order_mode = s.profile.default_order_mode;
  if (!coins.includes(S.sim.coin)) coins.unshift(S.sim.coin);

  if (!$('tl-shell')) {
    $('tab-trade').innerHTML = `<div id="tl-shell">
      <div class="box" style="margin-bottom:18px">
        <div class="tl-bar">
          <b style="color:var(--strong)">Trade Lab</b>
          <div class="seg" role="group" aria-label="Direction mode">
            <button type="button" data-tl-mode="long">Long</button>
            <button type="button" data-tl-mode="short">Short</button>
            <button type="button" data-tl-mode="both">Compare Both</button>
          </div>
          ${['BTC', 'ETH', 'SOL'].map(c => `<button type="button" class="btn" data-tl-coin="${c}">${c}</button>`).join('')}
          <span id="tl-status" class="muted" style="margin-left:auto" role="status"></span>
          <button type="button" class="btn go" id="b-tl-run">Run</button>
        </div>
        <form id="tl-form" class="tl-ctrl">
          <label class="f">Coin<select name="coin">${coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('')}</select></label>
          <label class="f">Stop distance: <b id="tl-stop-v">${num(+S.sim.stop_pct, 1)}%</b><input name="stop_pct" type="range" min="1" max="20" step="0.5" value="${S.sim.stop_pct}"/></label>
          <label class="f">Target (R multiple)<select name="target_r"><option value="">None (clock exit)</option><option value="1.5">1.5R</option><option value="2">2.0R</option><option value="2.5">2.5R</option><option value="3">3.0R</option><option value="4">4.0R</option></select></label>
          <label class="f">Hold horizon<select name="hold_hours"><option value="12">12 hours</option><option value="24">24 hours</option><option value="48">2 days</option><option value="72">3 days</option><option value="120">5 days</option><option value="168">7 days</option><option value="336">14 days</option></select></label>
          <label class="f">Leverage (blank = safe auto)<input name="leverage" type="number" min="1" max="50" step="0.5" placeholder="auto" value="${esc(S.sim.leverage)}"/></label>
          <label class="f">Risk per trade, %<input name="risk_pct" type="number" min="0.25" max="10" step="0.25" value="${S.sim.risk_pct}"/></label>
          <label class="f">Order type<select name="order_mode"><option value="maker_alo">Resting, post-only</option><option value="taker">Cross the spread</option></select></label>
          <label class="f">View drift: <b id="tl-drift-v">0.0%</b><input name="view_drift_pct" type="range" min="-25" max="25" step="1" value="${S.sim.view_drift_pct}"/></label>
          <label class="f">View vol: <b id="tl-vol-v">1.00x</b><input name="view_vol_mult" type="range" min="0.5" max="2.0" step="0.05" value="${S.sim.view_vol_mult}"/></label>
        </form>
      </div>
      <div id="tl-out"></div>
    </div>`;
    syncTradeControls();
  } else {
    const sel = $('tl-form').coin;
    if (sel && sel.options.length !== coins.length) {
      sel.innerHTML = coins.map(c => `<option value="${esc(c)}">${esc(c)}</option>`).join('');
      sel.value = S.sim.coin;
    }
  }
  if (!S.sim.result && !S.sim.loading) runSim();
  else paintSimOutput();
}

/* ── Odds: how far and how fast, never which way ──────────────────────── */
function cryptoFlagLabel(fl) {
  const id = String(fl.id || '');
  if (id === 'crypto_crowding') return 'CROWDING ELEVATED';
  if (id === 'thin_book') return 'THIN BOOK (±2%)';
  if (id === 'deribit_backwardation') return `DERIBIT INVERTED +${ok(fl.term_slope) ? (fl.term_slope*100).toFixed(1) : ''}vp`;
  if (id === 'deribit_put_skew') return `PUT SKEW ${ok(fl.rr_25d) ? (fl.rr_25d*100).toFixed(1) : ''}vp`;
  if (id === 'etf_flow_shock') return `ETF FLOW ${ok(fl.etf_net_flow_usd_m) ? (fl.etf_net_flow_usd_m>=0?'+':'-')+'$'+Math.abs(fl.etf_net_flow_usd_m).toFixed(0)+'M' : ''}`;
  if (id === 'coinbase_basis') return `CB BASIS ${ok(fl.coinbase_premium_bps) ? (fl.coinbase_premium_bps>=0?'+':'')+fl.coinbase_premium_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'equities_stress') return `EQUITIES STRESS${ok(fl.vix_level) ? ' · VIX ' + Number(fl.vix_level).toFixed(0) : ''}`;
  if (id === 'equities_conflict') return `EQUITIES CONFLICT (${String(fl.benchmark || 'QQQ')})`;
  if (id === 'spot_perp_flow') {
    const m = {spot_absorbing:'SPOT ABSORBING', spot_distributing:'SPOT DISTRIBUTING', spot_inflows:'5D SPOT INFLOWS', spot_outflows:'5D SPOT OUTFLOWS'};
    const lbl = m[String(fl.regime || '')] || 'SPOT FLOW';
    const amt = ok(fl.etf_5d_sum_usd_m) ? ` ${(fl.etf_5d_sum_usd_m>=0?'+':'-')}$${Math.abs(fl.etf_5d_sum_usd_m)>=1000?(Math.abs(fl.etf_5d_sum_usd_m)/1000).toFixed(1)+'B':Math.abs(fl.etf_5d_sum_usd_m).toFixed(0)+'M'}` : '';
    return lbl + amt;
  }
  if (id === 'stablecoin_depeg') return `${fl.symbol || 'STABLE'} DEPEG ${ok(fl.depeg_bps) ? fl.depeg_bps.toFixed(0)+'bp' : ''}`;
  if (id === 'chain_congestion') return 'CHAIN CONGESTED';
  if (id === 'crypto_macro_event') return (fl.events || []).map(e => `${e.kind} ${String(e.date).slice(5)}`).join(' · ') || 'MACRO';
  if (id === 'deribit_expiry') return (fl.events || []).map(e => e.kind.replace('DERIBIT_','DERIBIT ')).join(' · ') || 'DERIBIT EXP';
  return words(id).toUpperCase();
}

function cryptoContextPills(flags) {
  if (!Array.isArray(flags) || !flags.length) return '';
  return `<div class="ctx-strip">${flags.map(fl => {
    const cls = fl.severity === 'warning' ? 'warning' : 'info';
    return `<span class="ctx-pill ${cls}" title="${esc(fl.text || '')}">${cls === 'warning' ? '▲ ' : '● '}${esc(cryptoFlagLabel(fl))}</span>`;
  }).join('')}</div>`;
}

function cryptoFanSvg(r) {
  const t = r.trade || null;
  const levels = [];
  if (t && ok(t.stop_px)) levels.push({val: t.stop_px, label: 'STOP', color: 'var(--warn)', dash: '4,3'});
  if (t && ok(t.target_px)) levels.push({val: t.target_px, label: 'TGT', color: 'var(--good)', dash: '4,3'});
  const zone = t && ok(t.liq_px) && t.liq_px > 0
    ? {val: t.liq_px, side: t.side, color: 'var(--crimson)', label: 'Liquidation zone', tag: 'LIQ'} : null;
  return fanChart({tape: r.tape, fan: r.fan, price: r.price, nowLabel: 'NOW',
    lineColor: 'var(--long)', events: (r.macro_events || []).map(ev => ({date: ev.date, label: ev.kind, color: 'var(--amber)'})),
    levels, zone, aria: String(r.coin || '') + ' price history and GARCH probability cone'});
}

function oddsOut(o) {
  if (o.loading) return '<p class="muted" role="status">Fitting four years of daily prices and running 20,000 paths…</p>';
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Choose a coin, or enter a trade, and press Show odds.</p>';
  const ev = r.evidence, badge = ev.label==='checked' ? 'good' : ev.label==='descriptive' ? 'warn' : 'liq';
  const bands = [['50','1 in 2'],['80','4 in 5'],['95','19 in 20']].map(([k,l]) => { const b = r.range.bands[k]; return `<tr class="row"><td>${l}</td><td class="n">${px(b[0])}</td><td class="n">${px(b[1])}</td><td class="n muted">${spct(b[0]/r.price-1,0)} / ${spct(b[1]/r.price-1,0)}</td></tr>`; }).join('');
  const lev = r.leverage.map(tb => `<h3 style="margin:6px 0;font-size:13px">Liquidation chance, ${esc(tb.side)}</h3><div class="scroll"><table><thead><tr><th>Leverage</th><th class="n">Liquidated after a move of</th><th class="n">Chance</th></tr></thead><tbody>${tb.rows.map(q => `<tr class="row"><td>${num(q.leverage,0)}x</td><td class="n">${ok(q.liq_dist)?pct(q.liq_dist,1):'never'}</td><td class="n ${q.p_liq>tb.limit?'liq':'good'}">${pct(q.p_liq,1)}</td></tr>`).join('')}</tbody></table></div><p class="muted">Highest leverage under 1 in 20: <b>${ok(tb.max_safe_leverage)?num(tb.max_safe_leverage,1)+'x':'none'}</b></p>`).join('');
  const t = r.trade;
  const trade = !t ? '<p class="muted">Enter a side and a stop to see your trade’s odds.</p>' : `<div class="scroll"><table><tbody>
    <tr class="row"><td>Stop touched</td><td class="n ${t.p_stop_touched>=0.4?'liq':''}">${pct(t.p_stop_touched,0)}</td></tr>
    <tr class="row"><td>Liquidated${t.liq_before_stop?' <span class="liq">before the stop</span>':''}</td><td class="n ${t.p_liq>0.05?'liq':''}">${pct(t.p_liq,1)}</td></tr>
    ${ok(t.target_px)?`<tr class="row"><td>Target first</td><td class="n">${pct(t.p_win_first,0)}</td></tr><tr class="row"><td>Stop first</td><td class="n">${pct(t.p_loss_first,0)}</td></tr><tr class="row"><td>Neither in time</td><td class="n">${pct(t.p_neither,0)}</td></tr><tr class="row"><td>Fair share with no edge</td><td class="n muted">${pct(t.fair_win_rate,0)}</td></tr>`:''}
    <tr class="row"><td>Fees and funding</td><td class="n">${pct(t.cost_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Average result, no edge</td><td class="n liq">${pct(t.ev_on_margin,1)} of margin</td></tr>
    <tr class="row"><td>Worst 1 in 20</td><td class="n">${pct(t.worst_5pct_on_margin,0)} of margin</td></tr></tbody></table></div>`;
  const levSlider = t ? `<div class="slider-row">
    <span class="muted">What-if leverage:</span>
    <input type="range" id="odds-lev-slider" min="1" max="20" step="1" value="${esc(Math.round(t.leverage || 1))}"/>
    <b class="mono" id="odds-lev-val">${num(t.leverage || 1, 0)}x</b>
    <span class="muted" style="font-size:11px">(liq ${ok(t.liq_px) ? px(t.liq_px) : 'none'})</span>
  </div>` : '';
  const rel = ev.reliability.length ? `<details><summary>When it said X, how often it happened (2020 to 2026)</summary><div class="scroll"><table><thead><tr><th>Said</th><th class="n">Happened</th></tr></thead><tbody>${ev.reliability.map(q => `<tr class="row"><td>${esc(q.said)}</td><td class="n">${pct(q.happened,0)}</td></tr>`).join('')}</tbody></table></div></details>` : '';
  return `<div class="grid">
    <div class="c12 box"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· next ${r.horizon_days} day${r.horizon_days===1?'':'s'}</span> <span class="${badge}">${esc(ev.label)}</span></h2>
      ${cryptoContextPills(r.context_flags)}
      ${cryptoFanSvg(r)}
      ${levSlider}
      ${r.chart_read ? renderChartReadCard(r.chart_read, { title: 'Probability Cone Read', factorsOpen: false }) : ''}
      <details style="margin-top:8px"><summary class="muted" style="cursor:pointer;font-size:12px">Raw model notes (${r.lines.length} notes)</summary>
        <ul style="margin:6px 0 0;padding-left:18px">${r.lines.map(l => `<li class="${l.startsWith('Warning')?'liq':''}" style="margin-bottom:5px">${esc(l)}</li>`).join('')}</ul>
      </details></div>
    <div class="c4 box"><h2>Where the price ends</h2><div class="scroll"><table><thead><tr><th>Range</th><th class="n">Low</th><th class="n">High</th><th class="n">Move</th></tr></thead><tbody>${bands}</tbody></table></div>
      <p class="muted" style="margin-top:6px">Chance of finishing higher: ${pct(r.range.p_up,0)}. A typical day now moves ${pct(r.regime.vol_daily,1)}; usually ${pct(r.regime.vol_daily_usual,1)}.</p></div>
    <div class="c4 box"><h2>Leverage</h2>${lev}</div>
    <div class="c4 box"><h2>Your trade</h2>${trade}</div>
    <div class="c12">${rel}<p class="muted">Paper only. The model and its check: ${esc(ev.result_doc)}.</p></div></div>`;
}
function renderOdds() {
  const o = S.odds, sel = (v, cur) => v===String(cur) ? 'selected' : '';
  $('tab-odds').innerHTML = `<div class="grid"><div class="c12 box"><h2>Odds: how far and how fast, never which way</h2>
    <p class="muted">Chances of how big the move is, from four years of daily prices and today’s volatility. Nothing here forecasts direction. Enter a trade to see its stop, liquidation and target odds.</p>
    <form id="f-odds" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));gap:10px 12px;align-items:end">
      <label class="f">Coin<select name="coin">${['BTC','ETH','SOL'].map(c => `<option ${sel(c,o.coin)}>${c}</option>`).join('')}</select></label>
      <label class="f">Days<select name="days">${[1,3,7,14,30].map(d => `<option value="${d}" ${sel(String(d),o.days)}>${d}${d===7?' (checked)':''}</option>`).join('')}</select></label>
      <label class="f">Side<select name="side"><option value="" ${sel('',o.side)}>No trade</option><option value="long" ${sel('long',o.side)}>Long</option><option value="short" ${sel('short',o.side)}>Short</option></select></label>
      <label class="f">Leverage<input name="leverage" type="number" step="any" min="1" placeholder="1" value="${esc(o.leverage)}"/></label>
      <label class="f">Stop price<input name="stop_px" type="number" step="any" value="${esc(o.stop_px)}"/></label>
      <label class="f">Target price<input name="target_px" type="number" step="any" value="${esc(o.target_px)}"/></label>
      <button class="btn go" style="min-height:var(--ctrl-h)">Show odds</button>
    </form></div></div><div id="odds-out" style="margin-top:16px">${oddsOut(o)}</div>`;
}
async function runOdds() {
  const o = S.odds, seq = ++o.seq;
  const out = () => { const el = $('odds-out'); if (S.tab==='odds' && el) el.innerHTML = oddsOut(o); };
  o.loading = true; o.error = ''; out();
  const n = v => v===''||v===null||v===undefined ? null : +v;
  try {
    const res = await api('odds', {coin:o.coin, days:+o.days, side:o.side||null, leverage:n(o.leverage), stop_px:o.side?n(o.stop_px):null, target_px:o.side?n(o.target_px):null});
    if (seq !== o.seq) return; o.result = res;
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false; out();
}


/* ── Levels: unified cockpit, interactive ladder, GEX/session/positioning visuals ── */
function placeLadderLabels(items, minY, maxY, gap, maxKeep) {
  if (!items.length) return [];
  const cap = Math.max(1, Math.min(maxKeep, Math.floor((maxY - minY) / gap) + 1));
  let kept = items.slice();
  if (kept.length > cap) kept = kept.sort((a, b) => (b.prio - a.prio) || (a.y - b.y)).slice(0, cap);
  kept.sort((a, b) => a.y - b.y);
  const ys = kept.map(it => it.y);
  for (let i = 0; i < ys.length; i++) {
    ys[i] = i === 0 ? Math.max(minY, ys[i]) : Math.max(ys[i], ys[i - 1] + gap);
  }
  if (ys[ys.length - 1] > maxY) {
    ys[ys.length - 1] = maxY;
    for (let i = ys.length - 2; i >= 0; i--) ys[i] = Math.min(ys[i], ys[i + 1] - gap);
    if (ys[0] < minY) {
      ys[0] = minY;
      for (let i = 1; i < ys.length; i++) ys[i] = Math.max(ys[i], ys[i - 1] + gap);
    }
  }
  return kept.map((it, i) => ({...it, ly: Math.max(minY, Math.min(maxY, ys[i]))}));
}
function shortLevelTag(label) {
  const s = String(label || 'level')
    .replace(/yesterday's high/g, 'PDH').replace(/yesterday's low/g, 'PDL')
    .replace(/last week's high/g, 'PWH').replace(/last week's low/g, 'PWL')
    .replace(/last month's high/g, 'PMH').replace(/last month's low/g, 'PML');
  return s.length <= 24 ? s : s.slice(0, 23) + '…';
}
function levelPriority(x) {
  const t = x.tags || [];
  if (t.includes('equal_highs') || t.includes('equal_lows')) return 60;
  if (t.includes('pmh') || t.includes('pml')) return 50;
  if (t.includes('pwh') || t.includes('pwl')) return 40;
  if (t.includes('pdh') || t.includes('pdl')) return 30;
  return 20 + Math.min(9, x.members || 1);
}
function erfcApprox(x) {
  const ax = Math.abs(x), t = 1 / (1 + 0.3275911 * ax);
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  const r = poly * Math.exp(-ax * ax);
  return x >= 0 ? r : 2 - r;
}
function estimateSafeLev(stopFrac, side, r) {
  if (!ok(stopFrac) || stopFrac <= 0 || stopFrac >= 1) return null;
  const snap = S.data && S.data.snapshot;
  const cRow = snap && (snap.coins || []).find(c => c.coin === r.coin);
  const ioLevs = r.intraday_odds && Array.isArray(r.intraday_odds.leverage_table)
    ? r.intraday_odds.leverage_table.map(row => row.leverage).filter(ok) : [];
  const maxLev = (cRow && ok(cRow.max_leverage)) ? cRow.max_leverage : (ioLevs.length ? Math.max(...ioLevs) : 20);
  const userCap = (snap && snap.profile && ok(snap.profile.max_leverage_cap)) ? snap.profile.max_leverage_cap : null;
  const s = side === 'short' ? -1 : 1, dReq = 3.0 * stopFrac;
  let safe;
  if (s === 1 && dReq >= 1.0) {
    safe = 1.0;
  } else {
    const mmr = 1.0 / (2.0 * maxLev), mReq = mmr + 0.00045;
    const inv = mReq + dReq * (1.0 - s * mReq);
    safe = inv <= 0 ? maxLev : 1.0 / inv;
  }
  let cap = maxLev;
  if (ok(userCap)) cap = Math.min(cap, Math.max(1.0, userCap));
  const out = Math.min(safe, cap);
  return out >= 1.0 ? out : null;
}
function cachedStopRisk(r, distFrac, side) {
  const io = r && r.intraday_odds;
  if (!io || !Array.isArray(io.horizons) || !ok(distFrac) || distFrac <= 0) return null;
  const out = {};
  for (const h of io.horizons) {
    const s20 = side === 'long' ? h.stop_20pct_dn : h.stop_20pct_up;
    if (!ok(s20) || s20 <= 0) continue;
    const sig = s20 / 1.2815515655;
    const p = Math.max(0, Math.min(1, erfcApprox((distFrac / sig) / Math.SQRT2)));
    out[String(h.hours)] = p;
  }
  return Object.keys(out).length ? out : null;
}
const LV_LAYERS = [
  ['levels', 'Levels', 'var(--muted)'],
  ['liqs', 'HL Liqs', 'var(--crimson)'],
  ['gex', 'GEX Walls', 'var(--good)'],
  ['pain', 'Pain Zones', 'var(--long)'],
  ['range24h', '24h Range', 'var(--blue)'],
  ['sweeps', 'Sweeps', 'var(--amber)'],
  ['walls', 'Book Walls', 'var(--warn)'],
];
function ladderToggleBar(r) {
  const L = S.levels.layers;
  const pl = r && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  const pbBtn = pl ? `<button type="button" class="lv-tog${S.levels.showPullback ? ' on' : ''}" data-lvpullback="1" aria-pressed="${S.levels.showPullback ? 'true' : 'false'}" title="Daily pullback plan (${esc(pl.side)}, ${esc(pl.tier)})"><i style="background:var(--amber)"></i>Pullback${pl.tier === 'FAILED' ? ' (failed)' : ''}</button>` : '';
  return `<div class="lv-toggles" role="group" aria-label="Price ladder layers">${LV_LAYERS.map(([k, lbl, col]) =>
    `<button type="button" class="lv-tog${L[k] ? ' on' : ''}" data-lvlayer="${k}" aria-pressed="${L[k] ? 'true' : 'false'}"><i style="background:${col}"></i>${esc(lbl)}</button>`
  ).join('')}${pbBtn}</div>`;
}
/* ── Levels price chart (shared pcMount kit; candles with measured lines, liqs & active trade plan) ── */
const LV_ABBR = { equal_highs: 'EQH', equal_lows: 'EQL', pmh: 'PMH', pml: 'PML', pwh: 'PWH', pwl: 'PWL', pdh: 'PDH', pdl: 'PDL',
                  swing_high: 'Swing H', swing_low: 'Swing L' };
const LV_INITIAL_BARS = { '1d': 72, '1h': 96, '15m': 96, '5m': 96 };
const LV_CHART_NOTE = `<p class="muted" style="font-size:11px;margin:4px 0 0">DRAW = equal 1h H/L &amp; round numbers (reached more often in 2022–23 holdout) · BREAKS = yesterday's H/L (breaks more often once touched: stop caution) · Liq = Hyperliquid positions (unread until 2027-06-01). Drag to pan · scroll to zoom.</p>`;
/* Chart intervals: 1D and 1H come with the Levels payload; 15M and 5M are fetched only when picked */
const LV_IVS = [['1d', '1D'], ['1h', '1H'], ['15m', '15M'], ['5m', '5M']];
const LV_IV_WORD = { '1d': 'daily', '1h': 'hourly', '15m': '15-minute', '5m': '5-minute' };
function lvChartBars(o) {
  const r = o.result; if (!r) return [];
  if (o.iv === '1h') return (r.chart || {}).hourly || [];
  if (o.iv === '15m' || o.iv === '5m') { const c = (o.candles || {})[r.coin + ':' + o.iv]; return c ? c.bars || [] : []; }
  return (r.chart || {}).daily || [];
}
async function loadLevelsCandles(coin, iv) {
  const o = S.levels, key = coin + ':' + iv, c = o.candles[key];
  if (c && (c.loading || Date.now() - c.at < 60000)) return;          // at most one fetch a minute per coin/interval
  o.candles[key] = { bars: c ? c.bars : [], chart_read: c ? c.chart_read : null, at: c ? c.at : 0, loading: true, error: '' };
  try {
    const res = await api('candles/' + encodeURIComponent(coin) + '?interval=' + encodeURIComponent(iv));
    o.candles[key] = { bars: res.bars || [], chart_read: res.chart_read || null, at: Date.now(), loading: false, error: '' };
    if (res.strip_item && o.result && o.result.coin === coin && Array.isArray(o.result.timeframe_strip)) {
      o.result.timeframe_strip = o.result.timeframe_strip.map(x => x.iv === iv ? res.strip_item : x);
    }
  } catch (err) {
    o.candles[key] = { bars: c ? c.bars : [], chart_read: c ? c.chart_read : null, at: Date.now(), loading: false, error: err.message };
  }
  if (S.tab === 'levels' && o.result && o.result.coin === coin && o.iv === iv) {
    mountLevelsChart();
    const cr = $('lv-chart-read'); if (cr) cr.innerHTML = lvChartReadHtml(o);
  }
}
function lvViewSwitch(o) {
  const b = (attr, v, lbl, on, tip) => `<button type="button" class="lv-tog${on ? ' on' : ''}" data-${attr}="${v}" aria-pressed="${on ? 'true' : 'false'}"${tip ? ` title="${esc(tip)}"` : ''}>${lbl}</button>`;
  const zm = o.zoom || 'recent';
  const iv = o.view === 'chart'
    ? `<span style="width:8px"></span>${LV_IVS.map(([v, lbl]) => b('lviv', v, lbl, (o.iv || '1d') === v)).join('')}` +
      `<span style="width:8px"></span>${b('lvzoom', 'recent', 'Focus', zm !== 'fit', 'Zoom to recent candles for readable wicks')}${b('lvzoom', 'fit', 'All', zm === 'fit', 'Fit all loaded candles')}`
    : '';
  return `<div class="lv-toggles" role="group" aria-label="Chart or ladder view">${b('lvview', 'chart', 'Chart', o.view === 'chart')}${b('lvview', 'ladder', 'Ladder', o.view === 'ladder')}${iv}</div>`;
}
function activePlanState(r) {
  const p = S.levels.plan || {};
  if (!r || !ok(r.price) || (p.coin && p.coin !== r.coin)) return null;
  const entry = p.entry !== '' && ok(+p.entry) && +p.entry > 0 ? +p.entry : r.price;
  const customEntry = p.entry !== '' && ok(+p.entry) && +p.entry > 0;
  const stop = p.stop !== '' && ok(+p.stop) && +p.stop > 0 ? +p.stop : null;
  const target = p.target !== '' && ok(+p.target) && +p.target > 0 ? +p.target : null;
  if (stop === null && target === null && !customEntry) return null;
  const side = stop !== null ? (stop < entry ? 'long' : stop > entry ? 'short' : null)
    : target !== null ? (target > entry ? 'long' : target < entry ? 'short' : null) : null;
  const stopDist = stop !== null ? Math.abs(entry - stop) / entry : null;
  const tgtDist = target !== null ? Math.abs(target - entry) / entry : null;
  const validPair = stop !== null && target !== null && side !== null && (side === 'long' ? target > entry : target < entry);
  const rr = validPair && stopDist > 0 ? tgtDist / stopDist : null;
  const res = S.levels.planRes;
  const liqPx = res && res.size && ok(res.size.liq_px_at_safe) ? res.size.liq_px_at_safe : null;
  const liqLev = res && res.size ? (res.size.leverage_used_for_liq || res.size.safe_leverage) : null;
  return { entry, customEntry, stop, target, side, stopDist, tgtDist, validPair, rr, liqPx, liqLev, res, ctx: p.ctx || '', tctx: p.tctx || '' };
}
/* Price lines for the chart: prioritized by actionability (Active Plan > Selected > DRAW/BREAKS > Liqs > Other) with collision pruning */
function levelsChartLines(r, bars) {
  const L = S.levels.layers, price = r.price, raw = [];
  const iv = S.levels.iv || '1d';
  const intraday = iv === '15m' || iv === '5m' || iv === '1h';
  const add = (p, color, title, dash, width, prio, pick) => {
    if (ok(p) && p > 0) raw.push({ price: p, color, title, dash, width, prio, pick });
  };
  const nearest = (arr, n, at) => [
    ...arr.filter(x => at(x) > price).sort((a, b) => at(a) - at(b)).slice(0, n),
    ...arr.filter(x => at(x) <= price).sort((a, b) => at(b) - at(a)).slice(0, n)];
  const top = (arr, n, size) => [...arr].sort((a, b) => size(b) - size(a)).slice(0, n);

  /* Visible candle span for collision pruning & off-scale filtering */
  const list = Array.isArray(bars) ? bars : [];
  const keep = S.levels.zoom === 'fit' ? list.length : (LV_INITIAL_BARS[iv] || 96);
  const vis = list.length > keep ? list.slice(-keep) : list;
  let visLo = price, visHi = price;
  if (vis.length) {
    visLo = Math.min(price, ...vis.map(b => b.l));
    visHi = Math.max(price, ...vis.map(b => b.h));
  } else if (ok(r.atr) && r.atr > 0) {
    visLo = price - r.atr * 2; visHi = price + r.atr * 2;
  }
  const span = Math.max(visHi - visLo, price * (intraday ? 0.008 : 0.04));

  /* Priority 1: User's active Trade Plan (Custom Entry, Stop, Target, Safe-lev Liq) — never pruned */
  const ap = activePlanState(r);
  if (ap) {
    if (ap.customEntry) {
      add(ap.entry, 'var(--blue)', 'ENTRY', 0, 2, 100,
          { price: ap.entry, kind: 'Plan', label: 'Trade card entry', p_touch: null, usd: null, card_key: '' });
    }
    if (ap.stop !== null) {
      const sLbl = `STOP ${spct((ap.stop - ap.entry) / ap.entry, 1)}`;
      add(ap.stop, 'var(--warn)', sLbl, 2, 2, 99,
          { price: ap.stop, kind: 'Plan', label: 'Trade card stop', p_touch: null, usd: null, card_key: ap.ctx });
    }
    if (ap.target !== null) {
      const tLbl = ok(ap.rr) ? `TARGET ${num(ap.rr, 1)}R` : `TARGET ${spct((ap.target - ap.entry) / ap.entry, 1)}`;
      add(ap.target, 'var(--good)', tLbl, 0, 2, 98,
          { price: ap.target, kind: 'Plan', label: 'Trade card target', p_touch: null, usd: null, card_key: ap.tctx });
    }
    if (ok(ap.liqPx) && Math.abs(ap.liqPx - ap.entry) <= span * 2.5) {
      add(ap.liqPx, 'var(--crimson)', `LIQ${ok(ap.liqLev) ? ' ' + num(ap.liqLev, 0) + 'x' : ''}`, 1, 2, 97,
          { price: ap.liqPx, kind: 'Liq', label: 'Plan liquidation price (safe lev)', p_touch: null, usd: null, card_key: '' });
    }
  }

  /* Priority 2: Currently selected / inspected line highlight */
  const sel = S.levels.pick;
  if (sel && ok(sel.price) && sel.price > 0) {
    const dupPlan = raw.some(x => x.prio >= 95 && Math.abs(x.price - sel.price) / price < 0.0005);
    if (!dupPlan) {
      add(sel.price, 'var(--blue)', '▸ ' + shortLevelTag(sel.label || 'Selected'), 2, 2, 90, sel);
    }
  }

  /* Priority 3: Active Sweep */
  const sw0 = L.sweeps && Array.isArray(r.sweeps) && r.sweeps.length ? r.sweeps[0] : null;
  if (sw0 && ok(sw0.entry) && ok(sw0.stop)) {
    add(sw0.entry, sw0.side === 'long' ? 'var(--long)' : 'var(--short)', `${sw0.interval} sweep`, 0, 1, 80,
        { price: sw0.entry, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep entry (FAILED rule)`, p_touch: null, usd: null, card_key: 'setup:sweep_reclaim', grade: 'FAILED', finding: 'FAILED' });
    add(sw0.stop, 'var(--strong)', 'Sweep stop', 2, 1, 79,
        { price: sw0.stop, kind: 'Sweep', label: `${sw0.interval} sweep stop`, p_touch: null, usd: null, card_key: 'setup:sweep_reclaim', grade: 'FAILED', finding: 'FAILED' });
  }

  /* Priority 4 & 5: Measured DRAW (equal_1h, round) in green and BREAKS (PDH/PDL) in amber dashed */
  if (L.levels) {
    (r.intraday_levels || []).filter(x => ok(x.price)).forEach(x => {
      const isEq = x.kind === 'equal_1h';
      const ttl = isEq ? `EQ 1h ${x.above ? 'H' : 'L'} · DRAW` : 'Round · DRAW';
      add(x.price, 'var(--good)', ttl, isEq ? 0 : 2, isEq ? 2 : 1, isEq ? 74 : 70,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
    const daily = (r.levels || []).filter(x => ok(x.price));
    daily.filter(x => x.finding === 'BREAKS').forEach(x => {
      const tag = (x.tags || []).map(t => LV_ABBR[t]).filter(Boolean).slice(0, 2).join('+') || 'PDH/L';
      add(x.price, 'var(--warn)', `${tag} · BREAKS`, 2, 2, 68,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
    nearest(daily.filter(x => x.finding !== 'BREAKS'), 2, x => x.price).forEach(x => {
      const tag = (x.tags || []).map(t => LV_ABBR[t]).filter(Boolean).slice(0, 2).join('+') || 'Level';
      add(x.price, 'var(--muted)', tag, 1, 1, 35,
          { price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    });
  }

  /* Priority 6: HL Liquidation clusters (crimson exclusively for liquidations) */
  const m = r.liq && r.liq.map;
  if (L.liqs && m && Array.isArray(m.clusters)) ['long', 'short'].forEach(side =>
    top(m.clusters.filter(c => c.side === side && ok(c.px)), 2, c => c.value_usd || 0).forEach((c, idx) =>
      add(c.px, 'var(--crimson)', `Liq ${kbig(c.value_usd)} ${side === 'long' ? 'L' : 'S'}`, 0, idx === 0 ? 2 : 1, idx === 0 ? 60 : 52,
          { price: c.px, kind: 'Liq', label: `HL ${side} liquidation cluster`, p_touch: c.p_touch, usd: c.value_usd, card_key: 'line:hl_liq', grade: 'UNTESTED', finding: 'UNTESTED' })));

  /* Priority 7: Optional layers */
  if (L.walls) ['bid', 'ask'].forEach(side =>
    top((r.walls || []).filter(w => w.side === side && ok(w.px)), 2, w => w.usd || 0).forEach(w =>
      add(w.px, side === 'bid' ? 'var(--good)' : 'var(--warn)', (side === 'bid' ? 'Bid ' : 'Ask ') + kbig(w.usd), 2, 1, 48,
          { price: w.px, kind: 'Wall', label: `Book ${side} wall`, p_touch: w.p_touch, usd: w.usd, card_key: '' })));
  if (L.pain && r.positioning) top((r.positioning.pain_zones || []).filter(z => ok(z.px) && ok(z.value_usd) && z.value_usd > 0), 2, z => z.value_usd).forEach(z =>
    add(z.px, z.side === 'long' ? 'var(--long)' : 'var(--short)', `Trapped ${z.side === 'long' ? 'L' : 'S'} ${kbig(z.value_usd)}`, 1, 1, 46,
        { price: z.px, kind: 'Pain', label: `Trapped ${z.side === 'long' ? 'longs' : 'shorts'}`, p_touch: z.p_touch, usd: z.value_usd, card_key: '' }));
  if (L.gex && r.gex) {
    const gx = r.gex;
    if (gx.call_wall && ok(gx.call_wall.px)) add(gx.call_wall.px, 'var(--good)', 'Call wall', 2, 1, 50, { price: gx.call_wall.px, kind: 'GEX', label: 'Deribit call wall', p_touch: null, usd: gx.call_wall.call_gex_1pct_usd, card_key: '' });
    if (gx.put_wall && ok(gx.put_wall.px)) add(gx.put_wall.px, 'var(--short)', 'Put wall', 2, 1, 50, { price: gx.put_wall.px, kind: 'GEX', label: 'Deribit put wall', p_touch: null, usd: gx.put_wall.put_gex_1pct_usd, card_key: '' });
    if (ok(gx.gamma_flip)) add(gx.gamma_flip, 'var(--amber)', 'GEX flip', 2, 1, 49, { price: gx.gamma_flip, kind: 'GEX', label: 'Estimated gamma flip', p_touch: null, usd: null, card_key: '' });
  }
  const io = r.intraday_odds, h24 = L.range24h && io && Array.isArray(io.horizons) ? (io.horizons.find(h => h.hours === 24) || null) : null;
  if (h24 && Array.isArray(h24.band_80) && ok(h24.band_80[0]) && ok(h24.band_80[1])) {
    add(price * (1 + h24.band_80[1]), 'var(--blue)', '24h 80% hi', 1, 1, 44, null);
    add(price * (1 + h24.band_80[0]), 'var(--blue)', '24h 80% lo', 1, 1, 44, null);
  }
  const plan = S.levels.showPullback && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  if (plan) {
    add(plan.limit, 'var(--amber)', 'Pullback entry', 0, 2, 42, { price: plan.limit, kind: 'Plan', label: `Pullback entry (${plan.side})`, p_touch: null, usd: null, card_key: '' });
    add(plan.stop, 'var(--strong)', 'Pullback stop', 2, 1, 41, { price: plan.stop, kind: 'Plan', label: `Pullback stop (${plan.side})`, p_touch: null, usd: null, card_key: '' });
    add(plan.target, 'var(--good)', 'Pullback target', 0, 1, 40, { price: plan.target, kind: 'Plan', label: `Pullback target (${plan.side})`, p_touch: null, usd: null, card_key: '' });
  }

  /* Collision & off-scale pruning so right-axis labels stay readable */
  raw.sort((a, b) => b.prio - a.prio || Math.abs(a.price - price) - Math.abs(b.price - price));
  const minSep = span * 0.048;
  const maxMargin = span * (intraday ? 1.15 : 1.6);
  const kept = [];
  for (const item of raw) {
    const pinned = item.prio >= 90;
    if (!pinned && vis.length && (item.price > visHi + maxMargin || item.price < visLo - maxMargin)) continue;
    if (!pinned && kept.some(k => Math.abs(k.price - item.price) < minSep)) continue;
    kept.push(item);
    if (kept.length >= 12) break;
  }
  return kept;
}
/* Snap clicks within 14px to a drawn line; interactive clicks on open canvas inspect that exact chart price */
function lvChartPick(lines, v, info) {
  let best = null, bd = Infinity;
  const hasCoord = info && ok(info.y) && typeof info.priceToCoordinate === 'function';
  if (hasCoord) {
    lines.forEach(l => {
      if (!l.pick) return;
      const ly = info.priceToCoordinate(l.price);
      if (ok(ly)) { const d = Math.abs(ly - info.y); if (d < bd) { bd = d; best = l; } }
    });
    if (best && bd <= 14) { selectLadderLevel(best.pick); return; }
    const curPx = S.levels.result && ok(S.levels.result.price) ? S.levels.result.price : null;
    if (ok(v) && v > 0 && (!curPx || (v >= curPx * 0.4 && v <= curPx * 2.0))) {
      const cleanPx = v >= 1000 ? Math.round(v * 10) / 10 : Number(v.toPrecision(5));
      selectLadderLevel({ price: cleanPx, kind: 'Chart', label: 'Clicked chart price', p_touch: null, usd: null, card_key: '', grade: 'UNTESTED', finding: 'UNTESTED' });
    }
    return;
  }
  lines.forEach(l => { if (l.pick) { const d = Math.abs(l.price - v) / l.price; if (d < bd) { bd = d; best = l; } } });
  if (best && bd <= 0.004) selectLadderLevel(best.pick);
}
function lvChartPlanRibbon(r) {
  const ap = activePlanState(r);
  if (!ap) return '';
  const bits = [`<span>Entry <b class="mono">${esc(axp(ap.entry))}</b>${ap.customEntry ? '' : ' <span class="muted">(live)</span>'}</span>`];
  if (ap.stop !== null) {
    const sc = ap.res && ap.res.measured;
    const sp = sc && sc.finding === 'BREAKS' ? ' ' + gradePill(sc.grade, sc.finding) : '';
    bits.push(`<span>Stop <b class="mono">${esc(axp(ap.stop))}</b> <span class="muted">(${spct((ap.stop - ap.entry) / ap.entry, 1)})</span>${sp}</span>`);
  }
  if (ap.target !== null) {
    const tc = ap.res && ap.res.measured_target;
    const tp = tc && tc.finding === 'DRAW' ? ' ' + gradePill(tc.grade, tc.finding) : '';
    bits.push(`<span>Target <b class="mono">${esc(axp(ap.target))}</b> <span class="muted">(${ok(ap.rr) ? num(ap.rr, 1) + 'R' : spct((ap.target - ap.entry) / ap.entry, 1)})</span>${tp}</span>`);
  }
  if (ap.res) {
    const g = ap.res.geometry || {}, be = ap.res.break_even || {}, s = ap.res.size || {};
    bits.push(`<span class="muted">Geo ${pct(g.p_target_no_lean, 0)} · BE ${pct(be.win_share, 0)}${ok(s.safe_leverage) ? ' · Safe ≤' + num(s.safe_leverage, 1) + 'x' : ''}${ok(ap.liqPx) ? ` · <span class="liq">Liq ${esc(axp(ap.liqPx))}</span>` : ''}</span>`);
  } else if (ap.validPair) {
    bits.push(`<button type="button" class="btn go" data-plancheck="1">Check odds</button>`);
  }
  const sideCls = ap.side === 'long' ? 'long' : ap.side === 'short' ? 'short' : '';
  const sideTag = ap.side ? `<b class="lean-${ap.side}">${ap.side.toUpperCase()} PLAN</b>` : `<b>DRAFT PLAN</b>`;
  const logBtn = ap.res ? `<button type="button" class="btn go" data-planlog="1">${S.levels.planLogged ? 'Logged ✓' : 'Log plan'}</button>` : '';
  return `<div class="lv-plan-rib ${sideCls}">${sideTag}${bits.join('<span class="muted">·</span>')}<span style="margin-left:auto;display:inline-flex;gap:5px">${logBtn}<button type="button" class="btn" data-planclear="1" title="Clear active trade plan">Clear</button></span></div>`;
}
function lvChartPickBar(r) {
  const pk = S.levels.pick;
  if (!pk || !ok(pk.price)) {
    return `<div class="lv-chart-bar"><span class="muted">Click any line or candle price on the chart to inspect wick risk and set <b>Stop</b>, <b>Target</b>, or <b>Entry</b> (keys: <code>Shift+S</code> / <code>Shift+T</code>).</span></div>`;
  }
  const price = r.price, atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const distSigned = (pk.price - price) / price, distFrac = Math.abs(distSigned), distAtr = Math.abs(pk.price - price) / atr;
  const side = pk.price < price ? 'long' : pk.price > price ? 'short' : (pk.side || 'long');
  const key = [r.coin, side, Number(pk.price).toPrecision(6)].join('|');
  const cachedApi = S.levels.inspectCache[key];
  const pSrc = (cachedApi && cachedApi.trade_check && cachedApi.trade_check.p_stop) || cachedStopRisk(r, distFrac, side);
  const p24 = pSrc && ok(pSrc['24']) ? pSrc['24'] : null;
  const safeLev = distFrac >= 0.0005 ? estimateSafeLev(distFrac, side, r) : null;
  const pill = pk.finding ? gradePill(pk.grade, pk.finding) : `<span class="lv-pill info">${esc(pk.kind || 'Price')}</span>`;
  return `<div class="lv-chart-bar picked">
    <b style="color:var(--strong)">${esc(pk.label || 'Selected')}</b>
    <span class="mono" style="color:var(--amber);font-weight:700">${esc(px(pk.price))}</span>
    <span class="muted mono">${spct(distSigned, 2)} (${num(distAtr, 2)} ATR)</span>
    ${pill}
    ${ok(p24) ? `<span class="muted">24h hit ~<b>${pct(p24, 0)}</b></span>` : ''}
    ${ok(safeLev) ? `<span class="muted">safe ≤<b>${num(safeLev, 1)}x</b></span>` : ''}
    <span style="margin-left:auto;display:inline-flex;gap:5px;flex-wrap:wrap">
      <button type="button" class="btn" data-lvplanpick="stop" title="Set as Stop (Shift+S)">Set Stop</button>
      <button type="button" class="btn" data-lvplanpick="target" title="Set as Target (Shift+T)">Set Target</button>
      <button type="button" class="btn" data-lvplanpick="entry" title="Set as Entry">Set Entry</button>
      <button type="button" class="btn" data-lvclear="1" title="Clear selection">✕</button>
    </span></div>`;
}
function lvActiveChartRead(o) {
  const r = o && o.result;
  if (!r) return null;
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d';
  const c = (o.candles || {})[r.coin + ':' + iv];
  const base = (c && c.chart_read) || ((r.chart_reads || {})[iv]) || ((r.chart_reads || {})['1d']) || null;
  if (!base) return null;
  const strip = Array.isArray(r.timeframe_strip) && r.timeframe_strip.length ? r.timeframe_strip : (base.timeframe_strip || []);
  return { ...base, timeframe_strip: strip };
}
function lvChartReadHtml(o) {
  const r = o && o.result;
  if (!r) return '';
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d';
  const c = (o.candles || {})[r.coin + ':' + iv];
  if (iv === '5m' && c && c.loading && !c.chart_read) {
    return `<div class="cr-panel tone-info"><div class="cr-head"><span class="cr-kicker">Chart Read</span><span class="cr-iv">5M</span><span class="cr-stance tone-info scanning">Analyzing 5M bars…</span></div><p class="muted" style="margin:0;font-size:12px">Loading 5-minute candles and recomputing microstructure, stop floor, and fee-to-stop drag…</p></div>`;
  }
  const read = lvActiveChartRead(o);
  if (!read) return '';
  const L = o.layers || {};
  const banners = [];
  const ap = activePlanState(r);
  if (ap && ap.stop !== null && ok(r.price)) {
    const brkHit = (r.levels || []).find(x => x.finding === 'BREAKS' && ok(x.price) && Math.abs(x.price - ap.stop) / r.price <= 0.0045);
    const minStop = read.personal && ok(read.personal.stop_floor_frac) ? read.personal.stop_floor_frac : null;
    const notes = [];
    if (brkHit) notes.push(`Your draft stop (${axp(ap.stop)}) sits right on ${brkHit.label} (${axp(brkHit.price)}, BREAKS +5.7pp) — step past it to avoid stop-run sweeps.`);
    if (minStop && ok(ap.stopDist) && ap.stopDist < minStop * 0.85) notes.push(`Draft stop (${pct(ap.stopDist, 2)}) is tighter than the ${read.interval_label} noise floor (${pct(minStop, 2)}).`);
    if (ap.validPair && ok(ap.rr) && ap.rr < 1.2) notes.push(`Draft R:R is only ${num(ap.rr, 2)}R — break-even requires a high win share after fees.`);
    if (notes.length) {
      banners.push(`<div class="cr-live-note"><span><b>Draft Plan Audit:</b> ${esc(notes.join(' '))}</span></div>`);
    } else if (ap.validPair) {
      banners.push(`<div class="cr-live-note good"><span><b>Draft Plan Audit:</b> ${esc(ap.side.toUpperCase())} ${num(ap.rr, 1)}R clears the ${esc(read.interval_label)} noise floor and avoids nearby PDH/PDL traps.</span></div>`);
    }
  } else {
    const layerLabels = { gex: 'GEX Walls', liqs: 'HL Liqs', pain: 'Pain Zones', range24h: '24h Range', sweeps: 'Sweeps', walls: 'Book Walls', levels: 'Levels' };
    const hidden = (read.factors || []).filter(f => f.layer && f.weight >= 2 && f.layer in L && !L[f.layer]);
    if (hidden.length) {
      const f0 = hidden[0];
      banners.push(`<div class="cr-live-note info"><span><b>Hidden Layer Signal:</b> ${esc(f0.name)} (${esc(f0.metric)}) is active on this coin while <b>${esc(layerLabels[f0.layer] || f0.layer)}</b> is toggled off.</span><button type="button" class="btn" data-lvlayer="${esc(f0.layer)}">Show ${esc(layerLabels[f0.layer] || f0.layer)}</button></div>`);
    }
  }
  const setups = Array.isArray(read.quick_setups) ? read.quick_setups : [];
  const actBtns = setups.map(s =>
    `<button type="button" class="btn" data-crsetup="${esc(s.side)}" title="Stop ${esc(axp(s.stop))} (${esc(s.stop_note)}) · Target ${esc(axp(s.target))} (${esc(s.target_note)})">Load ${s.side === 'long' ? 'Long' : 'Short'} Draft (${num(s.r_multiple, 1)}R)</button>`
  );
  actBtns.push(`<button type="button" class="btn go" data-sim="${esc(r.coin)}">Trade Lab</button>`);
  return renderChartReadCard(read, {
    title: o.view === 'ladder' ? 'Ladder & Structure Read' : 'Personalized Chart Read',
    activeIv: iv,
    tfAttr: 'data-lviv',
    extraBannerHtml: banners.join(''),
    actionsHtml: actBtns.join(''),
    factorsOpen: true,
    badgeRight: read.arena ? `Arena: ${read.arena}` : '',
  });
}
function lvChartLegend(r) {
  const L = S.levels.layers;
  const parts = [];
  if (L.levels) {
    parts.push('<span><i style="background:var(--good)"></i>DRAW (equal 1h / round)</span>');
    parts.push('<span><i style="background:var(--warn)"></i>BREAKS (PDH/PDL stop trap)</span>');
    parts.push('<span><i style="background:var(--muted)"></i>other key level</span>');
  }
  if (L.liqs) parts.push('<span><i style="background:var(--crimson)"></i>HL liquidations</span>');
  if (activePlanState(r)) parts.push('<span><i style="background:var(--warn)"></i>stop / <i style="background:var(--good)"></i>target / <i style="background:var(--blue)"></i>custom entry</span>');
  return `<div class="legend" style="margin-top:7px;margin-bottom:2px">${parts.join('')}</div>${LV_CHART_NOTE}`;
}
function lvPlanScalePrices(r, bars, iv) {
  const ap = activePlanState(r);
  if (!ap) return [];
  const keep = S.levels.zoom === 'fit' ? bars.length : (LV_INITIAL_BARS[iv] || 96);
  const vis = bars.length > keep ? bars.slice(-keep) : bars;
  const visLo = vis.length ? Math.min(r.price, ...vis.map(b => b.l)) : r.price * 0.95;
  const visHi = vis.length ? Math.max(r.price, ...vis.map(b => b.h)) : r.price * 1.05;
  const span = Math.max(visHi - visLo, r.price * 0.01);
  const maxExt = span * 2.2;
  const pts = [];
  [ap.stop, ap.target, ap.customEntry ? ap.entry : null].forEach(p => {
    if (ok(p) && p > 0 && p >= visLo - maxExt && p <= visHi + maxExt) pts.push(p);
  });
  return pts;
}
function mountLevelsChart() {
  const o = S.levels, r = o.result;
  if (S.tab !== 'levels' || o.view !== 'chart' || !r || !$('lv-pc')) return;
  const iv = LV_IV_WORD[o.iv] ? o.iv : '1d', fetched = iv === '15m' || iv === '5m';
  if (fetched) loadLevelsCandles(r.coin, iv);
  const bars = lvChartBars(o).filter(b => ok(b.t) && ok(b.o) && ok(b.h) && ok(b.l) && ok(b.c));
  const lines = levelsChartLines(r, bars);
  const scalePrices = lvPlanScalePrices(r, bars, iv);
  const c = (o.candles || {})[r.coin + ':' + iv];
  pcMount('lv-pc', 'levels:' + r.coin + ':' + iv, {
    kind: 'candles', height: 430, intraday: iv !== '1d', fmt: axp, lines, scalePrices,
    initialBars: o.zoom === 'fit' ? 0 : (LV_INITIAL_BARS[iv] || 96), rightOffset: 10, subtleGrid: true,
    data: bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })),
    label: r.coin + ' ' + LV_IV_WORD[iv] + ' candles with key levels',
    empty: fetched ? (c && c.error ? c.error : `Loading ${LV_IV_WORD[iv]} candles…`) : `No ${LV_IV_WORD[iv]} bars for this coin yet.`,
    onPick: (v, info) => lvChartPick(lines, v, info),
  });
}
function ladderSvg(r, layerOverride) {
  if (!r || !ok(r.price) || r.price <= 0) return '<p class="muted">No usable price for ladder.</p>';
  const L = layerOverride || S.levels.layers;
  const W = 880, H = 620, top = 28, bot = H - 18, price = r.price;
  const atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const m = r.liq && r.liq.map;
  const bins = (L.liqs && m) ? (m.bins || []) : [];
  const levels = L.levels ? (r.levels || []) : [];
  const intraLevels = L.levels ? (r.intraday_levels || []) : [];
  const walls = L.walls ? (r.walls || []) : [];
  const painZones = (L.pain && r.positioning) ? (r.positioning.pain_zones || []).filter(z => ok(z.px) && ok(z.value_usd) && z.value_usd > 0) : [];
  const plan = S.levels.showPullback && r.plan && ['waiting', 'in_zone'].includes(r.plan.state) ? r.plan : null;
  const ap = activePlanState(r);
  const sw0 = (L.sweeps && Array.isArray(r.sweeps) && r.sweeps.length) ? r.sweeps[0] : null;
  const io = r.intraday_odds;
  const h24 = (L.range24h && io && Array.isArray(io.horizons))
    ? (io.horizons.find(h => h.hours === 24) || io.horizons[0]) : null;
  const r24 = (h24 && Array.isArray(h24.band_50) && Array.isArray(h24.band_80) && ok(h24.band_80[0]) && ok(h24.band_80[1]))
    ? { lo50: price * (1 + h24.band_50[0]), hi50: price * (1 + h24.band_50[1]),
        lo80: price * (1 + h24.band_80[0]), hi80: price * (1 + h24.band_80[1]),
        dn20: h24.stop_20pct_dn, up20: h24.stop_20pct_up } : null;

  const gexMarkers = [];
  const gexFar = [];
  const maxGexDist = Math.max(atr * 7, price * 0.22);
  if (L.gex && r.gex) {
    const gx = r.gex, exp = gx.next_expiry || {};
    const addGex = (pxv, tag, lbl, color, usdVal) => {
      if (!ok(pxv) || pxv <= 0) return;
      const dup = gexMarkers.find(q => Math.abs(q.px - pxv) / price < 0.0015);
      if (dup) { dup.tag += ' · ' + tag; dup.lbl += ' + ' + lbl; return; }
      const entry = { px: pxv, tag, lbl, color, usd: usdVal };
      if (Math.abs(pxv - price) <= maxGexDist) gexMarkers.push(entry);
      else gexFar.push(entry);
    };
    if (gx.call_wall && ok(gx.call_wall.px)) addGex(gx.call_wall.px, 'Call Wall', 'Deribit Call Wall', 'var(--good)', gx.call_wall.call_gex_1pct_usd);
    if (gx.put_wall && ok(gx.put_wall.px)) addGex(gx.put_wall.px, 'Put Wall', 'Deribit Put Wall', 'var(--short)', gx.put_wall.put_gex_1pct_usd);
    if (ok(gx.gamma_flip)) addGex(gx.gamma_flip, 'GEX Flip', 'Est. Gamma Flip', 'var(--amber)', null);
    if (ok(exp.top_pin_strike)) addGex(exp.top_pin_strike, 'Exp Pin', 'Nearest Expiry Pin', 'var(--blue)', exp.pin_gex_1pct_usd);
  }

  const vals = [
    price,
    ...levels.map(x => x.price),
    ...intraLevels.map(x => x.price),
    ...walls.map(w => w.px),
    ...bins.flatMap(b => [b.lo_px, b.hi_px]),
    ...painZones.flatMap(z => [z.px, z.lo_px, z.hi_px]),
    ...gexMarkers.map(q => q.px),
  ];
  if (r24) vals.push(r24.lo80, r24.hi80);
  if (plan) vals.push(plan.limit, plan.stop, plan.target);
  if (ap) { vals.push(ap.entry); if (ap.stop !== null) vals.push(ap.stop); if (ap.target !== null) vals.push(ap.target); }
  if (sw0) vals.push(sw0.entry, sw0.stop, sw0.target, sw0.sweep_extreme);
  const fin = vals.filter(ok);
  let lo = Math.min(...fin), hi = Math.max(...fin);
  const minSpan = atr * 2;
  if (hi - lo < minSpan) { const mid = (hi + lo) / 2; lo = mid - minSpan / 2; hi = mid + minSpan / 2; }
  const pad = (hi - lo) * 0.05 || price * 0.01;
  lo -= pad; hi += pad;
  if (!(hi > lo)) { lo = price * 0.95; hi = price * 1.05; }
  const Y = v => top + (hi - v) / (hi - lo) * (bot - top);
  const Yc = v => Math.max(top, Math.min(bot, Y(v)));

  const X0 = 74, LX = 516, WX = 534, PX0 = 556, PBAR = 24, HX = 642, RX = W - 8, MAX_BAR = 100;
  const pickItems = [];
  const regPick = item => { const idx = pickItems.length; pickItems.push(item); return idx; };

  let g = `<text class="lv-hdr" x="${X0 + 8}" y="15">KEY LEVELS (7D TOUCH)</text>` +
    `<text class="lv-hdr" x="${LX - 14}" y="15" text-anchor="end">NOW · GEX · PLAN / SWEEP</text>` +
    `<text class="lv-hdr" x="${WX}" y="15" text-anchor="middle">WALLS</text>` +
    `<text class="lv-hdr" x="${PX0 + 2}" y="15">PAIN</text>` +
    `<text class="lv-hdr" x="${RX}" y="15" text-anchor="end">HL LIQUIDATIONS</text>` +
    `<line x1="${LX}" x2="${LX}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".4"/>` +
    `<line x1="${PX0 - 4}" x2="${PX0 - 4}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".4"/>` +
    `<line x1="${HX}" x2="${HX}" y1="${top}" y2="${bot}" stroke="var(--line)" stroke-opacity=".45"/>`;

  for (let k = 0; k <= 6; k++) {
    const v = lo + (hi - lo) * k / 6;
    g += `<line x1="${X0}" x2="${RX}" y1="${Y(v).toFixed(1)}" y2="${Y(v).toFixed(1)}" stroke="var(--line)" stroke-opacity=".28"/>` +
      `<text x="${X0 - 6}" y="${(Y(v) + 4).toFixed(1)}" text-anchor="end">${esc(axp(v))}</text>`;
  }

  /* 1. 24h Session-Vol Range Bracket (50% & 80% around NOW) */
  if (r24) {
    const y80t = Yc(r24.hi80), y80b = Yc(r24.lo80), y50t = Yc(r24.hi50), y50b = Yc(r24.lo50);
    const rTip = `24h session-vol range (${ioWord(r.intraday_odds)}): 50% ${axp(r24.lo50)}..${axp(r24.hi50)} · 80% ${axp(r24.lo80)}..${axp(r24.hi80)}` +
      (ok(r24.dn20) ? ` · 20%-noise stop -${pct(r24.dn20, 1)} / +${pct(r24.up20, 1)}` : '');
    g += `<rect x="${X0}" y="${y80t.toFixed(1)}" width="${LX - X0}" height="${Math.max(1, y80b - y80t).toFixed(1)}" fill="var(--blue)" fill-opacity=".06" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y50t.toFixed(1)}" width="${LX - X0}" height="${Math.max(1, y50b - y50t).toFixed(1)}" fill="var(--blue)" fill-opacity=".10" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y80t.toFixed(1)}" width="4" height="${Math.max(1, y80b - y80t).toFixed(1)}" fill="var(--blue)" fill-opacity=".45" data-tip="${esc(rTip)}"/>` +
      `<rect x="${X0}" y="${y50t.toFixed(1)}" width="4" height="${Math.max(1, y50b - y50t).toFixed(1)}" fill="var(--blue)" fill-opacity=".9" data-tip="${esc(rTip)}"/>` +
      `<line x1="${X0}" x2="${X0 + 10}" y1="${y80t.toFixed(1)}" y2="${y80t.toFixed(1)}" stroke="var(--blue)" stroke-opacity=".75"/>` +
      `<line x1="${X0}" x2="${X0 + 10}" y1="${y80b.toFixed(1)}" y2="${y80b.toFixed(1)}" stroke="var(--blue)" stroke-opacity=".75"/>`;
  }

  /* 2. Daily Pullback Plan risk band & lines */
  if (plan) {
    g += `<rect x="${X0}" y="${Math.min(Yc(plan.limit), Yc(plan.stop)).toFixed(1)}" width="${LX - X0}" height="${Math.abs(Yc(plan.limit) - Yc(plan.stop)).toFixed(1)}" fill="var(--risk)" fill-opacity=".45"/>`;
    [[plan.limit, 'var(--amber)', 'Pullback entry'], [plan.stop, 'var(--strong)', 'Pullback stop'], [plan.target, 'var(--good)', 'Pullback target']].forEach(([v, c, lbl]) => {
      if (!ok(v)) return;
      const y = Yc(v);
      const pid = regPick({ price: v, kind: 'Plan', label: `${lbl} (${plan.side})`, p_touch: null, usd: null });
      const tipTxt = `${lbl} (${plan.side}): ${axp(v)} (${spct((v - price) / price, 1)}) · click to inspect`;
      g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c}" stroke-dasharray="5,4" stroke-width="1.4"/>` +
        `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
    });
  }

  /* 3. Daily Key Levels + Measured Intraday DRAW Levels */
  levels.forEach(x => {
    const y = Yc(x.price), eq = (x.tags || []).includes('equal_highs') || (x.tags || []).includes('equal_lows'), brk = x.finding === 'BREAKS';
    const tipTxt = `${x.label} · ${axp(x.price)} (${spct(x.dist_frac, 1)}${ok(x.p_touch) ? ', ' + pct(x.p_touch, 0) + ' 7d touch' : ''}${x.finding ? ' · ' + x.finding : ''}) · click to inspect`;
    const pid = regPick({ price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    x._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${brk ? 'var(--warn)' : 'var(--muted)'}" stroke-width="${brk || eq ? 1.8 : 1.05}" stroke-opacity="${brk || eq ? 0.88 : 0.65}"${brk ? ' stroke-dasharray="5,3"' : x.draw ? '' : ' stroke-dasharray="2,3"'}/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });
  intraLevels.forEach(x => {
    const y = Yc(x.price), isEq = x.kind === 'equal_1h';
    const tipTxt = `${x.label} (DRAW) · ${axp(x.price)} (${spct(x.dist_frac, 1)}) · click to inspect`;
    const pid = regPick({ price: x.price, kind: 'Level', label: x.label, p_touch: x.p_touch, usd: null, card_key: x.card_key || '', grade: x.grade, finding: x.finding });
    x._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="var(--good)" stroke-width="${isEq ? 1.9 : 1.2}" stroke-opacity=".85"${isEq ? '' : ' stroke-dasharray="4,3"'}/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });
  if (ap) {
    if (ap.stop !== null) {
      g += `<rect x="${X0}" y="${Math.min(Yc(ap.entry), Yc(ap.stop)).toFixed(1)}" width="${LX - X0}" height="${Math.abs(Yc(ap.entry) - Yc(ap.stop)).toFixed(1)}" fill="var(--risk)" fill-opacity=".35"/>`;
    }
    [[ap.entry, 'var(--amber)', 'Your entry', ''], [ap.stop, 'var(--warn)', 'Your stop', '5,3'], [ap.target, 'var(--good)', 'Your target', '']].forEach(([v, c, lbl, dash]) => {
      if (!ok(v)) return;
      const y = Yc(v);
      g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${c}" stroke-width="2"${dash ? ` stroke-dasharray="${dash}"` : ''}/>`;
    });
  }

  /* 4. Deribit GEX Walls / Flip / Pin */
  gexMarkers.forEach(q => {
    const y = Yc(q.px);
    const tipTxt = `${q.lbl}: ${axp(q.px)} (${spct((q.px - price) / price, 1)}${ok(q.usd) ? ' · ' + kbig(q.usd) + '/1%' : ''}) · click to inspect`;
    const pid = regPick({ price: q.px, kind: 'GEX', label: q.lbl, p_touch: null, usd: q.usd });
    q._pid = pid;
    g += `<line x1="${X0}" x2="${LX}" y1="${y.toFixed(1)}" y2="${y.toFixed(1)}" stroke="${q.color}" stroke-dasharray="4,3" stroke-width="1.5" stroke-opacity=".88"/>` +
      `<polygon class="lv-hit" points="${LX - 4},${y.toFixed(1)} ${LX},${(y - 4).toFixed(1)} ${LX + 4},${y.toFixed(1)} ${LX},${(y + 4).toFixed(1)}" fill="${q.color}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>` +
      `<rect class="lv-hit-line" x="${X0}" y="${(y - 5).toFixed(1)}" width="${LX - X0}" height="10" fill="transparent" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });

  /* 5. Active Intraday 15m/1h Sweep Bracket */
  if (sw0 && ok(sw0.entry) && ok(sw0.stop) && ok(sw0.target)) {
    const yE = Yc(sw0.entry), yS = Yc(sw0.stop), yT = Yc(sw0.target), bx = LX - 8;
    const swCol = sw0.side === 'long' ? 'var(--long)' : 'var(--short)';
    const swTip = `${sw0.interval} ${sw0.side.toUpperCase()} sweep (${sw0.tier || 'UNTESTED'}): swept ${sw0.level_label} (${axp(sw0.level_px)}), stop ${axp(sw0.stop)} (${pct(sw0.stop_frac, 2)}), target ${axp(sw0.target)} (${num(sw0.r_multiple, 1)}R)`;
    g += `<rect x="${bx - 3}" y="${Math.min(yE, yT).toFixed(1)}" width="6" height="${Math.max(2, Math.abs(yT - yE)).toFixed(1)}" fill="var(--good)" fill-opacity=".30" data-tip="${esc(swTip)}"/>` +
      `<rect x="${bx - 3}" y="${Math.min(yE, yS).toFixed(1)}" width="6" height="${Math.max(2, Math.abs(yS - yE)).toFixed(1)}" fill="var(--warn)" fill-opacity=".42" data-tip="${esc(swTip)}"/>` +
      `<line x1="${bx}" x2="${bx}" y1="${Math.min(yS, yT).toFixed(1)}" y2="${Math.max(yS, yT).toFixed(1)}" stroke="${swCol}" stroke-width="2"/>` +
      `<line x1="${bx - 6}" x2="${bx + 4}" y1="${yE.toFixed(1)}" y2="${yE.toFixed(1)}" stroke="var(--amber)" stroke-width="2"/>` +
      `<line x1="${X0}" x2="${bx + 4}" y1="${yS.toFixed(1)}" y2="${yS.toFixed(1)}" stroke="var(--warn)" stroke-dasharray="3,2" stroke-width="1.3"/>` +
      `<line x1="${X0}" x2="${bx + 4}" y1="${yT.toFixed(1)}" y2="${yT.toFixed(1)}" stroke="var(--good)" stroke-dasharray="3,2" stroke-width="1.3"/>`;
  }

  /* 6. Book Walls Lane */
  walls.forEach(w => {
    const y = Yc(w.px), col = w.side === 'bid' ? 'var(--good)' : 'var(--warn)', spoof = w.classification === 'concentrated_spoofable';
    const wLbl = `Book ${w.side === 'bid' ? 'bid' : 'ask'} wall (${words(w.classification)})`;
    const tipTxt = `${wLbl}: ${kbig(w.usd)} at ${axp(w.px)} (${spct(w.dist_frac, 1)}) · click to inspect`;
    const pid = regPick({ price: w.px, kind: 'Wall', label: wLbl, p_touch: w.p_touch, usd: w.usd });
    g += `<rect class="lv-hit" x="${WX - 4.5}" y="${(y - 4.5).toFixed(1)}" width="9" height="9" rx="1.5" fill="${spoof ? 'var(--surface)' : col}" stroke="${col}" stroke-width="${spoof ? 1.8 : 1}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
  });

  /* 7. Underwater Pain Zones Bars */
  const painItems = [];
  if (painZones.length) {
    const maxP = Math.max(1, ...painZones.map(z => z.value_usd));
    painZones.forEach(z => {
      const y = Yc(z.px), yTop = ok(z.hi_px) ? Yc(z.hi_px) : y - 4, yBot = ok(z.lo_px) ? Yc(z.lo_px) : y + 4;
      const bw = Math.max(4, (z.value_usd / maxP) * PBAR);
      const col = z.side === 'long' ? 'var(--long)' : 'var(--short)';
      const pLbl = `Trapped ${z.side === 'long' ? 'longs' : 'shorts'} (${z.side === 'long' ? 'breakeven supply' : 'breakeven cover'})`;
      const tipTxt = `${pLbl}: ${kbig(z.value_usd)} near ${axp(z.px)} (${spct(z.dist_frac, 1)}${ok(z.p_touch) ? ', ' + pct(z.p_touch, 0) + ' 7d touch' : ''}) · click to inspect`;
      const pid = regPick({ price: z.px, kind: 'Pain', label: pLbl, p_touch: z.p_touch, usd: z.value_usd });
      g += `<rect class="lv-hit" x="${PX0}" y="${yTop.toFixed(1)}" width="${bw.toFixed(1)}" height="${Math.max(4, yBot - yTop).toFixed(1)}" rx="1.5" fill="${col}" fill-opacity=".68" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
      painItems.push({ z, pid, tipTxt, col, rawY: y, y, prio: z.value_usd });
    });
  }

  /* 8. HL Liquidation Histogram Bars (crimson exclusively for liquidation risk) */
  const maxV = Math.max(1, ...bins.map(b => b.value_usd));
  const barW = b => Math.max(2, b.value_usd / maxV * MAX_BAR);
  if (bins.length) {
    bins.forEach(b => {
      const y1 = Yc(b.hi_px), y2 = Yc(b.lo_px), w = barW(b);
      const lLbl = `HL ${b.side === 'long' ? 'long' : 'short'} liq${b.cluster ? ' cluster' : ''}`;
      const tipTxt = `${b.side === 'long' ? 'Longs' : 'Shorts'} liquidated: ${kbig(b.value_usd)} near ${axp(b.px)} (${spct(b.dist_frac, 1)}${b.cluster ? ', cluster' : ''}) · click to inspect`;
      const pid = regPick({ price: b.px, kind: 'HL Liq', label: lLbl, p_touch: b.p_touch, usd: b.value_usd });
      b._pid = pid; b._tip = tipTxt;
      g += `<rect class="lv-hit" x="${(RX - w).toFixed(1)}" y="${y1.toFixed(1)}" width="${w.toFixed(1)}" height="${Math.max(2, y2 - y1 - 1).toFixed(1)}" fill="var(--crimson)" fill-opacity="${b.cluster ? 0.80 : 0.28}" data-lvpick="${pid}" data-tip="${esc(tipTxt)}"/>`;
    });
  }

  /* 9. NOW Price Line & Selected Pick Highlight (drawn UNDER all text labels) */
  g += `<line x1="${X0}" x2="${RX}" y1="${Yc(price).toFixed(1)}" y2="${Yc(price).toFixed(1)}" stroke="var(--strong)" stroke-width="1.9"/>`;
  const sel = S.levels.pick;
  if (sel && ok(sel.price) && sel.price >= lo && sel.price <= hi) {
    const sy = Yc(sel.price);
    g += `<line x1="${X0}" x2="${RX}" y1="${sy.toFixed(1)}" y2="${sy.toFixed(1)}" stroke="var(--amber)" stroke-width="1.6" stroke-dasharray="6,3"/>` +
      `<circle cx="${X0}" cy="${sy.toFixed(1)}" r="4" fill="var(--amber)" stroke="var(--surface)" stroke-width="1.5"/>` +
      `<circle cx="${LX}" cy="${sy.toFixed(1)}" r="4" fill="var(--amber)" stroke="var(--surface)" stroke-width="1.5"/>`;
  }

  /* 10. All Collision-Free Text Labels (top Z-layer with clean surface halo) */
  if (painItems.length) {
    placeLadderLabels(painItems, top + 12, bot - 6, 15, 8).forEach(it => {
      g += `<text class="lv-hit" x="${PX0 + PBAR + 4}" y="${(it.ly + 4).toFixed(1)}" fill="${it.col}" style="font-size:10px" data-lvpick="${it.pid}" data-tip="${esc(it.tipTxt)}">${esc(kbig(it.z.value_usd))} ${it.z.side === 'long' ? 'L' : 'S'}</text>`;
    });
  }
  if (bins.length) {
    const clusterItems = bins.filter(b => b.cluster).map(b => ({ b, y: (Yc(b.hi_px) + Yc(b.lo_px)) / 2, prio: b.value_usd }));
    const CX = RX - MAX_BAR - 8;
    placeLadderLabels(clusterItems, top + 12, bot - 6, 15, 14).forEach(it => {
      const b = it.b, bx = RX - barW(b);
      if (bx - CX > 6 || Math.abs(it.ly - it.y) > 2.5) {
        g += `<line x1="${(CX + 4).toFixed(1)}" y1="${it.ly.toFixed(1)}" x2="${(bx - 2).toFixed(1)}" y2="${it.y.toFixed(1)}" stroke="var(--crimson)" stroke-opacity=".42" stroke-width="0.9"/>`;
      }
      g += `<text class="lv-hit" x="${CX.toFixed(1)}" y="${(it.ly + 4).toFixed(1)}" text-anchor="end" fill="var(--crimson)" data-lvpick="${b._pid}" data-tip="${esc(b._tip)}">${esc(kbig(b.value_usd))} ${b.side === 'long' ? 'longs' : 'shorts'}</text>`;
    });
  }

  /* 10. Left Label Lane (Key Daily + Measured Intraday Levels) */
  const levelItems = [
    ...intraLevels.map(x => ({ x, rawY: Yc(x.price), pref: x.above ? -4 : 11, y: Yc(x.price) + (x.above ? -4 : 11), prio: x.kind === 'equal_1h' ? 80 : 72, col: 'var(--good)', tag: (x.kind === 'equal_1h' ? (x.above ? 'EQ 1h H' : 'EQ 1h L') : 'Round') + ' · DRAW' })),
    ...levels.map(x => ({ x, rawY: Yc(x.price), pref: x.above ? -4 : 11, y: Yc(x.price) + (x.above ? -4 : 11), prio: x.finding === 'BREAKS' ? 70 : levelPriority(x), col: x.finding === 'BREAKS' ? 'var(--warn)' : '', tag: shortLevelTag(x.label) + (x.finding === 'BREAKS' ? ' · BREAKS' : '') })),
  ];
  placeLadderLabels(levelItems, top + 12, bot - 6, 15, 20).forEach(it => {
    const x = it.x;
    const tipTxt = `${x.label} · ${axp(x.price)} (${spct(x.dist_frac, 1)}${ok(x.p_touch) ? ', ' + pct(x.p_touch, 0) + ' 7d touch' : ''}) · click to inspect`;
    if (Math.abs(it.ly - (it.rawY + it.pref)) > 2.5) {
      g += `<line x1="${X0}" y1="${it.rawY.toFixed(1)}" x2="${X0 + 6}" y2="${(it.ly - 3).toFixed(1)}" stroke="${it.col || 'var(--muted)'}" stroke-opacity=".65" stroke-width="0.9"/>`;
    }
    g += `<text class="lv-hit" x="${X0 + 8}" y="${it.ly.toFixed(1)}"${it.col ? ` fill="${it.col}"` : ''} data-lvpick="${x._pid}" data-tip="${esc(tipTxt)}">${esc(it.tag)} ${esc(axp(x.price))}${ok(x.p_touch) ? ' · ' + pct(x.p_touch, 0) : ''}</text>`;
  });

  /* 11. Right-of-Canvas Label Lane (NOW, Your Plan, Sweeps, GEX, Pullback Plan) */
  const rightItems = [{ rawY: Yc(price), y: Yc(price) - 5, prio: 200, text: `NOW ${axp(price)}`, color: 'var(--strong)', cls: 'lv-now', pid: null, tip: '' }];
  if (ap) {
    if (ap.stop !== null) rightItems.push({ rawY: Yc(ap.stop), y: Yc(ap.stop) - 4, prio: 165, text: `STOP ${axp(ap.stop)}`, color: 'var(--warn)', cls: '', pid: null, tip: '' });
    if (ap.target !== null) rightItems.push({ rawY: Yc(ap.target), y: Yc(ap.target) - 4, prio: 160, text: `TARGET ${axp(ap.target)}`, color: 'var(--good)', cls: '', pid: null, tip: '' });
  }
  if (sw0 && ok(sw0.stop) && ok(sw0.target)) {
    const spid = regPick({ price: sw0.stop, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep stop`, p_touch: sw0.p_stop_24h, usd: null });
    const tpid = regPick({ price: sw0.target, kind: 'Sweep', label: `${sw0.interval} ${sw0.side} sweep target`, p_touch: null, usd: null });
    rightItems.push(
      { rawY: Yc(sw0.stop), y: Yc(sw0.stop) - 4, prio: 120, text: `${sw0.interval} swp stop ${axp(sw0.stop)}`, color: 'var(--warn)', cls: '', pid: spid, tip: `Sweep tight stop ${axp(sw0.stop)} (${pct(sw0.stop_frac, 2)}) · click to inspect` },
      { rawY: Yc(sw0.target), y: Yc(sw0.target) - 4, prio: 110, text: `${sw0.interval} swp tgt ${axp(sw0.target)}`, color: 'var(--good)', cls: '', pid: tpid, tip: `Sweep target ${axp(sw0.target)} (${num(sw0.r_multiple, 1)}R) · click to inspect` }
    );
  }
  gexMarkers.forEach(q => {
    rightItems.push({ rawY: Yc(q.px), y: Yc(q.px) - 4, prio: 95, text: `${q.tag} ${axp(q.px)}`, color: q.color, cls: '', pid: q._pid, tip: `${q.lbl} ${axp(q.px)} · click to inspect` });
  });
  if (plan) {
    const ep = regPick({ price: plan.limit, kind: 'Plan', label: `Pullback entry (${plan.side})`, p_touch: null, usd: null });
    const sp = regPick({ price: plan.stop, kind: 'Plan', label: `Pullback stop (${plan.side})`, p_touch: null, usd: null });
    const tp = regPick({ price: plan.target, kind: 'Plan', label: `Pullback target (${plan.side})`, p_touch: null, usd: null });
    rightItems.push(
      { rawY: Yc(plan.limit), y: Yc(plan.limit) - 4, prio: 70, text: `plan entry ${axp(plan.limit)}`, color: 'var(--amber)', cls: '', pid: ep, tip: `Daily pullback entry ${axp(plan.limit)} · click to inspect` },
      { rawY: Yc(plan.stop), y: Yc(plan.stop) - 4, prio: 65, text: `plan stop ${axp(plan.stop)}`, color: 'var(--strong)', cls: '', pid: sp, tip: `Daily pullback stop ${axp(plan.stop)} · click to inspect` },
      { rawY: Yc(plan.target), y: Yc(plan.target) - 4, prio: 60, text: `plan tgt ${axp(plan.target)}`, color: 'var(--good)', cls: '', pid: tp, tip: `Daily pullback target ${axp(plan.target)} · click to inspect` }
    );
  }
  const RX_LBL = LX - 16;
  placeLadderLabels(rightItems, top + 12, bot - 6, 15, 11).forEach(it => {
    if (Math.abs(it.ly - (it.rawY - 4)) > 3.5) {
      g += `<line x1="${LX - 12}" y1="${it.rawY.toFixed(1)}" x2="${RX_LBL + 2}" y2="${(it.ly - 3).toFixed(1)}" stroke="${it.color}" stroke-opacity=".65" stroke-width="0.9"/>`;
    }
    const hitAttr = it.pid !== null ? ` data-lvpick="${it.pid}" data-tip="${esc(it.tip)}"` : '';
    const cls = [it.cls, it.pid !== null ? 'lv-hit' : ''].filter(Boolean).join(' ');
    g += `<text${cls ? ` class="${cls}"` : ''} x="${RX_LBL}" y="${it.ly.toFixed(1)}" text-anchor="end" fill="${it.color}"${hitAttr}>${esc(it.text)}</text>`;
  });

  if (!layerOverride) S.levels.pickItems = pickItems;
  const farHtml = gexFar.length
    ? `<div class="lv-pills" style="margin-top:4px"><span class="muted" style="font-size:11px">Outside chart scale:</span>${gexFar.map(q =>
        `<button type="button" class="lv-pill" data-lvraw="${q.px}|GEX|${esc(q.lbl)}">${q.px > price ? '▲' : '▼'} ${esc(q.tag)} ${esc(axp(q.px))} (${spct((q.px - price) / price, 0)})</button>`
      ).join('')}</div>` : '';
  const legParts = [];
  if (L.levels) legParts.push('<span><i style="background:var(--muted)"></i>key level (thick: equal H/L)</span>');
  if (L.range24h && r24) legParts.push('<span><i style="background:var(--blue)"></i>24h 50%/80% vol range</span>');
  if (L.gex && gexMarkers.length) legParts.push('<span><i style="background:var(--good)"></i>GEX call wall</span><span><i style="background:var(--short)"></i>put wall</span><span><i style="background:var(--amber)"></i>gamma flip</span>');
  if (L.walls) legParts.push('<span><i style="background:var(--good)"></i>bid / <i style="background:var(--warn)"></i>ask wall (hollow: 1–3 orders)</span>');
  if (L.pain) legParts.push('<span><i style="background:var(--long)"></i>trapped longs / <i style="background:var(--short)"></i>shorts</span>');
  if (L.liqs) legParts.push('<span><i style="background:var(--crimson)"></i>HL liquidations (solid: cluster)</span>');
  return `<svg class="ladder" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(r.coin)} unified price ladder">${g}</svg>
    ${farHtml}
    <div class="legend" style="margin-top:6px;margin-bottom:0">${legParts.join('')}<span class="muted" style="margin-left:auto">Click any level, wall, or cluster to inspect stop risk</span></div>`;
}
function levelsBento(r) {
  const io = r.intraday_odds, gx = r.gex, pos = r.positioning, mf = r.micro_flow;
  const sws = r.sweeps || [], pl = r.plan;

  /* 1. Session & Noise Floor */
  let t1Cls = '', t1Val = '1h data needed', t1Sub = `ATR ${pct(r.atr_frac, 1)}`;
  if (io && Array.isArray(io.horizons)) {
    const sessShort = String(io.current_session || '').split(' (')[0] || 'Session';
    const h24 = io.horizons.find(h => h.hours === 24) || io.horizons[0];
    t1Cls = ok(io.next_4h_mult) ? (io.next_4h_mult >= 1.2 ? 'warn' : io.next_4h_mult <= 0.9 ? 'good' : 'blue') : 'blue';
    t1Val = `${sessShort} · ${num(io.next_4h_mult, 2)}x`;
    t1Sub = (h24 && ok(h24.stop_20pct_dn))
      ? `24h 20% stop: -${pct(h24.stop_20pct_dn, 1)} / +${pct(h24.stop_20pct_up, 1)}${io.is_weekend_now ? ' · wknd' : ''}`
      : `vol ${num(io.vol_regime_ratio, 2)}x baseline`;
  }

  /* 2. Deribit GEX Regime */
  let t2Cls = '', t2Val = 'Unavailable', t2Sub = 'BTC · ETH · SOL only';
  if (gx) {
    const exp = gx.next_expiry || {};
    const net = gx.net_gex_1pct_usd || 0;
    t2Cls = gx.regime === 'pinning' ? 'good' : gx.regime === 'accelerating' ? 'warn' : 'blue';
    t2Val = gx.regime === 'pinning' ? '+GEX Pinning' : gx.regime === 'accelerating' ? '-GEX Accelerating' : 'Neutral GEX';
    const pinTxt = ok(exp.top_pin_strike) ? ` · Pin ${axp(exp.top_pin_strike)} (${num(exp.hours_to_expiry, 0)}h)` : '';
    t2Sub = `Net ${net >= 0 ? '+' : '-'}${kbig(Math.abs(net))}/1%${pinTxt}`;
  }

  /* 3. HL Positioning */
  const st = (S.levels.status || r.liq || {}).status;
  let t3Cls = '', t3Val = st === 'reading' ? 'Sweeping 1,200…' : 'Pending map', t3Sub = 'Hyperliquid cohorts & HLP';
  if (pos) {
    const divShort = {
      whales_long_active_short: ['Whales L · Active S', 'long'],
      whales_short_active_long: ['Whales S · Active L', 'short'],
      aligned_long: ['Aligned Long', 'long'],
      aligned_short: ['Aligned Short', 'short'],
      balanced: ['Cohorts Balanced', ''],
    };
    const [dTxt, dCls] = divShort[pos.divergence] || ['Cohorts Balanced', ''];
    t3Val = dTxt; t3Cls = dCls;
    const hlp = pos.hlp;
    if (hlp && hlp.side && hlp.side !== 'flat') {
      t3Sub = `HLP ${hlp.side === 'long' ? 'L' : 'S'} ${kbig(Math.abs(hlp.net_usd || 0))}${ok(hlp.oi_share) ? ' (' + pct(hlp.oi_share, 1) + ' OI)' : ''}`;
    } else if (hlp) {
      t3Sub = 'HLP flat';
    } else {
      const wNet = (pos.cohorts && pos.cohorts.whale && pos.cohorts.whale.net_usd) || 0;
      t3Sub = `Whales net ${wNet >= 0 ? 'L' : 'S'} ${kbig(Math.abs(wNet))}`;
    }
    if (r.liq && r.liq.saved) t3Sub += ` · saved ${liqAge(r.liq.age_sec)} ago`;
  }

  /* 4. Intraday Flow */
  let t4Cls = '', t4Val = 'Unavailable', t4Sub = 'No funding snapshot';
  if (mf) {
    const flags = mf.flags || [];
    const warns = flags.filter(f => f.severity === 'warning');
    if (warns.length) {
      t4Cls = 'warn';
      t4Val = `▲ ${warns.length} Trap Flag${warns.length > 1 ? 's' : ''}`;
    } else if (flags.length) {
      t4Cls = 'amber';
      t4Val = `${flags.length} Flow Note${flags.length > 1 ? 's' : ''}`;
    } else {
      t4Cls = 'good';
      t4Val = 'Calm';
    }
    const fBits = [];
    if (ok(mf.funding_apr)) fBits.push(`Fund ${spct(mf.funding_apr, 0)}`);
    if (ok(mf.basis_bps)) fBits.push(`Basis ${mf.basis_bps >= 0 ? '+' : ''}${num(mf.basis_bps, 1)}bp`);
    t4Sub = fBits.join(' · ') || 'No acute trap flagged';
  }

  /* 5. Actionable Now */
  let t5Cls = '', t5Val = 'No Live Setup', t5Sub = 'No sweep · no pullback', simArg = esc(r.coin);
  if (sws.length) {
    const s0 = sws[0];
    t5Cls = s0.side === 'long' ? 'long' : 'short';
    t5Val = `${sws.length} Sweep${sws.length > 1 ? 's' : ''} · ${s0.interval} ${s0.side.toUpperCase()}`;
    t5Sub = `Safe ${ok(s0.max_safe_leverage) ? num(s0.max_safe_leverage, 1) + 'x' : 'n/a'} · ${s0.tier || 'UNTESTED'} 0.5%`;
    const spArg = ok(s0.stop_frac) && s0.stop_frac * 100 <= 20 ? `|${(s0.stop_frac * 100).toFixed(1)}` : '';
    simArg = `${esc(r.coin)}|${esc(s0.side)}${spArg}`;
  } else if (pl) {
    t5Cls = pl.state === 'in_zone' ? 'good' : pl.state === 'waiting' ? 'amber' : '';
    t5Val = `Pullback: ${words(pl.state)}`;
    t5Sub = `${pl.side} · ${pl.tier}${ok(pl.max_safe_leverage) ? ' · ' + num(pl.max_safe_leverage, 1) + 'x' : ''}`;
    if (['waiting', 'in_zone'].includes(pl.state)) {
      const spArg = ok(pl.stop_frac) && pl.stop_frac * 100 <= 20 ? `|${(pl.stop_frac * 100).toFixed(1)}` : '';
      simArg = `${esc(r.coin)}|${esc(pl.side)}${spArg}`;
    }
  }

  return `<div class="c12 lv-bento">
    <div class="lv-kpi ${t1Cls}"><div class="lv-kpi-k"><span>Session &amp; Noise Floor</span><span class="muted">${esc(ioTag(r.intraday_odds))}</span></div><div class="lv-kpi-v">${esc(t1Val)}</div><div class="lv-kpi-s">${esc(t1Sub)}</div></div>
    <div class="lv-kpi ${t2Cls}"><div class="lv-kpi-k"><span>Deribit GEX Regime</span><span class="muted">EST. SIGN</span></div><div class="lv-kpi-v">${esc(t2Val)}</div><div class="lv-kpi-s">${esc(t2Sub)}</div></div>
    <div class="lv-kpi ${t3Cls}"><div class="lv-kpi-k"><span>HL Positioning</span><span class="muted">UNCHECKED</span></div><div class="lv-kpi-v">${esc(t3Val)}</div><div class="lv-kpi-s">${esc(t3Sub)}</div></div>
    <div class="lv-kpi ${t4Cls}"><div class="lv-kpi-k"><span>Intraday Flow</span><span class="muted">PERP/SPOT</span></div><div class="lv-kpi-v">${esc(t4Val)}</div><div class="lv-kpi-s">${esc(t4Sub)}</div></div>
    <div class="lv-kpi ${t5Cls}"><div class="lv-kpi-k"><span>Actionable Now</span><button type="button" class="btn go" style="min-height:22px;padding:1px 8px;font-size:11px" data-sim="${simArg}">Trade Lab</button></div><div class="lv-kpi-v">${esc(t5Val)}</div><div class="lv-kpi-s">${esc(t5Sub)}</div></div>
  </div>`;
}
function levelInspectorCard(r) {
  const pick = S.levels.pick;
  if (!pick || !ok(pick.price)) {
    const qBtns = [];
    const nearLo = (r.levels || []).filter(x => !x.above && x.draw).sort((a, b) => a.dist_atr - b.dist_atr)[0];
    const nearHi = (r.levels || []).filter(x => x.above && x.draw).sort((a, b) => a.dist_atr - b.dist_atr)[0];
    const cw = r.gex && r.gex.call_wall;
    const pw = r.gex && r.gex.put_wall;
    if (nearLo) qBtns.push(`<button type="button" class="btn" data-lvraw="${nearLo.price}|Level|${esc(nearLo.label)}|${ok(nearLo.p_touch) ? nearLo.p_touch : ''}">Low ${esc(axp(nearLo.price))}</button>`);
    if (nearHi) qBtns.push(`<button type="button" class="btn" data-lvraw="${nearHi.price}|Level|${esc(nearHi.label)}|${ok(nearHi.p_touch) ? nearHi.p_touch : ''}">High ${esc(axp(nearHi.price))}</button>`);
    if (pw && ok(pw.px)) qBtns.push(`<button type="button" class="btn" data-lvraw="${pw.px}|GEX|Deribit Put Wall|">Put Wall ${esc(axp(pw.px))}</button>`);
    else if (cw && ok(cw.px)) qBtns.push(`<button type="button" class="btn" data-lvraw="${cw.px}|GEX|Deribit Call Wall|">Call Wall ${esc(axp(cw.px))}</button>`);
    return `<div class="lv-insp-head"><h2>Stop &amp; Level Inspector</h2><span class="lv-pill">click ladder</span></div>
      <p class="muted" style="margin-bottom:8px">Click any level, GEX wall, book wall, pain zone, or liquidation cluster on the price ladder to measure distance, 4h/24h wick-hit risk, and safe leverage.</p>
      ${qBtns.length ? `<div class="lv-acts">${qBtns.join('')}</div>` : ''}`;
  }
  const price = r.price, atr = ok(r.atr) && r.atr > 0 ? r.atr : price * 0.02;
  const distSigned = (pick.price - price) / price, distFrac = Math.abs(distSigned), distAtr = Math.abs(pick.price - price) / atr;
  const side = pick.price < price ? 'long' : pick.price > price ? 'short' : (pick.side || 'long');
  const key = [r.coin, side, Number(pick.price).toPrecision(6)].join('|');
  const cachedApi = S.levels.inspectCache[key];
  const exactP = cachedApi && cachedApi.trade_check && cachedApi.trade_check.p_stop;
  const estP = cachedStopRisk(r, distFrac, side);
  const pSrc = exactP || estP;
  const pTag = exactP ? 'exact 8k-path FHS' : S.levels.inspect.loading && S.levels.inspect.key === key ? 'checking FHS…' : estP ? 'band estimate' : 'unavailable';
  const safeLev = distFrac >= 0.0005 ? estimateSafeLev(distFrac, side, r) : null;
  const p4 = pSrc && ok(pSrc['4']) ? pSrc['4'] : null;
  const p24 = pSrc && ok(pSrc['24']) ? pSrc['24'] : null;
  const riskCls = ok(p24) ? (p24 >= 0.40 ? 'warn' : p24 <= 0.20 ? 'good' : '') : '';
  const stopPct = Math.min(20, Math.max(0.5, distFrac * 100));
  const simArg = distFrac >= 0.0005 ? `${esc(r.coin)}|${esc(side)}|${stopPct.toFixed(2)}` : esc(r.coin);
  const oddsBtn = ['BTC', 'ETH', 'SOL'].includes(r.coin) && distFrac >= 0.0005
    ? `<button type="button" class="btn" data-lvodds="${esc(r.coin)}|${esc(side)}|${pick.price}|">7d Odds</button>` : '';

  return `<div class="lv-insp-head">
      <h2>Stop &amp; Level Inspector</h2>
      <div class="lv-acts"><span class="lv-pill info">${esc(pick.kind || 'Level')}</span><button type="button" class="btn" style="min-height:24px;padding:1px 7px" data-lvclear="1" title="Clear selection">✕</button></div>
    </div>
    <div style="font-size:12.5px;margin-bottom:4px"><b style="color:var(--strong)">${esc(pick.label || 'Selected price')}</b> · <span class="mono" style="color:var(--amber);font-weight:700">${esc(px(pick.price))}</span></div>
    <div class="lv-insp-grid">
      <div class="lv-insp-cell"><span>Distance from NOW</span><b>${spct(distSigned, 2)} (${num(distAtr, 2)} ATR)</b></div>
      <div class="lv-insp-cell"><span>Stop role &amp; max safe lev</span><b class="${safeLev ? '' : 'liq'}">${esc(side)} stop · ${safeLev ? num(safeLev, 1) + 'x (3 stops)' : 'none (&lt;1x)'}</b></div>
      <div class="lv-insp-cell"><span>4h / 24h wick-hit risk</span><b class="${riskCls}">${ok(p4) ? pct(p4, 0) : na} / ${ok(p24) ? pct(p24, 0) : na}</b></div>
      <div class="lv-insp-cell"><span>${ok(pick.p_touch) ? '7d touch (Odds)' : ok(pick.usd) ? 'Size at level' : 'Risk source'}</span><b>${ok(pick.p_touch) ? pct(pick.p_touch, 0) : ok(pick.usd) ? esc(kbig(pick.usd)) : esc(pTag)}</b></div>
    </div>
    <p class="muted" style="font-size:11.5px;margin-bottom:8px">${ok(p24) ? (p24 >= 0.40 ? 'Inside ordinary 24h wick noise' : p24 <= 0.20 ? 'Outside 20%-noise 24h wick floor' : 'Moderate 24h wick-touch risk') + ` (${esc(pTag)} · ${esc(ioWord(r.intraday_odds))}).` : 'Pick a level away from NOW to inspect stop odds.'}</p>
    <div class="lv-acts"><button type="button" class="btn" data-lvplanpick="stop" title="Shift+S">Use as stop</button><button type="button" class="btn" data-lvplanpick="target" title="Shift+T">Use as target</button><button type="button" class="btn go" data-sim="${simArg}">Test in Trade Lab</button>${oddsBtn}</div>`;
}
/* ── Trade card: target before stop vs geometry and the fee break-even (paper only) ── */
/* Session odds verdict (docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md), read from the model's own evidence field */
const ioGrade = io => (io && io.evidence && io.evidence.grade) || 'UNCHECKED';
const ioWord = io => ioGrade(io) === 'FAILED' ? 'failed check: too narrow' : ioGrade(io).toLowerCase();
const ioTag = io => ioGrade(io) === 'FAILED' ? 'FAILED · TOO NARROW' : ioGrade(io);
/* The 15m sweep-and-reclaim rule's measured grade: from the sweep rows, else the screen's report cards */
const swTier = list => (Array.isArray(list) && list[0] && list[0].tier) || (S.levels.result && S.levels.result.cards && S.levels.result.cards.sweep_reclaim && S.levels.result.cards.sweep_reclaim.grade) || 'UNTESTED';
/* A line's pill says what was found: DRAW (reached more often: green), BREAKS (a warning for stops), or the grade */
const gradePill = (g, f) => f === 'BREAKS' ? `<span class="tier SPECULATIVE" title="${esc(g || '')}: breaks through more often than other prices">BREAKS</span>`
  : f === 'DRAW' ? `<span class="tier LEAD" title="${esc(g || '')}: reached more often than other prices">DRAW</span>`
  : `<span class="tier ${['LEAD', 'VALIDATED'].includes(g) ? 'LEAD' : 'NONE'}">${esc(g || 'UNTESTED')}</span>`;
const gradeRank = (g, f) => f === 'DRAW' ? 0 : f === 'BREAKS' ? 1 : ({ VALIDATED: 0, LEAD: 1, 'NO DIFFERENCE': 2, FAILED: 3 })[g] ?? 4;
function planLines(r) {
  const out = [
    ...(r.intraday_levels || []).filter(x => ok(x.price)).map(x => ({ price: x.price, label: x.label || 'level', grade: x.grade || 'LEAD', finding: x.finding || 'DRAW', key: x.card_key || '', dist: Math.abs(x.price - r.price) / r.price })),
    ...(r.levels || []).filter(x => ok(x.price)).map(x => ({ price: x.price, label: x.label || 'level', grade: x.grade || 'UNTESTED', finding: x.finding || '', key: x.card_key || '', dist: Math.abs(x.price - r.price) / r.price })),
  ];
  const m = r.liq && r.liq.map;
  if (m && Array.isArray(m.clusters)) m.clusters.filter(c => ok(c.px)).forEach(c => out.push({ price: c.px, label: `HL ${c.side} liqs ${kbig(c.value_usd)}`, grade: 'UNTESTED', finding: '', key: 'line:hl_liq', dist: Math.abs(c.px - r.price) / r.price }));
  return out.sort((a, b) => gradeRank(a.grade, a.finding) - gradeRank(b.grade, b.finding) || a.dist - b.dist).slice(0, 12);
}
function syncChartOverlays() {
  const r = S.levels.result;
  if (S.tab !== 'levels' || !r) return;
  const rib = $('lv-plan-rib'); if (rib) rib.innerHTML = lvChartPlanRibbon(r);
  const bar = $('lv-pick-bar'); if (bar) bar.innerHTML = lvChartPickBar(r);
  const leg = $('lv-chart-leg'); if (leg) leg.innerHTML = lvChartLegend(r);
  const cr = $('lv-chart-read'); if (cr) cr.innerHTML = lvChartReadHtml(S.levels);
  if (S.levels.view === 'chart') mountLevelsChart();
  else { const lw = $('lv-ladder-wrap'); if (lw) lw.innerHTML = ladderSvg(r); }
}
function setPlanLine(role, price, cardKey) {
  const p = S.levels.plan;
  if (!['entry', 'stop', 'target'].includes(role) || !ok(+price)) return;
  p[role] = String(price);
  if (role === 'stop') p.ctx = cardKey || '';
  else if (role === 'target') p.tctx = cardKey || '';
  S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function clearPlan() {
  const p = S.levels.plan;
  Object.assign(p, { entry: '', stop: '', target: '', ctx: '', tctx: '' });
  S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function autoCheckPlanIfReady() {
  const ap = activePlanState(S.levels.result);
  if (ap && ap.validPair) runPlanCard();
}
function planKey(e) {
  const pick = S.levels.pick;
  if (!pick || !ok(pick.price)) return;
  e.preventDefault();
  setPlanLine(e.key === 'S' ? 'stop' : 'target', pick.price, pick.card_key || '');
}
function planResultHtml(c) {
  const g = c.geometry || {}, nl = c.no_lean || {}, be = c.break_even || {}, m = c.measured || {}, s = c.size || {}, i = c.inputs || {}, pv = c.provenance || {};
  const nlTxt = nl.available ? `target ${pct(nl.p_target, 0)} · stop ${pct(nl.p_stop, 0)} · neither ${pct(nl.p_neither, 0)}` : esc(nl.reason || 'unavailable');
  const ev = nl.available && ok(nl.expected_r) ? `<span class="${nl.expected_r >= 0 ? 'good' : 'bad'}">${nl.expected_r >= 0 ? '+' : ''}${num(nl.expected_r, 2)}R</span>` : na;
  const liq = ok(s.safe_leverage) && s.safe_leverage >= 1 ? `up to ${num(s.safe_leverage, 1)}x isolated keeps liquidation 3 stops away${ok(s.liq_px_at_safe) ? ' (' + axp(s.liq_px_at_safe) + ')' : ''}` : 'stop too wide for a 3-stop liquidation buffer at 1x';
  const when = ok(pv.as_of_ms) ? new Date(pv.as_of_ms).toISOString().slice(0, 16).replace('T', ' ') + ' UTC' : '';
  const stopPct = ok(g.stop_dist) ? (g.stop_dist * 100).toFixed(2) : '';
  const activeRead = lvActiveChartRead(S.levels);
  const stanceTxt = activeRead && activeRead.stance ? `${activeRead.interval_label || (S.levels.iv || '1d').toUpperCase()} · ${activeRead.stance}` : '';
  const stanceTone = activeRead && activeRead.stance_tone ? String(activeRead.stance_tone).replace(/[^a-z]/g, '') : 'info';
  const thesisVal = S.levels.plan.thesis || '';
  const setupVal = S.levels.plan.setup || '';
  const thesisBox = `<div class="thesis-lock">
      <div class="thesis-lock-head">
        <span>Pre-Trade Thesis Lock (optional)</span>
        <span class="thesis-lock-meta">${stanceTxt ? `<span class="cr-stance tone-${stanceTone}" title="Auto-attached from active Chart Read">${esc(stanceTxt)}</span>` : '<span class="muted">Chart Read stance attaches when loaded</span>'}</span>
      </div>
      <div class="thesis-lock-row">
        <input id="pl-thesis" data-planmeta="thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (e.g. reclaim PDL into equal-1h highs draw)" value="${esc(thesisVal)}"/>
        <select id="pl-setup" data-planmeta="setup" aria-label="Setup tag">${PLAN_SETUP_TAGS.map(([k, lbl]) => `<option value="${esc(k)}" ${setupVal === k ? 'selected' : ''}>${esc(lbl)}</option>`).join('')}</select>
      </div>
    </div>`;
  return `<div class="lv-insp-grid">
      <div class="lv-insp-cell"><span>Geometry (no lean)</span><b>${pct(g.p_target_no_lean, 0)} target first</b></div>
      <div class="lv-insp-cell"><span>Break-even after fees</span><b>${pct(be.win_share, 0)} (fees ${num(be.cost_r, 2)}R)</b></div>
      <div class="lv-insp-cell"><span>No-lean odds${nl.available ? ' · ' + esc(nl.hours) + 'h · ' + esc(nl.grade || '') : ''}</span><b>${nlTxt}</b></div>
      <div class="lv-insp-cell"><span>Expected R with no edge</span><b>${ev}</b></div>
    </div>
    <p style="font-size:12px;margin:6px 0"><span class="muted">Stop line:</span> ${gradePill(m.grade, m.finding)} <span class="muted">${esc(m.sentence || '')}</span></p>
    ${c.measured_target ? `<p style="font-size:12px;margin:0 0 6px"><span class="muted">Target line:</span> ${gradePill(c.measured_target.grade, c.measured_target.finding)} <span class="muted">${esc(c.measured_target.label || '')}</span></p>` : ''}
    <p style="font-size:12px;margin:0 0 6px">Size: risk <b>${usd(s.risk_usd)}</b> (${num(s.risk_pct, 2)}%${s.risk_capped ? ', capped: untested' : ''}) · position <b>${usd(s.notional_usd)}</b> = ${num(s.account_multiple, 2)}x account · ${esc(liq)}.</p>
    <p style="font-size:12.5px;margin:0 0 6px"><b>${esc(c.verdict || '')}</b></p>
    <p class="muted" style="font-size:11px;margin:0 0 6px">${esc(pv.fees || '')}; excludes ${esc(pv.excluded || '')}. Seed ${esc(pv.seed)} · ${esc(pv.n_paths)} paths · ${esc(when)}. Paper only.</p>
    ${thesisBox}
    <div class="lv-acts"><button type="button" class="btn go" data-planlog="1">${S.levels.planLogged ? 'Logged ✓' : 'Log paper plan'}</button>${S.levels.planLogged ? '<button type="button" class="btn" data-openjournal="1">View in Book →</button>' : ''}<button type="button" class="btn" data-planexport="json">Export JSON</button><button type="button" class="btn" data-planexport="csv">Export CSV</button><button type="button" class="btn" data-sim="${esc(i.coin)}|${esc(i.side)}|${stopPct}">Open in Trade Lab</button></div>`;
}
function planBox(r) {
  const p = S.levels.plan;
  if (p.coin !== r.coin) { Object.assign(p, { coin: r.coin, entry: '', stop: '', target: '', ctx: '', tctx: '', thesis: '', setup: '' }); S.levels.planRes = null; S.levels.planErr = ''; }
  if (S.levels.suggest.coin && S.levels.suggest.coin !== r.coin) S.levels.suggest = { coin: '', result: null, loading: false, error: '' };
  const rows = planLines(r).map(x => `<div class="lv-pl-row"><span class="mono">${esc(axp(x.price))}</span><span class="lv-pl-lbl" title="${esc(x.label)}">${esc(x.label)}</span>${gradePill(x.grade, x.finding)}<span class="muted">${pct(x.dist, 1)}</span><button type="button" class="btn" data-lvplan="stop|${x.price}|${esc(x.key)}">Stop</button><button type="button" class="btn" data-lvplan="target|${x.price}|${esc(x.key)}">Target</button></div>`).join('');
  const field = (name, label, ph) => `<label>${label}<input name="${name}" inputmode="decimal" autocomplete="off" value="${esc(p[name] ?? '')}" placeholder="${esc(ph)}"/></label>`;
  const res = S.levels.planRes;
  const pTot = S.plans && S.plans.data && Array.isArray(S.plans.data.plans) ? S.plans.data.plans.length : null;
  const jLbl = pTot !== null ? `Journal (${pTot}) →` : 'Plan journal →';
  return `<div class="lv-insp-head"><h2>Trade card · target before stop</h2><div class="lv-acts"><button type="button" class="btn" data-plansuggest="1" title="Place a long and a short plan by what history measured about lines">Suggest plans</button><button type="button" class="btn" data-openjournal="1" title="View logged paper plans, calibration &amp; MAE/MFE forensics in Tab 5 Book">${jLbl}</button><span class="lv-pill">paper only</span></div></div>
    ${suggestHtml()}
    <p class="muted" style="font-size:11.5px;margin:0 0 6px">Set a stop and a target from the lines (or type them; Shift+S / Shift+T use the clicked ladder line). The card shows the no-edge odds, the fee break-even and what history measured for this kind of line.</p>
    <div class="lv-pl-h">Lines by evidence</div><div class="lv-pl-list">${rows || '<p class="muted">No lines within reach.</p>'}</div>
    <form id="f-plan" class="lv-pl-form">${field('entry', 'Entry', 'live ' + axp(r.price))}${field('stop', 'Stop', 'price')}${field('target', 'Target', 'price')}${field('hold', 'Hold (h)', '72')}${field('risk', 'Risk %', 'profile')}<button class="btn go">Check odds</button></form>
    ${S.levels.planErr ? `<div class="notice bad">${esc(S.levels.planErr)}</div>` : ''}
    ${S.levels.planLoading ? '<p class="muted" role="status">Simulating paths…</p>' : res ? planResultHtml(res) : ''}`;
}
/* Suggested plans: placement from measured line behaviour (both sides; never a forecast) */
function suggestHtml() {
  const sg = S.levels.suggest;
  if (sg.loading) return '<p class="muted" role="status">Placing plans from the measured lines…</p>';
  if (sg.error) return `<div class="notice bad">${esc(sg.error)}</div>`;
  const res = sg.result; if (!res) return '';
  const row = side => {
    const g = res[side] || {};
    if (!g.card) return `<div class="lv-sg-row"><b>${side === 'long' ? 'Long' : 'Short'}</b> <span class="muted">${esc(g.reason || 'No plan.')}</span></div>`;
    const sgg = g.suggestion, c = g.card, be = c.break_even || {}, geo = c.geometry || {};
    const moved = ok(sgg.stop_moved_past) ? ` <span class="muted">(past yesterday's ${side === 'long' ? 'low' : 'high'})</span>` : '';
    return `<div class="lv-sg-row"><b>${side === 'long' ? 'Long' : 'Short'}</b> <span class="mono">stop ${esc(axp(sgg.stop))}${moved} · target ${esc(axp(sgg.target))}</span> ${gradePill('LEAD', 'DRAW')} <span class="muted">${esc(sgg.target_label)} · ${num(sgg.reward_r, 1)}R · geometry ${pct(geo.p_target_no_lean, 0)} · break-even ${pct(be.win_share, 0)}</span> <button type="button" class="btn go" data-planuse="${side}">Use</button></div>`;
  };
  return `<div class="lv-sg"><div class="lv-pl-h">Suggested plans</div>${row('long')}${row('short')}
    <details class="lv-sg-rules"><summary class="muted">How they were placed</summary><ul>${(res.rules || []).map(t => `<li>${esc(t)}</li>`).join('')}</ul></details></div>`;
}
async function runSuggest() {
  const o = S.levels, r = o.result; if (!r) return;
  o.suggest = { coin: r.coin, result: null, loading: true, error: '' }; paintPlan();
  const hold = o.plan.hold !== '' && ok(+o.plan.hold) ? o.plan.hold : '72';
  try { const res = await api('suggest/' + encodeURIComponent(r.coin) + '?hold=' + encodeURIComponent(hold)); if (o.suggest.coin === r.coin) o.suggest = { coin: r.coin, result: res, loading: false, error: '' }; }
  catch (err) { o.suggest = { coin: r.coin, result: null, loading: false, error: err.message }; }
  paintPlan();
}
function useSuggested(side) {
  const g = ((S.levels.suggest || {}).result || {})[side];
  if (!g || !g.card) return;
  const sgg = g.suggestion;
  Object.assign(S.levels.plan, { entry: '', stop: String(sgg.stop), target: String(sgg.target), ctx: sgg.stop_key || '', tctx: sgg.target_key || '' });
  S.levels.planRes = g.card; S.levels.planErr = ''; S.levels.planLogged = false;
  paintPlan();
}
function planCsv(c) {
  const i = c.inputs || {}, g = c.geometry || {}, nl = c.no_lean || {}, be = c.break_even || {}, s = c.size || {}, m = c.measured || {}, pv = c.provenance || {};
  const cols = [['coin', i.coin], ['side', i.side], ['entry', i.entry], ['stop', i.stop], ['target', i.target], ['hold_hours', i.hold_hours],
    ['reward_r', g.reward_r], ['p_target_geometry', g.p_target_no_lean], ['p_target_no_lean', nl.p_target], ['p_stop_no_lean', nl.p_stop],
    ['p_neither_no_lean', nl.p_neither], ['break_even_win_share', be.win_share], ['cost_r', be.cost_r], ['expected_r_no_edge', nl.expected_r],
    ['measured_grade', m.grade], ['measured_study', m.study], ['risk_usd', s.risk_usd], ['notional_usd', s.notional_usd],
    ['account_multiple', s.account_multiple], ['safe_leverage', s.safe_leverage], ['seed', pv.seed], ['as_of_ms', pv.as_of_ms]];
  const cell = v => v === null || v === undefined ? '' : /[",\n]/.test(String(v)) ? '"' + String(v).replace(/"/g, '""') + '"' : String(v);
  return cols.map(x => x[0]).join(',') + '\n' + cols.map(x => cell(x[1])).join(',');
}
function planExport(kind) {
  const c = S.levels.planRes; if (!c) return;
  const body = kind === 'csv' ? planCsv(c) : JSON.stringify(c, null, 2);
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([body], { type: kind === 'csv' ? 'text/csv' : 'application/json' }));
  a.download = `plan_${(c.inputs || {}).coin || 'coin'}_${(c.provenance || {}).as_of_ms || ''}.${kind === 'csv' ? 'csv' : 'json'}`;
  document.body.appendChild(a); a.click(); a.remove();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
function paintPlan() {
  const el = $('lv-plan');
  if (S.tab === 'levels' && el && S.levels.result) el.innerHTML = planBox(S.levels.result);
  syncChartOverlays();
}
async function runPlanCard() {
  const o = S.levels, p = o.plan, r = o.result; if (!r) return;
  if (p.stop === '' || p.target === '' || !ok(+p.stop) || !ok(+p.target)) { o.planErr = 'Pick a stop and a target (click a line or type a price).'; o.planRes = null; paintPlan(); return; }
  const entry = p.entry !== '' && ok(+p.entry) ? +p.entry : r.price;
  const qs = new URLSearchParams({ side: +p.stop < entry ? 'long' : 'short', stop: p.stop, target: p.target });
  if (p.entry !== '') qs.set('entry', p.entry);
  if (p.hold !== '') qs.set('hold', p.hold);
  if (p.risk !== '') qs.set('risk', p.risk);
  if (p.ctx) qs.set('context', p.ctx);
  if (p.tctx) qs.set('target_context', p.tctx);
  const seq = ++o.planSeq; o.planLoading = true; o.planErr = ''; o.planLogged = false; paintPlan();
  try { const res = await api('plan-card/' + encodeURIComponent(r.coin) + '?' + qs.toString()); if (seq !== o.planSeq) return; o.planRes = res; }
  catch (err) { if (seq !== o.planSeq) return; o.planRes = null; o.planErr = err.message; }
  o.planLoading = false; paintPlan();
}
async function planLog() {
  const c = S.levels.planRes; if (!c || S.levels.planLogged) return;
  const activeRead = lvActiveChartRead(S.levels);
  const body = {
    card: c,
    thesis_note: String(S.levels.plan.thesis || '').trim(),
    setup_tag: String(S.levels.plan.setup || '').trim(),
    chart_read_stance: activeRead && activeRead.stance ? String(activeRead.stance) : '',
    chart_read_interval: activeRead && activeRead.interval ? String(activeRead.interval) : String(S.levels.iv || ''),
  };
  try {
    await api('plans/log', body);
    S.levels.planLogged = true;
    showHudToast('Paper plan logged to journal', 'good');
    loadPlans(true);
  } catch (err) { S.levels.planErr = err.message; }
  paintPlan();
}
async function fetchInspectOdds(coin, side, stopPx) {
  const r = S.levels.result;
  if (!r || !ok(stopPx) || !ok(r.price) || Math.abs(stopPx - r.price) / r.price < 0.0005) return;
  const key = `${coin}|${side}|${Number(stopPx).toPrecision(6)}`;
  if (S.levels.inspectCache[key]) return;
  const seq = ++S.levels.inspect.seq;
  S.levels.inspect = { key, loading: true, data: null, error: '', seq };
  const upd = () => {
    const el = $('lv-inspector'); if (S.tab === 'levels' && el && S.levels.result) el.innerHTML = levelInspectorCard(S.levels.result);
    const bar = $('lv-pick-bar'); if (S.tab === 'levels' && bar && S.levels.result) bar.innerHTML = lvChartPickBar(S.levels.result);
  };
  upd();
  try {
    const res = await api('intraday-odds/' + encodeURIComponent(coin) + '?side=' + encodeURIComponent(side) + '&stop_px=' + encodeURIComponent(stopPx));
    if (seq !== S.levels.inspect.seq) return;
    S.levels.inspectCache[key] = res;
    S.levels.inspect = { key, loading: false, data: res, error: '', seq };
  } catch (err) {
    if (seq !== S.levels.inspect.seq) return;
    S.levels.inspect = { key, loading: false, data: null, error: err.message, seq };
  }
  upd();
}
function selectLadderLevel(item) {
  const r = S.levels.result;
  if (!r || !item || !ok(item.price) || item.price <= 0) return;
  const side = item.price < r.price ? 'long' : item.price > r.price ? 'short' : (item.side || 'long');
  S.levels.pick = { ...item, side };
  syncChartOverlays();
  const el = $('lv-inspector'); if (S.tab === 'levels' && el) el.innerHTML = levelInspectorCard(r);
  fetchInspectOdds(r.coin, side, item.price);
}
/* Age of the held account read, e.g. "45m" or "3.2h" */
function liqAge(sec) { return !ok(sec) ? '' : sec < 3600 ? Math.max(1, Math.round(sec / 60)) + 'm' : (sec / 3600).toFixed(1) + 'h'; }
/* A read loaded from disk after a restart: shown with its age until a fresh read replaces it */
function liqSavedNote(l) { return l && l.map && l.saved ? ` Showing the saved read from ${liqAge(l.age_sec)} ago.` : ''; }
function liqStatus(r) {
  const l = r.liq || {}, st = S.levels.status || l;
  if (st.status === 'reading') {
    const [d, t] = st.progress || [0, 0];
    return `<p class="muted scanning" style="margin:6px 0 0;font-size:12px" role="status">Reading Hyperliquid accounts for the liquidation map: ${d} of ${t || '…'} (about four minutes, at most once every 30).${l.map ? (l.saved ? liqSavedNote(l) : ' Showing previous read.') : ''}</p>${t ? `<div class="lv-prog"><i style="width:${(d / t * 100).toFixed(0)}%"></i></div>` : ''}`;
  }
  if (st.status === 'failed' || l.status === 'failed') return `<p class="liq" style="margin:6px 0 0;font-size:12px">Liquidation map unavailable: ${esc(st.error || l.error || 'unknown error')}.${liqSavedNote(l)} <button class="btn" data-lvmap="1">Try again</button></p>`;
  if (l.map) {
    const m = l.map, wi = m.within_usd || {};
    const sideSplit = (ok(wi.long) || ok(wi.short)) ? ` Within 6 ATR: <b>${esc(kbig(wi.long || 0))}</b> longs below · <b>${esc(kbig(wi.short || 0))}</b> shorts above.` : '';
    return `<p class="muted" style="margin:6px 0 0;font-size:12px">HL map: ${l.accounts_read}/${l.accounts} accounts${ok(l.age_sec) ? ' (' + (l.saved ? 'saved, ' : '') + liqAge(l.age_sec) + ' old)' : ''},${pct(m.coverage, 0)} of ${esc(r.coin)} OI.${sideSplit} Cluster &ge; ${esc(kbig(m.cluster_floor_usd))}. CEX invisible. <button class="btn" style="min-height:24px;padding:1px 8px;font-size:11.5px" data-lvmap="1">Re-read</button></p>`;
  }
  return '';
}
function planCard(r) {
  const p = r.plan, lean = r.lean || {};
  if (!lean.side) return `<p class="muted">No lean: 28-day return and 100-day average disagree, so there is no daily pullback plan.</p>`;
  if (!p) return `<p class="muted">Lean <span class="lean-${esc(lean.side)}">${esc(lean.side)}</span>, but no fresh leg &ge; 3 ATR in the last 10 days.</p>`;
  const rows = [
    ['Lean / Leg', `<span class="lean-${esc(p.side)}">${esc(p.side)}</span> (${spct(lean.ret28, 1)}) · ${num(p.height_atr, 1)} ATR`],
    ['State', words(p.state)],
    ['Entry / Stop', `${axp(p.limit)} / ${axp(p.stop)} (${pct(p.stop_frac, 1)})`],
    ['Target', `${axp(p.target)} (${num(p.r_multiple, 1)}R)`],
  ];
  if (ok(p.p_target_first)) {
    rows.push(['Target / Stop 1st', `${pct(p.p_target_first, 0)} / ${pct(p.p_stop_first, 0)} <span class="muted">(BE ${pct(p.fair_win_rate, 0)})</span>`]);
  }
  rows.push([`Size (${num(p.risk_pct, 2)}% risk)`, `${kbig(p.notional_usd)} · ${num(p.account_leverage, 2)}x eq`]);
  rows.push(['Max safe lev (3 stops)', ok(p.max_safe_leverage) ? `up to ${num(p.max_safe_leverage, 1)}x${p.sizable ? '' : ' <span class="liq">(cut risk)</span>'}` : '<span class="liq">none</span>']);
  const stopArg = ok(p.stop_frac) && p.stop_frac * 100 <= 20 ? `|${(p.stop_frac * 100).toFixed(1)}` : '';
  const acts = [];
  if (['waiting', 'in_zone'].includes(p.state)) {
    acts.push(`<button class="btn go" data-sim="${esc(r.coin)}|${esc(p.side)}${stopArg}">Test in Trade Lab</button>`);
    if (['BTC', 'ETH', 'SOL'].includes(r.coin)) acts.push(`<button class="btn" data-lvodds="${esc(r.coin)}|${esc(p.side)}|${p.stop}|${p.target}">7d Odds</button>`);
  }
  return `<div class="lv-pills" style="margin-top:0">${tier(p.tier)}<span class="lv-pill">${esc(words(p.state))}</span></div>
    <dl>${rows.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${b}</dd>`).join('')}</dl>
    <p class="muted" style="margin-top:6px;font-size:11.5px">${esc(p.tier_text)}</p>
    ${acts.length ? `<div class="lv-acts" style="margin-top:8px">${acts.join('')}</div>` : ''}`;
}
function positioningBarsSvg(pos) {
  const c = pos.cohorts || {}, w = c.whale || {}, a = c.active || {}, hlp = pos.hlp;
  const rows = [];
  const levStr = row => (ok(row.avg_leverage_long) && ok(row.avg_leverage_short))
    ? `lev ${num(row.avg_leverage_long, 1)}x/${num(row.avg_leverage_short, 1)}x`
    : ok(row.avg_leverage_long || row.avg_leverage_short) ? `lev ${num(row.avg_leverage_long || row.avg_leverage_short, 1)}x` : '';
  for (const [lbl, row] of [['Whales (top 300 eq)', w], ['Active (top 900 vol)', a]]) {
    if (!ok(row.gross_usd) || row.gross_usd <= 0) continue;
    const uw = (row.long_underwater_usd || 0) + (row.short_underwater_usd || 0);
    rows.push({
      lbl, longUsd: row.long_usd || 0, shortUsd: row.short_usd || 0, gross: row.gross_usd,
      net: row.net_usd || 0, metaR: levStr(row), subR: uw > 0 ? `underwater ${kbig(uw)}` : 'underwater $0',
      tip: `${lbl}: Long ${kbig(row.long_usd || 0)} (${pct((row.long_usd || 0) / row.gross_usd, 0)}) vs Short ${kbig(row.short_usd || 0)} · Net ${(row.net_usd || 0) >= 0 ? 'L' : 'S'} ${kbig(Math.abs(row.net_usd || 0))} · Underwater ${kbig(uw)}`
    });
  }
  if (hlp && ((hlp.long_usd || 0) > 0 || (hlp.short_usd || 0) > 0 || hlp.vaults_read > 0)) {
    const gr = (hlp.long_usd || 0) + (hlp.short_usd || 0);
    if (gr > 0) {
      const oiNote = ok(hlp.oi_share) ? `${pct(hlp.oi_share, 1)} OI` : 'vault';
      const pnlTxt = ok(hlp.unrealized_pnl) ? `uPnL ${susd(hlp.unrealized_pnl, 0)}` : 'protocol vault';
      rows.push({
        lbl: 'HLP Protocol Vault', longUsd: hlp.long_usd || 0, shortUsd: hlp.short_usd || 0, gross: gr,
        net: hlp.net_usd || 0, metaR: oiNote, subR: pnlTxt,
        tip: `HLP Vault (${hlp.vaults_read || 0} sub-vaults): Long ${kbig(hlp.long_usd || 0)} vs Short ${kbig(hlp.short_usd || 0)} · Net ${(hlp.net_usd || 0) >= 0 ? 'L' : 'S'} ${kbig(Math.abs(hlp.net_usd || 0))} · ${pnlTxt}`
      });
    }
  }
  if (!rows.length) return '<p class="muted">No sampled positions in this coin.</p>';
  const W = 420, rowH = 54, H = rows.length * rowH + 6, bx = 2, bw = W - 4, bh = 12;
  let g = '';
  rows.forEach((row, idx) => {
    const y0 = idx * rowH + 4;
    const lFrac = Math.max(0, Math.min(1, row.longUsd / row.gross));
    const lW = lFrac * bw, sW = bw - lW;
    const netCol = row.net >= 0 ? 'var(--long)' : 'var(--short)';
    const netTxt = `Net ${row.net >= 0 ? 'L' : 'S'} ${kbig(Math.abs(row.net))}`;
    g += `<g data-tip="${esc(row.tip)}">` +
      `<text x="${bx}" y="${y0 + 11}" style="fill:var(--strong);font-weight:700">${esc(row.lbl)}</text>` +
      `<text x="${W - 2}" y="${y0 + 11}" text-anchor="end" style="fill:${netCol};font-weight:700">${esc(netTxt)}${row.metaR ? ' · ' + esc(row.metaR) : ''}</text>` +
      `<rect x="${bx}" y="${y0 + 17}" width="${bw}" height="${bh}" rx="3" fill="var(--bg)" stroke="var(--line)" stroke-width="0.8"/>` +
      (lW > 0.5 ? `<rect x="${bx}" y="${y0 + 17}" width="${lW.toFixed(1)}" height="${bh}" rx="3" fill="var(--long)" fill-opacity=".86"/>` : '') +
      (sW > 0.5 ? `<rect x="${(bx + lW).toFixed(1)}" y="${y0 + 17}" width="${sW.toFixed(1)}" height="${bh}" rx="2" fill="var(--short)" fill-opacity=".86"/>` : '') +
      `<line x1="${(bx + bw / 2).toFixed(1)}" x2="${(bx + bw / 2).toFixed(1)}" y1="${y0 + 15}" y2="${y0 + 17 + bh + 2}" stroke="var(--strong)" stroke-opacity=".75" stroke-width="1.2"/>` +
      `<text x="${bx}" y="${y0 + 42}" style="fill:var(--long)">L ${pct(lFrac, 0)} (${esc(kbig(row.longUsd))})</text>` +
      `<text x="${(bx + bw / 2).toFixed(1)}" y="${y0 + 42}" text-anchor="middle" style="fill:var(--short)">S ${pct(1 - lFrac, 0)} (${esc(kbig(row.shortUsd))})</text>` +
      `<text x="${W - 2}" y="${y0 + 42}" text-anchor="end" style="fill:var(--muted)">${esc(row.subR)}</text>` +
      `<rect x="0" y="${y0}" width="${W}" height="${rowH - 2}" fill="transparent"/></g>`;
  });
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Hyperliquid cohort long versus short tug of war">${g}</svg>`;
}
function positioningCard(r) {
  const pos = r.positioning, st = (S.levels.status || r.liq || {}).status;
  if (!pos) {
    if (st === 'reading') return '<p class="muted scanning">Waiting for the Hyperliquid account sweep to populate cohorts, underwater entries and HLP inventory…</p>';
    return '<p class="muted">Hyperliquid positioning appears once the 1,200-account map finishes reading.</p>';
  }
  const savedNote = r.liq && r.liq.saved ? `<p class="muted" style="margin:0 0 6px;font-size:12px">Saved read from ${esc(liqAge(r.liq.age_sec))} ago${st === 'reading' ? '; a fresh read is running' : ''}. Positions may have moved since.</p>` : '';
  const divMap = {
    whales_long_active_short: ['Whales long · Active short', 'ok'],
    whales_short_active_long: ['Whales short · Active long', 'warn'],
    aligned_long: ['Whales + Active aligned long', 'ok'],
    aligned_short: ['Whales + Active aligned short', 'warn'],
    balanced: ['Cohorts balanced', ''],
  };
  const [divTxt, divCls] = divMap[pos.divergence] || ['Cohorts balanced', ''];
  const pzs = pos.pain_zones || [];
  const painHtml = pzs.length
    ? `<div style="margin-top:8px"><div class="muted" style="font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.03em">Trapped underwater entries (click to inspect)</div><div class="lv-pain-chips">${pzs.map(z => {
        const col = z.side === 'long' ? 'var(--long)' : 'var(--short)';
        const lbl = `Trapped ${z.side === 'long' ? 'longs' : 'shorts'}`;
        const tipTxt = `${kbig(z.value_usd)} underwater ${z.side === 'long' ? 'longs (breakeven supply above)' : 'shorts (breakeven cover below)'} near ${axp(z.px)} (${spct(z.dist_frac, 1)}${ok(z.p_touch) ? ', ' + pct(z.p_touch, 0) + ' 7d touch' : ''})`;
        return `<button type="button" class="lv-pain-chip" data-lvraw="${z.px}|Pain|${esc(lbl)}|${ok(z.p_touch) ? z.p_touch : ''}|${z.value_usd}" data-tip="${esc(tipTxt)}"><i class="lv-pain-dot" style="background:${col}"></i><b>${esc(kbig(z.value_usd))}</b><span>${z.side === 'long' ? 'L' : 'S'} @ ${esc(axp(z.px))}</span><span class="muted">${spct(z.dist_frac, 1)}</span></button>`;
      }).join('')}</div></div>`
    : '<p class="muted" style="margin-top:8px;font-size:12px">No concentrated trapped-entry cluster within 6 ATR.</p>';
  return `${savedNote}<div class="lv-pills" style="margin-top:0"><span class="lv-pill ${divCls}">${esc(divTxt)}</span><span class="lv-pill">UNCHECKED</span></div>${positioningBarsSvg(pos)}${painHtml}`;
}
function sweepsCard(r) {
  const sws = r.sweeps || [];
  const swCard = (r.cards || {}).sweep_reclaim || {};
  const badge = `<div class="lv-pills" style="margin-top:0"><span class="tier NONE" title="${esc(swCard.sentence || '')}">${esc(swTier(sws))}</span><span class="lv-pill">context only · 0.5% risk cap · paper only</span></div>`;
  if (!sws.length) {
    return `${badge}<p class="muted" style="font-size:12px;margin-bottom:0">No fresh 15m/1h sweep &amp; reclaim setup on ${esc(r.coin)} right now. Triggers only after a closed bar wicks past an unswept level or HL liq cluster and reclaims within 1–3 bars.</p>`;
  }
  const items = sws.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    const confs = (item.confirmations || []).map(c => `<span class="lv-pill ok">${esc(c)}</span>`).join('');
    const cauts = (item.cautions || []).map(c => `<span class="lv-pill warn">${esc(c)}</span>`).join('');
    const levTxt = ok(item.max_safe_leverage) ? `up to ${num(item.max_safe_leverage, 1)}x` : '<span class="liq">none</span>';
    const oddsBtn = ['BTC', 'ETH', 'SOL'].includes(sym) ? `<button class="btn" data-lvodds="${esc(sym)}|${esc(sd)}|${item.stop}|${item.target}">7d Odds</button>` : '';
    return `<div class="lv-sw">
      <div class="lv-head" style="margin-bottom:4px"><span><b class="lean-${esc(sd)}">${esc(sd.toUpperCase())}</b> <span class="tag">${esc(item.interval)}</span> <b>${esc(item.level_label)}</b> ${esc(axp(item.level_px))}</span></div>
      <dl>
        <dt>Entry / Re-test</dt><dd>${esc(axp(item.entry))} / ${esc(axp(item.retest_entry))}</dd>
        <dt>Tight stop (wick ${esc(axp(item.sweep_extreme))})</dt><dd>${esc(axp(item.stop))} (${pct(item.stop_frac, 2)}${ok(item.p_stop_4h) ? ` · 4h/24h ${pct(item.p_stop_4h, 0)}/${pct(item.p_stop_24h, 0)}` : ''})</dd>
        <dt>Target (${esc(item.target_basis)})</dt><dd>${esc(axp(item.target))} (${num(item.r_multiple, 1)}R · BE ${pct(item.fair_win_rate, 0)})</dd>
        <dt>Size (${num(item.risk_pct, 2)}%) · safe lev</dt><dd>${esc(kbig(item.notional_usd))} · ${levTxt}</dd>
      </dl>
      ${(confs || cauts) ? `<div class="lv-pills">${confs}${cauts}</div>` : ''}
      <div class="lv-acts" style="margin-top:6px"><button class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Test in Trade Lab</button>${oddsBtn}</div>
    </div>`;
  }).join('');
  return `${badge}${items}`;
}
function sweepRadarPill(o) {
  const sw = o.sweeps || {};
  if (sw.loading) return '<span class="lv-pill scanning" role="status">Sweep Radar: scanning…</span>';
  if (sw.error) return `<span class="lv-pill warn" title="${esc(sw.error)}">Sweep Radar: error</span>`;
  if (!sw.result) return '<span class="lv-pill">Sweep Radar: ready</span>';
  const list = sw.result.setups || [], n = list.length;
  if (n > 0) return `<button type="button" class="lv-pill warn" data-lvradar="1">⚡ ${n} live sweep${n > 1 ? 's' : ''} (${esc(swTier(list))})</button>`;
  return `<span class="lv-pill ok">Sweep Radar: 0 active (${(sw.result.coins_scanned || []).length} scanned)</span>`;
}
function sweepsRadar(o) {
  const sw = o.sweeps || {};
  if (sw.loading) return '<div class="lv-radar muted scanning" role="status">Scanning BTC, ETH, SOL, HYPE 15m/1h bars for fresh sweeps &amp; reclaims…</div>';
  if (sw.error) return `<div class="lv-radar warn">${esc(sw.error)}</div>`;
  if (!sw.result) return '';
  const list = sw.result.setups || [];
  if (!list.length) return sw.open ? `<div class="lv-radar muted">Scanned ${esc((sw.result.coins_scanned || []).join(', '))}: no fresh 15m/1h sweep &amp; reclaim setups right now.</div>` : '';
  return `<div class="lv-radar"><b style="color:var(--strong)">Live 15m/1h sweeps across majors</b> <span class="muted">(${esc(swTier(list))} · 0.5% cap)</span><div class="lv-pills" style="margin-top:6px">${list.map(item => {
    const sym = item.coin, sd = item.side;
    const stopArg = ok(item.stop_frac) && item.stop_frac * 100 <= 20 ? `|${(item.stop_frac * 100).toFixed(1)}` : '';
    return `<button type="button" class="btn" data-lvcoin="${esc(sym)}"><span class="lean-${esc(sd)}">${esc(sym)} ${esc(sd)}</span> ${esc(item.interval)} · stop ${pct(item.stop_frac, 1)} · ${ok(item.max_safe_leverage) ? num(item.max_safe_leverage, 1) + 'x safe' : 'low lev'}</button><button type="button" class="btn go" data-sim="${esc(sym)}|${esc(sd)}${stopArg}">Trade Lab</button>`;
  }).join('')}</div></div>`;
}
function microFlowStrip(r) {
  const mf = r.micro_flow;
  if (!mf) return '';
  const bits = [];
  if (ok(mf.funding_apr)) bits.push(`HL funding ${spct(mf.funding_apr, 0)}/yr`);
  if (ok(mf.venue_spread_apr)) bits.push(`vs CEX ${spct(mf.venue_spread_apr, 0)}`);
  if (ok(mf.basis_bps)) bits.push(`basis ${mf.basis_bps >= 0 ? '+' : ''}${num(mf.basis_bps, 1)} bps`);
  const flags = mf.flags || [];
  if (!flags.length) return bits.length ? `<div class="lv-pills"><span class="lv-pill ok">Intraday flow calm</span><span class="lv-pill">${esc(bits.join(' · '))}</span></div>` : '';
  return `<div class="lv-pills">${flags.map(f => `<span class="lv-pill ${f.severity === 'warning' ? 'warn' : 'info'}">${esc(f.text)}</span>`).join('')}${bits.length ? `<span class="lv-pill">${esc(bits.join(' · '))}</span>` : ''}</div>`;
}
function gexProfileSvg(g) {
  const strikes = Array.isArray(g.top_strikes) ? g.top_strikes.filter(s => ok(s.px)) : [];
  if (!strikes.length) return '';
  const W = 420, rowH = 27, top = 22, H = top + strikes.length * rowH + 14;
  const xLab = 88, xBar0 = 94, xBar1 = 342, cx = (xBar0 + xBar1) / 2, hw = (xBar1 - xBar0) / 2 - 4;
  const maxAbs = Math.max(1, ...strikes.map(s => Math.abs(s.net_gex_1pct_usd || 0)));
  const exp = g.next_expiry || {};
  const cwPx = g.call_wall && ok(g.call_wall.px) ? g.call_wall.px : null;
  const pwPx = g.put_wall && ok(g.put_wall.px) ? g.put_wall.px : null;
  const pinPx = ok(exp.top_pin_strike) ? exp.top_pin_strike : null;

  let svg = `<text x="${xLab - 4}" y="13" text-anchor="end" style="fill:var(--muted);font-size:9.5px">STRIKE</text>` +
    `<text x="${cx - 6}" y="13" text-anchor="end" style="fill:var(--short);font-size:9.5px">← PUT -GEX</text>` +
    `<text x="${cx + 6}" y="13" text-anchor="start" style="fill:var(--good);font-size:9.5px">+GEX CALL →</text>` +
    `<text x="${W - 2}" y="13" text-anchor="end" style="fill:var(--muted);font-size:9.5px">NET /1%</text>` +
    `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${top - 2}" y2="${H - 6}" stroke="var(--line-strong)" stroke-width="1"/>`;

  const rowY = i => top + i * rowH + rowH / 2;
  strikes.forEach((s, i) => {
    const cy = rowY(i), net = s.net_gex_1pct_usd || 0, barW = Math.max(2, Math.abs(net) / maxAbs * hw);
    const isPos = net >= 0, col = isPos ? 'var(--good)' : 'var(--short)';
    const bx = isPos ? cx : cx - barW;
    const tags = [];
    if (cwPx && Math.abs(s.px - cwPx) / cwPx < 0.001) tags.push('CW');
    if (pwPx && Math.abs(s.px - pwPx) / pwPx < 0.001) tags.push('PW');
    if (pinPx && Math.abs(s.px - pinPx) / pinPx < 0.001) tags.push('PIN');
    const tagTxt = tags.length ? ' ' + tags.join('/') : '';
    const tipTxt = `Strike ${axp(s.px)} (${spct(s.dist_frac, 1)}${tagTxt}): Net ${net >= 0 ? '+' : '-'}${kbig(Math.abs(net))}/1% · Gross ${kbig(s.gross_gex_1pct_usd)}/1% · Call OI ${num(s.call_oi, 0)} / Put OI ${num(s.put_oi, 0)} · click to inspect`;
    svg += `<g class="lv-hit" data-lvraw="${s.px}|GEX|Deribit ${esc(axp(s.px))} strike${esc(tagTxt)}||${s.gross_gex_1pct_usd || 0}" data-tip="${esc(tipTxt)}">` +
      `<line x1="${xBar0}" x2="${xBar1}" y1="${cy.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="var(--line)" stroke-opacity=".35"/>` +
      `<text x="${xLab - 4}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:${tags.length ? 'var(--strong)' : 'var(--ink)'};font-weight:${tags.length ? '700' : '400'}">${esc(axp(s.px))}${tagTxt ? ' ' + esc(tags[0]) : ''}</text>` +
      `<rect x="${bx.toFixed(1)}" y="${(cy - 7.5).toFixed(1)}" width="${barW.toFixed(1)}" height="15" rx="2" fill="${col}" fill-opacity=".84"/>` +
      `<text x="${W - 2}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:${col};font-weight:700">${net >= 0 ? '+' : '-'}${esc(kbig(Math.abs(net)))}</text>` +
      `<rect x="0" y="${(cy - rowH / 2).toFixed(1)}" width="${W}" height="${rowH}" fill="transparent"/></g>`;
  });

  const interpY = val => {
    if (!ok(val)) return null;
    if (strikes.length === 1) return val >= strikes[0].px ? top + 2 : H - 10;
    if (val >= strikes[0].px) return top + 2;
    const last = strikes.length - 1;
    if (val <= strikes[last].px) return H - 10;
    for (let i = 0; i < last; i++) {
      const hiP = strikes[i].px, loP = strikes[i + 1].px;
      if (val <= hiP && val >= loP) {
        const t = hiP > loP ? (hiP - val) / (hiP - loP) : 0.5;
        return rowY(i) + t * (rowY(i + 1) - rowY(i));
      }
    }
    return null;
  };
  const yNow = interpY(g.spot_px), yFlip = interpY(g.gamma_flip);
  if (ok(yNow)) {
    const ny = yNow < top + 12 ? yNow + 10 : yNow - 3;
    svg += `<line x1="${xBar0}" x2="${xBar1}" y1="${yNow.toFixed(1)}" y2="${yNow.toFixed(1)}" stroke="var(--strong)" stroke-dasharray="4,3" stroke-width="1.4"/>` +
      `<text x="${xBar0 + 4}" y="${ny.toFixed(1)}" style="fill:var(--strong);font-weight:700;font-size:9.5px">NOW ${esc(axp(g.spot_px))}</text>`;
  }
  if (ok(yFlip)) {
    const fy = yFlip < top + 12 ? yFlip + 10 : yFlip - 3;
    svg += `<line x1="${xBar0}" x2="${xBar1}" y1="${yFlip.toFixed(1)}" y2="${yFlip.toFixed(1)}" stroke="var(--amber)" stroke-dasharray="3,2" stroke-width="1.4"/>` +
      `<text x="${xBar1 - 2}" y="${fy.toFixed(1)}" text-anchor="end" style="fill:var(--amber);font-weight:700;font-size:9.5px">FLIP ${esc(axp(g.gamma_flip))}</text>`;
  }
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(g.coin || '')} Deribit strike gamma exposure profile">${svg}</svg>`;
}
function gexCard(r) {
  const g = r.gex;
  if (!g) return `<p class="muted">Deribit option gamma walls cover BTC, ETH and SOL when the live chain is available.</p>`;
  const regMap = {
    pinning: ['+GEX Pinning', 'ok'],
    accelerating: ['-GEX Accelerating', 'warn'],
    neutral: ['Balanced GEX', ''],
  };
  const [rTxt, rCls] = regMap[g.regime] || ['Balanced GEX', ''];
  const exp = g.next_expiry || {};
  const net = g.net_gex_1pct_usd || 0;
  return `<div class="lv-pills" style="margin-top:0"><span class="lv-pill ${rCls}">${esc(rTxt)}</span>${exp.pin_window ? '<span class="lv-pill warn">Pin window (&le;72h)</span>' : ''}<span class="lv-pill">UNCHECKED · est. sign</span></div>
    ${gexProfileSvg(g)}
    <div class="lv-metrics">
      <div class="lv-met"><span>Est. Net / Gross GEX (1%)</span><b class="${net >= 0 ? 'good' : 'blue'}">${net >= 0 ? '+' : '-'}${esc(kbig(Math.abs(net)))} <span class="muted">(${esc(kbig(g.gross_gex_1pct_usd || 0))})</span></b></div>
      <div class="lv-met"><span>Call Wall / Put Wall</span><b>${g.call_wall ? esc(axp(g.call_wall.px)) : na} / ${g.put_wall ? esc(axp(g.put_wall.px)) : na}</b></div>
      <div class="lv-met"><span>Est. Gamma Flip</span><b>${ok(g.gamma_flip) ? `${esc(axp(g.gamma_flip))} (${spct(g.gamma_flip / g.spot_px - 1, 1)})` : 'none in ±25%'}</b></div>
      <div class="lv-met"><span>Next Expiry (${ok(exp.hours_to_expiry) ? num(exp.hours_to_expiry, 0) + 'h' : na})</span><b>Pin ${ok(exp.top_pin_strike) ? esc(axp(exp.top_pin_strike)) : na} · MP ${ok(exp.max_pain_px) ? esc(axp(exp.max_pain_px)) : na}</b></div>
    </div>
    <p class="muted" style="margin-top:6px;font-size:11.5px">${esc(g.assumption_note || '')}</p>`;
}
function sessionClockHtml(io) {
  const sess = Array.isArray(io.sessions) ? io.sessions : [];
  if (!sess.length) return '';
  return `<div class="lv-clock" aria-label="24-hour UTC session volatility clock">${sess.map(s => {
    const raw = String(s.session || '');
    const m = raw.match(/^([^(]+)\(([^)]+)\)/);
    const name = (m ? m[1] : raw.split(' ')[0]).trim();
    const hrsTxt = m ? m[2].replace(/\s*UTC/i, '').trim() : '';
    const mult = ok(s.mult) ? s.mult : 1;
    const barPct = Math.max(12, Math.min(100, ((mult - 0.55) / 1.05) * 100));
    const col = mult >= 1.15 ? 'var(--warn)' : mult <= 0.92 ? 'var(--good)' : 'var(--amber)';
    const tipTxt = `${raw}: ${num(mult, 2)}x typical hourly volatility${s.active ? ' (ACTIVE NOW)' : ''}`;
    return `<div class="lv-sess${s.active ? ' on' : ''}" data-tip="${esc(tipTxt)}">
      <span class="lv-sess-n">${esc(name)}</span>
      <span class="lv-sess-h">${esc(hrsTxt)}</span>
      <span class="lv-sess-m" style="color:${col}">${num(mult, 2)}x</span>
      <div class="lv-sess-bar"><i style="width:${barPct.toFixed(0)}%;background:${col}"></i></div>
    </div>`;
  }).join('')}</div>`;
}
function intradayWhiskerSvg(io, price) {
  const hs = Array.isArray(io.horizons) ? io.horizons.filter(h => Array.isArray(h.band_50) && Array.isArray(h.band_80)) : [];
  if (!hs.length) return '';
  const W = 420, rowH = 26, top = 20, H = top + hs.length * rowH + 8;
  const xL = 70, xR = 326, cx = (xL + xR) / 2, hw = (xR - xL) / 2 - 4;
  const maxAbs = Math.max(0.02, ...hs.flatMap(h => [
    Math.abs(h.band_80[0] || 0), Math.abs(h.band_80[1] || 0), h.stop_20pct_dn || 0, h.stop_20pct_up || 0
  ])) * 1.1;
  const X = f => cx + (f / maxAbs) * hw;
  let svg = `<text x="2" y="12" style="fill:var(--muted);font-size:9.5px">HORIZON</text>` +
    `<text x="${cx.toFixed(1)}" y="12" text-anchor="middle" style="fill:var(--muted);font-size:9.5px">50% / 80% RANGE · 20% STOP</text>` +
    `<text x="${W - 2}" y="12" text-anchor="end" style="fill:var(--muted);font-size:9.5px">20% STOP</text>` +
    `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${top - 2}" y2="${H - 4}" stroke="var(--line-strong)" stroke-dasharray="2,2"/>`;
  hs.forEach((h, i) => {
    const cy = top + i * rowH + rowH / 2;
    const x80a = X(h.band_80[0]), x80b = X(h.band_80[1]), x50a = X(h.band_50[0]), x50b = X(h.band_50[1]);
    const xDn = X(-(h.stop_20pct_dn || 0)), xUp = X(h.stop_20pct_up || 0);
    const pLo = ok(price) ? ` (${axp(price * (1 - h.stop_20pct_dn))} / ${axp(price * (1 + h.stop_20pct_up))})` : '';
    const tipTxt = `${h.hours}h (${num(h.session_mult, 2)}x session): 50% ${spct(h.band_50[0], 1)}..${spct(h.band_50[1], 1)} · 80% ${spct(h.band_80[0], 1)}..${spct(h.band_80[1], 1)} · 20%-hit stop -${pct(h.stop_20pct_dn, 1)} / +${pct(h.stop_20pct_up, 1)}${pLo}`;
    svg += `<g data-tip="${esc(tipTxt)}">` +
      `<text x="2" y="${(cy + 3.5).toFixed(1)}" style="fill:var(--strong);font-weight:700">${h.hours}h</text>` +
      `<text x="32" y="${(cy + 3.5).toFixed(1)}" style="fill:var(--muted);font-size:9.5px">${num(h.session_mult, 2)}x</text>` +
      `<line x1="${xL}" x2="${xR}" y1="${cy.toFixed(1)}" y2="${cy.toFixed(1)}" stroke="var(--line)" stroke-opacity=".45"/>` +
      `<rect x="${Math.min(x80a, x80b).toFixed(1)}" y="${(cy - 2).toFixed(1)}" width="${Math.max(2, Math.abs(x80b - x80a)).toFixed(1)}" height="4" rx="2" fill="var(--blue)" fill-opacity=".38"/>` +
      `<rect x="${Math.min(x50a, x50b).toFixed(1)}" y="${(cy - 5).toFixed(1)}" width="${Math.max(2, Math.abs(x50b - x50a)).toFixed(1)}" height="10" rx="2" fill="var(--blue)" fill-opacity=".80"/>` +
      `<line x1="${xDn.toFixed(1)}" x2="${xDn.toFixed(1)}" y1="${(cy - 7).toFixed(1)}" y2="${(cy + 7).toFixed(1)}" stroke="var(--warn)" stroke-width="2"/>` +
      `<line x1="${xUp.toFixed(1)}" x2="${xUp.toFixed(1)}" y1="${(cy - 7).toFixed(1)}" y2="${(cy + 7).toFixed(1)}" stroke="var(--warn)" stroke-width="2"/>` +
      `<text x="${W - 2}" y="${(cy + 3.5).toFixed(1)}" text-anchor="end" style="fill:var(--ink)">${pct(h.stop_20pct_dn, 1)} / ${pct(h.stop_20pct_up, 1)}</text>` +
      `<rect x="0" y="${(cy - rowH / 2).toFixed(1)}" width="${W}" height="${rowH}" fill="transparent"/></g>`;
  });
  return `<svg class="lv-svg" viewBox="0 0 ${W} ${H}" role="img" aria-label="Short-horizon 4h to 48h session volatility range whiskers">${svg}</svg>`;
}
function liqSurvivalMeterHtml(io) {
  const rows = Array.isArray(io.leverage_table) ? io.leverage_table : [];
  if (!rows.length) return '';
  const sideBar = (lbl, obj) => {
    if (!obj) return `<div class="lv-liq-side"><div class="lv-liq-top"><span class="muted">${lbl}</span><span class="muted">n/a</span></div><div class="lv-liq-track"></div></div>`;
    const p24 = Math.max(0, Math.min(1, obj.p_24h || 0)), p48 = Math.max(p24, Math.min(1, obj.p_48h || 0));
    const hot = p24 >= 0.05 || p48 >= 0.15;
    const tipTxt = `${lbl} liquidation @ ${axp(obj.liq_px)} (${pct(obj.dist_frac, 1)} away): ${pct(p24, 1)} in 24h · ${pct(p48, 1)} in 48h (${ioWord(io)}; small chances ran 2-3x higher on history)`;
    return `<div class="lv-liq-side" data-tip="${esc(tipTxt)}">
      <div class="lv-liq-top"><span class="muted">${lbl}</span><span class="${hot ? 'liq' : 'good'}">${pct(p24, 0)} / ${pct(p48, 0)}</span></div>
      <div class="lv-liq-track"><i class="lv-liq-48" style="width:${(p48 * 100).toFixed(1)}%"></i><i class="lv-liq-24" style="width:${(p24 * 100).toFixed(1)}%"></i></div>
    </div>`;
  };
  return `<div class="lv-liq-wrap">
    <div class="lv-liq-hdr"><span>Liquidation touch risk (24h / 48h)</span><span class="liq">crimson = liq risk</span></div>
    ${rows.map(row => `<div class="lv-liq-row"><b style="color:var(--strong)">${row.leverage}x</b>${sideBar('L', row.long)}${sideBar('S', row.short)}</div>`).join('')}
  </div>`;
}
function intradayOddsCard(r) {
  const io = r.intraday_odds;
  if (!io) return '<p class="muted">Short-horizon 4h–48h session-volatility odds need at least 7 days of 1h candles.</p>';
  return `<div class="lv-pills" style="margin-top:0"><span class="lv-pill warn" title="${esc((io.evidence || {}).text || '')}">${esc(ioTag(io))}</span><span class="lv-pill ok">${esc(io.current_session)}${io.is_weekend_now ? ' · weekend' : ''}</span><span class="lv-pill">next 4h ${num(io.next_4h_mult, 2)}x · vol ${num(io.vol_regime_ratio, 2)}x</span></div>
    ${sessionClockHtml(io)}
    ${intradayWhiskerSvg(io, r.price)}
    ${liqSurvivalMeterHtml(io)}
    <p class="muted" style="margin-top:8px;font-size:11.5px">${esc((io.evidence || {}).text || '')}</p>`;
}
function levelsOut(o) {
  if (o.loading && !o.result) return '<p class="muted" role="status">Placing levels, reading the book and the model…</p>';
  if (o.error) return `<div class="notice bad">${esc(o.error)}</div>`;
  const r = o.result; if (!r) return '<p class="muted">Pick a coin.</p>';
  const ev = r.evidence || {}, fwd = r.forward, h2 = ev.h2 || {};
  const headActs = `<div class="lv-acts"><button class="btn go" data-sim="${esc(r.coin)}">Open in Trade Lab</button>${['BTC', 'ETH', 'SOL'].includes(r.coin) ? `<button class="btn" data-odds="${esc(r.coin)}">7d Odds</button>` : ''}</div>`;
  const saysOpen = S.levels.drawers.says ? ' open' : '';
  const testedOpen = S.levels.drawers.tested ? ' open' : '';
  return `<div class="grid">
    <div class="c12 box">
      <div class="lv-head"><h2>${esc(r.coin)} ${px(r.price)} <span class="muted">· ATR ${axp(r.atr)} (${pct(r.atr_frac, 1)}) · touch odds: ${esc((r.odds || {}).label || 'unavailable')}</span></h2>${headActs}</div>
      ${microFlowStrip(r)}${liqStatus(r)}
    </div>
    ${levelsBento(r)}
    <div class="c8 lv-stack">
      <div class="box lv-ladder-box">
        <div class="lv-head"><h2>${o.view === 'chart' ? 'Price Chart' : 'Unified Price Ladder'}</h2>${lvViewSwitch(o)}</div>
        ${ladderToggleBar(r)}
        <div id="lv-plan-rib">${lvChartPlanRibbon(r)}</div>
        ${o.view === 'chart' ? `<div id="lv-pc"></div><div id="lv-pick-bar">${lvChartPickBar(r)}</div><div id="lv-chart-read">${lvChartReadHtml(o)}</div><div id="lv-chart-leg">${lvChartLegend(r)}</div>` : `<div id="lv-ladder-wrap">${ladderSvg(r)}</div><div id="lv-pick-bar">${lvChartPickBar(r)}</div><div id="lv-chart-read">${lvChartReadHtml(o)}</div>`}
      </div>
      <div class="lv-subgrid">
        <div class="box" id="lv-inspector">${levelInspectorCard(r)}</div>
        <div class="box"><h2>Live 15m/1h Sweeps</h2>${sweepsCard(r)}</div>
      </div>
    </div>
    <div class="c4 lv-stack">
      <div class="box" id="lv-plan">${planBox(r)}</div>
      <div class="box"><h2>Daily Pullback Plan</h2>${planCard(r)}</div>
    </div>
    <div class="c4 box"><h2>Session Vol &amp; Leverage (4h–48h)</h2>${intradayOddsCard(r)}</div>
    <div class="c4 box"><h2>Deribit GEX Profile</h2>${gexCard(r)}</div>
    <div class="c4 box"><h2>HL Positioning &amp; Pain</h2>${positioningCard(r)}</div>
    <details class="c12 box lv-drawer" id="lv-dr-says"${saysOpen}>
      <summary><span class="lv-drawer-t"><b>What it says</b> <span class="muted" style="font-weight:400;font-size:12px">(${(r.lines || []).length} notes · plain-language digest)</span></span>
        <span class="lv-dr-badges"><span class="lv-pill">touch odds: ${esc((r.odds || {}).label || 'unavailable')}</span><span class="lv-pill">no direction forecast</span><span class="lv-pill">paper only</span></span></summary>
      <div class="lv-drawer-body"><ul class="lv-lines" style="margin:0;padding-left:18px">${(r.lines || []).map(l => `<li>${esc(l)}</li>`).join('')}</ul></div>
    </details>
    <details class="c12 box lv-drawer" id="lv-dr-tested"${testedOpen}>
      <summary><span class="lv-drawer-t"><b>What was tested</b> <span class="muted" style="font-weight:400;font-size:12px">(preregistration &amp; evidence ledger)</span></span>
        <span class="lv-dr-badges"><span class="muted" style="font-size:11px">long:</span>${tier(h2.long)}<span class="muted" style="font-size:11px">short:</span>${tier(h2.short)}<span class="tier NONE">sweeps ${esc(swTier(r.sweeps))}</span><span class="lv-pill warn">session odds ${esc(ioTag(r.intraday_odds))}</span><span class="lv-pill">liqs unread 2027-06-01</span></span></summary>
      <div class="lv-drawer-body">
        <dl><dt>Key highs and lows draw price?</dt><dd>${esc(words(ev.h1 || ''))}</dd><dt>Touched levels turn price back?</dt><dd>${esc(words(ev.h1b || ''))}</dd>
        <dt>Long pullback rule</dt><dd>${tier(h2.long)}</dd><dt>Short pullback rule</dt><dd>${tier(h2.short)}</dd>
        <dt>Intraday sweep &amp; reclaim</dt><dd><span class="tier NONE">${esc(swTier(r.sweeps))}</span> ${esc(((r.cards || {}).sweep_reclaim || {}).sentence || '')}</dd>
        ${(((r.cards || {}).all) || []).filter(c => String(c.key).startsWith('line:')).map(c => `<dt>${esc(c.label)}</dt><dd>${gradePill(c.grade, c.finding)} ${esc(c.sentence || '')}</dd>`).join('')}
        <dt>After liquidation cascades</dt><dd>${gradePill(((r.cards || {}).cascade || {}).grade)} ${esc(((r.cards || {}).cascade || {}).sentence || '')}</dd>
        <dt>4h–7d session Odds</dt><dd><span class="tier NONE">${esc(ioTag(r.intraday_odds))}</span> ${esc(((r.intraday_odds || {}).evidence || {}).text || '')}</dd>
        <dt>Deribit GEX</dt><dd><span class="tier NONE">UNCHECKED</span></dd>
        <dt>Liquidation clusters as magnets</dt><dd>unread until 2027-06-01</dd></dl>
        <p class="muted" style="margin-top:8px">${esc(ev.h1_text || '')} ${esc(ev.h1b_text || '')}</p>
        <p class="muted" style="margin-bottom:0">Results: ${esc(ev.result_doc || '')}. Forward study: ${esc(ev.forward_doc || '')}${fwd ? ` (${fwd.snapshots} snapshots on ${fwd.weeks} weeks so far; counts only)` : ''}.</p>
      </div>
    </details>
  </div>`;
}
function syncLevelsHeader() {
  const o = S.levels, chips = ['BTC', 'ETH', 'SOL', 'HYPE'];
  document.querySelectorAll('#f-levels [data-lvcoin]').forEach(b => b.classList.toggle('on', b.dataset.lvcoin === o.coin));
  const f = $('f-levels');
  if (f && f.coin && document.activeElement !== f.coin) f.coin.value = chips.includes(o.coin) ? '' : o.coin;
  const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(o);
}
function renderLevels() {
  const o = S.levels, chips = ['BTC', 'ETH', 'SOL', 'HYPE'];
  if (!$('f-levels')) {
    $('tab-levels').innerHTML = `<div class="grid"><div class="c12 box" style="padding:10px 14px">
      <div class="lv-head" style="margin-bottom:6px"><h2>Levels &amp; Trade Map</h2><span id="levels-radar-pill">${sweepRadarPill(o)}</span></div>
      <form id="f-levels" class="lv-chips">${chips.map(c => `<button type="button" class="btn${o.coin === c ? ' on' : ''}" data-lvcoin="${c}">${c}</button>`).join('')}
        <input name="coin" placeholder="any Hyperliquid coin" value="${chips.includes(o.coin) ? '' : esc(o.coin)}" style="max-width:170px"/><button class="btn go">Show</button>
        <span class="muted" style="font-size:11.5px;margin-left:6px">Measured lines, HL liquidations &amp; paper trade cards · never forecasts direction</span>
        <button type="button" class="btn" data-lvsweeps="1" style="margin-left:auto">Scan majors for sweeps</button></form>
      <div id="levels-radar">${sweepsRadar(o)}</div>
    </div></div><div id="levels-out" style="margin-top:12px">${levelsOut(o)}</div>`;
    mountLevelsChart();
  } else {
    syncLevelsHeader();
    paintLevels();
  }
}
function paintLevels() {
  if (S.tab !== 'levels') return;
  if (!$('f-levels')) { renderLevels(); return; }
  const act = document.activeElement;
  if (act && act.form && act.form.id === 'f-plan') { const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(S.levels); return; }
  const el = $('levels-out'); if (el) el.innerHTML = levelsOut(S.levels);
  const rad = $('levels-radar'); if (rad) rad.innerHTML = sweepsRadar(S.levels);
  const pil = $('levels-radar-pill'); if (pil) pil.innerHTML = sweepRadarPill(S.levels);
  mountLevelsChart();
}
async function runSweeps(explicit) {
  const sw = S.levels.sweeps;
  if (explicit) sw.open = true;
  sw.loading = true; sw.error = ''; paintLevels();
  try { sw.result = await api('sweeps'); }
  catch (err) { sw.result = null; sw.error = err.message; }
  sw.loading = false; paintLevels();
}
async function pollLevels() {
  clearTimeout(S.levels.poll);
  if (S.tab !== 'levels') return;
  try { S.levels.status = await api('levels-status'); } catch { S.levels.status = null; }
  const st = S.levels.status, res = S.levels.result;
  if (st && st.status === 'reading') { paintLevels(); S.levels.poll = setTimeout(pollLevels, 3000); return; }
  S.levels.status = null;
  if (st && st.status === 'ready' && !(res && res.liq && res.liq.status === 'ready')) { runLevels(); return; }
  if (st && st.status === 'failed') { if (res && res.liq) res.liq = {...res.liq, status:'failed', error:st.error}; }
  paintLevels();
}
async function runLevels() {
  const o = S.levels, seq = ++o.seq;
  o.loading = true; o.error = ''; paintLevels();
  let syncHeader = false;
  try {
    const res = await api('levels/' + encodeURIComponent(o.coin));
    if (seq !== o.seq) return;
    o.result = res;
    if (res && res.coin && res.coin !== o.coin) { o.coin = res.coin; syncHeader = true; }
  } catch (err) { if (seq !== o.seq) return; o.result = null; o.error = err.message; }
  o.loading = false;
  if (syncHeader && S.tab === 'levels') syncLevelsHeader();
  paintLevels();
  if (o.result && o.result.liq && o.result.liq.status === 'reading') pollLevels();
}
/* ── Tab 9: Blind Historical Bar-Replay Gym ───────────────────────────── */
function replayChartLines(sess, form, committed) {
  const lines = [];
  if (!sess) return lines;
  (sess.levels || []).forEach(lv => {
    const isDraw = lv.finding === 'DRAW';
    const isBrk = lv.finding === 'BREAKS';
    if (!isDraw && !isBrk) return;
    lines.push({
      price: lv.price,
      color: isDraw ? 'var(--good)' : 'var(--warn)',
      style: isDraw ? 2 : 3,
      width: isDraw ? 1.5 : 1.2,
      title: (isDraw ? 'DRAW ' : 'BREAKS ') + String(lv.label || ''),
    });
  });
  const ePx = committed && ok(committed.entry) ? committed.entry : (form.entry !== '' && ok(+form.entry) ? +form.entry : sess.price);
  const sPx = committed && ok(committed.stop) ? committed.stop : (form.stop !== '' && ok(+form.stop) ? +form.stop : null);
  const tPx = committed && ok(committed.target) ? committed.target : (form.target !== '' && ok(+form.target) ? +form.target : null);
  if (ok(ePx)) lines.push({ price: ePx, color: 'var(--amber)', style: 0, width: 1.5, title: 'ENTRY ' + axp(ePx) });
  if (ok(sPx)) lines.push({ price: sPx, color: 'var(--bad)', style: 0, width: 2, title: 'STOP ' + axp(sPx) });
  if (ok(tPx)) lines.push({ price: tPx, color: 'var(--good)', style: 0, width: 2, title: 'TARGET ' + axp(tPx) });
  return lines;
}
function mountReplayChart() {
  if (S.tab !== 'replay') return;
  const rp = S.replay, sess = rp.session;
  if (!sess || !rp.bars.length) return;
  const host = $('rp-pc'); if (!host) return;
  const lines = replayChartLines(sess, rp.form, rp.committed);
  pcMount('rp-pc', 'replay:' + sess.session_id, {
    kind: 'candles',
    height: 360,
    fmt: axp,
    label: 'Masked blind replay chart (' + sess.interval + ')',
    data: rp.bars.map(b => ({ time: b.t, open: b.o, high: b.h, low: b.l, close: b.c })),
    lines,
    scalePrices: lines.map(l => l.price).filter(ok),
  });
}
function replayStatsHtml(st) {
  if (!st) return '<p class="muted" style="font-size:12px">Loading replay gym statistics…</p>';
  const r20 = st.rolling_20 || {}, r50 = st.rolling_50 || {};
  const spark = Array.isArray(st.alpha_curve) && st.alpha_curve.length >= 2 && typeof sparkSvg === 'function'
    ? sparkSvg(st.alpha_curve, { w: 180, h: 28 }) : '';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Total Reps</span><b>${st.total_reps || 0}</b><small>${st.trade_reps || 0} trades · ${st.pass_reps || 0} pass</small></div>
    <div class="pf-kpi"><span>Win Rate</span><b>${pct(st.win_rate, 0)}</b><small>Mean R ${fmtSignedR(st.mean_realized_r)}</small></div>
    <div class="pf-kpi"><span>Skill Alpha (All)</span><b class="${sgn(st.mean_skill_alpha_r)}">${fmtSignedR(st.mean_skill_alpha_r)}</b><small>realized − zero-edge E[R]</small></div>
    <div class="pf-kpi"><span>Rolling 20 Reps</span><b class="${sgn(r20.mean_skill_alpha_r)}">${fmtSignedR(r20.mean_skill_alpha_r)}</b><small>${r20.n || 0}/20${r20.ready ? ' · ' + pct(r20.win_rate, 0) + ' win' : ' building'}</small></div>
    <div class="pf-kpi"><span>Rolling 50 Reps</span><b class="${sgn(r50.mean_skill_alpha_r)}">${fmtSignedR(r50.mean_skill_alpha_r)}</b><small>${r50.n || 0}/50${r50.ready ? ' · ' + pct(r50.win_rate, 0) + ' win' : ' building'}</small></div>
    <div class="pf-kpi"><span>BREAKS Stop Traps</span><b class="${(st.breaks_trap_rate || 0) > 0.2 ? 'bad' : 'good'}">${pct(st.breaks_trap_rate, 0)}</b><small>Med MAE ${fmtSignedR(st.median_mae_r)} · MFE ${fmtSignedR(st.median_mfe_r)}</small></div>
  </div>`;
  const rows = Array.isArray(st.recent_reps) ? st.recent_reps : [];
  const tbl = !rows.length
    ? '<p class="muted">Complete your first blind rep above to start tracking Rolling 20/50 Skill Alpha.</p>'
    : `<div class="scroll"><table><thead><tr><th>#</th><th>Revealed</th><th>Action</th><th>Status</th><th class="n">Net R</th><th class="n">0-Edge E[R]</th><th class="n">Skill α</th><th class="n">MAE / MFE</th><th class="n">Fee R</th><th>Trap</th></tr></thead><tbody>${rows.slice(0, 20).map(r => `<tr>
        <td>#${r.id}</td>
        <td><b>${esc(r.coin)}</b> <span class="muted">${esc(r.interval)}</span></td>
        <td>${esc(r.action)}</td>
        <td><span class="pill ${r.status === 'target' ? 'good' : (r.status === 'stop' ? 'bad' : 'info')}">${esc(r.status)}</span></td>
        <td class="n ${sgn(r.realized_r)}"><b>${fmtSignedR(r.realized_r)}</b></td>
        <td class="n muted">${fmtSignedR(r.zero_edge_expected_r)}</td>
        <td class="n ${sgn(r.skill_alpha_r)}"><b>${fmtSignedR(r.skill_alpha_r)}</b></td>
        <td class="n"><span class="bad">${fmtSignedR(r.mae_r)}</span> / <span class="good">${fmtSignedR(r.mfe_r)}</span></td>
        <td class="n muted">${ok(r.fee_drag_r) ? num(r.fee_drag_r, 2) + 'R' : na}</td>
        <td>${r.breaks_stop_trap ? '<span class="pill bad">BREAKS TRAP</span>' : '<span class="muted">Clean</span>'}</td></tr>`).join('')}</tbody></table></div>`;
  return `<div class="lv-head" style="margin-bottom:8px"><h2>Rolling Skill Alpha &amp; Gym History</h2>${spark ? `<span title="Cumulative Skill Alpha (R)">${spark}</span>` : ''}</div>${kpis}${tbl}`;
}
function replayControlHtml(rp) {
  const sess = rp.session;
  if (!sess) return '<p class="muted">Click <b>New Blind Rep</b> to load a masked historical window (zero lookahead).</p>';
  if (rp.resolved && rp.grading) {
    const g = rp.grading, rev = rp.reveal || {};
    const passHtml = g.status === 'pass'
      ? `<p style="font-size:12.5px"><b>PASS graded:</b> Over ${g.bars_held} bars price reached <b>+${num(g.pass_max_up_atr, 2)} ATR</b> up and <b>-${num(g.pass_max_dn_atr, 2)} ATR</b> down (end ${g.pass_end_ret_pct >= 0 ? '+' : ''}${num(g.pass_end_ret_pct, 1)}%).</p>`
      : `<div class="pf-kpis">
          <div class="pf-kpi"><span>Outcome</span><b>${esc(String(g.status || '').toUpperCase())}</b><small>${g.bars_held || 0} bars held</small></div>
          <div class="pf-kpi"><span>Realized Net R</span><b class="${sgn(g.realized_r)}">${fmtSignedR(g.realized_r)}</b><small>Gross ${fmtSignedR(g.gross_r)} · Fee -${num(g.fee_drag_r, 2)}R</small></div>
          <div class="pf-kpi"><span>Zero-Edge E[R]</span><b>${fmtSignedR(g.zero_edge_expected_r)}</b><small>as-of no-lean baseline</small></div>
          <div class="pf-kpi"><span>Skill Alpha</span><b class="${sgn(g.skill_alpha_r)}">${fmtSignedR(g.skill_alpha_r)}</b><small>Realized − Zero-Edge</small></div>
          <div class="pf-kpi"><span>MAE / MFE</span><b><span class="bad">${fmtSignedR(g.mae_r)}</span> / <span class="good">${fmtSignedR(g.mfe_r)}</span></b><small>Eff ${pct(g.edge_efficiency, 0)}</small></div>
        </div>
        ${g.breaks_stop_trap ? `<div class="notice bad" style="margin:6px 0"><b>BREAKS Stop-Trap:</b> ${esc(g.breaks_trap_note)}</div>` : '<p class="good" style="font-size:11.5px;margin:4px 0">✓ Stop cleared nearby BREAKS (PDH/PDL) traps.</p>'}`;
    return `<div class="lv-head"><h2>Rep Graded · Revealed</h2><span class="pill good">${esc(rev.coin || '')} · ${esc(rev.asof_utc || '')}</span></div>
      ${passHtml}
      <div class="lv-acts" style="margin-top:10px"><button type="button" class="btn go" data-rnew="1">Next Blind Rep →</button></div>`;
  }
  if (rp.committed) {
    const c = rp.committed;
    return `<div class="lv-head"><h2>Committed · ${esc(String(c.action || '').toUpperCase())}</h2><span class="pill info">Bar ${rp.cursor} / ${c.hold_bars}</span></div>
      ${c.action !== 'pass' ? `<p style="font-size:12px">Entry <b>${axp(c.entry)}</b> · Stop <b class="bad">${axp(c.stop)}</b> · Target <b class="good">${axp(c.target)}</b> (${num(c.reward_r, 1)}R)<br/>
        Zero-Edge E[R]: <b>${fmtSignedR(c.zero_edge_expected_r)}</b> · Fee drag: <b>${num(c.fee_drag_r, 2)}R</b> · ${rp.filled ? `Live MAE <b class="bad">${fmtSignedR(rp.liveMae)}</b> / MFE <b class="good">${fmtSignedR(rp.liveMfe)}</b>` : 'Waiting for limit fill…'}</p>
        ${c.breaks_stop_trap ? `<div class="notice warn" style="margin:6px 0"><b>BREAKS Warning:</b> ${esc(c.breaks_trap_note)}</div>` : ''}` : '<p class="muted" style="font-size:12px">Stepping forward to observe what you passed on…</p>'}
      <div class="lv-acts" style="margin-top:10px">
        <button type="button" class="btn go" data-rstep="1">+1 Bar</button>
        <button type="button" class="btn" data-rstep="5">+5 Bars</button>
        <button type="button" class="btn" data-rstep="0">Resolve All →</button>
      </div>`;
  }
  const f = rp.form;
  const lvRows = (sess.levels || []).slice(0, 10).map(lv => `<div class="lv-pl-row">
    <span class="mono">${esc(axp(lv.price))}</span>
    <span class="lv-pl-lbl">${esc(lv.label)}</span>
    ${gradePill(lv.grade, lv.finding)}
    <button type="button" class="btn" data-rset="stop|${lv.price}">Stop</button>
    <button type="button" class="btn" data-rset="target|${lv.price}">Target</button>
  </div>`).join('');
  return `<div class="lv-head"><h2>Your Decision (${esc(sess.alias)})</h2><span class="lv-pill">last ${esc(axp(sess.price))} · ATR ${pct(sess.atr_frac, 1)}</span></div>
    <div class="lv-acts" style="margin:6px 0">
      <button type="button" class="btn${f.side === 'long' ? ' active' : ''}" data-rside="long">Long</button>
      <button type="button" class="btn${f.side === 'short' ? ' active' : ''}" data-rside="short">Short</button>
      <button type="button" class="btn" data-rpass="1">Pass (Sit Out)</button>
    </div>
    <form id="f-replay" class="lv-pl-form">
      <label>Entry<input name="entry" inputmode="decimal" value="${esc(f.entry)}" placeholder="${esc(axp(sess.price))}"/></label>
      <label>Stop<input name="stop" inputmode="decimal" value="${esc(f.stop)}" placeholder="price"/></label>
      <label>Target<input name="target" inputmode="decimal" value="${esc(f.target)}" placeholder="price"/></label>
      <label>Hold bars<input name="hold" inputmode="numeric" value="${esc(f.hold)}" placeholder="${sess.default_hold_bars}"/></label>
      <label>Order<select name="mode"><option value="maker_alo" ${f.mode === 'maker_alo' ? 'selected' : ''}>Maker</option><option value="taker" ${f.mode === 'taker' ? 'selected' : ''}>Taker</option></select></label>
      <button class="btn go">Commit ${esc(f.side.toUpperCase())}</button>
    </form>
    <div class="lv-pl-h" style="margin-top:8px">As-Of Levels (Zero Lookahead)</div>
    <div class="lv-pl-list">${lvRows || '<p class="muted">No nearby levels.</p>'}</div>`;
}
function renderReplay() {
  const rp = S.replay, sess = rp.session;
  const ivBtns = ['15m', '1h', '1d'].map(iv => `<button type="button" class="btn${rp.interval === iv ? ' active' : ''}" data-riv="${iv}">${iv.toUpperCase()}</button>`).join('');
  $('tab-replay').innerHTML = `<div class="grid">
    <div class="c12 box" style="padding:10px 14px">
      <div class="lv-head">
        <h2>Blind Historical Bar-Replay Gym <span class="muted" style="font-weight:400;font-size:12px">· non-locked Binance intraday windows · zero lookahead</span></h2>
        <div class="lv-acts">${ivBtns}<button type="button" class="btn go" data-rnew="1">${rp.loading ? 'Sampling…' : 'New Blind Rep'}</button></div>
      </div>
      ${rp.error ? `<div class="notice bad" style="margin-top:6px">${esc(rp.error)}</div>` : ''}
    </div>
    <div class="c8 lv-stack">
      <div class="box">
        <div class="lv-head"><h2>${sess ? `${esc(sess.alias)} · ${esc(sess.interval.toUpperCase())} (Masked Clock)` : 'Masked Price Chart'}</h2><span class="lv-pill">${rp.resolved && rp.reveal ? esc(rp.reveal.coin + ' · ' + rp.reveal.asof_utc) : 'future bars hidden'}</span></div>
        <div id="rp-pc">${sess ? '' : '<p class="muted">Click <b>New Blind Rep</b> to sample a masked historical setup.</p>'}</div>
      </div>
      ${sess && sess.chart_read ? `<div class="box">${renderChartReadCard(sess.chart_read, { title: 'As-Of Chart Read (Zero Lookahead)', factorsOpen: false })}</div>` : ''}
    </div>
    <div class="c4 box">${replayControlHtml(rp)}</div>
    <div class="c12 box" id="rp-stats-box">${replayStatsHtml(rp.stats)}</div>
  </div>`;
  mountReplayChart();
}
async function loadReplayStats() {
  try { S.replay.stats = await api('replay/stats'); if (S.tab === 'replay') { const el = $('rp-stats-box'); if (el) el.innerHTML = replayStatsHtml(S.replay.stats); } } catch {}
}
async function startReplayNew() {
  const rp = S.replay;
  rp.loading = true; rp.error = ''; renderReplay();
  try {
    const res = await api('replay/new', { interval: rp.interval });
    rp.session = res;
    rp.bars = Array.isArray(res.visible_bars) ? res.visible_bars.slice() : [];
    rp.committed = null; rp.cursor = 0; rp.filled = false; rp.liveMae = null; rp.liveMfe = null;
    rp.resolved = false; rp.grading = null; rp.reveal = null;
    rp.form = { side: 'long', entry: '', stop: '', target: '', hold: String(res.default_hold_bars || ''), mode: 'maker_alo' };
  } catch (err) { rp.error = err.message; }
  rp.loading = false; renderReplay();
}
async function commitReplay(forceAction) {
  const rp = S.replay, sess = rp.session; if (!sess) return;
  const act = forceAction || rp.form.side || 'long';
  rp.error = '';
  const body = act === 'pass'
    ? { session_id: sess.session_id, action: 'pass', hold_bars: rp.form.hold ? +rp.form.hold : sess.default_hold_bars }
    : { session_id: sess.session_id, action: act, entry: rp.form.entry !== '' ? +rp.form.entry : sess.price,
        stop: +rp.form.stop, target: +rp.form.target, hold_bars: rp.form.hold ? +rp.form.hold : sess.default_hold_bars,
        order_mode: rp.form.mode || 'maker_alo' };
  try {
    rp.committed = await api('replay/commit', body);
    renderReplay();
  } catch (err) { rp.error = err.message; renderReplay(); }
}
async function stepReplay(steps) {
  const rp = S.replay, sess = rp.session; if (!sess || !rp.committed) return;
  rp.error = '';
  try {
    const res = await api('replay/step', { session_id: sess.session_id, steps });
    if (Array.isArray(res.new_bars) && res.new_bars.length) rp.bars = rp.bars.concat(res.new_bars);
    rp.cursor = res.cursor || rp.cursor;
    rp.filled = !!res.filled;
    rp.liveMae = res.live_mae_r; rp.liveMfe = res.live_mfe_r;
    if (res.resolved) {
      rp.resolved = true; rp.grading = res.grading || null; rp.reveal = res.reveal || null;
      if (res.stats) rp.stats = res.stats;
    }
    renderReplay();
  } catch (err) { rp.error = err.message; renderReplay(); }
}
const RENDER = {desk:renderDesk, trade:renderTrade, signals:renderSignals, carry:renderCarry, book:renderBook, lab:renderLab, odds:renderOdds, levels:renderLevels, replay:renderReplay};
function show(tab) {
  S.tab = tab;
  document.querySelectorAll('.tab').forEach(t => t.classList.toggle('on', t.id==='tab-'+tab));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab===tab));
  try { localStorage.setItem('crypto-desk-tab', tab); } catch {}
  paint();
  if (tab === 'odds') requestAnimationFrame(fitFans);
  if (tab === 'book') {
    if (!S.plans.loading && (!S.plans.data || (Date.now() - (S.plans.at || 0)) > 30000)) loadPlans(false);
  }
  if (tab === 'levels') {
    if (!S.levels.result && !S.levels.loading) runLevels();
    if (!S.levels.sweeps.autoRan && !S.levels.sweeps.loading) { S.levels.sweeps.autoRan = true; runSweeps(false); }
  }
  if (tab === 'replay') {
    if (!S.replay.stats) loadReplayStats();
  }
}
function paint(force) {
  if (!S.data) return; head(S.data);
  const pane = $('tab-'+S.tab);
  /* Do not redraw under someone who is typing or choosing */
  if (!force && pane.contains(document.activeElement) && ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (S.tab==='odds') { renderOdds(); return; }     /* needs no market scan */
  if (S.tab==='levels') { renderLevels(); return; }
  if (S.tab==='replay') { renderReplay(); return; }
  const s = S.data.snapshot; if (!s) return;
  RENDER[S.tab](s);
}
let timer = null;
async function load(force) {
  clearTimeout(timer); const seq = ++S.seq;
  try { const d = await api('overview'); if (seq!==S.seq) return; S.data = d; paint(force); }
  catch (e) { $('notices').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; }
  const busy = S.data && S.data.refreshing;
  timer = setTimeout(load, busy ? 2500 : document.hidden ? 60000 : 15000);
}
async function scan() { $('b-scan').disabled = true; showHudToast('Scanning crypto market…', 'info'); try { await api('refresh', {}); } catch (e) { $('notices').innerHTML = `<div class="notice bad">${esc(e.message)}</div>`; } load(); }

/* ── Ticket ───────────────────────────────────────────────────────────── */
function openDlg(html) { const d = $('dlg'); d.innerHTML = `<div class="dlg">${html}</div>`; if (!d.open) d.showModal(); }
const dlgHead = t => `<header><h2 id="dlg-title">${t}</h2><button class="btn" data-x>Close</button></header>`;
function ticketCooldownBanner(t) {
  const tg = t && t.tilt_guard ? t.tilt_guard : null;
  if (!tg || !tg.triggered) return '';
  const hi = tg.severity === 'high_tilt';
  const rTxt = (tg.reasons || []).map(x => esc(x)).join(' ');
  return `<div class="tilt-banner${hi ? ' high' : ''}">
    <div class="ec-banner-head"><span>SOFT COOLDOWN GUARD (${hi ? 'HIGH TILT' : 'SOFT COOLDOWN'})</span><span class="tier SPECULATIVE">${tg.consecutive_losses || 0} loss streak · ${ok(tg.daily_loss_util_pct) ? num(tg.daily_loss_util_pct, 0) : 0}% daily cap</span></div>
    <div>${rTxt}</div>
    <div class="muted" style="font-size:11.5px;margin-top:3px">${esc(tg.prompt || '')}</div>
    <label class="tilt-ack"><input type="checkbox" id="tk-tilt-ack"/> I paused and confirm this trade still passes my written rules (optional soft check)</label>
  </div>`;
}
function ticketHtml(t) {
  const hard = t.gates.filter(g=>g.hard), soft = t.gates.filter(g=>!g.hard);
  const act = hard.length ? `<p class="liq">This ticket cannot be opened, even on paper: ${hard.map(g=>esc(g.text)).join(' ')}</p>` :
    `${soft.length?`<label class="f">Why trade against this? ${soft.map(g=>esc(g.text)).join(' ')}<textarea id="tk-reason" rows="2" placeholder="Required. It is stored with the trade."></textarea></label>`:''}<button class="btn go" data-open="${esc(t.ticket_id)}">Open on paper</button>`;
  const copy = `<button class="btn" data-copy="${esc(t.summary_text)}">Copy plan</button>`;
  const cdHtml = ticketCooldownBanner(t);
  if (t.kind==='carry') return dlgHead(`${esc(t.coin)} funding carry`)+cdHtml+`<div class="two"><dl><dt>Buy spot</dt><dd>${num(t.spot_qty,4)} ${t.spot_pair?esc(t.spot_pair)+' at '+px(t.spot_px):'on a DEX'}</dd><dt>Short perp</dt><dd>${num(t.perp_qty,4)} at ${px(t.perp_px)}, ${num(t.perp_leverage,1)}x</dd><dt>Capital</dt><dd>${usd(t.capital_usd,2)}</dd><dt>Perp margin</dt><dd>${usd(t.perp_margin_usd,2)}</dd></dl><dl><dt>Net yield</dt><dd>${spct(t.net_capital_apr)} a year</dd><dt>Breakeven</dt><dd>${hrs(t.breakeven_hours)}</dd><dt>Round-trip cost</dt><dd>${usd(t.round_trip_cost_usd,2)}</dd><dt>Add margin at</dt><dd class="warn">${px(t.rebalance_px)}</dd><dt>Perp liquidation</dt><dd class="liq">${px(t.perp_liq_px)}</dd></dl></div><h3>Exit rules</h3>${t.exit_rules.map(x=>`<p>${esc(x)}</p>`).join('')}${t.warnings.map(x=>`<p class="warn">${esc(x)}</p>`).join('')}<div style="margin-top:14px">${act} ${copy}</div><p class="err" id="tk-err" role="alert"></p>`;
  return dlgHead(`${esc(t.coin)} ${esc(t.side)}, ${esc(t.playbook_name)}`)+cdHtml+`<p class="muted">${esc(t.rationale)}</p>${rail(t.rail,true)}
  <div class="row2" style="margin:14px 0"><label class="f">Risk per trade: <b id="rk-v">${num(S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct)}%</b>${t.risk_pct < (S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct)-0.001 ? `, throttled to ${num(t.risk_pct)}%` : ''}<input type="range" id="rk" min="0.25" max="5" step="0.25" value="${S.ticket.risk_pct ?? S.data.snapshot.profile.risk_per_trade_pct}"/></label><label class="f">Leverage (safe up to ${num(t.max_safe_leverage)}x)<input type="number" id="lv" min="1" step="0.1" value="${num(t.leverage)}"/></label><label class="f">Order<select id="om"><option value="maker_alo" ${t.order_mode==='maker_alo'?'selected':''}>Resting, post-only</option><option value="taker" ${t.order_mode==='taker'?'selected':''}>Cross the spread</option></select></label></div>
  <div class="two"><div><h3>Orders</h3><table><tbody>${t.rungs.map(r=>`<tr><td>${t.side==='long'?'Buy':'Sell'} ${num(r.qty,6).replace(/\.?0+$/,'')}</td><td class="n">at ${px(r.px)}</td><td class="n muted">${usd(r.notional_usd)}</td></tr>`).join('')||'<tr><td class="muted">Too small to place.</td></tr>'}</tbody></table>
  <dl style="margin-top:8px"><dt>Position</dt><dd>${usd(t.notional_usd)} at ${num(t.leverage)}x isolated</dd><dt>Margin</dt><dd>${usd(t.margin_usd,2)}</dd><dt>Stop, market</dt><dd>${px(t.stop_px)} (${pct(t.stop_dist_frac)})</dd><dt>Take profit</dt><dd>${ok(t.target_px)?px(t.target_px):'none, exits by clock'}</dd><dt>Clock exit</dt><dd>${when(t.time_exit_ms)}</dd><dt>Liquidation</dt><dd class="liq">${t.liq_px>0?px(t.liq_px)+' ('+num(t.stop_to_liq_ratio,1)+' stops away)':'none at entry'}</dd><dt>Loss at stop, with costs</dt><dd>${usd(t.risk_usd,2)}</dd><dt>Expected value</dt><dd>${susd(t.maker_net_ev_usd,2)} resting, ${susd(t.taker_net_ev_usd,2)} crossing</dd><dt>Round-trip cost</dt><dd>${num(t.round_trip_cost_bps,1)} bps</dd><dt>Funding</dt><dd>${spct(t.funding_apr,0)} a year${ok(t.carry_breakeven_hours)?', pays the costs in '+hrs(t.carry_breakeven_hours):''}</dd></dl></div>
  <div><h3>Checks</h3>${t.checklist.map(x=>`<div class="check"><i class="${x.ok?'good':'liq'}">${x.ok?'✓':'✕'}</i><span>${esc(x.label)}</span><span>${esc(x.detail)}</span></div>`).join('')}${t.warnings.map(x=>`<p class="warn" style="margin-top:8px">${esc(x)}</p>`).join('')}</div></div>
  <div style="margin-top:16px">${act} ${copy}</div><p class="err" id="tk-err" role="alert"></p>`;
}
async function stage() {
  const q = S.ticket; const body = {coin:q.coin, side:q.side, risk_pct:q.risk_pct, leverage:q.leverage, order_mode:q.order_mode};
  try { const t = q.call ? await api('stage-call', body) : q.manual ? await api('stage-manual', {...body, stop_px:q.stop_px, target_px:q.target_px, hold_hours:q.hold_hours}) : await api('stage', {...body, playbook_id:q.playbook_id}); openDlg(ticketHtml(t)); }
  catch (e) { const el = $('tk-err') || $('cp-err'); if (el) el.textContent = e.message; else openDlg(dlgHead('Cannot stage this')+`<p class="liq">${esc(e.message)}</p>`); }
}

/* ── Coin panel ───────────────────────────────────────────────────────── */
const CALL_COINS = ['BTC','ETH','SOL'];
function callHtml(k) {
  const o = k.odds, li = (xs, cls) => xs.map(x=>`<li class="${cls}">${esc(x)}</li>`).join('');
  return `<p><b class="${k.evidence==='supported'?'good':k.evidence==='weak'?'warn':'muted'}">${esc(k.headline)}</b></p><p class="muted">${esc(k.evidence_text)}</p><dl>${k.side?`
    <dt>Size</dt><dd>${esc(k.side)} ${num(k.qty,4)} ${esc(k.coin)}, about ${usd(k.notional_usd)}</dd><dt>Risk at the stop</dt><dd>${usd(k.risk_usd,2)} (${num(k.risk_pct,2)}%)</dd>
    <dt>Exit</dt><dd>stop ${px(k.stop_px)} (${pct(k.stop_frac,1)} away), or after ${k.hold_days} days</dd><dt>Lean ends if</dt><dd>a daily close ${k.side==='long'?'below':'above'} ${px(k.flip_px)}</dd>`:''}
    <dt>Options, one week</dt><dd>${o?`${pct(o.p_below,0)} finish lower, normal move ${pct(o.sd_frac,1)}${ok(o.p_touch_stop)?`, ${pct(o.p_touch_stop,0)} touch the stop`:''}<br/><span class="muted">A price, not a checked forecast; Deribit's ranges ran too wide in the 2021 to 2026 check. Use 7 Odds for checked odds.</span>`:'unavailable'}</dd></dl>
    ${k.side?`<div class="two"><div><h3>For</h3><ul>${li(k.reasons_for,'')}</ul></div><div><h3>Against</h3><ul>${li(k.reasons_against,'')}</ul></div></div><button class="btn go" data-call="${esc(k.coin)}|${k.risk_pct}">Size this on paper</button>`:''}
    <p class="muted">${k.logged} weekly calls logged. Their results stay unread until ${esc(k.read_date)}.</p>`;
}
async function loadCall(c) {
  const put = h => { const el = $('cc-call'); if (el && S.coin===c) el.innerHTML = h; };
  try { const k = await api('call/'+encodeURIComponent(c)); put(callHtml(k)); } catch (e) { put(`<p class="liq">${esc(e.message)}</p>`); }
}
async function coinPanel(c) {
  S.coin = c; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Reading the market…</p>');
  let d; try { d = await api('coin/'+encodeURIComponent(c)); } catch (e) { openDlg(dlgHead(esc(c))+`<p class="liq">${esc(e.message)}</p>`); return; }
  if (S.coin!==c) return;
  const dp = d.atr14 ? d.atr14*2 : d.mark_px*0.05, sug = side => Number((side==='long'?d.mark_px-dp:d.mark_px+dp).toPrecision(5));
  openDlg(dlgHead(`${esc(c)} ${px(d.mark_px)} <span class="${sgn(d.return_24h)}">${spct(d.return_24h)}</span>`)+`
  ${CALL_COINS.includes(c)?'<h3>Coin call</h3><div id="cc-call"><p class="muted scanning">Reading the trend and the options…</p></div>':''}<div id="ch-px"></div>
  ${d.chart_read ? renderChartReadCard(d.chart_read, { compact: true, title: 'Daily Chart Read', actionsHtml: `<button type="button" class="btn go" data-levels="${esc(c)}">Open Full Levels &amp; Timeframes</button>` }) : ''}
  <div class="two" style="margin-top:12px"><dl><dt>Funding now</dt><dd>${spct(d.funding_apr)} a year</dd><dt>7-day average</dt><dd>${spct(d.funding_7d_avg_apr)}</dd><dt>Realized vol, 20 days</dt><dd>${pct(d.rv20,0)}</dd><dt>Daily range (ATR)</dt><dd>${pct(d.atr_pct)}</dd></dl><dl><dt>Open interest</dt><dd>${big(d.open_interest_usd)}</dd><dt>24h volume</dt><dd>${big(d.day_volume_usd)}</dd><dt>Spread</dt><dd>${ok(d.spread_bps)?num(d.spread_bps,1)+' bps':na}</dd><dt>Venue maximum</dt><dd>${d.max_leverage}x</dd></dl></div>
  <div class="two"><div><h3>Funding, last 7 days</h3><div id="ch-f"></div><p class="muted">Above zero, longs pay shorts.</p></div><div><h3>Highest safe leverage by stop distance</h3><div id="ch-lv"></div></div></div>
  <h3>Plan your own trade</h3><form id="f-man"><div class="row2"><label class="f">Side<select name="side"><option>long</option><option>short</option></select></label><label class="f">Stop price<input name="stop_px" type="number" step="any" required value="${sug('long')}"/></label><label class="f">Target price, optional<input name="target_px" type="number" step="any"/></label><label class="f">Hold, hours<input name="hold_hours" type="number" min="1" value="72"/></label><button class="btn go" style="margin-bottom:10px">Size it</button><button type="button" class="btn" style="margin-bottom:10px" data-sim="${esc(c)}">Open in Trade Lab</button></div></form><p class="err" id="cp-err" role="alert"></p>
  <h3>Cost to trade right now</h3>${d.slippage.length?`<table><thead><tr><th>Size</th><th class="n">Buy slippage</th><th class="n">Sell slippage</th></tr></thead><tbody>${d.slippage.map(x=>`<tr><td>${usd(x.notional)}</td><td class="n">${ok(x.entry_slippage_bps)?num(x.entry_slippage_bps,1)+' bps':na}</td><td class="n">${ok(x.exit_slippage_bps)?num(x.exit_slippage_bps,1)+' bps':na}${x.fully_filled?'':' <span class="liq">book too thin</span>'}</td></tr>`).join('')}</tbody></table>`:'<p class="muted">The order book could not be read.</p>'}`);
  pcMount('ch-px', 'coin:' + c, {kind:'candles', height:240, fmt:axp, label:c+' daily candles', empty:'No daily bars for '+c+' yet.',
    data:(d.candles||[]).filter(k=>ok(k.t)&&ok(k.o)&&ok(k.h)&&ok(k.l)&&ok(k.c)).map(k=>({time:Math.floor(k.t/1000), open:k.o, high:k.h, low:k.l, close:k.c}))});
  chart('ch-f', {kind:'bar', h:130, zero:true, series:[{name:'Funding', pts:d.funding_7d.map((k,i)=>[i,k.apr])}], yf:v=>pct(v,0), label:'Hourly funding, yearly rate', tip:(p,i)=>`${when(d.funding_7d[i].t)}: ${spct(p[1])} a year`, empty:'No funding history.'});
  chart('ch-lv', {h:170, series:[{name:'long', color:'var(--long)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.long])},{name:'short', color:'var(--short)', pts:d.leverage_curve.map(k=>[k.stop_pct,k.short])}], yf:v=>num(v,0)+'x', xf:v=>num(v,0)+'% stop', label:'Highest safe leverage by stop distance', tip:p=>{const k=d.leverage_curve.find(q=>q.stop_pct===p[0]); return `${p[0]}% stop: long ${num(k.long,1)}x, short ${num(k.short,1)}x`;}});
  if (CALL_COINS.includes(c)) loadCall(c);
  $('f-man').side.onchange = e => { $('f-man').stop_px.value = sug(e.target.value); };
}

/* ── Events ───────────────────────────────────────────────────────────── */
document.addEventListener('toggle', e => {
  const t = e.target;
  if (t && t.id === 'lv-dr-says') S.levels.drawers.says = !!t.open;
  else if (t && t.id === 'lv-dr-tested') S.levels.drawers.tested = !!t.open;
}, true);
document.addEventListener('click', async e => {
  const t = e.target.closest('button,a,td[data-hm],[data-lvpick],[data-lvraw],[data-lvlayer],[data-lvclear],[data-lvradar]'); if (!t) return;
  const ds = t.dataset || {};
  const lvPickAttr = t.getAttribute('data-lvpick');
  const lvRawAttr = t.getAttribute('data-lvraw');
  if (lvPickAttr !== null) {
    const item = S.levels.pickItems[+lvPickAttr];
    if (item) selectLadderLevel(item);
  }
  else if (lvRawAttr !== null) {
    const [p, k, lbl, pt, u] = lvRawAttr.split('|');
    selectLadderLevel({ price: +p, kind: k || 'Level', label: lbl || 'Level', p_touch: pt ? +pt : null, usd: u ? +u : null });
  }
  else if (ds.lvview) {
    S.levels.view = ds.lvview === 'ladder' ? 'ladder' : 'chart';
    try { localStorage.setItem('crypto-levels-view', S.levels.view); } catch {}
    paintLevels();
  }
  else if (ds.lviv) {
    S.levels.iv = LV_IV_WORD[ds.lviv] ? ds.lviv : '1d';
    if (S.levels.view !== 'chart') S.levels.view = 'chart';
    paintLevels();
  }
  else if (ds.crsetup) {
    const read = lvActiveChartRead(S.levels);
    const s = read && Array.isArray(read.quick_setups) ? read.quick_setups.find(x => x.side === ds.crsetup) : null;
    if (s) {
      Object.assign(S.levels.plan, { entry: '', stop: String(s.stop), target: String(s.target), ctx: s.stop_key || '', tctx: s.target_key || '' });
      S.levels.planRes = null; S.levels.planErr = ''; S.levels.planLogged = false;
      paintPlan();
      autoCheckPlanIfReady();
    }
  }
  else if (ds.lvzoom) {
    S.levels.zoom = ds.lvzoom === 'fit' ? 'fit' : 'recent';
    if (S.levels.result) pcZoom('levels:' + S.levels.result.coin + ':' + (S.levels.iv || '1d'), S.levels.zoom);
    paintLevels();
  }
  else if (ds.lvpullback) { S.levels.showPullback = !S.levels.showPullback; paintLevels(); }
  else if (ds.lvlayer) {
    if (ds.lvlayer in S.levels.layers) { S.levels.layers[ds.lvlayer] = !S.levels.layers[ds.lvlayer]; paintLevels(); }
  }
  else if (ds.lvclear) { S.levels.pick = null; syncChartOverlays(); const el = $('lv-inspector'); if (el && S.levels.result) el.innerHTML = levelInspectorCard(S.levels.result); }
  else if (ds.lvplan) { const [role, p, key] = ds.lvplan.split('|'); setPlanLine(role, +p, key); autoCheckPlanIfReady(); }
  else if (ds.lvplanpick) { const pk = S.levels.pick; if (pk) { setPlanLine(ds.lvplanpick, pk.price, pk.card_key || ''); autoCheckPlanIfReady(); } }
  else if (ds.planclear) { clearPlan(); }
  else if (ds.plancheck) { runPlanCard(); }
  else if (ds.planexport) { planExport(ds.planexport); }
  else if (ds.plansuggest) { runSuggest(); }
  else if (ds.planuse) { useSuggested(ds.planuse); }
  else if (ds.planlog) { planLog(); }
  else if (ds.openjournal) {
    show('book');
    loadPlans(false);
    requestAnimationFrame(() => { const el = $('book-plans-wrap'); if (el && el.scrollIntoView) el.scrollIntoView({ behavior: 'smooth', block: 'start' }); });
  }
  else if (ds.plansrefresh) { loadPlans(true); }
  else if (ds.plansfilter) { S.plans.filter = ds.plansfilter; paintPlanJournal(); }
  else if (ds.riv) { S.replay.interval = ds.riv; renderReplay(); }
  else if (ds.rnew) { startReplayNew(); }
  else if (ds.rside) { S.replay.form.side = ds.rside; renderReplay(); }
  else if (ds.rpass) { commitReplay('pass'); }
  else if (ds.rstep !== undefined) { stepReplay(+ds.rstep); }
  else if (ds.rset) { const [role, p] = ds.rset.split('|'); S.replay.form[role] = String(p); renderReplay(); }
  else if (ds.lvradar) {
    S.levels.sweeps.open = !S.levels.sweeps.open;
    const rad = $('levels-radar');
    if (rad) { rad.innerHTML = sweepsRadar(S.levels); if (rad.scrollIntoView) rad.scrollIntoView({behavior:'smooth', block:'nearest'}); }
  }
  else if (ds.tab) show(ds.tab);
  else if (ds.sim) { const [c, sd, sp] = ds.sim.split('|'); openTradeLab(c, sd, sp); }
  else if (ds.odds) { Object.assign(S.odds, {coin:ds.odds, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); }
  else if (ds.lvcoin || ds.levels) { if ($('dlg') && $('dlg').open) $('dlg').close(); S.levels.coin = ds.lvcoin || ds.levels; S.levels.result = null; S.levels.pick = null; show('levels'); syncLevelsHeader(); runLevels(); }
  else if (ds.lvmap) { try { await api('levels-map', {}); } catch {} pollLevels(); }
  else if (ds.lvsweeps) { runSweeps(true); }
  else if (ds.lvodds) { const [c, sd, st, tg] = ds.lvodds.split('|'); Object.assign(S.odds, {coin:c, side:sd, stop_px:st, target_px:tg, result:null}); show('odds'); runOdds(); }
  else if (ds.tlMode) {
    if (ds.tlMode === 'both') S.sim.compare_both = true;
    else { S.sim.compare_both = false; S.sim.side = ds.tlMode; }
    syncTradeControls(); runSim();
  }
  else if (ds.tlCoin) { S.sim.coin = ds.tlCoin; syncTradeControls(); runSim(); }
  else if (ds.flipSide) { S.sim.side = ds.flipSide; syncTradeControls(); runSim(); }
  else if (ds.hm) { const [sp, hh] = ds.hm.split('|'); S.sim.stop_pct = +sp; S.sim.hold_hours = +hh; syncTradeControls(); runSim(); }
  else if (t.id === 'b-tl-run') runSim();
  else if (t.id === 'b-tl-stage') {
    const r = S.sim.result; if (!r || !r.primary) return;
    const pl = r.primary.plan;
    S.coin = null;
    S.ticket = {manual:true, coin:pl.coin, side:pl.side, stop_px:pl.stop_px, target_px:ok(pl.target_px)?pl.target_px:undefined, hold_hours:pl.hold_hours, risk_pct:pl.risk_pct, leverage:pl.leverage, order_mode:pl.order_mode};
    openDlg(dlgHead(esc(pl.coin)) + '<p class="muted scanning">Pricing against the live book…</p>');
    stage();
  }
  else if (ds.coin) coinPanel(ds.coin);
  else if (ds.stage) { const [p,c,sd] = ds.stage.split('|'); S.coin=null; S.ticket={playbook_id:p, coin:c, side:sd||undefined}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.call) { const [c,rk] = ds.call.split('|'); S.ticket={call:true, coin:c, risk_pct:+rk}; openDlg(dlgHead(esc(c))+'<p class="muted scanning">Pricing against the live book…</p>'); stage(); }
  else if (ds.hr) { const [c,sd] = ds.hr.split('|'); if (!confirm(`Open a ${sd} paper bet on ${c}? It can lose its whole ${usd(S.data.snapshot.high_risk.stake_usd)} stake.`)) return; t.disabled = true; try { await api('high-risk/open', {coin:c, side:sd}); load(true); } catch (err) { t.disabled=false; alert(err.message); } }
  else if ('x' in ds) { S.coin=null; $('dlg').close(); }
  else if (ds.open) { t.disabled = true; try { await api('paper/open', {ticket_id:ds.open, reason:($('tk-reason')||{}).value}); $('dlg').close(); show('book'); load(true); showHudToast('Paper position opened', 'good'); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (ds.close) {
    const row = [...S.data.snapshot.paper.open, ...S.data.snapshot.high_risk.open].find(p=>p.id===+ds.close); if (!row) return;
    if (row && row.status==='working') { try { await api('paper/close', {id:+ds.close}); load(true); showHudToast('Order cancelled', 'info'); } catch (err) { alert(err.message); } return; }
    openDlg(dlgHead(`Close ${esc(row.coin)} ${esc(row.side)}`)+`<p>Closes at what the live order book pays for this size, with taker fees.</p><label class="f">Why<select id="cl-tag"><option value="">Choose…</option>${S.data.close_tags.map(x=>`<option value="${esc(x)}">${words(x)}</option>`).join('')}</select></label><label class="f">Note<input id="cl-note" maxlength="200"/></label><button class="btn go" data-doclose="${row.id}">Close on paper</button><p class="err" id="tk-err" role="alert"></p>`);
  }
  else if (ds.doclose) { t.disabled = true; try { await api('paper/close', {id:+ds.doclose, tag:$('cl-tag').value, note:$('cl-note').value}); $('dlg').close(); load(true); showHudToast('Paper position closed', 'good'); } catch (err) { t.disabled=false; $('tk-err').textContent = err.message; } }
  else if (t.id === 'b-cmd') openCryptoCmd();
  else if (ds.cmdrun) { $('cmd-dlg').close(); runCryptoCmd(ds.cmdrun); }
  else if (ds.copy) { try { await navigator.clipboard.writeText(ds.copy); t.textContent='Copied'; showHudToast('Plan copied to clipboard', 'good'); } catch { t.textContent='Copy failed'; showHudToast('Copy blocked by browser', 'warn'); } }
});
function readTradeInput(t, immediate) {
  const nm = t.name; if (!nm) return;
  if (nm === 'coin') S.sim.coin = t.value;
  else if (nm === 'stop_pct') S.sim.stop_pct = +t.value;
  else if (nm === 'target_r') S.sim.target_r = t.value === '' ? null : +t.value;
  else if (nm === 'hold_hours') S.sim.hold_hours = +t.value;
  else if (nm === 'leverage') S.sim.leverage = t.value;
  else if (nm === 'risk_pct') S.sim.risk_pct = t.value ? +t.value : null;
  else if (nm === 'order_mode') S.sim.order_mode = t.value;
  else if (nm === 'view_drift_pct') S.sim.view_drift_pct = +t.value;
  else if (nm === 'view_vol_mult') S.sim.view_vol_mult = +t.value;
  syncTradeControls();
  if (immediate) runSim(); else scheduleSim(220);
}
document.addEventListener('change', async e => {
  const t = e.target;
  if (t.dataset && t.dataset.planmeta) { S.levels.plan[t.dataset.planmeta] = t.value; return; }
  if (t.form && t.form.id === 'tl-form') { readTradeInput(t, t.tagName === 'SELECT'); return; }
  if (t.dataset && t.dataset.tag && t.value) { try { await api('paper/tag', {id:+t.dataset.tag, tag:t.value}); } catch (err) { alert(err.message); } t.blur(); load(true); }
  if (t.id==='odds-lev-slider') { S.odds.leverage = String(t.value); const f = $('f-odds'); if (f && f.leverage) f.leverage.value = String(t.value); runOdds(); return; }
  if (!S.ticket) return;
  if (t.id==='rk') { S.ticket.risk_pct = +t.value; stage(); }
  if (t.id==='lv') { S.ticket.leverage = +t.value || undefined; stage(); }
  if (t.id==='om') { S.ticket.order_mode = t.value; stage(); }
});
document.addEventListener('input', e => {
  const t = e.target;
  if (t.form && t.form.id === 'tl-form' && t.type === 'range') { readTradeInput(t, false); return; }
  if (t.id==='rk') $('rk-v').textContent = num(+t.value)+'%';
  if (t.id==='odds-lev-slider') { const el = $('odds-lev-val'); if (el) el.textContent = num(+t.value, 0)+'x'; }
  if (t.id==='cmd-input') paintCryptoCmd(t.value);
});
document.addEventListener('input', e => {
  const t = e.target;
  if (t.dataset && t.dataset.planmeta) { S.levels.plan[t.dataset.planmeta] = t.value; return; }
  const f = t.form; if (f && f.id==='f-odds' && t.name) S.odds[t.name] = t.value;
  if (f && f.id==='f-plan' && t.name in S.levels.plan) { S.levels.plan[t.name] = t.value.trim(); S.levels.planRes = null; syncChartOverlays(); }
  if (f && f.id==='f-replay' && t.name in S.replay.form) { S.replay.form[t.name] = t.value.trim(); mountReplayChart(); }
});
document.addEventListener('submit', async e => {
  e.preventDefault(); const f = e.target;
  if (f.id==='tl-form') { runSim(); return; }
  if (f.id==='f-replay') { const v = Object.fromEntries(new FormData(f)); ['entry','stop','target','hold','mode'].forEach(k => { S.replay.form[k] = String(v[k] ?? '').trim(); }); commitReplay(); return; }
  if (f.id==='f-levels') { const c = (new FormData(f).get('coin') || '').trim(); if (c) { S.levels.coin = c; S.levels.result = null; S.levels.pick = null; document.activeElement.blur(); syncLevelsHeader(); runLevels(); } return; }
  if (f.id==='f-odds') { Object.assign(S.odds, Object.fromEntries(new FormData(f))); document.activeElement.blur(); runOdds(); return; }
  if (f.id==='f-plan') { const v = Object.fromEntries(new FormData(f)); ['entry','stop','target','hold','risk'].forEach(k => { S.levels.plan[k] = String(v[k] ?? '').trim(); }); document.activeElement.blur(); runPlanCard(); return; }
  if (f.id==='f-man') { const v = Object.fromEntries(new FormData(f)); S.ticket = {manual:true, coin:S.coin, side:v.side, stop_px:v.stop_px, target_px:v.target_px, hold_hours:v.hold_hours}; $('cp-err').textContent=''; stage(); }
  if (f.id==='f-prof') { const m = $('prof-msg'); try { await api('profile', Object.fromEntries(new FormData(f))); m.className='good'; m.textContent='Saved. The next scan uses these settings.'; document.activeElement.blur(); showHudToast('Settings saved', 'good'); scan(); } catch (err) { m.className='liq'; m.textContent = err.message; } }
});
const CRYPTO_CMDS = [
  {q:'levels BTC', desc:'BTC key levels, HL liquidations, positioning & sweeps'},
  {q:'sweeps', desc:'Scan majors for fresh 15m/1h sweep & reclaim setups'},
  {q:'odds BTC', desc:'BTC 7-day calibrated odds & fan cone'},
  {q:'odds ETH', desc:'ETH 7-day calibrated odds & fan cone'},
  {q:'odds SOL', desc:'SOL 7-day odds & crowding flags'},
  {q:'trade BTC', desc:'Open BTC in Trade Lab simulator'},
  {q:'trade ETH', desc:'Open ETH in Trade Lab simulator'},
  {q:'decide', desc:'Switch to [★] Unified Decision Hub'},
  {q:'desk', desc:'Switch to [A] Wealthsimple TFSA Desk'},
  {q:'guide', desc:'Open [?] Platform Guide'},
  {q:'scan', desc:'Trigger a fresh market scan'},
  {q:'theme', desc:'Cycle Dark / Slate / Paper theme'},
  {q:'density', desc:'Toggle Comfortable / Compact density'},
];
function paintCryptoCmd(raw) {
  const box = $('cmd-list'); if (!box) return;
  const q = String(raw || '').trim(), ql = q.toLowerCase();
  const rows = [];
  if (q && !['decide','desk','guide','scan','theme','density'].includes(ql)) rows.push({q, desc:`Run "${q}"`});
  for (const c of CRYPTO_CMDS) { if (!ql || c.q.toLowerCase().includes(ql) || c.desc.toLowerCase().includes(ql)) rows.push(c); }
  box.innerHTML = rows.slice(0, 9).map(r => `<button type="button" class="cmd-item" data-cmdrun="${esc(r.q)}"><b class="mono">${esc(r.q)}</b><span class="muted" style="font-size:12px">${esc(r.desc)}</span></button>`).join('');
}
function openCryptoCmd() {
  const d = $('cmd-dlg'); if (!d) return;
  d.innerHTML = `<input id="cmd-input" class="cmd-input" placeholder="Type odds BTC, trade ETH, SOL, decide, desk, density…" autocomplete="off"/><div id="cmd-list" class="cmd-list"></div><div style="padding:6px 12px;border-top:1px solid var(--line);font-size:11px;display:flex;gap:12px" class="muted"><span><span class="kbd">Enter</span> run</span><span><span class="kbd">Esc</span> close</span></div>`;
  paintCryptoCmd(''); d.showModal();
  const inp = $('cmd-input');
  if (inp) { inp.focus(); inp.onkeydown = ev => { if (ev.key === 'Enter') { ev.preventDefault(); d.close(); runCryptoCmd(inp.value); } }; }
}
function runCryptoCmd(raw) {
  const txt = String(raw || '').trim(), low = txt.toLowerCase();
  if (!txt) return;
  if (low === 'decide') { location.href = '/decide'; return; }
  if (low === 'desk') { location.href = '/desk'; return; }
  if (low === 'guide') { location.href = '/guide#crypto'; return; }
  if (low === 'scan') { scan(); return; }
  if (low === 'theme') { theme(); return; }
  if (low === 'density') { toggleDensity(); return; }
  if (low === 'sweeps') { show('levels'); runSweeps(true); return; }
  const parts = txt.split(/\s+/);
  if (parts[0].toLowerCase() === 'odds' && parts[1]) {
    Object.assign(S.odds, {coin:parts[1].toUpperCase(), side:'', stop_px:'', target_px:'', result:null});
    show('odds'); runOdds(); return;
  }
  if (parts[0].toLowerCase() === 'trade' && parts[1]) { openTradeLab(parts[1].toUpperCase()); return; }
  if (parts[0].toLowerCase() === 'levels' && parts[1]) { S.levels.coin = parts[1]; S.levels.result = null; S.levels.pick = null; show('levels'); syncLevelsHeader(); runLevels(); return; }
  const sym = parts[0].toUpperCase();
  if (['BTC','ETH','SOL'].includes(sym)) { Object.assign(S.odds, {coin:sym, side:'', stop_px:'', target_px:'', result:null}); show('odds'); runOdds(); return; }
  coinPanel(sym);
}

document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openCryptoCmd(); return; }
  if (e.ctrlKey||e.metaKey||e.altKey||['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)||$('dlg').open||($('cmd-dlg')&&$('cmd-dlg').open)) return;
  if (e.key==='/') { e.preventDefault(); openCryptoCmd(); return; }
  if (S.tab === 'levels' && e.shiftKey && (e.key === 'S' || e.key === 'T')) { planKey(e); return; }
  const tabs = ['desk','trade','signals','carry','book','lab','odds','levels','replay'];
  if (tabs[+e.key-1]) show(tabs[+e.key-1]);
  else if (e.key==='d') location.href = '/decide';
  else if (e.key==='a') location.href = '/desk';
  else if (e.key==='g') location.href = '/guide#crypto';
  else if (e.key==='s') scan();
  else if (e.key==='t') theme();
});
/*THEME_JS*/
$('b-scan').onclick = scan; $('b-theme').onclick = theme; $('b-density').onclick = toggleDensity;
if ($('cmd-dlg')) $('cmd-dlg').addEventListener('click', e => { if (e.target === $('cmd-dlg')) $('cmd-dlg').close(); });
addEventListener('resize', () => paint());
document.addEventListener('visibilitychange', () => { if (!document.hidden) load(); });
let first = 'desk'; try { first = localStorage.getItem('crypto-desk-tab') || 'desk'; } catch {}
const hash = new URLSearchParams(location.hash.slice(1)); if (hash.get('tab')) first = hash.get('tab');
show(RENDER[first] ? first : 'desk'); load();
(async () => { try { const w = await api('weather'); if ((w.lines || []).length) { $('weather-bar').textContent = w.lines.join('  ·  '); const ctxDeck = $('crypto-ctx'); if (ctxDeck) ctxDeck.style.display = ''; } } catch {} })();
if (S.tab==='odds') { const c = (hash.get('coin')||'').toUpperCase(); if (['BTC','ETH','SOL'].includes(c)) S.odds.coin = c; runOdds(); }
else if (S.tab==='levels' && hash.get('coin')) { S.levels.coin = hash.get('coin'); S.levels.result = null; runLevels(); }
else if (hash.get('coin')) coinPanel(hash.get('coin'));
</script>
</body>
</html>
""".replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*FAN_CSS*/", FAN_CSS).replace("/*UI_KIT_JS*/", UI_KIT_JS).replace("/*FAN_JS*/", FAN_JS).replace("/*THEME_JS*/", theme_js("crypto-desk-theme"))

__all__ = ["CRYPTO_HTML"]
