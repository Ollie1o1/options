"""Page-specific CSS for /crypto beyond the shared chrome and fan chart CSS.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

STYLES = r"""/*SHARED_CSS*/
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
.lv-tog:disabled { opacity:.55; cursor:default; border-style:dashed; font-weight:500; }
.lv-tog:not(:disabled):hover { opacity:1; border-color:var(--line-strong); color:var(--ink); }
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
.coin-answer { font-size: 19px; line-height: 1.3; font-weight: 700; color: var(--strong); margin: 0 0 6px; }
.coin-now td { background: var(--bg); color: var(--amber); }
.linkish { background: none; border: 0; padding: 0; font: inherit; color: var(--strong); text-decoration: underline; text-underline-offset: 3px; cursor: pointer; }
"""
