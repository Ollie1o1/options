"""Page-specific CSS for /decide beyond the shared chrome and fan chart CSS.

Fragments of the one compiled `DECIDE_HTML` (`src/decision_hub/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

STYLES = r"""/*SHARED_CSS*/
.cardset { display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }
.item { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:var(--radius); padding:13px 15px; display:flex; flex-direction:column; gap:6px; box-shadow:var(--shadow); min-width:0; }
.item.t1 { border-left-color:var(--good); } .item.t2 { border-left-color:var(--amber); } .item.t3 { border-left-color:var(--blue); }
.item .top { display:flex; align-items:flex-start; justify-content:space-between; gap:10px; flex-wrap:nowrap; }
.item-meta { display:flex; flex-wrap:wrap; align-items:center; gap:5px 8px; flex:1 1 0; min-width:0; }
.item .top .btn { flex-shrink:0; margin-left:0; }
.item-tape { display:flex; align-items:center; justify-content:space-between; gap:10px; padding:6px 9px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 65%,transparent); border-radius:5px; }
.item-px { display:flex; align-items:baseline; gap:7px; font-family:var(--font-mono); font-size:12.5px; }
.checks { display:grid; grid-template-columns:repeat(auto-fit,minmax(195px,1fr)); gap:10px; margin:12px 0; }
.chk { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:10px 12px; min-width:0; }
.chk.green { border-left-color:var(--good); } .chk.amber { border-left-color:var(--warn); } .chk.red { border-left-color:var(--bad); }
.vbanner { padding:12px 15px; border-radius:6px; border:1px solid var(--line); border-left:4px solid var(--line); background:var(--panel); display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; }
.vbanner.PROCEED { border-left-color:var(--good); } .vbanner.WAIT { border-left-color:var(--warn); }
.vbanner.RESIZE_OR_SWITCH { border-left-color:var(--amber); } .vbanner.PASS { border-left-color:var(--bad); }
.vbanner.PAPER_ONLY { border-left-color:var(--amber); border-left-style:dashed; }
.vbanner-head { flex:1 1 300px; min-width:0; color:var(--strong); }
.vbanner-acts { display:flex; gap:8px; flex-wrap:wrap; flex-shrink:0; margin-left:auto; }
.vtabs { display:grid; grid-template-columns:repeat(auto-fit,minmax(240px,1fr)); gap:10px 12px; margin:10px 0 14px; }
.vcard { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; cursor:pointer; transition:border-color .12s ease; min-width:0; }
.vcard:hover { border-color:var(--amber); }
.vcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); background:color-mix(in srgb,var(--amber) 6%,var(--bg)); }
.vcard.blk { opacity:.68; }
.rcards { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:12px; margin:10px 0 12px; }
.rcard { background:var(--bg); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:6px; padding:11px 13px; cursor:pointer; display:flex; flex-direction:column; gap:5px; transition:border-color .12s ease; min-width:0; }
.rcard:hover { border-color:var(--amber); }
.rcard.rank1 { border-left-color:var(--good); }
.rcard.on { border-color:var(--amber); box-shadow:inset 0 0 0 1px var(--amber); background:color-mix(in srgb,var(--amber) 6%,var(--bg)); }
.rcard.unavail { opacity:.62; cursor:default; }
.rcard.unavail:hover { border-color:var(--line); }
.score-pill { margin-left:auto; padding:2px 7px; border-radius:4px; font-size:11px; font-weight:700; background:var(--panel); border:1px solid var(--line); color:var(--strong); white-space:nowrap; }
.score-line { font-size:11px; color:var(--muted); display:flex; flex-wrap:wrap; gap:4px 9px; }
.why-box { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:11px 13px; min-width:0; }
.why-box ul { margin:4px 0 0; padding-left:18px; }
.why-box li { margin:3px 0; }
.honest-bar { padding:8px 12px; background:var(--panel); border:1px solid color-mix(in srgb,var(--blue) 35%,var(--line)); border-left:3px solid var(--blue); border-radius:6px; font-size:12px; margin-bottom:10px; }
.mx th { text-align:center; padding:6px; } .mx th:first-child { text-align:left; }
.mx td { text-align:right; padding:7px 9px; border:1px solid var(--line); }
.mx td:first-child { text-align:left; border:0; border-bottom:1px solid var(--line); color:var(--muted); }
.form-row { display:grid; grid-template-columns:repeat(auto-fit,minmax(122px,1fr)); gap:10px 10px; align-items:end; }
.fact { padding:8px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); }
.fact:last-child { border-bottom:0; }
.err { color:var(--bad); min-height:1.4em; }
.fdot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; vertical-align:middle; }
.f-ok { background:var(--good); } .f-stale { background:var(--warn); } .f-empty { background:var(--bad); } .f-refreshing { background:var(--blue); }
.action-banner { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:10px 14px; background:color-mix(in srgb,var(--bad-fill) 42%,var(--panel)); border:1px solid var(--bad); border-left:4px solid var(--bad); border-radius:var(--radius); margin-bottom:14px; }
.action-banner.warn-only { background:color-mix(in srgb,var(--warn) 14%,var(--panel)); border-color:var(--warn); border-left-color:var(--warn); }
.brakes { display:grid; gap:7px; margin:10px 0 0; }
.brake-item { padding:9px 12px; border-radius:6px; border:1px solid var(--line); border-left:4px solid var(--warn); background:color-mix(in srgb,var(--warn) 10%,var(--bg)); font-size:12.5px; }
.brake-item.red { border-left-color:var(--bad); background:color-mix(in srgb,var(--bad-fill) 32%,var(--bg)); }
.book-impact { margin:10px 0; padding:10px 13px; border-radius:6px; border:1px solid var(--line); border-left:3px solid var(--blue); background:var(--bg); }
.o1-strip { margin-top:10px; padding:10px 12px; border-radius:6px; border:1px solid var(--line); background:var(--panel); display:flex; flex-direction:column; gap:8px; }
.o1-row { display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-size:12px; }
.o1-row input { width:74px; padding:3px 6px; background:var(--bg); border:1px solid var(--line); border-radius:4px; }
.ladder { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; margin-top:10px; }
.ladder div { padding:2px 0; }
.ticket { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; margin:8px 0 0; overflow-x:auto; font-size:12px; line-height:1.45; white-space:pre; }
.pbar { height:10px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; margin:8px 0; }
.pfill { height:100%; background:var(--amber); transition:width .25s ease; }
.pfill.done { background:var(--good); }
.chk-inline { display:inline-flex; align-items:center; gap:6px; color:var(--muted); font-size:12px; cursor:pointer; min-height:var(--ctrl-h); }
.cal-pill { display:inline-flex; align-items:center; gap:5px; padding:2px 9px; border-radius:999px; border:1px solid var(--line); background:var(--panel); color:var(--ink); font-size:11px; white-space:nowrap; }
.cal-pill.macro { border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); color:var(--amber); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
.cal-pill.stress { border-color:color-mix(in srgb,var(--bad) 65%,var(--line)); color:var(--bad); background:var(--bad-bg); }
.cal-pill.struct { color:var(--blue); border-color:color-mix(in srgb,var(--blue) 45%,var(--line)); background:var(--blue-bg); }
.ctx-strip { display:flex; flex-wrap:wrap; gap:6px; margin:8px 0 10px; }
.ctx-pill { display:inline-flex; align-items:center; gap:5px; padding:3px 9px; border-radius:999px; font-size:11px; font-weight:600; border:1px solid var(--line); background:var(--panel); cursor:help; }
.ctx-pill.warning { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 65%,var(--line)); background:var(--bad-bg); }
.ctx-pill.info { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); background:color-mix(in srgb,var(--amber) 10%,var(--surface)); }
.ctx-pill.muted { color:var(--muted); }
/*FAN_CSS*/
.fan-leg { display:flex; flex-wrap:wrap; gap:6px 14px; font-size:11px; color:var(--muted); margin-top:4px; }
.fan-leg i { display:inline-block; width:12px; height:8px; border-radius:2px; margin-right:5px; vertical-align:middle; }
.eval-strip { display:flex; flex-wrap:wrap; align-items:center; gap:8px 14px; padding:10px 15px; border-radius:var(--radius); background:linear-gradient(90deg,color-mix(in srgb,var(--amber) 11%,var(--panel)),var(--surface)); border:1px solid var(--line); box-shadow:var(--shadow); }
.slider-row { display:flex; flex-wrap:wrap; align-items:center; gap:10px; margin:8px 0; padding:8px 11px; background:var(--bg); border:1px solid var(--line); border-radius:6px; font-size:12px; }
.slider-row input[type=range] { flex:1 1 140px; }
.trust-drawer { background:var(--surface); border:1px solid var(--line); border-radius:var(--radius); padding:11px 15px; box-shadow:var(--shadow); }
.trust-drawer summary { cursor:pointer; display:flex; flex-wrap:wrap; align-items:center; gap:8px; font-weight:700; color:var(--strong); list-style:none; }
.trust-drawer summary::-webkit-details-marker { display:none; }
.book-bars { display:grid; gap:9px; margin:12px 0; }
.bbar-row { display:grid; grid-template-columns:165px 1fr minmax(145px,auto); gap:10px; align-items:center; font-size:12px; }
.bbar-row b { white-space:nowrap; }
@media (max-width:680px){ .bbar-row{grid-template-columns:1fr; gap:4px} }
.bbar-track { height:12px; background:var(--bg); border:1px solid var(--line); border-radius:999px; overflow:hidden; }
.bbar-fill { height:100%; border-radius:999px; transition:width .3s ease; }
.bstack { display:flex; height:12px; border-radius:999px; overflow:hidden; border:1px solid var(--line); background:var(--bg); margin:8px 0 6px; }
.finder-bar { display:flex; flex-wrap:wrap; align-items:center; gap:10px 14px; margin-bottom:14px; }
.regime-strip { display:grid; grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); gap:10px; margin:10px 0 12px; }
.regime-col { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 12px; font-size:12px; }
.regime-col ul { margin:5px 0 0; padding-left:17px; }
.regime-col li { margin:3px 0; }
.thesis-form { display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin:10px 0 12px; padding:10px 12px; background:var(--bg); border:1px solid var(--line); border-radius:6px; }
.thesis-form input[name=prompt] { flex:2 1 260px; padding:6px 9px; background:var(--surface); border:1px solid var(--line); border-radius:4px; }
.thesis-form input[name=symbol] { width:86px; padding:6px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; text-transform:uppercase; }
.thesis-form select { padding:6px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; }
.thesis-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(460px,1fr)); gap:14px; }
@media (max-width:560px){ .thesis-grid{grid-template-columns:1fr} }
.regime-mini { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:10px 14px; border-radius:var(--radius); background:var(--surface); border:1px solid var(--line); border-left:4px solid var(--blue); margin-bottom:14px; box-shadow:var(--shadow); }
.regime-mini.bad { border-left-color:var(--bad); } .regime-mini.good { border-left-color:var(--good); } .regime-mini.warn { border-left-color:var(--amber); }
.prompt-chips { display:flex; flex-wrap:wrap; gap:6px; margin:0 0 10px; }
.prompt-chip { padding:3px 9px; border-radius:999px; border:1px solid var(--line); background:var(--panel); color:var(--muted); font-size:11.5px; cursor:pointer; }
.prompt-chip:hover { border-color:var(--amber); color:var(--strong); }
.thesis-ctx-bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px 12px; padding:9px 13px; border-radius:6px; background:color-mix(in srgb,var(--blue) 10%,var(--surface)); border:1px solid color-mix(in srgb,var(--blue) 45%,var(--line)); border-left:4px solid var(--blue); margin-bottom:12px; font-size:12.5px; }
.tcard { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--amber); border-radius:var(--radius); padding:14px 16px; display:flex; flex-direction:column; gap:8px; box-shadow:var(--shadow); min-width:0; }
.tcard.custom { border-left-color:var(--blue); background:color-mix(in srgb,var(--blue) 4%,var(--surface)); }
.coa-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:8px; font-size:11.5px; }
.coa-box { background:var(--surface); border:1px solid var(--line); border-radius:5px; padding:7px 9px; }
.ripple-list { display:grid; gap:5px; margin:3px 0; }
.ripple-row { display:flex; flex-wrap:wrap; align-items:center; gap:6px 10px; padding:5px 8px; background:var(--surface); border:1px solid var(--line); border-radius:4px; font-size:11.5px; }
.branch-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:8px; margin-top:6px; font-size:11.5px; }
.branch-box { background:var(--surface); border:1px solid var(--line); border-left:3px solid var(--line); border-radius:5px; padding:7px 9px; }
.branch-box.b-neg { border-left-color:var(--bad); } .branch-box.b-mid { border-left-color:var(--amber); } .branch-box.b-pos { border-left-color:var(--good); }
.vg-pill { display:inline-block; padding:2px 7px; border-radius:4px; font-size:10.5px; font-weight:700; border:1px solid var(--line); background:var(--panel); }
.vg-good { color:var(--good); border-color:color-mix(in srgb,var(--good) 55%,var(--line)); }
.vg-bad { color:var(--bad); border-color:color-mix(in srgb,var(--bad) 55%,var(--line)); }
.vg-warn { color:var(--amber); border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); }
@media (prefers-reduced-motion:no-preference){ .busy { animation:pulse 1.3s ease-in-out infinite; } @keyframes pulse { 50% { opacity:.45 } } }
"""
