"""Page-specific CSS for /desk beyond the shared chrome (`src/web_chrome.SHARED_CSS`).

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

STYLES = """/*SHARED_CSS*/
.cmd-inline { display:flex; align-items:center; gap:6px; flex:1 1 260px; max-width:400px; }
.cmd-inline input { flex:1 1 180px; min-width:140px; border-color:color-mix(in srgb,var(--amber) 55%,var(--line)); }
.tool-group { margin-left:auto; display:flex; align-items:center; gap:6px; flex-wrap:wrap; }
.toast { font-size:11.5px; color:var(--info); padding:2px 8px; border-radius:4px; background:var(--blue-bg); border:1px solid color-mix(in srgb,var(--blue) 35%,var(--line)); max-width:340px; overflow:hidden; text-overflow:ellipsis; white-space:nowrap; }
.card h3 {
  margin:0 0 10px 0; font-size:14px; font-weight:700; color:var(--strong);
  border-bottom:1px solid color-mix(in srgb,var(--line) 75%,transparent); padding-bottom:8px;
  display:flex; justify-content:space-between; align-items:center; gap:8px 12px; flex-wrap:wrap;
}
.card h3 .sub-note { font-size:12px; font-weight:500; color:var(--muted); white-space:nowrap; }
.card h4 { margin:0 0 8px; font-size:13px; font-weight:700; color:var(--strong); }
.led-row { display:flex; flex-wrap:wrap; gap:8px; }
.led { padding:4px 9px; border-radius:5px; border:1px solid var(--line); background:var(--panel); font-size:11.5px; display:inline-flex; align-items:center; gap:5px; }
.led .dot { display:inline-block; width:7px; height:7px; border-radius:50%; flex-shrink:0; }
.dot.OK { background:var(--good); } .dot.WARN { background:var(--warn); } .dot.STALE { background:var(--bad); }
svg { width:100%; height:auto; display:block; }
.bar-wrap { height:8px; background:var(--bg); border:1px solid color-mix(in srgb,var(--line) 75%,transparent); border-radius:999px; overflow:hidden; margin-top:4px; }
.bar-fill { height:100%; background:var(--amber); border-radius:999px; }
.mono-pre { white-space:pre-wrap; font-size:12px; color:var(--ink); margin:0; line-height:1.5; }
.dropzone {
  border:1px dashed color-mix(in srgb,var(--amber) 70%,var(--line)); border-radius:6px; padding:12px 14px;
  text-align:center; cursor:pointer; background:var(--bg); margin-top:10px; font-size:12.5px; color:var(--muted);
  transition:border-color .12s ease, background .12s ease, color .12s ease;
}
.dropzone:hover, .dropzone.over { background:var(--panel); border-style:solid; border-color:var(--amber); color:var(--strong); }
.ritual-step { border:1px solid var(--line); border-left:3px solid var(--amber); padding:10px 13px; margin:8px 0; background:var(--panel); border-radius:6px; }
.form-row { display:flex; gap:8px; flex-wrap:wrap; align-items:flex-end; margin-bottom:10px; }
.form-row label { display:inline-flex; align-items:center; gap:6px; font-size:12px; color:var(--muted); }
.form-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(108px,1fr)); gap:8px 10px; align-items:end; margin-bottom:10px; }
.form-grid.cols-3 { grid-template-columns:repeat(3,minmax(0,1fr)); }
.form-grid.picks-grid { grid-template-columns:repeat(4,minmax(0,1fr)); }
.form-grid.picks-grid .span2 { grid-column:span 2; }
@media (max-width:720px) { .form-grid.cols-3, .form-grid.picks-grid { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.inp { min-width:0; }
.modal-bg {
  position:fixed; inset:0; background:rgba(0,0,0,0.65); backdrop-filter:blur(2px); z-index:50;
  display:none; align-items:center; justify-content:center; padding:16px;
}
.modal-bg.open { display:flex; }
.modal-box {
  background:var(--surface); border:1px solid var(--line-strong); border-radius:var(--radius-lg);
  padding:18px 20px; width:420px; max-width:96vw; max-height:90vh; overflow-y:auto; box-shadow:var(--shadow-lg);
}
.modal-box.wide { width:640px; }
.gate-row { display:flex; gap:8px; align-items:flex-start; padding:6px 10px; margin:5px 0; border-radius:5px; background:var(--panel); border:1px solid var(--line); font-size:12px; }
.subcard { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:12px 14px; min-width:0; }
.subcard-head { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:6px; }
.kpi-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
@media (max-width:1024px) { .kpi-grid { grid-template-columns:1fr; } }
.core-row { margin-bottom:10px; }
.core-row:last-child { margin-bottom:0; }
.core-top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; font-size:12.5px; }
.rebal-head { display:flex; justify-content:space-between; align-items:flex-start; gap:10px; flex-wrap:wrap; margin-bottom:8px; }
.svg-legend { display:flex; flex-wrap:wrap; gap:6px 16px; font-size:11.5px; margin-bottom:6px; align-items:center; }
.svg-legend span { display:inline-flex; align-items:center; gap:6px; }
.svg-legend i { display:inline-block; width:14px; height:3px; border-radius:2px; }
.btn-pair { display:inline-flex; gap:4px; align-items:center; }
.pulse-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
@media (max-width:1024px) { .pulse-grid { grid-template-columns:1fr; } }
.pulse-tile { background:var(--panel); border:1px solid var(--line); border-radius:6px; padding:10px 13px; display:flex; flex-direction:column; gap:6px; min-width:0; }
.pulse-head { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11px; color:var(--muted); text-transform:uppercase; letter-spacing:0.05em; font-weight:600; }
.pulse-main { display:flex; align-items:center; justify-content:space-between; gap:10px; min-width:0; }
.pulse-val { font-family:var(--font-mono); font-size:19px; font-weight:700; color:var(--strong); line-height:1.15; white-space:nowrap; }
.pulse-sub { font-size:11.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; }
.chart-svg { cursor:crosshair; }
"""
