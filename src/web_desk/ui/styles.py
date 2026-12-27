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
#t-profit-loop { grid-template-columns:repeat(auto-fit,minmax(270px,1fr)); }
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
.pulse-head { display:flex; justify-content:space-between; align-items:center; gap:8px; font-size:11px; color:var(--muted); letter-spacing:0.05em; font-weight:600; }
.pulse-main { display:flex; align-items:center; justify-content:space-between; gap:10px; min-width:0; }
.pulse-val { font-family:var(--font-mono); font-size:19px; font-weight:700; color:var(--strong); line-height:1.15; white-space:nowrap; }
.pulse-sub { font-size:11.5px; color:var(--muted); display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center; }
.chart-svg { cursor:crosshair; }

/* ── Screener aesthetics, telemetry hierarchy & micro-gauges ── */
.ctx-group { display:inline-flex; align-items:center; gap:6px; flex-wrap:wrap; }
.ctx-sep { width:1px; height:16px; background:var(--line); margin:0 2px; flex-shrink:0; }
.ctx-chip {
  display:inline-flex; align-items:center; gap:5px; padding:2px 7px; border-radius:4px;
  font-family:var(--font-mono); font-variant-numeric:tabular-nums; font-size:11.5px; font-weight:600;
  color:var(--ink); background:transparent; border:1px solid transparent; white-space:nowrap;
}
.ctx-chip.warn { color:var(--warn); background:var(--warn-bg); border-color:color-mix(in srgb,var(--warn) 45%,var(--line)); }
.ctx-chip.clickable { cursor:pointer; }
.ctx-chip.clickable:hover { background:var(--panel); border-color:var(--line); color:var(--strong); }
.summary-strip {
  display:flex; flex-wrap:wrap; gap:6px 10px; align-items:center;
  padding:7px 10px; margin-bottom:10px; border-radius:6px;
  background:color-mix(in srgb,var(--panel) 65%,var(--bg)); border:1px solid color-mix(in srgb,var(--line) 80%,transparent);
}
.scan-toolbar { display:flex; flex-direction:column; gap:7px; margin-bottom:10px; }
.scan-bar-row { display:flex; gap:7px; flex-wrap:wrap; align-items:center; }
.scan-bar-row.filters {
  padding:6px 10px; border-radius:6px;
  background:color-mix(in srgb,var(--panel) 55%,var(--bg)); border:1px solid color-mix(in srgb,var(--line) 75%,transparent);
}
.scan-lbl { font-size:10.5px; font-weight:700; letter-spacing:0.06em; color:var(--muted); margin-right:2px; }
.tk-cell { display:inline-flex; align-items:center; gap:5px; white-space:nowrap; }
.tk-sym { font-family:var(--font-mono); font-weight:700; color:var(--strong); letter-spacing:0.01em; }
.mtag { font-family:var(--font-ui);
  display:inline-flex; align-items:center; padding:1px 4px; border-radius:3px;
  font-family:var(--font-mono); font-size:9.5px; font-weight:700; line-height:1.25; letter-spacing:0.02em;
  border:1px solid var(--line); background:var(--panel); color:var(--muted); white-space:nowrap;
}
.mtag.good { color:var(--good); background:var(--good-bg); border-color:color-mix(in srgb,var(--good) 40%,var(--line)); }
.mtag.warn { color:var(--warn); background:var(--warn-bg); border-color:color-mix(in srgb,var(--warn) 40%,var(--line)); }
.mtag.bad { color:var(--bad); background:var(--bad-bg); border-color:color-mix(in srgb,var(--bad) 45%,var(--line)); }
.mtag.info { color:var(--blue); background:var(--blue-bg); border-color:color-mix(in srgb,var(--blue) 40%,var(--line)); }
.tag-wrap { display:flex; flex-wrap:wrap; gap:3px; align-items:center; }
.rng-cell { display:inline-flex; align-items:center; gap:6px; justify-content:flex-end; }
.rng-track {
  position:relative; width:40px; height:5px; border-radius:999px;
  background:var(--panel-2); border:1px solid color-mix(in srgb,var(--line) 80%,transparent); flex-shrink:0;
}
.rng-dot {
  position:absolute; top:50%; width:6px; height:6px; border-radius:50%;
  transform:translate(-50%,-50%); background:var(--amber); box-shadow:0 0 0 1px var(--surface);
}
.rng-dot.hi { background:var(--good); }
.rng-dot.lo { background:var(--bad); }
.rsi-hot { color:var(--good); font-weight:700; background:var(--good-bg); padding:1px 5px; border-radius:4px; }
.rsi-warm { color:var(--good); }
.rsi-ob { color:var(--warn); }
.sub-num { display:block; font-size:10.5px; color:var(--muted); line-height:1.2; margin-top:1px; }
.dte-sweet { color:var(--good); font-weight:600; }
.hm-zero { outline:2px solid var(--amber); outline-offset:-2px; font-weight:700; }
.itm-c { background:color-mix(in srgb,var(--good) 6%,transparent); }
.itm-p { background:color-mix(in srgb,var(--bad) 6%,transparent); }
.oi-c { background-image:linear-gradient(270deg, color-mix(in srgb,var(--good) 18%,transparent) var(--p,0%), transparent var(--p,0%)); }
.oi-p { background-image:linear-gradient(90deg, color-mix(in srgb,var(--bad) 18%,transparent) var(--p,0%), transparent var(--p,0%)); }
.tier-bar { display:inline-flex; align-items:center; gap:5px; flex-wrap:wrap; }
.show-more-bar { display:flex; justify-content:center; align-items:center; gap:10px; padding:10px 0 2px; }

/* ── 60-Second Morning Ritual Cockpit ── */
.ritual-hero {
  display:flex; flex-direction:column; gap:10px; padding:16px 18px; border-radius:var(--radius);
  background:linear-gradient(135deg, color-mix(in srgb, var(--amber) 9%, var(--surface)), var(--surface) 62%);
  border:1px solid color-mix(in srgb, var(--amber) 35%, var(--line));
  border-left:4px solid var(--amber);
}
.ritual-hero.tone-good {
  background:linear-gradient(135deg, color-mix(in srgb, var(--good) 9%, var(--surface)), var(--surface) 62%);
  border-color:color-mix(in srgb, var(--good) 35%, var(--line)); border-left-color:var(--good);
}
.ritual-hero.tone-bad {
  background:linear-gradient(135deg, color-mix(in srgb, var(--bad) 11%, var(--surface)), var(--surface) 62%);
  border-color:color-mix(in srgb, var(--bad) 45%, var(--line)); border-left-color:var(--bad);
}
.ritual-hero.tone-warn {
  background:linear-gradient(135deg, color-mix(in srgb, var(--warn) 10%, var(--surface)), var(--surface) 62%);
  border-color:color-mix(in srgb, var(--warn) 40%, var(--line)); border-left-color:var(--warn);
}
.ritual-hero-top { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; }
.ritual-verdict { font-size:16px; font-weight:700; color:var(--strong); line-height:1.35; letter-spacing:-0.01em; }
.ritual-prog-wrap { display:flex; align-items:center; gap:10px; flex-wrap:wrap; }
.ritual-prog-bar { flex:1 1 180px; height:7px; border-radius:999px; background:var(--bg); border:1px solid var(--line); overflow:hidden; }
.ritual-prog-fill { height:100%; background:var(--good); border-radius:999px; transition:width .2s ease; }
.ritual-kpis { display:grid; grid-template-columns:repeat(4, minmax(0, 1fr)); gap:12px; }
@media (max-width:1100px) { .ritual-kpis { grid-template-columns:repeat(2, minmax(0, 1fr)); } }
@media (max-width:600px) { .ritual-kpis { grid-template-columns:1fr; } }
.ritual-step {
  border:1px solid var(--line); border-left:3px solid var(--amber); padding:12px 15px; margin:10px 0;
  background:var(--panel); border-radius:var(--radius); transition:border-color .15s ease, opacity .15s ease;
}
.ritual-step.tone-good { border-left-color:var(--good); }
.ritual-step.tone-bad { border-left-color:var(--bad); }
.ritual-step.tone-warn { border-left-color:var(--warn); }
.ritual-step.tone-info { border-left-color:var(--blue); }
.ritual-step.done { opacity:0.68; border-left-color:var(--good); }
.ritual-step-head { display:flex; align-items:center; justify-content:space-between; gap:10px; flex-wrap:wrap; margin-bottom:6px; }
.ritual-step-left { display:flex; align-items:center; gap:9px; min-width:0; }
.ritual-check {
  width:24px; height:24px; border-radius:50%; border:1.5px solid var(--line-strong);
  background:var(--bg); color:var(--strong); font-family:var(--font-mono); font-size:11.5px; font-weight:700;
  display:inline-flex; align-items:center; justify-content:center; cursor:pointer; flex-shrink:0;
  transition:background .15s ease, border-color .15s ease, color .15s ease;
}
.ritual-check:hover { border-color:var(--amber); }
.ritual-step.done .ritual-check { background:var(--good); border-color:var(--good); color:var(--on-amber); }
.ritual-step-title { font-size:13.5px; font-weight:700; color:var(--strong); }
.ritual-step-hl { font-size:13px; font-weight:600; color:var(--ink); margin:2px 0 4px; }
.ritual-step-body { margin-top:8px; padding-top:8px; border-top:1px solid color-mix(in srgb, var(--line) 65%, transparent); }
.ritual-setup-grid { display:grid; grid-template-columns:repeat(auto-fit, minmax(230px, 1fr)); gap:8px; margin-top:6px; }
.ritual-setup-card {
  background:var(--surface); border:1px solid var(--line); border-radius:6px; padding:9px 11px;
  display:flex; flex-direction:column; gap:5px;
}
.ritual-alloc-bar {
  display:flex; height:10px; border-radius:999px; overflow:hidden; background:var(--bg);
  border:1px solid var(--line); margin:6px 0;
}
.cb-ctl { display:flex; align-items:center; gap:6px; flex-wrap:wrap; margin-bottom:12px; }
.cb-ctl .muted { font-size:12px; margin-left:8px; }
.cb-ctl .muted:first-child { margin-left:0; }
.cb-bar { height:5px; border-radius:99px; background:var(--bg); border:1px solid var(--line); margin-top:4px; overflow:hidden; }
.cb-bar i { display:block; height:100%; background:var(--amber); }
"""
