"""Shared fan-chart (price tape flowing into a probability cone) for the Decide and Crypto pages.

Both pages paste FAN_JS into their <script> block. The chart is drawn at its container's real pixel width, so text
stays the same size on a wide crypto page and in a half-width Decide column, and it redraws when the window resizes.
Margins are measured from the labels they hold; right-hand labels and event labels that would overlap are moved
apart. The page must define `esc` and `ok` before this script runs.
"""
from __future__ import annotations

FAN_JS = r"""
// ---- shared fan chart (src/ui_fan_chart.py) ----
const FAN_SRC = new Map();
let fanSeq = 0;
const FAN_FONT = 10.5, FAN_CHAR = FAN_FONT * 0.62, FAN_GAP = 13;
const fanTextW = s => String(s).length * FAN_CHAR;
const fpx = v => '$' + Number(v).toLocaleString('en-US', {minimumFractionDigits: 2, maximumFractionDigits: 2});

// spec: {tape:[{date,close}], fan:[{date,p025,p10,p25,p50,p75,p90,p975}], price, nowLabel, endDate, lineColor,
//        lineLabel, events:[{date,label,color}], levels:[{val,label,color,dash}], zone:{val,side,color,label,tag}, aria}
function fanChart(spec) {
  if (!spec || !Array.isArray(spec.fan) || spec.fan.length < 2) return '';
  const id = 'fan' + (++fanSeq);
  FAN_SRC.set(id, spec);
  requestAnimationFrame(fitFans);
  const tapeN = Array.isArray(spec.tape) ? spec.tape.length : 0;
  const legend = [
    `<span><i style="background:${spec.lineColor};height:2px"></i>${esc(spec.lineLabel || `Last ${tapeN}d close`)}</span>`,
    '<span><i style="background:rgba(108,207,152,.42)"></i>50% core</span>',
    '<span><i style="background:rgba(255,176,59,.36)"></i>80% range</span>',
    '<span><i style="background:rgba(255,176,59,.18)"></i>95% outer tail</span>',
    spec.zone ? `<span><i style="background:${spec.zone.color};opacity:.45"></i>${esc(spec.zone.label)}</span>` : '',
  ].join('');
  return `<div class="fan-wrap"><div class="fan-svg" id="${id}">${fanSvg(spec, 640)}</div><div class="fan-leg">${legend}</div></div>`;
}

function fitFans() {
  for (const [id, spec] of FAN_SRC) {
    const el = document.getElementById(id);
    if (!el) { FAN_SRC.delete(id); continue; }
    const w = Math.round(el.clientWidth);
    if (w < 160 || Math.abs(w - (el._fanW || 0)) < 4) continue;
    el._fanW = w;
    el.innerHTML = fanSvg(spec, w);
  }
}
window.addEventListener('resize', () => requestAnimationFrame(fitFans));

// Push labels apart vertically: sorted by y, each at least FAN_GAP below the last, kept inside [lo, hi].
function fanSpread(items, lo, hi) {
  const out = items.slice().sort((a, b) => a.y - b.y);
  for (let i = 1; i < out.length; i++) out[i].y = Math.max(out[i].y, out[i - 1].y + FAN_GAP);
  if (out.length && out[out.length - 1].y > hi) {
    out[out.length - 1].y = hi;
    for (let i = out.length - 2; i >= 0; i--) out[i].y = Math.min(out[i].y, out[i + 1].y - FAN_GAP);
  }
  for (const it of out) it.y = Math.max(lo, it.y);
  return out;
}

function fanSvg(spec, W) {
  const tape = Array.isArray(spec.tape) ? spec.tape : [];
  const fan = spec.fan;
  const levels = (spec.levels || []).filter(l => ok(l.val));
  const zone = spec.zone && ok(spec.zone.val) && spec.zone.val > 0 ? spec.zone : null;
  const vals = [...tape.map(t => t.close), ...fan.flatMap(f => [f.p025, f.p975]), spec.price, ...levels.map(l => l.val)];
  if (zone) vals.push(zone.val);
  const loRaw = Math.min(...vals), hiRaw = Math.max(...vals);
  const padV = Math.max((hiRaw - loRaw) * 0.08, spec.price * 0.01);
  const yMin = Math.max(0.0001, loRaw - padV), yMax = hiRaw + padV;
  // Round tick values (1, 2, 2.5 or 5 x 10^n), about five of them, labelled with only the decimals the step needs.
  const span = yMax - yMin, mag = Math.pow(10, Math.floor(Math.log10(span / 5)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).reduce((a, b) => Math.abs(span / b - 5) < Math.abs(span / a - 5) ? b : a);
  const ticks = [];
  for (let v = Math.ceil(yMin / step) * step; v <= yMax + step * 1e-9; v += step) ticks.push(v);
  const tickDp = Math.max(0, Math.min(2, -Math.floor(Math.log10(step) + 1e-9) + (step / mag === 2.5 ? 1 : 0)));
  const tpx = v => '$' + Number(v).toLocaleString('en-US', {minimumFractionDigits: tickDp, maximumFractionDigits: tickDp});

  const lastFan = fan[fan.length - 1];
  const right = [
    {val: lastFan.p90, text: `80% ${fpx(lastFan.p90)}`, color: 'var(--amber)'},
    {val: lastFan.p10, text: `80% ${fpx(lastFan.p10)}`, color: 'var(--amber)'},
    ...levels.map(l => ({val: l.val, text: `${l.label} ${fpx(l.val)}`, color: l.color})),
  ];
  if (zone) right.push({val: zone.val, text: `${zone.tag || 'LIQ'} ${fpx(zone.val)}`, color: zone.color});
  const endDate = spec.endDate || lastFan.date || '';

  const narrow = W < 420;
  const padL = Math.ceil(Math.max(...ticks.map(v => fanTextW(tpx(v))))) + 10;
  const padR = narrow ? 8 : Math.ceil(Math.max(fanTextW(endDate), ...right.map(r => fanTextW(r.text)))) + 12;
  const H = Math.round(Math.min(300, Math.max(210, W * 0.36)));
  const padT = 30, padB = 24;
  const x0 = padL, x1 = W - padR, plotW = x1 - x0, yTop = padT, yBot = H - padB, plotH = yBot - yTop;
  const yOf = v => yTop + (1 - (v - yMin) / (yMax - yMin)) * plotH;

  const histN = Math.max(0, tape.length - 1);
  const slots = Math.max(2, histN + (fan.length - 1));
  const xHist = i => x0 + (i / slots) * plotW;
  const xFan = i => x0 + ((histN + i) / slots) * plotW;
  const splitX = xFan(0);

  const poly = (loK, hiK) => {
    const top = fan.map((f, i) => `${xFan(i).toFixed(1)},${yOf(f[hiK]).toFixed(1)}`);
    const bot = fan.map((f, i) => `${xFan(i).toFixed(1)},${yOf(f[loK]).toFixed(1)}`).reverse();
    return `${top.join(' ')} ${bot.join(' ')}`;
  };
  const histPath = tape.map((t, i) => `${i ? 'L' : 'M'}${xHist(i).toFixed(1)},${yOf(t.close).toFixed(1)}`).join(' ');
  const medPath = fan.map((f, i) => `${i ? 'L' : 'M'}${xFan(i).toFixed(1)},${yOf(f.p50).toFixed(1)}`).join(' ');

  const grid = ticks.map(v => {
    const y = yOf(v).toFixed(1);
    return `<line x1="${x0}" y1="${y}" x2="${x1}" y2="${y}" stroke="var(--line)" stroke-opacity="0.4" stroke-dasharray="2,3"/>` +
           `<text x="${x0 - 6}" y="${(+y + 3.5).toFixed(1)}" text-anchor="end">${esc(tpx(v))}</text>`;
  }).join('');

  // Event lines; labels within one label-width of each other are joined into one ("FOMC · CPI").
  const t0 = Date.parse(fan[0].date + 'T00:00:00Z'), t1 = Date.parse(lastFan.date + 'T00:00:00Z');
  const evs = (spec.events || []).map(ev => {
    const ms = Date.parse(ev.date + 'T00:00:00Z');
    if (!isFinite(ms) || !(t1 > t0) || ms <= t0 || ms > t1) return null;
    return {...ev, x: splitX + ((ms - t0) / (t1 - t0)) * (x1 - splitX)};
  }).filter(Boolean).sort((a, b) => a.x - b.x);
  const groups = [];
  for (const ev of evs) {
    const g = groups[groups.length - 1];
    if (g && ev.x - g.xs[g.xs.length - 1] < fanTextW(g.labels.join(' · ') + ' ' + ev.label) / 2 + 6) {
      g.xs.push(ev.x); g.labels.push(ev.label);
    } else groups.push({xs: [ev.x], labels: [ev.label], color: ev.color});
  }
  const evLines = evs.map(ev => `<line x1="${ev.x.toFixed(1)}" y1="${yTop}" x2="${ev.x.toFixed(1)}" y2="${yBot}" stroke="${ev.color}" stroke-dasharray="3,3" stroke-opacity="0.75"/>`).join('');
  const evText = groups.map(g => {
    const text = g.labels.join(' · '), w = fanTextW(text);
    const mid = (g.xs[0] + g.xs[g.xs.length - 1]) / 2;
    const x = Math.min(W - 2 - w / 2, Math.max(x0 + w / 2, mid));
    return `<text x="${x.toFixed(1)}" y="${yTop - 8}" text-anchor="middle" style="fill:${g.color}">${esc(text)}</text>`;
  }).join('');

  let zoneSvg = '';
  if (zone) {
    const yz = yOf(zone.val);
    const ry = zone.side === 'long' ? yz : yTop, rh = zone.side === 'long' ? Math.max(0, yBot - yz) : Math.max(0, yz - yTop);
    zoneSvg = `<rect x="${splitX.toFixed(1)}" y="${ry.toFixed(1)}" width="${(x1 - splitX).toFixed(1)}" height="${rh.toFixed(1)}" fill="${zone.color}" fill-opacity="0.16"/>` +
              `<line x1="${splitX.toFixed(1)}" y1="${yz.toFixed(1)}" x2="${x1}" y2="${yz.toFixed(1)}" stroke="${zone.color}" stroke-width="1.4"/>`;
  }
  const levelLines = levels.map(l => {
    const y = yOf(l.val).toFixed(1);
    return `<line x1="${splitX.toFixed(1)}" y1="${y}" x2="${x1}" y2="${y}" stroke="${l.color}" stroke-width="1.3" ${l.dash ? `stroke-dasharray="${l.dash}"` : ''}/>`;
  }).join('');
  const rightText = narrow ? '' : fanSpread(right.map(r => ({...r, y: yOf(r.val) + 3.5})), yTop + 4, yBot + 3.5)
    .map(r => `<text x="${x1 + 6}" y="${r.y.toFixed(1)}" style="fill:${r.color}">${esc(r.text)}</text>`).join('');

  // Bottom row: start date at the left, "NOW $x" ending at the split line, end date in the right-hand margin.
  const nowText = `${spec.nowLabel || 'NOW'} ${fpx(spec.price)}`;
  const startText = tape.length ? tape[0].date : '';
  const nowX = Math.max(splitX - 4, x0 + fanTextW(nowText));
  const showStart = startText && x0 + fanTextW(startText) + 12 < nowX - fanTextW(nowText);
  const yLab = H - 6;
  const bottom = (showStart ? `<text x="${x0}" y="${yLab}">${esc(startText)}</text>` : '') +
    `<text x="${nowX.toFixed(1)}" y="${yLab}" text-anchor="end" style="fill:var(--strong)">${esc(nowText)}</text>` +
    (narrow ? `<text x="${x1}" y="${yLab}" text-anchor="end">${esc(endDate)}</text>` : `<text x="${x1 + 6}" y="${yLab}">${esc(endDate)}</text>`);

  return `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(spec.aria || 'Price history and probability cone')}">
      ${grid}
      <polygon points="${poly('p025', 'p975')}" fill="var(--amber)" fill-opacity="0.12"/>
      <polygon points="${poly('p10', 'p90')}" fill="var(--amber)" fill-opacity="0.22"/>
      <polygon points="${poly('p25', 'p75')}" fill="var(--good)" fill-opacity="0.22"/>
      ${zoneSvg}
      ${evLines}
      <line x1="${splitX.toFixed(1)}" y1="${yTop}" x2="${splitX.toFixed(1)}" y2="${yBot}" stroke="var(--line)" stroke-width="1.2"/>
      ${histPath ? `<path d="${histPath}" fill="none" stroke="${spec.lineColor}" stroke-width="1.8"/>` : ''}
      <path d="${medPath}" fill="none" stroke="var(--strong)" stroke-width="1.3" stroke-dasharray="4,3"/>
      ${levelLines}
      <circle cx="${splitX.toFixed(1)}" cy="${yOf(spec.price).toFixed(1)}" r="3.7" fill="var(--amber)" stroke="var(--bg)" stroke-width="1.3"/>
      ${evText}
      ${rightText}
      ${bottom}
    </svg>`;
}
// ---- end shared fan chart ----
"""

FAN_CSS = (
    ".fan-wrap { background:var(--bg); border:1px solid var(--line); border-radius:6px; padding:10px 10px 6px; "
    "margin:10px 0; }\n"
    ".fan-wrap .fan-svg { width:100%; overflow:hidden; }\n"
    ".fan-wrap svg { display:block; max-width:none; }\n"
    ".fan-wrap svg text { font-family:var(--font-mono); font-size:10.5px; fill:var(--muted); "
    "font-variant-numeric:tabular-nums; }\n"
)
