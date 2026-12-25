"""How `src/both_sides.py` looks on every page: one stylesheet and one script, loaded with the shared page kit.

`sidesPanel(s)` draws the whole panel, `sidesStrip(s)` the one-line version that sits at the top of a page,
`sidesLoad(el, kind, symbol, dir)` fetches and draws it for a page that does not have the data yet.
"""

SIDES_CSS = r"""
.sd { display:grid; gap:14px; }
#c-sides, #coin-sides { scroll-margin-top:120px; }
.sd h3.sd-h { margin:0; padding:0; border:0; justify-content:flex-start; font-size:13.5px; color:var(--strong); display:flex; align-items:center; gap:8px; text-transform:none; letter-spacing:0; }
.sd-top { display:flex; align-items:flex-start; gap:10px 22px; flex-wrap:wrap; }
.sd-top > div:first-child { flex:1 1 420px; min-width:0; }
.sd-head { margin:0; font-size:16px; line-height:1.4; color:var(--strong); font-weight:600; }
.sd-proof { margin:3px 0 0; font-size:13px; line-height:1.5; color:var(--ink); }
.sd-note { margin:3px 0 0; font-size:12px; line-height:1.5; color:var(--muted); }
.sd-dots { display:inline-flex; align-items:center; gap:3px; vertical-align:middle; }
.sd-dots i { width:11px; height:16px; border-radius:2px; border:1.5px solid; box-sizing:border-box; display:block; }
.sd-dots i.up { border-color:var(--good); } .sd-dots i.down { border-color:var(--bad); }
.sd-dots i.up.on { background:var(--good); } .sd-dots i.down.on { background:var(--bad); }
.sd-dots u { width:1px; height:22px; background:var(--line-strong); margin:0 5px; text-decoration:none; }
.sd-meter { display:grid; gap:5px; justify-items:end; font-size:11.5px; color:var(--muted); }
.sd-meter .sd-dots i { width:20px; height:22px; border-radius:3px; }
.sd-cols { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
.sd-col { border:1px solid var(--line); border-top:3px solid var(--sd-c); border-radius:var(--radius-sm); background:var(--bg); padding:12px 14px; display:grid; gap:11px; align-content:start; min-width:0; }
.sd-col.up { --sd-c:var(--good); } .sd-col.down { --sd-c:var(--bad); }
.sd-col > h3 b { color:var(--sd-c); }
.sd-sign { display:grid; gap:2px; }
.sd-sign > b { color:var(--strong); font-size:13.5px; line-height:1.4; font-weight:600; }
.sd-sign > span { color:var(--muted); font-size:12.5px; line-height:1.5; }
.sd-t { display:inline-block; font-size:11px; line-height:1; padding:3px 6px; border-radius:3px; border:1px solid var(--line-strong); color:var(--muted); font-weight:500; white-space:nowrap; margin-left:5px; vertical-align:1px; font-family:var(--font-ui); }
.sd-t.good { color:var(--good); border-color:var(--good); } .sd-t.part { color:var(--blue); border-color:var(--blue); }
.sd-t.bad { color:var(--warn); border-color:var(--warn); } .sd-t.sure { color:var(--ink); }
.sd-miss { display:grid; grid-template-columns:repeat(auto-fill,minmax(290px,1fr)); gap:10px 20px; }
.sd-miss .sd-sign { border-left:2px solid var(--warn); padding-left:10px; align-content:start; }
.sd-miss .sd-sign.gap { border-left:2px dashed var(--line-strong); }
.sd-ways { display:grid; grid-template-columns:repeat(auto-fill,minmax(290px,1fr)); gap:10px; }
.sd-way { border:1px solid var(--line); border-radius:var(--radius-sm); background:var(--bg); padding:12px 14px; display:flex; flex-direction:column; gap:7px; font-size:12.5px; line-height:1.5; }
.sd-way > b { color:var(--strong); font-size:13.5px; }
.sd-way p { margin:0; color:var(--ink); }
.sd-way dl { margin:0; display:grid; grid-template-columns:auto 1fr; gap:3px 8px; }
.sd-way dt { font-weight:600; } .sd-way dt.p { color:var(--good); } .sd-way dt.m { color:var(--bad); }
.sd-way dt, .sd-way dd { font-family:var(--font-ui); font-size:12.5px; text-align:left; text-transform:none; letter-spacing:0; }
.sd-way dd { margin:0; color:var(--muted); }
.sd-way footer { margin-top:auto; padding-top:4px; display:flex; justify-content:space-between; align-items:center; gap:8px; }
.sd-way footer .sd-t { margin-left:0; white-space:normal; line-height:1.3; }
.sd-way.no { opacity:.62; }
.sd details > summary { cursor:pointer; padding:9px 12px; border:1px solid var(--line); border-radius:var(--radius-sm); font-size:13px; color:var(--strong); }
.sd details > summary span { color:var(--muted); font-weight:400; margin-left:8px; }
.sd details[open] > summary { margin-bottom:10px; }
.sd-tbl td { white-space:normal; vertical-align:top; line-height:1.5; font-size:12.5px; }
.sd-tbl td:nth-child(1) { min-width:150px; color:var(--strong); } .sd-tbl td:nth-child(5) { min-width:230px; color:var(--muted); }
.sd-tbl td:nth-child(4), .sd-tbl td:nth-child(6) { white-space:nowrap; }
.sd-tbl .up { color:var(--good); } .sd-tbl .down { color:var(--bad); }
.sd-strip { display:flex; align-items:center; gap:8px 14px; flex-wrap:wrap; width:100%; text-align:left; font:inherit; font-size:13px; line-height:1.5; color:var(--ink); cursor:pointer;
  background:var(--panel); border:1px solid var(--line); border-radius:var(--radius-sm); padding:9px 12px; }
.sd-strip:hover { border-color:var(--line-strong); }
.sd-strip b { color:var(--strong); font-weight:600; } .sd-strip em { margin-left:auto; font-style:normal; color:var(--amber); }
.sd-cell { display:inline-flex; align-items:center; background:none; border:0; padding:3px 0; cursor:pointer; font:inherit; color:inherit; }
.sd-cell .sd-dots i { width:7px; height:12px; border-radius:1px; }
.sd-cell .sd-dots i.w { border-color:var(--warn); border-radius:50%; width:7px; height:7px; margin-left:3px; }
.sd-more td { background:var(--bg); white-space:normal; }
.sd-more .sd-why { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; font-size:12.5px; line-height:1.5; padding:4px 2px; }
.sd-more ul { margin:3px 0 0; padding-left:16px; }
@media (max-width:820px) {
  .sd-cols, .sd-more .sd-why { grid-template-columns:1fr; }
  .sd-meter { justify-items:start; }
  .sd-more .sd-why { position:sticky; left:0; width:calc(100vw - 72px); }
}
"""

SIDES_JS = r"""
/* Both sides of an idea (src/both_sides.py): what points up, what points down, what is easy to miss. */
const sdE = v => String(v == null ? '' : v).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const sdPassed = x => x.test.tone === 'good' || x.test.tone === 'part';
const sdTag = t => `<span class="sd-t ${t.tone === 'fact' ? 'sure' : sdE(t.tone)}">${sdE(t.label)}</span>`;
function sdDots(s) {
  const one = (list, cls) => list.map(x => `<i class="${cls}${sdPassed(x) ? ' on' : ''}" title="${sdE(x.text)}"></i>`).join('');
  return `<span class="sd-dots" role="img" aria-label="${s.up.length} up, ${s.down.length} down">${one(s.up, 'up')}<u></u>${one(s.down, 'down')}</span>`;
}
const sdSign = x => `<div class="sd-sign"><b>${sdE(x.text)}${sdTag(x.test)}</b><span>${sdE(x.why)}</span></div>`;
const SD_FAILED = '<p class="sd-note">What points up and down could not be worked out for this one. Judge it from the figures on this page.</p>';
function sidesStrip(s, target) {
  if (!s) return SD_FAILED;
  return `<button type="button" class="sd-strip" data-sdgo="${sdE(target)}">${sdDots(s)}<b>${sdE(s.headline)}</b><span>${sdE(s.proof)}</span><em>See both sides</em></button>`;
}
/* dir: 'bull' or 'bear' names the columns for the trade being checked; without it they are up and down. */
function sidesPanel(s, dir, brief) {
  if (!s) return '';
  const col = (list, cls, name, none) => `<section class="sd-col ${cls}"><h3 class="sd-h"><b>${name}</b><span class="muted">${list.length}</span></h3>${list.map(sdSign).join('') || `<p class="sd-note">${none}</p>`}</section>`;
  const up = col(s.up, 'up', dir ? (dir === 'bear' ? 'Against you: points up' : 'For you: points up') : 'Points up', 'Nothing here points up.');
  const down = col(s.down, 'down', dir ? (dir === 'bear' ? 'For you: points down' : 'Against you: points down') : 'Points down', 'Nothing here points down.');
  const word = {up: '<b class="up">Up</b>', down: '<b class="down">Down</b>'};
  const way = c => `<div class="sd-way${c.blocked ? ' no' : ''}"><b>${sdE(c.title)}</b><p>${sdE(c.fits)}</p><dl><dt class="p">For</dt><dd>${sdE(c.plus)}</dd><dt class="m">Against</dt><dd>${sdE(c.minus)}</dd></dl>
    <footer>${c.blocked ? `<span class="sd-t">${sdE(c.blocked)}</span>` : sdTag(c.test)}${c.link ? `<a class="btn" href="${sdE(c.link)}">Check it</a>` : ''}</footer></div>`;
  return `<div class="sd">
    <div class="sd-top"><div><p class="sd-head">${sdE(s.headline)}</p><p class="sd-proof">${sdE(s.proof)}</p><p class="sd-note">${sdE(s.note)}</p></div>
      ${s.up.length + s.down.length ? `<div class="sd-meter">${sdDots(s)}<span>Filled in: passed at least part of a test</span></div>` : ''}</div>
    <div class="sd-cols">${dir === 'bear' ? down + up : up + down}</div>
    <h3 class="sd-h">Easy to miss, whichever way it goes</h3>
    <div class="sd-miss">${s.either.map(sdSign).join('')}${s.gaps.map(g => `<div class="sd-sign gap"><b>Not checked: ${sdE(g.what)}</b><span>${sdE(g.why)}</span></div>`).join('')}</div>
    ${brief ? `<p class="sd-note"><a href="${sdE(s.more)}">Every indicator for ${sdE(s.subject)}, and what else you could do</a></p>` : `
    <h3 class="sd-h">What you could do</h3><div class="sd-ways">${s.choices.map(way).join('')}</div>
    <details><summary>Every indicator in plain words<span>${s.indicators.length} readings, and how each one can fool you</span></summary>
      <div class="scroll"><table class="sd-tbl no-sort"><thead><tr><th>Indicator</th><th>Now</th><th>What it means</th><th>Points</th><th>How it can fool you</th><th>Tested</th></tr></thead><tbody>
      ${s.indicators.map(i => `<tr><td>${sdE(i.name)}</td><td class="mono">${sdE(i.value)}</td><td>${sdE(i.meaning)}</td><td>${word[i.points] || 'Neither'}</td><td>${sdE(i.trap)}</td><td>${sdE(i.test.label)}</td></tr>`).join('')}
      </tbody></table></div></details>`}</div>`;
}
const SD_CACHE = {};
async function sidesLoad(el, kind, symbol, dir) {
  if (!el) return;
  const key = kind + ':' + symbol, hit = SD_CACHE[key];
  const draw = s => { if (el.isConnected && el.dataset.sides === key) el.innerHTML = sidesPanel(s, dir, true); };
  el.dataset.sides = key;
  if (hit && Date.now() - hit.at < 120000) { draw(hit.s); return; }
  el.innerHTML = '<p class="muted" role="status">Reading both sides…</p>';
  try {
    const res = await fetch((kind === 'crypto' ? '/crypto/api/sides/' : '/desk/api/sides/') + encodeURIComponent(symbol));
    const s = await res.json();
    if (!res.ok || s.error) throw new Error(s.error || 'the server answered ' + res.status);
    SD_CACHE[key] = {s, at: Date.now()};
    draw(s);
  } catch (err) {
    if (el.isConnected && el.dataset.sides === key) el.innerHTML = `<p class="muted">Both sides could not be read: ${sdE(err.message)}. The rest of this page does not depend on it.</p>`;
  }
}
/* A table row's signs: small marks that open into sentences under the row. */
function sidesCell(g) {
  if (!g) return '<span class="muted">n/a</span>';
  const marks = (list, cls) => list.map(x => `<i class="${cls}${x.passed ? ' on' : ''}"></i>`).join('');
  return `<button type="button" class="sd-cell" data-sdrow aria-expanded="false" aria-label="${g.up.length} up, ${g.down.length} down, ${g.watch.length} to watch. Show why"><span class="sd-dots">${marks(g.up, 'up')}${g.up.length && g.down.length ? '<u style="height:12px;margin:0 2px"></u>' : ''}${marks(g.down, 'down')}${marks(g.watch, 'w')}</span></button>`;
}
function sidesRow(g, cols) {
  const list = (name, items) => `<div><b>${name}</b>${items.length ? `<ul>${items.map(x => `<li>${sdE(x.text)}${x.passed ? sdTag({label: 'Passed at least part of its test', tone: 'good'}) : ''}</li>`).join('')}</ul>` : '<p class="muted" style="margin:3px 0 0">Nothing in this table.</p>'}</div>`;
  return `<tr class="sd-more"><td colspan="${cols}"><div class="sd-why">${list('Points up', g.up)}${list('Points down', g.down)}${list('Watch out', g.watch)}</div></td></tr>`;
}
document.addEventListener('click', e => {
  const go = e.target.closest && e.target.closest('[data-sdgo]');
  if (!go) return;
  const el = document.getElementById(go.dataset.sdgo);
  if (el) el.scrollIntoView({behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth', block: 'start'});
});
"""

__all__ = ["SIDES_CSS", "SIDES_JS"]
