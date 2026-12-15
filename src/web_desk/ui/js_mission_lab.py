"""Tab 5 Mission Lab: Mission Control and the Cloud Recorder Health strip.

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

JS_MISSION_LAB = """function mcAgeText(h) {
  if (h == null) return '—';
  return h >= 48 ? (h / 24).toFixed(1) + 'd ago' : Math.round(h) + 'h ago';
}

function renderCloudRecorderStrip(cloud) {
  if (!cloud) return '';
  const cls = h => h === 'OK' ? 'good' : (h === 'STALE' ? 'bad' : (h === 'PARTIAL' || h === 'NO_STATUS' ? 'warn' : 'info'));
  const head = '<div class="mc-cloud-head"><b>Cloud Recorder Health</b><span class="muted">options-data · as of the last sync on this PC · statuses &amp; counts only</span></div>';
  if (!cloud.configured) {
    return `<div class="mc-cloud">${head}<div class="mc-cloud-job"><span class="pill info">NOT_SET_UP</span>` +
      `<span class="muted">No options-data clone on this PC. Set up once: <code>opt lab cloud-sync --setup URL</code></span></div></div>`;
  }
  const job = (title, j) => {
    j = j || {};
    const parts = Object.entries(j.parts || {}).map(([k, v]) => `${k} ${v}`).join(' · ');
    const c = j.counts || {};
    const counts = [
      c.chain_symbols != null ? `${c.chain_symbols}/${c.chain_requested != null ? c.chain_requested : '?'} chain symbols` : '',
      c.estimate_symbols != null ? `${c.estimate_symbols} estimate symbols` : '',
    ].filter(Boolean).join(' · ');
    return `<div class="mc-cloud-job"><span class="pill ${cls(j.health)}">${esc(j.health || '—')}</span>` +
      `<b>${esc(title)}</b><span class="mono">${esc(j.night || '—')}</span>` +
      `<span class="muted">${esc(parts || 'no parts reported')}</span>` +
      (counts ? `<span class="muted">${esc(counts)}</span>` : '') +
      `<span class="muted mono mc-cloud-age">${esc(j.recorded_at_utc || '—')} · ${esc(mcAgeText(j.age_hours))}</span></div>`;
  };
  return `<div class="mc-cloud">${head}${job('Stocks + estimates', cloud.stocks)}${job('Crypto studies', cloud.crypto)}</div>`;
}

function renderMissionControl(mc) {
  const box = document.getElementById('l-mission-control');
  if (!box) return;
  if (!mc || !mc.summary || !Array.isArray(mc.studies)) {
    box.innerHTML = '<p class="muted">Locked-study mission control unavailable.</p>';
    return;
  }
  const sm = mc.summary;
  const meta = document.getElementById('l-mc-meta');
  if (meta) {
    meta.textContent = `${sm.total_locked || 0} locked · ${sm.dry_run_verified_count || 0}/${sm.total_locked || 0} read scripts verified · ${mc.asof_utc || ''}`;
  }
  const nxtDays = sm.next_unlock_days != null ? `${sm.next_unlock_days}d` : '—';
  const kpis = `<div class="pf-kpis">
    <div class="pf-kpi"><span>Locked Studies</span><b>${sm.total_locked || 0}</b><small>${sm.healthy_count || 0} capture healthy · ${sm.quiet_count || 0} quiet · ${sm.waiting_count || 0} waiting</small></div>
    <div class="pf-kpi"><span>Next Unlock</span><b class="warn">${esc(sm.next_unlock_date || '—')} (${esc(nxtDays)})</b><small>${esc(sm.next_unlock_label || '')}</small></div>
    <div class="pf-kpi"><span>&gt;24h Gap Alerts</span><b class="${(sm.gap_alert_count || 0) > 0 ? 'bad' : 'good'}">${sm.gap_alert_count || 0}</b><small>${sm.missing_count || 0} missing archive(s)</small></div>
    <div class="pf-kpi"><span>Read Scripts Dry-Run</span><b class="${sm.dry_run_verified_count === sm.total_locked ? 'good' : 'warn'}">${sm.dry_run_verified_count || 0} / ${sm.total_locked || 0}</b><small>Import &amp; signature verified (zero outcomes read)</small></div>
  </div>`;

  const guard = `<div class="mc-guard"><b>LOCKED-STUDY GUARDRAIL:</b> ${esc(mc.guardrail_notice || '')}</div>`;
  const alerts = Array.isArray(mc.gap_alerts) ? mc.gap_alerts : [];
  const alertHtml = alerts.length
    ? `<div class="mc-alerts">${alerts.map(a => `<div class="mc-alert-item ${a.health === 'MISSING' ? '' : 'warn'}">
        <span class="pill ${a.health === 'MISSING' ? 'bad' : 'warn'}">${esc(a.health || 'GAP_ALERT')}</span>
        <b>${esc(a.label || a.id)}</b>
        <span class="muted mono">${esc(a.read_date || 'sample')} ${a.days_remaining != null ? '(' + a.days_remaining + 'd)' : ''}</span>
        <span>${esc(a.reason || '')}</span>
        <code class="muted" style="margin-left:auto;font-size:11px">${esc(a.archive_path || '')}</code>
      </div>`).join('')}</div>`
    : '<p class="good" style="font-size:12px;margin:0 0 8px">All daily locked-study capture feeds are within their 24h freshness window.</p>';

  const rows = mc.studies.map(s => {
    const hCls = (s.health === 'OK' || s.health === 'OK_QUIET') ? 'good' : (s.health === 'MISSING' ? 'bad' : (s.health === 'GAP_ALERT' ? 'warn' : 'info'));
    const hb = s.heartbeat || null;
    const hbTxt = hb && hb.last_run_utc ? `heartbeat ${mcAgeText(hb.age_hours)}${hb.source ? ' (' + hb.source + ')' : ''}` : '';
    const rs = s.read_script || {};
    const dryPill = rs.dry_run_ok
      ? `<span class="pill good" title="${esc(rs.module + '.' + rs.signature)}">DRY-RUN OK</span>`
      : `<span class="pill bad" title="${esc(rs.error || 'Verify failed')}">DRY-RUN ERR</span>`;
    const ageTxt = s.age_hours != null ? (s.age_hours >= 48 ? (s.age_hours / 24).toFixed(1) + 'd ago' : Math.round(s.age_hours) + 'h ago') : '—';
    const dRem = s.days_remaining != null ? `<span class="muted mono">(${s.days_remaining}d)</span>` : '';
    return `<tr>
      <td class="mono" style="white-space:nowrap"><b>${esc(s.read_date || '20 fills')}</b> ${dRem}</td>
      <td><b>${esc(s.label || s.id)}</b><div class="muted" style="font-size:11px">${esc(s.target_note || '')}</div></td>
      <td class="num mono">${Number(s.row_count || 0).toLocaleString()}<div class="muted" style="font-size:10.5px">${esc(s.archive_path || '')}</div></td>
      <td style="white-space:nowrap">${esc(s.last_capture_utc || '—')}<div class="muted" style="font-size:10.5px">${esc(ageTxt)}</div>${hbTxt ? `<div class="muted" style="font-size:10.5px">${esc(hbTxt)}</div>` : ''}</td>
      <td><span class="pill ${hCls}">${esc(s.health || '')}</span><div class="muted" style="font-size:10.5px">${esc(s.gap_reason || '')}</div></td>
      <td>${dryPill}<div class="muted mono" style="font-size:10.5px">${esc(rs.command || '')}</div></td>
    </tr>`;
  }).join('');

  box.innerHTML = guard + kpis + renderCloudRecorderStrip(mc.cloud_recorder) + alertHtml +
    `<div class="scroll"><table><thead><tr><th>Unlock Date</th><th>Locked Study</th><th class="num">Captured Rows</th><th>Last Capture</th><th>Capture Health</th><th>Read Script Dry-Run</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

async function loadMissionControl(force) {
  try {
    const mc = await apiFetch('/desk/api/mission-control?verify=1');
    renderMissionControl(mc);
    if (force) setToast('Re-verified all locked study capture counts & read scripts (zero outcomes read)', 'good');
  } catch (err) {
    const box = document.getElementById('l-mission-control');
    if (box) box.innerHTML = `<p class="muted">Mission control unavailable (${esc(err?.message || err)}).</p>`;
  }
}

"""
