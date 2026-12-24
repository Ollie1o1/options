"""The /decide page's HTML: head, header, the four tab panels, the dialog and the closing tags.

Fragments of the one compiled `DECIDE_HTML` (`src/decision_hub/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

SHELL_HEAD = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Decision Hub</title>
<style>
"""

SHELL_BODY = r"""</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Options Desk</span>
      <!--NAV_SECTIONS-->
      <span id="h-win" class="muted" style="font-size:12px"></span>
      <span id="h-xheat" class="up-badge tone-cool" title="Combined Cross-Desk Risk Heat (click to jump to Unified Portfolio)">X-HEAT —</span>
      <span class="right">
        <button class="btn" id="b-cmd" title="Quick jump command palette (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" id="b-refresh">Refresh</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <!--NAV_TABS-->
  </div>
</header>
<main>
  <div class="ctx-deck">
    <div class="ctx-row" id="freshness-bar"><span class="muted">Checking data freshness…</span></div>
    <div class="ctx-row muted" id="weather-bar" title="How wild markets are now against four years (history odds, never direction)"></div>
    <div class="ctx-row subtle" id="cal-bar" aria-label="Upcoming 14-day macro and expiry calendar"></div>
  </div>
  <div id="action-banner"></div>
  <div id="notices"></div>
  <section id="tab-finder" class="tab" role="tabpanel"></section>
  <section id="tab-thesis" class="tab" role="tabpanel"></section>
  <section id="tab-evaluate" class="tab" role="tabpanel"></section>
  <section id="tab-scorecard" class="tab" role="tabpanel"></section>
</main>
<dialog id="dlg" aria-labelledby="dlg-title"></dialog>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Quick jump palette"></dialog>
<script>
"""

SHELL_TAIL = r"""</script>
</body>
</html>
"""
