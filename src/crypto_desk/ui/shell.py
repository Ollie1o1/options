"""The /crypto page's HTML: head, header, tab panels, dialogs and the closing tags.

Fragments of the one compiled `CRYPTO_HTML` (`src/crypto_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

SHELL_HEAD = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Crypto Desk</title>
<style>
"""

SHELL_BODY = r"""</style>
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
"""

SHELL_TAIL = r"""</script>
</body>
</html>
"""
