"""The /desk page's HTML: head, header, the six tab panels, modals, and the closing tags.

Fragments of the one compiled `TERMINAL_HTML` (`src/web_desk/ui/__init__.py`); order lives there.
"""
from __future__ import annotations

SHELL_HEAD = """<!doctype html>
<html lang="en" data-theme="amber_crt">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Options Desk — Stocks &amp; TFSA</title>
<style>
"""

SHELL_BODY = """</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Options Desk</span>
      <span class="switch" aria-label="Desk switcher">
        <a href="/decide" title="Unified Decision Hub: Find, Evaluate &amp; Scorecard (press d)">[★] Decide</a>
        <span aria-current="page">[A] TFSA</span>
        <a href="/crypto" title="Crypto &amp; Leverage desk (press b)">[B] Crypto</a>
        <a href="/guide#stocks" title="Platform Guide for Decide, Stocks &amp; Crypto (press g)">[?] Guide</a>
      </span>
      <span id="h-xheat" class="up-badge tone-cool" onclick="showTab('book'); scrollToUnifiedPortfolio()" title="Combined Cross-Desk Risk Heat (TFSA + Picks + Options + Crypto)">X-HEAT —</span>
      <span class="right">
        <span id="status-toast" class="toast" role="status">Ready</span>
        <button class="btn" id="b-cmd" onclick="openDeskCmd()" title="Command palette (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" onclick="loadAll(true)" title="Refresh desk data (press r)">Refresh</button>
        <button class="btn" id="b-density" onclick="toggleDensity()" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" onclick="cycleTheme()" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="ritual" onclick="showTab('ritual')">0 60s Ritual</button>
      <button role="tab" class="active" aria-selected="true" data-tab="today" onclick="showTab('today')">1 Today &amp; TFSA</button>
      <button role="tab" data-tab="sectors" onclick="showTab('sectors')">2 Sectors &amp; RRG</button>
      <button role="tab" data-tab="alpha" onclick="showTab('alpha')">3 Alpha Labs</button>
      <button role="tab" data-tab="book" onclick="showTab('book')">4 Ghost Race &amp; Book</button>
      <button role="tab" data-tab="lab" onclick="showTab('lab')">5 Mission Lab</button>
      <button role="tab" data-tab="card" onclick="showTab('card')">6 Evidence Card</button>
      <button role="tab" data-tab="sandbox" onclick="showTab('sandbox'); runSandbox()">7 Payoff Sandbox</button>
      <button role="tab" data-tab="options" title="OPTIONS HUB" onclick="showTab('options'); loadOptionsScan(false)">8 Options Hub</button>
      <button role="tab" data-tab="discover" title="DISCOVERY (800+)" onclick="showTab('discover'); loadDiscover(false)">9 Discovery (800+)</button>
    </nav>
  </div>
</header>

<main class="wrap">
  <div class="ctx-deck">
    <div class="ctx-row">
      <span class="ctx-group">
        <span id="tb-spy" class="ctx-chip">SPY —</span>
        <span id="tb-vix" class="ctx-chip">VIX —</span>
        <span id="tb-uni" class="ctx-chip clickable" onclick="showTab('discover'); loadDiscover(false)" title="Tracked equities / expanded target &amp; archived chains">UNI —</span>
      </span>
      <span class="ctx-sep" aria-hidden="true"></span>
      <span class="ctx-group">
        <span id="tb-regime" class="pill">—</span>
        <span id="tb-exec" class="pill" title="H4 OPRA execution window (ET)">CLK —</span>
        <span id="tb-heat" class="pill" style="cursor:pointer" onclick="showTab('book')" title="Open portfolio heat vs cap">HEAT —</span>
        <span id="tb-xheat" class="pill info" style="cursor:pointer" onclick="showTab('book'); scrollToUnifiedPortfolio()" title="Combined Cross-Desk Risk Heat (BTC-SPY correlation adjusted)">X-HEAT —</span>
        <span id="tb-guard" class="pill info" style="cursor:pointer" onclick="showTab('book')" title="Core TFSA Sleeve drawdown stop-rule state (docs/CORE_SLEEVE_STOP_RULES.md)">SLEEVE —</span>
        <span id="tb-xregime" class="pill info" style="cursor:pointer" onclick="location.href='/decide?tab=thesis'" title="Cross-asset Macro x Vol x Trend Regime Posture (open Decide Catalyst &amp; Thesis tab)">POSTURE —</span>
      </span>
      <span id="tb-macro" class="muted" style="margin-left:auto">Next: —</span>
    </div>
    <div class="ctx-row subtle">
      <div class="cmd-inline">
        <input id="cmd-in" placeholder="[:] NVDA · NVDA WB · DISCOVER · SCAN"/>
        <button class="btn go" onclick="runCmd()">Go</button>
      </div>
      <div class="tool-group">
        <span id="tb-fresh" class="pill info" title="Data freshness vs latest completed NYSE session">Checking freshness…</span>
        <button class="btn good-btn" onclick="scanLiveEtfs('bull_put')">Live ETFs</button>
        <button class="btn" onclick="openQuickFillModal()">Log Fill</button>
        <button class="btn" id="btn-upd-prices" onclick="updatePricesLive(false)">Upd Prices</button>
        <button class="btn" id="btn-upd-alpha" onclick="refreshAlphaLive()">Upd Alpha</button>
        <button class="btn" id="btn-live-tape" onclick="toggleLiveTape()">Live Tape: OFF</button>
        <a class="btn" href="/desk/reports" target="_blank">Reports</a>
      </div>
    </div>
  </div>
  <!-- [0] 60-SECOND MORNING RITUAL -->
  <div id="tab-ritual" class="tab">
    <div class="grid">
      <div class="c12" id="r-hero">
        <div class="card">
          <h3>60-Second Morning Ritual <span id="r-grade" class="pill good">—</span></h3>
          <div class="muted">Loading morning briefing…</div>
        </div>
      </div>
      <div class="c12" id="r-kpis"></div>
      <div class="card c12">
        <h3>
          <span>5-Step Pre-Flight Checklist <span id="r-asof" class="sub-note"></span></span>
          <span class="btn-pair">
            <span id="r-prog-txt" class="muted" style="font-size:11.5px;margin-right:4px">0 / 5 reviewed</span>
            <button class="btn" onclick="resetRitualChecklist()">Reset Checks</button>
            <button class="btn good-btn" onclick="showTab('today')">Open Today Cockpit →</button>
          </span>
        </h3>
        <div id="r-steps">Loading morning checklist…</div>
      </div>
    </div>
  </div>

  <!-- [1] TODAY -->
  <div id="tab-today" class="tab active">
    <div class="grid">
      <div class="card c12" id="t-answer-card">
        <h3><span>What to do today</span><span id="t-answer-tags"></span></h3>
        <div id="t-answer"><div class="skel" style="height:72px"></div></div>
      </div>
      <div class="card c12" id="t-profit-loop-card" style="padding:10px 14px">
        <div id="t-profit-loop" class="kpi-grid"></div>
      </div>
      <div class="card c12" id="t-pulse-card" style="padding:12px 14px">
        <div id="t-pulse" class="pulse-grid">
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
          <div class="pulse-tile"><div class="skel" style="height:64px"></div></div>
        </div>
      </div>
      <div class="card c12">
        <h3>
          <span>Other Ideas and How They Tested, by Days to Expiry</span>
          <span id="t-o1-meter" class="muted" style="font-weight:400;text-transform:none"></span>
        </h3>
        <div id="t-best-actions" class="kpi-grid" style="margin-bottom:10px"></div>
        <div style="overflow-x:auto">
          <table id="t-dte-strip"><thead><tr><th>Bucket</th><th>Evidence</th><th>Example</th><th class="num">Mid / Limit(k≤.35)</th><th class="num">Fric%</th><th class="num" title="Share of past trades that made money, before comparing with simply holding SPY. A high win rate can still lose to SPY.">Past wins, before comparing with SPY</th><th class="num">PF / Tail</th><th>Action</th></tr></thead><tbody></tbody></table>
        </div>
      </div>
      <div class="card c7">
        <h3>Morning Desk Dispatch <span id="t-asof" class="muted"></span></h3>
        <div id="t-plan">Loading…</div>
      </div>
      <div class="card c5">
        <h3><span>Core TFSA Sleeve (PROVEN · Wealthsimple USD)</span><span><span id="t-guard" class="pill info" style="margin-right:6px">SLEEVE —</span><span id="t-sgov" class="badge b-green"></span></span></h3>
        <div id="t-core"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Live 60-120d Wide ETF Spreads (Test O1 · Limit Only · Taxable)</span>
          <span class="btn-pair">
            <button class="btn good-btn" onclick="scanLiveEtfs('bull_put')">Scan Bull Puts</button>
            <button class="btn" onclick="scanLiveEtfs('bear_call')">Scan Bear Calls</button>
          </span>
        </h3>
        <div id="t-live-meta" class="muted" style="margin-bottom:8px">Click "Scan Bull Puts" or "Live ETFs" above to pull fresh Yahoo option chains live.</div>
        <div class="scroll"><table id="t-live-etfs"><thead><tr><th>Ticker</th><th>Exp / DTE</th><th>Strikes</th><th class="num">Short Δ</th><th class="num">Mid</th><th class="num">Min Limit</th><th class="num">Spread%</th><th class="num">Max Risk</th><th>Flags</th><th>Stage</th></tr></thead><tbody><tr><td colspan="10" class="muted">Not scanned yet — click Scan Bull Puts.</td></tr></tbody></table></div>
        <div id="t-live-skipped" class="muted" style="margin-top:6px;font-size:11.5px"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Unified Opportunity Radar <span class="sub-note">Click row for Evidence Card · Stage for auto-sized ticket</span></span>
          <span class="tier-bar">
            <button class="btn active" id="rt-ALL" onclick="setRadarTier('ALL')">All</button>
            <button class="btn" id="rt-VALIDATED" onclick="setRadarTier('VALIDATED')">Validated</button>
            <button class="btn" id="rt-LEAD" onclick="setRadarTier('LEAD')">Lead</button>
            <button class="btn" id="rt-WATCHLIST" onclick="setRadarTier('WATCHLIST')">Watchlist</button>
            <button class="btn" id="btn-radar-div" onclick="toggleRadarDiversify()">Diversify: OFF</button>
          </span>
        </h3>
        <div class="scroll"><table id="t-radar"><thead><tr><th>Tier</th><th>Ticker</th><th>Strategy</th><th>Dir</th><th class="num">Match</th><th class="num">Cost</th><th>Flags</th><th>Setup</th><th>Stage</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [2] SECTORS RRG -->
  <div id="tab-sectors" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3><span>4-Quadrant Sector Rotation Graph (RRG)</span><span class="sub-note">RS 3m vs Acceleration</span></h3>
        <div id="s-rrg"></div>
        <div id="s-rrg-read"></div>
      </div>
      <div class="card c6">
        <h3>16-ETF Outlook Ranking (PROVEN Order)</h3>
        <div class="scroll"><table id="s-board"><thead><tr><th>#</th><th>ETF</th><th>21d</th><th>Sector</th><th>Call</th><th class="num">Core%</th><th class="num">RS 1m</th><th class="num">RS 3m</th><th class="num">&gt;200d</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [3] ALPHA LABS -->
  <div id="tab-alpha" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3>Option-Implied Signals → Trade SHARES <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-skew"><thead><tr><th>Ticker</th><th class="num">Spot</th><th class="num">CW IV Spread</th><th class="num">Put Smirk</th><th class="num">Net GEX ($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Macro Plumbing &amp; Alt-Data <span class="pill info">CONTEXT</span></h3>
        <div id="a-macro">Loading…</div>
      </div>
      <div class="card c6">
        <h3>OCC Market-Wide Option Volume / OI Surges <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-occ"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th class="num">1d OI Δ%</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Taxable ETF Calendar Spreads (Front IV &gt; Back IV) <span class="pill warn">TAXABLE_ONLY</span></h3>
        <div class="scroll"><table id="a-cal"><thead><tr><th>ETF</th><th>Front/Back</th><th class="num">Strike</th><th class="num">IV Diff</th><th class="num">Mid Debit</th><th class="num">Fric%</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>FINRA Reg SHO Daily Short-Volume &amp; ATS Dark-Pool Flow <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-finra"><thead><tr><th>Ticker</th><th>Date</th><th class="num">Short%</th><th class="num">20d Avg%</th><th class="num">Z-Score</th><th class="num">ATS Avg Blk</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>SEC EDGAR Events (Form 10 Spinoffs · 13D Activists · 8-K Guidance · 10-K Supply Chain · Buybacks) <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-edgar"><thead><tr><th>Type</th><th>Ticker</th><th>Filed</th><th>Headline / Metric</th><th>Source</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [4] GHOST RACE & BOOK -->
  <div id="tab-book" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Portfolio Heat &amp; 3-Bucket P&amp;L Attribution (Edge vs Slippage vs Discipline)</span>
          <button class="btn good-btn" onclick="openQuickFillModal()">+ Log Real Fill</button>
        </h3>
        <div id="b-heat-strip" style="margin-bottom:10px"></div>
        <div id="b-attr-strip" class="kpi-grid"></div>
      </div>
      <div class="card c12" id="b-unified-card">
        <h3>
          <span>Unified Cross-Desk Portfolio Greeks &amp; Joint Crisis Stress Test</span>
          <span id="b-unified-meta" class="sub-note">TFSA Core + Equity Picks + Options (BS) + Crypto Paper / HL Wallet</span>
        </h3>
        <div id="b-unified"><span class="muted">Loading cross-desk Greeks &amp; joint crisis stress test…</span></div>
      </div>
      <div class="card c12">
        <h3><span>Ghost Benchmark Race (Normalized Base = 100)</span><span id="b-race-meta" class="sub-note"></span></h3>
        <div id="b-race-svg"></div>
        <div id="b-race-read"></div>
      </div>
      <div class="card c7">
        <h3><span>Open &amp; Closed Stock/ETF Picks (data/own_picks.db)</span><span id="lg-size-hint" class="sub-note"></span></h3>
        <div class="form-grid picks-grid">
          <label class="f">Ticker<input id="lg-tk" class="inp" placeholder="NVDA" oninput="syncPickChartReadBadge()"/></label>
          <label class="f">Entry $<input id="lg-px" class="inp" placeholder="125.00" oninput="autoSizePickShares()"/></label>
          <label class="f">Stop $<input id="lg-st" class="inp" placeholder="116.00" oninput="autoSizePickShares()"/></label>
          <label class="f">Shares<input id="lg-sh" class="inp" placeholder="Auto"/></label>
          <label class="f">Target $<input id="lg-tg" class="inp" placeholder="145.00"/></label>
          <label class="f span2">Playbook<select id="lg-pb" class="inp">
            <option value="equity_pullback">equity_pullback</option>
            <option value="vol_managed_outlook">vol_managed_outlook</option>
            <option value="discretionary">discretionary</option>
          </select></label>
          <button class="btn good-btn" style="min-height:var(--ctrl-h)" onclick="submitLogPick()">+ Log Pick</button>
        </div>
        <div class="thesis-lock">
          <div class="thesis-lock-head">
            <span>Pre-Trade Thesis Lock (optional)</span>
            <span id="lg-cr-badge" class="thesis-lock-meta"><span class="muted">Chart Read auto-attaches from Evidence Card</span></span>
          </div>
          <div class="thesis-lock-row">
            <input id="lg-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (e.g. RSI(2) pullback to 50d SMA in FAVOR sector)"/>
            <select id="lg-setup" aria-label="Pick setup tag">
              <option value="">Setup tag (optional)</option>
              <option value="PULLBACK">Uptrend Pullback</option>
              <option value="BREAKOUT">Breakout</option>
              <option value="VOL_MANAGED">Vol-Managed Core</option>
              <option value="EVENT_CATALYST">Catalyst / Drift</option>
              <option value="MEAN_REVERT">Mean Reversion</option>
              <option value="DISCRETIONARY">Discretionary</option>
            </select>
          </div>
        </div>
        <div class="scroll"><table id="b-picks"><thead><tr><th>ID</th><th>Date</th><th>Ticker</th><th>Playbook / Thesis</th><th class="num">Entry</th><th class="num">Now</th><th class="num">P&amp;L%</th><th>Status / Action</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c5">
        <h3>CRA TFSA Safety, 15% Tax-Drag &amp; Wealthsimple Sync</h3>
        <div id="b-safety"></div>
        <div class="form-grid cols-3" style="margin-top:8px">
          <label class="f">TFSA ($)<input id="pf-tfsa" class="inp" placeholder="15000" title="TFSA Balance (USD)"/></label>
          <label class="f">Risk ($)<input id="pf-risk" class="inp" placeholder="300" title="Per-trade risk budget (USD)"/></label>
          <label class="f">Cash ETF<input id="pf-cash" class="inp" placeholder="SGOV"/></label>
          <label class="f">Room CAD<input id="pf-room" class="inp" placeholder="7000"/></label>
          <label class="f">YTD CAD<input id="pf-ytd" class="inp" placeholder="0"/></label>
          <button class="btn go" style="min-height:var(--ctrl-h)" onclick="saveProfileWeb()">Save Profile</button>
        </div>
        <div id="ws-drop" class="dropzone" onclick="document.getElementById('ws-file').click()">
          Drop Wealthsimple Activity CSV here (or click to browse) — idempotent zero-typing sync
          <input type="file" id="ws-file" accept=".csv" style="display:none" onchange="handleWsFile(this.files[0])"/>
        </div>
        <div id="b-rebal" style="margin-top:12px"></div>
        <div id="b-core-holdings" style="margin-top:12px"></div>
      </div>
      <div class="card c12">
        <h3><span>Open Paper Options Book (paper_trades.db)</span><span class="sub-note">21 DTE / 50% TP Alerts &amp; 1-Click Close</span></h3>
        <div class="scroll"><table id="b-open-opts"><thead><tr><th>ID</th><th>Ticker</th><th>Strategy / Thesis</th><th>Exp / DTE</th><th>Strikes</th><th class="num">Entry</th><th class="num">Qty</th><th class="num">Risk $</th><th>Alert</th><th>Action</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12" id="b-exec-coach-card">
        <h3>
          <span>Execution Edge Coach (H4 OPRA Timing · Realized Limit k vs 0.35 O1 Hurdle)</span>
          <span id="b-ec-meta" class="sub-note">data/fills.db</span>
        </h3>
        <div id="b-o1-sprint"></div>
        <div id="b-exec-coach"><span class="muted">Loading execution edge audit…</span></div>
      </div>
      <div class="card c12" id="b-opt-forensics-card">
        <h3><span>Options Path Forensics (MAE / MFE · 50%-TP / 21-DTE Counterfactual · Δ/Θ/Vega Split)</span><span id="b-of-meta" class="sub-note">Reconstructed strictly from archived two-sided chain quotes</span></h3>
        <div id="b-opt-forensics"><span class="muted">Loading closed options path forensics…</span></div>
      </div>
    </div>
  </div>

  <!-- [5] MISSION LAB -->
  <div id="tab-lab" class="tab">
    <div class="grid">
      <div class="card c12" id="l-mission-control-card">
        <h3>
          <span>Locked-Study Mission Control · 2027 Unlock Readiness (Counts &amp; Capture Health ONLY)</span>
          <span style="display:flex;align-items:center;gap:8px">
            <span id="l-mc-meta" class="sub-note">14 locked studies · zero forward returns read</span>
            <button class="btn" onclick="loadMissionControl(true)">Re-verify Dry-Run</button>
          </span>
        </h3>
        <div id="l-mission-control"><span class="muted">Loading locked-study countdown &amp; capture-gap alerts…</span></div>
      </div>
      <div class="card c12">
        <h3>Data Pipeline Heartbeat LEDs</h3>
        <div id="l-leds" class="led-row"></div>
      </div>
      <div class="card c12">
        <h3>Daily Archive Capture Health (5-Session Proof) &amp; Test O1 Fill Meter</h3>
        <div id="l-capture">Loading capture health…</div>
      </div>
      <div class="card c6">
        <h3>10-Second Post-Mortem Mistake Cost Analytics</h3>
        <div class="scroll"><table id="l-mistakes"><thead><tr><th>Tag</th><th class="num">Trades</th><th class="num">Win%</th><th class="num">Avg Ret</th><th class="num">Net $</th></tr></thead><tbody></tbody></table></div>
        <h3 style="margin-top:16px">Preregistered Experiment Clocks</h3>
        <div id="l-clocks"></div>
      </div>
      <div class="card c6">
        <h3>Playbook Evidence Registry (configs/playbooks.json)</h3>
        <div class="scroll"><table id="l-playbooks"><thead><tr><th>Tier</th><th>Playbook</th><th>Accounts</th><th>Horizon</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [6] EVIDENCE CARD -->
  <div id="tab-card" class="tab">
    <div class="card">
      <h3 id="c-title">Evidence Card <span class="muted">Type any ticker in the command bar above</span></h3>
      <div id="c-body" class="muted">Select a ticker from Radar, Sectors, or type NVDA in the top command bar.</div>
    </div>
  </div>

  <!-- [7] INTERACTIVE PAYOFF + SVI SANDBOX -->
  <div id="tab-sandbox" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>Interactive Payoff &amp; SVI Probability Sandbox <span id="sb-meta" class="muted"></span></h3>
        <div class="form-row">
          <label>Ticker <input id="sb-tk" class="inp" style="width:76px" value="SPY"/></label>
          <label>Dir <select id="sb-dir" class="inp"><option value="BULLISH">BULLISH</option><option value="BEARISH">BEARISH</option><option value="NEUTRAL">NEUTRAL</option></select></label>
          <label>Target <input id="sb-tgt" type="range" min="-25" max="25" value="8" oninput="document.getElementById('sb-tgt-v').textContent=(this.value>=0?'+':'')+this.value+'%'" onchange="runSandbox()"/><span id="sb-tgt-v">+8%</span></label>
          <label>Days <input id="sb-days" type="range" min="7" max="180" value="30" oninput="document.getElementById('sb-days-v').textContent=this.value+'d'" onchange="runSandbox()"/><span id="sb-days-v">30d</span></label>
          <label>Risk $ <input id="sb-risk" class="inp" style="width:74px" value="300"/></label>
          <label>Acct <select id="sb-acct" class="inp" onchange="runSandbox()"><option value="tfsa">TFSA</option><option value="taxable">Taxable</option></select></label>
          <label><input id="sb-owns" type="checkbox" onchange="runSandbox()"/> Own 100sh</label>
          <button class="btn good-btn" onclick="runSandbox()">Run Sandbox</button>
        </div>
        <div id="sb-verdict" style="margin:6px 0;font-weight:700"></div>
      </div>
      <div class="card c6">
        <h3>SVI / Market Probability Curve &amp; Share Payoff</h3>
        <div id="sb-svg"></div>
        <div id="sb-chart-read"></div>
      </div>
      <div class="card c6">
        <h3>Vehicle Comparison &amp; Walk-Away Ticket <button class="btn" onclick="copyTicket()">Copy Ticket</button></h3>
        <div class="scroll"><table id="sb-table"><thead><tr><th>Vehicle</th><th>TFSA</th><th class="num">Risk</th><th class="num">Fric%</th><th class="num">Your Edge</th><th class="num">Win%</th></tr></thead><tbody></tbody></table></div>
        <pre id="sb-ticket" class="mono-pre" style="margin-top:10px;padding:10px 12px;background:var(--bg);border:1px solid var(--line);border-radius:6px"></pre>
      </div>
    </div>
  </div>

  <!-- [8] OPTIONS HUB (Multi-Strategy Scanner + T-Shaped Chain Matrix + Flow & Vol Intel) -->
  <div id="tab-options" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Multi-Strategy Options Scanner, T-Shaped Chain Matrix &amp; Flow Intel</span>
          <span>
            <button class="btn active" id="oh-btn-scan" onclick="showOptSub('scan')">Scanner</button>
            <button class="btn" id="oh-btn-chain" onclick="showOptSub('chain')">Chain Matrix</button>
            <button class="btn" id="oh-btn-intel" onclick="showOptSub('intel')">Flow &amp; Vol Intel</button>
            <button class="btn" id="oh-btn-replay" onclick="showOptSub('replay')">Replay</button>
          </span>
        </h3>
        <div id="oh-pane-scan">
          <div class="scan-toolbar">
            <div class="scan-bar-row">
              <span class="scan-lbl">Scan</span>
              <select id="oh-strat" class="inp" onchange="loadOptionsScan(false)">
                <option value="all">All Strategies</option>
                <option value="surface">Surface Optimizer [BEST · TAX]</option>
                <option value="covered_call">Covered Calls [TFSA OK]</option>
                <option value="long_call">Long Call [TFSA OK]</option>
                <option value="long_put">Long Put [TFSA OK]</option>
                <option value="bull_put">Bull Put [O1 · TAX]</option>
                <option value="calendar">Calendar [WATCHLIST · TAX]</option>
                <option value="bear_call">Bear Call [CAUTION · TAX]</option>
                <option value="iron_condor">Iron Condor [CAUTION · TAX]</option>
                <option value="short_put">Short Put [TAXABLE]</option>
              </select>
              <select id="oh-scope" class="inp" title="Universe Scope for Archive / Live Options Scan">
                <option value="auto">Scope: All Archived DB</option>
                <option value="core60">Scope: Core Liquid (60)</option>
                <option value="broad150">Scope: Broad Market (190+)</option>
                <option value="hotlist">Scope: Dynamic Flow Hotlist (OCC/FINRA/EDGAR)</option>
                <option value="custom">Scope: Custom Tickers →</option>
              </select>
              <input id="oh-tickers" class="inp" style="width:170px" placeholder="Custom: RKLB,HOOD,SOFI,APP"/>
              <button class="btn" onclick="loadOptionsScan(false)">Archive Scan</button>
              <button class="btn good-btn" onclick="loadOptionsScan(true)">Live Scan</button>
              <span id="oh-scan-note" class="muted" style="margin-left:auto;font-size:11.5px"></span>
            </div>
            <div class="scan-bar-row filters">
              <span class="scan-lbl">Filter</span>
              <input id="oh-q" class="inp" style="width:230px" placeholder="tfsa clean fric<12% dte>=30" oninput="renderOptScanRows()"/>
              <button class="btn good-btn" onclick="document.getElementById('oh-strat').value='surface';loadOptionsScan(false)">Surface Best</button>
              <button class="btn" onclick="document.getElementById('oh-strat').value='covered_call';loadOptionsScan(false)">Covered Call</button>
              <button class="btn" onclick="document.getElementById('oh-q').value='tfsa clean';renderOptScanRows()">TFSA Clean</button>
              <button class="btn" onclick="document.getElementById('oh-q').value='fric<12%';renderOptScanRows()">Fric&lt;12%</button>
            </div>
          </div>
          <div class="grid">
            <div class="c7" style="max-height:580px;overflow:auto">
              <table id="oh-scan-tbl" class="sticky-tbl"><thead><tr><th>Badge</th><th>Ticker</th><th>Strategy</th><th>Exp</th><th>Strikes</th><th class="num">Mid / RoR</th><th class="num">Ref Price</th><th class="num">Fric%</th><th class="num">Risk$</th><th>TFSA</th></tr></thead><tbody></tbody></table>
            </div>
            <div class="c5">
              <div id="oh-scan-insp" class="card" style="background:var(--panel)"><span class="muted">Click any candidate row to inspect its 2D Price×IV Risk Heatmap, Stage an auto-sized ticket, or log a real fill.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-chain" style="display:none">
          <div class="form-row">
            <input id="oh-ch-tk" class="inp" style="width:82px" value="SPY" placeholder="Ticker"/>
            <select id="oh-ch-exp" class="inp" onchange="loadWebChain(false)"><option value="">Default (~35d)</option></select>
            <select id="oh-ch-band" class="inp" onchange="loadWebChain(false)">
              <option value="0.12">±12%</option><option value="0.20">±20%</option><option value="0.0">All</option>
            </select>
            <button class="btn" onclick="loadWebChain(false)">Load Archive</button>
            <button class="btn good-btn" onclick="loadWebChain(true)">Live Yahoo</button>
            <button class="btn" onclick="clearWebLegs()">Clear Legs</button>
            <span id="oh-ch-meta" class="muted"></span>
          </div>
          <div class="grid">
            <div class="c7" style="max-height:520px;overflow:auto">
              <table id="oh-ch-tbl" class="no-sort sticky-tbl"><thead><tr><th>Stage C</th><th class="num">C.OI</th><th class="num">C.IV</th><th class="num">C.Δ</th><th class="num">C.Bid/Ask</th><th style="text-align:center">STRIKE</th><th class="num">P.Bid/Ask</th><th class="num">P.Δ</th><th class="num">P.IV</th><th class="num">P.OI</th><th>Stage P</th></tr></thead><tbody></tbody></table>
            </div>
            <div class="c5">
              <div class="form-row">
                <label>T+<span id="oh-t-v">0</span>d <input id="oh-t-sl" type="range" min="0" max="60" value="0" oninput="document.getElementById('oh-t-v').textContent=this.value" onchange="analyzeWebLegs()"/></label>
                <label>IV <span id="oh-iv-v">0</span>% <input id="oh-iv-sl" type="range" min="-30" max="30" value="0" oninput="document.getElementById('oh-iv-v').textContent=(this.value>=0?'+':'')+this.value" onchange="analyzeWebLegs()"/></label>
              </div>
              <div id="oh-ch-insp" class="card" style="background:var(--panel)"><span class="muted">Load a ticker to view IV Smile, Dealer GEX walls, or click +B/-S on strikes to build a live multi-leg payoff &amp; 2D Risk Surface.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-intel" style="display:none">
          <div class="form-row">
            <button class="btn good-btn" onclick="loadOptionsIntel()">Refresh Local Intel</button>
            <span id="oh-intel-meta" class="muted">Zero-network Flow &amp; Vol Intel (UOA, OCC, Vol VRP, Skew/GEX, FINRA Reg SHO).</span>
          </div>
          <div class="grid">
            <div class="c6">
              <div class="subcard">
                <h4>Vol-Intel VRP (IV vs RV20 &amp; IV/RV Ratio)</h4>
                <div class="scroll"><table id="oi-vol"><thead><tr><th>Ticker</th><th class="num">IV%</th><th class="num">RV20%</th><th class="num">VRP(vp)</th><th class="num">IV/RV</th><th class="num">1d ΔIV</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>Unusual Options Activity (Chain Archive UOA)</h4>
                <div class="scroll"><table id="oi-uoa"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th>Flag</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>FINRA Reg SHO &amp; ATS Dark-Pool Flow</h4>
                <div class="scroll"><table id="oi-finra"><thead><tr><th>Ticker</th><th class="num">Short%</th><th class="num">20d%</th><th class="num">Z</th><th>Signal</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>OCC Surges &amp; Skew/GEX Leaders</h4>
                <div class="scroll"><table id="oi-skew"><thead><tr><th>Ticker</th><th class="num">Spot</th><th class="num">CW Spread</th><th class="num">Net GEX($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
          </div>
        </div>

        <div id="oh-pane-replay" style="display:none">
          <div class="form-row" style="justify-content:space-between;margin-bottom:8px">
            <span>
              <button class="btn good-btn" onclick="startOptionsReplay()">New Blind Chain</button>
              <label style="margin-left:8px">Limit k <input id="or-k" type="range" min="0" max="1" step="0.05" value="0.25" oninput="updateOptReplayK()"/> <b id="or-k-v">0.25</b> <span id="or-k-badge" class="pill good">O1 ≤0.35</span></label>
            </span>
            <span id="or-meta" class="muted">Masked historical archived chain surface · real follow-up quotes · zero lookahead</span>
          </div>
          <div id="or-body"><p class="muted">Click <b>New Blind Chain</b> to sample a masked archived chain snapshot with as-of GEX, IV Smile, Term Structure &amp; Chart Read.</p></div>
          <div id="or-stats" style="margin-top:12px"></div>
        </div>
      </div>
    </div>
  </div>

  <!-- [9] BROAD MARKET DISCOVERY (11 Evidence Lenses + 800+ Stock & ETF Screener) -->
  <div id="tab-discover" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Broad Market Discovery (11 Evidence Lenses &amp; Full 800+ Stock/ETF Screener)</span>
          <span>
            <button class="btn active" id="disc-btn-screen" onclick="showDiscSub('screen')">Broad Screener</button>
            <button class="btn" id="disc-btn-lenses" onclick="showDiscSub('lenses')">11 Evidence Lenses</button>
            <button class="btn good-btn" onclick="updatePricesLive(true)">+ Expand to 800+ Tickers</button>
            <button class="btn" onclick="loadDiscover(true)">Reload</button>
          </span>
        </h3>
        <div id="d-uni-banner" class="muted" style="margin-bottom:8px">Loading universe coverage…</div>

        <div id="disc-pane-screen">
          <div class="form-row">
            <input id="ds-q" class="inp" style="width:200px" placeholder="Search ticker, sector, tag…" oninput="renderBroadScreener()"/>
            <select id="ds-sec" class="inp" onchange="renderBroadScreener()">
              <option value="">All Sectors</option>
              <option value="XLK">XLK Tech</option><option value="SMH">SMH Semis</option>
              <option value="XLF">XLF Financials</option><option value="XLV">XLV Healthcare</option>
              <option value="XLE">XLE Energy</option><option value="XLI">XLI Industrials</option>
              <option value="XLY">XLY Discr</option><option value="XLP">XLP Staples</option>
              <option value="XLC">XLC Comm</option><option value="XLB">XLB Materials</option>
              <option value="XLU">XLU Utilities</option><option value="XLRE">XLRE REITs</option>
            </select>
            <button class="btn active" id="dsp-all" onclick="setBroadPreset('all')">All</button>
            <button class="btn good-btn" id="dsp-favor_leaders" onclick="setBroadPreset('favor_leaders')">FAVOR Leaders</button>
            <button class="btn" id="dsp-pullbacks" onclick="setBroadPreset('pullbacks')">Pullbacks</button>
            <button class="btn" id="dsp-hot_flow" onclick="setBroadPreset('hot_flow')">Hot Flow</button>
            <button class="btn" id="dsp-near_high" onclick="setBroadPreset('near_high')">Near 52wH</button>
            <button class="btn" id="dsp-oversold" onclick="setBroadPreset('oversold')">RSI(2)≤15</button>
            <button class="btn" id="dsp-options" onclick="setBroadPreset('options')">Has Options</button>
            <button class="btn" id="dsp-etfs" onclick="setBroadPreset('etfs')">ETFs</button>
            <span id="ds-count" class="muted" style="margin-left:auto"></span>
          </div>
          <div id="ds-summary" class="summary-strip" style="display:none"></div>
          <div style="max-height:560px;overflow:auto">
            <table id="ds-tbl" class="sticky-tbl">
              <thead><tr><th>Ticker</th><th>Sec</th><th>21d</th><th class="num">Spot</th><th class="num">1d%</th><th class="num">5d%</th><th class="num">12-1m%</th><th class="num">vs 200d</th><th class="num">52w Pos / Hi</th><th class="num">RSI(2)</th><th class="num">RV20%</th><th class="num">Vol ($/d)</th><th>Tags / Flags</th><th>Action</th></tr></thead>
              <tbody><tr><td colspan="14" class="muted">Click [9] DISCOVERY to load full market screen…</td></tr></tbody>
            </table>
          </div>
          <div id="ds-more" class="show-more-bar" style="display:none"></div>
        </div>

        <div id="disc-pane-lenses" style="display:none">
          <div class="form-row" id="dl-pills"></div>
          <div id="dl-body" class="grid"></div>
        </div>
      </div>
    </div>
  </div>
</main>

<!-- Post-Mortem Close Pick Modal -->
<div id="close-modal" class="modal-bg">
  <div class="modal-box">
    <h3 style="margin-top:0;color:var(--primary)">Close Pick &amp; 10-Second Post-Mortem</h3>
    <div id="cm-label" style="margin-bottom:8px"></div>
    <div class="form-row"><label>Exit Price <input id="cm-px" class="inp" style="width:110px"/></label></div>
    <div class="form-row">
      <label>Post-Mortem Tag
        <select id="cm-tag" class="inp">
          <option value="PLAN_WORKED">1. Plan Worked</option>
          <option value="BAD_FILL">2. Bad Fill / Slippage</option>
          <option value="THESIS_WRONG">3. Thesis Wrong</option>
          <option value="REGIME_SHIFT">4. Regime Shift</option>
          <option value="BROKE_RULES">5. Broke My Rules</option>
          <option value="TIME_EXIT">6. Time Exit</option>
        </select>
      </label>
    </div>
    <div class="form-row"><input id="cm-note" class="inp" style="width:100%" placeholder="Short note (optional)"/></div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmClosePick()">Close Pick</button>
    </div>
  </div>
</div>

<!-- Close Paper Option Modal -->
<div id="close-opt-modal" class="modal-bg">
  <div class="modal-box">
    <h3 style="margin-top:0;color:var(--primary)">Close Paper Option Position</h3>
    <div id="co-label" style="margin-bottom:8px"></div>
    <div class="form-row"><label>Exit Price ($) <input id="co-px" class="inp" style="width:110px" placeholder="0.50"/></label></div>
    <div class="form-row">
      <label>Post-Mortem Tag
        <select id="co-tag" class="inp">
          <option value="PLAN_WORKED">1. Plan Worked (50% TP / 21d)</option>
          <option value="BAD_FILL">2. Bad Fill / Slippage</option>
          <option value="THESIS_WRONG">3. Thesis Wrong</option>
          <option value="REGIME_SHIFT">4. Regime Shift</option>
          <option value="BROKE_RULES">5. Broke Rules</option>
          <option value="TIME_EXIT">6. Time Exit</option>
        </select>
      </label>
    </div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseOptModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmCloseOption()">Close Option</button>
    </div>
  </div>
</div>

<!-- Unified Trade Staging Drawer & Real Fill Logger Modal -->
<div id="ticket-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span id="tm-title">Trade Staging Ticket &amp; Limit Ladder</span>
      <button class="btn" onclick="hideTicketModal()">✕ Close</button>
    </h3>
    <div id="tm-h4-banner" style="display:none"></div>
    <div id="tm-cooldown-banner" style="display:none"></div>
    <div id="tm-gates"></div>
    <div id="tm-sizing" class="subcard" style="margin:8px 0"></div>
    <div id="tm-book-impact" class="subcard" style="margin:8px 0;display:none"></div>
    <div class="thesis-lock" id="tm-thesis-wrap">
      <div class="thesis-lock-head">
        <span>Pre-Trade Thesis Lock (optional)</span>
        <span id="tm-cr-badge" class="thesis-lock-meta"></span>
      </div>
      <div class="thesis-lock-row">
        <input id="tm-thesis" maxlength="280" autocomplete="off" placeholder="1-line thesis (saved with paper log / pick / fill)"/>
        <select id="tm-setup" aria-label="Staged setup tag">
          <option value="">Setup tag (optional)</option>
          <option value="O1_BULL_PUT">O1 Bull Put</option>
          <option value="PULLBACK">Uptrend Pullback</option>
          <option value="COVERED_CALL">Covered Call</option>
          <option value="DEBIT_VERTICAL">Debit Vertical</option>
          <option value="VOL_VRP">Rich Vol / VRP</option>
          <option value="BREAKOUT">Breakout</option>
          <option value="EVENT_CATALYST">Catalyst / Drift</option>
          <option value="DISCRETIONARY">Discretionary</option>
        </select>
      </div>
    </div>
    <div id="tm-o1-sprint"></div>
    <pre id="tm-ladder" class="mono-pre" style="padding:8px;background:var(--panel);border-radius:3px;font-size:11px;margin-bottom:8px"></pre>
    <div class="subcard" style="margin-bottom:8px">
      <div class="form-row" style="justify-content:space-between;margin-bottom:6px">
        <b id="tm-o1" style="font-size:11.5px;color:var(--strong)"></b>
        <span id="tm-o1-status" class="muted" style="font-size:11px"></span>
      </div>
      <div class="form-row" style="justify-content:space-between;margin-bottom:0">
        <span class="btn-pair">
          <button class="btn good-btn" onclick="quickLogFill(true)">✓ Log Limit Filled</button>
          <button class="btn" onclick="quickLogFill(false)">✕ Log Limit Aborted</button>
          <button class="btn" id="tm-log-paper-btn" onclick="logStagedWithThesis()">+ Paper Log with Thesis</button>
        </span>
        <button class="btn" onclick="copyStagedTicket()">Copy Broker Ticket</button>
      </div>
    </div>
    <hr style="border:0;border-top:1px solid var(--border);margin:10px 0"/>
    <h4 style="margin:0 0 6px;color:var(--primary)">Log Real Brokerage Fill Attempt (data/fills.db · Calibrates k)</h4>
    <div class="form-row">
      <select id="lf-broker" class="inp">
        <option value="wealthsimple">Wealthsimple</option>
        <option value="ibkr">IBKR</option>
      </select>
      <input id="lf-tk" class="inp" style="width:72px" placeholder="Ticker"/>
      <input id="lf-struct" class="inp" style="width:190px" placeholder="O1 Bull Put 550/520"/>
      <select id="lf-side" class="inp" onchange="updateLiveFillK()">
        <option value="BUY">BUY</option>
        <option value="SELL">SELL</option>
      </select>
    </div>
    <div class="form-row">
      <label>Bid <input id="lf-bid" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Ask <input id="lf-ask" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Limit <input id="lf-lim" class="inp" style="width:68px" oninput="updateLiveFillK()"/></label>
      <label>Fill <input id="lf-fill" class="inp" style="width:68px" placeholder="opt" oninput="updateLiveFillK()"/></label>
      <label>Wait(s) <input id="lf-wait" class="inp" style="width:60px" placeholder="120"/></label>
      <label><input id="lf-filled" type="checkbox" checked onchange="updateLiveFillK()"/> Filled</label>
    </div>
    <div class="form-row" style="justify-content:space-between">
      <span id="lf-k-badge" class="pill info">k = —</span>
      <span>
        <input id="lf-notes" class="inp" style="width:200px" placeholder="Notes (optional)"/>
        <button class="btn good-btn" onclick="submitRealFill()">Save Real Fill</button>
      </span>
    </div>
  </div>
</div>

<!-- O1 sprint: fills waiting for a post-fill markout -->
<div id="markout-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span>Post-Fill Markouts (combo mid 15+ minutes after each fill)</span>
      <button class="btn" onclick="hideMarkoutModal()">✕ Close</button>
    </h3>
    <p class="muted" style="font-size:12px;margin:0 0 8px">A live mid is used only when every saved leg has a two-sided quote; otherwise type the mid you see. Nothing is filled in. Values stay hidden until the O1 read at 20 fills.</p>
    <div id="markout-list"></div>
  </div>
</div>

<!-- Unified Command Palette Modal -->
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Command palette">
  <input id="cmd-dlg-in" class="cmd-input" type="search" placeholder="Jump: NVDA, SPY WB, CHAIN QQQ, SCAN bull_put, sectors, decide, crypto, density…" autocomplete="off"/>
  <div id="cmd-dlg-list" class="cmd-list"></div>
</dialog>

<script>
"""

SHELL_TAIL = """</script>
</body>
</html>
"""
