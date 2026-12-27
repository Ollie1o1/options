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
      <!--NAV_SECTIONS-->
      <span id="h-xheat" class="up-badge tone-cool" onclick="showTab('book'); scrollToUnifiedPortfolio()" title="Risk in every open position, all books together, against your limit">All risk —</span>
      <span class="right">
        <span id="status-toast" class="toast" role="status">Ready</span>
        <button class="btn" id="b-cmd" onclick="openDeskCmd()" title="Go to any ticker, coin or screen (press / or Ctrl+K)">Jump</button>
        <button class="btn" onclick="loadAll(true)" title="Refresh desk data (press r)">Refresh</button>
        <button class="btn" id="b-density" onclick="toggleDensity()" title="More or less space between rows">☰ Cozy</button>
        <button class="btn" id="b-theme" onclick="cycleTheme()" title="Change colours: Dark, Slate or Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <!--NAV_TABS-->
  </div>
</header>

<main class="wrap">
  <div class="ctx-deck">
    <div class="ctx-row facts">
      <span class="top-fact"><small>SPY</small><b id="tb-spy">—</b></span>
      <span class="top-fact"><small>VIX</small><b id="tb-vix">—</b></span>
      <span class="top-fact"><small>Market</small><b id="tb-exec">—</b></span>
      <span class="top-fact"><small>Risk appetite</small><b id="tb-regime">—</b></span>
      <span class="top-fact clickable" onclick="location.href='/decide?tab=thesis'" title="The economy, volatility and trend together"><small>Backdrop</small><b id="tb-xregime">—</b></span>
      <span class="top-fact clickable" onclick="showTab('book')" title="Risk in your open stock picks and paper options, as a share of the account, against the limit. All risk, at the top, counts every book."><small>Stock risk</small><b id="tb-heat">—</b></span>
      <span class="top-fact clickable" onclick="showTab('book')" title="The core sleeve's stop rule (docs/CORE_SLEEVE_STOP_RULES.md)"><small>Core sleeve</small><b id="tb-guard">—</b></span>
      <span class="top-fact"><small>Next</small><b id="tb-macro">—</b></span>
      <span class="top-fact" hidden><small>Data</small><b id="tb-fresh">—</b></span>
    </div>
    <div class="ctx-row subtle">
      <form class="cmd-inline" onsubmit="runCmd(); return false">
        <input id="cmd-in" aria-label="Ticker or screen" placeholder="A ticker or a screen: NVDA, discover, chain SPY" autocomplete="off" spellcheck="false"/>
        <button class="btn go">Go</button>
      </form>
      <div class="tool-group">
        <button class="btn" onclick="scanLiveEtfs('bull_put')" title="Fetch live option chains for the broad funds and list the spreads worth a look">Scan ETF spreads</button>
        <button class="btn" onclick="openQuickFillLog()" title="Write down a trade you made">Log a fill</button>
        <button class="btn" id="btn-upd-prices" onclick="updatePricesLive(false)">Update prices</button>
        <button class="btn" id="btn-upd-alpha" onclick="refreshAlphaLive()">Update options data</button>
        <button class="btn" id="btn-live-tape" onclick="toggleLiveTape()" title="Fetch SPY, QQQ and your open picks every minute">Live prices: off</button>
        <a class="btn" href="/desk/reports" target="_blank">Reports</a>
      </div>
    </div>
  </div>
  <!-- [0] 60-SECOND MORNING RITUAL -->
  <div id="tab-ritual" class="tab">
    <div class="grid">
      <div class="c12" id="r-hero">
        <div class="card">
          <h3>Morning check <span id="r-grade" class="pill good">—</span></h3>
          <div class="muted">Reading this morning…</div>
        </div>
      </div>
      <div class="c12" id="r-kpis"></div>
      <div class="card c12">
        <h3>
          <span>Five things to look at <span id="r-asof" class="sub-note"></span></span>
          <span class="btn-pair">
            <span id="r-prog-txt" class="muted" style="font-size:11.5px;margin-right:4px">0 / 5 reviewed</span>
            <button class="btn" onclick="resetRitualChecklist()">Start over</button>
            <button class="btn good-btn" onclick="showTab('today')">Open Stocks today</button>
          </span>
        </h3>
        <div id="r-steps">Reading the checklist…</div>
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
          <span>Other ideas and how they tested, by days to expiry</span>
          <span id="t-o1-meter" class="muted" style="font-weight:400;text-transform:none"></span>
        </h3>
        <div id="t-best-actions" class="kpi-grid" style="margin-bottom:10px"></div>
        <div style="overflow-x:auto">
          <table id="t-dte-strip"><thead><tr><th>Days to expiry</th><th>Evidence</th><th>Example</th><th class="num" title="The middle price, and the worst price worth accepting">Mid, limit</th><th class="num" title="Cost to get in and out, as a share of the price">Cost to trade</th><th class="num" title="Share of past trades that made money, before comparing with simply holding SPY. A high win rate can still lose to SPY.">Past wins, before comparing with SPY</th><th class="num" title="Profit factor (gains divided by losses), and the worst losses">Gains to losses</th><th></th></tr></thead><tbody></tbody></table>
        </div>
      </div>
      <div class="card c7">
        <h3>This morning in words <span id="t-asof" class="muted"></span></h3>
        <div id="t-plan">Loading…</div>
      </div>
      <div class="card c5">
        <h3><span>Core sleeve <span class="sub-note">tested, TFSA, US dollars at Wealthsimple</span></span><span><span id="t-guard" class="pill info" style="margin-right:6px">Stop rule —</span><span id="t-sgov" class="badge b-green"></span></span></h3>
        <div id="t-core"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Fund spreads, 60 to 120 days, live <span class="sub-note">Test O1, limit orders only, taxable account</span></span>
          <span class="btn-pair">
            <button class="btn good-btn" onclick="scanLiveEtfs('bull_put')">Scan bull puts</button>
            <button class="btn" onclick="scanLiveEtfs('bear_call')">Scan bear calls</button>
          </span>
        </h3>
        <div id="t-live-meta" class="muted" style="margin-bottom:8px">Press Scan bull puts to fetch live option prices from Yahoo.</div>
        <div class="scroll"><table id="t-live-etfs"><thead><tr><th>Ticker</th><th>Expires</th><th>Strikes</th><th class="num" title="Delta of the sold option: roughly the chance it ends in the money">Short delta</th><th class="num">Mid</th><th class="num">Lowest limit</th><th class="num">Spread</th><th class="num">Most you can lose</th><th>Notes</th><th></th></tr></thead><tbody><tr><td colspan="10" class="muted">Not scanned yet. Press Scan bull puts.</td></tr></tbody></table></div>
        <div id="t-live-skipped" class="muted" style="margin-top:6px;font-size:11.5px"></div>
      </div>
      <div class="card c12">
        <h3>
          <span>Everything the scans found <span class="sub-note">press a row for its card, or Stage to prepare an order</span></span>
          <span class="tier-bar">
            <button class="btn active" id="rt-ALL" onclick="setRadarTier('ALL')">All</button>
            <button class="btn" id="rt-VALIDATED" onclick="setRadarTier('VALIDATED')">Validated</button>
            <button class="btn" id="rt-LEAD" onclick="setRadarTier('LEAD')">Lead</button>
            <button class="btn" id="rt-WATCHLIST" onclick="setRadarTier('WATCHLIST')">Watchlist</button>
            <button class="btn" id="btn-radar-div" onclick="toggleRadarDiversify()">One per sector: off</button>
          </span>
        </h3>
        <div class="scroll"><table id="t-radar"><thead><tr><th>Tier</th><th>Ticker</th><th>Strategy</th><th>Direction</th><th class="num">Match</th><th class="num">Cost</th><th>Notes</th><th>Setup</th><th></th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [2] SECTORS RRG -->
  <div id="tab-sectors" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3><span>Sector rotation</span><span class="sub-note">strength over 3 months, against whether it is speeding up</span></h3>
        <div id="s-rrg"></div>
        <div id="s-rrg-read"></div>
      </div>
      <div class="card c6">
        <h3>Sector funds, ranked <span class="sub-note">the tested order</span></h3>
        <div class="scroll"><table id="s-board"><thead><tr><th>#</th><th>ETF</th><th>21d</th><th>Sector</th><th>Call</th><th class="num" title="Share of the core sleeve">Core share</th><th class="num" title="Strength against SPY over 1 month">1 month</th><th class="num" title="Strength against SPY over 3 months">3 months</th><th class="num" title="Distance above the 200-day average">Above 200-day</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [3] ALPHA LABS -->
  <div id="tab-alpha" class="tab">
    <div class="grid">
      <div class="card c6">
        <h3>What option prices say about the shares <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-skew"><thead><tr><th>Ticker</th><th class="num">Quotes from</th><th class="num">Spot then</th><th class="num">CW IV Spread</th><th class="num">Put Smirk</th><th class="num">Net GEX ($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Rates, credit and other background <span class="pill info">CONTEXT</span></h3>
        <div id="a-macro">Loading…</div>
      </div>
      <div class="card c6">
        <h3>Option volume surges, all exchanges <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-occ"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th class="num">1d OI Δ%</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c6">
        <h3>Calendar spreads on funds <span class="pill warn">Taxable only</span></h3>
        <div class="scroll"><table id="a-cal"><thead><tr><th>ETF</th><th>Near and far expiry</th><th class="num">Strike</th><th class="num" title="Implied volatility of the near expiry minus the far one">Volatility gap</th><th class="num">Mid debit</th><th class="num">Cost to trade</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>Short volume and off-exchange trading (FINRA) <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-finra"><thead><tr><th>Ticker</th><th>Date</th><th class="num">Short%</th><th class="num">20d Avg%</th><th class="num">Z-Score</th><th class="num">ATS Avg Blk</th><th>Read</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12">
        <h3>Company filings: spinoffs, activists, guidance, buybacks <span class="pill warn">WATCHLIST</span></h3>
        <div class="scroll"><table id="a-edgar"><thead><tr><th>Type</th><th>Ticker</th><th>Filed</th><th>What happened</th><th>Source</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [4] GHOST RACE & BOOK -->
  <div id="tab-book" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Portfolio Heat &amp; 3-Bucket P&amp;L Attribution (Edge vs Slippage vs Discipline)</span>
          <button class="btn good-btn" onclick="openQuickFillLog()">Log a fill</button>
        </h3>
        <div id="b-heat-strip" style="margin-bottom:10px"></div>
        <div id="b-attr-strip" class="kpi-grid"></div>
      </div>
      <div class="card c12" id="b-unified-card">
        <h3>
          <span>Unified Cross-Desk Portfolio Greeks &amp; Joint Crisis Stress Test</span>
          <span id="b-unified-meta" class="sub-note">TFSA Core + Equity Picks + Options (BS) + Crypto Paper / HL Wallet</span>
        </h3>
        <div id="b-unified"><span class="muted">Adding up every open position…</span></div>
      </div>
      <div class="card c12">
        <h3><span>Your book against the benchmarks <span class="sub-note">all start at 100</span></span><span id="b-race-meta" class="sub-note"></span></h3>
        <div id="b-race-svg"></div>
        <div id="b-race-read"></div>
      </div>
      <div class="card c7">
        <h3><span>Your stock and fund picks</span><span id="lg-size-hint" class="sub-note"></span></h3>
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
          <button class="btn good-btn" style="min-height:var(--ctrl-h)" onclick="submitLogPick()">Log pick</button>
        </div>
        <div class="thesis-lock">
          <div class="thesis-lock-head">
            <span>Pre-Trade Thesis Lock (optional)</span>
            <span id="lg-cr-badge" class="thesis-lock-meta"><span class="muted">The chart read attaches itself from the Ticker card</span></span>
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
        <h3>Account, TFSA room and US dividend tax</h3>
        <div id="b-safety"></div>
        <div class="form-grid cols-3" style="margin-top:8px">
          <label class="f">TFSA ($)<input id="pf-tfsa" class="inp" placeholder="15000" title="TFSA Balance (USD)"/></label>
          <label class="f">Risk ($)<input id="pf-risk" class="inp" placeholder="300" title="Per-trade risk budget (USD)"/></label>
          <label class="f">Cash ETF<input id="pf-cash" class="inp" placeholder="SGOV"/></label>
          <label class="f">Room CAD<input id="pf-room" class="inp" placeholder="7000"/></label>
          <label class="f">YTD CAD<input id="pf-ytd" class="inp" placeholder="0"/></label>
          <button class="btn go" style="min-height:var(--ctrl-h)" onclick="saveProfileWeb()">Save</button>
        </div>
        <div id="ws-drop" class="dropzone" onclick="document.getElementById('ws-file').click()">
          Drop Wealthsimple Activity CSV here (or click to browse) — idempotent zero-typing sync
          <input type="file" id="ws-file" accept=".csv" style="display:none" onchange="handleWsFile(this.files[0])"/>
        </div>
        <div id="b-rebal" style="margin-top:12px"></div>
        <div id="b-core-holdings" style="margin-top:12px"></div>
      </div>
      <div class="card c12">
        <h3><span>Open paper options</span><span class="sub-note">flagged at 21 days to expiry and at half the possible profit</span></h3>
        <div class="scroll"><table id="b-open-opts"><thead><tr><th>ID</th><th>Ticker</th><th>Strategy / Thesis</th><th>Exp / DTE</th><th>Strikes</th><th class="num">Entry</th><th class="num">Qty</th><th class="num">Risk $</th><th>Alert</th><th>Action</th></tr></thead><tbody></tbody></table></div>
      </div>
      <div class="card c12" id="b-exec-coach-card">
        <h3>
          <span>Execution Edge Coach (H4 OPRA Timing · Realized Limit k vs 0.35 O1 Hurdle)</span>
          <span id="b-ec-meta" class="sub-note">data/fills.db</span>
        </h3>
        <div id="b-o1-sprint"></div>
        <div id="b-exec-coach"><span class="muted">Comparing your fills with the quotes…</span></div>
      </div>
      <div class="card c12" id="b-opt-forensics-card">
        <h3><span>What closed option trades did on the way</span><span id="b-of-meta" class="sub-note">from stored two-sided quotes only</span></h3>
        <div id="b-opt-forensics"><span class="muted">Reading closed option trades…</span></div>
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
            <button class="btn" onclick="loadMissionControl(true)">Check again</button>
          </span>
        </h3>
        <div id="l-mission-control"><span class="muted">Reading the study dates and any missed recordings…</span></div>
      </div>
      <div class="card c12">
        <h3>Is each data source alive?</h3>
        <div id="l-leds" class="led-row"></div>
      </div>
      <div class="card c12">
        <h3>Nightly recordings, last five sessions, and Test O1 fills</h3>
        <div id="l-capture">Loading capture health…</div>
      </div>
      <div class="card c6">
        <h3>What each kind of mistake cost</h3>
        <div class="scroll"><table id="l-mistakes"><thead><tr><th>Tag</th><th class="num">Trades</th><th class="num">Win%</th><th class="num">Avg Ret</th><th class="num">Net $</th></tr></thead><tbody></tbody></table></div>
        <h3 style="margin-top:16px">Preregistered Experiment Clocks</h3>
        <div id="l-clocks"></div>
      </div>
      <div class="card c6">
        <h3>Playbooks and how strong the evidence is</h3>
        <div class="scroll"><table id="l-playbooks"><thead><tr><th>Tier</th><th>Playbook</th><th>Accounts</th><th>Horizon</th></tr></thead><tbody></tbody></table></div>
      </div>
    </div>
  </div>

  <!-- [6] EVIDENCE CARD -->
  <div id="tab-card" class="tab">
    <div class="card">
      <h3 id="c-title">Ticker card <span class="sub-note">type a ticker in the box above</span></h3>
      <div id="c-body" class="muted">Type a ticker in the box above, or press one in any table.</div>
    </div>
  </div>

  <!-- [7] INTERACTIVE PAYOFF + SVI SANDBOX -->
  <div id="tab-sandbox" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>Payoff: shares against options <span id="sb-meta" class="sub-note"></span></h3>
        <form class="ctl-row" onsubmit="runSandbox(); return false">
          <label class="ctl" style="width:96px"><span>Ticker</span><input id="sb-tk" value="SPY" autocomplete="off" spellcheck="false" onchange="runSandbox()"/></label>
          <label class="ctl"><span>You expect it to</span><select id="sb-dir" onchange="runSandbox()"><option value="BULLISH">Rise</option><option value="BEARISH">Fall</option><option value="NEUTRAL">Stay put</option></select></label>
          <label class="ctl grow"><span>By how much <output id="sb-tgt-v">+8%</output></span><input id="sb-tgt" type="range" min="-25" max="25" value="8" oninput="sbLive()"/></label>
          <label class="ctl grow"><span>Within <output id="sb-days-v">30 days</output></span><input id="sb-days" type="range" min="7" max="180" value="30" oninput="sbLive()"/></label>
          <label class="ctl" style="width:110px"><span>Most to lose, $</span><input id="sb-risk" value="500" inputmode="numeric" onchange="runSandbox()"/></label>
          <label class="ctl"><span>Account</span><select id="sb-acct" onchange="runSandbox()"><option value="tfsa">TFSA</option><option value="taxable">Taxable</option></select></label>
          <label class="ctl check"><input id="sb-owns" type="checkbox" onchange="runSandbox()"/> I own 100 shares</label>
          <button class="btn go">Compare</button>
        </form>
        <div id="sb-note"></div>
        <p id="sb-verdict" class="lead-line"></p>
      </div>
      <div class="card c6">
        <h3>What each price would pay</h3>
        <div id="sb-svg"></div>
        <div id="sb-chart-read"></div>
      </div>
      <div class="card c6">
        <h3>Ways to trade it <button class="btn" onclick="copyTicket()">Copy the order</button></h3>
        <div class="scroll"><table id="sb-table"><thead><tr><th>Way</th><th>TFSA</th><th class="num">At risk</th><th class="num" title="Cost to get in and out, as a share of the possible gain">Cost</th><th class="num" title="Average result if the stock does what you said above. It is your view worked through, not evidence that the view is right.">If you are right</th><th class="num" title="Chance of a gain if the stock does what you said above">Wins</th></tr></thead><tbody></tbody></table></div>
        <pre id="sb-ticket" class="mono-pre" style="margin-top:10px;padding:10px 12px;background:var(--bg);border:1px solid var(--line);border-radius:6px"></pre>
      </div>
    </div>
  </div>

<!--COSTS_PANE-->
  <!-- [8] OPTIONS HUB (Multi-Strategy Scanner + T-Shaped Chain Matrix + Flow & Vol Intel) -->
  <div id="tab-options" class="tab">
    <div class="grid">
      <div class="card c12">
        <h3>
          <span>Option scans</span>
          <span>
            <button class="btn active" id="oh-btn-scan" onclick="showOptSub('scan')">Scan</button>
            <button class="btn" id="oh-btn-chain" onclick="showOptSub('chain')">Chain</button>
            <button class="btn" id="oh-btn-intel" onclick="showOptSub('intel')">Flow and volatility</button>
            <button class="btn" id="oh-btn-replay" onclick="showOptSub('replay')">Replay</button>
          </span>
        </h3>
        <div id="oh-pane-scan">
          <div class="scan-toolbar">
            <div class="scan-bar-row">
              <span class="scan-lbl">Scan</span>
              <select id="oh-strat" class="inp" onchange="loadOptionsScan(false)">
                <option value="all">Every strategy</option>
                <option value="surface">Best of all spreads (taxable)</option>
                <option value="covered_call">Covered call (TFSA)</option>
                <option value="long_call">Buy a call (TFSA)</option>
                <option value="long_put">Buy a put (TFSA)</option>
                <option value="bull_put">Bull put, Test O1 (taxable)</option>
                <option value="calendar">Calendar, watchlist (taxable)</option>
                <option value="bear_call">Bear call, caution (taxable)</option>
                <option value="iron_condor">Iron condor, caution (taxable)</option>
                <option value="short_put">Sell a put (taxable)</option>
              </select>
              <select id="oh-scope" class="inp" title="Universe Scope for Archive / Live Options Scan">
                <option value="auto">Every stock with stored quotes</option>
                <option value="core60">60 most traded</option>
                <option value="broad150">190 across the market</option>
                <option value="hotlist">Stocks with unusual flow</option>
                <option value="custom">My tickers, typed at right</option>
              </select>
              <input id="oh-tickers" class="inp" style="width:170px" placeholder="RKLB, HOOD, SOFI" aria-label="My tickers"/>
              <button class="btn" onclick="loadOptionsScan(false)">Scan stored quotes</button>
              <button class="btn good-btn" onclick="loadOptionsScan(true)">Scan live</button>
              <span id="oh-scan-note" class="muted" style="margin-left:auto;font-size:11.5px"></span>
            </div>
            <div class="scan-bar-row filters">
              <span class="scan-lbl">Filter</span>
              <input id="oh-q" class="inp" style="width:230px" placeholder="tfsa clean fric&lt;12% dte&gt;=30" aria-label="Filter" oninput="renderOptScanRows()"/>
              <button class="btn good-btn" onclick="document.getElementById('oh-strat').value='surface';loadOptionsScan(false)">Best spreads</button>
              <button class="btn" onclick="document.getElementById('oh-strat').value='covered_call';loadOptionsScan(false)">Covered calls</button>
              <button class="btn" onclick="document.getElementById('oh-q').value='tfsa clean';renderOptScanRows()">TFSA, no warnings</button>
              <button class="btn" onclick="document.getElementById('oh-q').value='fric<12%';renderOptScanRows()">Cheap to trade</button>
            </div>
          </div>
          <div class="grid">
            <div class="c7" style="max-height:580px;overflow:auto">
              <table id="oh-scan-tbl" class="sticky-tbl"><thead><tr><th>Evidence</th><th>Ticker</th><th>Strategy</th><th>Expires</th><th>Strikes</th><th class="num" title="Middle price, and the return on the money at risk">Mid, return</th><th class="num">Limit</th><th class="num" title="Cost to get in and out, as a share of the price">Cost</th><th class="num">At risk</th><th>TFSA</th></tr></thead><tbody></tbody></table>
            </div>
            <div class="c5">
              <div id="oh-scan-insp" class="card" style="background:var(--panel)"><span class="muted">Press a row to see what it makes or loses at each price and volatility, and to prepare an order.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-chain" style="display:none">
          <div class="form-row">
            <input id="oh-ch-tk" class="inp" style="width:82px" value="SPY" placeholder="Ticker"/>
            <select id="oh-ch-exp" class="inp" onchange="loadWebChain(OH_CHAIN_LIVE)"><option value="">About 35 days</option></select>
            <select id="oh-ch-band" class="inp" onchange="loadWebChain(OH_CHAIN_LIVE)">
              <option value="0.12">±12%</option><option value="0.20">±20%</option><option value="0.0">All</option>
            </select>
            <button class="btn" onclick="loadWebChain(false)">Stored quotes</button>
            <button class="btn good-btn" onclick="loadWebChain(true)">Live quotes</button>
            <button class="btn" onclick="clearWebLegs()">Clear legs</button>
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
              <div id="oh-ch-insp" class="card" style="background:var(--panel)"><span class="muted">Load a ticker, then press +B or -S on strikes to build a trade and see what it makes or loses.</span></div>
            </div>
          </div>
        </div>

        <div id="oh-pane-intel" style="display:none">
          <div class="form-row">
            <button class="btn good-btn" onclick="loadOptionsIntel()">Refresh</button>
            <span id="oh-intel-meta" class="muted">From stored data only; nothing is fetched.</span>
          </div>
          <div class="grid">
            <div class="c6">
              <div class="subcard">
                <h4>Expected against actual movement</h4>
                <div class="scroll"><table id="oi-vol"><thead><tr><th>Ticker</th><th class="num" title="Implied volatility: the movement option prices expect">Expected</th><th class="num" title="Actual movement over the last 20 days, per year">Actual, 20 days</th><th class="num" title="Expected minus actual, in points">Gap</th><th class="num">Ratio</th><th class="num" title="Change in expected movement since the day before">1-day change</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>Unusual option volume</h4>
                <div class="scroll"><table id="oi-uoa"><thead><tr><th>Ticker</th><th class="num">Vol</th><th class="num">OI</th><th class="num">Vol/OI</th><th>Flag</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>Short volume and off-exchange trading</h4>
                <div class="scroll"><table id="oi-finra"><thead><tr><th>Ticker</th><th class="num">Short%</th><th class="num">20d%</th><th class="num">Z</th><th>Signal</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
            <div class="c6">
              <div class="subcard">
                <h4>Volume surges and skew</h4>
                <div class="scroll"><table id="oi-skew"><thead><tr><th>Ticker</th><th class="num">Quotes from</th><th class="num">Spot then</th><th class="num">CW Spread</th><th class="num">Net GEX($M)</th><th>Read</th></tr></thead><tbody></tbody></table></div>
              </div>
            </div>
          </div>
        </div>

        <div id="oh-pane-replay" style="display:none">
          <div class="form-row" style="justify-content:space-between;margin-bottom:8px">
            <span>
              <button class="btn good-btn" onclick="startOptionsReplay()">New hidden chain</button>
              <label style="margin-left:8px">Limit k <input id="or-k" type="range" min="0" max="1" step="0.05" value="0.25" oninput="updateOptReplayK()"/> <b id="or-k-v">0.25</b> <span id="or-k-badge" class="pill good">O1 ≤0.35</span></label>
            </span>
            <span id="or-meta" class="muted">A real past chain with its name and date hidden, then what happened next</span>
          </div>
          <div id="or-body"><p class="muted">Press <b>New hidden chain</b> to practise on a real past option chain without knowing which one it is.</p></div>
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
            <button class="btn active" id="disc-btn-screen" onclick="showDiscSub('screen')">All stocks</button>
            <button class="btn" id="disc-btn-lenses" onclick="showDiscSub('lenses')">11 tested lenses</button>
            <button class="btn good-btn" onclick="updatePricesLive(true)">Fetch prices for all 800</button>
            <button class="btn" onclick="loadDiscover(true)">Reload</button>
          </span>
        </h3>
        <div id="d-uni-banner" class="muted" style="margin-bottom:8px">Counting the stocks with prices…</div>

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
            <button class="btn good-btn" id="dsp-favor_leaders" onclick="setBroadPreset('favor_leaders')">Strong sectors</button>
            <button class="btn" id="dsp-pullbacks" onclick="setBroadPreset('pullbacks')">Pullbacks</button>
            <button class="btn" id="dsp-hot_flow" onclick="setBroadPreset('hot_flow')">Unusual flow</button>
            <button class="btn" id="dsp-near_high" onclick="setBroadPreset('near_high')">Near 52-week high</button>
            <button class="btn" id="dsp-oversold" onclick="setBroadPreset('oversold')">Oversold</button>
            <button class="btn" id="dsp-options" onclick="setBroadPreset('options')">Has option quotes</button>
            <button class="btn" id="dsp-etfs" onclick="setBroadPreset('etfs')">ETFs</button>
            <span id="ds-count" class="muted" style="margin-left:auto"></span>
          </div>
          <div id="ds-summary" class="summary-strip" style="display:none"></div>
          <div style="max-height:560px;overflow:auto">
            <table id="ds-tbl" class="sticky-tbl">
              <thead><tr><th>Ticker</th><th title="Green marks point up, red marks point down, yellow dots are things to watch. A filled mark passed at least part of a test. Click them to read why.">Signs</th><th>Sec</th><th>21d</th><th class="num">Spot</th><th class="num">1d%</th><th class="num">5d%</th><th class="num">12-1m%</th><th class="num">vs 200d</th><th class="num">52w Pos / Hi</th><th class="num">RSI(2)</th><th class="num">RV20%</th><th class="num">Vol ($/d)</th><th>Tags / Flags</th><th>Action</th></tr></thead>
              <tbody><tr><td colspan="15" class="muted">Reading the market…</td></tr></tbody>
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
          <option value="PLAN_WORKED">1. Plan worked</option>
          <option value="BAD_FILL">2. Bad fill</option>
          <option value="THESIS_WRONG">3. Wrong idea</option>
          <option value="REGIME_SHIFT">4. Market changed</option>
          <option value="BROKE_RULES">5. Broke my rules</option>
          <option value="TIME_EXIT">6. Time ran out</option>
        </select>
      </label>
    </div>
    <div class="form-row"><input id="cm-note" class="inp" style="width:100%" placeholder="Short note (optional)"/></div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmClosePick()">Close pick</button>
    </div>
  </div>
</div>

<!-- Close Paper Option Modal -->
<div id="close-opt-modal" class="modal-bg">
  <div class="modal-box">
    <h3 style="margin-top:0;color:var(--primary)">Close Paper Option Position</h3>
    <div id="co-label" style="margin-bottom:8px"></div>
    <div class="form-row"><label>Exit Price ($) <input id="co-px" class="inp" style="width:110px" placeholder="per share"/></label></div>
    <div class="form-row">
      <label>Post-Mortem Tag
        <select id="co-tag" class="inp">
          <option value="PLAN_WORKED">1. Plan worked (half profit or 21 days)</option>
          <option value="BAD_FILL">2. Bad fill</option>
          <option value="THESIS_WRONG">3. Wrong idea</option>
          <option value="REGIME_SHIFT">4. Market changed</option>
          <option value="BROKE_RULES">5. Broke my rules</option>
          <option value="TIME_EXIT">6. Time ran out</option>
        </select>
      </label>
    </div>
    <div class="form-row" style="justify-content:flex-end">
      <button class="btn" onclick="hideCloseOptModal()">Cancel</button>
      <button class="btn good-btn" onclick="confirmCloseOption()">Close option</button>
    </div>
  </div>
</div>

<!-- Unified Trade Staging Drawer & Real Fill Logger Modal -->
<div id="ticket-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span id="tm-title">Trade Staging Ticket &amp; Limit Ladder</span>
      <button class="btn" onclick="hideTicketModal()">Close</button>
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
          <button class="btn good-btn" onclick="quickLogFill(true)">It filled</button>
          <button class="btn" onclick="quickLogFill(false)">It did not fill</button>
          <button class="btn" id="tm-log-paper-btn" onclick="logStagedWithThesis()">Save as a paper trade</button>
        </span>
        <button class="btn" onclick="copyStagedTicket()">Copy the order</button>
      </div>
    </div>
    <hr style="border:0;border-top:1px solid var(--border);margin:10px 0"/>
    <h4 style="margin:0 0 6px;color:var(--primary)">Log what your broker did <span class="sub-note">teaches the desk what fills really cost</span></h4>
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
        <button class="btn good-btn" onclick="submitRealFill()">Save fill</button>
      </span>
    </div>
  </div>
</div>

<!-- O1 sprint: fills waiting for a post-fill markout -->
<div id="markout-modal" class="modal-bg">
  <div class="modal-box wide">
    <h3 style="margin-top:0;color:var(--primary);display:flex;justify-content:space-between;align-items:center">
      <span>Post-Fill Markouts (combo mid 15+ minutes after each fill)</span>
      <button class="btn" onclick="hideMarkoutModal()">Close</button>
    </h3>
    <p class="muted" style="font-size:12px;margin:0 0 8px">A live mid is used only when every saved leg has a two-sided quote; otherwise type the mid you see. Nothing is filled in. Values stay hidden until the O1 read at 20 fills.</p>
    <div id="markout-list"></div>
  </div>
</div>

<!-- Unified Command Palette Modal -->
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Command palette">
  <input id="cmd-dlg-in" class="cmd-input" type="search" placeholder="A ticker, a coin or a screen: NVDA, chain QQQ, sectors, BTC…" aria-label="Go to" autocomplete="off"/>
  <div id="cmd-dlg-list" class="cmd-list"></div>
</dialog>

<script>
"""

SHELL_TAIL = """</script>
</body>
</html>
"""
