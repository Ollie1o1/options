"""The `/guide` Operator Guide page: one self-contained document with zero external assets.

Three tabbed guides accessible as the 4th option in the top switcher bar:
  1. Decide Guide          — `/decide` Unified Decision Hub (Finder, Pre-Buy Gate, Scorecard & Proof Sprint)
  2. Stocks & Options      — `/desk` TFSA & Taxable Equities/Options desk (Lenses, CRA Fencing, O1, Greeks)
  3. Crypto & Leverage     — `/crypto` Hyperliquid & Deribit desk (Decision Board, Trade Lab, L2 Walls & n-counts)
"""
from __future__ import annotations

from src.web_chrome import SHARED_CSS, UI_KIT_JS, theme_js
from src.web_nav import with_nav

GUIDE_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Platform Guide — Decide, Stocks &amp; Crypto</title>
<style>
/*SHARED_CSS*/
h3 { color:var(--amber); }
ul, ol { margin:6px 0 10px; padding-left:20px; }
li { margin-bottom:5px; }
table { font-family:var(--font-ui); font-size:13px; }
table th { font-family:var(--font-ui); }
table code { font-family:var(--font-mono); }
td { vertical-align:top; }
.callout { padding:11px 14px; background:var(--panel); border:1px solid var(--line); border-left:3px solid var(--amber); border-radius:6px; margin:10px 0; }
.callout.good { border-left-color:var(--good); background:color-mix(in srgb,var(--good-bg) 55%,var(--panel)); }
.callout.bad { border-left-color:var(--bad); background:color-mix(in srgb,var(--bad-bg) 55%,var(--panel)); }
</style>
</head>
<body>
<header class="app-header">
  <div class="header-inner">
    <div class="bar">
      <span class="brand"><span class="brand-mark">◆</span>Platform Guide</span>
      <!--NAV_SECTIONS-->
      <span class="muted" style="font-size:12px"><span class="hide-phone">Keys: <kbd>1</kbd> to <kbd>5</kbd> sections · <kbd>t</kbd> theme</span></span>
      <span class="right">
        <button class="btn" id="b-cmd" title="Quick jump palette (Ctrl+K or /)">⌘K Jump</button>
        <button class="btn" id="b-density" title="Toggle Comfortable / Compact density">☰ Cozy</button>
        <button class="btn" id="b-theme" title="Cycle theme: Dark / Slate / Paper (press t)">◐ Dark</button>
      </span>
    </div>
    <nav class="tabs" role="tablist" id="tabs">
      <button role="tab" data-tab="decide">Now, Ideas &amp; Evaluate</button>
      <button role="tab" data-tab="stocks">Stocks &amp; options</button>
      <button role="tab" data-tab="crypto">Crypto</button>
    </nav>
  </div>
</header>
<main>

<!-- ── TAB 1: DECIDE GUIDE ────────────────────────────────────────────── -->
<section id="tab-decide" class="tab" role="tabpanel">
  <div class="grid">
    <div class="c12 box">
      <h2>Where things are</h2>
      <p>Every page has the same five sections at the top. Keys <kbd>1</kbd> to <kbd>5</kbd> open them.</p>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Section</th><th>Use it for</th></tr></thead>
        <tbody>
          <tr><td><a href="/now"><b>Now</b></a></td><td>What needs you, today's answer for stocks and for crypto, and what changed since your last visit. Start here.</td></tr>
          <tr><td><a href="/decide#tab=finder"><b>Ideas</b></a></td><td>Find something to look at. <a href="/desk#tab=costs">Cheapest options</a> ranks contracts by the move that covers their cost over 1 to 3 days. It ranks cost, never direction.</td></tr>
          <tr><td><a href="/decide#tab=evaluate"><b>Evaluate</b></a></td><td>Check one idea before buying it. For a coin, the <a href="/crypto#tab=coin">Coin page</a> has its chart, levels, odds and trade card in one place.</td></tr>
          <tr><td><a href="/now#tab=positions"><b>Book</b></a></td><td>Every open trade in one list with its risk, and the journal of past decisions.</td></tr>
          <tr><td><a href="/desk#tab=lab"><b>Research</b></a></td><td>Running studies, their read dates, and practice on past charts.</td></tr>
        </tbody>
      </table></div>
    </div>

    <div class="c12 box">
      <h2>How to use Decide (<a href="/decide">/decide</a>)</h2>
      <p><b>Decide</b> is your daily cross-asset cockpit combining Stocks, Options, and Crypto into one disciplined loop: <b>Find → Evaluate → Execute → Manage → Grade</b>. It never fabricates "buy scores" or boosts probabilities—every number is either a real quote, a historical measurement, or explicitly labeled as a fallback model.</p>
      <div class="callout good"><b>5-Minute Daily Routine:</b> (1) Read <b>Needs you</b> on the <a href="/now">Now</a> page → (2) Handle anything marked there, such as a trade past its stop → (3) Pick an idea from <b>Find for me</b> or type your own in <b>Check an idea</b> → (4) Respect all 4 Pre-Buy Gate checks → (5) Copy the Broker Order Ticket &amp; log the trade before entering.</div>
    </div>

    <div class="c6 box">
      <h2>Top Bars: Freshness &amp; Action Required</h2>
      <h3>Unified Freshness Bar</h3>
      <ul>
        <li><span class="good">● Green (ok)</span> — Local data is current.</li>
        <li><span class="warn">● Amber (stale)</span> — Data is older than the freshness threshold; click <b>Update prices</b>, <b>Update options data</b> or <b>Refresh Crypto</b>.</li>
        <li><span class="bad">● Red (empty)</span> — Snapshot hasn't been scanned yet (e.g., Crypto before first scan).</li>
      </ul>
      <h3>Urgent Action Banner</h3>
      <p class="muted">Appears automatically above the tabs whenever an open journal trade needs attention:</p>
      <ul>
        <li><span class="badge b-red">STOP HIT</span> Live mark breached your pre-committed stop.</li>
        <li><span class="badge b-red">EARNINGS &lt; 5D</span> Stock reports earnings within 5 days (binary gap &amp; IV crush risk).</li>
        <li><span class="badge b-amber">NEAR STOP (&lt;=1.5%)</span> Price is within 1.5% of invalidation.</li>
        <li><span class="badge b-amber">TIME EXIT DUE</span> Reached or passed your pre-committed exit date.</li>
        <li><span class="badge b-amber">MACRO HEDGED_ONLY</span> Crypto macro throttle flipped defensive while a perp is open.</li>
        <li><span class="badge b-green">TARGET HIT (+2R)</span> Profit target or +2R trail check reached.</li>
      </ul>
    </div>

    <div class="c6 box">
      <h2>Find for me (3 evidence tiers)</h2>
      <p>Filter by <b>All assets</b>, <b>Stocks &amp; Options</b>, or <b>Crypto</b>. Every card is placed into one of three strict buckets:</p>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Tier</th><th>What it means</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-green">Tier 1 — Tested</span></td><td>Only sources whose registered test is <b>VALIDATED</b> or <b>LEAD</b> in <code>configs/research_ledger.json</code>, read by the code each time (core sleeve, SPY O1 bull put, BTC/ETH long trend leads), on fresh data. The crypto lean is the tested rule itself: 100 complete daily bars and a 2&times;ATR stop. A source whose test failed (spot-perp carry) drops to Tier 2 with its <b>CLOSED</b> label; stale data moves a pick to Tier 3 as <b>REFRESH DATA</b>.</td></tr>
          <tr><td><span class="badge b-amber">Tier 2 — Unproven</span></td><td>Multiple live lenses or pillars agree with zero AVOID flags, or a source whose registered test failed. <b>No measured edge</b>: the Pre-Buy Gate marks these <b>PAPER ONLY</b>.</td></tr>
          <tr><td><span class="badge b-blue">Tier 3 — On Deck</span></td><td>One trigger away (e.g., near 100d SMA flip, timing window, or liquidity threshold). Wait instead of forcing entry.</td></tr>
        </tbody>
      </table></div>
      <p class="muted" style="margin-top:8px">Click <b>Evaluate →</b> on any card to pre-fill <b>Check an idea</b> with that setup's direction, horizon, stop and source.</p>
      <p class="muted">Every pick shown is recorded to <code>data/pick_log.db</code>, and the stock picks are also recorded each weekday evening the computer is on, for a locked forward read (<code>docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md</code>; counts only until 2027-06-01). What each pick does and does not prove: <code>docs/PICK_TRUST.md</code>.</p>
    </div>

    <div class="c12 box">
      <h2>Both sides: what points up, what points down, what is easy to miss</h2>
      <p>The same panel is on the Ticker card, the Coin page and Check an idea. A one-line version sits at the top of the card and the coin page.</p>
      <ul>
        <li><b>Points up and points down</b> list each sign in words, with how it can mislead you. The number of signs is a count, not a chance. Three signs taken from the same price history are one piece of information, and the panel says so.</li>
        <li><b>The small label</b> says whether the sign was tested here. &ldquo;Passed part of its test&rdquo; is the best most of them get. &ldquo;Not tested here&rdquo; means nobody checked, not that it works. It is read from the <a href="/desk#tab=lab">research list</a> each time.</li>
        <li><b>Easy to miss</b> holds what can hurt in either direction: earnings dates, a normal day's move, option prices, the cost of holding, what you already own. A dashed line marks something that could not be checked.</li>
        <li><b>What you could do</b> compares waiting, shares, options, funds and futures. Greyed-out choices are not open to your account. &ldquo;Check it&rdquo; opens the idea with costs and size filled in.</li>
        <li><b>Every indicator in plain words</b> opens a table with each reading, what it means, which way it points and how it can fool you.</li>
        <li><b>Signs in the Discover table</b>: green marks point up, red marks point down, yellow dots are warnings. A filled mark passed at least part of a test. Click them to read why.</li>
      </ul>
    </div>

    <div class="c12 box">
      <h2>Check an idea: what every part means</h2>
      <p>The top card is the answer: the verdict and its reason, what the trade costs, and how far the price must move to pay for it, next to how far it usually moves in that time. The parts below are folded; open one to see the working.</p>
      <p><b>Log on paper</b> saves the plan in one click. A paper trade in shares, ETFs or a coin <b>closes itself</b> at its stop or on its exit date. Paper options stay open until you close them, because no later price is stored for them. Real trades and trades logged before 2026-12-24 are never closed for you.</p>
      <p class="muted">The risk box starts at your profile's risk per trade, up to 4% of the account, because the checks stop anything larger.</p>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Component</th><th>How to read the numbers</th></tr></thead>
        <tbody>
          <tr><td><b>Pre-Buy Gate (4 survival checks + Tested Edge)</b></td><td>Verdicts: <span class="badge b-green">PROCEED</span> (a tested edge on a real-money desk and no red survival check), <span class="badge b-amber">PAPER ONLY</span> (no registered test backs this exact symbol, side and vehicle, or the desk is paper only — the ticket is marked PAPER), <span class="badge b-amber">WAIT</span> / <span class="badge b-amber">RESIZE OR SWITCH</span> (timing/size), <span class="badge b-red">PASS</span> (hard blocker: TFSA-banned, liq trap, earnings, heat breach, or extreme spread).</td></tr>
          <tr><td><b>Tested Edge check</b></td><td>Green only when the idea is a VALIDATED or LEAD rule exactly as tested (asset, symbol, side and vehicle) and its desk may hold real money. Your own ideas, Tier 2 picks, a BTC short, or SPY shares under the O1 bull-put lead are not the tested rule. The count of green checks covers the four survival checks only.</td></tr>
          <tr><td><b>Check 1–4 Details</b></td><td><b>1. Thesis &amp; Catalysts:</b> earnings &amp; avoid flags. <b>2. Execution:</b> live/archived spread bps, options time window, or crypto L2 wall hazards. <b>3. Structure:</b> historical intraday stop-wick rate &amp; TFSA rules. <b>4. Portfolio Heat &amp; Tilt:</b> SPY/BTC -10% shock, total open heat vs cap, and Tilt Cooldown breaker.</td></tr>
          <tr><td><b>3-Step Walk-Away Ladder</b></td><td>Uses <code>calibrated k</code> (max fraction of the half-spread to concede). <b>Step 1:</b> passive mid / Maker ALO. <b>Step 2:</b> small concession if unfilled. <b>Hard Abort:</b> cancel and walk away—never chase market orders.</td></tr>
          <tr><td><b>Broker Order Ticket</b></td><td>Pre-formatted order spec (strike/expiry or perp notional/leverage, ladder prices, stop, exit date) for Wealthsimple, IBKR, or Hyperliquid. Click <b>Copy ticket</b> to paste into your broker, or <b>Stage on Crypto Paper Book</b> for 1-click paper staging.</td></tr>
          <tr><td><b>5×3 Payoff Matrix &amp; Quote Badges</b></td><td>Click vehicle cards (Shares/Perp, ~90 DTE Option, Debit Vertical) to compare dollar P&amp;L across -2σ, -1σ, Flat chop, +1σ, and +2σ over 3 checkpoints. Badges: <span class="badge b-green">LIVE CBOE</span> / <span class="badge b-blue">ARCHIVED CHAIN</span> = real market bid/ask &amp; OI; <span class="badge b-amber">THEORETICAL BS</span> = model fallback.</td></tr>
          <tr><td><b>Historical Analogues</b></td><td>Finds the closest past volatility/trend regimes and measures <b>real intraday stop-wick rate</b> using daily <code>high</code>/<code>low</code> bars (not just closes). High wick rate (&ge;45%) warns your stop is too tight for normal noise.</td></tr>
          <tr><td><b>Tilt / Cooldown Breaker</b></td><td>Triggers automatically if your last 2 closed trades scored <b>&lt; 60% Process Score</b> or rolling 7-day drawdown hits <b>&le; -3.0R</b>. Paper practice stays open; pause real-money scaling until discipline stabilizes.</td></tr>
        </tbody>
      </table></div>
    </div>

    <div class="c12 box">
      <h2>Journal &amp; score</h2>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Metric</th><th>What it measures</th></tr></thead>
        <tbody>
          <tr><td><b>30-Trade Proof Sprint</b></td><td>Your objective gate before scaling real discretionary size: <b>30 closed trades</b>, <b>&ge; 80% average Process Score</b>, and <b>positive net realized R</b> after real spreads/funding. Shows your best Source &amp; Vehicle buckets.</td></tr>
          <tr><td><b>Live Mark / Unrealized $ / Live R</b></td><td>Auto-marked against latest equity/crypto prices. <b>Live R</b> = unrealized P&amp;L divided by your pre-accepted max risk (e.g., <code>+2.0R</code> means you are up 2× your initial risk).</td></tr>
          <tr><td><b>Close at Mark</b></td><td>1-click pre-fills exit price and P&amp;L from the live mark—leaving only the 4 discipline checkboxes (limit order, honored stop, honored clock, no FOMO) and your 1-line lesson.</td></tr>
          <tr><td><b>Process Score (0–100%)</b></td><td>Measures <i>how well you traded</i> independently of whether you won or lost: Gate discipline (+40), Limit order (+20), Honored stop (+20), Honored exit clock (+20), FOMO chase (-25). A <b>Disciplined Loss</b> (&ge;75% process) is a good trade!</td></tr>
          <tr><td><b>Brier Score</b></td><td>Scores your optional pre-trade win-probability estimates against reality (0.000 = perfect, <b>0.250 = coin flip</b>; lower than Market Brier means your probability instincts add edge).</td></tr>
        </tbody>
      </table></div>
    </div>
  </div>
</section>

<!-- ── TAB 2: STOCKS & OPTIONS GUIDE ──────────────────────────────────── -->
<section id="tab-stocks" class="tab" role="tabpanel">
  <div class="grid">
    <div class="c12 box">
      <h2>How to use the stocks &amp; options desk (<a href="/desk">/desk</a>)</h2>
      <p>The <b>Stocks &amp; Options Desk</b> is built around Canadian account rules (Wealthsimple USD TFSA vs. Taxable / IBKR), empirically tested option execution windows, and a strict research ledger so closed ideas never sneak back in as "signals."</p>
    </div>

    <div class="c6 box">
      <h2>Top Status Pills Explained</h2>
      <ul>
        <li><b>SPY / VIX:</b> Broad equity benchmark level and 30-day implied volatility gauge.</li>
        <li><b>Regime:</b> Current volatility/trend regime used to scale core allocation and context.</li>
        <li><b>CLK (H4 Execution Window, ET):</b> Validated intraday spread study:
          <ul>
            <li><span class="bad">09:45 ET (Open)</span> — Option bid/ask spreads are widest; avoid crossing early.</li>
            <li><span class="good">12:00 ET &amp; 15:45 ET</span> — Tightest, most liquid windows for limit fills.</li>
          </ul>
        </li>
        <li><b>HEAT:</b> Sum of max dollar risk across all open positions vs. your <code>max_portfolio_heat_pct</code> cap.</li>
      </ul>
    </div>

    <div class="c6 box">
      <h2>CRA TFSA Rules &amp; Broker Fees</h2>
      <ul>
        <li><b>Allowed in TFSA:</b> Long shares/ETFs, long calls, long puts, covered calls.</li>
        <li><span class="badge b-red">TAXABLE ONLY</span> <b>Blocked in TFSA:</b> Multi-leg option spreads (Bull Put, Debit Vertical, Calendar) and shorting shares. The platform automatically fences these when <code>Account = TFSA</code>.</li>
        <li><b>Broker Commission Profile:</b> Read from <code>data/tfsa_profile.json</code>:
          <ul>
            <li><b>Wealthsimple USD:</b> <code>$0.00/contract</code> on US equity/ETF options.</li>
            <li><b>IBKR Canada:</b> per-contract fee (<code>$0.65/contract</code> default).</li>
          </ul>
        </li>
      </ul>
    </div>

    <div class="c12 box">
      <h2>Research Ledger Labels — What Every Badge Actually Means</h2>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Status</th><th>Meaning</th><th>Active Examples</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-green">VALIDATED</span></td><td>Passed its pre-registered out-of-sample decision rule.</td><td><b>VM_OUTLOOK_TOP3</b> (volatility-managed sector rotation core sleeve) &amp; <b>H4 Intraday Execution Windows</b>.</td></tr>
          <tr><td><span class="badge b-amber">LEAD</span></td><td>Passed part of its rule; kept for disciplined forward tracking.</td><td><b>O1: SPY 60–120 DTE 5%-wide Bull Put</b> (taxable only; passed at limit fills <code>k &le; 0.35</code>, failed by 27 bps if crossed) &amp; <b>Uptrend Share Pullbacks</b>.</td></tr>
          <tr><td><span class="badge b-blue">LOCKED</span></td><td>Forward study actively collecting data—returns are sealed until the read date (counts only).</td><td>O1 real fill-k tracker, Discover lens forward, sector-relative forward, selector liquidity baseline.</td></tr>
          <tr><td><span class="badge b-muted">NULL / INCONCLUSIVE</span></td><td>No statistical separation from benchmark or underpowered.</td><td>90 DTE vs 30 DTE call per dollar, outlook composite, generic bull-put selector vs liquidity baseline.</td></tr>
          <tr><td><span class="badge b-red">CLOSED</span></td><td>Failed its registered rule—do not trade as a proven edge.</td><td><b>Bear Calls</b>, 0DTE/weekly short premium, earnings volatility trades, non-SPY O1 arms (QQQ/IWM/TLT), non-earnings breakouts.</td></tr>
        </tbody>
      </table></div>
    </div>

    <div class="c12 box">
      <h2>Key Option &amp; Equity Numbers Explained</h2>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Term</th><th>Plain-English Meaning</th></tr></thead>
        <tbody>
          <tr><td><b>DTE (Days to Expiry)</b></td><td>Calendar days until option expiration. ~90 DTE options suffer much less short-term theta decay in bad weeks than 30 DTE options.</td></tr>
          <tr><td><b>Bid / Ask &amp; Spread bps</b></td><td><code>(ask - bid) / mid × 10,000</code>. For stock options: <b>&le;200 bps</b> is tight (green), <b>200–600 bps</b> requires patient limits (amber), <b>&gt;600 bps</b> is too wide (red).</td></tr>
          <tr><td><b>Open Interest (OI)</b></td><td>Total active contracts open at that strike. Higher OI generally means deeper market-maker liquidity and cleaner exits.</td></tr>
          <tr><td><b>IV vs. RV20</b></td><td><b>IV</b> (Implied Volatility) is what options are pricing in; <b>RV20</b> is actual 20-day realized volatility. Buying high IV vs low RV makes options expensive; selling into flat chop benefits from theta.</td></tr>
          <tr><td><b>Delta (&Delta;) / Theta (&Theta;)</b></td><td><b>Delta</b> is approximate dollar move per $1 stock move (0.50 = ATM). <b>Theta</b> is daily time-decay drag paid by option buyers (or earned by sellers).</td></tr>
          <tr><td><b>SPY-Beta -10% Shock</b></td><td>Estimates your combined dollar and % account drawdown across existing holdings + open journal trades + the proposed trade if SPY drops -10% in one move.</td></tr>
        </tbody>
      </table></div>
    </div>
  </div>
</section>

<!-- ── TAB 3: CRYPTO & LEVERAGE GUIDE ─────────────────────────────────── -->
<section id="tab-crypto" class="tab" role="tabpanel">
  <div class="grid">
    <div class="c12 box">
      <h2>How to use the crypto desk: Hyperliquid and Deribit (<a href="/crypto">/crypto</a>)</h2>
      <p>The <b>Crypto Desk</b> is a read-only research &amp; paper-execution cockpit for Hyperliquid perpetuals and Deribit options. It cannot place live orders or accept private keys—it exists to stop you from stepping into liquidation traps, funding drains, thin books, or spoofed walls.</p>
      <p class="muted"><b>Access:</b> Hyperliquid's terms are reported to exclude residents of Ontario and the United States. Check its current terms before using any real account; this desk stays paper only.</p>
    </div>

    <div class="c6 box">
      <h2>Crypto today: the desk and decision board</h2>
      <ul>
        <li><b>Risk Meters:</b> Track Open Risk vs. Heat Budget, Gross Leverage vs. cap, and Today's P&amp;L vs. Daily Loss Limit.</li>
        <li><b>Macro Throttle:</b>
          <ul>
            <li><span class="badge b-green">DEPLOY (1.0x)</span> Normal sizing allowed.</li>
            <li><span class="badge b-amber">HALF_SIZE (0.5x)</span> Elevated volatility or contested macro event ahead.</li>
            <li><span class="badge b-red">HEDGED_ONLY</span> Defensive posture—avoid adding unhedged directional leverage.</li>
          </ul>
        </li>
        <li><b>Decision Board Verdicts:</b> Every scanned candidate gets one clear verdict: <span class="badge b-green">ACTIONABLE</span> (passes evidence + liquidity + BTC regime), <span class="badge b-amber">WATCH</span> (unproven tier or warning flag), or <span class="badge b-muted">PASS</span> (hard fail—collapsed under "passed on, with the reasons").</li>
        <li><b>Majors (BTC / ETH / SOL):</b> 1-click jump to <b>Trade Lab</b> or <b>Coin Call</b> (BTC &amp; ETH pre-2020 trend leads; shorts are unsupported and kept small).</li>
      </ul>
    </div>

    <div class="c6 box">
      <h2>Trade lab: 3 models and the long/short mirror</h2>
      <ul>
        <li><b>Directional Evidence Compass:</b> Summarizes funding, trend, vol, and L2 book context side-by-side—never merged into a fake composite score.</li>
        <li><b>Long vs. Short Mirror:</b> Compares both sides at the <i>exact same</i> dollar risk, stop %, and hold time so you can see immediately which side pays vs. earns funding.</li>
        <li><b>3 Transparent Probability Models:</b>
          <ol>
            <li><b>Empirical history:</b> Actual past OHLC windows (all history + similar-vol band).</li>
            <li><b>Fat-tail Student-t MC:</b> Zero-drift baseline vs. your custom tilted view.</li>
            <li><b>Deribit SVI Options (Market Q):</b> Risk-neutral probabilities implied by live options markets.</li>
          </ol>
        </li>
        <li><b>Zero-EV Drift Needed:</b> The minimum favorable price move you need just to break even after fees, slippage, and funding over your hold time.</li>
      </ul>
    </div>

    <div class="c12 box">
      <h2>L2 Order Book Depth, Order-Count (n) Spoof Detection &amp; Wall Hazards</h2>
      <div class="callout"><b>Strict Honesty Rule:</b> Order-book depth and order counts (<code>n</code>) diagnose <b>execution quality, sweep/stall risk, and spoof risk only</b>. Book imbalance <b>NEVER</b> inflates Monte Carlo, Empirical, or Deribit win probabilities.</div>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Visual / Label</th><th>What it means &amp; how to act</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-green">Structural Shelf (n &ge; 10)</span></td><td>Large resting USD level backed by <b>10 or more distinct orders</b> (green/amber bars on the rail). Organic multi-participant liquidity—safer reference for Maker ALO entries.</td></tr>
          <tr><td><span class="badge b-amber">Mixed Cluster (4 &le; n &le; 9)</span></td><td>Moderate participant count; treat as softer support/resistance.</td></tr>
          <tr><td><span class="badge b-red">Concentrated / Spoofable (n &le; 3)</span></td><td>Large wall made of <b>1–3 whale orders</b> (dashed crimson bars on the rail). Can be pulled in milliseconds—<b>do not lean your stop blindly on it.</b></td></tr>
          <tr><td><b>Persistence (e.g. 4/5)</b></td><td>Tracks whether a resting wall stayed at that price across recent archived <code>l2_depth_snapshots</code> (<code>persistent</code>) vs. just flashed onto the book (<code>new_or_flashing</code>).</td></tr>
          <tr><td><span class="badge b-red">STOP SWEEP RISK</span></td><td>Your stop sits just in front of a major structural shelf—liquidity hunters frequently sweep stops right before bouncing off the shelf.</td></tr>
          <tr><td><span class="badge b-amber">TARGET WALL STALL</span></td><td>Your profit target sits behind a major opposing wall; consider taking profit slightly <i>ahead</i> of the wall.</td></tr>
          <tr><td><span class="badge b-red">STOP AIR POCKET</span></td><td>Very thin resting liquidity around your stop price—elevated stop-market slippage risk if triggered.</td></tr>
          <tr><td><b>Maker ALO Suggestion</b></td><td>Exact passive post-only limit price anchored just ahead of the nearest structural shelf (or top-of-book if none within 2.5%), saving taker fees.</td></tr>
        </tbody>
      </table></div>
    </div>

    <div class="c12 box">
      <h2>Risk Tools, Liquidation &amp; Ring-Fenced Paper Books</h2>
      <div class="scroll"><table class="no-sort">
        <thead><tr><th>Feature</th><th>Plain-English Meaning</th></tr></thead>
        <tbody>
          <tr><td><b>LIQ TRAP &amp; Max Safe Leverage</b></td><td>A <b>LIQ TRAP</b> means your liquidation price is closer than your stop (or too close to survive slippage). Always keep leverage below <b>Max Safe Leverage</b>.</td></tr>
          <tr><td><b>Stop × Hold-Time Heatmap</b></td><td>Shows the probability of surviving normal price noise without getting wicked out across different stops and hold horizons. <b>Click any cell</b> to apply its stop and hold time instantly.</td></tr>
          <tr><td><b>Kelly Compound Growth</b></td><td>Shows mathematically optimal risk % per trade under the model. Warns in red if your current risk % is overbetting Kelly (increases 20% drawdown risk).</td></tr>
          <tr><td><b>BTC Correlated Shock Table</b></td><td>Simulates -10% / -20% / +15% BTC moves using each coin's 30-day BTC beta across your open book + proposed trade, flagging which positions stop out or liquidate.</td></tr>
          <tr><td><b>Paper Book vs. Shadow Books</b></td><td>Your <b>Desk Paper Book</b> (Paper &amp; wallet, exportable to tax CSV) is completely ring-fenced from the locked forward shadow/call research books in the Crypto lab, which show counts only until their read dates.</td></tr>
        </tbody>
      </table></div>
    </div>
  </div>
</section>

</main>
<dialog id="cmd-dlg" class="cmd-dlg" aria-label="Quick jump palette"></dialog>
<script>
'use strict';
const $ = id => document.getElementById(id);
const esc = s => String(s ?? '').replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const TABS = ['decide', 'stocks', 'crypto'];
function show(tab) {
  const t = TABS.includes(tab) ? tab : 'decide';
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('on', el.id === 'tab-' + t));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === t));
  try { localStorage.setItem('platform-guide-tab', t); } catch {}
  if (location.hash !== '#' + t) { try { history.replaceState(null, '', '#' + t); } catch {} }
}
const GUIDE_CMDS = [
  {q:'guide decide', desc:'1 Decide Guide (Finder, Gate, Scorecard)'},
  {q:'guide stocks', desc:'2 Stocks & Options Guide (TFSA, O1, Greeks)'},
  {q:'guide crypto', desc:'3 Crypto & Leverage Guide (L2 Book, Trade Lab)'},
  {q:'decide', desc:'Open Find for me (/decide)'},
  {q:'desk', desc:'Open Stocks today (/desk)'},
  {q:'crypto', desc:'Open Crypto today (/crypto)'},
  {q:'theme', desc:'Cycle Dark / Slate / Paper theme'},
  {q:'density', desc:'Toggle Comfortable / Compact density'},
];
function paintGuideCmd(raw) {
  const box = $('cmd-list'); if (!box) return;
  const ql = String(raw || '').trim().toLowerCase();
  const hits = GUIDE_CMDS.filter(c => !ql || c.q.includes(ql) || c.desc.toLowerCase().includes(ql));
  navMatches(ql).forEach(n => hits.push({q:n.name, desc:n.hint}));
  box.innerHTML = hits.map(r => `<button type="button" class="cmd-item" data-cmdrun="${esc(r.q)}"><b class="mono">${esc(r.q)}</b><span class="muted" style="font-size:12px">${esc(r.desc)}</span></button>`).join('');
}
function openGuideCmd() {
  const d = $('cmd-dlg'); if (!d) return;
  d.innerHTML = `<input id="cmd-input" class="cmd-input" placeholder="Jump: guide stocks, decide, desk, crypto, theme, density…" autocomplete="off"/><div id="cmd-list" class="cmd-list"></div>`;
  paintGuideCmd('');
  if (!d.open) d.showModal();
  const inp = $('cmd-input');
  if (inp) {
    inp.focus();
    inp.oninput = () => paintGuideCmd(inp.value);
    inp.onkeydown = ev => { if (ev.key === 'Enter') { ev.preventDefault(); d.close(); runGuideCmd(inp.value); } };
  }
}
function runGuideCmd(raw) {
  const low = String(raw || '').trim().toLowerCase();
  if (!low || navOpen(low)) return;
  if (low === 'decide') { location.href = '/decide'; return; }
  if (low === 'desk') { location.href = '/desk'; return; }
  if (low === 'crypto') { location.href = '/crypto'; return; }
  if (low === 'theme') { theme(); return; }
  if (low === 'density') { toggleDensity(); return; }
  if (low.includes('stock') || low.includes('tfsa')) { show('stocks'); return; }
  if (low.includes('crypto')) { show('crypto'); return; }
  show('decide');
}
document.addEventListener('click', e => {
  const t = e.target.closest('button');
  if (t && t.dataset && t.dataset.tab) show(t.dataset.tab);
  else if (t && t.id === 'b-cmd') openGuideCmd();
  else if (t && t.dataset && t.dataset.cmdrun) { $('cmd-dlg').close(); runGuideCmd(t.dataset.cmdrun); }
});
document.addEventListener('keydown', e => {
  if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); openGuideCmd(); return; }
  if ($('cmd-dlg') && $('cmd-dlg').open) return;
  if (e.ctrlKey || e.metaKey || e.altKey || ['INPUT','SELECT','TEXTAREA'].includes(document.activeElement.tagName)) return;
  if (e.key === '/') { e.preventDefault(); openGuideCmd(); return; }
  if (navKey(e)) return;
  if (e.key === 'd') location.href = '/decide';
  else if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 't') theme();
});
/*THEME_JS*/
/*UI_KIT_JS*/
$('b-theme').onclick = theme;
$('b-density').onclick = toggleDensity;
if ($('cmd-dlg')) $('cmd-dlg').addEventListener('click', e => { if (e.target === $('cmd-dlg')) $('cmd-dlg').close(); });
const hashTab = (location.hash || '').replace(/^#/, '').toLowerCase();
let first = TABS.includes(hashTab) ? hashTab : '';
if (!first) { try { first = localStorage.getItem('platform-guide-tab') || 'decide'; } catch { first = 'decide'; } }
show(first);
</script>
</body>
</html>
""".replace("/*SHARED_CSS*/", SHARED_CSS).replace("/*THEME_JS*/", theme_js("decision-hub-theme")).replace("/*UI_KIT_JS*/", UI_KIT_JS)
GUIDE_HTML = with_nav(GUIDE_HTML, "guide")

__all__ = ["GUIDE_HTML"]
