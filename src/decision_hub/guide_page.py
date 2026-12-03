"""The `/guide` Operator Guide page: one self-contained document with zero external assets.

Three tabbed guides accessible as the 4th option in the top switcher bar:
  1. Decide Guide          — `/decide` Unified Decision Hub (Finder, Pre-Buy Gate, Scorecard & Proof Sprint)
  2. Stocks & Options      — `/desk` TFSA & Taxable Equities/Options desk (Lenses, CRA Fencing, O1, Greeks)
  3. Crypto & Leverage     — `/crypto` Hyperliquid & Deribit desk (Decision Board, Trade Lab, L2 Walls & n-counts)
"""
from __future__ import annotations

GUIDE_HTML = r"""<!doctype html>
<html lang="en" data-theme="dark">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>Platform Guide — Decide, Stocks &amp; Crypto</title>
<style>
:root, [data-theme="dark"] {
  --bg:#110f0d; --surface:#1a1613; --panel:#241e19; --line:#3f342b; --ink:#e8dfd3; --strong:#fff7ec; --muted:#a69788;
  --amber:#ffb03b; --on-amber:#1a140d; --good:#6ccf98; --warn:#e6b655; --bad:#ff5a5f; --bad-fill:#6e1d22;
  --blue:#58a6ff;
}
[data-theme="paper"] {
  --bg:#fbf8f3; --surface:#f3ece1; --panel:#e8decb; --line:#c9baa4; --ink:#2e241b; --strong:#140e09; --muted:#6f5d4c;
  --amber:#8f5a00; --on-amber:#fff9f0; --good:#1b6e42; --warn:#8a5e00; --bad:#b01e26; --bad-fill:#f0c2c0;
  --blue:#1e66b8;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink); font:13px/1.55 "Cascadia Mono","SF Mono",Consolas,Menlo,monospace; font-variant-numeric:tabular-nums; }
button { font:inherit; color:inherit; }
a { color:var(--amber); }
:focus-visible { outline:2px solid var(--amber); outline-offset:2px; }
header { position:sticky; top:0; z-index:20; background:var(--panel); border-bottom:2px solid var(--line); }
.bar { display:flex; flex-wrap:wrap; align-items:center; gap:8px 16px; padding:9px 18px; }
.brand { font-weight:700; color:var(--strong); font-size:15px; }
.switch { display:inline-flex; border:1px solid var(--line); border-radius:3px; overflow:hidden; }
.switch a, .switch span { padding:3px 10px; text-decoration:none; color:var(--muted); }
.switch a:hover { color:var(--strong); }
.switch span { background:var(--amber); color:var(--on-amber); font-weight:700; }
.right { margin-left:auto; display:flex; gap:8px; align-items:center; flex-wrap:wrap; }
nav { display:flex; flex-wrap:wrap; gap:2px; padding:0 14px; }
nav button { background:none; border:0; border-bottom:3px solid transparent; padding:7px 14px; color:var(--muted); cursor:pointer; }
nav button:hover { color:var(--strong); }
nav button[aria-selected="true"] { color:var(--strong); border-bottom-color:var(--amber); font-weight:700; }
main { max-width:1360px; margin:0 auto; padding:18px; }
.tab { display:none; } .tab.on { display:block; }
.grid { display:grid; grid-template-columns:repeat(12,minmax(0,1fr)); gap:18px 20px; }
.c12{grid-column:span 12}.c6{grid-column:span 6}.c4{grid-column:span 4}
@media (max-width:920px){ .c6,.c4{grid-column:span 12} main{padding:12px} }
h2 { font-size:15px; margin:0 0 8px; color:var(--strong); }
h3 { font-size:13px; margin:12px 0 5px; color:var(--amber); }
p { margin:0 0 8px; max-width:86ch; }
ul, ol { margin:4px 0 8px; padding-left:20px; }
li { margin-bottom:4px; }
.box { background:var(--surface); border:1px solid var(--line); border-radius:4px; padding:14px 16px; }
.btn { background:var(--surface); border:1px solid var(--line); color:var(--amber); padding:4px 11px; border-radius:3px; cursor:pointer; white-space:nowrap; text-decoration:none; display:inline-block; }
.btn:hover { border-color:var(--amber); color:var(--strong); }
.badge { display:inline-block; padding:1px 6px; border:1px solid currentColor; border-radius:2px; font-size:11px; font-weight:700; margin-right:4px; }
.b-green { color:var(--good); } .b-amber { color:var(--warn); } .b-red { color:var(--bad); } .b-blue { color:var(--blue); } .b-muted { color:var(--muted); }
.muted { color:var(--muted); } .good { color:var(--good); } .warn { color:var(--warn); } .bad { color:var(--bad); } .blue { color:var(--blue); }
.scroll { overflow-x:auto; }
table { width:100%; border-collapse:collapse; margin-top:6px; }
th { text-align:left; color:var(--muted); font-weight:400; padding:5px 10px 5px 0; border-bottom:1px solid var(--line); white-space:nowrap; }
td { padding:6px 10px 6px 0; border-bottom:1px solid color-mix(in srgb,var(--line) 45%,transparent); vertical-align:top; }
.callout { padding:10px 14px; background:var(--panel); border-left:3px solid var(--amber); border-radius:3px; margin:8px 0; }
.callout.good { border-left-color:var(--good); }
.callout.bad { border-left-color:var(--bad); }
kbd { background:var(--panel); border:1px solid var(--line); border-radius:2px; padding:0 5px; font-size:11px; color:var(--strong); }
</style>
</head>
<body>
<header>
  <div class="bar">
    <span class="brand">Platform Guide</span>
    <span class="switch" aria-label="Desk switcher">
      <a href="/decide" title="Unified Decision Hub (press d)">[★] Decide</a>
      <a href="/desk" title="Stocks &amp; Options TFSA desk (press a)">[A] TFSA</a>
      <a href="/crypto" title="Crypto &amp; Leverage desk (press b)">[B] Crypto</a>
      <span aria-current="page">[?] Guide</span>
    </span>
    <span class="muted">Keys: <kbd>1</kbd> Decide · <kbd>2</kbd> Stocks · <kbd>3</kbd> Crypto · <kbd>t</kbd> Theme</span>
    <span class="right">
      <button class="btn" id="b-theme">Theme</button>
    </span>
  </div>
  <nav role="tablist" id="tabs">
    <button role="tab" data-tab="decide">1 Decide Guide</button>
    <button role="tab" data-tab="stocks">2 Stocks &amp; Options Guide</button>
    <button role="tab" data-tab="crypto">3 Crypto &amp; Leverage Guide</button>
  </nav>
</header>
<main>

<!-- ── TAB 1: DECIDE GUIDE ────────────────────────────────────────────── -->
<section id="tab-decide" class="tab" role="tabpanel">
  <div class="grid">
    <div class="c12 box">
      <h2>How to use [★] Decide (<a href="/decide">/decide</a>)</h2>
      <p><b>Decide</b> is your daily cross-asset cockpit combining Stocks, Options, and Crypto into one disciplined loop: <b>Find → Evaluate → Execute → Manage → Grade</b>. It never fabricates "buy scores" or boosts probabilities—every number is either a real quote, a historical measurement, or explicitly labeled as a fallback model.</p>
      <div class="callout good"><b>5-Minute Daily Routine:</b> (1) Check the top <b>Freshness Bar</b> and <b>Action Banner</b> → (2) Handle any urgent open-position alerts in Tab 3 → (3) Pick an idea from Tab 1 or type your own in Tab 2 → (4) Respect all 4 Pre-Buy Gate checks → (5) Copy the Broker Order Ticket &amp; log the trade before entering.</div>
    </div>

    <div class="c6 box">
      <h2>Top Bars: Freshness &amp; Action Required</h2>
      <h3>Unified Freshness Bar</h3>
      <ul>
        <li><span class="good">● Green (ok)</span> — Local data is current.</li>
        <li><span class="warn">● Amber (stale)</span> — Data is older than the freshness threshold; click <b>Refresh Crypto</b> or <b>Refresh All</b>.</li>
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
      <h2>Tab 1: Find for Me (3 Evidence Tiers)</h2>
      <p>Filter by <b>All assets</b>, <b>Stocks &amp; Options</b>, or <b>Crypto</b>. Every card is placed into one of three strict buckets:</p>
      <div class="scroll"><table>
        <thead><tr><th>Tier</th><th>What it means</th></tr></thead>
        <tbody>
          <tr><td><span class="badge b-green">Tier 1 — Tested</span></td><td>Only sources whose registered test is <b>VALIDATED</b> or <b>LEAD</b> in <code>configs/research_ledger.json</code>, read by the code each time (core sleeve, SPY O1 bull put, BTC/ETH long trend leads), on fresh data. The crypto lean is the tested rule itself: 100 complete daily bars and a 2&times;ATR stop. A source whose test failed (spot-perp carry) drops to Tier 2 with its <b>CLOSED</b> label; stale data moves a pick to Tier 3 as <b>REFRESH DATA</b>.</td></tr>
          <tr><td><span class="badge b-amber">Tier 2 — Unproven</span></td><td>Multiple live lenses or pillars agree with zero AVOID flags, or a source whose registered test failed. <b>No measured edge</b>: the Pre-Buy Gate marks these <b>PAPER ONLY</b>.</td></tr>
          <tr><td><span class="badge b-blue">Tier 3 — On Deck</span></td><td>One trigger away (e.g., near 100d SMA flip, timing window, or liquidity threshold). Wait instead of forcing entry.</td></tr>
        </tbody>
      </table></div>
      <p class="muted" style="margin-top:8px">Click <b>Evaluate →</b> on any card to pre-fill Tab 2 with that setup's direction, horizon, stop and source.</p>
      <p class="muted">Every pick shown is recorded to <code>data/pick_log.db</code>, and the stock picks are also recorded each weekday evening the computer is on, for a locked forward read (<code>docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md</code>; counts only until 2027-06-01). What each pick does and does not prove: <code>docs/PICK_TRUST.md</code>.</p>
    </div>

    <div class="c12 box">
      <h2>Tab 2: Evaluate My Idea — What Every Section Means</h2>
      <div class="scroll"><table>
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
      <h2>Tab 3: My Scorecard, Manage What I Own &amp; Proof Sprint</h2>
      <div class="scroll"><table>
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
      <h2>How to use [A] TFSA — Stocks &amp; Options Desk (<a href="/desk">/desk</a>)</h2>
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
      <div class="scroll"><table>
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
      <div class="scroll"><table>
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
      <h2>How to use [B] Crypto — Hyperliquid &amp; Deribit Desk (<a href="/crypto">/crypto</a>)</h2>
      <p>The <b>Crypto Desk</b> is a read-only research &amp; paper-execution cockpit for Hyperliquid perpetuals and Deribit options. It cannot place live orders or accept private keys—it exists to stop you from stepping into liquidation traps, funding drains, thin books, or spoofed walls.</p>
      <p class="muted"><b>Access:</b> Hyperliquid's terms are reported to exclude residents of Ontario and the United States. Check its current terms before using any real account; this desk stays paper only.</p>
    </div>

    <div class="c6 box">
      <h2>Tab 1: Desk &amp; Decision Board</h2>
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
      <h2>Tab 2: Trade Lab — 3 Models &amp; Mirror</h2>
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
      <div class="scroll"><table>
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
      <div class="scroll"><table>
        <thead><tr><th>Feature</th><th>Plain-English Meaning</th></tr></thead>
        <tbody>
          <tr><td><b>LIQ TRAP &amp; Max Safe Leverage</b></td><td>A <b>LIQ TRAP</b> means your liquidation price is closer than your stop (or too close to survive slippage). Always keep leverage below <b>Max Safe Leverage</b>.</td></tr>
          <tr><td><b>Stop × Hold-Time Heatmap</b></td><td>Shows the probability of surviving normal price noise without getting wicked out across different stops and hold horizons. <b>Click any cell</b> to apply its stop and hold time instantly.</td></tr>
          <tr><td><b>Kelly Compound Growth</b></td><td>Shows mathematically optimal risk % per trade under the model. Warns in red if your current risk % is overbetting Kelly (increases 20% drawdown risk).</td></tr>
          <tr><td><b>BTC Correlated Shock Table</b></td><td>Simulates -10% / -20% / +15% BTC moves using each coin's 30-day BTC beta across your open book + proposed trade, flagging which positions stop out or liquidate.</td></tr>
          <tr><td><b>Paper Book vs. Shadow Books</b></td><td>Your <b>Desk Paper Book</b> (Tab 5, exportable to tax CSV) is completely ring-fenced from the locked forward shadow/call research books in Tab 6 (Lab), which show counts only until their read dates.</td></tr>
        </tbody>
      </table></div>
    </div>
  </div>
</section>

</main>
<script>
'use strict';
const $ = id => document.getElementById(id);
const TABS = ['decide', 'stocks', 'crypto'];
function show(tab) {
  const t = TABS.includes(tab) ? tab : 'decide';
  document.querySelectorAll('.tab').forEach(el => el.classList.toggle('on', el.id === 'tab-' + t));
  document.querySelectorAll('#tabs button').forEach(b => b.setAttribute('aria-selected', b.dataset.tab === t));
  try { localStorage.setItem('platform-guide-tab', t); } catch {}
  if (location.hash !== '#' + t) { try { history.replaceState(null, '', '#' + t); } catch {} }
}
document.addEventListener('click', e => {
  const b = e.target.closest('#tabs button');
  if (b && b.dataset.tab) show(b.dataset.tab);
});
document.addEventListener('keydown', e => {
  if (e.ctrlKey || e.metaKey || e.altKey) return;
  if (TABS[+e.key - 1]) show(TABS[+e.key - 1]);
  else if (e.key === 'd') location.href = '/decide';
  else if (e.key === 'a') location.href = '/desk';
  else if (e.key === 'b') location.href = '/crypto';
  else if (e.key === 't') theme();
});
const THEMES = ['dark', 'paper'];
function theme() {
  const r = document.documentElement;
  const n = THEMES[(THEMES.indexOf(r.dataset.theme) + 1) % THEMES.length];
  r.dataset.theme = n;
  try { localStorage.setItem('decision-hub-theme', n); } catch {}
}
try { const saved = localStorage.getItem('decision-hub-theme'); if (THEMES.includes(saved)) document.documentElement.dataset.theme = saved; } catch {}
$('b-theme').onclick = theme;
const hashTab = (location.hash || '').replace(/^#/, '').toLowerCase();
let first = TABS.includes(hashTab) ? hashTab : '';
if (!first) { try { first = localStorage.getItem('platform-guide-tab') || 'decide'; } catch { first = 'decide'; } }
show(first);
</script>
</body>
</html>
"""

__all__ = ["GUIDE_HTML"]
