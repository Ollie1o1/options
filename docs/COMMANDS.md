# Master Command Directory (`opt` CLI, Bloomberg TUI, Web Cockpit & Legacy Tools)

Every command in this repository lives on this single page. You can also print a compact terminal cheatsheet anytime with:

```bash
opt commands        # Complete categorized CLI + TUI + `:` mnemonic cheatsheet
opt --help          # Top-level Click command list
opt alpha --help    # Phase 3 Alpha & Alt-Data subcommands
opt lab --help      # Ops health, real-fill harness & disk cleanup
```

> **Tip:** If you haven't installed the `opt` entrypoint into your venv yet, run `pip install -e . --no-deps` once (or invoke `python -m src.cli.main ...`).

---

## 1. Daily Routine (2 Minutes)

```bash
opt refresh         # Update local daily prices (Yahoo) + FRED credit/rates + Radar cache
opt                 # Launch 6-tab Bloomberg × Amber CRT Textual TUI
opt web             # Open the web app at http://127.0.0.1:8000/now
opt today           # 10-second Morning Action Brief in plain terminal output
opt guide           # Zero-memorization step-by-step interactive coach
```

---

## 2. Wealthsimple USD TFSA Core Loop (`VM_OUTLOOK_TOP3` + `SGOV`)

CRA prohibits margin and multi-leg credit/debit spreads inside a TFSA. The desk enforces this automatically whenever your account type is `tfsa` (default).

| Command | What it does |
|---|---|
| `opt profile` | Show your saved TFSA balance, cash ETF (`SGOV`), risk budget, and Core ETF shares (`data/tfsa_profile.json`) |
| `opt profile --tfsa 10000 --cash-etf SGOV` | Set your Wealthsimple USD TFSA balance and defensive T-bill buffer ETF |
| `opt profile --risk 500 --broker wealthsimple_usd` | Set default per-trade risk budget and broker |
| `opt profile --holdings XLE:10,XLV:4,XLP:5` | Manually set current Core ETF share counts |
| `opt profile --import-ws ~/Downloads/activity.csv` | Idempotently import a Wealthsimple Activity/Statement CSV (updates Core ETFs + logs stock picks, never double-counts) |
| `opt rebalance` | Compute exact Wealthsimple fractional BUY/SELL orders for `VM_OUTLOOK_TOP3` + `SGOV` reserve & estimated annual T-bill yield |
| `opt rebalance --apply` | Persist resulting target shares & today's rebalance date into `data/tfsa_profile.json` |
| `opt rebalance --account 15000 --whole` | Preview whole-share orders for a custom dollar amount |

---

## 3. Top-Down Discovery, Ticker Checks & Trade Planning

| Command | What it does |
|---|---|
| `opt discover` | Historical studies, market snapshots, and research lenses for sectors, stocks, and spread groups |
| `opt discover --dte [--sort-dte evidence] [--live-dte]` | Options-by-Expiry term-structure strip (**`0DTE → 1–7d → 8–30d → 31–60d → 60–120d (O1) → 120–240d`**) with backtested verdicts & calibrated `P(Win)` `[95% CI, n]`, `PF` & tail loss |
| `opt discover --sector XLE` | Drill into a sector ETF's constituents sorted by 12-1m trend |
| `opt discover --lens opt_skew` | Run a specific lens (`core_rotation`, `pullbacks`, `etf_spreads`, `leaders`, `revisions`, `insiders`, `opt_skew`, `edgar_events`, `edgar_quality`, `holdings`, `landmines`) |
| `opt discover --lens leaders --diversify` | Annotate and rank any lens by lowest 126d correlation against your current holdings and live `VM_OUTLOOK_TOP3` sleeve |
| `opt discover --ledger` | Print the `NULL_LEDGER` of ideas tested here that **failed** (so you never re-trade dead edges) |
| `opt discover --forward` | Inspect preregistered forward-tracking record of discovery lenses |
| `opt card NVDA` | ④ Evidence Card — verdict, structure, peers, options odds, portfolio fit, source provenance, and both sides (what points up, down, and is easy to miss) |
| `opt radar` | Unified Stock + Option Opportunity Radar sorted by Tier → Confluence → Friction |
| `opt radar --tier lead --clean` | Filter to `VALIDATED` + `LEAD` setups with zero risk flags |
| `opt radar --live-options` | Fetch live 60–120d 5%-wide ETF Bull Put spreads (Test O1 limit-only; `[TAXABLE_ONLY]`) |
| `opt check AAPL` | 1-screen Ticker Dossier with Braille 60d price tape, S/R levels, landmines & Vol/RND |
| `opt express AAPL --dir bull --target +8% --days 30` | Compare Shares, LEAPS, Covered Call, and (taxable-only) Spreads with Walk-Away Limit Ladders |
| `opt express AAPL --dir bull --target +8% --owns-shares` | Include Covered Call comparison when you already hold 100+ shares |

---

## 4. Trade Book & Position Lifecycle

| Command | What it does |
|---|---|
| `opt book` | View open/closed stock & ETF picks (`own_picks.db`), live P&L, exit alerts (`EXIT >SMA5`, `STOP HIT`, `TARGET HIT`), paper options & long-term plan |
| `opt log AAPL --price 210 --shares 5 --playbook equity_pullback` | Fast 1-line logger for a manual stock/ETF buy |
| `opt log AAPL --price 210 --shares 5 --stop 198 --target 228` | Log a buy with explicit stop and target levels |
| `opt close 1 --price 224.50 --note "Hit >SMA5"` | Close an open stock/ETF pick by Pick ID (`1`) or Ticker (`AAPL`) and record realized P&L |
| `opt desk log-fill --ticker SPY --structure "O1 Bull Put 550/520" --side SELL --bid 1.00 --ask 1.20 --limit 1.10 [--aborted] [--legs SPY261218P00550000:1,SPY261218P00520000:-1]` | Log a real limit-order attempt into `data/fills.db` with the H4 ET timing bucket and the 3M Chart Read stance attached; prints the O1 sprint counts (no k before 20 fills). `--legs` lets `/desk` fetch a live two-sided markout mid later |
| `opt review --weekly [--days 7] [--discord]` | Sunday Quant Digest: Process x Outcome, tilt guard, rule-break cost, Chart Read adherence, Mastery Flywheel, plus Mission Control capture gaps and days to the next unlock. Read-only; no locked study result |

---

## 5. Phase 3 Alpha & Alt-Data Labs (`opt alpha`)

All Phase 3 lenses are free public feeds labelled `WATCHLIST` or `CONTEXT` (never `PROVEN` until they pass preregistered OOS validation) and built to harvest edge in **$0-commission TFSA shares** rather than wide-spread options.

| Command | What it does |
|---|---|
| `opt alpha skew` | Cremers-Weinbaum ATM Call-Put IV spread (`BULL_FLOW_SHARES`) & Xing-Zhang-Zhao Put Smirk (`CRASH_SMIRK_AVOID`) from `data/chain_archive.db` |
| `opt alpha gex SPY` | Dealer Net Gamma Exposure ($M per 1% move), Gamma Flip strike, and Call/Put OI Walls |
| `opt alpha edgar` | View cached SEC EDGAR forced-flow events (Form 10 spinoffs, 5-day 13D activists, XBRL Net Buyback Yield + GP/A) |
| `opt alpha edgar --refresh` | Fetch fresh filings from free SEC EDGAR API into `data/edgar_events.db` |
| `opt alpha edgar --type SPINOFF_FORM10` | Filter by `SPINOFF_FORM10`, `ACTIVIST_13D`, or `NET_BUYBACK_QUALITY` |
| `opt alpha fundamentals [--refresh]` | SEC EDGAR point-in-time XBRL Net Share Buyback Yield (net of SBC), Novy-Marx `GP/A`, and `FCF/Assets` (`data/sec_fundamentals.db`; also accepts `--zip-path companyfacts.zip`) |
| `opt alpha finra-flow [--refresh]` | Free FINRA daily Reg SHO short-sale volume ratio + weekly ATS dark-pool block size (`data/finra_flow.db`) |
| `opt alpha opra-cost --symbols SPY,QQQ --dates 2025-11-03` | Dry-run (`$0`) Databento OPRA historical NBBO snapshot cost estimator against your `$125` credit |
| `opt alpha surface SPY --side bull_put` | Live `(expiry × delta × width)` credit-spread surface search ranked by friction, depth, skew capture & H4 OPRA execution window (`[TAXABLE_ONLY]`) |
| `opt alpha macro` | View cached 4-point CBOE VIX curve, FRED Fed Net Liquidity, CFTC COT positioning & Polymarket macro odds |
| `opt alpha macro --refresh` | Refresh all 4 free macro plumbing feeds into `data/macro_plumbing.json` |
| `opt alpha premortem NVDA` | Deterministic Pre-Mortem Devil's Advocate: bear case, local landmines, objective kill-switches & TFSA rules |
| `opt alpha premortem NVDA --ai` | Also append an opt-in OpenRouter LLM Devil's Advocate risk audit |
| `opt alpha archive-chains --limit 60` | Snapshot the expanded 60-ticker liquid ETF + large-cap universe from free CBOE chains into `data/chain_archive.db` |

---

## 6. Discord Rich Embeds & Zero-Clutter macOS Notifications (`opt notify`)

| Command | What it does |
|---|---|
| `opt notify --morning` | Push the Morning Dispatch embed to Discord with dated snapshots, historical study results, and data health |
| `opt notify --morning --brief` | Print the five-line historical studies and market snapshots brief |
| `opt notify --morning --dry-run` | Preview the Discord embed JSON locally without sending |
| `opt notify --check` | Signal-only alert check: pushes ONLY on Open Pick Exits, Clean TFSA Setups, Monthly Rebalance Due, or `STALE` Data Pipes (deduped daily; coalesced into one single-slot macOS banner) |
| `opt notify --crypto [--dry-run]` | Scan the Option B crypto desk and alert only on liquidation distance, missing stops, paper exits, carry unwinds, the daily loss limit, macro blocks, and actionable `LEAD` signals (cooldown per alert) |
| `opt notify --pill` | Print ultra-compact status pill (`◆ XLE/XLV/XLP VIX 27`) for menu bar / shell prompts |
| `opt notify --test-macos` | Send a single test macOS notification banner |
| `opt notify --test-discord` | Send a test embed to your `DISCORD_WEBHOOK_URL` |
| `scripts/menubar_pill.py` | Optional zero-clutter macOS menu-bar widget (symlink into SwiftBar as `options_desk.15m.py`) |

> **Zero-clutter macOS tip:** `brew install terminal-notifier` is auto-detected and forces all alerts into a single replaceable notification slot (`-group options-desk`) so banners never pile up. Without it, `opt notify` falls back cleanly to built-in `osascript`.

---

## 7. Mission Lab, Execution Harness & Disk Cleanup (`opt lab`)

| Command | What it does |
|---|---|
| `opt lab health` | Check disk space, per-pipe freshness LEDs (`ohlcv`, `chains`, `earnings`, `estimates`, `fred`, `kalshi`), and upcoming preregistered readout dates |
| `opt lab playbooks` | List every playbook in `configs/playbooks.json` (including `CLOSED` ones) with evidence tier & allowed accounts |
| `opt lab fills` | Summarize empirical broker limit-order fill rates & mean concession `k` vs the `0.35` Test O1 ceiling |
| `opt lab log-fill --broker ibkr --ticker SPY --structure "Bull Put" --side SELL --bid 3.90 --ask 4.10 --limit 4.00 --filled` | Log one real broker limit-order attempt into `data/fills.db` |
| `opt lab cleanup` | Dry-run report of reclaimable disk space from `CLOSED` research studies (deletes nothing) |
| `opt lab cleanup --confirm` | Actually reclaim disk space from `CLOSED` research studies |
| `opt lab study run` | Paper study: capture every archived session, build the generic bull-put selector and its matched liquidity-first baseline, record later marks, print the readout ([prereg](PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md)) |
| `opt lab capture-health` | Read recent exchange-session receipts, chain coverage, price coverage, and paper marks; separate skipped jobs, provider failures, missing stock prices and unusable exit quotes by date |
| `opt lab cloud-sync` | Download the stock, options and crypto nights recorded on GitHub and add the ones this PC lacks (`--setup URL` once; [guide](CLOUD_RECORDING.md)) |
| `python -m src.outlook.sleeve_guard` | Core sleeve stop rules: OK, REVIEW, PAUSE, WAITING or UNAVAILABLE, never a return (`docs/CORE_SLEEVE_STOP_RULES.md`) |
| `opt lab study call-comparison --out audit.json` | Run the [historical OPRA call comparison](PAPER_CALL_COMPARISON.md) and export the matched and missing cases |
| `opt lab study expiry-comparison --out audit.json` | Run the [earlier vs later expiration comparison](RESULT_LATER_EXPIRY_20261128.md) and export every case |
| `opt lab study pullback-peers --out audit.json` | Run the [pullback rule vs same-sector peers comparison](RESULT_PULLBACK_PEERS_20261128.md) and export every signal |
| `opt lab study capture` / `mark` / `readout` | The same three steps one at a time (`--session`, `--json`, `--study-db`, `--chain-db`) |
| `opt lab study demo --dir FOLDER` | The whole workflow on **synthetic** data in a scratch folder; never touches `data/` |

*Global flags on any `opt` command:* `opt --json <subcommand>` (machine-readable JSON), `opt --no-color <subcommand>` (plain text for scripts/pipes).

---

## 8. Interactive TUI (`opt`) Keyboard Shortcuts & Bloomberg `:` Mnemonics

### Navigation & Global Keys

| Key | Action |
|---|---|
| `1` – `7` | Switch tabs: `[1] TODAY`, `[2] RADAR`, `[3] WORKBENCH`, `[4] BOOK`, `[5] LAB`, `[6] DISCOVER`, `[7] OPTIONS` |
| `:` | Open **Bloomberg Command Bar** (see mnemonics below) |
| `Ctrl+P` | Open Textual Command Palette (fuzzy search actions, tickers, chain, scanner & themes) |
| `c` | Jump straight to the **Interactive T-Shaped Options Chain Matrix** for the focused ticker |
| `p` | Paper-log an option or spread directly into `paper_trades.db` (`PaperOptionModal`) |
| `h` | Toggle **2D Price × IV Shock Risk Surface Heatmap** inside Workbench |
| `,` / `.` | Scrub scenario time `-5d` / `+5d` (`T+Nd` theta decay preview in Options & Leg Composer) |
| `{` / `}` | Shock scenario IV `-5%` / `+5%` live across Workbench, Scanner & Leg Composer |
| `b` | Open **TFSA Core Rebalance Modal** (`VM_OUTLOOK_TOP3` + `SGOV` reserve + one-click Apply) |
| `t` | Cycle Desk Theme (`amber_crt` → `quant_desk` → `matrix_terminal` → `cyberpunk_neon`) — persisted to `settings.json` |
| `r` | Refresh Radar scanners & local caches |
| `u` | Run audited Yahoo daily price refresh into `data/equity_ohlcv.db` |
| `o` | Scan live 60–120d Wide ETF Option Spreads (market hours, `[TAXABLE_ONLY]`) |
| `l` | Quick-log a stock/ETF pick (`QuickLogModal` with stop & target fields) |
| `x` | Close an open stock/ETF pick (`ClosePickModal` — or press `Enter` on a row in `[4] BOOK`) |
| `f` | Log a real broker limit-order fill attempt (`LogFillModal`) |
| `?` | Open Plain-English Guide & Keyboard Cheatsheet (`HelpModal`) |
| `q` | Quit |

### Tab-Specific Power Keys

| Tab | Key | Action |
|---|---|---|
| `[2] RADAR` | `/` / `s` / `j` `k` / `Enter` | Focus micro-query filter (`stock`, `option`, `clean`, `actionable`, `conf>=2`, `fric<10%`) · Cycle sort · Move · Open Workbench |
| `[3] WORKBENCH` | `[` / `]` | Nudge target move `-2%` / `+2%` live (updates Braille RND curve & vehicle EVs) |
| `[3] WORKBENCH` | `-` / `+` (or `=`) | Nudge horizon `-10d` / `+10d` live |
| `[3] WORKBENCH` | `a` | Toggle Account Type (`TFSA` ↔ `Taxable`) |
| `[6] DISCOVER` | `g` | Toggle 4-Quadrant **Sector Relative Rotation Graph (RRG)** |
| `[6] DISCOVER` | `Enter` | On Sector Board → drill into constituents; on Idea/Constituent row → full-screen ④ Evidence Card (`w` jumps to Workbench) |

### Bloomberg `:` Command Bar Mnemonics

Press `:` anywhere in `opt` (or `opt web`) and enter:

| Mnemonic | Action |
|---|---|
| `NVDA` | Open ④ Evidence Card for `NVDA` |
| `CHAIN NVDA` (or `NVDA CHAIN`) | Open interactive **T-Shaped Options Chain Matrix + IV Smile + Dealer GEX** for `NVDA` |
| `SCAN` / `SCAN bull_put` | Open **`[7] OPTIONS` Multi-Strategy Scanner** (optionally filtered to a strategy) |
| `FLOW` / `VOL` | Open **Options Flow (UOA/OCC)** or **Vol-Intel (VRP)** Hub inside `[7] OPTIONS` |
| `SURF NVDA` | Open `[3] WORKBENCH` on `NVDA` with **2D Risk Surface Heatmap** enabled |
| `NVDA WB` | Open `[3] WORKBENCH` directly on `NVDA` |
| `REB` | Open TFSA Core Rebalance Modal |
| `SKEW` | Open Option-Implied Signals → Shares table (`CW IV Spread` & `Put Smirk`) |
| `GEX SPY` | Open Dealer Gamma Exposure (Net GEX, Gamma Flip, Call/Put OI Walls) for `SPY` |
| `EDGAR` / `13D` / `SPIN` / `BUYBACK` | Open SEC EDGAR Forced-Flow Events viewer |
| `MACRO` | Open Macro Plumbing viewer (4-pt VIX Curve, Fed Net Liquidity, COT, Polymarket) |
| `PM NVDA` | Open Pre-Mortem Devil's Advocate for `NVDA` |
| `CLOSE` | Open Close Pick modal |
| `THEME amber_crt` | Switch theme (`amber_crt`, `quant_desk`, `matrix_terminal`, `cyberpunk_neon`) |

---

## 9. Web app (`opt web`)

Run `opt web` (or `opt web --port 8080 --no-open`) to open the front page, `http://127.0.0.1:8000/now`. Works out of the box with zero extra packages (uses `uvicorn`/`fastapi` when installed, or built-in stdlib `ThreadingHTTPServer`).

Five sections run across the top of every page (`src/web_nav.py` is the one list of screens):

| Section | Screens |
|---|---|
| **Now** | Now (what needs you, today's answers, what changed), Stocks today, Morning check, Crypto today |
| **Ideas** | Find for me, News & catalysts, Cheapest options, Option scans, Discover 800+, Sectors, Skew & filings, Signals, Carry & options |
| **Evaluate** | Check an idea, Ticker card, Payoff, Coin page, Levels, Odds, Trade lab |
| **Book** | All positions, Journal & score, Picks & trades, Paper & wallet |
| **Research** | Studies, Crypto lab, Replay |

- **`1` – `5`**: open a section · **`n`**: Now · **`g`**: guide. Old links such as `/desk#tab=book` keep working.
- **Cheapest options** (`/desk#tab=costs`) ranks stored option quotes by the move that covers their cost over 1, 2 or 3 days
  against the stock's usual move in that time. It says nothing about direction.
- **Check an idea** (`/decide#tab=evaluate`) leads with the verdict, the cost and the move needed. **Log on paper** saves the
  plan; paper trades in shares and coins then close themselves at the stop or on the exit date.
- **`:` or `/`**: Focus top command bar (`NVDA`, `SKEW`, `MACRO`, `REB`, ...)
- **`t`**: Cycle `Amber CRT` → `Quant Desk` → `Paper`
- **`r`**: Refresh local data
- **Picks & trades**: the **O1 20-Fill Sprint** bar (filled O1 orders out of 20, fills waiting for a post-fill markout,
  Quick-Log Fill) sits above the Execution Coach and in the staging ticket. The markout modal saves each fill's combo mid
  15+ minutes later, typed in or fetched live when every saved leg has a two-sided quote. The **Core Holdings** table
  next to the Wealthsimple importer edits `data/tfsa_profile.json::core_holdings` directly.
- **Studies**: Mission Control's **Cloud Recorder Health** strip shows the last `options-data` stock/estimates
  and crypto nights; a study with no fresh rows but a fresh zero-signal heartbeat reads `OK_QUIET`.
- **Journal & score**: the Weekly Review's **Mastery Flywheel** counts O1 fills (20), blind replay reps (50) and the
  share of plans/picks with a thesis.

---

### Option B Crypto Cockpit (`/crypto`)

The same server hosts the separate crypto desk at `http://127.0.0.1:8000/crypto` (the Crypto screens in each section, or key `b`; `a` returns). Guide: [CRYPTO_DESK.md](CRYPTO_DESK.md).

- **Coin page** (`/crypto#tab=coin&coin=BTC`): one coin's chart, levels, odds and trade card together · **`s`**: scan · **`t`**: theme · click any coin to chart it and plan a trade
- Deep links: `/crypto#tab=signals`, `/crypto#coin=SOL`

| Command | What it does |
|---|---|
| `opt crypto` / `opt crypto scan [--all] [--playbook compression\|momentum\|squeeze\|washout]` | Ranked decision board: ACTIONABLE, then WATCH. `--all` adds PASS with its reasons, signals, carry, high-risk and the paper book |
| `opt crypto validate-micro [--download] [--run]` | Audit the 2023-08 to 2024-06 Hyperliquid history. The one registered `--run` is done and a second is refused |
| `opt crypto tui` / `opt desk --crypto` | Dedicated five-tab crypto terminal app |
| `opt crypto stage COIN --playbook squeeze [--risk 1 --leverage 2 --taker] [--open --reason "..."]` | Order ticket for a current signal: post-only ladder, stop, clock exit, liquidation, every gate |
| `opt crypto plan BTC long --stop 58000 [--target 66000 --hold 72]` | Size and gate your own idea |
| `opt crypto call [BTC\|ETH\|SOL] [--open --reason "..." --taker]` | Coin call: lean, evidence, size, stop and options odds. Without a coin, all three |
| `opt odds stock SPY [--days 7 \| --expiry 2027-01-15] [--side long --stop 700 --target 760] [--bull-put 650/630 --credit 2.10]` | How far and how fast a stock or ETF may move: range, stop odds, bad week and size, spread odds, earnings. Never direction. ETFs checked; single stocks failed narrowly at 1 week (`docs/ODDS.md`) |
| `opt odds weather` / `opt odds book [--holding SPY=5000]` / `opt odds labels` | How wild markets are now · your whole book's joint 1-in-20 week · every probability and whether it was checked |
| `opt odds validate [--run]` | Audit the stock and ETF odds check. The registered `--run` is done and a second is refused |
| `opt crypto odds BTC [--days 7 --side long --leverage 5 --stop 42000 --target 50000]` | Odds of how far and how fast: range, stop and liquidation chance by leverage, target before stop, options market. Never direction. Checked at 7 days |
| `opt crypto validate-odds [--run]` | Audit the 2020 to 2026 Bitstamp weeks for the odds check. The registered `--run` is done (passed for BTC and ETH) and a second is refused |
| `opt crypto levels BTC [--no-map]` | Key highs and lows, Hyperliquid liquidation clusters, whale vs. active cohorts, HLP vault inventory, book walls, intraday 15m/1h sweep & reclaim setups, and the daily pullback plan on one ladder, with volatility-only touch chances. Never direction |
| `opt crypto sweeps [--coins BTC,ETH,SOL,HYPE]` | Scan Hyperliquid coins for fresh 15m/1h Sweep & Reclaim tight-stop leveraged setups (UNTESTED, 0.5% risk cap, paper only) |
| `opt crypto intraday-odds BTC [--side long --stop PX --target PX]` | Short-horizon 4h/12h/24h/48h UTC session-volatility Odds, noise stop floors, and Hyperliquid liquidation touch risk (FAILED its 2020-26 check: too narrow, small chances run 2-3x higher; no drift) |
| `opt crypto card BTC --side long --stop PX --target PX [--entry PX --hold 72 --risk 0.5 --context line:day_hl]` | Trade card: chance the target comes before the stop against the geometry and the fee break-even, the measured report card for the line, size, safe leverage and a verdict. Same as tab 8's card; `--json` for the full payload |
| `opt crypto suggest BTC [--hold 72]` | A long and a short plan placed by the measured line rules (stop 0.5 ATR, pushed past yesterday's high/low; target at the nearest equal 1h high/low or round number at 1.5-6R), each with its trade card. Never picks the side |
| `opt crypto plans` | Your logged paper plans, resolved from later 15m candles, and after 20 resolved: predicted vs happened target-first rates |
| `opt crypto intraday-history download [--coins BTC,ETH] [--start --end]` / `coverage` | Binance USDT-perp 15m klines and 5m positioning metrics from the free public archive into `data/crypto_intraday/` (counts and gaps only, never prices) |
| `opt crypto validate-session-odds [--run]` | The registered 4h-7d session odds check. Run once 2026-12-10: FAILED (too narrow); a second run is refused |
| `opt crypto validate-intraday-levels --phase discovery\|holdout [--run]` | The registered intraday lines / sweeps / cascades study. Both phases have been run once; a second run of either is refused |
| `opt crypto validate-levels [--run --db data/crypto_archive.db]` | Count the 2023-24 Binance window for the levels test. The registered `--run` is done (draws and holds no difference, long pullback LEAD, short FAILED) and a second is refused |
| `opt crypto validate-call [--coin ETH] [--run]` | Audit the Bitcoin 2014 to 2019 or ETH 2016 to 2019 history. Both registered `--run`s are done and a second is refused |
| `opt crypto validate-stock-carry [--download] [--run]` | Audit the stock-perp carry data. The one registered `--run` is done (failed) and a second is refused |
| `opt crypto high-risk [COIN --side long --open]` | Volatile longs and shorts as fixed $100 paper bets, at most three open, closed after 72 hours. Directions are unproven |
| `opt crypto carry` / `book` / `wallet` / `board` | Carry and perp-vs-option · paper results · live account (read only) · walk-forward scoreboard |
| `opt crypto close 3 --tag good_process` / `tag 3 thesis_wrong` / `export trades.csv` | Close at the live book, tag why, export a tax-style CSV |
| `opt crypto profile --bankroll 10000 --risk 2 --wallet 0x...` | Settings and public wallet address (private keys are refused) |
| `opt crypto record` | Quiet scan for the scheduler (`scripts/install_crypto_task.ps1`) |
| `opt crypto validate [--run]` | Download study history; `--run` computes the registered walk-forward results |
| `opt crypto validate-ideas [--no-download] [--run]` | Download the 2020 to 2024-05 Binance archive. The one registered `--run` is done (all four rules failed); do not repeat it |

## 10. Legacy Screener (`run.py`) & Standalone Utilities

All legacy commands remain 100% compatible:

| Command | What it does |
|---|---|
| `python run.py` | Interactive Quant Desk Launcher (`[G] GUIDE`, `[D] DESK`, `[W] WEB`, `[1-8]` legacy tools) |
| `python run.py -ds` / `-sps` / `-ics` / `-ss` | Unattended auto-log scans (discovery / spreads / iron condors / short premium) |
| `python run.py --enforce-exits` | Close paper options trades past TP / stop / time-exit |
| `python -m src.doctor` | Read-only environment, dependency & DB health check |
| `python -m src.check_pnl` | Paper options portfolio viewer with Greeks |
| `python -m src.backtester --calibrate` | Preview paper-trade IC calibration (read-only) |
| `streamlit run src/dashboard.py` | Legacy multi-tab Streamlit cockpit |
| `bash scripts/test.sh [pattern]` | Run local stdlib `unittest` suite (e.g. `bash scripts/test.sh phases_1_to_3`) |

---

## 11. `.env` Environment Variables (All Optional)

`opt`, `run.py`, `dashboard.py`, `api.py`, and `notifications.py` auto-load `.env` from the repo root:

```bash
DISCORD_WEBHOOK_URL=https://discord.com/api/webhooks/...   # `opt notify` rich embeds
SEC_EDGAR_CONTACT=you@example.com                          # Polite SEC User-Agent for EDGAR/insiders
POLYGON_API_KEY=...                                        # Optional news/VWAP enrichment
ALPHAVANTAGE_API_KEY=...                                   # Optional historical option backfill
OPENROUTER_API_KEY=...                                     # Optional AI ranking & `opt alpha premortem --ai`
```
