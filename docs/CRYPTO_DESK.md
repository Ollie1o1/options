# Option B: the crypto and leverage desk

A separate desk for Hyperliquid perps, funding carry and Deribit options. It shares no data, sizing or paper book with
the TFSA desk. It cannot place, change or cancel an order: it reads public data, tracks a paper book, and can watch a
wallet by its public address.

**Access.** Hyperliquid's terms are reported to exclude residents of Ontario and the United States. Check its current
terms before using any real account. This desk is paper only either way, and the Decision Hub marks every crypto idea
PAPER ONLY (see `docs/PICK_TRUST.md`).

## Open it

| Where | How |
|---|---|
| Web | `opt web`, then http://127.0.0.1:8000/crypto, or any screen marked Crypto in the five sections |
| One coin | http://127.0.0.1:8000/crypto#tab=coin&coin=BTC: chart, levels, odds and trade card on one page |
| Terminal app | `opt crypto tui` or `opt desk --crypto` |
| Command line | `opt crypto` (see `docs/COMMANDS.md`) |
| Alerts | `opt notify --crypto` (`--dry-run` to preview) |

The first scan downloads price history and takes about a minute. Later scans take seconds.

## What the Desk tab shows first

1. **Bitcoin and ETH: hold or stay in cash.** The tested trend rule in plain words: the answer, why, and the Sunday close
   (UTC) that would change it. Long only; when both readings are down the answer is cash, not a short. It is being
   checked forward on paper in the coins and, from 2026-12-27, through the ETFs IBIT and ETHA
   (`docs/PREREG_CRYPTO_TREND_ETF_PAPER_20261221.md`). The ETF route is not covered by the original test.
2. **Needs attention.** Stop, target and exit-date alerts, including open crypto rows of the Decision Hub journal, so a
   stop hit shows on both pages.
3. Risk, the majors, the decision board and the market. **High risk** bets are in a closed drawer at the bottom whose
   title gives the chance of the target and of liquidation.

**Ideas whose test is closed cannot be staged** (`src/crypto_desk/research_gate.py`, read from the research ledger; today
that is every playbook on the board, funding carry included). They stay listed as "Test closed" because the running
shadow study records them. Your own ideas can still be opened on paper from Trade Lab.

## The liquidation rail

Every signal, ticket and position is drawn on one price line, to scale. **Crimson** is past liquidation, **amber** is
the distance between entry and stop, and the dot is the current price. The desk refuses any ticket whose liquidation
is less than three stop-distances away.

## Setup

1. **Lab → Settings** (or `opt crypto profile`): bankroll, risk per trade, heat budget, daily loss limit, leverage cap,
   fee tier, and the liquidity floor that defines which coins are scanned.
2. To watch a live account, paste its **public** 0x address. Private keys and seed phrases are refused by the profile,
   the API and the command line.
3. Optional keys in `.env`: `COINALYZE_API_KEY` (liquidations, aggregated open interest), `HELIUS_API_KEY` (Solana
   balances), `COINGECKO_API_KEY`. Everything else is free and needs no key.

## Decision board

`opt crypto` opens on one ranked list. Each candidate has a verdict, why now, its edge after fees, what ends it, and every
pre-mortem flag (`✗` hard fail, `!` warning). `--all` adds what was passed on and the detailed tables.

- **PASS** if any check fails: slippage over 5 bps for its own size (top five book levels), spread over 10 bps, under $10M traded in
  24h, predicted funding below 80% of current (carry), a fade or a correlated trade against a strong Bitcoin trend, a failed test, a
  macro block, or any account limit.
- **WATCH** if there are only warnings. A check that cannot be made is a warning, never an all-clear.
- **ACTIONABLE** needs no flags **and** a registered test at Lead or better. No playbook has that today, so an empty board is the
  normal result. It is not a reason to loosen a limit.

Bitcoin's regime (`src/crypto/regime.py`) is *trend expansion* when 30-day volatility is above its 60th percentile and the 14-day move is
at least one standard deviation; *compressed* when volatility is below the 40th percentile and the move is smaller. Fades are
suppressed in the first and carry and squeezes are ranked up in the second.

## The six playbooks

| Playbook | Idea | Exit |
|---|---|---|
| Momentum | strongest and weakest coins per unit of volatility | 5 days or a 2.5 ATR stop |
| Funding carry | long spot, short the same amount of perp, collect funding | funding fades, or 21 days |
| Washout reversal | buy after open interest collapses and a closed 4h bar reclaims the break | 2R target, wick stop, or 2 days |
| Short squeeze | strong coins while crowded shorts pay to stay short | 2.2R target, 2 ATR stop, or 4 days |
| OI-compression squeeze | against a crowd (funding 2 sd from its 30-day mean) building 10% more open interest inside a 1.5 ATR range, if the book leans against it | stop beyond the 24h extreme, 2R target, or 3 days |
| Persistent carry | funding that is not fading and repays costs within 36 hours, at the leverage that keeps liquidation 20% away | funding fades, or 21 days |

Each carries a tier from its registered walk-forward test. **Dead** playbooks are blocked. **Speculative** means the
test could not separate the result from noise. **Lead** earns forward tracking. Nothing reaches **validated** from
history alone. Expected value uses the test's mean edge shrunk by its standard error, which is zero when the error is
larger than the edge.

Results so far: momentum, washout and squeeze are **dead**, carry is **speculative** (`docs/RESULT_CRYPTO_PLAYBOOKS_20261129.md`).
Persistent carry is **dead** and the OI-compression squeeze is **untested** (18 trades, too few to judge, and they lost):
`docs/RESULT_CRYPTO_MICROSTRUCTURE_SCANNER.md`.
Four simpler long/short rules were then tested on unspent 2020 to 2023 Binance history and all **failed**
(`docs/RESULT_CRYPTO_IDEAS_20261130.md`), so none of them is on the desk.

## Trade Lab (directional & leverage simulator)

Open **Trade lab** under Evaluate (or click **Trade Lab** on any coin, major, or signal) to test a leveraged idea before staging it. It is read-only and never touches the paper book, shadow book, or weekly call log.

- **Long vs. Short mirror.** Compares Long and Short at the same dollar risk, stop distance, R-multiple target, and holding period, showing asymmetric Hyperliquid liquidation room, funding carry flip (paying vs. earning), L2 slippage, and break-even drift side-by-side.
- **Three transparent probability models.** None is a forecast:
  1. **Empirical history**: sliding contiguous `1h` or `1d` OHLC windows (gaps skipped, stop beats target inside the same bar), plus a volatility-regime-matched slice.
  2. **Fat-tail Student-t Monte Carlo**: kurtosis-fitted $\nu$ with exact Brownian-bridge intra-step extremes, run at both zero drift and your view tilt (`drift %` and `vol multiplier`).
  3. **Deribit SVI options** (BTC, ETH, SOL when covered by listed expiries): risk-neutral Market $Q$ and view-tilted $P$ terminal odds, one-touch barrier odds, and 25-delta skew.
- **Required-edge inversion & Kelly curve.** Solves for the exact break-even win rate and zero-EV horizon price drift after fees, slippage, and signed funding, alongside exact log-utility Kelly sizing and 25-trade 20%-drawdown odds.
- **Survival frontier, vehicle switch, and BTC shock.** Clickable stop-distance × hold-time heatmap, risk-matched Perp vs. Long Option vs. Debit Vertical Spread comparison (BTC/ETH), and a 30-day BTC-beta stress test across your existing open positions plus the proposed trade.
- **Stage this plan.** Sends the exact simulated setup straight into the live-book gated manual ticket flow.

**Checked against history (2026-12-04).** The Trade Lab's fat-tail model holds the last 20 days' volatility constant.
On 312 weeks of BTC and ETH from 2020 to 2026, its 95% range held only 90% to 91% of weeks, and its touch odds were no
better than counting how often the same thing happened in the last four years. Read its tail numbers as too small and
use **7 Odds** for stop and liquidation odds (`docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md`).

## Odds: how far and how fast, never which way

Open **7 Odds** in the web cockpit (press `7`, or click **Odds** on BTC, ETH or SOL), or run
`opt crypto odds BTC --side long --leverage 5 --stop 42000 --target 50000` (all trade options are optional).

It answers questions that are hard to get anywhere else, in plain sentences first and tables after:

- **Range.** Where the price ends in 1 week out of 2, 4 out of 5 and 19 out of 20.
- **How wild it is now.** A typical day's move now against the usual, and how that ranks in the last four years. Big
  moves cluster, then fade, and the ranges widen and narrow with them.
- **Stops.** How far away a stop must be before ordinary swings hit it only 1 time in 5, and the chance your own stop is
  touched. A stop touched half the time is inside normal noise.
- **Leverage.** The chance of liquidation at 2x, 3x, 5x, 10x and 20x (Hyperliquid's own liquidation prices), and the
  highest leverage that keeps it under 1 in 20. It warns when liquidation would come before your stop.
- **Target against stop.** How often the target comes first, the stop comes first, or neither in time, next to the share
  that the distances alone imply. With no edge the average result is minus the fees and funding, and the screen says so.
- **The options market.** Whether Deribit prices a bigger or smaller week than the model, and its chance of touching your
  stop. Options usually price about 1.1x the model's range; much more means the market is unusually nervous.

**Direction is never forecast.** The paths have no drift, so the chance of an up week stays near 50%. The Coin call shows
the one tested lean.

**Why the numbers can be trusted, and how far.** The model is fixed in `docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md`:
four years of Bitstamp daily prices, a GARCH(1,1) volatility filter, and 20,000 paths built from the real past daily moves
scaled to today's volatility, with each day's high and low included. It was checked once, on 312 weeks of BTC and ETH from
2020 to 2026: the ranges held the share of weeks they claimed (50% band 52%, 80% band 81% and 80%, 95% band 95% and 93%),
and the touch odds beat counting history, by a small margin. When it said 30% to 40%, the touch happened 32% of the
time. Rare big moves happened a little more often than said. SOL was not part of the check. Only the 7-day horizon was
checked; other horizons use the same model, unchecked. A forward re-check on weeks from 2026-12-07 may be run on
2027-06-01.

## Levels: unified interactive cockpit, liquidations, GEX, session Odds and sweeps

Open **8 Levels** in the web cockpit (press `8`, or click **Levels** on BTC, ETH or SOL), or run `opt crypto levels BTC`
(`--no-map` skips the liquidation map). Any Hyperliquid coin works; touch chances cover BTC, ETH and SOL only.

The web cockpit opens with a **5-tile executive KPI bento bar** (active UTC session & 24h 20%-noise stop floor, Deribit GEX
regime & expiry pin countdown, Hyperliquid cohort divergence & HLP lean, intraday funding/basis flow status, and live actionable
sweeps/pullback state with a direct **Trade Lab** launch), plus a non-blocking **Sweep Radar** status pill that scans majors
in the background.

One unified interactive price ladder, to scale, with layer toggles (`Levels`, `HL Liqs`, `GEX Walls`, `Pain Zones`, `24h Range`,
`Sweeps`, `Book Walls`), hover HUD tooltips, and **click-to-inspect** stop analysis (clicking any level, wall, GEX marker, pain
zone, or liquidation cluster populates the **Stop & Level Inspector** with distance %, `4h`/`24h` wick-hit risk via
`/crypto/api/intraday-odds/<coin>`, implied max safe leverage at 3 stop-distances, and a 1-click **Test in Trade Lab** button):

- **Key highs and lows** from the daily chart: yesterday's, last week's and last month's high and low, swing highs and
  lows from the last 90 days, and equal highs or lows (two swings within a quarter of a day's range), all still
  unswept. Each shows the Odds model's chance of being touched this week. That chance is volatility only.
- **Hyperliquid's liquidations, cohorts & HLP vault.** Hyperliquid publishes every account's positions, so this is a count, not the guess other
  venues' heatmaps make. The desk reads 1,200 accounts from the public leaderboard (the 300 largest by equity and the 900 most
  active by weekly volume, about 45% of open interest) plus the HLP protocol vault and its child strategy sub-vaults in the background.
  That takes about four minutes and is repeated at most every 30 minutes. A **cluster** is a quarter-ATR slice holding at least 1%
  of the coin's open interest. Alongside liquidations, the **HL Positioning & Pain** card plots split Long-vs-Short tug-of-war bars for
  **whales (top 300)**, **active traders (top 900)**, and live **HLP vault inventory**, plus clickable **trapped underwater entry**
  pain-zone chips (breakeven supply/cover zones, all unchecked context). Binance and Bybit positions are invisible.
- **Order book walls** from the existing book analyzer: green bids, amber asks; hollow markers ("easy to pull") mean one
  to three orders, solid markers mean deeper multi-order shelves.
- **Intraday Sweep & Reclaim (`15m` / `1h`, FAILED its 2020-23 test; context only).** Watches completed `15m` and `1h` bars for a wick through an unswept
  daily level or Hyperliquid liquidation cluster followed by a close back inside within 1–3 bars, checking volume spikes,
  coin-denominated `oi_base` flushes, structural book shelves, and daily lean alignment. Tight stops sit beyond the sweep wick
  (max 8% stop, sized with exact Hyperliquid tiered liquidation safety and capped at 0.5% risk because intraday sweeps are untested).
  When active, the sweep entry, tight wick stop, and target bracket overlay directly onto the price ladder. Scan the majors quickly
  with `opt crypto sweeps` or **Scan majors for sweeps** on Levels.
- **Short-horizon session Odds (`4h`–`48h`, UNCHECKED).** Fits empirical UTC hour-of-day and weekend volatility seasonality
  plus an hourly EWMA filter on 30 days of `1h` candles (`src/crypto_desk/intraday_odds.py`, `opt crypto intraday-odds BTC`).
  Visualized with a 5-block 24h UTC Session Clock (`Asia · London · US Open · US PM · Late`), horizontal `4h`/`12h`/`24h`/`48h`
  range whisker bars with 20%-noise stop ticks, a shaded `24h` 50%/80% range overlay on the ladder, and a crimson-only `3x`/`5x`/`10x`/`20x`
  liquidation survival meter. Also attaches `4h`/`24h` wick stop-hit risk to intraday sweeps, Trade Lab setups, and clicked ladder levels.
  Move size only, never direction.
- **Deribit GEX & expiry pin (`BTC`, `ETH`, `SOL`, UNCHECKED).** Computes exact strike-level gross gamma, max pain, and
  upcoming Friday `08:00 UTC` expiry pin concentration from the live Deribit chain (`src/crypto_desk/deribit_gex.py`), alongside
  estimated net dealer GEX and gamma flip under the standard call-overwriting / put-buying assumption (stated plainly). Rendered
  as a diverging horizontal strike gamma profile chart (`+GEX` right, `-GEX` left, dashed `NOW` and `FLIP` markers) and overlaid
  directly onto the unified price ladder.
- **Intraday funding & basis trap radar (UNCHECKED).** Flags Hyperliquid funding acceleration vs. 24h baseline, cross-venue
  dislocation vs. Binance/Bybit, stretched spot-vs-perp basis, and late-leverage crowding while price stalls or pushes into a
  resting structural book shelf (`src/crypto_desk/micro_flow.py`), shown on both **Levels** and **Trade lab**.
- **The daily pullback plan.** Under the coin call's lean, the latest momentum leg (its 20-day extreme, set in the last 10 days,
  at least 3 ATR tall): a limit at the leg's midpoint, a stop a quarter ATR beyond where it started, the leg's extreme as
  the target, and a 7-day hold. Sits in the right-hand Action Stack alongside live sweeps and the Stop & Level Inspector, while
  the prose digest (*"What it says"*) and preregistration ledger (*"What was tested"*) fold cleanly into collapsible drawers
  with honesty badges (`LEAD`, `FAILED`, `UNTESTED`, `UNCHECKED`) always visible on their headers.

**What the tests found** (`docs/RESULT_CRYPTO_LEVELS_20261208.md`, Binance perps 2023-06 to 2024-04, run once):

- **Key highs and lows did not draw price.** They were touched as often as volatility alone says (+0.2 points, t 0.66, on
  35,000 levels), and once touched they did not turn price back more often than other prices did. Read them as where
  stops sit, not where price must go.
- **The long pullback passed, narrowly (LEAD):** +0.24 R a trade over 1,153 trades, t 2.37, positive at double costs.
  Almost all of it came in the November 2023 to March 2024 rally, and the stops were wide (median 21% from entry), so the
  position was small. It may give nothing in a flat or falling market, and it says nothing about tight-stop, high-leverage
  entries. Eligible daily long pullback signals are now logged forward by the nightly crypto task for a locked replication
  check reading on 2027-06-01 (`docs/PREREG_CRYPTO_PULLBACK_FORWARD_20261209.md`, counts only until then).
- **The short pullback failed.** Its plan is shown with risk capped at 0.5%.
- **Liquidation clusters are unchecked.** The day's first map per coin is stored for a forward check that reads on
  2027-06-01 (`docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md`); until then only counts are shown.

## Trade card: target before stop (Levels or the Coin page, `opt crypto card`)

The honest form of "which way" for a leveraged swing trade is **the chance the target is reached before the stop**.
With no lean, geometry alone sets it: stop / (stop + target) of trades that finish, so a 3R trade wins about 25% of the
time with no edge at all. Every number on the card is shown against that.

**Chart intervals & readability:** the Levels chart shows **1D, 1H, 15M and 5M** candles with a **Focus / All** zoom
switch (recent candles by default so wicks stay legible; pan or click **All** to see full loaded history). 1D and 1H
come with the screen; 15M (last 5 days) and 5M (last 2 days) are fetched from Hyperliquid only when you pick them, at
most once a minute. Lines are color-coded by what history measured — **green `DRAW`** for equal 1-hour highs/lows and
round numbers, **amber dashed `BREAKS`** for yesterday's high/low (stop caution), **crimson** exclusively for
Hyperliquid liquidation clusters — and collision-pruned so axis labels never stack. Your active Trade Card stop, target,
custom entry, and safe-leverage liquidation draw live on the chart (with an **Active Plan** ribbon above and a
**click-to-set** action bar directly underneath). The daily pullback plan stays off the chart unless toggled on.

**What the coin chart shows** (Levels, Coin page and the quick coin window; `src/price_chart_ui.py`, words in
`src/crypto_desk/ui/js_price_map.py`):

- Each marked price has its name, price and distance in a list at the right edge. The shape says what past tests found:
  a dot was reached more often than chance, a diamond gave way more often once touched, a ring made no measured
  difference, a square is where Hyperliquid positions are closed by force (that test is still running). An arrow is a
  price outside the view, at most two each way.
- The blue area after the last candle is the Odds model's range: half the time, and 4 times in 5. On 1D it covers 7 days,
  the length that passed its test for BTC and ETH; SOL's is labelled not tested. On 1H it covers 24 hours and is labelled
  not tested. 15M and 5M show none. It never says which way.
- The strong line is the 100-day average of finished days, the one the BTC and ETH trend rule uses. Volume sits in its own
  strip; a bright bar is at least twice the average of the 20 before it. The largest rise and fall are named.
- Candles already saved on the computer are drawn first, marked as saved prices, until the live ones arrive.

**Flow on the Levels screen:** the chart and the trade card sit side by side.

1. **Lines by evidence** lists nearby measured lines (`DRAW` first, then `BREAKS`, `NO DIFFERENCE`, and `UNTESTED`
   liquidation clusters), ranked by distance. Click **Stop** or **Target** on any line, or click any line or candle
   price directly on the chart and use **Set Stop / Set Target / Set Entry** in the bar below the chart (or press
   **Shift+S** / **Shift+T**). Setting both a stop and target draws them on the chart and computes the card right away.
2. **Check odds** shows: the geometry number; the session model's no-lean chances (target first, stop first, neither
   within the hold); the **break-even after fees** (fees and slippage counted in R, so a tight stop shows how much of the
   risk fees eat); the measured grade for the stop's line; the size at your risk (position as a multiple of the account,
   the most isolated leverage that keeps liquidation 3 stops away, and that liquidation price); and a one-line verdict.
3. **Log paper plan** stores the card in your journal; **Export JSON / CSV** downloads it; **Open in Trade Lab** keeps
   the deep dive.

Leverage is an output, not an input: risk 1% of the account with a 0.5% stop and the position is about 1.7 times the
account once fees are covered. Untested or failed setups keep the 0.5% risk cap.

**Labels to read the card by:** the session model's odds **failed** their 2020-2026 check (`docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md`):
its ranges are too narrow and small touch chances (stops, liquidations) came true two to three times as often as it
says. The card therefore leans on the geometry number and calls the model's odds rough. Equal-distance trades split
50/50 on history: no lean either way.

**What history measured about the lines** (`docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md`, 15-minute Binance data,
holdout July 2022 to May 2023, against random prices at the same distance in the same week):

- **Reached more often (good places for a target):** equal 1-hour highs/lows (+6.5 points within 24 hours), round
  numbers (+4.2) and the **estimated liquidation clusters** rebuilt from open interest (+3.5). LEAD, history only.
- **Not walls:** once touched, yesterday's high or low broke through by a quarter-ATR 5.7 points more often than other
  prices. A stop parked just beyond it is hit more often. No kind of line held price better than other prices.
- **No difference:** last week's highs/lows, 1-hour swings; and after liquidation cascades, nothing reliable over 4 hours.
- **The 15-minute sweep-and-reclaim scanner failed:** -0.28R a trade after costs (2020-22) and -0.30R on the holdout. It
  stays on screen as context, labelled FAILED, risk capped at 0.5%.

The card shows the stop line's and the target line's grades beside the odds. They never change the odds and never lift
the risk cap: a line that is reached more often is a better place for a target, not a trade that wins.

**Suggest plans** (button on the trade card, `opt crypto suggest BTC [--hold 72]`, `GET /crypto/api/suggest/<coin>`):
places a long and a short plan for you from what was measured, so you only choose the side:

- stop 0.5 daily ATR from the entry (a rule of thumb, untested);
- if yesterday's high or low sits just inside that stop, the stop moves a quarter ATR past it (those lines break more
  often once touched);
- target at the nearest equal 1-hour high/low or round number giving 1.5R to 6R (those are reached more often). Only the
  nearest round number on each side was measured, so farther ones are not used; with wide ATRs most targets will be
  equal highs/lows. When no measured line fits, that side says so instead of inventing a target.

Each suggestion is a full trade card; **Use** loads it into the card. Neither side is a forecast, neither has a measured
edge as a trade, and risk stays capped at 0.5%. Estimated liquidation clusters are not used live (they need Binance
open-interest history the desk does not stream).

**Plan journal** (`opt crypto plans`, `GET /crypto/api/plans`): open plans resolve from later 15-minute candles when the
desk is opened (limit entries wait for a fill; a candle reaching both levels counts as the stop; time exit at the hold).
After 20 resolved plans it shows your predicted target-first rates against what happened.

**Forward record:** every Hyperliquid liquidation-map read is now stored once (`liq_map_intraday`), separate from the
locked first-of-day forward study, for a later intraday forward check.

**Intraday history:** `opt crypto intraday-history download` fetches Binance 15-minute klines and 5-minute open interest
for ten coins from the free public archive (`data/crypto_intraday/`, about 430 MB). Open interest exists from 2020-09 for
BTC and from 2021-12 for the other nine.

## What is clear to trade

The web Desk tab answers it in one place: longs, shorts and no trade, ranked by tier and then by expected
value per dollar risked. Every blocked candidate shows its most decisive reason. "No trade" is a normal answer.

## Coin call: BTC, ETH or SOL

Pick one coin and get a lean, a size and an exit: the **Coin call** buttons on the web Desk tab (or any of the three coins'
own panels), or `opt crypto call BTC` (`opt crypto call` shows all three).

- **Lean.** Long if the 28-day return is positive and the last daily close is above its 100-day average; short if both are
  negative; otherwise **no lean**, which is a normal answer. Only completed daily bars count.
- **Size follows evidence.** A BTC or ETH long risks 1% of bankroll at the stop: the rule passed registered tests on Bitcoin
  2014 to 2019 and ETH 2016 to 2019. The two moved together then, so ETH's pass is partly the same evidence. Shorts lost
  slightly on Bitcoin and earned almost nothing on ETH, so a BTC or ETH short lean is shown as "no tested trade, stay in
  cash" with no size. SOL calls risk 0.5%. Nothing shows the edge
  survives today (`docs/RESULT_CRYPTO_BTC_TREND_20261130.md`, `docs/RESULT_CRYPTO_ETH_TREND_20261130.md`). You can lower the
  size, never raise it. It is halved when you already hold the same side in another of the three.
- **Exit.** A stop 2 ATR away, or 7 days. The card also gives the daily close that ends the lean.
- **Options odds.** What Deribit options charge for, not a forecast. They are usually near 50/50. "Unavailable" means the
  chain could not be read; they are never extended past the listed expiries.
- **Opening one on paper** needs a written reason, because no call has a proven edge.
- **Forward log.** One call per coin per week is stored on the first scan of Monday (UTC). Results stay unread until
  **2027-06-01** (moved from 2028-01-03 on 2026-12-16); only the count is shown.

## High risk (paper only)

Fixed $100 bets on volatile coins that can win a few times the stake or lose all of it. On the web Desk tab, in the
terminal app, or:

```
opt crypto high-risk                              # the list, with win, loss, chances and cost
opt crypto high-risk PUMP --side long --open      # open a listed bet
opt crypto close 12                               # close it early
```

- **The directions are unproven.** A coin up over seven days is listed long, down is listed short. No test supports
  that, and without an edge each bet is expected to lose its costs.
- At most three open, one per coin. Each closes at the target, at liquidation, or after 72 hours. There is no stop:
  the stake is the stop. Margin plus the entry fee equals the stake, so a bet can never lose more than $100.
- Leverage is the highest of 2x to 10x (and at most your leverage cap) that keeps the chance of liquidation within 72
  hours at or below 40%. That chance is the worse of the coin's own history and a model with 1.25 times its volatility.
- The target is three times as far away as liquidation (at most a 95% fall for a short). "Reach target" is how often
  past three-day windows got there first. It is often near 0%, so read "win" as the best case, not the likely one.
- A bet opens at what the live book charges, from a scan at most 30 minutes old. The 15-minute bar it opens in can
  liquidate it, even on a move just before the entry, but can never pay the target.
- Bets live in their own book: they never touch desk equity, heat, the daily loss limit, the results or the tax export.

## Gates

*Hard* gates protect the account and cannot be overridden, even on paper: liquidation too close, daily loss limit,
heat budget, exposure above 3x equity, a coin already held, or size below the venue minimum. *Soft* gates (no positive
expected value, dead playbook, macro block, thin book, stale signal) can be overridden on paper with a written reason
that is stored with the trade.

If the macro calendar cannot be read, size is halved. Missing data is never read as an all-clear.

## Paper rules

- A resting order fills only when price trades **through** it. Orders that never fill expire after four hours and are
  counted, so the fill rate is honest.
- A stop beats a target inside one bar. Gaps fill at the worse price. Stops pay taker fees and the slippage measured
  when the ticket was staged.
- Hourly funding is charged or credited print by print.
- A position with no price data waits; it is never expired, filled or closed on a guess.

## Forward sample

Every signal the scanners emit is logged by rule in a separate shadow book. Its results stay unread until
**2027-06-01** (`docs/PREREG_CRYPTO_PLAYBOOKS_20261129.md`); until then only counts are shown. Signals are only logged
when a scan runs, so install the recorder for an even sample:

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1              # record every 30 minutes
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1 -WithAlerts  # also send alerts
powershell -ExecutionPolicy Bypass -File scripts\install_crypto_task.ps1 -Uninstall
```

## Files

| Path | Contents |
|---|---|
| `data/crypto_profile.json` | settings and public addresses |
| `data/crypto_market.db` | candles, funding, open interest, walk-forward scoreboard |
| `data/crypto_paper.db` | desk and shadow paper books |
| `data/crypto_notify_state.json` | alert cooldowns |
| `src/crypto_desk/` | the engine (`live.py`), pricing, scanners, staging, paper book, wallet, web, TUI |

## Security

The web cockpit answers only to this machine's own address. Writes need a header another website cannot send, the page
loads nothing external, and it cannot be framed.
