# Odds: how far and how fast, never which way

The Odds give probabilities of **how far and how fast** a stock, ETF or coin moves: the range a price will probably end
in, the chance a stop, strike or liquidation level gets touched, a 1-in-20 bad week, and what that means for a trade.
They never forecast direction: the paths have no drift, so the chance of finishing higher stays near 50%. Every number
says whether it was checked against what happened.

## Where to find them

| What | Where |
|---|---|
| A stock or ETF, shares or a credit spread | `opt odds stock SPY --expiry 2027-01-15 --bull-put 650/630 --credit 2.10`; `--side long --stop 700 --target 760` for shares; `--days 30` for a horizon |
| The same inside a trade idea | Decision Hub, **2 Evaluate My Idea**: the **History odds** section, beside the market's odds, with "How far to trust these numbers" |
| What an option must do to pay for itself in 1 to 3 days | Decision Hub, **3 Evaluate My Idea**: **What this trade needs to pay for itself**. The share-price move that covers the spread, fees and time decay, the chance of closing past it, and the same exposure in shares. Needs a real option quote |
| A coin, with leverage | Crypto desk tab **7 Odds**, or `opt crypto odds BTC --side long --leverage 5 --stop 42000` (see `docs/CRYPTO_DESK.md`) |
| How wild markets are now | The line under the Decision Hub and crypto desk headers, or `opt odds weather` |
| Your whole book's bad week | `opt odds book` (holdings the desk knows) or `opt odds book --holding SPY=5000 --holding QQQ=3000` |
| Which probabilities can be trusted | `opt odds labels` (all of them, CHECKED / FAILED CHECK / UNCHECKED / DESCRIPTIVE) |

## What each answer means

- **Range.** Where the price ends in 1 case out of 2, 4 out of 5 and 19 out of 20.
- **Volatility now.** A typical day's move now against the usual one, and how today ranks among the last four years.
  Big moves cluster, then fade; the ranges widen and narrow with them.
- **Stops.** The distance ordinary swings reach about 1 time in 5. A closer stop mostly pays to be shaken out. Your own
  stop's chance of being touched; "inside normal noise" when it is 40% or more.
- **Bad week and size.** 1 week in 20 the price falls at least this much. With your risk budget (`data/tfsa_profile.json`,
  `risk_budget_usd`) the screen gives the largest position that loses no more than the budget in such a week.
- **Credit spreads.** The chance the short strike is touched before expiry, that it finishes past the short strike, past
  the breakeven (a loss) and past the long strike (the maximum loss). Strikes are measured from the option chain's own
  price, never from the stored adjusted closes.
- **Earnings.** When a report falls inside the window, its move is drawn from the stock's own last 12 reports (SEC 8-K
  item 2.02 filing times decide the reaction session). The screen gives the median and largest past move and warns that
  a stop fills at the opening price after a gap.
- **The options market.** Where a chain is available, what options charge for the same move. Options usually price more
  movement than happens (about 1.3x for SPY, 1.1x for BTC in the checks): a lower number here is what option sellers are
  paid for, and whether that survives costs and fills is what the O1 fill test measures.
- **Whole book.** The joint 1-in-20 week of your holdings (equities, ETFs, and `BTC`/`ETH`/`SOL`), with each one's
  shocks drawn from the same past days so they move together as they did, plus a stressed-regime comparison using the
  top quartile of volatile days. Adding up each holding's own bad week overstates a diversified book.
- **Event & microstructure warnings.** Display-only flags for macro releases (FOMC/CPI/NFP — tested on 1994–2015
  SPY/QQQ/IWM in `docs/RESULT_MACRO_DAYS_ODDS_20261205.md`, not promoted to range scaling), earnings implied vs. past
  moves, unusual headline volume, ex-dividend/PDUFA/material SEC 8-K filings, sector bellwether earnings, chain-derived
  IV term inversion / implied borrow / dealer GEX, and crypto crowding / thin-book / Deribit surface / stablecoin-peg
  alerts. Every untested warning is labelled `UNCHECKED` or `CONTEXT` in `opt odds labels`.

## How far to trust them

| | Status | Evidence |
|---|---|---|
| Crypto Odds, BTC and ETH | CHECKED | 312 weeks each, 2020-2026 (`docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md`) |
| ETF Odds, 1 week and 1 month | CHECKED | 29 ETFs, 2016-2026 (`docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md`) |
| ETF Odds, 1 to 3 sessions | FAILED CHECK | 16 ETFs, 1997-2015 (`docs/RESULT_ODDS_SHORT_HORIZON_20261221.md`). The ranges held (51/80/95% at 1 session) and touch odds beat history counting, but chances of reaching a level of about 45% and up came true 7 to 19 points less often than stated. The cost check hides reaching chances of 40% and up. |
| Single-stock Odds | FAILED CHECK, narrowly | At 1 week the ranges held 47/77/94% against 50/80/95%; they still beat history counting and the old 20-day volatility method, and passed at 1 month. Rare moves come a little more often than shown. |
| Whole-book bad week | DESCRIPTIVE | An ETF basket's joint bad week was breached 4.0% of weeks (5% claimed) |
| Screener PoP/PoT, market odds, coin-call option odds | UNCHECKED | Prices, not forecasts. A forward check of the screener's odds is read on 2027-06-01; the nightly research job logs its odds, `python -m src.odds.pop_forward counts` shows how many |
| Crypto Trade Lab paths, Decision Hub 20-day-volatility scenarios | FAILED CHECK | They understate big moves (95% ranges held 90-93%) |

Only the horizons in the checks (7 days for crypto; 5 and 21 sessions for stocks; 1 to 3 sessions for ETFs, which failed) were checked; other horizons use the
same model and say so. Both checks can be re-run on fresh weeks on 2027-06-01. Nothing here changes a pick tier or a
size rule, and nothing can authorize real money.

## The model, briefly

Four years of daily prices (1,460 days for crypto from Bitstamp, 1,000 sessions for stocks from `data/equity_ohlcv.db`).
A GARCH(1,1) filter measures how volatile each day was compared with its recent past. The simulation then replays real
past daily shocks, rescaled to today's volatility, 20,000 times, including each day's high and low. That keeps real
crashes and quiet spells in the draw and lets volatility fade back toward normal over the horizon. Registered before
testing: `docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md`, `docs/PREREG_EQUITY_ODDS_CALIBRATION_20261204.md`.
