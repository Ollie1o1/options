# Do key highs and lows draw price, and do pullbacks toward them pay, on unread crypto history? — REGISTRATION

**Frozen 2026-12-08, before any holdout price was read.** Read so far from the window: symbol counts and date coverage
only (279 symbols trade in it; 107 have two years of history before it and trade through it). No price, return or level
dated 2023-06-01 or later has been looked at. Paper only; nothing here can authorize real money.

## Why

The user trades intraweek from the daily chart: key highs and lows and liquidation levels as the prices the market is
"drawn" to, entering on momentum pullbacks. Three of those claims can be checked on history. Liquidation levels and the
order book cannot (no free history of either); they are registered forward in
`docs/PREREG_CRYPTO_LIQ_MAP_FORWARD_20261208.md`.

## Data

Binance USDT perpetuals, daily bars and 8-hourly funding, in `data/crypto_archive.db`, with the crypto-ideas symbol filter
(stablecoins and index contracts excluded) and its conventions (a zero-volume bar is a day without trading).

- **Window:** origins and signals 2023-06-01 to 2024-04-26; outcomes use bars through 2024-05-31.
- Bars before 2023-06-01 are used only as inputs (levels lookback, lean, the Odds model's fit), never as outcomes.
- This is the crypto-ideas holdout. It was never read because all four of those rules failed discovery, and it is the
  last unread crypto window before 2024-06-13. **This study spends it.** One run.
- **Eligible on day t:** trailing 30-day mean dollar volume at least $5M over 30 bars, at least 120 completed bars, and
  the last 100 bars all present (for the lean).

## Definitions (`src/crypto_desk/levels.py`, the same code the desk's Levels screen runs)

- **ATR:** mean true range of the last 14 completed days.
- **Swing high** at day i: its high is above the highs of the 2 days before and at least the highs of the 2 days after
  (so it is known 2 days later). Swing low mirrored. Only swings in the last 90 completed days count.
- **Period levels:** the previous UTC day's, previous UTC week's (Monday to Sunday) and previous calendar month's high
  and low.
- **Unswept:** no later completed bar traded beyond it (a high above a swing high, a low below a swing low).
- **Equal highs (lows):** two or more unswept swing highs (lows) within 0.25 ATR of each other; the level is the highest
  (lowest) of them.
- **Zone:** unswept levels on the same side of the price and within 0.25 ATR of each other are merged; the zone sits at
  the member furthest from the price and keeps every member's tag.
- **Draw:** an unswept zone between 0.25 and 6 ATR from the price.
- **Lean:** the coin call rule (`coin_call.lean`): long when the 28-day return and the gap to the 100-day average are both
  positive, short when both are negative, otherwise none.

## H1 — Draws: are unswept highs and lows touched more often than volatility alone says?

- **Origins:** every Monday 00:00 UTC from 2023-06-05 to 2024-04-22 (47 weeks), from bars through the Sunday; the price
  is the Sunday close. A coin needs every one of the next 7 days to trade, or it is left out that week.
- **Model:** the registered Odds model (`odds_model`, GARCH(1,1) filtered historical simulation, 20,000 paths, seed
  `seed_for(symbol, origin)`), fitted on the coin's own Binance closes in the 1460 days before the origin; at least 730
  returns, or the coin is left out that week.
- **Instances:** every draw. **Controls:** points 0.5, 1.0, ..., 6.0 ATR above and below the price, skipping any within
  0.25 ATR of an unswept zone.
- **Outcome:** touched within the 7 days (a high at or above a level above the price, a low at or below one beneath it).
  **Excess** = touched (0 or 1) minus the model's touch probability.
- **Statistic:** cells are (week, side, model probability in tenths). For each week, D = the mean over cells holding both
  draws and controls of [mean excess of the draws minus mean excess of the controls], weighted by the number of draws.
  H1 = the mean of D over weeks; t = mean / (sd / sqrt(weeks)).
- **Reading:** **DRAW** if the mean is at least +0.03 and t at least 2.24; **REPEL** if at most -0.03 and t at most -2.24;
  otherwise **NO DIFFERENCE**.
- **Reported, cannot change the reading:** the same statistic by tag (swing, equal highs/lows, day, week, month), by
  side, and by whether the draw is in the direction of the lean, against it, or there is no lean.

The controls sit in the same week and the same model probability band, so a market-wide rally (which lifts every touch
above the price) cancels instead of passing for a draw.

## H1b — Hold on touch: do key highs and lows turn price back more often than other prices?

Among touched draws and controls: **rejected** = the first day that touches the level closes back on the side it came
from. Same cells and weighting as H1, on rejection rates instead of excess. **HOLDS** if the mean difference is at least
+0.05 and t at least 2.24; **BREAKS** if at most -0.05 and t at most -2.24; otherwise **NO DIFFERENCE**.

## H2 — Momentum pullback to the middle of the latest leg, targeting the leg's extreme

Signals at the close of day t on eligible coins, longs only under a long lean and shorts only under a short lean.

**Long.** The leg high H is the highest high of the last 20 completed days, set no more than 9 days ago (day i_h). The leg
low L is the lowest low from 20 days before i_h through i_h. Requires H - L of at least 3 ATR and a close above the entry
E = H - 0.5 (H - L). One order per leg, and none while the coin has a live order or position.

- **Order:** buy limit at E, live for days t+1 to t+3. It fills on the first day whose low is below E, at the lower of E
  and that day's open.
- **Stop** S = L - 0.25 ATR. **Target** = H (the draw).
- **On the fill day only the stop can trigger**, at the lower of S and the open. **Later days, in order:** an open at or
  below S exits at the open; a low at or below S exits at S; an open at or above H exits at the open; a high at or above
  H exits at H. Otherwise the position exits at the close of the 7th day after the fill day. A missing day ends it at
  the last close.

**Short.** Mirrored: the leg low within 9 days, the leg high from 20 days before it, a sell limit at the midpoint that
fills when a high is above it, the stop 0.25 ATR above the leg high, the target the leg low.

**Costs.** Per side 6 bps if the trailing 30-day mean volume is at least $100M, 10 bps if at least $20M, else 20 bps; a
stop exit adds 25 bps. Funding prints after the fill day's open through the exit are charged or credited in full on entry
notional. The 2x stress doubles the trading costs, not the funding.

**Result per trade in R** (1R = the distance from fill to stop): (side x price change - costs + funding) / stop distance,
all in bps of the fill price.

**Statistic per side:** the weekly sum of R over trades filled in each Monday-to-Sunday week, every week from the first
to the last week of the window counted (weeks with none are zero). t = mean / (sd / sqrt(weeks)).

**Reading per side:** **LEAD** if at least 30 trades, the weekly mean positive at 1x and 2x costs, and t at least 2.24.
**SPECULATIVE** if the mean is positive at 1x but the rest fails. **FAILED** otherwise; **INSUFFICIENT** under 30 trades.
Nothing reaches VALIDATED from history.

**Reported, cannot change the reading:** the subset whose entry lies within 0.5 ATR of a level (any swing or period level
formed before the leg started, swept or not), and the same rule with no lean filter.

## Multiple testing and power

Four readings (H1, H1b, H2 long, H2 short) at one-sided 5% each after Bonferroni: t of 2.24. With 47 weeks, t = 2.24 needs
a weekly mean of about a third of its standard deviation. For H2 that is an annual Sharpe near 2.4, so FAILED can mean
"too small to see in eleven months". For H1, D averages hundreds of draws a week, so a 3-point excess is visible if
weekly D varies by less than about 9 points.

## Known biases

The author knows the window's broad story (a rally from late 2023, US spot ETFs in January 2024). Long leans dominate it,
which favours H2 longs through drift alone; that is why H2 is read per side and H1 against same-week controls. Each
threshold above was written before any of the window's prices was read and is common practice, not fitted.

## Effect on the desk

- The Levels screen ships either way, as context.
- **H1** decides one sentence on it: DRAW gives "unswept highs and lows were touched N points more often than volatility
  alone says (2023-24 check)". Otherwise the screen says they were not touched more often than volatility alone says.
- **H1b** decides whether a level may be called support or resistance (HOLDS) or only a price where stops sit.
- **H2** decides the pullback plan's tier per side. LEAD can be shown as a paper idea with its label; otherwise the plan is
  shown with its failed or untested label and is never ranked.

**Estimator:** `src/crypto_desk/levels_study.py` (`opt crypto validate-levels`, then `--run` once).
**Result:** `docs/RESULT_CRYPTO_LEVELS_20261208.md`.

## Pre-run note (2026-12-08, committed before the estimator ran)

Definitions, dates, costs and thresholds are unchanged. Conventions the text above left open, fixed in the estimator and
its tests before any holdout price was read:

- **Leg ties:** when the 20-day extreme is set on more than one day, the most recent day is the leg's extreme.
- **One order or position per coin:** a coin with an unfilled order takes no new signal until the day after the order's
  third day; a coin with a position takes none until the day after its exit.
- **Funding window:** prints after 00:00 UTC of the fill day, through 00:00 of the exit day for an exit at the open, 12:00
  for a stop or target inside a day, and the end of the day for an exit at the close (time exits and missing days).
- **Mondays:** the 47 origins are every Monday from 2023-06-05 to 2024-04-22. **H2 weeks:** every Monday-to-Sunday week
  from the one holding 2023-06-01 to the one holding 2024-04-29 (the last day an order can fill).
- **No-lean variant (reported only):** the long leg is checked before the short leg on the same day.
- The run uses `opt crypto validate-levels --run --db data/crypto_archive.db`; its JSON report goes to `reports/`.
