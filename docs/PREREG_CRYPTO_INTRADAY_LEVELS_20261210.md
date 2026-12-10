# How does price behave around intraday lines, sweeps and liquidation cascades? — REGISTRATION

**Frozen 2026-12-10, before any price, return, touch or open-interest value from the windows below was computed.**
Read so far: file and gap counts of the Binance download. Paper only; nothing here can authorize real money.

## Why

The user wants to trade like leveraged swing traders: see the important lines, know which kinds matter, set a target
and a stop, and time the entry on 15-minute bars. The desk draws many lines (previous day and week highs and lows,
1-hour swings, equal highs and lows, round numbers, liquidation clusters) and a 15-minute sweep-and-reclaim scanner,
all untested. The daily version of the key highs and lows was tested on 2023-06..2024-04 and found no draw and no hold
(`crypto-levels`). This study asks the same at 15-minute resolution, adds an **estimated liquidation map** rebuilt from
open interest (the real Hyperliquid map has no history), tests the sweep scanner's rule, and asks what follows a
liquidation cascade. Its readings fill the desk's report cards (`src/crypto_desk/report_cards.py`).

## Data

Binance USDT perpetuals BTC, ETH, SOL, XRP, DOGE, BNB, ADA, LINK, AVAX, LTC: 15-minute klines and 5-minute metrics
(open interest in coins) from the public archive (`binance_intraday.py`). A missing bar or metrics row stays missing.

- **Discovery:** origins and signals 2020-10-01 to 2022-06-30 (bars from 2020-09-01 as inputs only).
- **Holdout:** origins and signals 2022-07-01 to 2023-05-31; outcomes end by 2023-05-31 23:45 UTC. Bars from 2022-05-01
  are inputs only (warm-up for lines, ATR and the estimated map). **Read once**, after discovery, under the frozen rules.
- Nothing from 2023-06-01 on is used. The session-odds check (`PREREG_CRYPTO_SESSION_ODDS_20261210.md`) never tallies
  this holdout.
- Earlier reads of these dates: Binance **daily** bars 2020-03..2023-04 were read by `crypto-ideas` for trend,
  funding-fade, new-listing and blow-off rules. No intraday level, sweep or cascade question was asked of any window.
  The Hyperliquid 4-hour OI washout reversal (`crypto-playbooks`, 2024-06..2026-11) failed; H4 is its 15-minute cousin
  on earlier, unread intraday data.

## Shared definitions

- **Daily ATR:** mean true range of the 14 completed UTC days before the moment (days built from complete 96-bar days).
- **Lines** at a moment: `intraday_levels.intraday_lines` (previous day and week highs and lows, confirmed 1-hour swings
  of the last 7 days, equal 1h highs and lows within 0.1 daily ATR, the round numbers above and below, estimated
  liquidation clusters), computed on the hour from bars completed by then and used for the four 15-minute bars of that
  hour.
- **Estimated liquidation map** (`est_liq.py`, fixed, not tuned): per 15-minute bar, liquidations first, then the
  change in open interest (coins, at the bar close's latest metrics row no older than 15 minutes) valued at the bar's
  VWAP, split long/short by the bar's taker buy share bounded to 0.3..0.7, across 10x/25x/50x/100x with weights
  0.35/0.35/0.20/0.10, maintenance 0.5%, a fall in open interest beyond the liquidated amount closing the rest
  proportionally, inventory older than 30 days dropped. **Clusters:** quarter-ATR bins holding at least 4% of the
  estimated inventory. Started at the first bar of the loaded data.
- **Placebo lines:** at each moment, prices at 0.25, 0.50, ..., 3.00 daily ATR above and below the price, skipping
  any within 0.1 daily ATR of a real line.
- **Weeks:** Monday-to-Sunday UTC. Every statistic below is a weekly mean with t = mean / (sd / sqrt(weeks)).
- **Line kinds** for H1 and H2: `day_hl`, `week_hl`, `swing_1h`, `equal_1h`, `round`, `est_liq`.

## H1 — Touch: are lines touched within 24 hours more often than volatility alone says?

- **Origins:** every 4 hours on the hour (00, 04, ..., 20 UTC).
- **Model:** the session odds model (`intraday_odds.fit_intraday` on the 30 days of hourly bars before the origin,
  `simulate` from origin - 1 ms, 4,000 paths, seed `seed_for(coin, origin)`); a line's model chance is the share of
  paths whose 24-hour high (low) reaches it.
- **Instances:** every line and placebo line with model chance between 0.05 and 0.95.
- **Outcome:** touched within the next 96 bars (a high at or above a line above the price, a low at or below a line
  beneath it). **Excess** = touched - model chance.
- **Statistic, per kind:** cells (week, side, model chance in tenths). D_week = mean over cells holding both lines of
  the kind and placebos of [mean excess of lines - mean excess of placebos], weighted by the kind's lines.
- **Reading:** DRAW if the mean is at least +0.03 and t at least the threshold; REPEL if at most -0.03 and t at most
  minus the threshold; otherwise NO DIFFERENCE.

## H2 — Hold or break: once touched, do lines turn price back more often than other prices?

- **Instances:** the H1 lines and placebos that were touched. u = 0.25 daily ATR at the origin.
- **Outcome:** from the touching bar on, does price go u back to the side it came from before going u through the
  line, within 24 hours of the touch? If the touching bar itself trades u through, it is a break. A bar reaching both is
  half each. Neither within 24 hours: left out (counted).
- **Statistic, per kind:** the same cells and weights as H1, on the rejection rate.
- **Reading:** HOLDS if at least +0.05 and t at least the threshold; BREAKS if at most -0.05 and t at most minus it;
  otherwise NO DIFFERENCE.

## H3 — Sweep and reclaim: does the scanner's rule earn after costs?

The core of `sweeps.detect_sweeps` on 15-minute bars, run forward bar by bar:

- **Signal:** bar i pierces a line beneath the price (its low at least 0.08 intraday ATR below the line, intraday ATR =
  mean true range of the 14 bars before i), by at most 2 daily ATR, having approached from above (bar i's open and bar
  i-1's close above the line), and a close back above the line on bar i..i+3 (the reclaim bar j). Lines above the price
  mirrored for shorts. Lines: all kinds except round numbers (the scanner uses key levels and liquidation clusters).
- **Entry:** the close of bar j. **Stop:** the extreme of bars i..j less 0.15 intraday ATR (mirrored). The stop must be
  0.15% to 8% from entry. **Target:** the nearest opposite line offering 2R to 6R, else 2.5R.
- **Exit:** from bar j+1, in order within a bar: stop first if a bar reaches both; then target; otherwise the close of
  bar j+192 (48 hours). An open at or beyond the stop exits at the open.
- One position per coin at a time; a signal while a position is open is skipped.
- **Costs:** per side 6 bps if the coin's trailing 30-day mean daily quote volume is at least $100M, 10 bps if at
  least $20M, else 20 bps; a stop exit adds 5 bps of slippage. The 2x stress doubles all of it. Funding is not charged
  (holds are at most 48 hours; stated in the result).
- **Result per trade in R** (1R = entry to stop): (side x price change - costs) / stop distance.
- **Statistic:** the weekly sum of R, every week of the window counted (empty weeks are zero).
- **Reading:** LEAD if at least 30 trades, the weekly mean positive at 1x and 2x costs, and t at least the threshold;
  FAILED otherwise (INSUFFICIENT under 30 trades).
- **Reported, cannot change the reading:** the same rule on placebo lines (mean R per trade, lines minus placebos);
  longs and shorts; by line kind; by whether an estimated liquidation cluster lay between the line and the sweep's
  extreme.

## H4 — Cascade: after a forced-flow bar, does price keep going or snap back?

- **Event:** a 15-minute bar whose open interest (coins) falls at least 1.5% over the bar, whose |log return| is at
  least 3 times the standard deviation of 15-minute returns over the 7 days before it, and whose volume is at least
  3 times the median of those 7 days. After an event the coin takes no new event for 16 bars.
- **Outcome:** the log return from the event bar's close over the next 16 bars (4 hours), signed by the event bar's
  direction (positive = continuation), divided by (that 7-day standard deviation x 4).
- **Statistic:** weekly mean of the outcome over events (weeks without events left out).
- **Reading:** CONTINUATION if at least +0.10 and t at least the threshold; REVERSAL if at most -0.10 and t at most
  minus the threshold; otherwise NO DIFFERENCE.

## Discovery, carrying forward, and the holdout

- Discovery computes all fourteen candidate statistics: H1 and H2 for each of the six kinds, H3, H4.
- **Carry rule (mechanical):** a candidate goes to the holdout if its discovery |t| is at least 2.0 (H3: t at least 2.0
  and mean positive). If more than eight qualify, the eight largest |t| go. The direction found in discovery is the one
  tested in the holdout. **No parameter above may change between discovery and holdout.**
- **Holdout threshold:** one-sided, 5% split over the m carried candidates (Bonferroni): t at least
  `Phi^-1(1 - 0.05 / m)` (1.64 for one, 2.24 for four, 2.50 for eight), with the effect-size bars above.
- A pre-holdout note listing the carried candidates is committed before the holdout run.

## Grades for the desk (fixed now)

- Carried and passed in the holdout: **LEAD** (history only), with the holdout effect and its approximate 95% range.
- Carried and failed, or not carried: **NO DIFFERENCE** for H1, H2, H4; **FAILED** for H3.
- The report cards show these grades; the plan card leans on the geometry for every kind that is not LEAD, and untested
  or failed setups keep the 0.5% risk cap. A LEAD never lifts the cap above the profile's risk, and nothing here is
  shown as direction for a single trade.

## Power and known biases

About 91 discovery weeks and 48 holdout weeks. In the holdout, t = 2.24 needs a weekly mean of about a third of its
weekly standard deviation. Touch and rejection statistics average hundreds of instances a week, so effects of 3 and 5
points are visible if weekly noise is modest; H3 and H4 rely on fewer events and can miss real but small effects.
The author knows the broad story of these years (the 2021 peaks, the May 2022 and November 2022 crashes). H1 and H2
compare against same-week placebos so market direction cancels; H3 and H4 are read per window and reported by side.
The estimated liquidation map is a model of positioning, not a count; a NO DIFFERENCE for it says the model's clusters
did not matter, not that real liquidations do not.

**Estimator:** `src/crypto_desk/intraday_levels_study.py` (`opt crypto validate-intraday-levels --phase discovery|holdout`,
then `--run` once per phase).
**Result:** `docs/RESULT_CRYPTO_INTRADAY_LEVELS_20261210.md`.

## Pre-run data note and conventions (2026-12-10, committed before either phase ran)

Counts and dates only; no price, return or open-interest value was computed.

- **Open interest history:** BTC from 2020-09-01; the nine other coins only from **2021-12-01** (Binance's archive has no
  earlier metrics for them). So in discovery the estimated liquidation lines and H4 cascades come from BTC for the
  whole window and from the other coins for its last seven months; the holdout has all ten throughout. Before a coin's
  first metrics row its estimated map is empty and it can have no cascade. Nothing is filled.
- **Missing 15-minute bars:** SOL, LTC and XRP lack 2022-02-26..28 and 2022-04-01..02 (480 bars each). Origins, touches,
  trades and cascades whose bars would cross these gaps are skipped or end at the gap.
- AVAX trades from 2020-09-23 and SOL from 2020-09-14; their lines, ATR and model start when their own history allows.

Conventions fixed in the estimator and its tests (`src/crypto_desk/intraday_levels_study.py`) before any run:

- Lines and placebos are computed on the hour only when the bar ending at that hour exists; the day's ATR must exist.
- H1: the 96 bars after the origin must be consecutive, or the origin is skipped. H2: the touching bar can only count as
  a break (its low or high on the other side may have come before the touch), and the 24 hours after the touch end at a
  gap.
- H3: one signal per bar, nearest line first; within an hour a line is spent once any bar trades beyond it; lines and
  placebo lines run as two separate books, one position each. A position still open when the phase's data ends is closed
  at the last bar's close (time exit). The cost tier uses the trailing mean of up to 30 complete days' quote volume.
- H4: the 16-bar pause after an event applies even when the event's outcome is missing (and the event is then not
  counted).
- Every phase loads only bars that close by its own end: discovery never sees a holdout bar.

## Pre-holdout note (2026-12-10, committed after discovery and before the holdout ran)

Discovery was run once (`reports/crypto_intraday_levels_discovery_20261210T150723.json`, 92 weeks, ten coins). Carried by
the registered rule (|t| at least 2.0, the eight largest, direction as found):

| Candidate | Direction tested in the holdout | Discovery mean | Discovery t |
|---|---|---|---|
| `h2:equal_1h` | BREAKS (rejection below placebos) | -0.087 | -9.64 |
| `h1:est_liq` | DRAW (touched more than placebos) | +0.034 | +9.10 |
| `h2:day_hl` | BREAKS | -0.087 | -7.99 |
| `h1:equal_1h` | DRAW | +0.036 | +6.33 |
| `h1:round` | DRAW | +0.027 | +5.08 |
| `h2:round` | BREAKS | -0.049 | -4.89 |
| `h2:swing_1h` | BREAKS | -0.036 | -4.33 |
| `h2:week_hl` | BREAKS | -0.104 | -4.05 |

Not carried: `h1:week_hl` (t +3.83), `h1:day_hl` (+2.88) and `h1:swing_1h` (+2.76) qualified but fell outside the eight
largest; `h2:est_liq` (t -1.98) did not qualify; **H3 sweep and reclaim** had a negative mean (-0.28 R a trade over
13,544 trades, weekly t -12.7) and is FAILED; **H4 cascades** (t -1.76) did not qualify.

**Holdout threshold:** m = 8, so t at least 2.50 in the discovered direction, with the registered effect bars (3 points
for H1, 5 points for H2). Nothing else changes. Discovery readings at its own bar are not results; only the holdout
reads the carried candidates.
