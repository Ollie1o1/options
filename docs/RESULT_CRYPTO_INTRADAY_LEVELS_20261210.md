# How does price behave around intraday lines, sweeps and liquidation cascades? — RESULT

**Run 2026-12-10 under `docs/PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md`: discovery once
(`reports/crypto_intraday_levels_discovery_20261210T150723.json`), pre-holdout note committed (97e2e20), holdout once
(`reports/crypto_intraday_levels_holdout_20261210T180241.json`).** Binance USDT perps BTC, ETH, SOL, XRP, DOGE, BNB, ADA,
LINK, AVAX, LTC, 15-minute bars. Discovery 2020-10..2022-06 (92 weeks), holdout 2022-07..2023-05 (49 weeks). Paper only.

## Reading: LEAD for three kinds of line as targets and one as a stop warning; sweep and reclaim FAILED

Effects are percentage points against **placebo prices at the same distance in the same week** (so the market's
direction and the volatility model's narrowness cancel). Holdout threshold: t at least 2.50 one-sided (eight carried
candidates), with the registered effect bars (3 points for touches, 5 for holds).

| Candidate (carried) | Discovery | Holdout mean [approx. 95%] | Holdout t | Reading |
|---|---|---|---|---|
| Touch: equal 1h highs / lows | +3.6, t 6.3 | **+6.45** [+4.94, +7.96] | 8.36 | **DRAW (LEAD)** |
| Touch: round numbers | +2.7, t 5.1 | **+4.18** [+2.99, +5.38] | 6.88 | **DRAW (LEAD)** |
| Touch: estimated liquidation clusters | +3.4, t 9.1 | **+3.47** [+2.73, +4.20] | 9.21 | **DRAW (LEAD)** |
| Hold: previous day high / low | -8.7, t -8.0 | **-5.70** [-8.70, -2.71] | -3.73 | **BREAKS (LEAD)** |
| Hold: equal 1h highs / lows | -8.7, t -9.6 | -4.28 [-7.31, -1.26] | -2.78 | NO DIFFERENCE (under the 5-point bar) |
| Hold: round numbers | -4.9, t -4.9 | -3.84 [-6.54, -1.14] | -2.79 | NO DIFFERENCE (under the 5-point bar) |
| Hold: 1h swings | -3.6, t -4.3 | -1.97 [-4.35, +0.42] | -1.61 | NO DIFFERENCE |
| Hold: previous week high / low | -10.4, t -4.1 | -6.96 [-14.65, +0.73] | -1.77 | NO DIFFERENCE |

Not carried (NO DIFFERENCE by rule): touches of previous day, week and 1h swing lines (t 2.9, 3.8 and 2.8 in discovery,
outside the eight largest), hold of estimated clusters (t -2.0). **H3 sweep and reclaim: FAILED** (negative in discovery).
**H4 cascades: NO DIFFERENCE** (t -1.8 in discovery).

What the readings mean, plainly:

- **Some lines are reached more often than other prices.** Over the next 24 hours, price reached equal 1-hour highs and
  lows about 6 points more often than a random price at the same distance, round numbers about 4 points more often, and the **estimated liquidation clusters** (rebuilt from open interest) about 3.5 points more
  often. This is the "liquidity draws price" idea, measured: real, small, and about *where targets sit*, not about which
  way the market goes overall.
- **Yesterday's high and low are not walls.** Once touched, price went a quarter of a day's range *through* them about
  6 points more often than through other prices. A stop parked just beyond yesterday's high or low is hit more often,
  not less. Equal highs/lows and round numbers lean the same way in both windows but did not clear the bar.
- **Nothing here held price better than other prices.** No line kind "held" once touched.

## H3 — sweep and reclaim (the screen's scanner rule): FAILED

| | Trades | R a trade after costs | Win rate | Weekly t |
|---|---|---|---|---|
| Discovery, lines | 13,544 | **-0.28** | 22.7% | -12.7 |
| Discovery, placebo lines | 5,430 | -0.18 | 23.6% | |
| Holdout, lines (reported) | 7,813 | **-0.30** | 23.6% | -11.5 |
| Holdout, placebo lines (reported) | 2,045 | -0.25 | | |

Longs and shorts both lose (holdout -0.28 and -0.32 R a trade). Every line kind loses; sweeps near an estimated
liquidation cluster lose more (discovery -0.34 vs -0.22). The median stop was 0.92% from entry in discovery and 0.70% in
the holdout, so fees and slippage alone cost about 0.15R a trade (half the loss); and the hold results above say these
lines tend to break rather than reverse, so fading a wick through them is the wrong side. Funding was not charged; it would not rescue a -0.3R rule.

## H4 — after liquidation cascades: NO DIFFERENCE

527 events in discovery (mean -0.18 sigma over the next 4 hours, t -1.76; down-flushes alone -0.31, t -2.37, reported
only) and 874 in the holdout (reported: -0.07, t -0.78). No reliable follow-through or snap-back over 4 hours.

## Reported context

- Every kind of line, and the placebos, were touched more often than the session-odds model said (placebos 27.6% vs
  25.0% in the holdout), which matches the session-odds result: that model is too narrow
  (`docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md`). The line-versus-placebo comparison cancels it.
- Open interest for the nine non-BTC coins starts 2021-12-01, so in discovery the estimated clusters and cascades come
  mostly from BTC; the holdout has all ten throughout.
- The author knew the broad story of these years; the same-week placebo design is what keeps that from passing as an
  effect.

## Effect on the desk (as registered)

- Report cards (`src/crypto_desk/report_cards.py`): equal 1h highs/lows, round numbers and estimated liquidation clusters
  **LEAD (touch)**; previous day high/low **LEAD (breaks)**; previous week and 1h swings **NO DIFFERENCE**; sweep and
  reclaim **FAILED**; cascades **NO DIFFERENCE**.
- The trade card shows the stop line's and the target line's cards beside the odds. They never change the odds, never
  count as a trade edge and never lift the 0.5% risk cap: a line that is reached more often is a better *place* for a
  target, not a trade that wins.
- The 15-minute sweep scanner stays on screen as context, labelled FAILED, risk capped at 0.5%.
- Nothing reaches VALIDATED from history. A forward check of the LEAD findings can be registered on data from 2026-12
  on; the Hyperliquid map reads now logged intraday (`liq_map_intraday`) are the measured-positions version of the
  estimated clusters.

**Data now spent:** Binance 15-minute klines and 5-minute open interest of the ten coins, 2020-09..2023-05, for intraday
line, sweep and cascade rules.
