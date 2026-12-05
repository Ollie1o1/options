# Do the crypto odds come true? — REGISTRATION

**Frozen 2026-12-04, before any 2020 to 2026 price history was downloaded for this question.** The data source was probed
once for its first available dates and its latest bar. Paper only; nothing here can authorize real money.

## What is being tested, and what is not

The Odds screen (`opt crypto odds`, web desk) gives probabilities of **how far and how fast** BTC, ETH and SOL move: the
range of next week's close, and the chance a price level is touched (a stop, a target, a liquidation). It does **not**
forecast direction: its paths have no drift, so the chance of an up week stays near 50%.

The question is whether those probabilities come true at the rate they state, and whether they beat simply counting how
often the same thing happened in recent history. This is not a test of an edge. Bitcoin's and ETH's direction from 2020 to
2026 has been seen by earlier studies; this test reads only move sizes and touches, under a model fixed below before the
run, with nothing chosen afterwards.

## Model (fixed; the same code the screen uses)

`src/crypto_desk/odds_model.py`. For each forecast origin:

1. **History.** Bitstamp USD daily candles (UTC). Log close-to-close returns of the 1,460 most recent completed days before
   the origin; a return spanning a missing day is dropped. At least 730 returns are required, otherwise no forecast.
2. **Volatility.** GARCH(1,1) with zero mean and variance targeting: `s2[t] = w + a*r[t-1]^2 + b*s2[t-1]`,
   `w = (1 - a - b) * mean(r^2)`, `s2` started at `mean(r^2)`. `a` and `b` maximise the Gaussian likelihood with
   `0 <= a <= 0.5`, `0 <= b <= 0.999`, `a + b <= 0.999`, starting from (0.08, 0.90). If the optimiser fails, `a = 0.10`,
   `b = 0.85` (counted and reported).
3. **Shocks.** Standardised residuals `r[t] / s[t]`, demeaned and rescaled to unit variance, drawn with replacement
   (filtered historical simulation). Real crashes and quiet stretches stay in the draw; nothing is assumed normal.
4. **Paths.** 20,000 paths, a fixed seed per coin and origin. Day `d`: `r = s[d] * z`, then
   `s2[d+1] = w + a*r^2 + b*s2[d]`, starting from the one-day-ahead forecast. Zero drift in log price.
5. **Within the day.** Each day's high and low are drawn from the exact Brownian-bridge extremes between that day's two
   closes with variance `s2[d]`: `(x0 + x1 ± sqrt((x1 - x0)^2 - 2*s2[d]*ln U)) / 2`, independent uniforms.

## Data and forecast origins

- Bitstamp `btcusd` from 2014-01-01 and `ethusd` from 2017-08-16 (its first bar), daily, fetched once at the run and saved
  under `data/odds_study/` with the download date. A bar with zero volume counts as missing.
- Origins: every Monday 00:00 UTC from 2020-01-06 to the last Monday whose seven days are complete before the download.
- **Kept unread:** an origin whose seven days touch 2023-06-01..2024-04-26 (the crypto-ideas holdout) is not evaluated.
  Model fits for later origins still use those prices as history; nothing from that window is tallied or printed.
- An origin with a missing bar in its seven days is skipped and counted.
- Start price `P0` is the close of the day before the origin.

## Events at each origin (7-day horizon)

- **Range:** the seventh day's close lies inside the model's central 50%, 80% and 95% bands.
- **Touch:** the seven daily highs reach `P0 x (1 + k)`, or the lows reach `P0 x (1 - k)`, for k = 5%, 10%, 20% (six
  events). These are the distances of typical stops and of liquidation at roughly 5x to 20x.

**History count (the "guessing" baseline, B0).** From the same 1,460 days before the origin, every 7-day window (one per
start day, completed before the origin): the share of windows in which each touch event happened, and the empirical
quantiles of the 7-day return for the bands.

## Pass rule, per coin (BTC and ETH)

1. **Calibrated ranges.** For each band, `|coverage - nominal| <= 2.5 x sqrt(nominal x (1 - nominal) / n)`, with `n` the
   evaluated origins.
2. **Better than history counting.** Brier skill of the model against B0, summed over the six touch events:
   `1 - BS_model / BS_B0`. The 95% interval from 10,000 bootstrap resamples of origins (seed 20261204) must lie above 0.

PASS for a coin needs both. One run; no change afterwards.

**Power.** About 311 evaluated weeks per coin. The tolerances are then about ±7 points on the 50% band, ±6 on the 80% band
and ±3 on the 95% band; an error twice the tolerance is found with high probability. Touch events within a week are
correlated, so the bootstrap resamples whole weeks. A model that is right in spirit but slightly off can fail, and a
FAIL can mean the history baseline is already good.

## Reported, not part of the rule

- Reliability table: model probabilities in ten-point buckets against how often the event happened, both coins pooled.
- **B1, the Trade Lab's volatility assumption:** constant volatility equal to the 20-day realised volatility, Student-t
  shocks with degrees of freedom from the kurtosis of the last 259 returns (`fit_student_t_df`), 2-hour steps with the
  same bridge extremes, as in `trade_lab._build_mc_shocks`. Its coverage and Brier skill against B0.
- **B2, the options market:** Deribit DVOL (from 2021-03-24) as the 7-day volatility of a driftless lognormal, with the
  driftless barrier formula for touches. Its coverage and skill, and how much wider its range is than the model's.
- SOL: Bitstamp `solusd`, the same model, origins with at least 730 days of history; descriptive only.
- Fits that fell back to the default parameters; skipped origins.

## Effect on the desk (fixed now)

- **PASS** for a coin: the Odds screen says the odds were checked on 2020 to 2026 weeks and shows the reliability numbers.
- **FAIL** for a coin: the screen says the odds failed this check and how (too narrow or too wide), and to treat them as
  rough. The screen keeps this model either way; switching models after seeing the result would be a new question.
- Either way: no direction is forecast, no pick tier or size changes, and nothing here can authorize real money.

## Forward re-check

Weeks starting 2026-12-07 or later are fresh. On 2027-06-01 the same estimator may be run on them (about 25 weeks per
coin) as a descriptive re-check, never used to tune the model.

**Estimator:** `src/crypto_desk/odds_study.py` (`opt crypto validate-odds`).
**Result:** `docs/RESULT_CRYPTO_ODDS_CALIBRATION_20261204.md`.

## Pre-run data note (2026-12-04, committed before the estimator ran)

Dates, volumes and bar consistency only; no return, range or touch was computed. Downloaded 2026-12-05 UTC; the last
complete bar is 2026-12-04, so the last origin is 2026-11-23.

- BTC: 4,718 of 4,721 days from 2014-01-01; 2015-01-06 to 2015-01-08 missing (the known exchange outage), outside every
  fit window used here. 312 origins evaluable, 48 held out.
- ETH: 3,398 of 3,398 days from 2017-08-16. 312 origins evaluable, 48 held out.
- SOL: 1,565 of 1,570 days from 2022-08-18; 2022-08-19 to 2022-08-23 missing. Origins before its data count as missing
  bars; those with under 730 days of history give no forecast. Descriptive only, as registered.
- DVOL BTC and ETH: 2,082 days from 2021-03-24, no gaps.
- No bar has a high below its open or close, or a low above them. Nothing was changed.
- The estimator was first run on synthetic GARCH prices only (not this data), to check the rule can be passed: a model
  matching the process passed it in three of three runs.
