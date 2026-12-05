# Do the stock and ETF odds come true? — REGISTRATION

**Frozen 2026-12-04, before any return, range or touch was computed for this question.** Only dates, ticker coverage,
the earnings-timing field and one company's SEC filing dates were looked at. Paper only; nothing here can authorize real
money.

## What is being tested, and what is not

The stock-side Odds (Decision Hub Evaluate, `opt odds`) give probabilities of **how far and how fast** a stock or ETF
moves: the range of its close after a week or a month, and the chance a price level is touched (a stop, a short strike,
a spread's breakeven). They do **not** forecast direction: the paths have no drift. The question is whether those
probabilities come true at the rate they state, and whether they beat counting how often the same thing happened in the
same history. It is the stock-side twin of `docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md`, which passed.

This is not an edge test. `data/equity_ohlcv.db` has been read by direction studies (pullbacks, breakouts, the sector
sleeve); this test reads only move sizes and touches under a model fixed below. Closes are split and dividend adjusted,
which is fine for percentage moves; nothing here compares a stored close with an option strike.

## Model (fixed; the same code the screen uses)

`src/odds/equity_model.py`, reusing the registered crypto engine (`src/crypto_desk/odds_model.py`: `fit_garch`,
filtered historical simulation, Brownian-bridge daily extremes). Per symbol and origin:

1. **History.** The 1,000 most recent sessions before the origin in `data/equity_ohlcv.db` (close, high, low).
   Log close-to-close returns between consecutive stored sessions. At least 500 returns, else no forecast.
2. **Earnings (single stocks only).** A reaction session is the session of an SEC 8-K item 2.02 filing accepted before
   16:00 New York time, or the next session if accepted at or after 16:00. Reaction-session returns are dropped from the
   GARCH fit and the residual pool (the variance recursion skips them).
3. **Volatility and shocks.** As the crypto model: zero-mean GARCH(1,1) with variance targeting, Gaussian likelihood,
   bounds `0 <= a <= 0.5`, `0 <= b <= 0.999`, `a + b <= 0.999`, start (0.08, 0.90), fallback (0.10, 0.85); standardised
   residuals demeaned and rescaled, drawn with replacement; zero drift in log price; bridge highs and lows each session.
4. **Earnings jump.** If a reaction session falls inside the horizon (the filing date is known by the origin for the
   live screen; in this test the actual filing date is used, which knows the timing but not the outcome), that session's
   return is drawn from the stock's own last 12 reaction returns before the origin, each with a random sign. Fewer than
   4 past reactions: no jump, a normal draw (counted). The variance is not updated on the jump session.
5. **Paths.** 10,000 per forecast in this test (the screen uses 20,000), fixed seed per symbol and origin.

## Data and origins

- **Universe A (ETFs, primary):** SPY, QQQ, IWM, DIA, MDY, XLB, XLE, XLF, XLI, XLK, XLP, XLU, XLV, XLY, GLD, SLV, TLT,
  IEF, HYG, LQD, EFA, EEM, VNQ, SMH, XBI, KRE, XOP, USO, UNG (29, each with data from 2007 or earlier). No earnings step.
- **Universe B (single stocks):** the 60 tickers outside Universe A with the largest median daily dollar volume
  (close x volume) in calendar 2015 among those with stored sessions from 2012-01-03 or earlier and an SEC CIK. Earnings
  dates from SEC 8-K item 2.02 filings 2013 onward, fetched once at the run and saved with the download date.
- **Horizons:** H5 = 5 sessions, origins at every Friday's close (the last stored session of each week).
  H21 = 21 sessions, origins at every fifth such Friday, so no two windows of a symbol overlap.
- **Periods:** A from the first Friday of 2016; B from the first Friday of 2018. Both to the last origin whose horizon
  is complete in the stored data.
- An origin is skipped when the symbol has a session missing inside the horizon (more than 4 calendar days between
  consecutive sessions) or too little history (counted).

## Events

- **Range:** the horizon's last close lies inside the model's central 50%, 80% and 95% bands.
- **Touch:** the horizon's highs reach `P0 x (1 + k)` or its lows reach `P0 x (1 - k)`, `P0` the origin close;
  k = 2.5%, 5%, 10% for H5 and 5%, 10%, 20% for H21 (six events each).

**History count (B0).** In the same 1,000 sessions before the origin, every window of the same length: the share in
which each touch happened, and the empirical quantiles of the window return for the bands.

## Pass rule, per universe and horizon

Forecasts on the same date are correlated, so every interval resamples **whole origin dates** (10,000 resamples, seed
20261204).

1. **Calibrated ranges.** For each band, `|coverage - nominal| <= 2.5 x SE`, SE the date-resampled standard error of
   the coverage.
2. **Better than history counting.** Brier skill against B0, summed over the six touch events, with its 95% interval
   above 0.

A universe passes when both horizons pass. A and B each get a verdict. One run; no change afterwards.

**Power.** About 570 dates x 29 ETFs at H5 and 114 dates at H21; about 460 dates x 60 stocks at H5 and 92 at H21. With
strong same-date correlation the effective size is closer to the number of dates. A model right in spirit but slightly
off can fail, especially at H21.

## Reported, not part of the rule

- **Stocks in earnings weeks and other weeks separately** (B, H5): coverage and skill.
- **Earnings-day moves:** on each reaction session inside a B H5 window, the forecast chance of a reaction move beyond
  5% and 10% either way (from the stock's last 12 reactions) against what happened; reliability buckets.
- **Constant 20-day volatility** (what the Decision Hub's scenarios use today): lognormal with no drift, the driftless
  barrier formula for touches. Its coverage and skill.
- **The options market, SPY only:** VIX (FRED `VIXCLS`, the close before the origin) as the volatility of a driftless
  lognormal over the horizon. Its coverage and skill, and its 80% range width against the model's.
- **A whole basket's bad week:** an equal-weight basket of the A ETFs available at each H5 origin. The basket's
  5th-percentile week from a joint simulation (each member's own GARCH filter, the same historical date's residuals drawn
  for every member, the earliest common 1,000 sessions), against the share of weeks the basket fell further (should be
  5%). Also the share for the naive sum of each member's own 5th percentile.
- Reliability tables, fallback fits, skipped origins, the count of earnings windows without enough past reactions.

## Effect on the desk (fixed now)

- **PASS** for a universe: its odds say they were checked on 2016 (or 2018) to 2026 weeks and months and show the
  reliability numbers. ETFs use A's verdict; single stocks use B's.
- **FAIL:** the odds say they failed this check and how, to treat them as rough. The model is not changed after seeing
  the result; a change would be a new question.
- Bad-week sizing and the earnings-gap line use the same model and carry the same label; the basket figure is labelled
  descriptive.
- Either way: no direction is forecast, no pick tier or size rule changes, and nothing here can authorize real money.

## Forward re-check

Weeks and months starting 2026-12-07 or later are fresh. On 2027-06-01 the same estimator may be run on them as a
descriptive re-check, never used to tune the model.

**Estimator:** `src/odds/equity_study.py` (`opt odds validate`).
**Result:** `docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md`.

## Pre-run data note (2026-12-04, committed before the estimator ran)

Dates, ticker selection, filing counts and coverage only; no return, range or touch was computed.

- Stored sessions through 2026-12-02. VIX from FRED: 9,331 days.
- Universe A: 29 ETFs; 16,472 weekly and 3,277 monthly origins before skips.
- Universe B by the registered rule: AAPL, AMZN, NFLX, MSFT, GOOGL, GOOG, BAC, TSLA, GE, GILD, BKNG, INTC, XOM, JPM, C,
  DIS, BIDU, BIIB, WFC, JNJ, CMCSA, MU, QCOM, V, PFE, CSCO, CVX, PG, ORCL, SLB, BRK-B, WMT, BA, MCD, HAL, AAL, HD, MRK, T,
  DAL, GS, KO, AMGN, IBM, UNP, GM, REGN, UNH, VZ, AXP, MA, EBAY, RTX, CAT, AIG, SBUX, DD, CVS, MDT, UAL. 27,840 weekly
  and 5,580 monthly origins before skips. GOOGL and GOOG are two share classes of one company; the rule admits both and
  they are kept.
- SEC 8-K item 2.02 filings from 2013: median 57 per stock. BIDU (a foreign filer) and XOM have fewer than 8, so their
  earnings sessions are neither dropped nor drawn as jumps; they are counted as stocks without earnings data. Nothing
  was changed.
- The estimator was first run only on synthetic prices (tests), not on this data.
