# Do the 4-hour to 7-day session odds come true? — REGISTRATION

**Frozen 2026-12-10, before any return, range or touch was computed from the intraday history.** The Binance archive
was downloaded for this question and the next one (`docs/PREREG_CRYPTO_INTRADAY_LEVELS_20261210.md`); only file counts
and gap counts were read. Paper only; nothing here can authorize real money.

## What is being tested, and what is not

The Levels screen and the new plan card use the session odds model (`src/crypto_desk/intraday_odds.py`) for **how far
and how fast** a coin moves over hours to a week: range bands, the chance a stop or target is touched, and the chance
the target is reached before the stop when price has no lean. Its paths have no drift. It is labelled UNCHECKED today.

The question is whether its probabilities come true at the rate they state, and whether they beat counting the same
thing in the recent past. This is not a test of an edge or of direction.

## Model (fixed; the code the screen runs)

`intraday_odds.fit_intraday` on the completed hourly bars of the 30 days before the origin (the live lookback,
`INTRADAY_ODDS_LOOKBACK_DAYS = 30`), then `intraday_odds.simulate` with 8,000 paths, horizon 168 hours, seed
`seed_for(coin, origin_ms)`. Hour-of-day and weekend seasonality, a deseasonalized hourly EWMA (lambda 0.94),
demeaned unit-variance residuals drawn with replacement, Brownian-bridge highs and lows inside each hour. No setting is
changed for this test.

## Data

- Binance USDT perpetuals, 15-minute klines from the public archive (`src/crypto_desk/binance_intraday.py`), turned into
  hourly bars; an hour missing any of its four bars is missing. Nothing is filled.
- **Primary:** BTC and ETH. **Reported only:** SOL, XRP, DOGE, BNB, ADA, LINK, AVAX, LTC.

## Origins

- One a day, at UTC hour `(5 x d) mod 24` on day `d` counted from 2020-11-01 (so every hour of the day is an origin
  about once every 24 days and sessions are covered evenly).
- From 2020-11-01 to 2022-06-23, and from 2023-07-01 to 2026-11-23 (the last origin whose 168 hours end before
  2026-12-01).
- **Kept unread:** no origin whose 168 hours touch 2022-07-01..2023-05-31, and no origin whose 30-day fit window does.
  That window is the sealed holdout of the intraday levels study; nothing from it is tallied, printed or fitted here.
- An origin needs at least 169 hourly bars in its fit window; a horizon is evaluated only when all of its hours are
  present. Skips are counted.
- `P0` is the close of the hour ending at the origin.

## Events (per origin and horizon H in 4, 12, 24, 48, 72, 168 hours)

- **Range:** the close H hours later lies inside the model's central 50%, 80% and 95% bands.
- **Touch:** the hourly highs within H reach `P0 x (1 + k)`, or the lows reach `P0 x (1 - k)`; six events per horizon:

| H | 4 | 12 | 24 | 48 | 72 | 168 |
|---|---|---|---|---|---|---|
| k | 0.5, 1, 2% | 1, 2, 3% | 1, 2, 4% | 2, 4, 6% | 2, 4, 8% | 3, 6, 12% |

**History count (B0, the "guessing" baseline).** From the same 30 days of hourly bars: every H-hour window that starts
on an hour and ends before the origin; the share of windows in which each touch event happened, and the empirical
quantiles of the H-hour log return for the bands.

## Pass rule, per coin (BTC and ETH), at the 24-hour and 72-hour horizons

1. **Calibrated ranges.** For each band at H = 24 and H = 72 (six checks):
   `|coverage - nominal| <= 2.5 x sqrt(nominal x (1 - nominal) / n_eff)`, with `n_eff = n x min(1, 24 / H)` (origins are
   daily, so 72-hour outcomes overlap).
2. **Better than counting.** Brier skill `1 - BS_model / BS_B0`, summed over the twelve touch events at H = 24 and 72.
   The 95% interval from 10,000 bootstrap resamples of whole UTC weeks of origins (seed 20261210) must lie above 0.

PASS for a coin needs both. **Reading:** VALIDATED for move size and touch at 1 to 3 days if BTC and ETH both pass
(the label the 7-day Odds earned); otherwise FAILED for the coins that fail, stating whether the bands were too narrow
or too wide. One run; no change afterwards.

**Power.** About 1,690 origins a coin. Tolerances are then about ±3.0 points on the 50% band, ±2.4 on the 80% band and
±1.3 on the 95% band at 24 hours, and about 1.7 times those at 72 hours. A 30-day fit may be too short to meet these;
then the model fails and the screen says so.

## Reported, not part of the rule

- The 4, 12, 48 and 168-hour horizons: coverage and skill.
- Reliability table: model touch probabilities in ten-point buckets against outcomes, BTC and ETH pooled.
- **Target before stop (what the plan card shows):** at H = 24 with (stop, target) = (-1%, +3%), (-2%, +2%), (-3%, +1%)
  and at H = 72 with (-2%, +6%), (-4%, +4%), (-6%, +2%), for longs and the mirrored shorts: the model's chance the
  target comes first, the geometry's `stop / (stop + target)`, and how often it happened; Brier of model and geometry.
- Coverage by the UTC session of the origin.
- The eight other coins under the same rule, descriptive only.

## Effect on the desk (fixed now)

- **VALIDATED:** the plan card and the Levels screen's session odds say the odds were checked on 2020 to 2026 history
  (with the window kept unread) and show the 24h and 72h coverage; the plan card's no-lean numbers carry that label.
- **FAILED:** they say the odds failed this check and how; the plan card still shows them, labelled as a rough model, and
  leans on the geometry number. The model is not changed after seeing the result; a new model would be a new question.
- Either way no direction is forecast, nothing is ranked or sized up, and nothing can authorize real money.

## Forward re-check

Origins from 2026-12-07 are fresh. On 2027-06-01 the same estimator may be run on them as a descriptive re-check, never
used to tune the model.

**Estimator:** `src/crypto_desk/session_odds_study.py` (`opt crypto validate-session-odds`, then `--run` once).
**Result:** `docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md`.

## Implementation conventions (fixed before any run)

- **First simulated hour.** `simulate` takes the seasonality of step 0 from the hour after `now`'s hour. At an origin on
  the hour, the first outcome hour *is* the origin's hour, so the paths are simulated from `origin - 1 ms` (fit still
  uses every bar completed by the origin). This makes hour h of the paths use hour h's seasonality. The live screen,
  called mid-hour, already lines up this way.
- **Target before stop.** An hour whose high reaches the upper price and whose low reaches the lower one counts half to
  each (the order inside the hour is unknown); the model breaks the same ties 50/50.
- **B0's reference** for each window is the close of the hour before it, as `P0` is for the model.
- The sealed window's hourly bars are dropped before the estimator sees the data (`opt crypto validate-session-odds`).
- Runs on all ten coins in one pass; the report is `reports/crypto_session_odds_<time>.json`.

## Pre-run data note (2026-12-10, committed before the estimator ran)

Counts and dates only. Binance 15-minute klines are complete from 2020-09-01 to 2026-11-30 for BTC, ETH, ADA, BNB, DOGE
and LINK; AVAX starts 2020-09-23 and SOL 2020-09-14; SOL, LTC and XRP lack 2022-02-26..28 and 2022-04-01..02. Origins
whose fit window or outcome hours fall in those gaps are skipped and counted. The estimator was run on synthetic data
only (a constant-volatility random walk), where its 80% band covered close to 80%.
