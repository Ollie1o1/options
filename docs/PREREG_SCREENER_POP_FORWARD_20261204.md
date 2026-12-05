# Are the screener's market-implied odds calibrated? — FORWARD REGISTRATION

**Frozen 2026-12-04, before any outcome exists.** The archive it reads (`data/chain_archive.db`, nightly since
2026-11-25) holds quotes only; no expiry inside the sample has happened. Paper only.

## Question

The options screener shows PoP and PoT from option prices (market-implied). Those are prices, not forecasts, and no one
has checked how often they come true. The history-based Odds model (`src/odds/equity_model.py`) has been checked on past
data (ETFs passed; single stocks failed narrowly at one week). This study asks, on fresh weeks only: how often do
short puts finish in the money, against what each one said?

## Sample (fixed)

- **Origins:** the first archived snapshot session of each ISO week from 2026-12-07 (Monday) on, one per symbol.
- **Contract:** for every archived symbol, the put closest to a delta of -0.25 (ties: the higher strike) at the archived
  expiration closest to 35 calendar days (25 to 45 allowed; none: no observation), with a two-sided quote and an IV.
- **Market odds:** `N(-d2)` from that contract's own IV, the archived spot and the days to expiration (zero rate and
  dividends), the screener's style of probability of finishing below the strike.
- **History odds:** the registered model on the symbol's stored sessions up to the origin, the share of paths finishing
  below `strike / spot` at the expiry session (earnings handled as registered for single stocks).
- **Outcome:** finished below the strike when the archived spot on the expiration date is below the strike. If that
  session was not archived (the computer was off), the observation is missing and stays missing; nothing is filled,
  and a stored adjusted close is never compared with a strike.

## Reading (2027-06-01, not before)

Counts only until then. At the read, for each method: average stated probability against the share that finished
below, with a 95% interval resampling whole origin weeks; Brier scores of both and their difference with the same
interval; reliability in ten-point buckets. About 20 weekly origins and 1,000 observations are expected; with weeks
this correlated the interval is wide, so the read is **descriptive**: it can label the screener's odds as running high
or low, never promote anything. A result can only change the labels in `configs/probability_labels.json`.

**Estimator:** written before the read date in `src/odds/pop_forward.py`; it may not be run on outcomes before 2027-06-01.
