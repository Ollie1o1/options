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

## Estimator note (2026-12-05, before the first origin)

Written before the first registered origin (2026-12-07) existed. It fixes details the registration left open; nothing
registered above changes.

- **Origin.** The first archived snapshot date of each ISO week that is an NYSE session (a weekend or holiday snapshot
  is not a session). It is logged once that session has passed, by the nightly research job.
- **Contract.** Among the expirations holding at least one put, the one nearest 35 calendar days (25 to 45), ties to
  the nearer date. Within that expiration only: puts with a bid above zero, an ask at or above the bid, an IV and a
  delta; the one nearest a delta of -0.25 by the archived delta, ties to the higher strike. If that expiration has
  none, there is no observation for the symbol that week (no fallback to another expiration).
- **Market odds.** `N(-d2)` with the archived IV and spot, calendar days / 365, zero rate and dividends.
- **History odds.** The registered model (`src/odds/equity_model.py`, 10,000 paths, its own seed per symbol and
  origin) on stored sessions up to and including the origin; the horizon is the NYSE sessions after the origin up to
  the expiration. If the origin session is not stored, the observation waits up to 14 days for it, then is logged
  with no history odds. Single stocks: past reactions are SEC 8-K item 2.02 filings whose reaction date is on or before
  the origin; the coming report is the archive's own earnings date as observed on the origin night, placed on the
  first session on or after it, as the live screen does. Funds (the check's ETF list plus GDX, XLC, XLRE) have none.
  A stock whose SEC history cannot be fetched that night waits for a later night.
- **Frozen log.** Stated odds are written once to `data/pop_forward_log.jsonl` and never recomputed, so later price
  adjustments cannot move them.
- **Read.** `read()` refuses before 2027-06-01. Outcomes are the archived spot on the expiration date against the
  strike; no archived snapshot that day means missing. Scored on observations with an outcome and both odds: average
  stated against share below, with a 95% interval resampling whole origin weeks (10,000 resamples), Brier of each and
  their difference with the same interval, ten-point reliability buckets; for all, funds and stocks separately.
- **Counts any time:** `python -m src.odds.pop_forward counts`.

## Amendment 2026-12-16: sequential reads

`screener-pop-forward`: joins the two-week reads before its first possible tested look; no read after 2027-06-01. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
