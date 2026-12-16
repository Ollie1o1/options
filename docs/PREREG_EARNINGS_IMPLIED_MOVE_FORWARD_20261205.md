# Do underpriced earnings straddles exceed their implied moves more often? — PREREGISTRATION

**Registered:** 2026-12-05
**Study ID:** `earnings-implied-move-forward`
**Status:** LOCKED until **2027-06-01**
**Estimator:** `src/odds/earnings_move_forward.py` (`record` nightly, `read` locked until 2027-06-01)
**Data window:** Forward origins starting **2026-12-07** through **2027-05-31** (unread; Dolt 2020–2026 option history was already spent by `earnings-and-bear-call`).

## Question

When options price a smaller earnings move than a stock's own trailing 12 reports (`implied_move_pct < hist_median_pct`), does the realized post-earnings move exceed the implied move more often than when options price at or above the trailing median?

## Data & Point-in-Time Rules

1. **Implied move (`implied_move_pct`):** From nightly archived chains (`data/chain_archive.db`, `chain_snapshots` + `archive_earnings`), taking the first archived NYSE session `1..5` calendar days before `earnings_date`. Select the nearest expiration on or after `earnings_date` (within 21 calendar days), then the ATM strike nearest `spot` with valid two-sided quotes (`bid > 0`, `ask >= bid`) on both call and put. `implied_move_pct = (call_mid + put_mid) / spot`. Missing or one-sided chains are skipped, never interpolated.
2. **Historical median (`hist_median_pct`):** Trailing 12 SEC 8-K item 2.02 reaction moves (`src/odds/earnings.py`, `data/equity_ohlcv.db`) strictly at or before the origin date. Requires at least 4 past reactions.
3. **Realized move (read on/after 2027-06-01 only):** Absolute close-to-close return from the origin session to the first session strictly after `earnings_date` (covering both BMO and AMC reaction sessions).
4. **No leakage:** `record` writes immutable rows keyed by `(symbol, earnings_date)` to `data/earnings_move_forward_log.jsonl`. `read` raises `ReadLocked` before `2027-06-01`.

## Pass / Fail Rule

Compute the difference in exceedance rate (`P(realized > implied | underpriced) - P(realized > implied | priced_at_or_above)`) with a 10,000-draw earnings-date-clustered bootstrap 95% CI (`BOOT_SEED = 20261205`).

- **PASS:** 95% CI lower bound `> 0` with at least 25 resolved events in each arm.
- **Effect on the desk:** Display-only `[UNCHECKED]` until 2027-06-01. If PASS, upgrades the earnings-move warning label to `CHECKED`; never changes directional picks or sizes automatically.

## Amendment 2026-12-16: sequential reads

`earnings-implied-move-forward`: read every two weeks under its pass bar from 2026-12-16. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
