# Preregistration: Option-Implied Short Borrow & Non-Earnings Skew/Term Velocity (Forward)

- **Study ID:** `chain-borrow-skew-velocity-forward`
- **Registered:** `2026-12-28`
- **Status:** `LOCKED` until `2027-06-01` (two-week sequential looks under `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`)
- **Logger & Estimator:** `src/odds/skew_velocity_forward.py` (`data/skew_velocity_forward.jsonl`)
- **Universe:** All 150 symbols archived nightly in `data/chain_archive.db` (`EXPANDED_CHAIN_UNIVERSE`)

## 1. Hypotheses

Using strictly zero-network nightly snapshots from `data/chain_archive.db` (dividend-adjusted from `data/equity_ohlcv.db::ohlcv_evidence`, with earnings inside 35 days excluded from velocity triggers):

1. **Arm H1 (Volatility / Tail Risk — `HTB_IMPLIED_BORROW` or `TERM_INVERT_NON_EARNINGS`):**
   Do flagged snapshots experience a higher 5-session realized `|return|` breach rate above the 20-day realized-vol 80% band than unflagged snapshots on the same dates (`ΔBreach80 > 0`)?
2. **Arm H2 (Directional Skew Surge — `CALL_SKEW_SURGE` vs `PUT_SMIRK_SURGE`):**
   Do non-earnings `CALL_SKEW_SURGE` flags outperform `PUT_SMIRK_SURGE` / unflagged peers over the next 5 and 20 sessions net of 10 bps/side share friction?

## 2. Sampling & Sequential Read Rules

- **Capture:** Nightly weekday `python -m src.odds.skew_velocity_forward record` logs every archived symbol's flags strictly up to `asof` (no future prices ever read during capture).
- **Minimum sample:** `>= 12` distinct ISO weeks and `>= 25` flagged observations per arm before any interim or final pass decision.
- **Inference:** Date-clustered bootstrap (10,000 draws, seed `20261228`), Bonferroni 97.5% CI across the two arms.
- **Pass bar:** Lower bound of 97.5% CI strictly `> 0` (and `ΔBreach80 >= +5.0 pp` for H1; net excess `> 0` after 10 bps/side for H2).
- **Failure / Null:** Recorded as `CLOSED` / `NULL` in `configs/research_ledger.json`; kept display-only or retired.
