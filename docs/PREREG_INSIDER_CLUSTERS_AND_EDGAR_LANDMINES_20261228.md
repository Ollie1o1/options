# Preregistration: Opportunistic Form 4 Insider Clusters & SEC EDGAR Structural Landmines

- **Study ID:** `insider-clusters-edgar-landmines`
- **Registered:** `2026-12-28`
- **Status:** `LOCKED` (forward record + point-in-time corpus; final read `2027-06-01`)
- **Code:** `src/insider/parse.py`, `src/insider/signal.py`, `src/insider/store.py`, `src/alpha/edgar_events.py`

## 1. Hypotheses

1. **Arm A (Opportunistic Insider Cluster Buys — Equity Shares):**
   Across liquid US equities (`EXPANDED_CHAIN_UNIVERSE` single names + `sec_fundamentals.db` universe), do tickers with `>= 2` distinct **opportunistic** open-market buyers (`code == "P"`, excluding `aff10b5One` / 10b5-1 plans and Cohen–Malloy–Pomorski routine calendar buyers) within 90 days earn positive 60-session excess return over equal-weight eligible peers (`EW_UNIV`) net of 10 bps/side friction, strictly entering on `filed_date + 1`?
2. **Arm B (SEC EDGAR Structural Landmines — Avoidance Filter):**
   Do tickers with an active factual red-flag filing (`RESTATEMENT_8K_402`, `AUDITOR_CHANGE_8K_401`, `EXEC_DEPARTURE_8K_502`, or `DILUTION_424B5`) underperform `EW_UNIV` over the subsequent 20 and 60 sessions (`filed_date + 1`), justifying an automatic avoidance/size-down filter?

## 2. Controls & Anti-Leakage Rules

- **Strict point-in-time entry:** Entries occur strictly at the close on the first trading session *after* SEC `filed_date`, never `transaction_date`.
- **Survivorship control:** Excess return is measured against the equal-weight return of all active symbols in the same universe on the exact same holding dates (`EW_UNIV`), not SPY alone.
- **Routine control arm:** Scheduled 10b5-1 buys (`n_10b5_1_excluded > 0`) are scored separately as a placebo control; Arm A must beat both `EW_UNIV` and the 10b5-1 placebo.

## 3. Pass / Fail Rule (Frozen Before Reading Outcomes)

- **Minimum sample:** `>= 40` non-overlapping ticker-events across `>= 12` distinct filing months per arm.
- **Inference:** Quarter-clustered block bootstrap (10,000 draws, seed `20261228`), Bonferroni-adjusted 97.5% CI across the two arms.
- **Promotion bar:** Lower bound of 97.5% CI strictly `> 0` after 10 bps/side friction (for Arm B, upper bound of flagged excess return strictly `< 0`), same sign in both chronological halves, and survives 20 bps/side stress.
- **Until passed:** Both remain strictly `WATCHLIST` / `FACT` overlays—never weighted into composite ranking or real-money gates.
