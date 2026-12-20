# Preregistration: Prediction-Market vs Options-Implied Macro Volatility Gap (Forward Study)

- **Study ID:** `predmarket-options-gap-forward`
- **Registered:** `2026-12-20` (committed prior to collecting forward rows)
- **Read Date:** `2027-05-15` (subject to two-week sequential looks under `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`)
- **Author:** Antigravity / Ollie
- **Data Sources:**
  - `data/predmarkets.db::pm_quotes` (daily Kalshi macro event contract probabilities: `KXFED`, `KXFEDDECISION`, `KXCPI`, `KXECONSTATCPIYOY`, `KXGDP`, `KXU3`, `KXRECSSNBER`)
  - `data/chain_archive.db` + `data/equity_ohlcv.db` (`SPY`, `TLT`, `GLD` front-month implied vol / Odds 5-session expected move)

---

## 1. Research Question

Prediction markets (`Kalshi`) directly price discrete macro outcome uncertainty (Fed rate decisions, CPI prints, recession risk). When prediction-market macro uncertainty is **elevated or shifting sharply** (`pm_uncertainty_score` high or 5-day probability shift `|Δp| >= 10 pts`) while `SPY`/`TLT` short-term options implied volatility (or Equity Odds baseline 5-session move band) remains subdued, does the subsequent 5-session realized move in `SPY` and `TLT` breach the Equity Odds 80% range **more often** than on low-uncertainty baseline days?

---

## 2. Frozen Daily Signal & Recording Protocol (Zero-Lookahead)

Each US market weekday evening (after 18:00 ET via `python -m src.odds.predmarket_gap_forward record`), record one forward observation per target ETF (`SPY`, `TLT`) to `data/predmarket_gap_forward.jsonl` containing ONLY information available on `asof`:

1. **Macro Uncertainty Score (`pm_entropy`):**
   - For each active macro series (`KXFEDDECISION`, `KXCPI`, `KXECONSTATCPIYOY`, `KXRECSSNBER`) with `open_interest >= 50` and `0.02 <= mid <= 0.98`, select the nearest upcoming contract (`close_time > asof`).
   - Compute binary Shannon entropy `H(p) = -(p*log2(p) + (1-p)*log2(1-p))` in `[0, 1]` and 5-session absolute probability shift `|Δp_5d|` against the most recent snapshot `>= 5` calendar days earlier.
   - `pm_shock_flag = True` if either:
     - Mean active series entropy `>= 0.75` (high binary macro uncertainty, i.e., odds near 22%–78%), OR
     - Maximum `|Δp_5d| >= 0.10` (a `>= 10` percentage-point repricing in a macro contract over 5 days).
2. **Options / Odds Pricing Context (`SPY`, `TLT`):**
   - Compute the Equity Odds baseline 5-session 80% move band (`lo80`, `hi80`) and 20-day realized volatility `rv20` strictly up to `asof` (plus front-month ATM IV from `data/chain_archive.db` when present).
   - `options_complacent_flag = True` when `rv20` is at or below its trailing 126-session median (or `atm_iv / rv20 <= 1.10` when chain archive is present).
3. **Primary Signal Arm:**
   - `gap_flagged = pm_shock_flag AND options_complacent_flag`.
   - `unflagged = NOT gap_flagged`.

---

## 3. Zero-Leak & Sequential Reading Rules

- **Strict zero-leak before stop / read date:** `record` NEVER reads future prices; status checks print ONLY row counts, distinct dates, and flagged/unflagged counts.
- **Refusal to read early:** Calling `read()` prior to `2027-05-15` without `interim=True` raises `ReadLocked`.
- **Two-week sequential looks:** Registered in `src/interim_reads.py` (`start = 2026-12-20`, `read_date = 2027-05-15`) under the Hwang-Shih-DeCani spending boundary (`alpha = 0.025`, `gamma = -1`).
- **Minimum Sample to Test:**
  - At least `12` distinct resolved entry weeks (`>= 60` market days)
  - At least `15` resolved `gap_flagged` observations and `15` resolved `unflagged` observations.

---

## 4. Binding Pass Bar

- **Primary Metric:** `ΔBreach80 = P(|R_5d| > band80 | gap_flagged) - P(|R_5d| > band80 | unflagged)` pooled across `SPY` and `TLT`, with 95% confidence interval via **date-clustered bootstrap** (`10,000` resamples, seed `20261220`).
- **Pass Conditions:**
  1. `ΔBreach80 >= +0.05` (`+5.0` percentage points higher 80%-band breach rate on flagged days).
  2. One-sided 95% CI lower bound `> 0.0` (or sequential spending `z >= boundary`).
- **Verdict Mapping:**
  - **PASS:** Eligible to calibrate an explicit macro-gap volatility multiplier / event warning on `/decide` and Equity Odds.
  - **FAIL / STOP_FUTILITY:** Keep prediction-market pricing as display-only context.
