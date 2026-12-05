# Do macro release days (FOMC, CPI, NFP) require an event adjustment in Equity Odds? — PREREGISTRATION

**Registered:** 2026-12-05
**Study ID:** `macro-days-odds-equity`
**Estimator:** `src/odds/macro_study.py`
**Calendar:** `data/calendars/macro_releases.json` (built by `src/odds/macro_calendar.py` from `federalreserve.gov` historical FOMC schedules 1994–2026 and FRED `release/dates` archive for CPI `release_id=10` and Employment Situation / NFP `release_id=50`).

## Fresh Historical Sample

- **Universe:** `SPY` (history from 1993-01-29), `QQQ` (from 1999-03-10), `IWM` (from 2000-05-26) in `data/equity_ohlcv.db`.
- **Period:** All complete 5-session weekly origins (Friday close) strictly ending on or before **2015-12-31** (once at least `MIN_RETURNS = 500` prior sessions exist).
- **Zero overlap with spent grids:** The `2016–2026` equity Odds sample (`equity-odds-calibration`) is untouched. Non-index ETFs (`TLT`, `GLD`, `XLE`, etc.) pre-2016 and Bitstamp `BTC` 2014–2019 are intentionally left unread for later studies (BTC 2014–2019 predates crypto's institutional macro-print regime; crypto macro days are tracked forward from `2026-12-07`).

## Question

1. Do 5-session windows spanning an FOMC, CPI, or NFP release move more than the current driftless GARCH(1,1) FHS Odds model allows (under-covering 50/80/95% bands)?
2. Does a walk-forward event-day variance multiplier fix macro-window calibration and beat the unmodified baseline on touch Brier skill?

## Fixed Model Specification

At each origin `i`, fit the registered driftless GARCH(1,1) FHS model (`src/odds/equity_model.py`, `SESSIONS = 1000`, `N_PATHS = 10_000`) strictly on sessions `<= i`.

- **Event-day variance multiplier (`k_event`):** Using standardized GARCH residuals `z_t = r_t / sqrt(s2_t)` strictly inside the trailing window `<= i`, split sessions into macro release days (`FOMC`, `CPI`, `NFP`) vs. non-macro days. Compute:
  `k_event = clip(mean(z_macro^2) / mean(z_nonmacro^2), 1.0, 3.0)`
  (set to `1.0` if fewer than 12 trailing macro days exist).
- **Simulation:** On each step `d` in the 5-session horizon whose session date is a macro release day, scale that step's conditional variance by `k_event` (`s2_step = k_event * s2`) when drawing both the close shock and its Brownian-bridge high/low, without multiplying the persistent GARCH state `s2` forward.
- **Touch levels:** `±2.5%`, `±5.0%`, `±10.0%` (same as `src/odds/equity_study.py` for `h = 5`).

## Pass / Fail Rule

Pooled across `SPY`, `QQQ`, and `IWM` on `macro_window` origins (windows containing at least one FOMC, CPI, or NFP date), using 10,000 origin-date-clustered bootstrap resamples (`BOOT_SEED = 20261205`):

1. **Coverage:** Adjusted model 50%, 80%, and 95% terminal bands each hold within `2.5` date-clustered standard errors of nominal coverage.
2. **Touch skill:** Adjusted model touch Brier skill against the unmodified baseline GARCH(1,1) on `macro_window` origins has a strictly positive 95% CI lower bound (`ci_low > 0`).

- **If PASS:** Wire the walk-forward `k_event` macro-day adjustment into live Equity Odds (`src/odds/equity_model.py`) and label it `CHECKED`.
- **If FAIL:** Keep the live Odds model untouched and render macro releases as a display-only `"event inside"` warning flag with descriptive historical move context.
