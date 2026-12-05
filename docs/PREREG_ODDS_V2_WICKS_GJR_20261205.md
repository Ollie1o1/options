# Does Odds Engine v2 (GJR-GARCH + Empirical OHLC Wicks) beat baseline GARCH(1,1)? — PREREGISTRATION

**Registered:** 2026-12-05
**Study ID:** `odds-v2-wicks-gjr-equity`
**Estimator:** `src/odds/v2_study.py` (`src/odds/model_v2.py`)

## Fresh Unread Historical Sample

- **Universe (10 non-index ETFs, zero survivorship bias):** `TLT`, `GLD`, `XLE`, `XLF`, `XLK`, `XLV`, `EEM`, `VNQ`, `SMH`, `XBI` in `data/equity_ohlcv.db`.
- **Period:** Complete weekly 5-session origins strictly ending on or before **2015-12-31** (once `>= 500` prior sessions exist).
- **Zero overlap with spent grids:**
  - `2016–2026` (`equity-odds-calibration`) is untouched.
  - `SPY`, `QQQ`, `IWM` `1993–2015` (`macro-days-odds-equity`) are excluded.
  - 16 other pre-2016 ETFs and Bitstamp `BTC` `2014–2019` remain unread for later follow-ups.

## Question

Replacing symmetric GARCH(1,1) + Gaussian Brownian-bridge intra-day extremes (`v1`) with asymmetric **GJR-GARCH(1,1)** + **paired empirical OHLC wick replay** (`v2`):
1. Do v2's 50/80/95% terminal bands stay calibrated within `2.5` date-clustered SEs?
2. Does v2 beat v1 on 5-session touch Brier skill (`±2.5%`, `±5%`, `±10%`), and improve rare-touch (`0–10%`) reliability?

## Fixed Challenger Model (`src/odds/model_v2.py`)

- **Variance equation:** `s2_t = w + (a + g * I(r_{t-1} < 0)) * r_{t-1}^2 + b * s2_{t-1}` with variance targeting `w = (1 - a - p_neg * g - b) * var_mean`, `a, g, b >= 0`, `a + p_neg * g + b < 0.999`.
- **Empirical OHLC wick tuples:** For each day `t` in the trailing 1,000-session window, store `(z_close, z_up, z_dn)` where `z_up = max(0, log(high / max(c0, c1))) / sqrt(s2)` and `z_dn = max(0, log(min(c0, c1) / low)) / sqrt(s2)`. Resample whole-day tuples with replacement (`N_PATHS = 5_000`).
- **Diagnostic ablation (not part of the pass rule):** `GJR-GARCH + Brownian bridge` is reported alongside `v1` and `v2` to separate asymmetry from wick replay.

## Pass / Fail Rule

Pooled across the 10 ETFs (`h = 5`, 10,000 origin-date-clustered bootstrap resamples, `BOOT_SEED = 20261207`):
1. **Coverage:** v2's 50%, 80%, and 95% bands each hold within `2.5` date-clustered SEs of nominal.
2. **Touch skill vs. v1:** v2 touch Brier skill over v1 has a strictly positive 95% CI lower bound (`ci_low > 0`).

- **If PASS:** Record as `LEAD` (strong ETF evidence; live single-stock and crypto Odds keep v1 until v2 is also checked on forward 2026–2027 single stocks / unread 2014–2019 BTC).
- **If FAIL:** Record as `CLOSED` and keep live Odds strictly on v1.
