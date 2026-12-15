# Do Student-t GJR-GARCH + Intra-Bar OHLC Wick Replay Session Odds (v2) fix the 4h–48h too-narrow failure? — PREREGISTRATION

**Frozen 2026-12-14, BEFORE any v2 return, band coverage, or touch statistic is computed on the unread `2022-07-01..2023-05-31` window.**
Paper only; move size and touch odds only (strictly driftless, zero directional forecasts).

## Study ID & Links
- **Ledger ID:** `crypto-session-odds-v2` (`PREREG_CRYPTO_SESSION_ODDS_V2`)
- **Predecessor:** `crypto-session-odds-calibration` (`docs/RESULT_CRYPTO_SESSION_ODDS_20261210.md`), where v1 (`src/crypto_desk/intraday_odds.py`, 30-day hourly EWMA + Brownian bridge) **FAILED** because bands were too narrow (80% band held 71–76% at 24h–72h; 95% held 89–92%) and small `0–10%` touch probabilities happened 2–3× as often as stated (`4.1%` predicted vs `10.7%` realized).
- **Estimator:** `src/crypto_desk/session_odds_v2_study.py`
- **Result document (written after the single run):** `docs/RESULT_CRYPTO_SESSION_ODDS_V2_20261214.md`

## Unread Evaluation Sample (Zero Overlap with v1's Spent Outcomes)
- **Dataset:** Binance USDT perpetual 15-minute klines (`data/crypto_intraday/`) aggregated to complete hourly bars (an hour missing any of its four 15m bars is missing; nothing is interpolated or filled).
- **Evaluation window:** Daily origins strictly inside **`2022-07-01` to `2023-05-24`** (328 origins/coin), at UTC hour `(5 * d) mod 24` matching v1's convention, so every `4h..168h` outcome falls strictly inside `2022-07-01..2023-05-31` — the exact window dropped and left completely unread by `crypto-session-odds-calibration` (`docs/RESEARCH_LEDGER.md`).
- **Primary coins (decision rule):** `BTC` and `ETH`.
- **Secondary coins (reported descriptively only):** `SOL`, `XRP`, `DOGE`, `BNB`, `ADA`, `LINK`, `AVAX`, `LTC`.
- **Fit lookback:** Trailing **90 days** (`FIT_DAYS = 90`, up to 2,160 completed hourly bars strictly ending at `origin_ms`; requires at least `MIN_RETURNS = 168` contiguous hourly returns). Each origin's outcome is strictly out-of-sample relative to its fit window.

## Fixed Challenger Model (Session-Odds v2)
Every hyperparameter is fixed here before running on the unread data:
1. **UTC Hour-of-Day & Weekend Seasonality** (identical shrinkage structure to v1 on the 90-day fit window):
   - Weekend multiplier shrunk toward `1.0` with `WKND_SHRINK_K = 48.0`, clipped `[0.55, 1.35]`.
   - 24-hour clock multipliers shrunk toward `1.0` with `HOUR_SHRINK_K = 10.0`, clipped `[0.55, 1.85]`, RMS-normalized to `1.0`.
   - Deseasonalized hourly return `u_t = r_t / season_t` and deseasonalized intra-hour OHLC wick excesses:
     - `w_up_t = max(0, log(high_t / max(prev_close_t, close_t))) / season_t`
     - `w_dn_t = max(0, log(min(prev_close_t, close_t) / low_t)) / season_t`
2. **Variance-Targeted Asymmetric Student-t GJR-GARCH(1,1)**:
   - Conditional variance recursion:
     `s2_t = w + (a + g * I(u_{t-1} < 0)) * u_{t-1}^2 + b * s2_{t-1}`
     with variance targeting `w = (1 - a - p_neg * g - b) * var_mean`, `a in [0.005, 0.35]`, `g in [0.0, 0.35]`, `b in [0.50, 0.985]`, `a + p_neg * g + b <= 0.992`.
   - Fitted by **Student-t MLE** jointly over `(a, g, b, nu)` with `nu in [3.2, 30.0]` (`START = (0.05, 0.06, 0.86, 5.0)`, fallback `(0.05, 0.06, 0.86, 5.0)` if optimization fails), so single-bar crypto liquidation spikes do not distort persistence while true fat-tailed kurtosis is captured.
   - Simulation variance bounds: `[0.10 * var_mean, 25.0 * var_mean]`.
3. **Fat-Tailed Student-t Innovations Coupled with Empirical Intra-Bar OHLC Wick Replay**:
   - Compute standardized residuals `z_t = (u_t / sqrt(s2_t) - mean) / std` (unit variance) and standardized wicks `z_up_t = w_up_t / sqrt(s2_t)`, `z_dn_t = w_dn_t / sqrt(s2_t)`.
   - Sort historical bars ascending by `|z_t|` to store magnitude-ordered `(z_up, z_dn)` pairs.
   - At each simulated hour (`N_PATHS = 8_000`, deterministic seed `seed_for(coin, origin_ms)`):
     - Draw zero-mean, unit-variance Student-t innovation `z_sim ~ t_nu * sqrt((nu - 2) / nu)`.
     - Close-to-close return `r_sim = sqrt(s2) * season_mult * z_sim` (strictly zero drift).
     - Quantile-match `|z_sim|` via `q = 2 * F_{t_nu}(|z_sim|) - 1` into the magnitude-ordered empirical `(z_up, z_dn)` pool (with small ±2% rank jitter to preserve natural wick diversity, scaling extreme tail draws beyond the empirical max `|z|` proportionally up to `2.0x`):
       `high = max(x0, x1) + sqrt(s2) * season_mult * z_up_matched`
       `low  = min(x0, x1) - sqrt(s2) * season_mult * z_dn_matched`
     - Advance GJR variance `s2 <- clip(w + (a + g * I(u_sim < 0)) * u_sim^2 + b * s2, v_lo, v_hi)`.

## Benchmarks Evaluated on the Exact Same Unread Origins
- **v1 baseline:** Current production `src/crypto_desk/intraday_odds.py` (30d EWMA + Brownian-bridge wicks).
- **B0 history count:** Rolling 30d empirical window count baseline from `src/crypto_desk/session_odds_study.py`.

## Events & Horizons
- **Primary horizons (live intraday screen):** `H in (4, 12, 24, 48)` hours (fixing v1's 4h–48h too-narrow bands).
- **Extended horizons (reported descriptively):** `H in (72, 168)` hours.
- **Range bands:** central `50%` (`[25%, 75%]`), `80%` (`[10%, 90%]`), `95%` (`[2.5%, 97.5%]`).
- **Touch thresholds `k` (both `+k` up and `-k` down):**
  - `4h`: `0.5%, 1%, 2%`
  - `12h`: `1%, 2%, 3%`
  - `24h`: `1%, 2%, 4%`
  - `48h`: `2%, 4%, 6%`
  - `72h`: `2%, 4%, 8%` (reported)
  - `168h`: `3%, 6%, 12%` (reported)

## Exact Preregistered Promotion Rule (Locked Before Run)
Evaluated ONCE on the unread `2022-07-01..2023-05-24` origins across primary coins `BTC` and `ETH` (`BOOT_SEED = 20261214`, 10,000 weekly-block bootstrap resamples):
1. **4h–48h Band Calibration:** For each primary coin (`BTC` and `ETH`), across the 12 band checks (`H in {4, 12, 24, 48}` × `{50%, 80%, 95%}`):
   - At least **10 of 12** checks hold within `|coverage - nominal| <= 2.5 * sqrt(nominal * (1 - nominal) / n_eff)` with `n_eff = n * min(1, 24 / H)`, **AND**
   - All **4 critical upper-horizon tail bands** (`24h 80%`, `24h 95%`, `48h 80%`, `48h 95%`) hold within tolerance (directly fixing v1's narrowness defect).
2. **Touch Brier Skill vs v1 & B0 (summed over all 24 touch events across `H in {4, 12, 24, 48}`):**
   - `skill_vs_v1 = 1 - BS_v2 / BS_v1` has a strictly positive 95% weekly-block bootstrap CI lower bound (`ci_low > 0`) for BOTH `BTC` and `ETH`, **AND**
   - `skill_vs_B0 = 1 - BS_v2 / BS_B0` has point estimate `> 0` for BOTH `BTC` and `ETH`.
3. **Rare-Touch (`0–10%`) Reliability:**
   - Pooled `BTC + ETH` (`4h–48h`) absolute calibration error `|realized - predicted|` in the `0–10%` predicted touch bucket is strictly smaller for v2 than for v1 on the exact same origins.

### Fixed Action Matrix
- **If Conditions 1, 2, AND 3 ALL pass:** Record status **`VALIDATED`** in `configs/research_ledger.json`, promote v2 into live `src/crypto_desk/intraday_odds.py`, and update `configs/probability_labels.json` & `src/crypto_desk/report_cards.py`.
- **If Condition 2 & 3 pass (or one primary coin passes all 3) but Condition 1 fails strictly:** Record status **`LEAD`**, do **NOT** promote to live `src/crypto_desk/intraday_odds.py` (keep live screen on v1 labelled `FAILED`), and keep v2 isolated for future forward validation.
- **Otherwise:** Record status **`CLOSED`** and keep live `src/crypto_desk/intraday_odds.py` strictly on v1.

One run only — zero post-hoc parameter tuning after reading the `2022-07..2023-05` window.
