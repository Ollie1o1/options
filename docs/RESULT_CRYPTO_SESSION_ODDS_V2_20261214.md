# Do Student-t GJR-GARCH + Intra-Bar OHLC Wick Replay Session Odds (v2) fix the 4h–48h too-narrow failure? — RESULT

**Run once on 2026-12-14** under `docs/PREREG_CRYPTO_SESSION_ODDS_V2_20261214.md` (committed in `e954888` before any holdout bar was read).
Binance USDT perpetuals, hourly bars from 15-minute klines, 328 daily origins per coin (`2022-07-01` to `2023-05-24`, outcomes strictly inside the previously unread `2022-07-01..2023-05-31` holdout; 8,000 paths/origin; 48 UTC weeks). Paper only; strictly driftless move size and touch odds.

## Reading: CLOSED (Do NOT Promote to Live) — Substantially Improved Rare-Touch & ETH Calibration, But Failed Joint Primary Pass Rule

Per the exact locked decision rule in `docs/PREREG_CRYPTO_SESSION_ODDS_V2_20261214.md`, **Session-Odds v2 is NOT promoted** and live `src/crypto_desk/intraday_odds.py` remains strictly on v1 (still labelled `FAILED: too narrow`).

### Preregistered Condition Checklist (BTC & ETH, 4h–48h)

| Condition | Result | Measured Value |
|---|---|---|
| 1a. BTC 4h–48h bands (`>=10/12` AND all 4 critical `24h/48h 80%/95%`) | **FAIL** | 10/12 ok, but `48h 95%` held `89.3%` (too narrow during Nov 2022 FTX shock) & `24h 50%` over-covered `57.0%` |
| 1b. ETH 4h–48h bands (`>=10/12` AND all 4 critical `24h/48h 80%/95%`) | **PASS** | **12/12 ok** (and **18/18** across 4h–168h; v1 failed `24h/48h/72h/168h 95%`) |
| 2a. BTC touch Brier skill (`4h–48h`) vs v1 (`CI low > 0`) & vs B0 (`> 0`) | **PASS** | vs v1: **`+2.12% [+0.27%, +3.92%]`** · vs B0: **`+6.27% [+3.00%, +9.69%]`** |
| 2b. ETH touch Brier skill (`4h–48h`) vs v1 (`CI low > 0`) & vs B0 (`> 0`) | **FAIL** | vs v1: **`+1.81% [-0.57%, +3.74%]`** (95% CI crosses 0 on 48 weeks) · vs B0: **`+4.54% [+1.87%, +7.61%]`** |
| 3. Pooled `BTC + ETH` `0–10%` rare-touch absolute error strictly < v1 | **PASS** | **v2 `2.01` pts** (`4.99%` pred vs `7.00%` real, n=2,814) vs **v1 `5.78` pts** (`4.04%` pred vs `9.83%` real, n=4,375) — **65% error reduction** |

Because neither primary coin cleared Conditions 1 and 2 simultaneously (`btc_cond1=False`, `eth_cond2=False`), the preregistered rule resolves strictly to **`CLOSED`** (`promote_to_live = False`).

## Primary Coins Band Coverage (`2022-07-01..2023-05-31`, n = 328 origins/coin)

| Coin | Horizon | v2 50% | v2 80% | v2 95% | v1 50% | v1 80% | v1 95% |
|---|---|---|---|---|---|---|---|
| **BTC** | 4h | 56.7% ok | 83.2% ok | 93.6% ok | 53.4% ok | 82.6% ok | 92.1% ok |
| **BTC** | 12h | 56.4% ok | 82.0% ok | 93.9% ok | 52.7% ok | 82.0% ok | 92.4% ok |
| **BTC** | 24h | 57.0% fail | 82.0% ok | 93.3% ok | 50.6% ok | 78.1% ok | 91.5% fail |
| **BTC** | 48h | 54.6% ok | 80.2% ok | 89.3% fail | 52.1% ok | 75.9% ok | 88.1% fail |
| **BTC** | 72h (rep) | 54.3% ok | 78.7% ok | 92.1% ok | 47.6% ok | 72.9% ok | 87.8% fail |
| **BTC** | 168h (rep) | 52.7% ok | 77.7% ok | 90.6% ok | 44.2% ok | 68.9% ok | 88.1% ok |
| **ETH** | 4h | 54.3% ok | 81.1% ok | 93.6% ok | 52.4% ok | 79.9% ok | 92.7% ok |
| **ETH** | 12h | 55.5% ok | 84.5% ok | 94.5% ok | 49.1% ok | 78.7% ok | 93.9% ok |
| **ETH** | 24h | 55.5% ok | 81.4% ok | 92.7% ok | 51.2% ok | 77.4% ok | 90.6% fail |
| **ETH** | 48h | 53.4% ok | 81.4% ok | 93.0% ok | 43.9% ok | 75.0% ok | 88.7% fail |
| **ETH** | 72h (rep) | 53.4% ok | 80.5% ok | 91.8% ok | 44.8% ok | 72.9% ok | 89.0% fail |
| **ETH** | 168h (rep) | 52.4% ok | 78.1% ok | 91.8% ok | 47.6% ok | 70.1% ok | 85.7% fail |

## Pooled BTC + ETH Touch Reliability (`4h–48h`)

| Bucket | v2 Pred | v2 Realized | v1 Pred | v1 Realized |
|---|---|---|---|---|
| **0–10%** | **5.0%** | **7.0%** (n=2,814) | 4.0% | 9.8% (n=4,375) |
| **10–20%** | 14.7% | 16.1% | 14.7% | 22.1% |
| **20–30%** | 25.0% | 22.8% | 24.8% | 30.5% |
| **30–40%** | 35.0% | 31.2% | 34.9% | 39.8% |
| **40–50%** | 45.0% | 42.1% | 45.0% | 50.5% |
| **50–60%** | 55.1% | 50.4% | 54.9% | 59.1% |
| **60–70%** | 65.0% | 60.6% | 64.8% | 64.3% |
| **70–80%** | 74.6% | 71.1% | 74.7% | 74.9% |
| **80–90%** | 83.4% | 79.8% | 83.3% | 76.6% |

Notice the crisp diagnostic: v1 systematically under-called touches across every bucket from 0% to 60% (by +5 to +7.5 points), whereas v2 cut 0–10% error by 65% and flipped the mid-range (`30–70%`) slightly conservative (over-calling touches by ~3–4 points) because the Student-t MLE degrees of freedom hit `median nu = 3.26` (BTC) / `3.38` (ETH) near the `3.2` floor while the 90-day variance anchor widened calm periods (`24h 50%` band over-covered at `57%`).

## All 10 Coins Summary (`4h–48h`, Secondary Coins Descriptive Only)

| Coin | Role | Median ν | Fallbacks | v2 Bands OK | v1 Bands OK | v2 vs v1 Touch Skill [95% CI] | v2 vs B0 Touch Skill [95% CI] |
|---|---|---|---|---|---|---|---|
| **BTC** | Primary | 3.26 | 8 | 10/12 | 10/12 | **+2.12% [+0.27%, +3.92%]** | +6.27% [+3.00%, +9.69%] |
| **ETH** | Primary | 3.38 | 20 | **12/12** | 10/12 | +1.81% [-0.57%, +3.74%] | +4.54% [+1.87%, +7.61%] |
| SOL | Secondary | 3.94 | 18 | 11/12 | 11/12 | +1.90% [+0.05%, +3.53%] | +5.19% [+1.71%, +9.03%] |
| XRP | Secondary | 4.08 | 23 | 9/12 | 11/12 | +0.83% [-0.87%, +2.41%] | +6.63% [+4.22%, +8.98%] |
| DOGE | Secondary | 3.42 | 12 | 9/12 | 11/12 | +0.57% [-1.15%, +2.21%] | +5.90% [+2.86%, +9.22%] |
| BNB | Secondary | 3.92 | 30 | 9/12 | 11/12 | +0.33% [-1.49%, +1.84%] | +6.08% [+2.69%, +9.93%] |
| ADA | Secondary | 4.56 | 28 | 9/12 | 12/12 | +1.51% [-0.20%, +3.08%] | +3.89% [+1.66%, +6.26%] |
| LINK | Secondary | 4.65 | 17 | 12/12 | 12/12 | +0.70% [-1.25%, +2.42%] | +5.03% [+2.65%, +7.61%] |
| AVAX | Secondary | 4.17 | 17 | 10/12 | 11/12 | +0.84% [-0.93%, +2.42%] | +3.48% [+0.86%, +6.13%] |
| LTC | Secondary | 3.67 | 19 | 10/12 | 10/12 | +0.63% [-1.14%, +2.30%] | +4.50% [+1.69%, +7.71%] |

## Effect on the Desk (As Registered)
- Live `src/crypto_desk/intraday_odds.py` stays strictly on **v1**, still labelled **FAILED: too narrow** across Levels, Trade Lab, and the Plan Card.
- `src/crypto_desk/session_odds_v2_study.py` stays isolated as an unpromoted challenger for reproducibility; any future session-odds v3 (e.g., two-component regime vol or empirical FHS residuals with longer anchor) must be preregistered strictly on fresh forward data from `2026-12-07` onward.

**Data now spent:** Binance USDT-perp 15m klines of the ten coins `2022-07-01..2023-05-31` are now spent for 4-hour to 7-day move-size and touch calibration.
