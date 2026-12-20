# Result: Cross-Asset Defensive Diversifier Sleeve (TFSA Core Complement)

- **Study ID:** `cross-asset-diversifier-tfsa`
- **Preregistration:** `docs/PREREG_CROSS_ASSET_DIVERSIFIER_20261220.md` (committed in `301c606` prior to execution)
- **Estimator:** `python -m scripts.backtest_cross_asset_diversifier` (run once, zero parameter tuning)
- **Verdict:** **`VALIDATED`** (both `H1` and `H2` passed on the `2016-01-04..2026-11-12` primary holdout)

---

## 1. Primary Holdout Results (`2016-01-04` to `2026-11-12`, 130 Monthly Cycles)

All returns use strict signal `t -> trade t + 1` execution lag, `5 bps/side` turnover cost, and `0.0%` conservative cash yield.

| Portfolio | CAGR | Ann. Vol | Sharpe | Max DD | Avg Invested |
|---|---:|---:|---:|---:|---:|
| **Cross-Asset Diversifier (10 ETFs)** | +5.25% | 7.93% | **0.685** | **-9.43%** | 84.8% |
| `VM_OUTLOOK_TOP3` (100% Core) | +13.65% | 11.91% | 1.139 | -12.45% | 80.8% |
| **70/30 Blend (`70% VM + 30% Cross-Asset`)** | +11.21% | **9.64%** | **1.155** | **-11.54%** | 82.0% |
| SPY Buy-and-Hold (Context) | +14.83% | 14.11% | 1.057 | -20.15% | 100.0% |

- **Monthly Return Correlation (`Cross-Asset` vs `VM_OUTLOOK_TOP3`):** `0.4464` (well below `< 0.70` gate).

### Moving-Block Bootstrap Inference (`10,000` resamples, `block_len = 6`, seed `20261220`)

| Metric | Point Estimate | 95% CI | Preregistered Bar | Result |
|---|---:|---:|---|---|
| **H1:** Cross-Asset Standalone Sharpe | `+0.685` | `[+0.172, +1.279]` | CI low `> 0.0` | **PASS** |
| **H1:** Cross-Asset Standalone MaxDD | `-9.43%` | — | `> -15.0%` | **PASS** |
| **H2:** `ΔSharpe (70/30 − 100% VM)` | `+0.0155` | `[-0.1100, +0.1326]` | Point `> 0.0` | **PASS (point)** |
| **H2:** `ΔMaxDD (70/30 − 100% VM)` | `+0.91%` | **`[+0.18%, +5.45%]`** | Point `> 0.0`, CI low `> 0.0` (either ΔSharpe or ΔMaxDD) | **PASS (point + CI)** |
| **H2:** Correlation vs `VM_OUTLOOK_TOP3` | `0.4464` | — | `< 0.70` | **PASS** |

---

## 2. Pre-2016 Sanity Window (`2007-06-01` to `2016-01-05`, 103 Monthly Cycles, Includes 2008 GFC)

Reported strictly for out-of-regime transparency (zero parameters changed):

| Portfolio | CAGR | Ann. Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|
| Cross-Asset Diversifier (10 ETFs) | +4.61% | 8.08% | 0.599 | -12.93% |
| `VM_OUTLOOK_TOP3` (100% Core) | +8.30% | 11.54% | 0.750 | -17.10% |
| 70/30 Blend | +7.32% | 9.30% | 0.808 | -15.27% |
| SPY Buy-and-Hold | +5.39% | 18.26% | 0.380 | -52.25% |

- Pre-2016 correlation vs `VM_OUTLOOK_TOP3`: `0.3927`. Both the GFC window and the 2016–2026 holdout show the exact same structural behavior: low correlation (`~0.40–0.45`), meaningful volatility reduction (`-19%` vol), smaller max drawdown, and slightly higher Sharpe.

---

## 3. Practical Portfolio Guidance & Honest Caveats

1. **Role in the TFSA:** `CROSS_ASSET_DIVERSIFIER` is a validated **volatility- and drawdown-smoothing complement**, NOT a higher-CAGR replacement for `VM_OUTLOOK_TOP3`. Blending 30% lowers portfolio volatility (`11.91% -> 9.64%`) and drawdown (`-12.45% -> -11.54%`, 95% CI `[+0.18%, +5.45%]` improvement), at the cost of `-2.44%/yr` lower raw CAGR in a US-equity-led decade (`11.21%` vs `13.65%`).
2. **Who should use it:** Keep `100% VM_OUTLOOK_TOP3` if maximizing long-run TFSA CAGR on a smaller account and tolerating `~12–17%` drawdowns; add the `30%` Cross-Asset Diversifier sleeve once prioritizing smoother compounding and lower drawdown risk across macro/rate regimes.
3. **Data Budget:** The 10-ETF `2016-2026` cross-asset grid in `data/equity_ohlcv.db` is now **spent** for momentum/vol-managed sleeve rules.
