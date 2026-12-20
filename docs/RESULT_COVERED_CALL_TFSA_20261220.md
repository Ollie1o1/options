# Result: Conditional Covered-Call Overwrite on Real Historical Option Chains (TFSA-Legal Level 1)

- **Study ID:** `covered-call-tfsa-dolt`
- **Preregistration:** `docs/PREREG_COVERED_CALL_TFSA_20261220.md` (committed in `301c606` prior to execution)
- **Estimator:** `python -m scripts.backtest_covered_call_tfsa` (run once, zero parameter tuning)
- **Verdict:** **`CLOSED`** (failed promotion rule: Buy-and-Hold beat both Always-Write and Conditional VRP-Gated Covered Calls after realistic `k = 0.35` fills)

---

## 1. Primary 15-Symbol Equal-Weighted Portfolio (`2020-03` to `2026-05`, 75 Monthly Cycles, 1,125 Symbol-Months)

Real historical bid/ask quotes from `data/dolt_options.db::dolt_chain` with raw unadjusted `stocks_close` parity, `k = 0.35` limit fill slippage + `$0.65/contract` commission.

| Arm | Write Rate | Assignment Rate | CAGR | Ann. Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| **Arm 1 — Buy-and-Hold (`BH`)** | 0.0% | — | **+21.08%** | 17.79% | **1.171** | -35.11% |
| Arm 2 — Always-Write 0.25Δ (`AW`) | 66.2% | 24.2% | +16.50% | **15.68%** | 1.057 | **-31.70%** |
| Arm 3 — Conditional `VRP >= 1.15` (`COND`) | 31.5% | 26.0% | +18.29% | 16.69% | 1.095 | -34.40% |

### Month-Clustered Bootstrap Inference (`10,000` resamples, seed `20261220`)

| Comparison | Point Estimate | 95% CI | Result |
|---|---:|---:|---|
| `ΔSharpe (COND − BH)` | `-0.0758` | `[-0.1651, +0.0129]` | **FAIL** (negative point, CI crosses 0) |
| `Ann. Excess Return (COND − BH)` | **`-2.55%/yr`** | **`[-4.65%, -0.62%]`** | **FAIL** (statistically negative) |
| `ΔSharpe (COND − AW)` | `+0.0381` | `[-0.0733, +0.1794]` | Beat AW on point |
| `Ann. Excess Return (COND − AW)` | `+1.71%/yr` | `[-0.33%, +4.03%]` | Beat AW on point |

### Fill Slippage Sensitivity (`k = 0.20`, `0.35`, `0.50`)

| Slippage `k` | `AW` CAGR / Sharpe | `COND` CAGR / Sharpe | `BH` CAGR / Sharpe |
|---|---:|---:|---:|
| `k = 0.20` (tight limit) | +17.23% / 1.096 | +18.64% / 1.114 | **+21.08% / 1.171** |
| `k = 0.35` (primary) | +16.50% / 1.057 | +18.29% / 1.095 | **+21.08% / 1.171** |
| `k = 0.50` (crossing bid) | +15.77% / 1.018 | +17.93% / 1.077 | **+21.08% / 1.171** |

Even at optimistic `k = 0.20` limit fills, upside truncation during post-pullback rallies outweighed collected call premium.

---

## 2. TFSA Sector ETF Sub-Portfolio (`XLV`, `XLI` Only — 75 Months, 150 ETF-Months, `k = 0.35`)

| Arm | Write Rate | Assignment Rate | CAGR | Ann. Vol | Sharpe | Max DD |
|---|---:|---:|---:|---:|---:|---:|
| **Buy-and-Hold (`BH`)** | 0.0% | — | **+15.68%** | 16.45% | **0.972** | -26.50% |
| Always-Write (`AW`) | 66.7% | 25.0% | +13.82% | 14.60% | 0.965 | -25.43% |
| Conditional `VRP >= 1.15` (`COND`) | 46.7% | 22.9% | +14.25% | 15.27% | 0.953 | -25.98% |

- `ΔSharpe (COND − BH)` = `-0.0187` (`95% CI [-0.1093, +0.0854]`); annualized excess = `-1.43%/yr` (`95% CI [-3.73%, +0.53%]`).

---

## 3. Practical Portfolio Takeaway

1. **Do NOT overwrite TFSA core ETFs or large-cap longs with monthly 0.25Δ covered calls.** On real historical bid/ask option chains, right-tail call assignment (`~23–26%` of written months) sacrificed `-1.4%/yr` to `-2.6%/yr` of compounding without improving Sharpe — even when restricted strictly to elevated `IV/RV >= 1.15` months.
2. **Conditioning helped vs blindly writing (`COND` beat `AW` by `+1.71%/yr` on the 15-symbol basket),** confirming that writing into low-IV markets is strictly worse, but bare uncapped shares still dominated both arms.
3. **Data Budget:** The `data/dolt_options.db` `2020-2026` covered-call grid is now **spent**; do not re-tune strike deltas or VRP cutoffs on this dataset.
