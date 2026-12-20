# Preregistration: Cross-Asset Defensive Diversifier Sleeve (TFSA Core Complement)

- **Study ID:** `cross-asset-diversifier-tfsa`
- **Registered:** `2026-12-20` (committed prior to running any estimator)
- **Author:** Antigravity / Ollie
- **Data source:** Local `data/equity_ohlcv.db` (daily adjusted total-return closes, `2007-06-01` through `2026-12-03`)

---

## 1. Research Question

Does a simple, zero-parameter-tuned **Cross-Asset Defensive Diversifier Sleeve** built exclusively from 10 liquid macro/global/fixed-income/commodity ETFs **disjoint** from `VM_OUTLOOK_TOP3`'s 16-ETF universe:

1. Earn positive risk-adjusted returns with bounded drawdown on its own (`H1`) on the `2016-01-04..2026-12-03` primary holdout?
2. Improve portfolio risk-adjusted return (`ΔSharpe`) and/or reduce maximum drawdown (`ΔMaxDD`) when blended **70% `VM_OUTLOOK_TOP3` + 30% Cross-Asset Diversifier** versus **100% `VM_OUTLOOK_TOP3`** (`H2`) on the `2016-01-04..2026-12-03` primary holdout?

---

## 2. Frozen Universe (Disjoint from `VM_OUTLOOK_TOP3`)

- **Cross-Asset Diversifier Universe (10 ETFs, 0 overlap with `VM_OUTLOOK_TOP3`):**
  `EFA`, `EEM`, `IEF`, `SHY`, `DBC`, `HYG`, `LQD`, `UUP`, `SLV`, `VNQ`
- **Benchmark Sleeve (`VM_OUTLOOK_TOP3`, already `VALIDATED`):**
  `XLK`, `XLF`, `XLE`, `XLV`, `XLI`, `XLC`, `XLY`, `XLP`, `XLRE`, `XLU`, `XLB`, `SMH`, `QQQ`, `IWM`, `GLD`, `TLT`
  (Note: `XLC` launched 2018-06-19; symbols enter the eligible pool once they have >= 252 trailing trading sessions.)

---

## 3. Frozen Trading & Execution Rules (No Tuning Permitted)

- **Rebalance cadence:** Every `21` trading sessions (~monthly), anchored on common trading calendar dates.
- **Zero-lookahead execution:** Signal computed strictly at close of session `t`; trades executed at close of session `t + 1` (1-day execution lag). Holding period return is close `t + 1` to close `t + 22`.
- **Transaction costs:** `5 bps` per side (`10 bps` round-trip) on all portfolio turnover (`sum(|w_new - w_prev|)`), charged at each rebalance.
- **Cash yield:** `0.0%` annualized (conservative lower bound; ignores T-bill / `SGOV` carry on uninvested cash).

### Cross-Asset Diversifier Signal
At each rebalance close `t`:
1. Compute `mom_12_1 = close[t - 21] / close[t - 252] - 1` (standard 12-1 momentum skipping the most recent month).
2. Compute `sma200 = mean(close[t - 199 : t + 1])`.
3. Compute `rv20 = std(daily_returns[t - 19 : t + 1], ddof=1) * sqrt(252)`.
4. **Eligibility filter:** `mom_12_1 > 0.0` AND `close[t] > sma200` AND `rv20 > 0`.
5. **Ranking:** Rank eligible ETFs descending by volatility-normalized momentum `mom_12_1 / max(rv20, 0.05)`. Select up to `Top-3`.
6. **Weights:** Each selected ETF receives `1/3` of the invested sleeve; if fewer than 3 ETFs are eligible, unused slots remain in `CASH` (0% yield).
7. **Vol scaling:** Compute trailing 20-session annualized realized volatility `basket_rv20` of the equal-weighted selected basket (`>= 1` ETF). Scale invested weights by `vol_scale = clip(0.10 / max(basket_rv20, 0.04), 0.25, 1.00)`. Remainder sits in `CASH`.

### Benchmark (`VM_OUTLOOK_TOP3`) & 70/30 Blend
- `VM_OUTLOOK_TOP3` uses its already-validated rule on the 16-ETF `OUTLOOK_ETFS` universe (top-3 by `mom_12_1`, basket vol-scaled by `clip(0.14 / max(basket_rv20, 0.04), 0.25, 1.00)`, same `t -> t + 1` lag, `5 bps/side`, `0%` cash yield).
- **70/30 Blend:** Rebalanced monthly to `0.70 * r_vm_outlook + 0.30 * r_cross_asset` (with blend-level turnover already captured inside each sleeve).

---

## 4. Sample Splits

- **Sanity-check window (pre-2016, reported for transparency only — NO parameter changes allowed):** `2007-06-01` through `2015-12-31`.
- **Primary Holdout (binding for promotion decision):** `2016-01-04` through `2026-12-03` (~10.9 years, ~130 monthly periods).

---

## 5. Inference & Binding Promotion Rules

All 95% confidence intervals are computed via **moving-block bootstrap** (`block_len = 6` monthly periods, `10,000` resamples, fixed seed `20261220`) over the `2016-01-04..2026-12-03` holdout monthly return series.

- **H1 (Standalone Diversifier Quality):**
  - Holdout annualized Sharpe 95% CI lower bound `> 0.0`
  - Holdout Max Drawdown strictly better than `-15.0%` (`max_dd > -0.15`)
- **H2 (Portfolio Improvement — 70/30 Blend vs 100% `VM_OUTLOOK_TOP3`):**
  - Point estimate of `ΔSharpe = Sharpe(70/30) - Sharpe(100% VM)` `> 0.0`
  - Point estimate of `ΔMaxDD = MaxDD(70/30) - MaxDD(100% VM)` `> 0.0` (less severe drawdown)
  - 95% CI lower bound `> 0.0` on **either** `ΔSharpe` **or** `ΔMaxDD`
  - Monthly return correlation between Cross-Asset Diversifier and `VM_OUTLOOK_TOP3` `< 0.70`

### Verdict Mapping
- **`VALIDATED`:** Both `H1` and `H2` pass on the primary holdout. Eligible for TFSA sleeve option in `configs/playbooks.json`.
- **`LEAD`:** `H2` passes on drawdown reduction (`ΔMaxDD` CI low `> 0` and corr `< 0.70`) while `ΔSharpe` is flat/non-negative, OR `H1` passes while `H2` misses CI bar. Keep as research/context only.
- **`NULL` / `CLOSED`:** Otherwise. Do not re-tune parameters on this dataset; mark `2016-2026` cross-asset ETF grid as spent.
