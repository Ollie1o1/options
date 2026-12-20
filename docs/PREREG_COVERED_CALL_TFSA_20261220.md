# Preregistration: Conditional Covered-Call Overwrite on Real Historical Option Chains (TFSA-Legal Level 1)

- **Study ID:** `covered-call-tfsa-dolt`
- **Registered:** `2026-12-20` (committed prior to running any estimator)
- **Author:** Antigravity / Ollie
- **Data source:** Local `data/dolt_options.db` (`dolt_chain` historical bid/ask/IV/delta chains + `stocks_close` raw unadjusted daily closes, `2020-01-27` through `2026-06-12`)

---

## 1. Research Question

In a Canadian TFSA, only long equity/ETF shares and Level 1 covered calls are legally permitted. Prior Black-Scholes simulations are uninformative because real option chains have asymmetric skew and bid-ask slippage.

Using **real historical bid/ask option chains** in `data/dolt_options.db` (unspent for covered-call rules), does **conditional monthly covered-call overwriting** (`~30-45 DTE`, `~0.20-0.25 delta`, written ONLY when `ATM_IV / RV20 >= 1.15`):

1. Improve risk-adjusted return (`ΔSharpe`) or net return after realistic limit-fill costs (`k = 0.35` slippage from mid toward bid + `$0.65/contract` commission) compared to **Buy-and-Hold** (`Arm 1`)?
2. Outperform **Unconditional / Always-Write** covered calls (`Arm 2`) on net return and Sharpe?

---

## 2. Frozen Universe (Zero-Split Clean Parity, Disjoint from Spent O1 Grids)

To guarantee exact raw-spot-to-strike parity with zero corporate-action split distortion across `2020-01-27..2026-06-12`, the frozen universe consists of **15 liquid, zero-split symbols** in `data/dolt_options.db` (each having `>= 1,644` raw `stocks_close` dates and `>= 1,690` `dolt_chain` dates, excluding spent O1 ETFs `SPY`, `QQQ`, `IWM`, `TLT`):

- **TFSA Sector ETFs (2):** `XLV`, `XLI`
- **Liquid US Large-Caps (13):** `MSFT`, `META`, `AMD`, `UNH`, `QCOM`, `TMO`, `WM`, `LMT`, `DUK`, `T`, `CF`, `WELL`, `IDXX`

Results are reported for the **Primary Equal-Weighted 15-Symbol Portfolio** AND separately for the **2-ETF TFSA Sub-Portfolio (`XLV`, `XLI`)** (context breakdown).

---

## 3. Frozen Contract Selection, Pricing & Execution Rules

- **Roll schedule:** Monthly non-overlapping cycles anchored on the first available trading date of each calendar month (`2020-03` through `2026-05`, after a 20-session RV warm-up).
- **Price parity:** Spot `S_0` at entry and `S_T` at expiration (or last available trading date `<= expiration`) are read strictly from `dolt_options.db::stocks_close` (unadjusted close matching raw OCC strikes).
- **Contract selection (at entry date `t_0`):**
  - Filter `dolt_chain` for `type = 'call'`, `bid > 0`, `ask >= bid`, `ask / mid <= 2.5`, `28 <= DTE <= 49` (target ~35-45 DTE standard monthly expiry).
  - Pick the expiration closest to `35 DTE`, then the strike with `0.15 <= delta <= 0.32` whose `delta` is closest to `0.25`.
  - Skip symbol-month for overwrite (hold bare shares) if no valid liquid call quote exists.
- **ATM IV & VRP gate (at entry date `t_0`):**
  - `ATM_IV`: mean `iv` of calls in the chosen expiration with `0.40 <= delta <= 0.60` (fallback: closest strike to `S_0` with valid `iv > 0`).
  - `RV20`: trailing 20-session annualized realized volatility from `stocks_close` strictly up to `t_0`.
  - **VRP Ratio:** `vrp = ATM_IV / RV20`.
- **Three Arms (identical underlying 100-share capital basis per symbol-month):**
  1. **Arm 1 — Buy-and-Hold (`BH`):** Hold shares over `[t_0, t_T]`. Monthly return `r_bh = (S_T - S_0) / S_0`. (Dividends affect all 3 arms identically and cancel in excess return.)
  2. **Arm 2 — Always-Write (`AW`):** Sell 1 selected ~0.25Δ call every month at realistic limit fill `credit = mid - 0.35 * (ask - bid) - 0.0065` (representing `k = 0.35` slippage + `$0.65/contract` fee = `$0.0065/share`). At expiry `t_T`, option payoff is `max(0, S_T - K)`. Monthly return `r_aw = (S_T - S_0 + credit - max(0, S_T - K)) / S_0`.
  3. **Arm 3 — Conditional VRP-Gated Write (`COND`):** Sell the same call **only when `vrp >= 1.15`**; otherwise hold bare shares (`r_cond = r_bh`).
- **Sensitivity (reported as secondary context only):** `k = 0.20` (tighter limit fill) and `k = 0.50` (crossing full bid).

---

## 4. Inference & Binding Promotion Rules

Monthly equal-weighted portfolio returns across all active symbols in each cycle are formed (`~74` non-overlapping monthly cycles from `2020-03` to `2026-05`). All 95% confidence intervals use **month-clustered bootstrap** (`10,000` resamples, fixed seed `20261220`).

- **Primary Pass Rule (Conditional Arm `COND` vs Buy-and-Hold `BH` and Always-Write `AW`):**
  1. `ΔSharpe(COND - BH)` 95% CI lower bound `> 0.0`, **OR** (`ΔSharpe(COND - BH) > 0.0` AND annualized net excess return `COND - BH` 95% CI lower bound `> 0.0`).
  2. `COND` outperforms `AW` on point net CAGR (`CAGR_COND > CAGR_AW`) AND point Sharpe (`Sharpe_COND > Sharpe_AW`).
  3. Conditional overwrite rate is selective (`15% <= write_rate <= 85%` of symbol-months).

### Verdict Mapping
- **`VALIDATED`:** All 3 primary conditions pass on the 15-symbol portfolio at `k = 0.35`. Eligible for TFSA covered-call overlay playbook.
- **`LEAD`:** `COND` beats `AW` cleanly and improves drawdown/Sharpe on point estimates, but `ΔSharpe(COND - BH)` 95% CI crosses zero. Display as context/coaching only (do not promote as an alpha playbook).
- **`NULL` / `CLOSED`:** Otherwise (`BH` dominates or `COND` fails to beat `AW`). Mark `dolt_options.db` 2020-2026 covered-call grid as spent; do not re-tune deltas or VRP thresholds on this sample.
