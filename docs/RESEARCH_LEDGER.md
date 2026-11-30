# Research ledger

Generated from `configs/research_ledger.json` by `python -m scripts.research_ledger`. Edit the JSON, not this page.

**2 validated · 2 lead · 7 locked · 5 inconclusive · 9 null · 18 closed · 3 recorded** across 46 questions.

## Status meanings

- **VALIDATED** — Passed its registered rule.
- **LEAD** — Passed part of its rule; kept for forward tracking only.
- **LOCKED** — Forward study collecting data; no outcome may be read before its date.
- **INCONCLUSIVE** — Underpowered or mixed; the design could not separate the arms.
- **NULL** — No difference established; the interval includes zero.
- **CLOSED** — Failed its registered rule; do not re-test the same idea as if new.
- **RECORDED** — Outcome is in the linked documents and is not summarized here.

## Studies

| Status | Question | Finding | Interval (MDE at 80% power) | Registration | Results |
|---|---|---|---|---|---|
| VALIDATED | Are option spreads wider early in the session? | 09:45 ET spreads are much wider; 12:00 and 15:45 ET are the most liquid. | — | [PREREG_H4_INTRADAY_OPTIONS_EXEC_20261127](PREREG_H4_INTRADAY_OPTIONS_EXEC_20261127.md) | [RESULT_H4_INTRADAY_OPTIONS_EXEC_20261127](RESULT_H4_INTRADAY_OPTIONS_EXEC_20261127.md) |
| VALIDATED | Volatility-managed sector rotation for the core sleeve | Passed; the dashboard labels it the validated core allocation (VM_OUTLOOK_TOP3). | — | [PREREG_VOL_MANAGED_OUTLOOK_20261124](PREREG_VOL_MANAGED_OUTLOOK_20261124.md) | [RESULT_VOL_MANAGED_OUTLOOK_20261124](RESULT_VOL_MANAGED_OUTLOOK_20261124.md) |
| LEAD | Do uptrend pullbacks in shares earn after costs? | Positive absolute holdout return; no excess over SPY on the same days. | — | [PREREG_EQUITY_PULLBACKS_20261124](PREREG_EQUITY_PULLBACKS_20261124.md) | [RESULT_EQUITY_PULLBACKS_20261124](RESULT_EQUITY_PULLBACKS_20261124.md) |
| LEAD | SPY 60–120 DTE 5%-wide bull put (O1) after realistic fills | Crossed fills failed by 27 bps; limit fills at k = 0.35 passed. Tracked by the forward fill experiment. | — | [PREREG_OPTIONS_DTE_AND_PRE_EARNINGS_20261124](PREREG_OPTIONS_DTE_AND_PRE_EARNINGS_20261124.md) | [RESULT_ODX_WIDE_60_120_20261124](RESULT_ODX_WIDE_60_120_20261124.md) |
| LOCKED | Do the four crypto perp playbooks earn after costs over 680 out-of-sample days? | Registered; the estimator has not been run. | — | [PREREG_CRYPTO_PLAYBOOKS_20261129](PREREG_CRYPTO_PLAYBOOKS_20261129.md) | — |
| LOCKED until 2027-06-01 | Do crypto playbook signals earn in the forward shadow book? | Counts only until the read date and 30 closed trades over 12 entry weeks per playbook. | — | [PREREG_CRYPTO_PLAYBOOKS_20261129](PREREG_CRYPTO_PLAYBOOKS_20261129.md) | — |
| LOCKED until 2027-05-25 | Do Discover lenses' picks beat their benchmarks going forward? | Counts only until 26 complete lens-weeks. | — | [PREREG_DISCOVER_LENS_FORWARD_20261125](PREREG_DISCOVER_LENS_FORWARD_20261125.md) | — |
| LOCKED | Do real O1 orders fill at k ≤ 0.35 of the half-spread? | Forward real-fill tracker; `opt lab` shows progress. | — | [PREREG_O1_FILL_K_20261125](PREREG_O1_FILL_K_20261125.md) | — |
| LOCKED until 2027-01-15 | Post-earnings drift and estimate revisions | Drift arm failed and is closed; the revisions arm is locked until its read date. | — | [PREREG_PEAD_AND_REVISIONS_20261124](PREREG_PEAD_AND_REVISIONS_20261124.md) | [RESULT_PEAD_EQUITY_20261124](RESULT_PEAD_EQUITY_20261124.md) |
| LOCKED until 2027-06-01 | Does sector-relative strength improve breakout forecasts? | Collection starts 2026-11-30; needs 26 weekly observations. | — | [SECTOR_RELATIVE_FORWARD_STUDY](SECTOR_RELATIVE_FORWARD_STUDY.md) | — |
| LOCKED until 2027-03-01 | Generic selector vs liquidity-first baseline, forward | Needs ≥ 12 ISO weeks and ≥ 40 resolved pairs. | — | [PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126](PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md) | — |
| INCONCLUSIVE | Do gated spreads beat a delta-matched shares benchmark? | The interval on the excess contains zero. | — | [PREREG_DELTA_MATCHED_BENCHMARK_20261015](PREREG_DELTA_MATCHED_BENCHMARK_20261015.md) | [RESULT_DELTA_MATCHED_BENCHMARK_20261015](RESULT_DELTA_MATCHED_BENCHMARK_20261015.md) |
| INCONCLUSIVE | Do index bull puts beat single-name bull puts on the same days? | Paired daily difference not separated from zero. | — | [PREREG_INDEX_VS_SINGLE_BULL_PUT_20261015](PREREG_INDEX_VS_SINGLE_BULL_PUT_20261015.md) | [RESULT_INDEX_VS_SINGLE_BULL_PUT_20261015](RESULT_INDEX_VS_SINGLE_BULL_PUT_20261015.md) |
| INCONCLUSIVE | Does the live bull-put rule survive OptionsDX stress tests? | Hold to expiry +0.03% [−2.91%, +2.90%] after adjustment across 927 trades. | +0.03 [-2.91, +2.90] % return on risk, adjusted (MDE ±4.15) | [PREREG_LIVE_BULL_PUT_ODX_STRESS_20261015](PREREG_LIVE_BULL_PUT_ODX_STRESS_20261015.md) | [RESULT_LIVE_BULL_PUT_ODX_STRESS_20261015](RESULT_LIVE_BULL_PUT_ODX_STRESS_20261015.md) |
| INCONCLUSIVE | O1 on more ETFs and ATM call calendars | Multi-ETF O1 underpowered but consistent; calendars closed. | — | [PREREG_MULTI_ETF_O1_AND_CALENDARS_OPRA_20261127](PREREG_MULTI_ETF_O1_AND_CALENDARS_OPRA_20261127.md) | [RESULT_MULTI_ETF_O1_AND_CALENDARS_OPRA_20261127](RESULT_MULTI_ETF_O1_AND_CALENDARS_OPRA_20261127.md) |
| INCONCLUSIVE | Do no-stop policies help bull puts or bear calls? | Hypothesis was chosen after seeing results; the detection floor was about +1.2% of capital at risk per trade. | — | [PREREG_POLICY_LAB_NOSTOP_20260928](PREREG_POLICY_LAB_NOSTOP_20260928.md) | [POLICY_LAB_RESULT_NOSTOP_BULLPUT_20260928](POLICY_LAB_RESULT_NOSTOP_BULLPUT_20260928.md) · [POLICY_LAB_RESULT_NOSTOP_BEARCALL_20260928](POLICY_LAB_RESULT_NOSTOP_BEARCALL_20260928.md) |
| NULL | Do combined features beat single features? | Neither structure cleared |t| ≥ 3 on the holdout. | — | [PREREG_ENSEMBLE_20260905](PREREG_ENSEMBLE_20260905.md) | [ENSEMBLE_RESULT_20260907](ENSEMBLE_RESULT_20260907.md) |
| NULL | Does the friction gate's cutoff change outcomes (regression discontinuity)? | t = 0.18 on the primary design (5-day horizon, ±0.05 bandwidth). | — | [PREREG_GATE_RD_20260902](PREREG_GATE_RD_20260902.md) | [GATE_RD_RESULT_20260902](GATE_RD_RESULT_20260902.md) |
| NULL | Does a ~90-day call beat a ~30-day call over the same week? | No separation per dollar; the later call lost less in bad weeks (10th percentile −36% vs −59%). | +0.59 [-2.96, +4.35] % per dollar paid (MDE ±5.22) | [PREREG_LATER_EXPIRY_20261128](PREREG_LATER_EXPIRY_20261128.md) | [RESULT_LATER_EXPIRY_20261128](RESULT_LATER_EXPIRY_20261128.md) |
| NULL | Does the outlook composite improve option candidate selection? | Clustered t = 0.446 after residualizing credit richness. | — | [PREREG_OUTLOOK_FEATURE_20260905](PREREG_OUTLOOK_FEATURE_20260905.md) | [OUTLOOK_FEATURE_RESULT_20260905](OUTLOOK_FEATURE_RESULT_20260905.md) |
| NULL | Does a tighter-spread call beat the nearest-strike call? | 222 pairs over 74 weeks; 43 identical picks. | +0.07 [-0.38, +0.51] % of baseline starting cost (MDE ±0.64) | [PAPER_CALL_COMPARISON](PAPER_CALL_COMPARISON.md) | [PAPER_CALL_COMPARISON](PAPER_CALL_COMPARISON.md) |
| NULL | Do exit and sizing policies change recorded spread outcomes? | Nothing promoted; no configuration change authorized. | — | [PREREG_POLICY_LAB_20260925](PREREG_POLICY_LAB_20260925.md) | [POLICY_LAB_RESULT_20260925](POLICY_LAB_RESULT_20260925.md) · [POLICY_LAB_FINDINGS_20260928](POLICY_LAB_FINDINGS_20260928.md) |
| NULL | Do pullback picks beat same-sector peers on the same days? | Selection not separated from sector exposure; uptrend peers −0.01%. | +0.12 [-0.06, +0.30] % per trade (MDE ±0.26) | [PREREG_PULLBACK_PEERS_20261128](PREREG_PULLBACK_PEERS_20261128.md) | [RESULT_PULLBACK_PEERS_20261128](RESULT_PULLBACK_PEERS_20261128.md) |
| NULL | Does the sleeve's rebalance clock or overnight selloff timing matter? | All rebalance clocks were equivalent; intraday and gap selloffs were not separated from each other. | — | [PREREG_REBALANCE_TIMING_AND_OVERNIGHT_20261127](PREREG_REBALANCE_TIMING_AND_OVERNIGHT_20261127.md) | [RESULT_REBALANCE_TIMING_AND_OVERNIGHT_20261127](RESULT_REBALANCE_TIMING_AND_OVERNIGHT_20261127.md) |
| NULL | Generic bull-put selector vs liquidity-first baseline, Dolt history | Interim, 10 of 17 symbols: no difference; 89% identical picks. | +0.03 [-0.17, +0.22] % return on risk (MDE ±0.28) | [PREREG_SELECTOR_BASELINE_DOLT_HISTORY_20261126](PREREG_SELECTOR_BASELINE_DOLT_HISTORY_20261126.md) | [RESULT_SELECTOR_BASELINE_DOLT_HISTORY_INTERIM_20261126](RESULT_SELECTOR_BASELINE_DOLT_HISTORY_INTERIM_20261126.md) · [AUDIT_DOLT_SPOT_RESULT_20261127](AUDIT_DOLT_SPOT_RESULT_20261127.md) |
| CLOSED | Biotech run-ups and insider buying as share signals | Both hypotheses failed. | — | [PREREG_BIOTECH_RUNUP_AND_INSIDER_20261124](PREREG_BIOTECH_RUNUP_AND_INSIDER_20261124.md) | [RESULT_BIOTECH_RUNUP_20261124](RESULT_BIOTECH_RUNUP_20261124.md) |
| CLOSED | Which DTE bucket earns after delta adjustment and fills? | 0DTE, weekly and 8–30 DTE short premium lost after delta adjustment despite 68–85% win rates. | — | [PREREG_DTE_CURVE_AND_0DTE_OPRA_20261127](PREREG_DTE_CURVE_AND_0DTE_OPRA_20261127.md) | [RESULT_DTE_CURVE_AND_0DTE_OPRA_20261127](RESULT_DTE_CURVE_AND_0DTE_OPRA_20261127.md) |
| CLOSED | Earnings volatility trades and gate-passed bear calls | Earnings: 0 of 3 pass. Bear calls: one arm failed, so not a pass. | — | [PREREG_EARNINGS_AND_BEAR_CALL_20261109](PREREG_EARNINGS_AND_BEAR_CALL_20261109.md) | [RESULT_EARNINGS_AND_BEAR_CALL_20261109](RESULT_EARNINGS_AND_BEAR_CALL_20261109.md) |
| CLOSED | Does holding earnings trades to expiry help? | 0 of 3 pass; holding to expiry made results worse. | — | [PREREG_EARNINGS_TO_EXPIRY_20261109](PREREG_EARNINGS_TO_EXPIRY_20261109.md) | [RESULT_EARNINGS_TO_EXPIRY_20261109](RESULT_EARNINGS_TO_EXPIRY_20261109.md) |
| CLOSED | Do EDGAR quality and buyback signals beat their benchmarks? | All three arms failed; kept as a descriptive watchlist only. | — | [PREREG_EDGAR_QUALITY_BUYBACKS_20261127](PREREG_EDGAR_QUALITY_BUYBACKS_20261127.md) | [RESULT_EDGAR_QUALITY_BUYBACKS_20261127](RESULT_EDGAR_QUALITY_BUYBACKS_20261127.md) |
| CLOSED | Would a tighter friction gate raise per-trade results? | H1 and H2 failed; do not tighten the gate. | — | [PREREG_FRICTION_SWEEP_20260928](PREREG_FRICTION_SWEEP_20260928.md) | [FRICTION_SWEEP_RESULT_20260928](FRICTION_SWEEP_RESULT_20260928.md) · [BENCHMARK_RESULT_20260928](BENCHMARK_RESULT_20260928.md) |
| CLOSED | Do hedged index volatility structures pay? | 0 of 3 pass. | — | [PREREG_HEDGED_INDEX_VOL_20261109](PREREG_HEDGED_INDEX_VOL_20261109.md) | [RESULT_HEDGED_INDEX_VOL_20261109](RESULT_HEDGED_INDEX_VOL_20261109.md) |
| CLOSED | Does holding index bull puts to expiry improve results? | Failed decision rule §3 step 2. | — | [PREREG_INDEX_HOLD_TO_EXPIRY_20261015](PREREG_INDEX_HOLD_TO_EXPIRY_20261015.md) | [RESULT_INDEX_HOLD_TO_EXPIRY_20261015](RESULT_INDEX_HOLD_TO_EXPIRY_20261015.md) |
| CLOSED | Late-day fade and premarket/open timing in index ETFs | The fade failed with the opposite sign; open and premarket rules were null. | — | [PREREG_INTRADAY_LATE_DAY_AND_OPEN_20261127](PREREG_INTRADAY_LATE_DAY_AND_OPEN_20261127.md) | [RESULT_INTRADAY_LATE_DAY_AND_OPEN_20261127](RESULT_INTRADAY_LATE_DAY_AND_OPEN_20261127.md) |
| CLOSED | Do non-earnings breakouts continue? | Failed both hypotheses at all three horizons on both strata. | — | [PREREG_NON_EARNINGS_BREAKOUT_20261124](PREREG_NON_EARNINGS_BREAKOUT_20261124.md) | [RESULT_NON_EARNINGS_BREAKOUT_20261124](RESULT_NON_EARNINGS_BREAKOUT_20261124.md) |
| CLOSED | O1-style spreads on TLT, QQQ, IWM over 11 years | All six non-SPY arms closed; SPY remains the only O1 lead. | — | [PREREG_OPRA_10YR_TLT_QQQ_IWM_20261127](PREREG_OPRA_10YR_TLT_QQQ_IWM_20261127.md) | [RESULT_OPRA_10YR_TLT_QQQ_IWM_20261127](RESULT_OPRA_10YR_TLT_QQQ_IWM_20261127.md) |
| CLOSED | Does term structure predict short-premium outcomes (OptionsDX history)? | H1 failed the promotion rule even though the sign held out of sample. | — | [PREREG_OPTIONSDX_20260811](PREREG_OPTIONSDX_20260811.md) | [OPTIONSDX_RESULTS_20260811](OPTIONSDX_RESULTS_20260811.md) |
| CLOSED | Do pre-earnings run-ups pay in shares or options? | Failed for all three claimants. | — | [PREREG_OPTIONS_DTE_AND_PRE_EARNINGS_20261124](PREREG_OPTIONS_DTE_AND_PRE_EARNINGS_20261124.md) | [RESULT_PRE_EARNINGS_RUNUP_20261124](RESULT_PRE_EARNINGS_RUNUP_20261124.md) |
| CLOSED | Can per-trade models calibrate win probabilities? | Per-trade logistic models failed calibration; regime and per-DTE base rates are shown instead. | — | [PREREG_PROBABILITY_CALIBRATION_20261127](PREREG_PROBABILITY_CALIBRATION_20261127.md) | [RESULT_PROBABILITY_CALIBRATION_20261127](RESULT_PROBABILITY_CALIBRATION_20261127.md) |
| CLOSED | Should pullbacks filter out overnight gap-downs? | Both hypotheses failed with the opposite sign; do not filter gap-downs. | — | [PREREG_PULLBACK_INTRADAY_VS_GAP_20261127](PREREG_PULLBACK_INTRADAY_VS_GAP_20261127.md) | [RESULT_PULLBACK_INTRADAY_VS_GAP_20261127](RESULT_PULLBACK_INTRADAY_VS_GAP_20261127.md) |
| CLOSED | Does intraday or HAR volatility improve the sleeve over RV20? | Both claimants failed; the live sleeve keeps RV20. | — | [PREREG_SLEEVE_INTRADAY_VOL_20261127](PREREG_SLEEVE_INTRADAY_VOL_20261127.md) | [RESULT_SLEEVE_INTRADAY_VOL_20261127](RESULT_SLEEVE_INTRADAY_VOL_20261127.md) |
| CLOSED | Short-squeeze path signals in shares | Failed across all arms. | — | [PREREG_SQUEEZE_PATH_EQUITY_20261124](PREREG_SQUEEZE_PATH_EQUITY_20261124.md) | [RESULT_SQUEEZE_PATH_EQUITY_20261124](RESULT_SQUEEZE_PATH_EQUITY_20261124.md) |
| CLOSED | Do three sleeve refinements beat the live rotation? | All three arms failed; the live sleeve is unchanged. | — | [PREREG_VM_OUTLOOK_V2_20261127](PREREG_VM_OUTLOOK_V2_20261127.md) | [RESULT_VM_OUTLOOK_V2_20261127](RESULT_VM_OUTLOOK_V2_20261127.md) |
| RECORDED | Do gate-passed candidates beat refused ones within the same chain? | Per-strategy separation is in the result; an earlier long-put inversion was an artifact and is retracted. | — | [PREREG_GATE_SEPARATION_20260929](PREREG_GATE_SEPARATION_20260929.md) | [GATE_SEPARATION_RESULT_20260929](GATE_SEPARATION_RESULT_20260929.md) |
| RECORDED | Does the candidate ranker order outcomes? | Specification and outcome definitions; see the linked documents. | — | [PREREG_RANKER_TEST](PREREG_RANKER_TEST.md) | [PREREG_RANKER_TEST_SPEC](PREREG_RANKER_TEST_SPEC.md) |
| RECORDED | Does structure profitability differ by sector? | The segment result and its robustness checks are written into the registration. | — | [PREREG_SECTOR_CONDITIONING_20260813](PREREG_SECTOR_CONDITIONING_20260813.md) | — |

## Data already read

A historical sample answers one registered question. Reusing it for the next idea raises the chance of a false lead, so these are treated as spent.

- **OPRA cbbo-1m, SPY/QQQ/IWM, Wednesdays 2025-01-08..2026-09-23 at 15:45 ET (Feb-Apr 2026 excluded)** — read by paper-call-comparison, later-expiry. Spent. A new question on this grid needs a fresh forward prereg, not another historical read.
- **data/equity_ohlcv.db pullback holdout, signals from 2023-01-24** — read by equity-pullbacks, pullback-intraday-vs-gap, probability-calibration, pullback-peers. Spent for pullback variants.
- **SPY 60-120 DTE OPRA bull puts 2024-2026 (O1)** — read by options-dte-o1, multi-etf-o1-calendars, opra-10yr-non-spy, dte-curve-0dte. Spent. O1 continues only through the forward fill experiment.

## Before registering a new study

1. Check this page for the same question or the same data.
2. Estimate the interval width from a comparable study above and compute its MDE with `scripts.research_ledger.min_detectable_effect`. If a plausible effect is smaller than the MDE, collect more data or narrow the question first.
3. Register the rule, then add the entry here before reading any outcome.
