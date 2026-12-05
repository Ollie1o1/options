# Do the stock and ETF odds come true? — RESULT

**Registration:** `docs/PREREG_EQUITY_ODDS_CALIBRATION_20261204.md` (committed `1429257`, data note `e936cf3`).
**Run once, 2026-12-04** with `opt odds validate --run` (298 seconds); sessions through 2026-12-02.

## Verdict

**Universe A, ETFs: PASS** at 5 and 21 sessions. **Universe B, single stocks: FAIL**: at 5 sessions the ranges were a
little too narrow (held 47/77/94% of weeks against 50/80/95%), which the very large sample could detect; at 21 sessions
B passed. Both universes beat counting history at both horizons. Nothing here forecasts direction.

## Ranges and skill

Coverage is the share of windows whose last close fell inside the band; tolerance is 2.5 date-resampled standard errors.
Skill is the Brier skill of the touch odds against history counting, with its 95% interval.

| | Windows (dates) | 50% band | 80% band | 95% band | Skill |
|---|---|---|---|---|---|
| **ETFs, 1 week, model** | 16,472 (568) | 49.2% ✓ | 79.3% ✓ | 94.9% ✓ | **+6.3%** [+4.9, +8.1] |
| ETFs, 1 week, 20-day volatility | 16,472 | 50.6% | 78.7% | **92.8%** ✗ | +3.8% [+2.1, +5.8] |
| **ETFs, 1 month, model** | 3,277 (113) | 47.2% ✓ | 79.1% ✓ | 95.5% ✓ | **+5.6%** [+3.2, +8.4] |
| ETFs, 1 month, 20-day volatility | 3,277 | 48.4% | 77.8% | 92.4% | +3.2% [+0.4, +5.9] |
| **Stocks, 1 week, model** | 27,840 (464) | **47.3%** ✗ | **77.4%** ✗ | **93.6%** ✗ | **+5.1%** [+4.0, +6.4] |
| Stocks, 1 week, 20-day volatility | 27,840 | 50.6% | 77.9% ✗ | 91.3% ✗ | +0.3% [−1.1, +1.9] |
| **Stocks, 1 month, model** | 5,580 (93) | 47.9% ✓ | 79.0% ✓ | 94.7% ✓ | **+4.4%** [+2.3, +7.2] |
| Stocks, 1 month, 20-day volatility | 5,580 | 48.5% | 77.6% | 91.6% ✗ | −0.3% [−3.2, +3.2] |

Tolerances: ETFs ±2.2 / ±2.0 / ±1.1 points at a week and ±4.7 / ±4.4 / ±2.4 at a month; stocks ±1.8 / ±1.8 / ±1.0 at a
week and ±3.2 / ±3.4 / ±2.5 at a month. The "20-day volatility" rows are what the Decision Hub's scenarios use today
(reported, not part of the rule).

**Stocks in earnings weeks** (2,230 windows): ranges 48.7 / 77.7 / 92.5%, skill +11.3% [+10.1, +12.6]. **Other weeks**
(25,610): 47.2 / 77.4 / 93.7%, skill +4.3%. The narrowness is not from earnings; the earnings step helped most.

## When it said X, how often did the touch happen?

| Model said | ETFs, 1 week | Stocks, 1 week | Stocks, 1 month |
|---|---|---|---|
| 0–10% | 1.9% → 1.9% | 3.0% → 4.0% | 3.1% → 4.0% |
| 20–30% | 24.7% → 23.9% | 24.9% → 26.6% | 24.9% → 28.3% |
| 40–50% | 45.0% → 43.2% | 44.8% → 44.9% | 45.1% → 48.0% |
| 60–70% | 64.6% → 59.3% | 64.6% → 60.9% | 64.5% → 63.9% |
| 80–90% | 83.6% → 72.6% | 83.7% → 74.1% | 83.9% → 84.4% |

For single stocks, small touch odds came true a little more often than said (the narrow ranges again). For both,
the rare very high odds (above 60%) came true less often than said.

## Reported, not part of the rule

- **Options market, SPY (VIX):** VIX ranges were too wide (1 week: 63.6 / 91.4 / 98.2%; the 80% range was 1.31x the
  model's). Touch skill +4.0% [−1.2, +8.7], against the model's +12.2% [+8.8, +15.8] on the same 568 weeks. Options
  charged for more movement than happened, as they usually do.
- **Earnings-day moves** (2,222 reactions inside a weekly window): the model said a move of 5% or more either way
  27.3% of the time, and it happened 30.0%; 10% or more: said 5.2%, happened 5.8%. Slightly under-called.
- **A basket's bad week:** for an equal-weight basket of the ETFs, the joint simulation's 1-in-20 bad week was breached
  in 4.0% of 568 weeks (5% claimed). Adding up each ETF's own 1-in-20 week breached only 1.4%: it overstates a
  diversified basket's risk about threefold.
- Fallback fits: ETFs 348 + 69, stocks 210 + 32 (the registered default was used). Stocks with a reaction in the window
  but fewer than 4 past ones: 8 + 6. Windows with two reactions: 6 + 47 (the first was drawn). No origin was skipped.
- GOOGL and GOOG are one company; BIDU and XOM had no usable earnings filings (as recorded before the run).

## Limits

- Prices in 2016 to 2026 were not unseen; earlier studies read their direction. This test read only move sizes and
  touches with the model fixed before the run.
- Earnings timing comes from SEC filing times. A few 8-K item 2.02 filings are not quarterly reports.
- The stock failure is small but real. It is the same direction as the crypto result (rare moves slightly under-called)
  and is larger for single stocks.

## Effect on the desk (as registered)

- **ETF odds** are labelled checked (1 week and 1 month).
- **Single-stock odds** are labelled as having failed this check, a little too narrow at one week, to be treated as
  rough. They are still shown because the method they replace (20-day volatility) did worse on the same weeks. The
  model is not changed; a wider stock model would be a new question.
- **Bad-week sizing** uses the same label as the symbol; the basket figure is descriptive.
- Nothing forecasts direction, changes a pick tier or size rule, or can authorize real money. A forward re-check on
  windows from 2026-12-07 may be run on 2027-06-01.
