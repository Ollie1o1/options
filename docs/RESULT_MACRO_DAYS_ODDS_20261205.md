# Do macro release days (FOMC, CPI, NFP) require an event adjustment in Equity Odds? — RESULT

**Registration:** `docs/PREREG_MACRO_DAYS_ODDS_20261205.md` (committed `d99c6ea` before running estimator).
**Run once, 2026-12-05** with `python -m src.odds.macro_study --run`; `SPY`, `QQQ`, and `IWM` weekly 5-session windows strictly through `2015-12-31` (`data/equity_ohlcv.db`) and verified `1994–2015` FOMC/CPI/NFP dates (`data/calendars/macro_releases.json`).

## Verdict

**FAIL (not promoted to model adjustment; display-only flag shipped).**

Macro release days did move moderately more than non-macro days (mean absolute daily move **1.09%** vs. **1.02%**, ratio **1.08×**; median **0.76%** vs. **0.68%**, ratio **1.11×**; walk-forward variance ratio `k_event` median **1.09**). However, the unmodified GARCH(1,1) Odds model **already held** its 50/80/95% bands on macro windows (**48.6% / 80.7% / 95.9%**, all within tolerance), and the walk-forward event-day variance multiplier's touch Brier skill over baseline was tiny and not separated from zero (**+0.114%**, 95% CI **[−0.027%, +0.250%]**).

## Ranges and Touch Skill (`h = 5` sessions, 1995–2015)

Intervals resample whole origin dates (10,000 draws, `BOOT_SEED = 20261205`); coverage tolerance is `2.5` date-clustered SEs.

| Subset & model | Windows (dates) | 50% band | 80% band | 95% band | Touch Brier skill vs. baseline (95% CI) |
|---|---|---|---|---|---|
| **Baseline on non-macro windows** | 1,182 (504) | 53.2% ✓ | 84.9% ✗ | 96.9% ✗ | — |
| **Baseline on macro windows** | 1,380 (583) | 48.6% ✓ | 80.7% ✓ | 95.9% ✓ | — |
| **Macro-adjusted on macro windows** | 1,380 (583) | 49.4% ✓ | 81.4% ✓ | 96.2% ✓ | **+0.114%** [−0.027%, +0.250%] ✗ |

## Descriptive Single-Day Move Comparison (SPY / QQQ / IWM, 1994–2015)

- **Macro days (FOMC, CPI, NFP):** 1,747 ticker-sessions; median `|r| = 0.76%`, mean `|r| = 1.09%`.
- **Non-macro days:** 12,171 ticker-sessions; median `|r| = 0.68%`, mean `|r| = 1.02%`.
- **Ratio:** `1.08×` mean (`1.11×` median).

## What This Says

1. **Macro days are real, modest vol bumps — not earnings-sized jumps.** Unlike single-stock earnings (which move 4–8× a typical session and broke unadjusted ranges), FOMC/CPI/NFP add roughly ~8–11% extra daily movement on broad equity ETFs, which the baseline GARCH(1,1) residual pool already absorbs on 5-session windows.
2. **Interestingly, non-macro weeks were slightly over-covered** (84.9% vs. 80%, 96.9% vs. 95%), reflecting the opposite side of pooling macro days into the unconditional residual pool. Because the registered rule tested macro-window improvement and failed its touch-skill CI threshold, no model adjustment is shipped.

## Effect on the Desk (as registered)

- Live Equity Odds (`src/odds/equity_model.py`) remain **unchanged**.
- Upcoming FOMC, CPI, NFP, and PCE releases inside a horizon render as a **display-only `"event inside"` flag** (`src/odds/event_flags.py`), labelled `DESCRIPTIVE` in `configs/probability_labels.json`.
- `SPY`, `QQQ`, and `IWM` `1993–2015` weekly windows are recorded as **spent** for macro-day move-size calibration in `configs/research_ledger.json`. Pre-2016 non-index ETFs (`TLT`, `GLD`, `XLE`, etc.) and Bitstamp `BTC` `2014–2019` remain unread.
