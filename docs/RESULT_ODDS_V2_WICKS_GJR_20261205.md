# Does Odds Engine v2 (GJR-GARCH + Empirical OHLC Wicks) beat baseline GARCH(1,1)? — RESULT

**Registration:** `docs/PREREG_ODDS_V2_WICKS_GJR_20261205.md` (committed `042f738`; bit-identical `lfilter` speedup committed `4c78af9` before running).
**Run once, 2026-12-05** with `python -m src.odds.v2_study --run`; 10 unread pre-2016 ETFs (`TLT`, `GLD`, `XLE`, `XLF`, `XLK`, `XLV`, `EEM`, `VNQ`, `SMH`, `XBI`) strictly through `2015-12-31`.

## Verdict

**FAIL on the registered composite rule (CLOSED; live Odds remain strictly on v1), with a strong touch-skill finding.**

- **Touch Brier skill vs. v1 (PASSED strongly):** v2 beat the baseline symmetric GARCH(1,1) + Brownian bridge by **+1.59%**, 95% CI **[+1.17%, +2.02%]** across **6,340 weekly windows** (780 dates), with **0** optimizer fallbacks (vs. **310** for v1).
- **Band coverage (FAILED strictly on both v2 and v1):** Both models slightly *over-covered* the 80% and 95% terminal bands in pre-2016 post-2008 windows (`v2`: **51.2% / 82.6% / 96.2%**, `v1`: **51.1% / 82.3% / 96.1%**, outside `80% ± 1.9%` and `95% ± 0.9%`). Because the registered promotion rule required all three bands to fall inside `2.5` SEs, the study is recorded **CLOSED** without moving the goalposts.

## Full Comparison (`h = 5` sessions, 6,340 windows across 780 dates)

Intervals resample whole origin dates (10,000 draws, `BOOT_SEED = 20261207`); tolerance is `2.5` date-clustered SEs.

| Model | 50% band | 80% band | 95% band | Touch Brier | Skill vs. v1 (95% CI) | Fallbacks | 0–10% rare touch (said → happened) |
|---|---|---|---|---|---|---|---|
| **v1 baseline** (GARCH + Brownian bridge) | 51.1% ✓ | 82.3% ✗ | 96.1% ✗ | 0.097445 | — | 310 | 2.15% → 1.87% |
| **Ablation: GJR-GARCH + Brownian bridge** | 51.1% ✓ | 82.3% ✗ | 96.3% ✗ | 0.096242 | **+1.23%** [+0.86%, +1.63%] ✓ | 0 | 2.16% → 1.86% |
| **v2 full** (GJR-GARCH + empirical OHLC wicks) | 51.2% ✓ | 82.6% ✗ | 96.2% ✗ | 0.095898 | **+1.59%** [+1.17%, +2.02%] ✓ | 0 | 2.20% → 1.88% |

## What the Ablation Shows

1. **Asymmetric variance (GJR-GARCH) delivered ~78% of the touch-odds gain** (`+1.23%` Brier skill over symmetric GARCH) and eliminated all 310 optimizer fallbacks.
2. **Paired empirical OHLC wick replay added another +0.35% touch Brier skill** on top of GJR-GARCH (`+1.23%` → `+1.59%`) with zero extra fitted parameters.
3. **Why both models were ~1–2.5 pts wide in 1999–2015:** 2008 crisis shocks lingered inside the trailing 1,000-session residual window through 2012, slightly widening 80%/95% ranges during calmer recovery years. Notably, that slight wideness runs in the exact direction needed to address single-stock 1-week narrowness (`47.3 / 77.4 / 93.6%`), making a clean forward preregistration on single stocks (`2026-12-07..2027-06-01`) or unread Bitstamp BTC (`2014–2019`) worthwhile next.

## Effect on the Desk (as registered)

- Live Equity and Crypto Odds remain **strictly on v1**. `src/odds/model_v2.py` stays isolated as a tested challenger library.
- The 10 pre-2016 ETFs (`TLT`, `GLD`, `XLE`, `XLF`, `XLK`, `XLV`, `EEM`, `VNQ`, `SMH`, `XBI` through `2015-12-31`) are recorded as **spent** for v2 move-size/touch comparison in `configs/research_ledger.json`. The remaining 16 pre-2016 ETFs (`DIA`, `MDY`, `XLB`, `XLI`, `XLP`, `XLU`, `XLY`, `SLV`, `IEF`, `HYG`, `LQD`, `EFA`, `KRE`, `XOP`, `USO`, `UNG`) and Bitstamp `BTC` `2014–2019` remain unread for move-size studies.
