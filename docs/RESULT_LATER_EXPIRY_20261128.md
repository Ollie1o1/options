# Result: does a later expiration help over the same holding window?

**Registration:** [PREREG_LATER_EXPIRY_20261128.md](PREREG_LATER_EXPIRY_20261128.md) (committed before the estimator ran).
**Estimator:** `scripts/paper_expiry_comparison.py` · audit: `opt --json lab study expiry-comparison --out audit.json` · aggregates: `configs/later_expiry_study.json`.
**Scope:** SPY, QQQ, IWM near-the-money calls, Wednesdays 2025-01-08..2026-09-23 at 15:45 ET, Feb–Apr 2026
excluded, ask-to-bid fills, $1 per contract per side, shares at 5 bps per side. Historical paper comparison.

## Verdict

**The later expiration did not separate from the earlier one after costs.** Both intervals include zero. The
later expiration did reduce typical losses: it cost about 1.7× as much per contract and lost less of it in bad weeks.

## Primary: 7-day hold (221 matched cases across 74 weeks of 228 planned)

| Per dollar paid, later minus earlier | Mean | 95% four-week moving-block interval |
|---|---:|---:|
| Ask/bid fills plus fees | +0.59% | −2.96% to +4.35% |
| Wider-spread sensitivity (half-spreads × 1.5) | +0.69% | −2.84% to +4.44% |
| Earlier option minus equal-dollar shares | +0.09% | −8.93% to +8.56% |
| Later option minus equal-dollar shares | +0.67% | −4.76% to +5.65% |

| Return on starting dollars | Earlier (≈30 days) | Later (≈90 days) | Shares |
|---|---:|---:|---:|
| Mean | +0.15% | +0.79% | +0.19% |
| Median | −2.36% | −0.26% | +0.38% |
| 10th percentile (a typical bad week) | −58.96% | −35.64% | −2.76% |
| Cases losing ≥ 25% | 79 of 221 | 38 of 221 | 0 |
| Worst | −85.59% | −62.99% | −6.74% |
| Mean starting dollars | $1,121 | $1,934 | — |
| Mean round-trip spread cost | $11.50 | $15.48 | — |

Missing outcomes (7 of 228): 2 missing option exit quotes, 2 without an entry candidate, 1 without a later
expiration within 0.05 delta, 1 missing exit stock bar, 1 missing entry stock bar. Per-year: 2025 −0.19%
[−4.06%, +4.81%]; 2026 +2.21% [−2.68%, +8.85%].

## Secondary: 21-day hold, same entries (209 matched across 70 weeks)

Later minus earlier **+3.54% [−6.36%, +12.13%]**, wider spreads +3.83% [−5.94%, +12.34%]. Earlier arm median
−6.68% and 10th percentile −94.14% (90 of 209 lost ≥ 25%); later arm median +4.80% and 10th percentile −57.03%
(61 of 209). Missing: 6 exits fall in the excluded window, 8 missing exit quotes, and 5 others. The 2026
sub-period interval (+13.33% [+2.64%, +23.28%], 20 weeks) is a diagnostic; this design gives it no authority.

## How to read it

- A later expiration did not earn more per dollar in this sample. In bad weeks it lost a smaller share of a
  larger payment, so dollar losses per contract were closer than the percentages suggest.
- Most of either call's result is directional exposure. Delta-matched shares earned about the same dollars for
  both arms ($47 vs $46 per 7-day case), and the option P&L sits well inside that.
- The sensitivity return divides by the ask/bid starting dollars, so its worst case can fall slightly below −100%.
- Not tested: other underlyings, puts, deeper strikes, holds over 21 days, or live fills. Displayed size is a quote
  observation only.
