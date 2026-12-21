# Do the ETF Odds hold at one, two and three sessions? — RESULT

**Registration:** `docs/PREREG_ODDS_SHORT_HORIZON_20261221.md` (committed `a6dccbd` before running).
**Run once, 2026-12-21** with `python -m src.odds.short_horizon_study --run`: 16 ETFs unread before 2016, 9,837 weekly
windows on 972 dates, 1997 to 2015.

## Verdict

**FAIL at all three horizons (CLOSED).** Two of the three registered checks passed everywhere. The third, that a stated
touch chance means what it says, failed everywhere: high touch chances were too high.

| Check | 1 session | 2 sessions | 3 sessions |
|---|---|---|---|
| 50% range held | 51.0% | 51.2% | 51.1% |
| 80% range held | 80.0% | 81.8% | 81.6% |
| 95% range held | 94.8% | 96.1% | 96.1% |
| Ranges within the margin | PASS | PASS | PASS |
| Touch odds against counting history (Brier skill, 95% interval) | +6.6% [5.4, 7.9] | +9.3% [7.8, 10.8] | +11.0% [9.3, 12.9] |
| Beats counting | PASS | PASS | PASS |
| Touch chances within 5 points in every tested bucket | **FAIL** | **FAIL** | **FAIL** |

On the reported-only 2.5-standard-error reading, 1 session holds all three ranges; 2 and 3 sessions are slightly too
wide at 95%.

## Where the touch chances were wrong

| Stated chance, average | What happened | Session | Forecasts |
|---|---|---|---|
| 45% | 38% | 1 | 3,571 |
| 55% | 45% | 1 | 2,523 |
| 65% | 53% | 1 | 2,140 |
| 74% | 57% | 1 | 1,097 |
| 83% | 64% | 1 | 356 |
| 55% | 47% | 2 | 2,190 |
| 65% | 56% | 2 | 1,830 |
| 74% | 63% | 2 | 890 |
| 64% | 57% | 3 | 1,441 |
| 74% | 65% | 3 | 615 |

Stated chances below about 40% were within 5 points at every horizon. The error shrinks as the horizon grows. A likely
cause is that the model draws each day's high and low as if trading ran without a break, while an ETF's recorded high
and low cover the open session only. That was not tested here.

## Effect on the desk

- At 1 to 3 sessions the live ETF Odds say **FAILED CHECK** and name what failed. The registration allowed the milder
  word "unchecked"; the stricter one is used.
- The Decision Hub's cost check shows both chances, reaching the break-even move and closing past it, with this warning.
  The closing chance comes from the ranges, which held.
- No model was changed. A correction fitted to this table would need fresh data to test.
- The 16 ETFs before 2016 are now spent for move-size tests.
