# Does carry on Hyperliquid stock perps beat Treasury bills after costs? — RESULT

**FAIL. Nothing is built.** Three of four conditions failed.

Registered in `docs/PREREG_STOCK_PERP_CARRY_20261130.md`. Estimator `src/crypto_desk/stock_carry_study.py` at `dbdcf26`, run
once on 2026-11-30. One exclusion (the CL name clash) was made and committed before the run. Nothing was changed after reading.

| Condition | Needed | Got | |
|---|---|---|---|
| Newey-West t, positive mean | 1.645 | 0.36 | fail |
| Mean at 2x costs | above 0 | −1.2 bps a week | fail |
| Mean since 2026-08-03 (121 position-weeks) | above 0 | −0.15 bps a week | fail |
| Mean without the best symbol (NVDA) | above 0 | +0.38 bps a week | pass |

46 weeks, 294 position-weeks, 27 symbols, 64% of the capital used. The whole book earned **+0.4% a year over Treasury bills**
(+0.6% on the capital deployed). Worst book week −0.85%.

## Where the money went

Per position-week, on the stock's value: funding +21.9 bps (about 11% a year, close to the published average), everything after
price and liquidations +17.2 bps, costs −4.6 bps. Price gaps between stock and perp averaged only +0.4 bps on carried weeks, so the hedge worked.

**Two liquidations took −96 bps of the book, against +36 bps for the whole sample.** MU (week of 2026-05-04) rose 37% in five sessions
and its perp touched 1.408x the weekly start, just past the 1.40 limit, on a Sunday night. NBIS (week of 2026-08-10) rose 49%.
Both were checked against the stock's own prices and are real moves, not bad prints.

## Reading

- The income is real and the hedge tracks. The trade fails because a once-a-week trader with half margin cannot defend a short
  through a 40% rally, and those happened twice in 46 weeks.
- Ignoring both liquidations, which no one could have known to do, the same rows sum to about 1.3% of the book in 46 weeks
  over bills. That is an upper bound on what better margining could have kept, before it ties up more capital, and it is small.
- The margin model is harsh: it takes the whole 50% margin and sells the stock only at the next decision. MU crossed by 0.6%.
  A different margin level is a new question on a spent grid. It was not computed.
- Funding cooled: the weeks since August were slightly negative.
- One year, one venue. Seeing that the trade lost to its tail in a year of big rallies does not show that it must.

## Effect on the desk

None. No stock-carry list. The grid is spent for stock-perp carry rules. No real money.
