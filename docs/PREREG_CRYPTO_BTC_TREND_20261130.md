# Does the coin-call trend lean show timing skill on Bitcoin 2014 to 2019? — REGISTRATION

**Frozen 2026-11-30, before the price history was downloaded.** The data source was probed once and returned two daily bars
from January 2012, outside the sample. Paper only; nothing here can authorize real money.

## Why this grid

The 2020+ Binance and 2024+ Hyperliquid grids are spent for trend rules. Bitstamp BTC/USD daily candles for 2014 to 2019
have not been read by any study here. They precede most perpetuals, so a pass would support the rule's logic, not today's
costs. Everyone, including the author, knows Bitcoin rose enormously in 2013 to 2017 and fell in 2014 and 2018; that bias
cannot be removed, so the test is about **timing beyond average exposure**, not about making money in a rising market.

## Rule (fixed; the same one the card shows)

- Bars: Bitstamp BTC/USD daily, UTC. Decisions at the close of each Sunday from 2014-01-05 to 2019-12-15. Earlier bars are
  used only to warm up. Nothing after 2019-12-31 is requested. A bar with zero volume counts as missing.
- +1 if the 28-day return is above 0 and the close is above its 100-day simple average (that close included); −1 if both
  are below; otherwise 0. If any bar needed is missing, no position that week and the week is counted.
- Entry at Monday's open. Exit at the next Monday's open, or at a stop 2 ATR(14) from entry (the desk's `compute_atr` on
  bars through Sunday). A stop is checked from the entry day and fills at the worse of its level and that day's open.
- Weight: 1% of capital lost at the stop, so 0.01 / (stop distance / entry), at most 1.0. No compounding.
- Costs on traded notional: 10 bps a side, plus 10 bps on a stop. Longs also pay 11% a year pro rata; shorts are credited
  nothing. The 2x stress doubles the trading costs.

## Statistic and reading

Weekly net return on capital, weeks without a position counted as zero.

1. `t` = mean / (sd / √weeks), one-sided.
2. Timing: rotate the sequence of signals by every offset from 8 to weeks − 8, keep the prices and costs, and recompute
   the mean. `p` is (1 + rotations with a mean at least as high) / (1 + rotations). Rotation keeps the rule's average
   exposure and persistence and destroys only its timing.

**PASS** if t ≥ 1.645, p ≤ 0.05, and the mean is positive at 1x and 2x cost. **FAIL** otherwise. One run, no changes after.

If it passes, a side is **supported** when it has at least 30 trades and a positive mean net return per trade at 1x cost.

**Power.** About 311 weeks. At t = 1.645 this finds an annual Sharpe near 1.0 with 80% power; published trend results for
this period are near or above that. The rotation test is at best similar. FAIL can mean too small to see.

## Effect on the desk (fixed now)

- PASS: BTC calls on a supported side are labelled "supported on 2014 to 2019 data" and risk 1.0%. Everything else 0.5%.
- FAIL: every call is labelled "weak, failed its history test" and risks 0.25%.

## Forward log

From the first scan after this is committed, one call per coin (BTC, ETH, SOL) per UTC week, on the first scan within 24
hours of Monday 00:00 UTC: side (including no lean), price, stop, option odds. **Outcomes are not computed or shown before
2028-01-03**; counts only. About 55 weeks of three coins that move together cannot establish a hit rate (55% against 50%
needs about 600 independent calls), so the read is descriptive and can only lower a label or size.

**Estimator:** `src/crypto_desk/btc_trend_study.py` (`opt crypto validate-call`).
**Result:** `docs/RESULT_CRYPTO_BTC_TREND_20261130.md`.

## Pre-run data note (2026-11-30, committed before the estimator ran)

Dates, volumes and bar consistency only. 2,341 of 2,344 days have trading; 2015-01-06 to 2015-01-08 are missing (exchange
outage). As registered they give no position while any needed window contains them, about 15 weeks, counted as zero. No
bar is inconsistent or has an isolated spike. Nothing was changed.

## Amendment 2026-12-16: sequential reads

`crypto-coin-call`: joins the two-week reads before its first possible tested look; no read after 2027-06-01. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.

## Estimator note for the forward log, 2026-12-18 (written before any outcome of the log was computed)

The estimator is `src/crypto_desk/coin_call_forward.py`. It is descriptive and is read once on 2027-06-01 by `src/read_days.py`.
Only counts were read while writing it; its tests use synthetic data.

- **How each call is followed.** Each call is traded as the rule trades (`btc_trend_study.trade`):
  - entry at Monday's open, on Hyperliquid daily bars;
  - exit at the next Monday's open, or at a stop set at the call's own stop distance (|price - stop|, 2 ATR) from entry;
  - weight, costs and financing as registered.

  A week without a lean counts as zero. A week with a missing bar is left out and counted.
- **Reported per coin:**
  - the weekly mean and t at 1x and 2x cost;
  - per side: trades, mean net per trade, the share that went the right way, and the stop share next to the call's
    stop-touch odds;
  - the share of weeks that ended below the call's price, next to its `p_below`.
- **Reported across coins:** the pooled weekly mean.
- **No pass rule.** As registered, the read can only lower a label or a size, and that is the owner's decision.
