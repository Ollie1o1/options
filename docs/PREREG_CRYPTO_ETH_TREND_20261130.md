# Does the coin-call lean show timing skill on ETH 2016 to 2019? — REGISTRATION

**Frozen 2026-11-30, before any ETH price was read for this question** (seen: dates, day counts and median dollar volume).
Paper only. The rule, costs, statistic and bars are those of `PREREG_CRYPTO_BTC_TREND_20261130.md`, unchanged.

## What differs

- Data: Bitfinex ETH/USD daily candles, 2016-03-09 to 2019-12-31. 1,386 of 1,393 days have trading. Nothing later is requested.
- Decisions: Sundays 2016-06-19 to 2019-12-15 (183 weeks), the first with 100 daily bars behind it.

## Statistic and reading

As registered for Bitcoin: PASS if t ≥ 1.645, rotation p ≤ 0.05, and the mean is positive at 1x and 2x cost. FAIL otherwise.
One run, no changes after. If it passes, a side is supported with at least 30 trades and a positive mean net return per trade.

**Not independent.** ETH moved with Bitcoin, and Bitcoin over the same weeks has been read. A pass is partly the same evidence
again and must not be counted as a second discovery. It can only speak to the size of ETH calls.

**Power.** At Bitcoin's measured Sharpe (1.06, probably flattering) the power is about 64%. FAIL can mean too small to see.

## Effect on the desk (fixed now)

- PASS: ETH calls on a supported side risk 1.0% and say "supported on 2016 to 2019 data, when ETH moved with Bitcoin".
  The other side stays at 0.5%.
- FAIL: ETH calls risk 0.25% and say "weak, failed its history test".
- BTC and SOL calls are unchanged. The forward call log is unchanged.

**Estimator:** `src/crypto_desk/btc_trend_study.py` with the ETH sample (`opt crypto validate-call --coin ETH`).
**Result:** `docs/RESULT_CRYPTO_ETH_TREND_20261130.md`.

## Pre-run data note (2026-11-30, committed before the estimator ran)

Dates, volumes and bar consistency only. 1,386 of 1,393 days have trading; 2016-08-03 to 2016-08-09 are missing (exchange
shutdown). As registered they give no position while any needed window contains them: 16 weeks cannot be measured and count
as zero. No bar is inconsistent or has an isolated spike. The estimator gained a start date; on synthetic histories its
Bitcoin output is identical to the registered version. Nothing else was changed.
