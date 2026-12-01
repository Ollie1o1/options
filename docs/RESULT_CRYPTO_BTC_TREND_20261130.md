# Does the coin-call trend lean show timing skill on Bitcoin 2014 to 2019? — RESULT

**PASS. Long calls are supported. Short calls are not.**

Registered in `docs/PREREG_CRYPTO_BTC_TREND_20261130.md`. Estimator `src/crypto_desk/btc_trend_study.py` at `596678e`, run
once on 2026-11-30 (20:35 UTC). Nothing was changed before or after reading.

| | Weekly t | Sharpe | Timing p | Mean per week | Mean at 2x cost | Drawdown |
|---|---|---|---|---|---|---|
| All weeks (311) | +2.58 | +1.06 | 0.020 | +0.144% | +0.125% | 7.6% |

| Side | Trades | Mean net per trade | Winners | Stopped | Supported |
|---|---|---|---|---|---|
| Long | 127 | +0.378% of capital | 73 | 31 | yes |
| Short | 93 | −0.033% of capital | 41 | 25 | no |

Returns are on capital with 1% at risk at the stop. The average rotated signal earned +0.026% a week, so most of the result
is not average exposure. By year (sum): 2014 +3.2%, 2015 +5.9%, 2016 +10.8%, 2017 +16.9%, 2018 −3.0%, 2019 +11.2%.
90 weeks had no lean and 15 had missing bars.

## Reading

- The lean was in Bitcoin at better times than chance placement of the same signal would give, after costs and an 11% a
  year charge on longs.
- **Shorting did not pay**, even though the sample holds the 2014 and 2018 falls.
- The timing test is on the whole signal. The long side was only required to have a positive mean, so part of its return
  is Bitcoin's rise.
- The rotations overlap and are not independent draws, and 2017 alone gives more than a third of the total. This is one
  asset, before most perpetuals and before the ETFs. It does not show that the edge survives today. The closest modern
  reads are weaker: `crypto-ideas` trend (t 1.96, failed) and Hyperliquid momentum (dead), on broader coins and different rules.

## Effect on the desk (as registered)

BTC long calls risk 1.0%. BTC short calls and all ETH and SOL calls risk 0.5% and are labelled weak. This grid is spent for
trend rules. No real money.
