# Does the coin-call lean show timing skill on ETH 2016 to 2019? — RESULT

**PASS, narrowly, and mostly on 2017.** Both sides met the registered support rule; only longs are given the larger size.

Registered in `docs/PREREG_CRYPTO_ETH_TREND_20261130.md`. Estimator `src/crypto_desk/btc_trend_study.py` at `76a3308`, run
once on 2026-11-30. Nothing was changed before or after reading.

| | Weekly t | Sharpe | Timing p | Mean per week | Mean at 2x cost | Drawdown |
|---|---|---|---|---|---|---|
| All weeks (183) | +1.82 | +0.97 | 0.030 | +0.143% | +0.131% | 6.2% |

| Side | Trades | Mean net per trade | Winners | Stopped | Supported by the rule |
|---|---|---|---|---|---|
| Long | 73 | +0.333% of capital | 36 | 20 | yes |
| Short | 65 | +0.029% of capital | 35 | 15 | yes |

Returns are on capital with 1% at risk at the stop. The average rotated signal earned +0.004% a week. By year (sum): 2016
(from June) −0.7%, 2017 +19.6%, 2018 +2.9%, 2019 +4.3%. 45 weeks had no lean and 16 could not be measured.

## Reading

- The lean was in ETH at better times than chance placement of the same signal, after costs and 11% a year on longs.
- **About three quarters of the total is 2017.** Outside it the rule earned about 6.6% in two and a half years.
- **This is not a second discovery.** ETH moved with Bitcoin and the same weeks of Bitcoin had been read. Say "consistent
  with the Bitcoin result", not "replicated".
- The long side won 36 of 73 trades. It earns by larger winners, not by being right more often.
- Pre-2020 data does not show that the edge survives today.

## Deviation, in the cautious direction

The registration gives 1.0% to any supported side, and support needed only a positive mean. ETH shorts cleared that with
+0.03% a trade, which at this sample's noise (roughly 0.15% standard error, estimated from the weekly figures) is not
different from zero. That bar was too loose. **ETH shorts stay at 0.5% and are labelled weak.** This was decided after reading the result,
so it is recorded here; it only lowers risk. A future registration should require a t-statistic for each side.

## Effect on the desk

ETH longs risk 1.0%. ETH shorts 0.5%. BTC and SOL are unchanged. The grid is spent for trend rules. No real money.
