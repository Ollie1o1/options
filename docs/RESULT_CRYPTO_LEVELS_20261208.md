# Key highs and lows, draws and momentum pullbacks on unread crypto history — RESULT

**Run once on 2026-12-08** with `opt crypto validate-levels --run` (report `reports/crypto_levels_20261208T170214.json`),
as registered in `docs/PREREG_CRYPTO_LEVELS_20261208.md` (commits 9448e02 and 35a4f01, before any holdout price was
read). Binance USDT perps, origins and signals 2023-06-01 to 2024-04-26. This spent the last unread crypto window before
2024-06-13. Paper only.

## Readings

| Question | Statistic | Reading |
|---|---|---|
| H1: are unswept highs and lows touched more often than volatility alone says? | +0.17 points a week, t 0.66, 47 weeks | **NO DIFFERENCE** |
| H1b: do touched levels turn price back more often than other prices? | -1.9 points, t -1.31 | **NO DIFFERENCE** |
| H2 long: pullback to the up-leg's midpoint under a long lean, target the leg's high | +5.6 R a week (+5.2 at 2x costs), t 2.37, 1,153 trades | **LEAD** |
| H2 short: the mirror under a short lean | -0.57 R a week, t -0.59, 353 trades | **FAILED** |

## H1 and H1b: levels were not magnets, and they did not hold

- 34,960 draws and 91,466 controls on 5,241 coin-weeks (145 to 232 coins a Monday).
- The registered Odds model was close on these coins too. Controls were touched 17.8% of the time against a predicted
  17.0%, and draws 30.3% against 30.9%.
- No tag, side or lean split reached the bar on draws. For example, levels in the direction of the lean were +1.4 points,
  t 2.44, but needed +3. Last week's highs gave way more often than other prices once touched (H1b -6.7 points, t -2.77),
  but splits cannot change a reading.
- **What it means on the screen:** a key high or low is where stops sit, not where price must go. Its chance of being
  touched this week is what volatility alone says, and that is what the screen shows next to it.

## H2: the long pullback passed, narrowly, and mostly in the rally

| Long trades | Count | Mean R | Win rate | Exits (target / stop / 7 days) |
|---|---|---|---|---|
| All (registered) | 1,153 | +0.24 | 63% | 465 / 107 / 581 |
| Entry within 0.5 ATR of an earlier level (reported only) | 900 | +0.26 | 64% | 399 / 92 / 409 |
| No lean filter (reported only) | 1,595 | +0.16 | 58% | t 1.77, SPECULATIVE |

- Costs averaged 27 bps a trade and funding cost the longs another 27 bps. The result stayed positive at 2x costs.
- It is not a few outliers: without the best 5% of trades the sum is still +215 R of +273 R.
- **It is mostly drift.** 271 R of the 273 R came from November 2023 to March 2024, when crypto rallied hard. From June
  to October 2023 the same rule made +1.4 R on 165 trades. The registration expected this (long leans dominate the
  window). LEAD means tracked forward, not proven, and a falling or flat market may give nothing.
- **The stops are wide.** The median is 21% from entry (10% to 36% for the middle 80%); for BTC, ETH and SOL about
  10%, on only 14 trades. At 1% risk that is a position of about 5% to 10% of the bankroll, effectively under 0.2x
  leverage. Nothing here tested the tight stops that 3x to 5x leverage at 1% risk would need.
- Shorts failed: -0.08 R a trade, losing most in October 2023, when the short leans were squeezed.

## Effect on the desk

- The Levels screen (tab 8, `opt crypto levels`) shows the levels as where stops sit, with the volatility-only touch
  chance, and says they did not draw price in the check.
- The long pullback plan carries **LEAD** and may use the profile's risk per trade. The short plan carries **FAILED**,
  and its risk is capped at 0.5%, as for any rule without a tested edge. Neither is ranked or placed automatically.
- The forward checks are `crypto-liq-map-forward` (liquidation clusters and a forward replication of H1, reads
  2027-06-01) and the pullback plan shown on the screen, which nothing logs yet. Logging it forward is a separate
  registration.
- There is no unread crypto history left before 2024-06-13 at daily resolution. A new crypto question needs forward
  data (Bitstamp BTC 2014-2019 stays unread for move-size questions only).
