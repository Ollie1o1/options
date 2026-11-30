# Do four simple long/short rules earn after costs on unspent crypto history? — RESULT

**All four FAILED discovery. The holdout was not computed and stays unread.**

Registered in `docs/PREREG_CRYPTO_IDEAS_20261130.md`. Estimator `src/crypto_desk/idea_study.py` at `25bc2c6`, run once on
2026-11-30 (15:45 UTC). No parameter was changed. Discovery entries 2020-03-01 to 2023-04-26, about 167 weeks, 295 symbols
including delisted ones.

| Rule | Weekly t | Sharpe | Trades | Net bps per trade | Drawdown | Why it failed |
|---|---|---|---|---|---|---|
| `trend_majors` | +1.96 | +1.10 | 1,650 | +144 | 32% | t below 2.24 |
| `fade_funding` | +1.95 | +1.09 | 706 | +265 | 44% | t below 2.24 and drawdown above 35% |
| `new_listing_short` | +0.72 | +0.40 | 146 | +350 | 47% | t below 2.24 and drawdown above 35% |
| `blowoff_short` | −1.42 | −0.80 | 327 | −263 | 133% | loses |

## Reading

- `trend_majors` and `fade_funding` are positive and stay positive at 2x cost, but four rules were read together and neither
  clears the bar set for that. A one-sided p near 0.025 times four is about 0.10. This is "not shown", not "no effect":
  the design detects a Sharpe near 1.7 with 80% power, and these are near 1.1.
- The sample contains the 2021 mania and the 2022 collapse, so a trend rule was likely to look good in it.
- `trend_majors` earned more long (+200 bps, 944 trades) than short (+69 bps, 706). `fade_funding` earned +366 bps long
  (439) and +101 bps short (267). These splits were not registered and select nothing.
- `blowoff_short` lost on average, with 84 of 327 trades stopped. Shorting a spike is not supported. Buying it was not tested.
- Single trades reached −80% (`trend_majors`) and −193% (`fade_funding`, a short with no stop) of entry notional. With
  leverage those are liquidations. 12% of `blowoff_short` trades have no funding print, mostly same-day stops.

## Limitation found in review (2026-11-30, after the run; nothing was re-run)

66% of the discovery funding prints are stamped 1 to 47 ms after the hour. The estimator compares exact times, so it counts
such a print at the entry instant as paid or received by the new position, and leaves out the matching one at the exit.
It also shifts the `fade_funding` lookback by one print. The error is at most one print at each end of a trade. It favours
`fade_funding`, which enters when funding is most in its favour, so its failure stands. For the other rules a print is
small beside the averages above and the two ends largely cancel. A new registered question must round the stamps first.

## Effect on the desk

None of these rules is added to the desk. High-risk directions stay labelled unproven. Discovery is spent for these four
rules and variants of them. The holdout (entries 2023-06-01 to 2024-04-26) is unread, and may be used once by a newly
registered question that does not choose among variants using this result.
