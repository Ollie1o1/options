# Do the OI-compression squeeze and persistent carry earn after costs? — RESULT

**Persistent carry is DEAD. The OI-compression squeeze is INSUFFICIENT: 18 trades against a minimum of 20, and it lost money.**

Registered in `docs/PREREG_CRYPTO_MICROSTRUCTURE_SCANNER.md`. Estimator `src/crypto_desk/micro_study.py`, run once on 2026-12-01
(21:38 UTC). No parameter was changed before or after reading. Hyperliquid decisions 2023-08-01 to 2024-06-12, 45 weeks, 73 coins.

| | `oi_compression_squeeze` | `persistent_carry` |
|---|---|---|
| Verdict | INSUFFICIENT | DEAD |
| Trades (non-overlapping) | 18 (14) | 188 (38) |
| Net bps per trade: rest / cross / 2x | −134 / −179 / −153 | −89 / −150 / −108 |
| Price or basis bps (clustered se) | −153 (180) | −228 (49) |
| Funding bps | +38 | +144 |
| Weekly t, rest / cross | −0.70 / −0.94 | −2.44 / −3.60 |
| Sharpe | −0.75 | −2.62 |
| Maximum drawdown | 4.3% | 17.5% |
| Win rate | 28% | 72% |
| Deflated Sharpe (13 trials) / undeflated | 0.017 / 0.279 | 0.0001 / 0.067 |
| Worst trade | −8.3% | −28.1% |
| Positive weeks / weeks with a result | 6 / 14 | 19 / 35 |
| Exits | 10 stops, 3 targets, 5 time | 66 faded, 47 price rise, 41 liquidations, 34 time |

## Reading

- **Carry collected its funding and lost it to liquidations.** 72% of trades won, and 41 of 188 (22%) lost the short's margin. A high rate and the
  leverage that keeps liquidation 20% away select coins that are rising fast.
- **That loss leans on the registered liquidation convention.** It marks once a day, gives up the whole margin when a daily high reaches
  liquidation even if the 75% rebalance level came first inside that day, and does not credit a spot gain beyond the loss. A desk
  watching every minute would lose less. How much less was not measured, and cannot be on this sample now. At lower leverage it is a
  different rule.
- **The squeeze has too few trades to judge.** Its clustered standard error is larger than its mean. The 3 longs made money and the 15
  shorts lost; that split was not registered and selects nothing. It was also tested without the live rule's book-skew filter.
- The promotion gate returned `reject` for carry and `insufficient` for the squeeze.
- The Bitcoin regime was unknown on 44 days, trend expansion on 55, compressed on 32 and neutral on 186.

## Effect on the desk

`persistent_carry` is gated `STRATEGY_DEAD` and shown as PASS. The squeeze adds no evidence row: it stays untested, so it can reach WATCH and
never ACTIONABLE. Both keep logging in the shadow book, unread until 2027-06-01. Hyperliquid 2023-08-01 to 2024-06-12 is now spent for carry
and funding-crowding rules.
