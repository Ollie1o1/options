# Do the OI-compression squeeze and persistent carry earn after costs? — REGISTRATION

**Frozen 2026-12-01, before any funding level, price change or return in this sample was computed.** Paper only; nothing here
can authorize real money. Seen before freezing: for each coin, its dates and 14-day dollar volume, and whether the data
services answer for 2023. One live scan was read on 2026-12-01. The author's general knowledge of 2023 and 2024 (a rise into
the March 2024 peak with rich funding) is a bias no registration removes, and it favours carry.

## Why this sample

Hyperliquid from 2024-06-13 on is spent for the four earlier playbooks, and these two rules are relatives of two of them
(short squeeze, funding carry). So they are read only on Hyperliquid **before 2024-06-13**, which nothing here has read.
Binance prices are not used, so the unread Binance holdout stays unread.

## What cannot be tested

- **Book skew.** There is no historical order book. The live rule also needs the book to lean against the crowd, so the
  tested squeeze fires more often than the scanned one.
- **Predicted funding.** It is not archived. Carry decay is judged only by the last 3 prints over the 24 before them.
- **Intraday timing.** Hyperliquid serves no hourly candles this old. Decisions are made once a day at 00:00 UTC, and "24h
  range" is the completed UTC day.
- **Spot legs.** Most coins had no Hyperliquid spot pair then. Carry is priced as if one existed at Tier 0. That is
  optimistic and is the reason for the 2x-cost and crossed conditions.

## Data

Hyperliquid daily candles and hourly funding with premium, delisted coins included. Prints are rounded to the hour.
Open interest is Bybit's 4h series, in contracts: a cross-venue proxy. A coin without it is excluded from the squeeze.
A coin is eligible on a day if its mean dollar volume over the 14 complete days before is at least **$5M**. Today's
leverage limit per coin is applied to the past.

## Rules (fixed, imported from the live code, nothing fitted)

Decisions 2023-08-01 on, entry at that day's open, and early enough to reach the time exit before 2024-06-13. One position a
coin, at most 10, each using a tenth of capital, strongest first (|z|, or funding rate).

| Rule | Signal | Exit |
|---|---|---|
| `oi_compression_squeeze` | last print 2 standard deviations from its 30-day mean (and above 0.00125%/h for crowded longs, below 0 for shorts), OI +10% in 24h, day's range under 1.5 ATR(14), not suppressed by the Bitcoin trend gate. Trade against the crowd, 1x | stop 0.25 ATR beyond the day's extreme (at least 0.5 ATR away), target 2R, or 3 days |
| `persistent_carry` | an 11 bps round trip repaid within 36 hours at the last print, last 3 prints ≥ 80% of the 24 before, net return on capital above 4.5%. Long spot, short perp, leverage by the live rule | day's funding on capital under 4.5% a year, 21 days, or the perp 75% of the way to liquidation |

- A stop beats a target in the same bar and a gap fills at the worse open. When a stop or target ends a trade inside a day,
  that day's funding is charged in full if it costs and credited by half if it pays.
- Carry's price result is the change in premium over oracle. If a daily high reaches liquidation the whole margin is lost, no
  funding is credited that day, and a gain on the spot leg beyond that loss is not credited. Carry is charged 4.5% a year on
  its capital while open.
- **Costs:** Tier 0. *Rest:* 3 bps for the perp, 11 bps for carry; a stop or forced exit pays taker and slippage. *Cross:* taker both ways
  plus slippage of 3 to 35 bps a side by volume (and 15 bps a side for spot). *2x:* twice the rest costs.

## Statistic and reading

Weekly return of the whole book on the rest path, weeks with no position counted as zero; `t` is its mean over its standard
error. Also reported: Sharpe, maximum drawdown, win rate, and the Deflated Sharpe Ratio of trade returns with `n_eff` = the number of
non-overlapping holding intervals and **13 trials** (four playbooks, four ideas, two coin calls, stock carry, and these two).

- **INSUFFICIENT** if there are fewer than 20 trades or `n_eff` is under 10.
- **DEAD** if the mean net return on the rest path is zero or less.
- **LEAD** needs all of: the repository's promotion gate (`src/alloc/report.py`: t ≥ 3, DSR ≥ 0.5), a positive mean crossed, at 2x
  cost and without the best coin, and a drawdown under 35%.
- **SPECULATIVE** otherwise. VALIDATED cannot be reached from history. One run, no changes after.

**Power.** About 45 weeks, so t ≥ 3 needs a Sharpe of about 3.2 and 80% power needs about 4.1. A SPECULATIVE or DEAD squeeze can mean
"too small to see". Carry's weekly noise is small, so it could clear the bar, but a year of one venue shows no venue failure.

## Effect on the desk (fixed now)

The verdict and its numbers go into `configs/crypto_evidence.json`. DEAD is gated and shown as PASS. INSUFFICIENT adds no row: the rule stays untested.
Neither it nor SPECULATIVE can be shown as ACTIONABLE. Live signals are also logged in the shadow book from now on, unread until **2027-06-01**.

**Estimator:** `src/crypto_desk/micro_study.py` (`opt crypto validate-micro`).
**Result:** `docs/RESULT_CRYPTO_MICROSTRUCTURE_SCANNER.md`.

## Pre-run data note (2026-12-01, committed before the estimator ran)

Coverage only. No funding level, price change, signal or return was computed, and no rule changed.

- 73 coins were ever eligible, on 4,949 coin-days. Three of those days have fewer than 24 prints in the day before.
- Bitcoin's bars start 2023-02-26, so its 200-day regime is unknown until about mid-September 2023. As in the live code, an
  unknown regime suppresses nothing, so the squeeze is ungated for the first six weeks.
- NFTI has no Bybit open interest (excluded from the squeeze) and 10 holes in its daily bars; a missing day ends a position.
- YGG has 2 prints with a premium beyond 20%. They are left as they are.
