# Do four simple long/short rules earn after costs on unspent crypto history? — REGISTRATION

**Frozen 2026-11-30, before any Binance archive price was downloaded.** Only file listings (which symbols and months
exist) have been read. Paper only; nothing here can authorize real money.

## Why a new grid

`crypto-playbooks` spent Hyperliquid 2024-06-13 to 2026-11-29. These rules are read on **Binance USDT perpetuals, 2020-01
to 2024-05**, from the public archive (data.binance.vision), which keeps delisted contracts. Nothing dated 2024-06-01 or
later is downloaded or read. The rules below are common public ideas, not fitted to this data. The author's general
knowledge of 2020–2024 crypto history (2021 mania, 2022 collapse) is a bias that no registration removes; the holdout and
the multiple-testing bar are there for that reason.

## Sample

- Symbols ending in `USDT` with no underscore, except stablecoins (USDC, BUSD, TUSD, USDP, FDUSD) and index contracts
  (BTCDOM, DEFI, FOOTBALL, BLUEBIRD). Daily candles and 8-hourly funding prints. A missing day ends the position there.
- A symbol is eligible on a day if its trailing 30-day mean dollar volume is at least $5M with 30 bars of history. The
  new-listing rule uses the mean since listing instead.
- **Discovery:** entries from 2020-03-01 to 2023-04-26, so every position is closed before 2023-06-01.
  **Holdout:** entries from 2023-06-01 to 2024-04-26, last bar 2024-05-31. Holdout outcomes are computed only for rules
  that pass discovery.

## Rules (fixed, nothing fitted)

Signals use bars up to the close of day `t`. Entry is the open of `t+1`. Every position is 10% of capital, unlevered, at
most 10 at a time per rule, one per coin. Candidates are taken in the order given.

| Rule | Signal | Side | Exit |
|---|---|---|---|
| `trend_majors` | each Sunday close, the 10 largest coins by trailing 30-day dollar volume, sign of the 28-day return | long if positive, short if negative | open 7 days later |
| `fade_funding` | trailing 3-day mean funding, annualized, ≥ +100% (or ≤ −100%), largest absolute first | short (long) | open 5 days later |
| `new_listing_short` | 7th daily bar of a coin listed on or after 2020-03-01, mean dollar volume since listing ≥ $5M, largest volume first | short | open 30 days later, or stop 40% above entry |
| `blowoff_short` | day return ≥ +30% on volume ≥ 3x the prior 20-day mean, largest return first | short | open 5 days later, or stop 40% above entry |

A stop fills at the worse of its level and that day's open, and is checked from the entry bar's high. A coin that stops
trading exits at its last close.

## Costs

Per side: 6 bps if the trailing 30-day mean volume is at least $100M, 10 bps if at least $20M, else 20 bps (fees plus
slippage, all market orders). A stop adds 25 bps. Funding prints in the holding period are charged or credited in full on
entry notional; a print missing from the archive counts as zero and the missing share is reported. A 2x-cost stress
doubles the trading costs, not the funding.

## Statistic and reading

The portfolio's calendar-week net return, weeks with no position counted as zero. `t` is mean / (sd / √weeks), one-sided.

- **Discovery passes** if t ≥ 2.24 (one-sided 5% across four rules), the mean is positive at 1x and 2x cost, there are at
  least 100 trades, and drawdown is below 35%.
- **LEAD** if a discovery pass also has, in the holdout, a positive mean at 1x and 2x cost and t ≥ 1.645.
- **SPECULATIVE** if a discovery pass has a positive holdout mean but t < 1.645 (or fails the 2x stress there).
- **FAILED** otherwise. No rule can be VALIDATED from history. One run. No parameter changes after reading.
- Power: with about 165 discovery weeks the design detects an annual Sharpe near 1.7 (t = 2.24 with 80% power), so FAILED
  can mean too small to see.

## Effect on the desk

A LEAD or SPECULATIVE rule may be shown as a source of paper ideas with its label, in a separate change. The high-risk
section uses none of these results unless a rule passes; until then its directions are labelled unproven.

**Estimator:** `src/crypto_desk/idea_study.py` (`opt crypto validate-ideas`).
**Result:** `docs/RESULT_CRYPTO_IDEAS_20261130.md`.

## Pre-run data note (2026-11-30, committed before the estimator ran)

Rules, dates, costs and thresholds are unchanged. A coverage audit read dates, volumes and price levels only:

- 295 symbols, 2020-01-01 to 2024-05-31, all with funding prints. 14,659 monthly files, none failed.
- Monthly archives had holes of one to four days for about 50 symbols (from 2022-02-26 and 2022-04-01). 247 days were
  filled from Binance's daily files. Longer gaps (BNX, ICP, TLM; 21 to 29 days) are left as "a missing day ends the
  position".
- 6,580 zero-volume bars are placeholders around listings and delistings. They count as days without trading.
- 8 bars have a high more than twice the open and close, some of them likely bad prints. They are left as they are; they
  can only trigger the stops of the two short rules, against the rule being tested.
