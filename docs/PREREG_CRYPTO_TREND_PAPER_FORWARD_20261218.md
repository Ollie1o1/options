# Does the long BTC/ETH trend lean pay on a forward paper record? — REGISTRATION

**Frozen 2026-12-18, before any forward paper week exists.** Paper only: nothing here can authorize real money.

`crypto-btc-trend` and `crypto-eth-trend` passed on 2014–2019 data only (`docs/RESULT_CRYPTO_BTC_TREND_20261130.md`,
`docs/RESULT_CRYPTO_ETH_TREND_20261130.md`); longs carried both, shorts are unsupported. The 2020+ crypto grids are spent
for trend rules, so only forward data can say whether the long side still pays. This study trades it on paper.

It does not read the `crypto-coin-call` log or its option odds (locked, descriptive). It recomputes the same registered
lean from daily bars. Read early only through `src/interim_reads.py` (`docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`);
until the study stops only its decision and counts are shown.

## Rule (the registered history rule, long side only)

- **Coins:** BTC and ETH. **Bars:** Hyperliquid perp daily candles (UTC), the desk's own source
  (`CryptoDesk._candles(coin, "1d", ...)`).
- **Signal:** each Sunday, from the 100 completed daily bars through that Sunday, `coin_call.lean` (28-day return and
  100-day average both up = long). A short or no lean = flat. A missing bar = flat, counted `missing`.
- **Trade:** `src/crypto_desk/btc_trend_study.trade`: enter at Monday's open, leave at the next Monday's open or at a stop
  2·ATR(14) below entry, checked from the entry day, filled at the worse of its level and that day's open. Weight
  `min(1, 0.01 / (stop distance / entry))`. Costs 10 bps a side, plus 10 bps on a stop; 11% a year financing pro rata.
- **Week's return:** the average of BTC's and ETH's net returns on capital (a flat coin counts zero), so the book is
  never levered past 1x.
- **First week:** the signal of Sunday 2026-12-20, entered Monday 2026-12-21.

## Pass rule

- **Primary:** mean weekly return, `t = mean / (sd / √weeks)`, one-sided, against the amendment's sequential bar.
- **Condition:** the mean stays positive at 2x trading costs.
- **Minimum sample:** 12 completed weeks, at least 8 of them with a position.
- **Final read:** 2027-06-01. The history study's rotation timing test is reported once 17 or more weeks exist, as a
  description only.
- **Effect if it passes:** the coin-call label for long BTC/ETH may say "held up forward on paper". Size stays at the
  registered 1%.

## What cannot be sped up, and why

One decision a week on two coins that move together gives about 23 weeks by the read date. In 2014–2019 the rule earned
`t = 2.58` over about 300 weeks; an effect that size would give `t` near 0.7 over 23 weeks. A pass therefore needs a much
larger effect than history showed, and the futility stop is likely to end the study early. There is no unspent
history to use instead (see the ledger's "Data already read").

**Code:** `src/crypto_desk/trend_paper.py` (record, `read`), ledger `data/trend_paper.db`, schedule
`scripts/server/crontab.txt`.

## Decision rule note 2026-12-18

What each outcome leads to (a small real-money execution pilot on a pass, nothing otherwise) is fixed in
`docs/DECISION_RULE_CRYPTO_TREND_20261218.md`, committed before the first paper week. The text above is left as registered.
