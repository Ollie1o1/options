# Does the BTC/ETH trend rule work through US-listed ETFs? — REGISTRATION

**Frozen 2026-12-21, before any week of it exists.** Paper only: nothing here can authorize real money.

Study ID `crypto-trend-etf-paper-forward`. The trend rule was tested on coin prices, which trade every hour of the year
(`docs/RESULT_CRYPTO_BTC_TREND_20261130.md`, `docs/RESULT_CRYPTO_ETH_TREND_20261130.md`). An ETF opens on Monday
morning, closes each night and cannot be sold at a weekend, so its stop can be jumped. The spot-ETF route is therefore
"not covered by the test" (`docs/DECISION_RULE_CRYPTO_TREND_20261218.md` section 2). This records it forward.

## Rule

- **Funds:** IBIT for Bitcoin, ETHA for ETH. Unadjusted daily bars from Yahoo, completed sessions only.
- **Signal:** each Sunday, exactly as `src/crypto_desk/trend_paper.py::signal`: 100 completed Hyperliquid daily bars
  (UTC) through that Sunday, long only when the 28-day return and the 100-day average are both up. Anything else is
  cash.
- **Trade:** buy at the official open of the next week's first NYSE session; sell at the open of the following week's
  first session, or at the stop. The stop sits below entry by the coin's own 2·ATR(14) as a share of its Sunday close.
  It is checked against each session's low and filled at the worse of its level and that session's open.
- **Size:** `min(1, 1% / stop distance)` of each fund's half of the book; never above 1x. No financing.
- **Costs:** 10 bps a side, plus 10 bps on a stop, the same as the coin study.
- **Week's return:** the average of the two funds' net returns; a fund in cash counts zero.
- **Missing data:** a week in which either coin's signal bar or either held fund's price is missing is left out of the
  sample and counted. Nothing is filled in. Late runs give the same answer, because every input is a completed bar.
- **First signal:** Sunday 2026-12-27, bought Monday 2026-12-28.

## Pass rule

- **Primary:** mean weekly return, `t = mean / (sd / √weeks)`, one-sided, against the sequential bar of
  `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md` (one look every two weeks through `src/interim_reads.py`).
- **Condition:** the mean stays positive at twice the costs.
- **Minimum sample:** 12 complete weeks, at least 8 of them with a position.
- **Final read:** 2027-06-01. A sample still short by then follows the amendment's rule for short studies.
- **Effect of a pass:** the desk may say the ETF route "held up forward on paper". It opens no real-money path; that
  would need its own decision rule, written before the first read that could pass.

## What cannot be sped up, and why

One decision a week on two funds that move together gives about 22 weeks by the read date, and weeks in cash add
nothing. IBIT has traded only since 2024 and those years are already spent for trend rules, so there is no unread
history to use. Both coins were in a downtrend when this was written, so the book may sit in cash for weeks and may end
without enough positions to say anything. The coin study (`crypto-trend-paper-forward`) shares the signal; the two are
not independent evidence.

**Code:** `src/crypto_desk/trend_etf_paper.py`, ledger `data/trend_etf_paper.db`, schedule `scripts/server/crontab.txt`.
