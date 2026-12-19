# What the BTC/ETH trend paper study leads to: DECISION RULE

**Fixed 2026-12-18**, before the first paper week (signal Sunday 2026-12-20) and before any look at
`crypto-trend-paper-forward` (`docs/PREREG_CRYPTO_TREND_PAPER_FORWARD_20261218.md`). That registration says what counts as a
pass and authorizes nothing by itself. This document says what each outcome leads to, so the decision is not made after
seeing the result. It changes nothing in the study: not its statistic, bar, minimum sample, costs or read date.

The registration's own power section expects the futility stop to end the study early. The most likely outcome is
therefore section 6, not a pilot.

## 1. The only trigger

The study stops with a pass under its registration and `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`: `STOP_PASS` at a
two-week look, or `FINAL_PASS` at the read on 2027-06-01. That means `t` reached the sequential bar, the mean stayed
positive at 2x trading costs, and at least 12 weeks were complete, 8 of them with a position.

Nothing else opens the pilot. That includes a good stretch of paper weeks seen any other way, the `crypto-coin-call` log,
the Decision Hub picks, and the 2014–2019 history results on their own.

## 2. Before the first pilot order, all of these

1. **The trigger** in section 1.
2. **A venue that can run the rule as registered:** spot BTC and ETH, no leverage, trading around the clock, with resting
   stop orders.
   - Not perpetual futures or margin. The rule is never above 1x, and spot does that without liquidation or funding.
   - Not spot ETFs. They trade only during weekday market hours, so the Monday 00:00 UTC entry and the weekend stops cannot
     happen. That is a different rule, and the pass does not cover it.
3. **All-in cost at or below 20 bps a side,** checked on the venue's published fees and its live quotes before the first
   order. All-in cost is fee plus half the bid-ask spread, plus currency conversion if the account buys in CAD. The paper
   assumes 10 bps, and the pass was tested at 2x. A venue above 20 bps is outside what the pass covers. Platforms that
   build a spread into the price often charge far more than this.
4. **Separate money.** The pilot is not funded by selling the core sleeve (`VM_OUTLOOK_TOP3` + `SGOV`), and its results
   are never mixed into the sleeve's record.
5. **Pilot tooling built and tested:**
   - a Discord order ticket posted by the server after each Sunday's daily bar closes (Monday 00:00 UTC);
   - a pilot log holding the fields in section 5.
   - The ticket takes its lean, stop level and weight from `src/crypto_desk/trend_paper.py`'s own record, so the pilot
     and the paper book are the same trades. Tooling is built only after the trigger, not before.

## 3. The pilot

| | |
|---|---|
| capital | **$10,000** pilot capital, the base for the registered weights: each coin's half is $5,000 |
| size | the registered rule unchanged: weight `min(1, 0.01 / (stop distance / entry))`, so each position loses 1% of its half ($50) at its stop, $100 a week with both coins. Example: a stop 6% away gives weight 1/6, about $833 of BTC |
| cap | at most $2,500 of each coin, $5,000 in all, whatever the weight. The account never needs more than $5,000 |
| side | **long only.** A short lean, no lean or a missing bar is flat, as on paper. Shorts are unsupported in both history tests and never trade |
| length | 13 weekly decisions (one quarter) from the first pilot Monday, unless a stop in section 4 ends it sooner |
| purpose | measure real execution against the paper book on the same weeks. The pilot does not judge the edge: 13 weeks cannot |

## 4. Stops

- **Money stop:** cumulative realized loss of $1,000 or more (10% of pilot capital) ends the pilot. That is deeper than
  the worst drawdown in either history test (7.6% BTC, 6.2% ETH, both sides at 1% risk).
- **Cost stop:** after 8 or more filled orders, if the mean all-in cost per side (section 5) is above 40 bps (4x the
  paper's assumption), the pilot pauses. The stopped study's paper record is then re-costed at the measured cost. The
  pilot resumes only if that record's mean is still positive.
- **Stop-order failure:** if a resting stop on the venue fails to trigger when the venue's own price crossed it, the
  pilot pauses until the cause is known.

## 5. Orders and what is measured (definitions fixed now)

**Orders.**
- *Entry:* a market or marketable limit order within 2 hours after Monday 00:00 UTC (Sunday 19:00 ET in winter, 20:00 in summer).
  A week not entered in that window is recorded as `missed` and not entered later.
- *Stop:* a resting stop order placed with the entry, at the paper book's stop level (paper entry price minus the paper
  stop distance), not recomputed from the real fill.
- *Exit:* within 2 hours after the next Monday 00:00 UTC.
- *Roll:* when the next week is long again, only the difference to the new weight trades, and the stop moves to the new
  level. The rolled part is logged as exited and re-entered at the same price, at zero cost.

**For each real order:**
- coin, week (`signal_day`), kind (entry, time exit, stop exit, roll);
- order and fill times (UTC), real fill price, quantity, fee;
- the venue's bid and ask at posting;
- the paper book's price for the same event: the Monday open for entries and time exits, and the paper stop fill for stops.

**Measures.**
- *Slippage (bps)* = `(real fill − paper price) / paper price × 10,000`, with the sign flipped for sells, so positive is
  always worse. It includes the spot-to-perp basis, because the paper uses Hyperliquid perp bars. That gap is part of
  what real money pays.
- *All-in cost per side (bps)* = slippage + fee as bps of the order's value.
- *Stop agreement:* the weeks where the real stop and the paper stop disagree (one triggered, the other not).
- *Missed:* the share of tickets not entered in the window.
- *Real vs paper week:* each coin-week's real return on its $5,000 half, next to the paper's net return for the same
  coin-week. Reported, not tested.

**Pilot verdict at its end.**
- **Execution holds:** mean all-in cost per side ≤ 20 bps, stops agree in all but at most one week, and missed ≤ 20%.
- Otherwise, **execution fails:** the stopped study's paper record is re-costed at the measured cost and reported.

## 6. If the study does not pass

- **`STOP_FUTILITY` or `FINAL_FAIL`:** no real money.
  - `crypto-trend-paper-forward` is marked `CLOSED`.
  - The history leads `crypto-btc-trend` and `crypto-eth-trend` stay in the ledger as history only, with their findings
    noting that the forward paper record failed.
  - The coin-call label for long BTC/ETH says it did not hold up forward on paper.
  - The paper job comes off the server schedule.
  - Real money on this rule then needs a new registration on data not yet read. The 2020+ grids are spent for trend rules.
- **`INCONCLUSIVE`** (minimum sample still short when the read is due): no real money. The study closes as
  `INCONCLUSIVE`, with no extension past what the amendment allows.

## 7. After the pilot

- The pilot authorizes nothing larger by itself. Scaling needs its own rule, written and committed before the pilot's
  last week.
- **If execution holds:** the long lean may be followed at pilot size while that rule is written.
- **If execution fails:** no further real orders on this rule.
- The paper book keeps recording through the pilot as the comparison record. Its weeks after the study stopped are not a
  new test.

## 8. Changing this document

Until the study stops, the size, cap and stop amounts may be changed only by a dated amendment below, because no result
is visible before then. Once the study has stopped, nothing here changes for this study.
