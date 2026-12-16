# Amendment: sequential reads for the forward studies (2026-12-16)

**Frozen 2026-12-16, before any look it allows.** It amends every forward study listed below. Each study's own
registration is left as written; a one-line note at its end points here.

**Code:** `src/interim_reads.py`. **Report:** `opt lab interim` (decisions and counts only). **Looks:** the nightly
research job (`src/research_capture.py::record_interim_reads`).

## Why

The owner's rule (2026-12-16): no study waits a year, or weeks at a time, unless there is truly no other way. Every
forward study was locked to one far read date (up to 2028-01-03) with nothing to learn in between, while their
counts on 2026-12-16 showed that several will be too small to read on that date anyway:

| Study | Count on 2026-12-16 | Registered minimum |
|---|---|---|
| crypto-crowding-odds-forward | 27 days, 0 crowded | 20 crowded days |
| crypto-pullback-forward | 0 signals | 30 filled trades in 12 fill weeks |
| earnings-implied-move-forward | 4 | 25 underpriced and 25 priced |
| news-volume-odds-forward | 0 (baseline warming up) | 30 flagged |
| selector-liquidity-forward | 67 resolved pairs, about 3 weeks | 40 pairs and 12 weeks |
| sector-relative-forward | 15 resolved pairs, 1 week | 250 pairs and 26 weeks |

A group-sequential design ends a study as soon as its answer is clear, in either direction, and keeps the registered
false-pass rate. Unspent history that could replace a forward sample was checked first (`docs/RESEARCH_LEDGER.md`,
"Data already read"): none remains for these questions.

## What does not change

Each study's data, universe, outcome, estimator, primary statistic, costs, minimum samples, secondary diagnostics and
spent-data rules. The minimum samples stay because they guard the interval itself (enough independent weeks for a
block bootstrap), not the calendar.

## The rule

1. **Looks.** Every 14 days from 2026-12-16 (12-16, 12-30, 2027-01-13, ...), at most one per study per two-week slot,
   plus one on or after the study's read date. A slot missed because the computer was off is made at the next run in
   that slot. No other look is allowed.
2. **Tested look.** A look is tested only when the study's registered minimum sample holds. Otherwise it reports
   `WAITING_SAMPLE` and spends nothing.
3. **Statistic.** `z` = the registered estimate divided by the standard error implied by its registered 95% interval,
   `(upper - lower) / (2 x 1.95996)`; for a study whose rule is a t-statistic (crypto pullbacks), `z = t`. Normal
   approximation for bootstrap intervals.
4. **Information fraction.** `t = (look date - registration date) / (read date - registration date)`, capped at 1.
5. **Pass bar.** Lan-DeMets alpha spending, Hwang-Shih-DeCani function with `gamma = -1`, one-sided `alpha = 0.025` (the
   level of each registered 95% interval): `alpha(t) = 0.025 x (1 - e^t) / (1 - e)`. At each tested look the bar is
   set so that, with no real effect, the chance of first crossing there is `alpha(t_k) - alpha(t_k-1)` over the
   tested looks only. Computed on 1,000,000 simulated Brownian paths, seed 20261216, so later looks reproduce earlier
   bars exactly. A study **passes** when `z` reaches the bar and every other registered pass condition holds (for
   example a positive mean at 2x costs, a minimum count). A two-sided study (selector) compares `|z|` with the same
   bar, as its registered 95% interval did.
6. **Futility.** From `t >= 1/3`, a study **stops as failed** when the chance of passing at its read date, if the
   trend so far continues (conditional power against `z = 1.96`), is below 10%. This rule is non-binding: it cannot
   raise the false-pass rate.
7. **Final read.** On the read date `t = 1` and the bar comes from the same spending (1.96 if no earlier look was
   tested). Below the bar the study fails.
8. **What is shown.** While a study continues, only its decision, counts, information fraction and next look date are
   shown, printed or written to `data/interim_looks.jsonl`, never its estimate, interval or `z`. When it stops, its
   registered read is shown and a RESULT document is written as usual.
9. **No read after 2027-06-01.** `crypto-coin-call` and the BTC/ETH trend picks in `decision-hub-picks-forward` move
   from 2028-01-03 to 2027-06-01. A registration that extends its read "until powered" may extend at most 92 days;
   still short of its minimum sample then, the study is closed as `INCONCLUSIVE` (insufficient sample).

### The cost, stated before any look

Looking every two weeks raises the final bar. For a study registered 2026-12-05 and read 2027-06-01 with every look
tested, the bars are about 3.10 at the first look, 2.82 at `t = 0.3`, 2.62 at `t = 0.5`, 2.43 at `t = 0.75` and 2.27 at
the read date, against 1.96 for a single read. A study whose minimum sample first holds at `t = 0.5` starts at about
2.32 and ends at about 2.25. In exchange a clear effect, or a dead study, ends months early.

## Studies under this rule from 2026-12-16

| Study | Registration | Read date (final) |
|---|---|---|
| crypto-crowding-odds-forward | PREREG_CRYPTO_CROWDING_ODDS_FORWARD_20261205.md | 2027-06-01 |
| earnings-implied-move-forward | PREREG_EARNINGS_IMPLIED_MOVE_FORWARD_20261205.md | 2027-06-01 |
| news-volume-odds-forward | PREREG_NEWS_VOLUME_ODDS_FORWARD_20261205.md | 2027-06-01 |
| crypto-pullback-forward | PREREG_CRYPTO_PULLBACK_FORWARD_20261209.md | 2027-06-01 |
| selector-liquidity-forward | PREREG_SELECTOR_LIQUIDITY_BASELINE_20261126.md | 2027-03-01 |
| sector-relative-forward | SECTOR_RELATIVE_FORWARD_STUDY.md | 2027-06-01 |

The other locked studies join this rule, through the same code, before their first possible tested look. Until then
they keep their dates, capped by item 9:

- **discover-lens-forward** (2027-05-25) and **decision-hub-picks-forward** (2027-06-01): several arms; each arm uses
  its registered multiplicity-adjusted level in place of 0.025. Their 26-week minimums make a tested look before May
  impossible.
- **crypto-playbooks-forward** (2027-06-01): per playbook, once it has its registered 30 closed trades.
- **crypto-liq-map-forward** (2027-06-01): its estimator is still to be written; 12 cluster weeks first hold in March.
- **screener-pop-forward** (2027-06-01) and **crypto-coin-call** (2027-06-01, was 2028-01-03): descriptive, with no
  pass rule to test early.
- **pead-and-revisions** (2027-01-15): limited by data, not by the date. On 2026-12-16 the archive on this computer has
  1 of the 4 non-overlapping snapshots it needs; the older snapshots are on the previous computer.
- **o1-fill-k**: limited by real fills (0 of 20), which only the owner can make.
