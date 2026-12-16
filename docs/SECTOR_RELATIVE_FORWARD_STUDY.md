# Does sector-relative strength improve breakout forecasts?

## Protocol fixed before the first observation

- Freeze membership, sector benchmarks and fitted rates in `configs/sector_relative_forward.json`. The universe starts from the selector study's registered symbols and retains the names with a known sector benchmark and historical data. For semiconductor names whose desk benchmark is SMH, group them with the technology sector benchmark XLK.
- Use the same distance-to-recent-high and 20-session volatility buckets as the EMA and range studies. The challenger adds one binary field. It records whether the stock's trailing 20-session return was higher than its sector ETF's. Rates are fitted with add-one smoothing on completed 2010–2022 outcomes. Challenger subgroups below 100 training examples use their baseline rate.
- Start November 30, 2026. Capture only on the first exchange session of each week after the cache contains its completed SPY bar. Use 100 consecutive stock observations, 21 consecutive sector observations, and dates on the shared exchange calendar. Save the first available same-session snapshot and count unavailable inputs. Retain all eligible names irrespective of their sector-relative result.
- Outcome is a close at least 1% above the observation's fixed prior 20-session high within the next five exchange sessions. Five actual closes are required. Missing windows stay unresolved and are reported. Each week's score is the average for its resolved paired observations.
- Report counts until June 1, 2027 and until there are at least 26 resolved weekly observations and 250 paired outcomes. The primary comparison is the weekly mean improvement in Brier score. Use a 95% four-week moving-block interval. A positive lower bound and at least 1% relative reduction in Brier error merit an independent follow-up. This is a group forecast accuracy study.

The separate research job refreshes the fixed study's symbols, records fresh observations and settles
matured outcomes. It also advances the existing selector study and preserves that study's original rules.

## Amendment 2026-12-03: catching up a missed first session (weeks from 2026-12-07)

Written before any observation of the affected weeks exists and without reading any outcome.

- **Why.** The evening job runs at 20:15 and 21:15 ET. On 2026-11-30, 12-01 and 12-03 the price provider's bar for
  the session just completed had no close at those times, and it was complete later in the evening or the next day.
  A first session whose SPY bar is unfinished at both runs records nothing, and the week is lost.
- **Rule.** When a week's first exchange session has no snapshot, a later session's evening run in the same week
  records it, using closes through that first session only: the same calendar, the same 100- and 21-close
  requirements and the same frozen rates. Nothing after that session is read, so the observation is identical to a
  same-session snapshot of the same cached closes (pinned by
  `test_a_missed_first_session_is_caught_up_that_week_from_its_own_closes`).
- **Also.** From 2026-12-04 the job also runs at 22:30 ET, when the day's bar is usually complete.
- **Record.** `sector_weeks.recorded_on` is the session whose run recorded it; empty means same-session.
- **Scope.** Weeks from 2026-12-07. The 2026-11-30 week stays missed unless the owner decides otherwise.
- **Unchanged.** Outcome, settlement, the read rule, the read date and the minimum counts.

## Amendment 2026-12-16: sequential reads

`sector-relative-forward`: read every two weeks under its pass bar from 2026-12-16. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.
