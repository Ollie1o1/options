# Preregistration — Decision Hub picks, forward record

**Registered:** 2026-12-02, before the first recorded pick. No outcome has been computed.
**Recorder:** `src/decision_hub/pick_log.py` → `data/pick_log.db`, called every time the Opportunity Finder
(`/decide`, "Find for Me") is built, and for stocks by the evening research job (amendment 2026-12-03).
**Report:** `python -m src.decision_hub.pick_log` (counts only until the read date; the code refuses to load a
price earlier).

## Why

The finder sorts picks into Tier 1 (a source whose registered test is VALIDATED or LEAD), Tier 2 (unproven:
multi-lens or multi-pillar confluence, or a source whose test failed) and Tier 3 (waiting on a condition). The
tiers are a claim: Tier 1 is supposed to be the trustworthy list. Nothing yet measures whether the picks a person
is shown, in the form they are shown, earn anything. This registers the record and the rule for reading it before
any of it exists.

## What is recorded (frozen)

One row per (ET date, tier, signal, asset class, symbol, direction), `INSERT OR IGNORE`: the first time a pick is
shown on an ET date. Each row keeps the badge, the ledger status of its signal at the time, horizon, stop, and the
reference price it was shown with (`ref_px`, `ref_asof`, `ref_source`; empty when no price was available).
Tier 3 rows are recorded and counted but not graded.

Signals at registration (`src/decision_hub/evidence.py`): `core_sleeve`, `equity_pullback`, `spy_o1_bull_put`,
`btc_trend_long`, `eth_trend_long` (Tier 1 sources), `crypto_funding_carry` (CLOSED, shown in Tier 2),
`equity_lens_confluence`, `crypto_compass_confluence` (untested, Tier 2).

## Outcome (frozen)

- **Unit:** the first appearance of a (tier, signal, asset class, symbol, direction) in an ET ISO week. Rows are not
  observations: the same name is shown on most days of a week.
- **Entry:** shares — the close of the first session strictly after the ET date the pick was recorded; coins — the
  close of the first daily bar opening on a UTC date after the recording's UTC date.
- **Exit:** H closes after entry, H = round(horizon days × 252 / 365) sessions for shares and round(horizon days)
  daily bars for coins (minimum 1). Prices: `data/equity_ohlcv.db` closes (adjusted, entry and exit read together at
  grading time) and `data/crypto_market.db` daily candles.
- **Excess:** direction-signed log return of the pick minus the log return of its benchmark over the same window
  (SPY for shares, BTC for coins; none when the pick is the benchmark), minus a round-trip cost of 10 bps (shares)
  or 20 bps (coins). A short (bear) pick is the negative of the excess.
- **Observation:** the tier-week (or signal-week) mean of its units' excess. A unit with any missing price, or an
  exit after the read day, is unresolved and reported as such.

The excess is measured on the underlying, not the vehicle: an O1 pick is graded as a SPY bull view, and a carry
pick as a long view of its coin. This grades the finder's direction and timing, not the structure.

## Read rule (frozen)

- **No read before 2027-06-01 and 26 recorded ET weeks.** Before that the report prints counts only.
- **Later locks win.** `btc_trend_long` and `eth_trend_long` picks are the weekly coin-call lean, whose own forward
  log is locked until 2028-01-03 (`crypto-coin-call`). Their prices are not loaded and they are left out of every
  result until 2028-01-03.
- **Statistic:** mean of the weekly observations; CI by moving-block bootstrap over weeks, block length
  `ceil(median horizon days / 7) + 1`, 10,000 draws, seed 20261202.
- **Multiplicity:** decisions are made on two groups (Tier 1, Tier 2), so they use the Bonferroni 97.5% CI; the 95%
  CI and the per-signal results are shown for context and decide nothing.

## What a read can change (proposed to a human, never automatic)

| Group | Evidence at read | Proposed action |
|---|---|---|
| Tier 1 | 97.5% CI upper bound < 0 | Drift: review each Tier 1 source's ledger entry; no source is demoted by this read alone |
| Tier 1 | otherwise | Monitored; Tier 1 status still comes only from each source's own registered test |
| Tier 2 | 97.5% CI lower bound > 0 | Register a dedicated test of the contributing signal on fresh data; nothing is promoted by this read |
| Tier 2 | 97.5% CI upper bound < 0 | Consider removing the confluence lists from the finder |

## Amendment 2026-12-03 (before the first recorded row)

Written when `data/pick_log.db` did not yet exist: no pick had been recorded and no outcome computed.

- **Evening record.** The evening research job (`src/research_capture.py`, weekdays 20:15 and 21:15 ET, when the
  computer is on) records the finder's stock picks after it refreshes the daily prices, whether or not anyone
  opens the finder. It uses the same finder and the same rows; nothing in "What is recorded" changes.
- **Flag.** A new column `scheduled` is 1 when the evening job saw the pick that ET date. The first sighting keeps
  its row (time and price); a later evening sighting only sets the flag.
- **Stocks only.** The evening job does not record crypto picks: they need a live crypto desk refresh, which also
  grows the desk's own forward logs, and the owner chose (2026-11-30) to let those grow only when the desk is
  opened. Crypto rows still come from opening the finder.
- **Context result.** At the read, the same grading on the flagged rows alone (units built from `scheduled = 1`
  rows) is reported for Tier 1 and Tier 2. It shows whether the days someone chose to look differ from the days
  the job recorded; it decides nothing. The decision rule above is unchanged.
- **Stale Tier 1.** From this date a Tier 1 stock pick whose own last saved close is older than the market's
  (SPY's) moves to Tier 3 ("REFRESH DATA"), as a stale market already did. It is recorded as Tier 3.

**Note 2026-12-03, after the first 9 rows (all scheduled, 2026-12-03) and with no outcome read:** the evening
job also runs at 22:30 ET from 2026-12-04, because the day's bar was often unfinished at 20:15 and 21:15. The
recording rule is unchanged: one row per (ET date, tier, signal, asset class, symbol, direction), first sighting
kept.

## Known limitations (stated before data)

- Picks are recorded when someone opens the finder and, for stocks, by the evening job (amendment above). An
  evening the computer is off and nobody looks is missing, assumed unrelated to outcomes. The unit (first
  appearance per week) limits how much heavy use on one day can weigh.
- The finder's Tier 1 changes when the ledger changes; the row keeps the status at recording time, and the read
  uses the tier as shown.
- Twenty-six weeks is a small sample for picks that overlap for weeks (the core sleeve holds a month, O1 60–120
  days). An unreadable CI at the read date means "keep recording", not a result.

## Amendment 2026-12-16: sequential reads

`decision-hub-picks-forward`: joins the two-week reads before its first possible tested look; no read after 2027-06-01. See `docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`. The text above is left as registered.

## Amendment 2026-12-24: bearish rows no longer count toward a bull confluence (no outcome read)

Written with counts only: no price, return or interval of any recorded pick has been read.

- **What was wrong.** `equity_lens_confluence` counted every lens that listed a ticker, and always recorded the pick as
  a bull view. A row that is itself a bet against the ticker (an ETF Bear Call spread) therefore counted as a vote for
  going long. Seen on 2026-12-23 for IWM and TLT.
- **From this date** a row whose own playbook is `etf_bear_call`, or whose filing is a guidance cut
  (`GUIDANCE_CUT_8K`), is not a vote. A ticker still needs two lenses that point up. When one also points down, the
  card says so. Nothing else in the finder changes, and no bear confluence pick is created.
- **Rows already recorded stay as they are** (24 Tier 2 and 9 Tier 3 rows on 2026-12-19, 2026-12-20 and 2026-12-23) and
  are graded as registered: the study grades what a person was shown. The outcome, units, statistic, read rule and
  dates above are unchanged.
