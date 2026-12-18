# Does the O1 SPY bull put earn its keep on a forward paper record? — REGISTRATION

**Frozen 2026-12-18, before any forward paper entry exists.** Paper only: nothing here can authorize real money. This
is step 3 of `docs/DECISION_RULE_20261015.md` §3 for rule R = O1-M, which passed step 2 only at limit fills
(`docs/RESULT_ODX_WIDE_60_120_20261124.md`: crossed `FAIL` by 27 bps; `k = 0.35` limit `PASS`, `+1.59% [+0.26%, +2.67%]`
excess over delta). Whether real limit orders get `k ≤ 0.35` is a separate study (`o1-fill-k`, real fills); this one
assumes the `k = 0.35` fill and asks whether the trades themselves still pay going forward.

Read early only through `src/interim_reads.py` (`docs/AMENDMENT_SEQUENTIAL_READS_20261216.md`): one look every two
weeks against the bar fixed there. Until the study stops only its decision and counts are shown.

## Rule R (O1-M; the live O1 picker's code)

- **Underlying:** SPY. **Size:** one spread; results are per unit of capital at risk, so size does not matter.
- **Entry:** once per week, on Friday's session, or on the last session before it when Friday is a holiday. Entry is made in the 20 minutes before that session's close (15:40–16:00 ET;
  12:40–13:00 ET on an early-close day). A week whose entry window passes with no run is counted `missed` and never
  back-filled.
- **Legs:** `src.radar.live_options._default_fetch_etf_chain("SPY")` (CBOE → Alpaca → Yahoo) and
  `src.radar.wide_spread_rule.select_legs`: expiration nearest 90 DTE in [60, 120]; short put nearest −0.25 delta within
  ±0.08; long put nearest 5% of spot below the short strike; crossed credit positive and below the width; round-trip
  spread ≤ 25% of the crossed credit. A week the rule refuses is counted with its reason (`no_short_delta`, ...).
- **Fill (paper):** limit at `k = 0.35` of each leg's half-spread from mid, as in the step-2 estimator:
  short at `mid − 0.35·(mid − bid)`, long at `mid + 0.35·(ask − mid)`. Closing mirrors it.
- **Exit (O1-M):** checked once a session in the same 20-minute window. Take profit when credit − closing debit ≥ 50% of
  the credit; otherwise close when calendar DTE ≤ 21. No stop. A leg without a two-sided quote that session means no
  decision that session (never filled, interpolated or carried forward). A spread still open at expiration settles at
  intrinsic on SPY's unadjusted expiration-day close.

## Outcome and pass rule (decision rule §2–3, unchanged)

Per closed trade *i*: capital at risk `cᵢ = 100·(width − credit)`, P&L `pᵢ`, entry delta-equivalent
`Hᵢ = Δnet_entry·100·(S_exit − S_entry)` with `Δnet = −Δshort + Δlong`, and excess `xᵢ = (pᵢ − Hᵢ)/cᵢ`. The daily
re-hedged `Hdynᵢ` uses each session's leg deltas (the previous one carried when a session has none), as in the step-2
estimator.

- **A. Beats its own delta:** mean `xᵢ`, 95% percentile interval from 10,000 bootstrap resamples of entry weeks
  (one trade per week), seed `20261218`.
- **B. Profitable on capital at risk:** PF = Σmax(rᵢ,0)/Σmax(−rᵢ,0) with `rᵢ = pᵢ/cᵢ`, same resamples; interval
  lower bound > 1.
- **C. Not a convexity artifact:** mean daily re-hedged excess > 0 (point estimate), as in the step-2 rule.
- **Population:** trades closed on or before the look date. **Minimum sample:** 8 closed entry weeks.
- **Sequential bar:** `z = mean(x) / se`, `se` from A's interval; pass when `z` clears the amendment's bar and B and C
  hold. Final read **2027-06-01**.
- **Effect if it passes:** the decision rule's pilot conditions apply; still no real money without `o1-fill-k`
  confirming `k ≤ 0.35` on real orders.

## What cannot be sped up, and why

The rule enters once a week and a trade lasts about a month (median 31 days in 2010–2023), so by 2027-06-01 there will be
roughly 15–20 closed trades. Entering daily would add trades but not independent information: overlapping spreads ride
the same SPY path. With so few trades only a large effect can pass; the amendment's futility stop may end the study
early, and that would be reported as it is.

**Code:** `src/o1_paper.py` (record, marks, `read`), ledger `data/o1_paper.db`, schedule `scripts/server/crontab.txt`.
