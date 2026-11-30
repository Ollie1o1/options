# Can a token-unlock short be tested on the unread Binance window? — FEASIBILITY, not a study

**No. Not registered and not run. The holdout (entries 2023-06-01 to 2024-04-26) is still unread.**

Question considered: short a perp before a large insider or investor unlock, hedged with Bitcoin or a basket of liquid
alts. No return around any unlock was computed. From the holdout only coverage and dollar volume were read. Noise was
measured with random coins and dates on the spent 2022-03 to 2023-01 history, printing spreads and never means.

## Why not

- **Too few real events.** DefiLlama schedules (375 protocols, 94 with a perp in the window) give 104 insider or investor
  unlocks of at least 1% of unlocked supply on coins with $5M daily volume, 102 after 30-day spacing, on 20 coins. 86 of
  the 104 follow another one by 18 to 35 days: routine monthly vesting. **18 on 9 coins are distinct events.** At 5% or
  more, 10 remain. Pooling the routine ones would test "stay short inflating coins", a different question.
- **Too little power even pooled.** With the real clustering, the smallest effect found with 80% power (one-sided 5%) is
  11.2% per 28 days against a Bitcoin hedge and 5.9% against an alt basket. The published month-long effect is a mean of
  8.1% against Bitcoin and a median of 4.9% against matched tokens (Streamflow, 2026, vendor, no costs), before about
  0.5% of costs and funding. The power at those sizes is about 52% and 57%. The published effect is also concentrated in
  young tokens and unlocks above 5%, the events this window has least of. A 14-day hold has more power, but no matched
  effect is published for it.
- **Hindsight.** These are today's schedules, with no record of when each entry was known. DefiLlama's adapter repository
  is no longer public, and the Wayback Machine holds about a dozen protocol schedules before June 2024.

## What would change this

- Dated schedules. Today's copy is kept in `data/unlock_schedules/defillama_20261130.zip` (sha256 starts
  `6f0b5bb6f3be54d2`, not in git). It only becomes evidence for unlocks after 2026-11-30.
- More events. Over the next year the same screen gives 47 unlocks on 8 Hyperliquid coins with at least $1M daily volume,
  30 of them on three coins (18 on 2 coins at $5M). A forward study on this screen would be underpowered too.
- A wider venue list or tick-level spot data for coins without a Hyperliquid perp.
