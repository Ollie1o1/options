# Can taking BTC longs through call options be tested? — FEASIBILITY, not a study

**Whether the calls make money: no, not with the data that exists. Whether a call costs more than the perp: yes, but it is
low value. Nothing was registered or run.** No option price, implied volatility, premium or return was read. Trades were only
counted. All power figures are synthetic: t(4) daily moves, 60% realized volatility, a 7-day at-the-money call, 4% of the premium lost
each way to spread and fees, and implied volatility 5 points above realized unless stated. Those are assumptions, not measurements.

## Data

Deribit serves every option trade free back to 2020. On 28 sampled Mondays (2020 to 2026, 00:00 to 04:00 UTC) near-the-money
calls 3 to 9 days out traded 17 or more times on 26, 5 times on one and not at all on one. Weekly calls are covered. The sample says
nothing about monthly calls: second Mondays never fall 21 to 40 days before a month-end expiry.

## Question 1: do calls bought on long-lean weeks make money?

| Weekly BTC drift on long weeks | Mean, share of premium | Weeks that lose | Power, 141 weeks | Power, 19 to 22 weeks |
|---|---|---|---|---|
| 3.4% (all of the 2014 to 2019 result) | +36% | 54% | 80% | about 24% |
| 1.7% (half of it) | +7% | 63% | 13% | 7% |
| 0.85% (a quarter) | −7% | 67% | 1% | 3% |
| none | −19% | 71% | 0% | 1% |

- 3.4% is +0.378% of capital a trade, divided by the share of capital a 1% risk buys with a stop about 9% away.
- 141 is the long weeks expected from 2020 to 2026 at the pre-2020 rate of 41%. **That window is not fresh:** Bitcoin's direction
  in most of it has been read by the trend and momentum studies, and a call's profit is mostly direction.
- The unread window (2023-06 to 2024-04) gives about 19 long weeks and a forward year about 22. The smallest edge those find
  with 80% power is 73% to 79% of the premium every week. No believable edge is that large.

## Question 2: what does the call cost against a perp of the same starting delta?

This strips out direction, needs no lean, and option prices are unread, so all 2020 to 2026 weeks (about 350) could be used.

| Implied minus realized volatility | Perp better by, % of spot a week | Weeks for 80% power |
|---|---|---|
| +10 points | 0.93% | 45 |
| +5 points | 0.64% | 96 |
| 0 | 0.35% | 320 |
| −5 points | 0.06% | about 10,000 |

Answerable if options are dear. But the assumed spread alone makes the perp better even at a fair price, and the published work found in
research says Bitcoin options are dear. The likely answer is "use the perp", which is what the desk already does.

## The shape of the bet

Risking 1% of capital on one such call with no drift: 52% of weeks lose all of it, 8% return more than twice the premium and 0.9% more
than five times. With half the old edge: 43%, 12% and 1.4%.

## What would change this

Listed calls with much tighter spreads, or a stronger and fresh directional result to attach them to. A perp's stop rests on the
exchange, so a PC that is off is not by itself a reason to pay for a call; a price gap through the stop is.
