# Review a scenario evaluation

## First-use walkthrough

Open **Today → Review a scenario → Worked example**. The three answers show the dollars at risk, the stock prices needed at expiration, and the results of a small historical study. Open **Set paper costs**, set the option fee to $1 each way, and save. In Book, open the replay under **Ready to review**.

SPY rose from $687.82 on February 4, 2026 to $692.50 on February 11. The February 17 call still lost $106 in the replay. Its quoted midpoint fell $98.50 per contract, buying at the ask and selling at the bid cost $5.50 relative to those midpoints, and fees added $2. The March 6 call gained $30. The teaching example was picked after its outcome was known. Its recorded inputs come from 15:45 ET OPRA option snapshots and the preceding Alpaca one-minute share bars.

The Streamlit walkthrough exercised the same path with an isolated Book. Regression checks also cover an unavailable archive, a missing share price, a later quote on the wrong date, a replay with one missing exit, and reopening saved fees and dates in a fresh session.

## Comprehension checks

With the February outcome values withheld, the existing historical example gives the instrument, strike, dates, and quote-source notes. The guided view places the maximum dollar loss and expiration break-even prices before the outcome and labels the archived bid and ask separately from assumed execution prices and fees. This was an interface walkthrough. Participant responses and completion times are pending.

For a first-time-user comparison, give both groups the same cases and fee assumptions and mask the exit date’s prices and results in both views. Include one case with a missing quote. Score whether each participant can state the maximum loss and the expiration break-even, explain why buying at the ask and selling at the bid reduces the result, and distinguish the recorded bid and ask from the modeled transaction, fees, and unavailable outcome. Counterbalance which interface and case each person sees first.

## Held-out paper results

Use `python -m scripts.evaluate_scenario_replay` with the local OPRA and Alpaca caches to reproduce the [readout](../configs/scenario_replay_evaluation.json).

The holdout uses eight Wednesday entry dates from March 4 through April 22, 2026, separate from the February teaching case. For each start, the evaluator picks the nearest strike to the recorded SPY price with two qualifying calls. It picks expirations nearest to 13 and 30 days within fixed bands of 8–20 and 21–40 days. The selection uses only entry-day inputs. The exit uses the next Wednesday’s 15:45 ET snapshot, through April 29. Option results assume buying at the ask, selling at the bid, and a $1 fee on each side. The shares comparator starts with the same dollars, uses the aligned minute bars and fractional shares, and assumes zero fees and dividends. Uninvested cash earns zero.

| Paper comparison | Matched outcomes | Average dollars | Average return | Worst return | Losses ≥25% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Guided options | 16 | +$68.75 | +6.76% | −88.32% | 8 |
| Legacy options | 16 | +$68.75 | +6.76% | −88.32% | 8 |
| Same starting dollars in shares | 16 | +$5.50 | +0.45% | −2.08% | 0 |
| Uninvested cash | 16 | $0.00 | 0.00% | 0.00% | 0 |

All eight starting dates and all 16 option and shares outcomes were available in the separate OPRA sample. The guided and legacy exit calculations agreed on every contract. Returns are simple averages per contract, with two contracts sharing each date and one underlying across the sample. The main chain archive held one capture date during verification, so ordinary ticker replays need more matched captures. The holdout covers SPY calls under the stated dates, cost assumptions, and selection rule.
