# Does sector-relative strength improve breakout forecasts?

## Protocol fixed before the first observation

- Freeze membership, sector benchmarks and fitted rates in `configs/sector_relative_forward.json`. The universe starts from the selector study's registered symbols and retains the names with a known sector benchmark and historical data. For semiconductor names whose desk benchmark is SMH, group them with the technology sector benchmark XLK.
- Use the same distance-to-recent-high and 20-session volatility buckets as the EMA and range studies. The challenger adds one binary field. It records whether the stock's trailing 20-session return was higher than its sector ETF's. Rates are fitted with add-one smoothing on completed 2010–2022 outcomes. Challenger subgroups below 100 training examples use their baseline rate.
- Start November 30, 2026. Capture only on the first exchange session of each week after the cache contains its completed SPY bar. Use 100 consecutive stock observations, 21 consecutive sector observations, and dates on the shared exchange calendar. Save the first available same-session snapshot and count unavailable inputs. Retain all eligible names irrespective of their sector-relative result.
- Outcome is a close at least 1% above the observation's fixed prior 20-session high within the next five exchange sessions. Five actual closes are required. Missing windows stay unresolved and are reported. Each week's score is the average for its resolved paired observations.
- Report counts until June 1, 2027 and until there are at least 26 resolved weekly observations and 250 paired outcomes. The primary comparison is the weekly mean improvement in Brier score. Use a 95% four-week moving-block interval. A positive lower bound and at least 1% relative reduction in Brier error merit an independent follow-up. This is a group forecast accuracy study.

The separate research job refreshes the fixed study's symbols, records fresh observations and settles
matured outcomes. It also advances the existing selector study and preserves that study's original rules.
