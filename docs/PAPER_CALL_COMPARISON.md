# Paper study of quote selection for long calls

This historical experiment asks whether a rule that prefers a tighter bid–ask spread improves after-cost results over a simple at-the-money rule, with expiration and initial stock exposure held as close as possible. Both arms use fixed rules.

- Plan Wednesdays from January 8, 2025 through September 23, 2026 in SPY, QQQ, and IWM. Exclude any entry or exit in February–April 2026 because that period supplied earlier worked examples. Compare exactly seven calendar days later at 15:45 Eastern. Missing snapshots, including holidays and early closes, stay in the coverage counts.
- Require a standard-looking call ID, positive two-sided prices, and at least one displayed contract on each side at both times. Use the OPRA `cbbo-1m` snapshot timestamp and the raw underlying bar ending at the same time. Choose the expiration closest to 30 calendar days among 23–39 days with usable candidates within 4% of spot. Break expiration ties earlier. The baseline takes the strike nearest spot, breaking ties at the lower strike.
- The challenger uses the same expiration and candidates within 0.06 of the baseline's starting delta. Estimate delta with Black–Scholes mid-price implied volatility, a fixed 4% rate and zero dividend yield. Minimize bid–ask width divided by midpoint. Break ties by closeness to the baseline delta, then strike. Keep identical picks as zero differences. Retain the eligible quotes, excluded alternatives, and unavailable exit marks in the audit export.
- Primary paper outcome buys at the ask and exits at the bid, with $1 per side. The spread-stress comparison widens both half-spreads by 50%. Compare each option to the same starting dollars in fractional shares and to a fixed shares position of `100 × entry delta`. Model shares at 5 basis points per side. The delta comparison can require much more cash and uses dollar P&L to attribute directional exposure.
- Primary statistic is the challenger–baseline net dollar difference divided by baseline entry cost, averaged first within each date and then equally across dates with pairs. Report a 95% four-week moving-block interval and all missing outcomes. Resample the full weekly grid, retaining missing and excluded weeks so a block cannot join weeks on opposite sides of a data gap. Report both calendar periods and the changed-pick count as diagnostics. The book summary uses one contract per symbol per week and $100,000 starting cash, with drawdown measured at scheduled exit marks on fully paired observations.

This is a historical paper comparison. Displayed size is a quote observation and actual fills are unmeasured. A result can inform a future prospective study with fresh quotes and no reuse of this interval for validation.

## Historical readout

Run `opt --json lab study call-comparison --out audit.json` with the local OPRA and Alpaca archives. The audit includes 228 planned cases. Both arms had usable outcomes in **222 cases across 74 weeks**, including **43 identical picks**. The six unavailable pairs include two without entry candidates, two with missing option exits, and two with missing stock bars.

| Comparison | Tighter spread minus nearest strike | 95% moving-block interval |
|---|---:|---:|
| Crossed spread plus fees | +0.07% | −0.38% to +0.51% |
| Wider spread sensitivity | +0.10% | −0.36% to +0.54% |

Differences are percentages of baseline starting cost. The interval includes zero in both cases. The 2025 and 2026 point estimates were +0.12% and −0.04%, respectively.

| Modeled outcome over matched cases | Nearest strike | Tighter spread |
|---|---:|---:|
| Call P&L after costs | +$4,537 | +$4,856 |
| Call P&L with wider spreads | +$3,259 | +$3,640 |
| Call drawdown at weekly exit marks | −11.79% | −12.35% |
| Equal-dollar shares P&L | +$649 | +$672 |
| Delta-matched shares P&L | +$10,979 | +$11,160 |

The matched-share exposure explains more than the dollar gain in either call arm. The delta-matched share positions require more cash. The tested universe is three ETFs with a one-week holding window, so the readout stays in the research lab.
