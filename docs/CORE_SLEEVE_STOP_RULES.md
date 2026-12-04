# Core sleeve stop rules (`VM_OUTLOOK_TOP3`)

**Written:** 2026-12-03, before any forward session is counted (the replay starts 2026-12-04).
**Check:** `python -m src.outlook.sleeve_guard` → `OK`, `REVIEW`, `PAUSE`, `WAITING` or `UNAVAILABLE`.
**Code:** `src/outlook/sleeve_guard.py`; tests `tests/outlook/test_sleeve_guard.py`.

## Why these exist

The core sleeve is the only source the research ledger marks VALIDATED for real money, and what it was validated
for is drawdown control: a worst drawdown of 17.33% over 2006–2026 against 55.0% for SPY
(`docs/RESULT_VOL_MANAGED_OUTLOOK_20261124.md`). Its Sharpe gain is not distinguishable from zero. So the one claim
that can visibly fail going forward is the drawdown, and the time to decide what a failure looks like is before
there is any forward return to look at.

## The rules

The check replays the tested rule forward from 2026-12-04 with the estimator's own accounting: signal at a close,
bought at the next close, rebalanced every 21 sessions, 3 bps per side on turnover, compounding daily at the target
weights. A test pins that this replay reproduces the estimator's period returns to 1e-12. It measures the rule, not
your account.

| State | Condition | What it means |
|---|---|---|
| OK | Forward drawdown within 17.33% | Keep following the rule. |
| REVIEW | Deeper than 17.33%, the worst drawdown the backtest ever had | No new money into the sleeve until reviewed. Check the data (`opt lab capture-health`) and that the live weights still match the rule (`opt rebalance`). |
| PAUSE | Deeper than 26.0% (1.5× the worst backtest drawdown) | The property the sleeve was validated on is broken. Stop rebalancing into it and adding money. Whether to sell is your call. Re-open its ledger entry before trusting it again. |
| WAITING | No forward session yet | Nothing to judge. |
| UNAVAILABLE | The local price archive could not be read | The state is unknown. It is not OK. |

A missing close for a held ETF ends the replay on the last fully priced session. Nothing is filled.

## What it never shows

No return and no drawdown number, only the state. The sleeve's picks are graded in the Decision Hub pick log,
locked until 2027-06-01 (`docs/PREREG_DECISION_HUB_PICKS_FORWARD_20261202.md`). The only thing this may reveal early
is that a limit written down in advance was crossed, which is the point of a stop rule.

## The thresholds are a proposal

Claude proposed 17.33% and 1.5× on 2026-12-03, from the validated result. They are yours to change, but only
before relying on them and with a dated line in this file, never after looking at how the sleeve is doing. Changing
a limit after seeing the number is the failure these rules exist to prevent.

## What this does not cover

- Your actual holdings, fills, cash and taxes: the replay is the rule, not the account.
- Fill quality for the options desk: that is the O1 fill experiment (`opt lab log-fill`).
- Whether the sleeve beats SPY: that is the locked pick-log read.
