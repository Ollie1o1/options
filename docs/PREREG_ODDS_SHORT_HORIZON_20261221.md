# Do the ETF Odds hold at one, two and three sessions? — REGISTRATION

**Frozen 2026-12-21, before the estimator was run on any of these windows.** Move size only, never direction.

Study ID `odds-short-horizon-etf`. Estimator `src/odds/short_horizon_study.py`. The live ETF Odds were checked at 5 and
21 sessions only (`docs/RESULT_EQUITY_ODDS_CALIBRATION_20261204.md`). Trades held one to three days need the same model
at 1, 2 and 3 sessions, and the Decision Hub's cost check wants to show the chance of a break-even move over that time.

## Data

- **ETFs (16):** DIA, MDY, XLB, XLI, XLP, XLU, XLY, SLV, IEF, HYG, LQD, EFA, KRE, XOP, USO, UNG, from
  `data/equity_ohlcv.db`. These are the ETFs the ledger lists as unread before 2016 for move-size tests.
- **Windows:** each week's last session with at least 500 earlier returns, ending on or before 2015-12-31, with no
  session missing inside the window. The same origins serve all three horizons.
- **Not read:** anything after 2015-12-31, and the 13 ETFs whose earlier years are spent.

## Model

The live one, unchanged: `src/odds/equity_model.py::forecast` (GARCH(1,1) on the last 1,000 sessions, resampled
residuals, Brownian-bridge highs and lows), 5,000 paths, seed from ticker and date. No parameter is tuned here.

Touch levels, up and down: 1 session 1/2/4%, 2 sessions 1.5/3/6%, 3 sessions 2/4/8%.

## Pass rule, for each horizon on its own

Pooled over the 16 ETFs. Intervals resample whole dates (10,000 draws, seed 20261221).

1. **Ranges:** the 50% and 80% ranges each hold within 3 points of their claim, and the 95% range within 2 points.
2. **Touch odds beat counting:** Brier skill against counting the same moves in the same 1,000 sessions has a 95%
   interval above zero.
3. **Touch odds mean what they say:** in every 10-point bucket from 10% to 90% with at least 300 forecasts, the share
   that happened is within 5 points of the average stated chance.

A horizon that passes all three is shown as checked for ETFs. One that fails any is shown as unchecked, with what
failed. **PASS** for the study needs all three horizons; the ledger then reads LEAD, because the data ends in 2015.

**Known when this was written:** at 5 sessions the same model held 49/79/95% on 2016 to 2026 and 51/82/96% on ten other
pre-2016 ETFs. The second result failed a 2.5-standard-error rule by being slightly too wide. Fixed point margins are
used here because a range one or two points too wide does not change a decision. The 2.5-standard-error reading is
reported beside them and cannot change the verdict.

## Limits

Single stocks are not tested and stay unchecked at these horizons (their one-week odds failed). The data is old, the
ETFs move together, and nothing here says which way a price goes.
