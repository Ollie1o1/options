# Do the crypto odds come true? — RESULT

**Registration:** `docs/PREREG_CRYPTO_ODDS_CALIBRATION_20261204.md` (committed `918a811`, data note `34d59ee`).
**Run once, 2026-12-04** with `opt crypto validate-odds --run`; Bitstamp daily bars through 2026-12-04, weekly origins
2020-01-06 to 2026-11-23, the 2023-06-01..2024-04-26 holdout not evaluated.

## Verdict

**BTC: PASS. ETH: PASS.** The Odds model's 7-day ranges held the share of weeks they claimed, and its touch odds beat
counting the same events in the same four years of history. The gain over history counting is real but small (Brier
skill +2.6% for BTC, +1.7% for ETH). What the model adds is mostly that its numbers mean what they say, week by week, as
volatility changes. It does not forecast direction and was not asked to.

## Ranges: share of weeks the 7th day's close fell inside the band

| | 50% band | 80% band | 95% band | Brier skill against history count, 95% interval |
|---|---|---|---|---|
| **BTC, the Odds model** (312 weeks) | 51.6% ✓ | 81.4% ✓ | 94.9% ✓ | **+2.6%** [+0.9, +4.7] |
| BTC, the Trade Lab's 20-day volatility | 51.0% | 79.2% | **90.7%** ✗ | −0.5% [−3.8, +2.8] |
| BTC, options market (DVOL, 248 weeks) | **59.3%** ✗ | **88.7%** ✗ | 95.2% | −1.4% [−3.6, +0.6] |
| BTC, history count | 51.3% | 87.2% | 96.8% | — |
| **ETH, the Odds model** (312 weeks) | 51.6% ✓ | 79.5% ✓ | 93.3% ✓ | **+1.7%** [+0.3, +3.2] |
| ETH, the Trade Lab's 20-day volatility | 53.5% | 76.3% | **89.7%** ✗ | **−3.2%** [−6.0, −0.4] |
| ETH, options market (DVOL, 248 weeks) | **58.9%** ✗ | 85.1% | 93.5% | +0.5% [−1.0, +2.0] |
| ETH, history count | 51.0% | 83.3% | 96.5% | — |

Tolerances (2.5 standard errors): ±7.1 points on the 50% band, ±5.7 on the 80% band, ±3.1 on the 95% band for 312
weeks; a little wider for the 248 DVOL weeks. ✓/✗ mark the registered check for the model and the same check applied to
the comparators, which are outside the rule.

On the 248 weeks with DVOL, the model's skill against history was +1.5% [+0.3, +2.8] for BTC and +0.6% [−0.7, +2.0] for
ETH. The options market's 80% range was about 8% wider than the model's (median 1.09x BTC, 1.07x ETH).

## When it says X%, how often did it happen? (touch odds, BTC and ETH pooled, 3,744 forecasts)

| Model said | Forecasts | Average said | Happened |
|---|---|---|---|
| 0–10% | 1,114 | 4.1% | 5.8% |
| 10–20% | 518 | 14.6% | 15.1% |
| 20–30% | 431 | 24.7% | 22.7% |
| 30–40% | 421 | 35.2% | 31.8% |
| 40–50% | 368 | 45.0% | 43.5% |
| 50–60% | 426 | 54.8% | 52.6% |
| 60–70% | 350 | 64.9% | 60.0% |
| 70–80% | 100 | 73.1% | 73.0% |
| 80–90% | 13 | 83.0% | 69.2% |
| 90–100% | 3 | 90.6% | 100% |

Touch events within a week are correlated, so this table is descriptive. Two leanings are visible: rare large moves
(under 10%) happened a little more often than said, and middling odds (30% to 70%) came true a few points less often.

## What this says

1. **The model is calibrated and beats counting history, narrowly.** Most of the information is already in "how often
   did this happen in the last four years"; adjusting for the current week's volatility adds a few percent.
2. **The Trade Lab's volatility assumption understates big moves.** Holding the last 20 days' volatility constant, its
   95% range held only 90% to 91% of weeks, and its touch odds were no better than history counting (worse for ETH).
   The Trade Lab's fat-tailed path numbers should be read with that in mind.
3. **The options market prices more movement than happens.** DVOL's 50% range held 59% of weeks. Options are usually
   dear, which is the known volatility risk premium. For buying options that is a cost; as a forecast of touches it was
   no better than history counting.
4. **Crashes are slightly under-called.** Weeks closing below the 95% band: BTC 2.9%, ETH 3.5%, against 2.5% claimed.
   Within tolerance, but the screen says so.

## Reported, not part of the rule

- ETH: 15 of 312 fits fell back to the registered default (a = 0.10, b = 0.85); BTC and SOL none.
- SOL, descriptive (118 weeks from 2024-08-26): ranges 57.6% / 82.2% / 96.6%; skill against history +3.5%
  [+1.8, +5.3]. No DVOL for SOL. 56 earlier origins had under 730 days of history.
- The Trade Lab comparator is reimplemented in the estimator from `trade_lab._build_mc_shocks` and the path arithmetic
  of `_eval_mc_paths` (20-day realised volatility, Student-t, 2-hour steps, bridge extremes, 2,000 paths), on Bitstamp
  closes rather than the desk's Hyperliquid candles.

## Limits

- 2020 to 2026 was not unseen: earlier studies read Bitcoin's and ETH's direction over it. This test read only move sizes
  and touches, with the model fixed before the run, so that history cannot have tuned it; it can still have shaped
  the choice of a standard model.
- The intraday high and low come from a Brownian bridge. A sudden wick can go further than that, which may be part of why
  rare touches happened slightly more often than said.
- Probabilities of direction are not claimed. Paths have no drift; an up week stays near 50%.

## Effect on the desk (as registered)

The Odds screen states that its 7-day odds passed this check for BTC and ETH on 2020 to 2026 weeks and shows the
reliability numbers; SOL is labelled descriptive. No pick tier, size or direction changes. Nothing here can authorize
real money. A forward re-check on weeks from 2026-12-07 may be run on 2027-06-01.
